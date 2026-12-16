"""Performance statistics for monthly return series.

Every function assumes simple (not log) returns at a fixed frequency,
``periods`` per year (12 for monthly). Annualisation is done the same way
everywhere: means scale by ``periods``, standard deviations by
``sqrt(periods)``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .backtest import BacktestResult

__all__ = [
    "PERIODS_PER_YEAR",
    "cagr",
    "ann_vol",
    "sharpe",
    "sortino",
    "drawdown_series",
    "max_drawdown",
    "calmar",
    "hit_rate",
    "cost_drag",
    "summary_table",
    "format_table",
]

PERIODS_PER_YEAR = 12


def _clean(r: pd.Series) -> pd.Series:
    return pd.Series(r, dtype=float).dropna()


def _per_period(rate: float, periods: int) -> float:
    """Convert an annual rate to a per-period rate by compounding."""
    return (1.0 + rate) ** (1.0 / periods) - 1.0


def cagr(r: pd.Series, periods: int = PERIODS_PER_YEAR) -> float:
    r"""Compound annual growth rate: :math:`(\prod (1+r_i))^{p/n} - 1`."""
    r = _clean(r)
    if r.empty:
        return float("nan")
    growth = float(np.prod(1.0 + r.to_numpy()))
    if growth <= 0:
        return -1.0
    return growth ** (periods / len(r)) - 1.0


def ann_vol(r: pd.Series, periods: int = PERIODS_PER_YEAR) -> float:
    """Annualised standard deviation (sample, ddof=1)."""
    r = _clean(r)
    if len(r) < 2:
        return float("nan")
    return float(r.std(ddof=1)) * math.sqrt(periods)


def sharpe(r: pd.Series, rf: float = 0.0, periods: int = PERIODS_PER_YEAR) -> float:
    r"""Annualised Sharpe ratio.

    :math:`\sqrt{p}\,\overline{(r - r_f)} / \sigma(r - r_f)`, with ``rf`` an
    annual rate converted to a per-period rate. Returns NaN if volatility
    is zero.
    """
    r = _clean(r)
    if len(r) < 2:
        return float("nan")
    ex = r - _per_period(rf, periods)
    sd = float(ex.std(ddof=1))
    if math.isnan(sd) or sd < 1e-12:
        return float("nan")
    return float(ex.mean()) / sd * math.sqrt(periods)


def sortino(r: pd.Series, mar: float = 0.0, periods: int = PERIODS_PER_YEAR) -> float:
    r"""Annualised Sortino ratio.

    Downside deviation is :math:`\sqrt{\tfrac{1}{n}\sum \min(r_i - m, 0)^2}`
    over *all* periods (not just the losing ones), with ``mar`` an annual
    minimum acceptable return.
    """
    r = _clean(r)
    if len(r) < 2:
        return float("nan")
    ex = r - _per_period(mar, periods)
    downside = math.sqrt(float(np.mean(np.minimum(ex.to_numpy(), 0.0) ** 2)))
    if downside < 1e-12:
        return float("nan")
    return float(ex.mean()) / downside * math.sqrt(periods)


def drawdown_series(r: pd.Series) -> pd.Series:
    """Drawdown from the running peak, starting from a value of 1.

    The starting capital counts as a peak, so a loss in the very first
    month shows up as a drawdown.
    """
    r = _clean(r)
    equity = (1.0 + r).cumprod()
    peak = np.maximum(equity.cummax(), 1.0)
    return equity / peak - 1.0


def max_drawdown(r: pd.Series) -> float:
    """Worst drawdown as a negative fraction (e.g. -0.35)."""
    dd = drawdown_series(r)
    return float(dd.min()) if len(dd) else float("nan")


def calmar(r: pd.Series, periods: int = PERIODS_PER_YEAR) -> float:
    """CAGR divided by the absolute maximum drawdown."""
    mdd = max_drawdown(r)
    if not mdd or math.isnan(mdd):
        return float("nan")
    return cagr(r, periods) / abs(mdd)


def hit_rate(r: pd.Series, benchmark: pd.Series) -> float:
    """Share of periods where ``r`` beat ``benchmark`` (ties count as misses)."""
    a, b = _clean(r).align(_clean(benchmark), join="inner")
    if a.empty:
        return float("nan")
    return float((a > b).mean())


def cost_drag(gross: pd.Series, net: pd.Series, periods: int = PERIODS_PER_YEAR) -> float:
    """Annual return lost to costs: ``CAGR(gross) - CAGR(net)``."""
    return cagr(gross, periods) - cagr(net, periods)


def _stats(r: pd.Series, rf: float) -> dict[str, float]:
    return {
        "CAGR": cagr(r),
        "Volatility": ann_vol(r),
        "Sharpe": sharpe(r, rf),
        "Sortino": sortino(r, rf),
        "Max drawdown": max_drawdown(r),
        "Calmar": calmar(r),
    }


def summary_table(
    result: BacktestResult,
    rf: float = 0.0,
    start: object | None = None,
    end: object | None = None,
) -> pd.DataFrame:
    """Side-by-side statistics for the strategy and its benchmarks.

    ``start`` / ``end`` restrict the evaluation window (inclusive), which is
    how the out-of-sample numbers are produced.
    """
    sl = slice(start, end)
    strat = result.returns.loc[sl]
    gross = result.gross_returns.loc[sl]
    bench = result.benchmarks.loc[sl]
    ew = bench["Equal weight"]

    cols: dict[str, dict[str, float]] = {}
    s = _stats(strat, rf)
    s["Hit rate vs EW"] = hit_rate(strat, ew)
    s["Avg turnover / month"] = float(result.turnover.loc[sl].mean())
    s["Cost drag (p.a.)"] = cost_drag(gross, strat)
    cols["Strategy"] = s
    for name in bench.columns:
        b = _stats(bench[name], rf)
        b["Hit rate vs EW"] = float("nan") if name == "Equal weight" else hit_rate(bench[name], ew)
        b["Avg turnover / month"] = float("nan")
        b["Cost drag (p.a.)"] = float("nan")
        cols[name] = b
    return pd.DataFrame(cols)


_PCT_ROWS = {"CAGR", "Volatility", "Max drawdown", "Hit rate vs EW", "Cost drag (p.a.)"}


def format_table(table: pd.DataFrame) -> str:
    """Render a :func:`summary_table` as aligned plain text."""
    def fmt(row: str, v: float) -> str:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "-"
        if row in _PCT_ROWS:
            return f"{v * 100:.1f}%"
        if row.startswith("Avg turnover"):
            return f"{v * 100:.0f}%"
        return f"{v:.2f}"

    label_w = max(len(str(i)) for i in table.index) + 2
    col_w = max(12, *(len(str(c)) + 2 for c in table.columns))
    lines = [" " * label_w + "".join(f"{str(c):>{col_w}}" for c in table.columns)]
    for row in table.index:
        cells = "".join(f"{fmt(str(row), table.loc[row, c]):>{col_w}}" for c in table.columns)
        lines.append(f"{str(row):<{label_w}}{cells}")
    return "\n".join(lines)
