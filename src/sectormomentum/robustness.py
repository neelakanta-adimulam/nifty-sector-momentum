"""Is the result real, or did we just find a lucky setting?

Three checks:

* :func:`parameter_grid` runs every lookback / skip / top-k combination and
  scores them all on one common window, so short lookbacks do not get extra
  months.
* :func:`split_test` picks the best setting on the first part of the sample
  and reports how that exact setting did on the rest.
* :func:`block_bootstrap` resamples strategy-minus-benchmark returns in
  blocks to put a confidence band around the average excess return.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable

import numpy as np
import pandas as pd

from . import metrics as m
from .backtest import DEFAULT_MARKET, BacktestResult, StrategyConfig, run_backtest

__all__ = [
    "parameter_grid",
    "grid_pivot",
    "SplitResult",
    "split_test",
    "BootstrapResult",
    "block_bootstrap",
]

GRID_LOOKBACKS = (3, 6, 9, 12)
GRID_TOP_KS = (1, 2, 3, 4, 5)
GRID_SKIPS = (0, 1)


def _run_all(
    monthly: pd.DataFrame,
    lookbacks: Iterable[int],
    top_ks: Iterable[int],
    skips: Iterable[int],
    base: StrategyConfig,
    market_col: str | None,
) -> dict[tuple[int, int, int], BacktestResult]:
    out = {}
    for lb, sk, k in product(lookbacks, skips, top_ks):
        cfg = base.with_(lookback=lb, skip=sk, top_k=k)
        out[(lb, sk, k)] = run_backtest(monthly, cfg, market_col=market_col)
    return out


def _common_start(results: dict[tuple[int, int, int], BacktestResult]) -> pd.Timestamp:
    return max(r.returns.index[0] for r in results.values())


def _evaluate(
    results: dict[tuple[int, int, int], BacktestResult],
    start: pd.Timestamp,
    end: pd.Timestamp | None,
    rf: float,
) -> pd.DataFrame:
    rows = []
    for (lb, sk, k), res in results.items():
        r = res.returns.loc[start:end]
        ew = res.benchmarks["Equal weight"].loc[start:end]
        rows.append(
            {
                "lookback": lb,
                "skip": sk,
                "top_k": k,
                "cagr": m.cagr(r),
                "sharpe": m.sharpe(r, rf),
                "max_drawdown": m.max_drawdown(r),
                "excess_cagr": m.cagr(r) - m.cagr(ew),
                "avg_turnover": float(res.turnover.loc[start:end].mean()),
                "months": len(r),
            }
        )
    return pd.DataFrame(rows)


def parameter_grid(
    monthly: pd.DataFrame,
    lookbacks: Iterable[int] = GRID_LOOKBACKS,
    top_ks: Iterable[int] = GRID_TOP_KS,
    skips: Iterable[int] = GRID_SKIPS,
    base: StrategyConfig | None = None,
    market_col: str | None = DEFAULT_MARKET,
    start: object | None = None,
    end: object | None = None,
    rf: float = 0.0,
) -> pd.DataFrame:
    """Backtest every combination and score them on one shared window.

    The window starts on the first month that *every* combination can trade
    (the longest warm-up wins), or later if ``start`` is given.

    Returns a long DataFrame, one row per combination, with columns
    ``lookback, skip, top_k, cagr, sharpe, max_drawdown, excess_cagr,
    avg_turnover, months``.
    """
    base = base or StrategyConfig()
    results = _run_all(monthly, lookbacks, top_ks, skips, base, market_col)
    first = _common_start(results)
    if start is not None:
        first = max(first, pd.Timestamp(start))
    return _evaluate(results, first, None if end is None else pd.Timestamp(end), rf)


def grid_pivot(grid: pd.DataFrame, metric: str = "sharpe", skip: int = 1) -> pd.DataFrame:
    """Lookback x top-k table of one metric for one skip value."""
    sub = grid[grid["skip"] == skip]
    if sub.empty:
        raise ValueError(f"no rows with skip={skip}")
    return sub.pivot(index="lookback", columns="top_k", values=metric).sort_index()


@dataclass
class SplitResult:
    """Outcome of :func:`split_test`."""

    split_date: pd.Timestamp
    chosen: StrategyConfig
    metric: str
    in_sample: pd.DataFrame
    out_sample: pd.DataFrame
    chosen_in_sample: float
    chosen_out_sample: float
    oos_rank_pct: float
    oos_median: float
    oos_equal_weight: float

    def describe(self) -> str:
        """A few lines of plain text."""
        return "\n".join(
            [
                f"Split at {self.split_date.date()}. Best in-sample setting by {self.metric}: "
                f"{self.chosen.label()}",
                f"  in-sample {self.metric}:      {self.chosen_in_sample:6.2f}",
                f"  out-of-sample {self.metric}:  {self.chosen_out_sample:6.2f}  "
                f"(beats {self.oos_rank_pct * 100:.0f}% of the grid out of sample)",
                f"  grid median out of sample: {self.oos_median:6.2f}",
                f"  equal weight out of sample: {self.oos_equal_weight:5.2f}",
            ]
        )


def split_test(
    monthly: pd.DataFrame,
    split: float | str | pd.Timestamp = 0.5,
    metric: str = "sharpe",
    lookbacks: Iterable[int] = GRID_LOOKBACKS,
    top_ks: Iterable[int] = GRID_TOP_KS,
    skips: Iterable[int] = GRID_SKIPS,
    base: StrategyConfig | None = None,
    market_col: str | None = DEFAULT_MARKET,
    rf: float = 0.0,
) -> SplitResult:
    """Choose parameters on the first part of the data, judge them on the rest.

    ``split`` is either a fraction of the common evaluation window (0.5 means
    the first half picks, the second half judges) or a date. The chosen
    setting's signals in the second half still use earlier prices, which is
    fine: that history was known at the time.
    """
    if metric not in ("sharpe", "cagr", "excess_cagr"):
        raise ValueError("metric must be 'sharpe', 'cagr' or 'excess_cagr'")
    base = base or StrategyConfig()
    lookbacks, top_ks, skips = list(lookbacks), list(top_ks), list(skips)
    results = _run_all(monthly, lookbacks, top_ks, skips, base, market_col)
    start = _common_start(results)
    periods = next(iter(results.values())).returns.loc[start:].index

    if isinstance(split, float):
        if not 0.1 <= split <= 0.9:
            raise ValueError("split fraction should be between 0.1 and 0.9")
        split_date = periods[int(len(periods) * split) - 1]
    else:
        split_date = pd.Timestamp(split)
    after = periods[periods > split_date]
    if len(after) < 12:
        raise ValueError("fewer than 12 out-of-sample months")

    ins = _evaluate(results, start, split_date, rf)
    oos = _evaluate(results, after[0], None, rf)
    best = ins.sort_values(metric, ascending=False, kind="mergesort").iloc[0]
    key = (int(best["lookback"]), int(best["skip"]), int(best["top_k"]))
    mask = (oos["lookback"] == key[0]) & (oos["skip"] == key[1]) & (oos["top_k"] == key[2])
    chosen_oos = float(oos.loc[mask, metric].iloc[0])

    ew = next(iter(results.values())).benchmarks["Equal weight"].loc[after[0]:]
    ew_val = {"sharpe": m.sharpe(ew, rf), "cagr": m.cagr(ew), "excess_cagr": 0.0}[metric]

    return SplitResult(
        split_date=split_date,
        chosen=base.with_(lookback=key[0], skip=key[1], top_k=key[2]),
        metric=metric,
        in_sample=ins,
        out_sample=oos,
        chosen_in_sample=float(best[metric]),
        chosen_out_sample=chosen_oos,
        oos_rank_pct=float((oos[metric] < chosen_oos).mean()),
        oos_median=float(oos[metric].median()),
        oos_equal_weight=float(ew_val),
    )


@dataclass
class BootstrapResult:
    """Outcome of :func:`block_bootstrap`.

    All figures are annualised mean excess returns (mean monthly excess x 12).
    """

    point: float
    lower: float
    upper: float
    level: float
    prob_positive: float
    block: int
    samples: np.ndarray

    def describe(self) -> str:
        return (
            f"Mean excess vs benchmark {self.point * 100:+.1f}% a year, "
            f"{self.level * 100:.0f}% band [{self.lower * 100:+.1f}%, {self.upper * 100:+.1f}%], "
            f"share of resamples above zero {self.prob_positive * 100:.0f}% "
            f"(block = {self.block} months)"
        )


def block_bootstrap(
    strategy: pd.Series,
    benchmark: pd.Series,
    block: int = 12,
    n_boot: int = 5000,
    level: float = 0.90,
    seed: int | None = 7,
    periods: int = m.PERIODS_PER_YEAR,
) -> BootstrapResult:
    """Circular block bootstrap of monthly excess returns.

    Months are drawn in runs of ``block`` consecutive months (wrapping round
    the end of the sample), which keeps short-range autocorrelation such as
    momentum crashes clustering together. Each resample has the same length
    as the data.
    """
    a, b = strategy.align(benchmark, join="inner")
    ex = (a - b).dropna().to_numpy()
    n = len(ex)
    if n < 2:
        raise ValueError("need at least two months of excess returns")
    if not 1 <= block <= n:
        raise ValueError("block must be between 1 and the sample length")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")

    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    idx = idx.reshape(n_boot, -1)[:, :n]
    samples = ex[idx].mean(axis=1) * periods

    tail = (1 - level) / 2
    return BootstrapResult(
        point=float(ex.mean() * periods),
        lower=float(np.quantile(samples, tail)),
        upper=float(np.quantile(samples, 1 - tail)),
        level=level,
        prob_positive=float((samples > 0).mean()),
        block=block,
        samples=samples,
    )
