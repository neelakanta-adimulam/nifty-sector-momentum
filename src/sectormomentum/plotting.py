"""Chart theme and the standard charts.

The palette matches neelakanta.in: near-black background, cream text,
saffron as the main accent. Each chart function returns a matplotlib
``Figure`` and leaves saving to the caller.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from . import metrics as m  # noqa: E402
from .backtest import BacktestResult  # noqa: E402
from .robustness import BootstrapResult, grid_pivot  # noqa: E402

__all__ = [
    "COLORS",
    "SIM_NOTE",
    "theme",
    "apply_theme",
    "add_footnote",
    "short_name",
    "plot_equity",
    "plot_drawdown",
    "plot_holdings",
    "plot_grid_heatmap",
    "plot_rolling_excess",
]

COLORS = {
    "bg": "#0b0f14",
    "panel": "#121821",
    "grid": "#1f2a37",
    "text": "#f3efe4",
    "muted": "#8b95a5",
    "saffron": "#F5A524",
    "green": "#2eb961",
    "red": "#e25151",
    "blue": "#5a8cf2",
    "purple": "#9068ea",
}

SIM_NOTE = "Simulated data · for illustration"

FONT = "DejaVu Sans Mono"

_RC = {
    "figure.facecolor": COLORS["bg"],
    "axes.facecolor": COLORS["panel"],
    "savefig.facecolor": COLORS["bg"],
    "axes.edgecolor": COLORS["grid"],
    "axes.labelcolor": COLORS["text"],
    "axes.titlecolor": COLORS["text"],
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.titlelocation": "left",
    "axes.labelsize": 9,
    "grid.color": COLORS["grid"],
    "grid.linewidth": 0.6,
    "grid.alpha": 0.9,
    "xtick.color": COLORS["muted"],
    "ytick.color": COLORS["muted"],
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "text.color": COLORS["text"],
    "font.family": FONT,
    "font.size": 9,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "legend.labelcolor": COLORS["text"],
    "lines.linewidth": 1.6,
}

SERIES_COLORS = {
    "Strategy": COLORS["saffron"],
    "Equal weight": COLORS["blue"],
    "NIFTY 50": COLORS["purple"],
}

HELD_CMAP = LinearSegmentedColormap.from_list(
    "held", [COLORS["panel"], "#6b4a12", COLORS["saffron"]]
)
GRID_CMAP = LinearSegmentedColormap.from_list(
    "grid", [COLORS["red"], COLORS["panel"], COLORS["saffron"]]
)


def apply_theme() -> None:
    """Set the theme globally for the rest of the session."""
    plt.rcParams.update(_RC)


@contextmanager
def theme() -> Iterator[None]:
    """Apply the theme only inside a ``with`` block."""
    with plt.rc_context(_RC):
        yield


def add_footnote(fig: Figure, text: str = SIM_NOTE) -> None:
    """Small muted note in the bottom-right corner of a figure."""
    fig.text(0.99, 0.012, text, ha="right", va="bottom", fontsize=7, color=COLORS["muted"])


def short_name(sector: str) -> str:
    """``"NIFTY PSU BANK"`` -> ``"PSU BANK"``."""
    return sector.replace("NIFTY ", "").strip()


_LOG_TICKS = (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 10, 15, 20, 30, 50, 100)


def _pct(x: float, _pos: object = None) -> str:
    return f"{x * 100:.0f}%"


def _date_axis(ax: plt.Axes) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def plot_equity(result: BacktestResult, simulated: bool = True, title: str | None = None) -> Figure:
    """Growth of 1 for the strategy and benchmarks, log scale."""
    with theme():
        fig, ax = plt.subplots(figsize=(8.8, 4.6))
        eq = result.equity
        start = eq.index[0] - pd.offsets.MonthEnd(1)
        series = {"Strategy": eq}
        for col in result.benchmarks.columns:
            series[col] = result.benchmark_equity[col]
        for name, s in series.items():
            s = pd.concat([pd.Series([1.0], index=[start]), s])
            color = SERIES_COLORS.get(name, COLORS["muted"])
            lw = 2.2 if name == "Strategy" else 1.3
            label = f"{name}  ({m.cagr(s.pct_change().dropna()) * 100:.1f}% CAGR)"
            ax.plot(s.index, s.to_numpy(), color=color, lw=lw, label=label)
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        ax.set_yticks([v for v in _LOG_TICKS if lo <= v <= hi])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}x"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        _date_axis(ax)
        ax.set_title(title or f"Sector momentum {result.config.label()} vs benchmarks")
        ax.set_ylabel("growth of 1 (log scale)")
        ax.legend(loc="upper left")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        if simulated:
            add_footnote(fig)
        return fig


def plot_drawdown(result: BacktestResult, simulated: bool = True) -> Figure:
    """Underwater chart: strategy filled, equal weight as a line."""
    with theme():
        fig, ax = plt.subplots(figsize=(8.8, 3.4))
        dd = m.drawdown_series(result.returns)
        ax.fill_between(dd.index, dd.to_numpy(), 0, color=COLORS["saffron"], alpha=0.35, lw=0)
        ax.plot(dd.index, dd.to_numpy(), color=COLORS["saffron"], lw=1.2, label="Strategy")
        ew = m.drawdown_series(result.benchmarks["Equal weight"])
        ax.plot(ew.index, ew.to_numpy(), color=COLORS["blue"], lw=1.1, label="Equal weight")
        ax.yaxis.set_major_formatter(FuncFormatter(_pct))
        _date_axis(ax)
        ax.set_title("Drawdown from previous peak")
        ax.legend(loc="lower left")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        if simulated:
            add_footnote(fig)
        return fig


def plot_holdings(result: BacktestResult, simulated: bool = True) -> Figure:
    """Sectors x months grid; a cell is saffron in months the sector is held."""
    with theme():
        w = result.weights
        fig, ax = plt.subplots(figsize=(8.8, 3.9))
        data = w.T.to_numpy()
        vmax = max(float(data.max()), 1e-9)
        x0 = mdates.date2num(w.index[0] - pd.offsets.MonthEnd(1))
        x1 = mdates.date2num(w.index[-1])
        ax.imshow(
            data,
            aspect="auto",
            cmap=HELD_CMAP,
            vmin=0,
            vmax=vmax,
            interpolation="nearest",
            extent=(x0, x1, len(w.columns) - 0.5, -0.5),
        )
        ax.set_yticks(range(len(w.columns)))
        ax.set_yticklabels([short_name(c) for c in w.columns])
        ax.xaxis_date()
        _date_axis(ax)
        ax.grid(False)
        for y in np.arange(0.5, len(w.columns) - 0.5):
            ax.axhline(y, color=COLORS["bg"], lw=0.8)
        ax.set_title(f"What the strategy held each month ({result.config.label()})")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        if simulated:
            add_footnote(fig)
        return fig


def plot_grid_heatmap(grid: pd.DataFrame, metric: str = "sharpe", simulated: bool = True) -> Figure:
    """One heatmap panel per skip value: lookback (rows) x top-k (columns)."""
    skips = sorted(grid["skip"].unique())
    pivots = [grid_pivot(grid, metric, s) for s in skips]
    values = np.concatenate([p.to_numpy().ravel() for p in pivots])
    centre = float(np.nanmedian(values))
    span = float(np.nanmax(np.abs(values - centre))) or 1.0
    is_pct = metric in ("cagr", "excess_cagr", "max_drawdown")
    with theme():
        fig, axes = plt.subplots(1, len(skips), figsize=(8.8, 3.8), squeeze=False)
        for ax, s, p in zip(axes[0], skips, pivots):
            ax.imshow(p.to_numpy(), cmap=GRID_CMAP, vmin=centre - span, vmax=centre + span, aspect="auto")
            ax.set_xticks(range(p.shape[1]))
            ax.set_xticklabels(p.columns)
            ax.set_yticks(range(p.shape[0]))
            ax.set_yticklabels(p.index)
            ax.set_xlabel("sectors held (top k)")
            ax.set_ylabel("lookback (months)")
            ax.set_title(f"skip = {s}", fontsize=10)
            ax.grid(False)
            for (i, j), v in np.ndenumerate(p.to_numpy()):
                txt = f"{v * 100:.1f}%" if is_pct else f"{v:.2f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=COLORS["text"])
        nice = {"sharpe": "Sharpe ratio", "cagr": "CAGR", "excess_cagr": "CAGR minus equal weight"}
        fig.suptitle(
            f"{nice.get(metric, metric)} across the parameter grid",
            x=0.01, ha="left", fontweight="bold", fontsize=12, color=COLORS["text"],
        )
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        if simulated:
            add_footnote(fig, SIM_NOTE + " · colour centred on grid median")
        return fig


def plot_rolling_excess(
    result: BacktestResult,
    window: int = 12,
    boot: BootstrapResult | None = None,
    simulated: bool = True,
) -> Figure:
    """Rolling ``window``-month return of the strategy minus equal weight.

    If a bootstrap result is passed, its band for the average annual excess
    is drawn as a shaded horizontal strip.
    """
    strat = (1 + result.returns).rolling(window).apply(np.prod, raw=True) - 1
    ew = (1 + result.benchmarks["Equal weight"]).rolling(window).apply(np.prod, raw=True) - 1
    ex = (strat - ew).dropna()
    with theme():
        fig, ax = plt.subplots(figsize=(8.8, 3.6))
        pos = ex.clip(lower=0)
        neg = ex.clip(upper=0)
        ax.fill_between(ex.index, pos.to_numpy(), 0, color=COLORS["green"], alpha=0.35, lw=0)
        ax.fill_between(ex.index, neg.to_numpy(), 0, color=COLORS["red"], alpha=0.35, lw=0)
        ax.plot(ex.index, ex.to_numpy(), color=COLORS["text"], lw=0.9)
        ax.axhline(0, color=COLORS["muted"], lw=0.8)
        if boot is not None:
            ax.axhspan(boot.lower, boot.upper, color=COLORS["saffron"], alpha=0.15, lw=0)
            ax.axhline(boot.point, color=COLORS["saffron"], lw=1.2, ls="--",
                       label=f"avg excess {boot.point * 100:+.1f}% a year, "
                             f"{boot.level * 100:.0f}% bootstrap band")
            ax.legend(loc="lower left")
        ax.yaxis.set_major_formatter(FuncFormatter(_pct))
        _date_axis(ax)
        ax.set_title(f"Rolling {window}-month return: strategy minus equal weight")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        if simulated:
            add_footnote(fig)
        return fig
