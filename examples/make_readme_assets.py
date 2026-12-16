"""Regenerate every image used by the README into assets/.

    python examples/make_readme_assets.py

Makes:
    assets/hero.gif            equity curve drawing month by month + held sectors
    assets/equity.png          strategy vs benchmarks, log scale
    assets/holdings.png        which sectors were held each month
    assets/grid_sharpe.png     Sharpe across the lookback x top-k x skip grid
    assets/rolling_excess.png  rolling 12-month excess return with bootstrap band
    assets/drawdown.png        underwater chart

All of it is built from the SIMULATED sample data in data/sample/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402
from PIL import Image  # noqa: E402

from sectormomentum import StrategyConfig, load_prices, run_backtest, to_month_end  # noqa: E402
from sectormomentum import metrics as m  # noqa: E402
from sectormomentum.plotting import (  # noqa: E402
    COLORS,
    SIM_NOTE,
    add_footnote,
    plot_drawdown,
    plot_equity,
    plot_grid_heatmap,
    plot_holdings,
    plot_rolling_excess,
    short_name,
    theme,
)
from sectormomentum.robustness import block_bootstrap, parameter_grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "sample" / "sector_prices.csv"
ASSETS = ROOT / "assets"
CONFIG = StrategyConfig(lookback=12, skip=1, top_k=3, cost_bps=10)

GIF_FRAMES = 60
GIF_SIZE = (8.6, 4.8)  # inches at 100 dpi -> 860 x 480 px
FRAME_MS = 95
HOLD_LAST_MS = 2600


def save(fig: plt.Figure, name: str) -> None:
    path = ASSETS / name
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"  {name:<20} {path.stat().st_size / 1024:7.0f} KB")


def make_hero(result) -> None:
    """Animated equity curve with a strip of sector tiles that light up when held."""
    eq = result.equity
    ew = result.benchmark_equity["Equal weight"]
    start = eq.index[0] - pd.offsets.MonthEnd(1)
    eq = pd.concat([pd.Series([1.0], index=[start]), eq])
    ew = pd.concat([pd.Series([1.0], index=[start]), ew])
    held = result.weights > 0
    sectors = list(result.weights.columns)
    n = len(result.returns)
    frames_at = np.unique(np.linspace(1, n, GIF_FRAMES).round().astype(int))

    with theme():
        fig = plt.figure(figsize=GIF_SIZE, dpi=100)
        gs = fig.add_gridspec(2, 1, height_ratios=[3.3, 1.0], hspace=0.28,
                              left=0.07, right=0.985, top=0.86, bottom=0.07)
        ax = fig.add_subplot(gs[0])
        strip = fig.add_subplot(gs[1])

        fig.text(0.07, 0.94, "Nifty sector momentum", fontsize=14, fontweight="bold", color=COLORS["text"])
        fig.text(0.07, 0.895, f"{CONFIG.label()} · monthly rebalance · {CONFIG.cost_bps:g} bps costs",
                 fontsize=8.5, color=COLORS["muted"])
        stamp = fig.text(0.985, 0.94, "", ha="right", fontsize=12, fontweight="bold", color=COLORS["saffron"])
        readout = fig.text(0.985, 0.895, "", ha="right", fontsize=8.5, color=COLORS["muted"])

        lo = min(eq.min(), ew.min()) * 0.92
        hi = max(eq.max(), ew.max()) * 1.08
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.set_xlim(eq.index[0], eq.index[-1] + pd.Timedelta(days=60))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}x"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks([1, 2, 3, 4])
        (l_ew,) = ax.plot([], [], color=COLORS["blue"], lw=1.4, label="Equal weight, all sectors")
        (l_st,) = ax.plot([], [], color=COLORS["saffron"], lw=2.3, label="Momentum strategy")
        (dot,) = ax.plot([], [], "o", color=COLORS["saffron"], ms=6, mec=COLORS["bg"], mew=1.2)
        ax.legend(loc="upper left")

        strip.set_xlim(0, len(sectors))
        strip.set_ylim(0, 1)
        strip.axis("off")
        tiles, labels = [], []
        for i, s in enumerate(sectors):
            box = FancyBboxPatch((i + 0.06, 0.12), 0.88, 0.76, boxstyle="round,pad=0,rounding_size=0.12",
                                 fc=COLORS["panel"], ec=COLORS["grid"], lw=1.0)
            strip.add_patch(box)
            tiles.append(box)
            labels.append(strip.text(i + 0.5, 0.5, short_name(s).replace("PSU BANK", "PSU BNK"),
                                     ha="center", va="center", fontsize=7.5, color=COLORS["muted"]))
        add_footnote(fig, SIM_NOTE)

        images = []
        for k in frames_at:
            l_st.set_data(eq.index[: k + 1], eq.to_numpy()[: k + 1])
            l_ew.set_data(ew.index[: k + 1], ew.to_numpy()[: k + 1])
            dot.set_data([eq.index[k]], [eq.iloc[k]])
            month = result.returns.index[k - 1]
            row = held.loc[month]
            for box, lab, s in zip(tiles, labels, sectors):
                on = bool(row[s])
                box.set_facecolor(COLORS["saffron"] if on else COLORS["panel"])
                box.set_edgecolor(COLORS["saffron"] if on else COLORS["grid"])
                lab.set_color(COLORS["bg"] if on else COLORS["muted"])
                lab.set_fontweight("bold" if on else "normal")
            stamp.set_text(f"{month:%b %Y}")
            readout.set_text(f"strategy {eq.iloc[k]:.2f}x   equal weight {ew.iloc[k]:.2f}x")
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            images.append(Image.fromarray(rgba[:, :, :3].copy()))
        plt.close(fig)

    palette = images[-1].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    frames = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    durations = [FRAME_MS] * (len(frames) - 1) + [HOLD_LAST_MS]
    out = ASSETS / "hero.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=False, disposal=1)
    print(f"  {'hero.gif':<20} {out.stat().st_size / 1024:7.0f} KB  ({len(frames)} frames, "
          f"{images[0].width}x{images[0].height})")


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    monthly = to_month_end(load_prices(DATA))
    result = run_backtest(monthly, CONFIG)
    print("writing assets/")

    save(plot_equity(result), "equity.png")
    save(plot_drawdown(result), "drawdown.png")
    save(plot_holdings(result), "holdings.png")

    grid = parameter_grid(monthly, base=CONFIG)
    save(plot_grid_heatmap(grid, "sharpe"), "grid_sharpe.png")

    boot = block_bootstrap(result.returns, result.benchmarks["Equal weight"], block=12)
    save(plot_rolling_excess(result, 12, boot=boot), "rolling_excess.png")

    make_hero(result)
    print(f"\nstrategy CAGR {m.cagr(result.returns) * 100:.1f}%, "
          f"equal weight {m.cagr(result.benchmarks['Equal weight']) * 100:.1f}%")


if __name__ == "__main__":
    main()
