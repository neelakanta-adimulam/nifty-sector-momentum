import matplotlib

matplotlib.use("Agg")

from matplotlib.figure import Figure

from sectormomentum.backtest import StrategyConfig, run_backtest
from sectormomentum.data import to_month_end
from sectormomentum.plotting import (
    plot_drawdown,
    plot_equity,
    plot_grid_heatmap,
    plot_holdings,
    plot_rolling_excess,
)
from sectormomentum.robustness import block_bootstrap, parameter_grid

from conftest import make_daily


def test_every_chart_builds():
    monthly = to_month_end(make_daily(years=5, seed=2))
    res = run_backtest(monthly, StrategyConfig(lookback=6, top_k=2))
    grid = parameter_grid(monthly, lookbacks=(3, 6), top_ks=(1, 2), skips=(0, 1))
    boot = block_bootstrap(res.returns, res.benchmarks["Equal weight"], n_boot=200)
    figs = [
        plot_equity(res),
        plot_drawdown(res),
        plot_holdings(res),
        plot_grid_heatmap(grid, "sharpe"),
        plot_rolling_excess(res, boot=boot),
    ]
    for f in figs:
        assert isinstance(f, Figure)
        # every simulated chart carries the footnote
        assert any("Simulated" in t.get_text() for t in f.texts)
