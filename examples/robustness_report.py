"""Grid, split-sample test and bootstrap in one go.

    python examples/robustness_report.py
"""

from pathlib import Path

from sectormomentum import StrategyConfig, load_prices, run_backtest, to_month_end
from sectormomentum.robustness import block_bootstrap, grid_pivot, parameter_grid, split_test

DATA = Path(__file__).resolve().parents[1] / "data" / "sample" / "sector_prices.csv"
monthly = to_month_end(load_prices(DATA))
base = StrategyConfig(cost_bps=10)

grid = parameter_grid(monthly, base=base)
print("Sharpe, skip = 1 (rows: lookback, columns: top k)")
print(grid_pivot(grid, "sharpe", skip=1).round(2))
print(f"\nSettings beating equal weight on CAGR: {(grid['excess_cagr'] > 0).mean():.0%}\n")

print(split_test(monthly, split=0.5, base=base).describe())

res = run_backtest(monthly, base)
print("\n" + block_bootstrap(res.returns, res.benchmarks["Equal weight"]).describe())
