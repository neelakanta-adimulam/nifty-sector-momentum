"""Smallest useful run: load, backtest 12-1 top 3, print the table.

    python examples/quickstart.py
"""

from pathlib import Path

from sectormomentum import StrategyConfig, format_table, load_prices, run_backtest, summary_table, to_month_end

DATA = Path(__file__).resolve().parents[1] / "data" / "sample" / "sector_prices.csv"

monthly = to_month_end(load_prices(DATA))
result = run_backtest(monthly, StrategyConfig(lookback=12, skip=1, top_k=3, cost_bps=10))
print(format_table(summary_table(result)))
print(result.weights.iloc[-1][lambda w: w > 0])  # held in the last month
