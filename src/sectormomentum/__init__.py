"""sectormomentum: a no-look-ahead sector rotation backtest for Nifty sector indices."""

from .backtest import DEFAULT_MARKET, BacktestResult, StrategyConfig, run_backtest
from .data import PriceDataError, load_prices, to_month_end, validate_prices
from .metrics import format_table, summary_table
from .robustness import block_bootstrap, grid_pivot, parameter_grid, split_test
from .signals import PRESETS, momentum_scores, select_weights

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_MARKET",
    "BacktestResult",
    "StrategyConfig",
    "run_backtest",
    "PriceDataError",
    "load_prices",
    "to_month_end",
    "validate_prices",
    "format_table",
    "summary_table",
    "block_bootstrap",
    "grid_pivot",
    "parameter_grid",
    "split_test",
    "PRESETS",
    "momentum_scores",
    "select_weights",
    "__version__",
]
