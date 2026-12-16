"""Command line entry point: ``sectormomentum run`` and ``sectormomentum grid``."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

import pandas as pd

from .backtest import DEFAULT_MARKET, StrategyConfig, run_backtest
from .data import load_prices, to_month_end
from .metrics import format_table, summary_table
from .robustness import block_bootstrap, grid_pivot, parameter_grid, split_test


def _ints(text: str) -> list[int]:
    try:
        return [int(x) for x in text.split(",") if x.strip()]
    except ValueError as exc:  # pragma: no cover - argparse shows the message
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {text!r}") from exc


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("prices", help="wide CSV of daily (or monthly) prices, first column = date")
    p.add_argument("--cost-bps", type=float, default=10.0, help="one-way cost per unit traded, in bps (default 10)")
    p.add_argument("--weighting", choices=["equal", "score"], default="equal")
    p.add_argument("--vol-adjust", action="store_true", help="rank on return / realised volatility")
    p.add_argument("--abs-filter", action="store_true", help="only hold sectors with a positive score, else cash")
    p.add_argument("--cash-rate", type=float, default=0.0, help="annual rate earned on cash, e.g. 0.065")
    p.add_argument("--market", default=DEFAULT_MARKET, help="benchmark column, or 'none' (default 'NIFTY 50')")
    p.add_argument("--max-ffill", type=int, default=5, help="longest gap (rows) to forward-fill")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sectormomentum",
        description="Momentum sector rotation backtest with no look-ahead.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="backtest one setting and print the metrics table")
    _add_common(run)
    run.add_argument("--lookback", type=int, default=12)
    run.add_argument("--skip", type=int, default=1)
    run.add_argument("--top", type=int, default=3, help="number of sectors held")
    run.add_argument("--block", type=int, default=12, help="bootstrap block length in months")

    grid = sub.add_parser("grid", help="robustness grid plus a split-sample test")
    _add_common(grid)
    grid.add_argument("--lookbacks", type=_ints, default=[3, 6, 9, 12])
    grid.add_argument("--tops", type=_ints, default=[1, 2, 3, 4, 5])
    grid.add_argument("--skips", type=_ints, default=[0, 1])
    grid.add_argument("--metric", choices=["sharpe", "cagr", "excess_cagr"], default="sharpe")
    grid.add_argument("--split", type=float, default=0.5, help="fraction of the sample used to pick parameters")
    return parser


def _load_monthly(path: str, max_ffill: int) -> pd.DataFrame:
    prices = load_prices(path, max_ffill=max_ffill)
    return to_month_end(prices)


def _market(arg: str, monthly: pd.DataFrame) -> str | None:
    if arg.lower() == "none":
        return None
    return arg if arg in monthly.columns else None


def _base(args: argparse.Namespace) -> StrategyConfig:
    return StrategyConfig(
        weighting=args.weighting,
        vol_adjust=args.vol_adjust,
        abs_filter=args.abs_filter,
        cash_rate=args.cash_rate,
        cost_bps=args.cost_bps,
    )


def _cmd_run(args: argparse.Namespace) -> int:
    monthly = _load_monthly(args.prices, args.max_ffill)
    market = _market(args.market, monthly)
    cfg = _base(args).with_(lookback=args.lookback, skip=args.skip, top_k=args.top)
    res = run_backtest(monthly, cfg, market_col=market)
    idx = res.returns.index
    print(f"Strategy {cfg.label()}  |  costs {cfg.cost_bps:g} bps one-way  |  "
          f"{idx[0]:%b %Y} to {idx[-1]:%b %Y} ({len(idx)} months)\n")
    print(format_table(summary_table(res, rf=cfg.cash_rate)))
    boot = block_bootstrap(res.returns, res.benchmarks["Equal weight"], block=args.block)
    print("\nVs equal weight: " + boot.describe())
    last = res.target_weights.iloc[-1]
    held = [f"{s.replace('NIFTY ', '')} {w * 100:.0f}%" for s, w in last.items() if w > 0]
    cash = 1 - last.sum()
    if cash > 1e-9:
        held.append(f"cash {cash * 100:.0f}%")
    print(f"Latest signal ({res.target_weights.index[-1]:%d %b %Y}): " + ", ".join(held))
    return 0


def _cmd_grid(args: argparse.Namespace) -> int:
    monthly = _load_monthly(args.prices, args.max_ffill)
    market = _market(args.market, monthly)
    base = _base(args)
    grid = parameter_grid(monthly, args.lookbacks, args.tops, args.skips, base=base, market_col=market, rf=args.cash_rate)
    months = int(grid["months"].iloc[0])
    print(f"Robustness grid  |  costs {base.cost_bps:g} bps  |  common window of {months} months\n")
    metric = args.metric
    for s in sorted(grid["skip"].unique()):
        piv = grid_pivot(grid, metric, s)
        piv.index = [f"L={i}" for i in piv.index]
        piv.columns = [f"top{c}" for c in piv.columns]
        print(f"{metric}, skip = {s}  (rows: lookback months, columns: sectors held)")
        fmt = (lambda v: f"{v * 100:7.1f}%") if metric != "sharpe" else (lambda v: f"{v:8.2f}")
        print(piv.to_string(float_format=fmt))
        print()
    vals = grid[metric]
    share = (grid["excess_cagr"] > 0).mean()
    print(f"Spread of {metric} across {len(grid)} settings: min {vals.min():.2f}, "
          f"median {vals.median():.2f}, max {vals.max():.2f}")
    print(f"Settings that beat equal weight on CAGR: {share * 100:.0f}%\n")
    split = split_test(monthly, args.split, metric, args.lookbacks, args.tops, args.skips,
                       base=base, market_col=market, rf=args.cash_rate)
    print(split.describe())
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            return _cmd_run(args)
        return _cmd_grid(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
