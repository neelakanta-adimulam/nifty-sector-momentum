"""Download real Nifty sector index history with yfinance (run on your own machine).

    pip install yfinance
    python scripts/fetch_data.py                 # writes data/real/sector_prices.csv
    sectormomentum run data/real/sector_prices.csv

Before trusting the output:

* Check the tickers. Yahoo's symbols for NSE indices change now and then,
  and some sector indices are missing or patchy. If a ticker returns nothing,
  look it up on finance.yahoo.com or use NSE's own historical index data.
* Index histories start on different dates (NIFTY MEDIA and NIFTY PSU BANK
  are younger than NIFTY BANK, for example). The loader allows leading gaps,
  and the backtest only ranks sectors that have enough history, but the
  equal-weight benchmark covers fewer sectors in the early years.
* These are price indices, not total-return indices, so dividends are
  missing. That understates every line roughly equally, but it is a gap.
* Yahoo data has holes and the odd bad print. Eyeball the series.

This script is not run in CI and the repo never ships downloaded data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

TICKERS = {
    "NIFTY IT": "^CNXIT",
    "NIFTY BANK": "^NSEBANK",
    "NIFTY FMCG": "^CNXFMCG",
    "NIFTY PHARMA": "^CNXPHARMA",
    "NIFTY AUTO": "^CNXAUTO",
    "NIFTY METAL": "^CNXMETAL",
    "NIFTY ENERGY": "^CNXENERGY",
    "NIFTY REALTY": "^CNXREALTY",
    "NIFTY MEDIA": "^CNXMEDIA",
    "NIFTY PSU BANK": "^CNXPSUBANK",
    "NIFTY 50": "^NSEI",
}

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "real" / "sector_prices.csv"


def fetch(start: str, end: str | None) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("yfinance is not installed: pip install yfinance") from exc

    cols = {}
    for name, ticker in TICKERS.items():
        hist = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
        if hist is None or hist.empty:
            print(f"  {name:<15} {ticker:<12} no data, check the ticker")
            continue
        close = hist["Close"]
        if isinstance(close, pd.DataFrame):  # newer yfinance returns one column per ticker
            close = close.iloc[:, 0]
        close = close.dropna()
        cols[name] = close
        print(f"  {name:<15} {ticker:<12} {close.index[0].date()} to {close.index[-1].date()} ({len(close)} rows)")
    if not cols:
        raise SystemExit("nothing downloaded")
    df = pd.DataFrame(cols)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    return df.sort_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    df = fetch(args.start, args.end)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, float_format="%.2f")
    print(f"wrote {args.out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
