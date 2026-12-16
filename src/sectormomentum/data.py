"""Loading, checking and resampling price data.

Input is a "wide" table: one row per date, one column per index
(``NIFTY IT``, ``NIFTY BANK``, ...), values are index levels.

Everything downstream works on month-end prices, so the last step here is
:func:`to_month_end`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

__all__ = [
    "PriceDataError",
    "load_prices",
    "validate_prices",
    "to_month_end",
]


class PriceDataError(ValueError):
    """Raised when a price table fails a sanity check."""


def load_prices(
    path: str | Path,
    date_col: str | None = None,
    max_ffill: int = 5,
) -> pd.DataFrame:
    """Read a wide price CSV and return a validated DataFrame.

    Lines starting with ``#`` are treated as comments, so a CSV can carry a
    note such as "SIMULATED DATA" at the top.

    Parameters
    ----------
    path:
        CSV file. The date column is the first column unless ``date_col`` says
        otherwise.
    date_col:
        Name of the date column.
    max_ffill:
        Longest run of missing values (in rows) that is forward-filled.
        Longer gaps raise :class:`PriceDataError`.
    """
    raw = pd.read_csv(path, comment="#")
    if raw.empty:
        raise PriceDataError(f"{path}: no rows")
    date_col = date_col or str(raw.columns[0])
    if date_col not in raw.columns:
        raise PriceDataError(f"{path}: no column named {date_col!r}")
    raw[date_col] = pd.to_datetime(raw[date_col])
    prices = raw.set_index(date_col)
    prices.index.name = "date"
    prices.columns = [str(c).strip() for c in prices.columns]
    prices = prices.apply(pd.to_numeric, errors="raise").astype(float)
    return validate_prices(prices, max_ffill=max_ffill)


def validate_prices(prices: pd.DataFrame, max_ffill: int = 5) -> pd.DataFrame:
    """Check a wide price table and return a cleaned copy.

    Rules:

    * the index must be a ``DatetimeIndex`` with no duplicate dates;
    * rows are sorted by date (out-of-order input is sorted, not rejected);
    * prices must be strictly positive;
    * leading NaNs are allowed, because index histories start on different
      dates;
    * after a column's first valid value, gaps of up to ``max_ffill`` rows are
      forward-filled (never back-filled, so no future value leaks backwards);
      anything longer is an error.
    """
    if not isinstance(prices, pd.DataFrame):
        raise PriceDataError("prices must be a DataFrame")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise PriceDataError("index must be a DatetimeIndex")
    if prices.shape[1] == 0:
        raise PriceDataError("no price columns")
    if max_ffill < 0:
        raise PriceDataError("max_ffill must be >= 0")

    dupes = prices.index[prices.index.duplicated()]
    if len(dupes):
        shown = ", ".join(str(d.date()) for d in dupes[:3])
        raise PriceDataError(f"duplicate dates: {shown}")

    out = prices.sort_index().astype(float).copy()

    empty = [c for c in out.columns if out[c].notna().sum() == 0]
    if empty:
        raise PriceDataError(f"columns with no data: {empty}")

    if (out <= 0).any().any():
        bad = [c for c in out.columns if (out[c] <= 0).any()]
        raise PriceDataError(f"non-positive prices in: {bad}")

    if max_ffill > 0:
        out = out.ffill(limit=max_ffill)

    # Anything still missing after the first valid value is a gap we refuse
    # to paper over.
    for col in out.columns:
        series = out[col]
        started = series.notna().cummax()
        holes = series.isna() & started
        if holes.any():
            first = holes.idxmax()
            raise PriceDataError(
                f"{col}: gap longer than {max_ffill} rows starting {first.date()}"
            )
    return out


def to_month_end(prices: pd.DataFrame, drop_incomplete: bool = True) -> pd.DataFrame:
    """Resample to the last available price of each calendar month.

    The returned index is calendar month-ends. A month's value is the last
    observation on or before that month-end, so it never uses a later price.

    Parameters
    ----------
    drop_incomplete:
        If the data stop more than six calendar days before the end of the
        final month, that month is dropped because its "month-end" price is
        really a mid-month price.
    """
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise PriceDataError("index must be a DatetimeIndex")
    monthly = prices.resample("ME").last()
    monthly = monthly.dropna(how="all")
    if drop_incomplete and len(monthly):
        last_obs = prices.index.max()
        month_end = monthly.index[-1]
        if (month_end - last_obs) > pd.Timedelta(days=6):
            monthly = monthly.iloc[:-1]
    monthly.index.name = "date"
    return monthly
