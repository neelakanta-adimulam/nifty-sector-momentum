import numpy as np
import pandas as pd
import pytest

from sectormomentum.data import PriceDataError, load_prices, to_month_end, validate_prices


def _frame(values, dates=None):
    dates = dates or pd.date_range("2020-01-01", periods=len(values), freq="D")
    return pd.DataFrame({"A": values}, index=pd.DatetimeIndex(dates))


def test_duplicate_dates_rejected():
    df = _frame([1.0, 2.0, 3.0], ["2020-01-01", "2020-01-02", "2020-01-02"])
    with pytest.raises(PriceDataError, match="duplicate"):
        validate_prices(df)


def test_unsorted_input_is_sorted():
    df = _frame([3.0, 1.0, 2.0], ["2020-01-03", "2020-01-01", "2020-01-02"])
    out = validate_prices(df)
    assert out.index.is_monotonic_increasing
    assert out["A"].tolist() == [1.0, 2.0, 3.0]


def test_short_gap_forward_filled_long_gap_rejected():
    ok = _frame([1.0, np.nan, np.nan, 4.0])
    assert validate_prices(ok, max_ffill=2)["A"].tolist() == [1.0, 1.0, 1.0, 4.0]
    with pytest.raises(PriceDataError, match="gap"):
        validate_prices(ok, max_ffill=1)


def test_leading_nans_allowed_and_not_backfilled():
    df = pd.DataFrame(
        {"A": [1.0, 2.0, 3.0], "B": [np.nan, np.nan, 5.0]},
        index=pd.date_range("2020-01-01", periods=3, freq="D"),
    )
    out = validate_prices(df)
    assert out["B"].isna().sum() == 2


def test_non_positive_prices_rejected():
    with pytest.raises(PriceDataError, match="non-positive"):
        validate_prices(_frame([1.0, 0.0, 2.0]))


def test_month_end_takes_last_price_of_month():
    dates = pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-27", "2020-02-28"])
    df = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0]}, index=dates)
    m = to_month_end(df)
    assert list(m.index) == [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-29")]
    assert m["A"].tolist() == [2.0, 4.0]


def test_incomplete_last_month_dropped():
    dates = pd.to_datetime(["2020-01-31", "2020-02-10"])
    df = pd.DataFrame({"A": [1.0, 2.0]}, index=dates)
    assert len(to_month_end(df)) == 1
    assert len(to_month_end(df, drop_incomplete=False)) == 2


def test_sample_file_loads(sample_path):
    px = load_prices(sample_path)
    assert "NIFTY 50" in px.columns
    assert px.shape[1] == 11
    assert px.index.is_monotonic_increasing
    # Only the late-starting index has leading NaNs; everything else is filled.
    assert px.drop(columns="NIFTY MEDIA").notna().all().all()
