from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample" / "sector_prices.csv"


def make_daily(n_sectors: int = 6, years: int = 6, seed: int = 0, market: bool = True) -> pd.DataFrame:
    """Small random-walk price table for tests (independent of the sample file)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=252 * years)
    rets = rng.normal(0.0004, 0.012, size=(len(dates), n_sectors))
    rets += rng.normal(0, 0.0004, size=(1, n_sectors))  # some persistent drift differences
    px = 100 * np.exp(np.cumsum(rets, axis=0))
    df = pd.DataFrame(px, index=dates, columns=[f"S{i}" for i in range(n_sectors)])
    if market:
        df["NIFTY 50"] = df.mean(axis=1)
    return df


@pytest.fixture
def daily() -> pd.DataFrame:
    return make_daily()


@pytest.fixture
def sample_path() -> Path:
    return SAMPLE
