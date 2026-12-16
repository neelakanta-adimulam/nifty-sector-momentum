import numpy as np
import pandas as pd
import pytest

from sectormomentum.backtest import StrategyConfig
from sectormomentum.data import to_month_end
from sectormomentum.robustness import block_bootstrap, grid_pivot, parameter_grid, split_test

from conftest import make_daily


@pytest.fixture(scope="module")
def monthly():
    return to_month_end(make_daily(n_sectors=6, years=8, seed=5))


def test_grid_shape_and_common_window(monthly):
    g = parameter_grid(monthly)
    assert len(g) == 4 * 5 * 2
    assert set(g["lookback"]) == {3, 6, 9, 12}
    assert set(g["top_k"]) == {1, 2, 3, 4, 5}
    assert set(g["skip"]) == {0, 1}
    assert g["months"].nunique() == 1  # every setting judged on the same months
    piv = grid_pivot(g, "sharpe", skip=1)
    assert piv.shape == (4, 5)
    assert list(piv.index) == [3, 6, 9, 12]


def test_grid_respects_custom_axes(monthly):
    g = parameter_grid(monthly, lookbacks=(6,), top_ks=(1, 2), skips=(1,), base=StrategyConfig(cost_bps=0))
    assert len(g) == 2


def test_split_test_reports_out_of_sample(monthly):
    s = split_test(monthly, split=0.5)
    assert s.chosen.lookback in (3, 6, 9, 12)
    assert len(s.in_sample) == len(s.out_sample) == 40
    best_in = s.in_sample["sharpe"].max()
    assert s.chosen_in_sample == pytest.approx(best_in)
    assert 0.0 <= s.oos_rank_pct <= 1.0
    assert "out-of-sample" in s.describe()


def test_block_bootstrap_basic_properties():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2010-01-31", periods=120, freq="ME")
    strat = pd.Series(rng.normal(0.01, 0.04, 120), index=idx)
    bench = pd.Series(rng.normal(0.008, 0.04, 120), index=idx)
    b1 = block_bootstrap(strat, bench, block=6, n_boot=2000, seed=1)
    b2 = block_bootstrap(strat, bench, block=6, n_boot=2000, seed=1)
    assert b1.point == pytest.approx(((strat - bench).mean()) * 12)
    assert b1.lower < b1.point < b1.upper
    assert b1.lower == b2.lower and b1.upper == b2.upper  # seeded
    assert len(b1.samples) == 2000


def test_block_bootstrap_constant_excess_has_no_width():
    idx = pd.date_range("2010-01-31", periods=24, freq="ME")
    strat = pd.Series(0.02, index=idx)
    bench = pd.Series(0.01, index=idx)
    b = block_bootstrap(strat, bench, block=3, n_boot=200)
    assert b.lower == pytest.approx(0.12) and b.upper == pytest.approx(0.12)
    assert b.prob_positive == 1.0
