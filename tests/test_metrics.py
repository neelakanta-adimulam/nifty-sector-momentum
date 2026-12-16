import math

import numpy as np
import pandas as pd
import pytest

from sectormomentum import metrics as m
from sectormomentum.backtest import StrategyConfig, run_backtest
from sectormomentum.data import load_prices, to_month_end


def test_cagr_constant_return():
    r = pd.Series([0.01] * 24)
    assert m.cagr(r) == pytest.approx(1.01**12 - 1)


def test_cagr_doubling_over_three_years():
    r = pd.Series([2 ** (1 / 36) - 1] * 36)
    assert m.cagr(r) == pytest.approx(2 ** (1 / 3) - 1)


def test_vol_and_sharpe_on_alternating_series():
    r = pd.Series([0.03, -0.01] * 12)  # mean 1%, sample sd known
    sd = np.std(r.to_numpy(), ddof=1)
    assert m.ann_vol(r) == pytest.approx(sd * math.sqrt(12))
    assert m.sharpe(r) == pytest.approx(0.01 / sd * math.sqrt(12))


def test_sharpe_with_risk_free():
    r = pd.Series([0.03, -0.01] * 12)
    rf_m = 1.06 ** (1 / 12) - 1
    sd = np.std(r.to_numpy(), ddof=1)
    assert m.sharpe(r, rf=0.06) == pytest.approx((0.01 - rf_m) / sd * math.sqrt(12))


def test_sharpe_nan_when_flat():
    assert math.isnan(m.sharpe(pd.Series([0.01] * 12)))


def test_sortino_hand_calc():
    r = pd.Series([0.04, -0.02, 0.01, -0.01])
    downside = math.sqrt((0.02**2 + 0.01**2) / 4)
    assert m.sortino(r) == pytest.approx(r.mean() / downside * math.sqrt(12))


def test_max_drawdown_and_calmar():
    r = pd.Series([0.10, -0.50, 0.20])  # equity 1.1, 0.55, 0.66
    assert m.max_drawdown(r) == pytest.approx(-0.5)
    assert m.calmar(r) == pytest.approx(m.cagr(r) / 0.5)


def test_drawdown_counts_first_month_loss():
    assert m.max_drawdown(pd.Series([-0.1, 0.05])) == pytest.approx(-0.1)


def test_hit_rate():
    a = pd.Series([0.02, 0.01, -0.01, 0.00])
    b = pd.Series([0.01, 0.02, -0.02, 0.00])
    assert m.hit_rate(a, b) == pytest.approx(0.5)


def test_cost_drag_zero_without_costs():
    r = pd.Series([0.01, 0.02, -0.01])
    assert m.cost_drag(r, r) == 0.0


def test_summary_table_shape(sample_path):
    res = run_backtest(to_month_end(load_prices(sample_path)), StrategyConfig())
    t = m.summary_table(res)
    assert list(t.columns) == ["Strategy", "Equal weight", "NIFTY 50"]
    assert t.loc["CAGR", "Strategy"] == pytest.approx(m.cagr(res.returns))
    assert t.loc["Cost drag (p.a.)", "Strategy"] > 0
    text = m.format_table(t)
    assert "Sharpe" in text and "%" in text
