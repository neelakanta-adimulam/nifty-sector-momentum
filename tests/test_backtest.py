import numpy as np
import pandas as pd
import pytest

from sectormomentum.backtest import StrategyConfig, equal_weight_returns, run_backtest
from sectormomentum.data import load_prices, to_month_end

from conftest import make_daily

IDX4 = pd.date_range("2021-01-31", periods=4, freq="ME")


def test_two_period_turnover_and_costs_by_hand():
    px = pd.DataFrame(
        {"A": [100.0, 110.0, 110.0, 110.0], "B": [100.0, 100.0, 120.0, 132.0]}, index=IDX4
    )
    cfg = StrategyConfig(lookback=1, skip=0, top_k=1, cost_bps=10)
    res = run_backtest(px, cfg, market_col=None)

    assert list(res.returns.index) == list(IDX4[2:])
    # Month 3: buy A from cash -> traded 1.0 of NAV, A returns 0%.
    assert res.weights.iloc[0].tolist() == [1.0, 0.0]
    assert res.turnover.iloc[0] == pytest.approx(1.0)
    assert res.costs.iloc[0] == pytest.approx(0.001)
    assert res.returns.iloc[0] == pytest.approx(-0.001)
    # Month 4: sell all A, buy all B -> traded 2.0; B returns +10%.
    assert res.weights.iloc[1].tolist() == [0.0, 1.0]
    assert res.turnover.iloc[1] == pytest.approx(2.0)
    assert res.costs.iloc[1] == pytest.approx(0.002)
    assert res.gross_returns.iloc[1] == pytest.approx(0.10)
    assert res.returns.iloc[1] == pytest.approx(0.998 * 1.10 - 1)


def test_turnover_accounts_for_weight_drift():
    px = pd.DataFrame(
        {
            "A": [100.0, 110.0, 121.0, 121.0],
            "B": [100.0, 105.0, 105.0, 105.0],
            "C": [100.0, 100.0, 110.0, 110.0],
        },
        index=IDX4,
    )
    res = run_backtest(px, StrategyConfig(lookback=1, skip=0, top_k=2, cost_bps=20), market_col=None)
    # Month 3 holds A and B half each: gross = 0.5 * 10% + 0.5 * 0%.
    assert res.gross_returns.iloc[0] == pytest.approx(0.05)
    # Drifted to A = 0.55/1.05, B = 0.5/1.05; target A = C = 0.5 -> traded exactly 1.0.
    assert res.weights.iloc[1].tolist() == [0.5, 0.0, 0.5]
    assert res.turnover.iloc[1] == pytest.approx(1.0)
    assert res.returns.iloc[1] == pytest.approx(-0.002)


def test_costs_strictly_reduce_returns(sample_path):
    monthly = to_month_end(load_prices(sample_path))
    free = run_backtest(monthly, StrategyConfig(cost_bps=0))
    paid = run_backtest(monthly, StrategyConfig(cost_bps=25))
    pd.testing.assert_series_equal(free.returns, free.gross_returns, check_names=False)
    traded = paid.turnover > 0
    assert traded.any()
    assert (paid.returns[traded] < paid.gross_returns[traded]).all()
    assert (paid.returns[~traded] == paid.gross_returns[~traded]).all()
    assert paid.equity.iloc[-1] < free.equity.iloc[-1]


def test_equal_weight_benchmark_math():
    rets = pd.DataFrame({"A": [0.10, -0.05], "B": [0.00, 0.05], "C": [np.nan, 0.30]})
    ew = equal_weight_returns(rets)
    assert ew.iloc[0] == pytest.approx(0.05)  # C has no history yet
    assert ew.iloc[1] == pytest.approx(0.10)


def test_benchmarks_cover_same_periods_and_market_is_not_a_sector(daily):
    monthly = to_month_end(daily)
    res = run_backtest(monthly, StrategyConfig(lookback=6, skip=1, top_k=2))
    assert "NIFTY 50" not in res.weights.columns
    assert list(res.benchmarks.columns) == ["Equal weight", "NIFTY 50"]
    assert res.benchmarks.index.equals(res.returns.index)
    sector_rets = monthly.drop(columns="NIFTY 50").pct_change()
    pd.testing.assert_series_equal(
        res.benchmarks["Equal weight"], sector_rets.mean(axis=1).loc[res.returns.index], check_names=False
    )


def test_weights_sum_to_at_most_one(daily):
    res = run_backtest(to_month_end(daily), StrategyConfig(top_k=3))
    total = res.weights.sum(axis=1) + res.cash_weight
    assert np.allclose(total, 1.0)
    assert (res.weights >= 0).all().all()


def test_abs_filter_moves_to_cash_when_all_scores_negative():
    idx = pd.date_range("2020-01-31", periods=20, freq="ME")
    falling = pd.DataFrame(
        {c: 100 * (0.97 + 0.005 * i) ** np.arange(20) for i, c in enumerate("ABCD")}, index=idx
    )
    cfg = StrategyConfig(lookback=3, skip=1, top_k=2, abs_filter=True, cash_rate=0.06, cost_bps=10)
    res = run_backtest(falling, cfg, market_col=None)
    assert (res.weights == 0).all().all()
    assert (res.turnover == 0).all()
    assert np.allclose(res.returns, 1.06 ** (1 / 12) - 1)
    # Same data without the filter is fully invested.
    plain = run_backtest(falling, cfg.with_(abs_filter=False), market_col=None)
    assert np.allclose(plain.weights.sum(axis=1), 1.0)


@pytest.mark.parametrize(
    "cfg",
    [
        StrategyConfig(),
        StrategyConfig(lookback=3, skip=0, top_k=2, vol_adjust=True),
        StrategyConfig(lookback=6, skip=1, top_k=4, abs_filter=True, weighting="score"),
    ],
    ids=lambda c: c.label(),
)
def test_no_look_ahead(cfg):
    """Changing prices after month-end t must not change anything decided at or before t."""
    daily = make_daily(seed=3)
    base_monthly = to_month_end(daily)
    cutoff = base_monthly.index[36]

    rng = np.random.default_rng(11)
    shocked = daily.copy()
    after = shocked.index > cutoff
    shocks = np.exp(np.cumsum(rng.normal(0, 0.05, size=(after.sum(), daily.shape[1])), axis=0))
    shocked.loc[after] = shocked.loc[after].to_numpy() * shocks

    a = run_backtest(base_monthly, cfg)
    b = run_backtest(to_month_end(shocked), cfg)

    pd.testing.assert_frame_equal(a.target_weights.loc[:cutoff], b.target_weights.loc[:cutoff])
    pd.testing.assert_frame_equal(a.scores.loc[:cutoff], b.scores.loc[:cutoff])
    pd.testing.assert_series_equal(a.returns.loc[:cutoff], b.returns.loc[:cutoff])
    # The month right after the cutoff is held with weights decided at the cutoff,
    # so its weights match even though its returns differ.
    nxt = a.returns.index[a.returns.index > cutoff][0]
    pd.testing.assert_series_equal(a.weights.loc[nxt], b.weights.loc[nxt])
    assert not np.isclose(a.returns.loc[nxt], b.returns.loc[nxt])
    # Sanity: later decisions did change, so the test has teeth.
    assert not a.target_weights.loc[cutoff:].iloc[1:].equals(b.target_weights.loc[cutoff:].iloc[1:])


def test_top_k_above_sector_count_rejected(daily):
    with pytest.raises(ValueError):
        run_backtest(to_month_end(daily), StrategyConfig(top_k=7))
