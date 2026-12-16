import numpy as np
import pandas as pd
import pytest

from sectormomentum.signals import lookback_return, momentum_scores, realised_vol, select_weights

IDX = pd.date_range("2020-01-31", periods=6, freq="ME")
PX = pd.DataFrame({"A": [100.0, 110.0, 115.0, 133.1, 120.0, 150.0]}, index=IDX)


def test_lookback_return_with_skip():
    s = lookback_return(PX, lookback=3, skip=1)["A"]
    assert s.iloc[:4].isna().all()
    # t=4: P[3]/P[0] - 1 ; t=5: P[4]/P[1] - 1
    assert s.iloc[4] == pytest.approx(133.1 / 100 - 1)
    assert s.iloc[5] == pytest.approx(120 / 110 - 1)


def test_lookback_return_no_skip():
    s = lookback_return(PX, lookback=3, skip=0)["A"]
    assert s.iloc[3] == pytest.approx(0.331)
    assert s.iloc[5] == pytest.approx(150 / 115 - 1)


def test_twelve_one_uses_right_prices():
    idx = pd.date_range("2019-12-31", periods=14, freq="ME")
    px = pd.DataFrame({"A": np.arange(100.0, 114.0)}, index=idx)
    s = lookback_return(px, 12, 1)["A"]
    # 12-1 needs 14 month-ends: the score at the 14th uses P[12] / P[0].
    assert s.iloc[:13].isna().all()
    assert s.iloc[13] == pytest.approx(112 / 100 - 1)


def test_vol_adjusted_score_matches_hand_calc():
    score = momentum_scores(PX, lookback=3, skip=1, vol_adjust=True)["A"]
    rets = PX["A"].pct_change().to_numpy()
    window = rets[1:4]  # the three monthly returns inside P[0] -> P[3]
    vol = np.std(window, ddof=1) * np.sqrt(12)
    assert score.iloc[4] == pytest.approx((133.1 / 100 - 1) / vol)


def test_realised_vol_needs_two_months():
    with pytest.raises(ValueError):
        realised_vol(PX, lookback=1, skip=0)


def test_bad_window_rejected():
    with pytest.raises(ValueError):
        lookback_return(PX, lookback=0, skip=0)
    with pytest.raises(ValueError):
        lookback_return(PX, lookback=3, skip=-1)


SCORES = pd.Series({"A": 0.10, "B": 0.30, "C": 0.30, "D": -0.20, "E": np.nan})


def test_top_k_picks_highest_and_breaks_ties_by_column_order():
    w = select_weights(SCORES, top_k=1)
    assert w["B"] == 1.0 and w.drop("B").sum() == 0
    w2 = select_weights(SCORES, top_k=2)
    assert w2[["B", "C"]].tolist() == [0.5, 0.5]
    # reversing the column order flips the tie
    w_rev = select_weights(SCORES[::-1], top_k=1)
    assert w_rev["C"] == 1.0


def test_top_k_excludes_nan_and_weights_sum_to_one():
    w = select_weights(SCORES, top_k=4)
    assert w["E"] == 0.0
    assert w.sum() == pytest.approx(1.0)
    assert (w[["A", "B", "C", "D"]] == 0.25).all()


def test_top_k_larger_than_valid_leaves_cash():
    w = select_weights(pd.Series({"A": 0.1, "B": np.nan}), top_k=2)
    assert w["A"] == 0.5 and w.sum() == 0.5


def test_abs_filter_sends_negative_slots_to_cash():
    w = select_weights(SCORES, top_k=4, abs_filter=True)
    assert w["D"] == 0.0
    assert w.sum() == pytest.approx(0.75)


def test_abs_filter_all_negative_is_all_cash():
    w = select_weights(pd.Series({"A": -0.1, "B": -0.2}), top_k=1, abs_filter=True)
    assert w.sum() == 0.0


def test_score_weighting_is_proportional():
    w = select_weights(pd.Series({"A": 0.1, "B": 0.3, "C": -0.5}), top_k=2, weighting="score")
    assert w["B"] == pytest.approx(0.75)
    assert w["A"] == pytest.approx(0.25)


def test_score_weighting_falls_back_to_equal_when_nothing_positive():
    w = select_weights(pd.Series({"A": -0.1, "B": -0.3}), top_k=2, weighting="score")
    assert w.tolist() == [0.5, 0.5]
