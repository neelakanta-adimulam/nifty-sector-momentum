"""Momentum scores and the rule that turns scores into weights.

All functions take month-end prices. A score dated ``t`` only uses prices
dated ``t`` or earlier. That is the first half of the no-look-ahead
guarantee; :mod:`sectormomentum.backtest` supplies the second half by
applying weights decided at ``t`` to the returns of month ``t + 1``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

__all__ = [
    "PRESETS",
    "lookback_return",
    "realised_vol",
    "momentum_scores",
    "select_weights",
]

#: Common lookback/skip pairs, written the way practitioners say them.
PRESETS: dict[str, tuple[int, int]] = {
    "12-1": (12, 1),
    "6-1": (6, 1),
    "3-0": (3, 0),
}

MONTHS_PER_YEAR = 12

Weighting = Literal["equal", "score"]


def _check_window(lookback: int, skip: int) -> None:
    if int(lookback) != lookback or lookback < 1:
        raise ValueError("lookback must be a positive integer (months)")
    if int(skip) != skip or skip < 0:
        raise ValueError("skip must be a non-negative integer (months)")


def lookback_return(monthly: pd.DataFrame, lookback: int, skip: int) -> pd.DataFrame:
    r"""Total return over ``lookback`` months, ending ``skip`` months ago.

    .. math:: R_t = \frac{P_{t-s}}{P_{t-s-L}} - 1

    With the classic 12-1 setting the score at the end of December uses the
    price at the end of November divided by the price at the end of the
    previous November. The most recent month is left out because one-month
    returns tend to reverse.
    """
    _check_window(lookback, skip)
    return monthly.shift(skip) / monthly.shift(skip + lookback) - 1.0


def realised_vol(monthly: pd.DataFrame, lookback: int, skip: int) -> pd.DataFrame:
    """Annualised volatility of monthly returns inside the same window.

    Uses the ``lookback`` monthly returns that make up
    :func:`lookback_return`, i.e. months ``t-s-L+1`` to ``t-s``.
    Needs ``lookback >= 2``.
    """
    _check_window(lookback, skip)
    if lookback < 2:
        raise ValueError("volatility needs lookback >= 2")
    rets = monthly.pct_change(fill_method=None)
    vol = rets.rolling(lookback, min_periods=lookback).std(ddof=1)
    return vol.shift(skip) * np.sqrt(MONTHS_PER_YEAR)


def momentum_scores(
    monthly: pd.DataFrame,
    lookback: int = 12,
    skip: int = 1,
    vol_adjust: bool = False,
) -> pd.DataFrame:
    """Momentum score per sector and month-end.

    Parameters
    ----------
    monthly:
        Month-end prices, one column per sector.
    lookback, skip:
        Window length and gap in months (12-1, 6-1 and 3-0 are common).
    vol_adjust:
        If True, divide the lookback return by the realised volatility over
        the same window. This is a crude risk-adjusted momentum: a 20% move
        in a calm sector ranks above a 20% move in a wild one.

    Returns
    -------
    DataFrame of the same shape. NaN where there is not enough history.
    """
    score = lookback_return(monthly, lookback, skip)
    if vol_adjust:
        vol = realised_vol(monthly, lookback, skip)
        score = score / vol
        score = score.replace([np.inf, -np.inf], np.nan)
    return score


def select_weights(
    scores: pd.Series,
    top_k: int,
    weighting: Weighting = "equal",
    abs_filter: bool = False,
) -> pd.Series:
    """Turn one month's scores into portfolio weights.

    Rules, in order:

    1. Sectors with a NaN score are not eligible.
    2. Rank by score, highest first. Ties are broken by column order (a
       stable sort), so results never depend on hash order or luck.
    3. Keep the top ``top_k``. Each slot is worth ``1 / top_k`` of capital.
    4. With ``abs_filter`` on, a slot only goes to a sector whose score is
       strictly positive. Empty slots sit in cash.
    5. ``weighting="score"`` re-splits the invested capital in proportion to
       each chosen sector's positive score. If no chosen score is positive it
       falls back to equal weights.

    The returned weights cover the sectors only; ``1 - weights.sum()`` is the
    cash weight.
    """
    if int(top_k) != top_k or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if weighting not in ("equal", "score"):
        raise ValueError("weighting must be 'equal' or 'score'")

    weights = pd.Series(0.0, index=scores.index)
    valid = scores.dropna()
    if valid.empty:
        return weights

    ranked = valid.sort_values(ascending=False, kind="mergesort")
    chosen = ranked.iloc[: int(top_k)]
    if abs_filter:
        chosen = chosen[chosen > 0]
    if chosen.empty:
        return weights

    invested = len(chosen) / top_k
    if weighting == "score":
        positive = chosen.clip(lower=0.0)
        total = positive.sum()
        if total > 0:
            weights[chosen.index] = invested * positive / total
            return weights
    weights[chosen.index] = 1.0 / top_k
    return weights
