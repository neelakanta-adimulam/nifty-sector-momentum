"""Monthly sector rotation backtest.

Timing, which is the whole point of this module:

* At the close of month-end ``t`` we know prices up to ``t``.
* Scores and target weights are computed from those prices only.
* We trade at that close and pay costs on the trade.
* The new weights earn the returns of month ``t + 1``.

So the weight row dated ``t`` (``BacktestResult.target_weights``) can only
change if prices on or before ``t`` change. The tests check exactly that by
perturbing prices after ``t``.

Everything in :class:`BacktestResult` that is a time series of returns is
indexed by the month whose return it is (the "period"), so ``returns``,
``weights``, ``turnover`` and ``costs`` all line up row by row.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .signals import Weighting, momentum_scores, select_weights

__all__ = [
    "StrategyConfig",
    "BacktestResult",
    "target_weights",
    "run_backtest",
    "equal_weight_returns",
    "DEFAULT_MARKET",
]

DEFAULT_MARKET = "NIFTY 50"
MONTHS_PER_YEAR = 12


@dataclass(frozen=True)
class StrategyConfig:
    """Settings for one strategy run.

    Attributes
    ----------
    lookback, skip:
        Momentum window in months (score = return from ``t-skip-lookback``
        to ``t-skip``).
    top_k:
        Number of sectors held.
    weighting:
        ``"equal"`` or ``"score"`` (see :func:`select_weights`).
    vol_adjust:
        Rank on return divided by realised volatility.
    abs_filter:
        Only hold sectors with a positive score; empty slots go to cash.
    cash_rate:
        Annual rate earned on cash, e.g. 0.065 for a rough T-bill yield.
    cost_bps:
        One-way cost in basis points per unit of traded notional. Buying
        10% of NAV costs ``0.10 * cost_bps / 1e4`` of NAV, and so does
        selling it.
    """

    lookback: int = 12
    skip: int = 1
    top_k: int = 3
    weighting: Weighting = "equal"
    vol_adjust: bool = False
    abs_filter: bool = False
    cash_rate: float = 0.0
    cost_bps: float = 10.0

    def label(self) -> str:
        """Short human-readable name, e.g. ``12-1 top3``."""
        bits = [f"{self.lookback}-{self.skip}", f"top{self.top_k}"]
        if self.vol_adjust:
            bits.append("voladj")
        if self.abs_filter:
            bits.append("abs")
        if self.weighting == "score":
            bits.append("scorew")
        return " ".join(bits)

    def with_(self, **changes: object) -> "StrategyConfig":
        """Copy with some fields changed."""
        return replace(self, **changes)  # type: ignore[arg-type]


@dataclass
class BacktestResult:
    """Output of :func:`run_backtest`.

    Period-indexed (one row per month of returns):

    ``returns``          net strategy return
    ``gross_returns``    return before costs
    ``weights``          sector weights held during the month
    ``cash_weight``      cash held during the month
    ``turnover``         traded notional / NAV at the start of the month
                         (buys plus sells, so a full switch is 2.0)
    ``costs``            fraction of NAV paid in costs at that trade
    ``benchmarks``       DataFrame: ``Equal weight`` and the market column

    Decision-indexed (one row per month-end where a decision was made):

    ``scores``           momentum scores
    ``target_weights``   weights chosen at that month-end
    """

    config: StrategyConfig
    returns: pd.Series
    gross_returns: pd.Series
    weights: pd.DataFrame
    cash_weight: pd.Series
    turnover: pd.Series
    costs: pd.Series
    benchmarks: pd.DataFrame
    scores: pd.DataFrame
    target_weights: pd.DataFrame
    sectors: list[str] = field(default_factory=list)

    @property
    def equity(self) -> pd.Series:
        """Growth of 1 unit, net of costs."""
        return (1.0 + self.returns).cumprod()

    @property
    def gross_equity(self) -> pd.Series:
        """Growth of 1 unit before costs."""
        return (1.0 + self.gross_returns).cumprod()

    @property
    def benchmark_equity(self) -> pd.DataFrame:
        """Growth of 1 unit for each benchmark."""
        return (1.0 + self.benchmarks).cumprod()

    def holdings(self) -> pd.DataFrame:
        """Boolean table: True where a sector is held during a month."""
        return self.weights > 0


def equal_weight_returns(sector_returns: pd.DataFrame) -> pd.Series:
    """Equal-weight all sectors that have a return that month.

    Rebalanced back to equal weights every month, no costs. Sectors whose
    history has not started yet are simply left out of the average.
    """
    return sector_returns.mean(axis=1, skipna=True)


def target_weights(monthly_sectors: pd.DataFrame, config: StrategyConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Scores and chosen weights for every month-end.

    Returns ``(scores, weights, ready)`` where ``ready`` is True on month-ends
    with at least ``top_k`` valid scores. Before the first ready date the
    strategy does not trade.
    """
    scores = momentum_scores(
        monthly_sectors,
        lookback=config.lookback,
        skip=config.skip,
        vol_adjust=config.vol_adjust,
    )
    rows = [
        select_weights(scores.loc[d], config.top_k, config.weighting, config.abs_filter)
        for d in scores.index
    ]
    weights = pd.DataFrame(rows, index=scores.index, columns=scores.columns).astype(float)
    ready = scores.notna().sum(axis=1) >= config.top_k
    weights.loc[~ready] = 0.0
    return scores, weights, ready


def run_backtest(
    monthly_prices: pd.DataFrame,
    config: StrategyConfig | None = None,
    market_col: str | None = DEFAULT_MARKET,
) -> BacktestResult:
    """Run the rotation strategy on month-end prices.

    Parameters
    ----------
    monthly_prices:
        Month-end prices (see :func:`sectormomentum.data.to_month_end`).
        Every column except ``market_col`` is treated as a sector.
    config:
        Strategy settings. Defaults to 12-1, top 3, 10 bps.
    market_col:
        Optional column used only as a benchmark. Ignored if missing.

    Returns
    -------
    BacktestResult
    """
    config = config or StrategyConfig()
    if config.cost_bps < 0:
        raise ValueError("cost_bps must be >= 0")
    if not monthly_prices.index.is_monotonic_increasing:
        raise ValueError("monthly_prices must be sorted by date")

    has_market = market_col is not None and market_col in monthly_prices.columns
    sectors = [c for c in monthly_prices.columns if not (has_market and c == market_col)]
    if config.top_k > len(sectors):
        raise ValueError(f"top_k={config.top_k} but only {len(sectors)} sectors")

    sector_px = monthly_prices[sectors]
    scores, decided, ready = target_weights(sector_px, config)
    sector_rets = sector_px.pct_change(fill_method=None)

    ready_dates = ready[ready].index
    if len(ready_dates) == 0:
        raise ValueError("not enough history for even one decision")
    first_decision = monthly_prices.index.get_loc(ready_dates[0])
    periods = monthly_prices.index[first_decision + 1 :]
    if len(periods) == 0:
        raise ValueError("no month left to trade after the warm-up")

    # Plain numpy from here: the decision row for period i is row i-1.
    w_dec = decided.to_numpy()
    r_all = sector_rets.to_numpy()
    cost_rate = config.cost_bps / 1e4
    cash_r = (1.0 + config.cash_rate) ** (1.0 / MONTHS_PER_YEAR) - 1.0

    n, k = len(periods), len(sectors)
    w_held = np.zeros((n, k))
    cash_w = np.zeros(n)
    gross = np.zeros(n)
    net = np.zeros(n)
    turnover = np.zeros(n)
    costs = np.zeros(n)

    drifted = np.zeros(k)  # weights just before the trade; we start in cash
    for i in range(n):
        row = first_decision + 1 + i  # period row in the monthly table
        w = w_dec[row - 1]  # decided at the previous month-end
        r = r_all[row]
        if np.any(np.isnan(r[w > 0])):
            bad = [sectors[j] for j in np.where((w > 0) & np.isnan(r))[0]]
            raise ValueError(f"missing return for held sector(s) {bad} in {periods[i].date()}")
        r = np.where(np.isnan(r), 0.0, r)

        trade = np.abs(w - drifted).sum()
        cost = trade * cost_rate
        c = 1.0 - w.sum()
        g = float(w @ r + c * cash_r)

        w_held[i] = w
        cash_w[i] = c
        turnover[i] = trade
        costs[i] = cost
        gross[i] = g
        net[i] = (1.0 - cost) * (1.0 + g) - 1.0

        # Let the weights drift with the month's returns before the next trade.
        drifted = w * (1.0 + r) / (1.0 + g) if (1.0 + g) > 0 else np.zeros(k)

    bench = pd.DataFrame(index=periods)
    bench["Equal weight"] = equal_weight_returns(sector_rets.loc[periods])
    if has_market:
        bench[market_col] = monthly_prices[market_col].pct_change(fill_method=None).loc[periods]

    return BacktestResult(
        config=config,
        returns=pd.Series(net, index=periods, name="Strategy"),
        gross_returns=pd.Series(gross, index=periods, name="Strategy (gross)"),
        weights=pd.DataFrame(w_held, index=periods, columns=sectors),
        cash_weight=pd.Series(cash_w, index=periods, name="Cash"),
        turnover=pd.Series(turnover, index=periods, name="Turnover"),
        costs=pd.Series(costs, index=periods, name="Costs"),
        benchmarks=bench,
        scores=scores,
        target_weights=decided,
        sectors=list(sectors),
    )
