# nifty-sector-momentum

A sector rotation backtest for Nifty sector indices: momentum ranking, monthly rebalancing, trading costs and a robustness grid, with no look-ahead.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-F5A524.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-2eb961.svg)](LICENSE)
[![CI](https://github.com/neelakanta-adimulam/nifty-sector-momentum/actions/workflows/ci.yml/badge.svg)](https://github.com/neelakanta-adimulam/nifty-sector-momentum/actions/workflows/ci.yml)
[![tests: pytest](https://img.shields.io/badge/tests-pytest-5a8cf2.svg)](tests/)

![Equity curve of the momentum strategy against equal weight, drawn month by month, with the sectors held each month lighting up below](assets/hero.gif)

<sub>The hero runs on simulated data. It shows what the tool draws, not how Nifty sectors behaved.</sub>

> "If it only works at one setting, it doesn't work."

That line is the reason this repo exists. A momentum backtest is easy to write and easy to fool yourself with. So the backtest here is only half the code. The other half tries to break it.

## What it does

- Ranks Nifty sector indices by momentum: total return over the last *L* months, skipping the most recent *S* months (12-1, 6-1 and 3-0 built in, any pair allowed).
- Optional volatility-adjusted momentum (return divided by realised volatility) and an absolute-momentum filter that parks a slot in cash when a sector's score is negative.
- Rebalances monthly into the top *k* sectors, equal or score weighted. Weights decided at month-end *t* earn the returns of month *t + 1*, and a test perturbs future prices to prove nothing leaks backwards.
- Charges costs in basis points on actual turnover, including the drift of weights between rebalances, and reports the cost drag.
- Compares against an equal-weight basket of all sectors and the NIFTY 50.
- Robustness checks: a 40-setting grid (lookback x top-k x skip) on one common window, a split-sample test that picks on the first half and judges on the second, and a block bootstrap of excess returns.
- Dark, consistent charts and a small CLI.

## Quick start

```bash
git clone https://github.com/neelakanta-adimulam/nifty-sector-momentum
cd nifty-sector-momentum
pip install -e .
```

```python
from sectormomentum import StrategyConfig, load_prices, to_month_end, run_backtest, summary_table, format_table

monthly = to_month_end(load_prices("data/sample/sector_prices.csv"))
cfg = StrategyConfig(lookback=12, skip=1, top_k=3, cost_bps=10)
result = run_backtest(monthly, cfg)

print(format_table(summary_table(result)))
print(result.weights.iloc[-1][lambda w: w > 0])
```

Output on the bundled **simulated** data:

```text
                            Strategy  Equal weight      NIFTY 50
CAGR                           11.1%         11.8%         10.6%
Volatility                     23.3%         19.4%         16.9%
Sharpe                          0.57          0.67          0.68
Sortino                         1.01          1.22          1.27
Max drawdown                  -31.4%        -29.2%        -16.8%
Calmar                          0.35          0.41          0.63
Hit rate vs EW                 56.0%             -         47.6%
Avg turnover / month             47%             -             -
Cost drag (p.a.)                0.6%             -             -
NIFTY BANK        0.333333
NIFTY REALTY      0.333333
NIFTY PSU BANK    0.333333
Name: 2024-12-31 00:00:00, dtype: float64
```

Yes, the textbook 12-1 setting trails equal weight here. That is fine. The data is simulated, and the point of the run is that every number is computed honestly.

The same from the command line:

```bash
sectormomentum run data/sample/sector_prices.csv --lookback 12 --skip 1 --top 3 --cost-bps 10
sectormomentum grid data/sample/sector_prices.csv --cost-bps 10
```

`run` also prints a bootstrap band and the latest signal:

```text
Vs equal weight: Mean excess vs benchmark +0.2% a year, 90% band [-3.6%, +4.1%], share of resamples above zero 54% (block = 12 months)
Latest signal (31 Dec 2024): BANK 33%, REALTY 33%, PSU BANK 33%
```

`grid` prints a table per skip value and then the split-sample test (trimmed):

```text
sharpe, skip = 1  (rows: lookback months, columns: sectors held)
         top1     top2     top3     top4     top5
L=3      0.82     0.71     0.60     0.57     0.61
L=6      0.60     0.58     0.66     0.66     0.65
L=9      0.59     0.66     0.68     0.66     0.60
L=12     0.43     0.57     0.57     0.66     0.67

Spread of sharpe across 40 settings: min 0.39, median 0.58, max 0.82
Settings that beat equal weight on CAGR: 48%

Split at 2018-01-31. Best in-sample setting by sharpe: 3-1 top2
  in-sample sharpe:        0.51
  out-of-sample sharpe:    0.94  (beats 72% of the grid out of sample)
  grid median out of sample:   0.88
  equal weight out of sample:  0.83
```

Other flags: `--vol-adjust`, `--abs-filter`, `--cash-rate 0.065`, `--weighting score`, `--market none`. Run `sectormomentum run -h` for the full list.

## Output gallery

All four come from `python examples/make_readme_assets.py`, on simulated data.

| | |
|---|---|
| ![Equity curves](assets/equity.png) | ![Holdings heatmap](assets/holdings.png) |
| Growth of 1 for the strategy, equal weight and NIFTY 50, log scale. | Which sectors were held each month. Saffron means held. |
| ![Robustness grid](assets/grid_sharpe.png) | ![Rolling excess return](assets/rolling_excess.png) |
| Sharpe for every lookback, top-k and skip. Look for a plateau, not a peak. | Rolling 12-month return minus equal weight, with the bootstrap band for the average. |

A drawdown chart (`assets/drawdown.png`) is produced as well.

## How it works

**Score.** For sector $i$ at month-end $t$, with lookback $L$ and skip $S$:

$$\text{MOM}_{i,t} = \frac{P_{i,\,t-S}}{P_{i,\,t-S-L}} - 1$$

Skipping the latest month is the usual fix for short-term reversal. The volatility-adjusted version divides by the annualised standard deviation of the same $L$ monthly returns, $\hat\sigma_{i,t} = \sqrt{12}\,\mathrm{sd}(r_{i,\,t-S-L+1}, \dots, r_{i,\,t-S})$.

**Selection.** Rank the sectors with a valid score, keep the top $k$, give each slot $1/k$. Ties go to the earlier column, so results are deterministic. With the absolute filter on, a slot only goes to a sector with $\text{MOM}_{i,t} > 0$; otherwise it sits in cash earning `cash_rate`. Score weighting splits the invested capital in proportion to positive scores.

**Timing.** Weights $w_t$ use prices up to $t$ only. They earn next month's returns:

$$r^{\text{gross}}_{t+1} = \sum_i w_{i,t}\, r_{i,t+1} + \Big(1 - \sum_i w_{i,t}\Big)\, r^{\text{cash}}$$

This is enforced by construction (the period loop reads row $t$ of the weights and row $t+1$ of the returns) and checked by a test that scrambles every price after $t$ and confirms nothing dated $t$ or earlier moves.

**Costs.** Between rebalances the weights drift: $\tilde w_{i,t+1} = w_{i,t}(1 + r_{i,t+1}) / (1 + r^{\text{gross}}_{t+1})$. Turnover at the next rebalance is the traded notional, buys plus sells:

$$\tau_{t+1} = \sum_i \left| w_{i,t+1} - \tilde w_{i,t+1} \right|$$

so a full switch from one sector to another is $\tau = 2$. With a one-way cost $c$ (bps / 10,000), the net return is $(1 - c\,\tau)(1 + r^{\text{gross}}) - 1$. The first month pays for buying in from cash.

**Metrics.** Monthly data, 12 periods a year, applied the same way everywhere. CAGR $= \big(\prod_t (1 + r_t)\big)^{12/n} - 1$. Sharpe $= \sqrt{12}\;\overline{x} / s_x$ with $x = r - r_f$. Sortino uses the downside deviation $\sqrt{\tfrac1n \sum \min(x_t, 0)^2}$ over all months. Max drawdown counts the starting capital as a peak. Calmar is CAGR over $|\text{MDD}|$. Hit rate is the share of months the strategy beats equal weight. Cost drag is gross CAGR minus net CAGR.

**Robustness.**

- *Grid.* Lookback $\{3, 6, 9, 12\}$ x top-k $\{1..5\}$ x skip $\{0, 1\}$. Every setting is scored on the same months, starting when the slowest one can trade, so short lookbacks do not get a longer sample. A good result is a broad plateau. A single bright cell is a warning.
- *Split sample.* Pick the best setting on the first half, then report that exact setting on the second half, next to the grid median and equal weight. In the run above the in-sample winner (3-1 top2) was not the full-sample winner (3-1 top1), which is the normal state of affairs.
- *Block bootstrap.* Resample the monthly excess returns over equal weight in 12-month blocks (circular), 5,000 times, and read off a 90% band for the average annual excess. Blocks keep runs of good and bad months together.

**Limits, honestly.**

- Sector indices are not directly tradable. You would hold ETFs or index funds, with tracking error and fees, and not every sector has a liquid one.
- Trades happen at the same month-end close that produced the signal. In practice you trade a day later. The skip month mostly absorbs this for 12-1 and 6-1; 3-0 is more exposed.
- Costs are a flat bps rate. No market impact, no bid-ask modelling, no taxes (STT, short-term capital gains on monthly churn), no stamp duty.
- Yahoo sector series are price indices, so dividends are missing.
- The equal-weight benchmark is costless, which flatters it a little. That is deliberate: better to handicap the strategy.
- 40 settings is 40 tries. The best cell is biased upwards, which is why the split test and the median matter more than the max.
- The bootstrap assumes the past distribution of excess returns is a fair guide. Regime changes break that.

## Project layout

```text
nifty-sector-momentum/
├── src/sectormomentum/
│   ├── data.py          load, validate, forward-fill limits, month-end resample
│   ├── signals.py       lookback return, vol adjustment, top-k selection
│   ├── backtest.py      StrategyConfig, run_backtest, costs, turnover, benchmarks
│   ├── metrics.py       CAGR, vol, Sharpe, Sortino, drawdown, Calmar, hit rate
│   ├── robustness.py    parameter grid, split-sample test, block bootstrap
│   ├── plotting.py      theme and charts
│   └── cli.py           `sectormomentum run` / `sectormomentum grid`
├── tests/               pytest suite
├── examples/
│   ├── quickstart.py
│   ├── robustness_report.py
│   └── make_readme_assets.py   regenerates everything in assets/
├── scripts/
│   ├── make_sample_data.py     simulated sample data
│   └── fetch_data.py           real data via yfinance (run locally)
├── data/sample/         simulated sector_prices.csv + README
├── assets/              README images and hero GIF
└── .github/workflows/ci.yml
```

## Data

**The bundled data is simulated.** `data/sample/sector_prices.csv` comes from `scripts/make_sample_data.py`: daily prices for 2010 to 2024, ten columns named after Nifty sector indices plus a NIFTY 50-like market column. The model is a market factor with calm and stressed volatility regimes, sector betas, fat-tailed noise, and sector drifts that switch between cold, neutral and hot states so there is some mild, persistent trend to find. `NIFTY MEDIA` starts later and a few days are blank, to exercise the loader.

Results on simulated data prove the code works. They do not prove the strategy works. To find out whether sector momentum holds up in India, run it on real data:

```bash
pip install yfinance
python scripts/fetch_data.py
sectormomentum run data/real/sector_prices.csv
sectormomentum grid data/real/sector_prices.csv
```

The script uses Yahoo tickers `^CNXIT`, `^NSEBANK`, `^CNXFMCG`, `^CNXPHARMA`, `^CNXAUTO`, `^CNXMETAL`, `^CNXENERGY`, `^CNXREALTY`, `^CNXMEDIA`, `^CNXPSUBANK` and `^NSEI`. Check them before you trust the output: symbols change, some series are patchy, and index histories start on different dates. Any wide CSV with a date column and one column per index works, including data exported from NSE.

## Tests

```bash
pip install -e .[dev]
pytest -q
```

52 tests. They check:

- **No look-ahead:** perturbing every price after month-end $t$ leaves all scores, weights and returns at or before $t$ unchanged (three configurations, including vol-adjusted and absolute filter).
- Signal arithmetic on hand-built series, including the 12-1 indexing and the vol-adjusted score.
- Top-k selection, tie handling, NaN scores, score weighting, and the absolute filter going fully to cash when every score is negative.
- Turnover and costs on a hand-worked two-period example, and a second one where weight drift matters.
- Costs strictly reduce returns; zero costs leave them untouched.
- Equal-weight benchmark maths, metrics against closed-form values, grid shape and common window, split-sample and bootstrap behaviour, data validation, the CLI, and that every chart builds with its simulated-data footnote.

## Disclaimer

Educational project. Not investment advice. Backtests, especially on simulated data, say nothing reliable about future returns.

---

Built by Neelakanta Adimulam · [neelakanta.in](https://neelakanta.in) · [LinkedIn](https://www.linkedin.com/in/neelakanta-adimulam)
