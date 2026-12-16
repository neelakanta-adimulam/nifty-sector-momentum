# Sample data (SIMULATED)

`sector_prices.csv` is **simulated**. It is not real NSE index history and
should not be quoted as such.

* Daily closes on business days, 2010-01-01 to 2024-12-31.
* Ten columns named after Nifty sector indices plus a `NIFTY 50`-like market column.
* Made by `scripts/make_sample_data.py` with a fixed seed: a market factor
  with calm and stressed volatility regimes, sector betas, fat-tailed noise,
  and sector drifts that switch between cold, neutral and hot states.
* `NIFTY MEDIA` starts in March 2011 and about 25 single-day gaps are blank,
  to exercise the loader.

Its job is to show that the code runs end to end. For real numbers, run
`python scripts/fetch_data.py` on your own machine.
