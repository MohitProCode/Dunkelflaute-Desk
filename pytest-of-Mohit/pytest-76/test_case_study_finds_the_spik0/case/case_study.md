# Case study: highest tradeable 72h residual-load stretch

Window (UTC): 2024-01-05 06:00:00+00:00 .. 2024-01-08 05:00:00+00:00 (72 hours).
Discovery: ranked 72h rolling means of actual residual load over all hours,
restricted to windows fully covered by backtest trades (so the physics and
the PnL describe the same hours).

## What the data show

- Mean residual load: 57.85 GW; peak
  70.94 GW at 2024-01-07 17:00:00+00:00.
- Mean temperature (day-0 vintage, DE average): 5.2 C.
- Day-ahead price: mean 116.7 EUR/MWh, max
  137.5 EUR/MWh.
- Clean spark spread from gold_spark_spread (window-mean TTF 40.0, EUA 70.0):
  mean 18.1 EUR/MWh, min -31.7 EUR/MWh.
- Merit-order fit (all hours): price = 30.45 +
  1.492 x residual (SE 0.010,
  R2 0.984, n=288).

## Forecast vintage vs actual

Mean absolute forecast error of residual load over the window:
0.46 GW
(baseline over all hours:
see `D:\Real-Projects\dunkelflaute-desk\pytest-of-Mohit\pytest-76\test_case_study_finds_the_spik0\case/` full-sample diagnostics).

## Hypothetical trade

Linear model at 1.50 EUR/MWh cost: linear-model trades unavailable (run_backtests first).

## Invalidation conditions

1. If the merit-order slope is re-estimated excluding this window and moves by
   more than 2 SE, the episode is an outlier, not a regime.
2. If the day-ahead forecast error over the window is inside the full-sample
   interquartile range, there was no tradeable surprise.
3. If the window PnL (nan EUR) turns negative after doubling the
   cost assumption, the trade is cost-fragile.

![episode](case_study_episode.png)
