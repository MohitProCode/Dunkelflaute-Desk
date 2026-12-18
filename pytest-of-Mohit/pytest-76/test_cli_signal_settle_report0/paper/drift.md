# Paper drift report

Generated: 2026-12-18T13:07:00.596491+00:00
Settled dates: 2024-01-13 .. 2024-01-14 (2 days, 48 hours)

Paper (daily refits, risk-sized, causal) vs backtest (weekly refits, unit size).

Paper PnL/edge cover all settled hours; per-hour ratio and hit-rate gap
are like-for-like on the overlap with the backtest grid.

| book | paper PnL | edge expected | realized | per-hour ratio | hit-rate gap | ov h |
|---|---|---|---|---|---|---|
| linear@1.00 | 216.0 | 144.0 | 1.50 | 1.50 | +0.000 | 48 |

## Feature drift (paper window vs trailing mean)

- lag_price_wk: z=+nan (base nan -> paper nan)
- residual_fc_gw: z=+nan (base nan -> paper nan)

## Flags

- none
