# Paper drift report

Generated: 2026-12-18T13:07:59.220084+00:00
Settled dates: 2024-01-13 .. 2024-01-17 (5 days, 120 hours)

Paper (daily refits, risk-sized, causal) vs backtest (weekly refits, unit size).

Paper PnL/edge cover all settled hours; per-hour ratio and hit-rate gap
are like-for-like on the overlap with the backtest grid.

| book | paper PnL | edge expected | realized | per-hour ratio | hit-rate gap | ov h |
|---|---|---|---|---|---|---|
| linear@1.00 | 504.0 | 360.0 | 1.40 | 1.75 | +0.000 | 120 |

## Feature drift (paper window vs trailing mean)

- lag_price_wk: z=+nan (base nan -> paper nan)
- residual_fc_gw: z=+nan (base nan -> paper nan)

## Flags

- linear@1.00: risk overlay halted 24 hours
