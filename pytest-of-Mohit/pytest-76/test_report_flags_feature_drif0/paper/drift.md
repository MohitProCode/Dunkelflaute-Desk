# Paper drift report

Generated: 2026-12-18T13:07:00.348983+00:00
Settled dates: 2024-02-05 .. 2024-02-07 (3 days, 72 hours)

Paper (daily refits, risk-sized, causal) vs backtest (weekly refits, unit size).

Paper PnL/edge cover all settled hours; per-hour ratio and hit-rate gap
are like-for-like on the overlap with the backtest grid.

| book | paper PnL | edge expected | realized | per-hour ratio | hit-rate gap | ov h |
|---|---|---|---|---|---|---|
| linear@1.00 | 360.0 | 216.0 | 1.67 | 1.67 | +0.000 | 72 |

## Feature drift (paper window vs trailing mean)

- lag_price_wk: z=+nan (base nan -> paper nan)
- residual_fc_gw: z=+5.21 (base 39.96 -> paper 45.14)

## Flags

- feature residual_fc_gw: z=+5.21 vs trailing mean exceeds 2.0
