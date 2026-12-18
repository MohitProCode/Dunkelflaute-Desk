# Limitations

Honest accounting of what this project cannot do (yet). The standing section is
current; the per-phase notes are history.

## At a glance

| # | Limitation | In short |
|---|---|---|
| 1 | Two pipelines | Synthetic validates machinery, not an edge; label every number |
| 2 | TTF/EUA stopgap | Indicative spreads, not settlement grade; needs the licensed EEX/ICE feed |
| 3 | Proxy prices | Constants for plumbing only; any PnL on them is meaningless |
| 4 | Publication assumptions | 12:00 CET forecasts + 7-day embargo are assumed, not observed |
| 5 | Storage norm | 28-day trailing median, not climatology; adapts too fast |
| 6 | Weather detail | Single values, 3 locations, no ensembles or stations |
| 7 | Frictionless backtest | Cash-settled; no impact, imbalance, or capacity; flat cost assumption |
| 8 | Overlay lookahead | Backtest sizes see same-day hours; the paper loop is the causal version |
| 9 | Agent eval scope | Proves harness integrity, not model intelligence |
| 10 | Python versions | Verified on 3.10; 3.11 pinned by Docker/CI |
| 11 | AGSI+ volumes | Unverified units; only `full_pct` is trusted |

## Standing limitations

- **Two pipelines: synthetic default, live opt-in.** `make pipeline` runs the
  seeded synthetic bronze (offline, no keys); `make pipeline-live` runs real
  ENTSO-E + Open-Meteo + AGSI+ ingestion into `data-live/` (see
  [docs/LIVE_RUN.md](LIVE_RUN.md)). Synthetic PnL validates the machinery, not
  a tradable edge. Every artifact is labeled; treat unlabeled numbers as
  guilty until proven synthetic-or-live.
- **Live TTF/EUA is a documented stopgap, not a licensed feed.** The live
  prices come from `data/live/ttf_eua.csv` (MacroFinance/Yahoo TTF legs,
  Zenodo carbon futures + HubTrade EEX auction legs for EUA; see
  `data/live/SOURCES.md`). Aggregator free tiers, Yahoo personal-use terms,
  auction-calendar gaps — indicative spreads, not settlement grade. Replace
  with the licensed EEX/ICE feed before any production use.
- **Proxy TTF/EUA prices are constants for plumbing only.** Any PnL touching
  them is meaningless; this is enforced by opt-in, warnings, and provenance.
  The synthetic bronze uses a random-walk CSV, not the proxy, so spark spreads
  move — but they are still simulated.
- **ENTSO-E publication assumptions are unverified.** Day-ahead forecasts are
  assumed published by 12:00 CET on D-1 and actuals final after a 7-day
  embargo. Both are documented assumptions, not observed facts; confirm them
  from operations data before trusting pre-gate joins.
- **Storage seasonal norm is a 28-day trailing median**, not a multi-year
  climatology. It adapts too fast in sustained tightness and is labeled an
  approximation in code.
- **Single-value weather vintages, three locations.** No ensembles, no spatial
  detail beyond north/central/south, no station observations (day-0 values are
  model analysis; nominal run times stand in for true publication times).
  Recent dates come from the standard Open-Meteo endpoint, older ones from the
  Historical Forecast archive; both serve the same `_previous_dayN` variables
  but the archive model blend may differ at the seam.
- **Backtest is cash-settled and frictionless beyond the cost hurdle.** No
  intraday execution, no market impact, no imbalance exposure, no capacity
  constraints. Costs are a flat EUR/MWh assumption, not observed spreads.
- **The backtest risk overlay sees realized same-day earlier hours** in its
  vol window; a day-ahead desk fixes all 24 sizes at gate time, before any
  hour realizes. The paper loop (`research/paper_trade.py`) is the causal
  version (same-day hours are unknowable NaN at signal time) and exists
  partly to measure this gap — currently small (demo week: 0.98×/hour on
  shared hours).
- **Agent eval measures harness integrity, not model intelligence.** Oracle
  clients simulate a competent model; the adversarial suite proves the verifier
  blocks attacks, not that any particular LLM answers well.
- **Local verification ran on Python 3.10** (developer machine) with code kept
  3.10-compatible; the pinned 3.11 runtime is enforced by Docker and CI.
- **AGSI+ absolute volumes are bronzed with unverified units**
  (`gas_in_storage`, injection/withdrawal); only `full_pct` is trusted
  numerically.

## Phase history

| Phase | Note |
|---|---|
| 1 | Tooling notes stand; `uv.lock` still not pinned. |
| 2 | Clients fixture-verified; publication-hour and embargo assumptions introduced (still standing, see above). |
| 3–4 | dbt silver/gold built and tested; Pandera range/membership contracts at the silver boundary, uniqueness via dbt tests. |
| 5 | Walk-forward engine with embargo, cost hurdle, placebo; quantile LightGBM evaluated P50 in the backtest with a last-split P10/P50/P90 diagnostic (not full walk-forward pinball). |
| 6 | Governed agent + 59-case eval (51 golden, 8 adversarial), offline via mocked/oracle LLM clients. |
| 7 | Case study discovers the episode by query; dashboard is a static React export of pipeline artifacts. |
