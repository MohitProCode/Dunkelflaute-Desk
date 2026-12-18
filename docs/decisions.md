# Decision log

Lightweight ADRs. Newest first.

| ADR | Decision |
|---|---|
| [025](#025---risk-overlay-as-a-causal-sizing-layer-paper-loop-as-the-audit) | Risk overlay as a causal sizing layer, paper loop as the audit |
| [024](#024---live-data-findings-direction-grain-lag-9-explicit-gaps) | Live-data findings: direction, grain, lag-9, explicit gaps |
| [023](#023---live-ingestion-isolated-root-chunked-backfills-dual-weather-endpoints) | Live ingestion: isolated root, chunked backfills, dual weather endpoints |
| [022](#022---isolated-dbt-env-with-dbt-core112-on-the-windows-dev-machine) | Isolated dbt env with dbt-core<1.12 on the Windows dev machine |
| [021](#021---static-react-dashboard-fed-by-an-exporter-not-a-live-backend) | Static React dashboard fed by an exporter, not a live backend |
| [020](#020---agent-sql-guardrails-whitelist--limit-wrap--thread-timeout) | Agent SQL guardrails: whitelist + LIMIT wrap + thread timeout |
| [019](#019---eval-oracles-simulate-a-competent-model-attacks-prove-the-verifier) | Eval oracles simulate a competent model; attacks prove the verifier |
| [018](#018---walk-forward-protocol-day-anchored-splits-embargo-cost-hurdle) | Walk-forward protocol: day-anchored splits, embargo, cost hurdle |
| [017](#017---load-temperature-model-fit-on-a-dropped-calibration-window) | Load-temperature model fit on a dropped calibration window |
| [016](#016---seeded-synthetic-bronze-as-the-default-offline-dataset) | Seeded synthetic bronze as the default offline dataset |
| [015](#015---day-2-weather-only-in-tradeable-features-day-1-quarantined-to-research) | Day-2 weather only in tradeable features; day-1 quarantined to research |
| [014](#014---dagster-free-materialize-helpers-with-thin-asset-wrappers) | Dagster-free materialize helpers with thin @asset wrappers |
| [013](#013---source-apis-verified-december-2026-not-assumed) | Source APIs verified December 2026 (not assumed) |
| [012](#012---constant-gated-labeled-proxy-prices) | Constant, gated, labeled proxy prices |
| [011](#011---weather-signal-uses-day-2-leads-strictly-pre-gate) | Weather signal uses day-2 leads (strictly pre-gate) |
| [010](#010---publication-rule-as_of-not-ingestion-time) | Publication-rule as_of, not ingestion time |
| [009](#009---entso-e-traps-are-parsed-not-wished-away) | ENTSO-E traps are parsed, not wished away |
| [008](#008---bronze-layout-with-correction-audit-trail) | Bronze layout with correction audit trail |
| [007](#007---one-retryrate-limitredaction-path-for-all-clients) | One retry/rate-limit/redaction path for all clients |
| [006](#006---secrets-via-ddesk_-env-vars-with-optional-env-file) | Secrets via `DDESK_*` env vars with optional `.env` file |
| [005](#005---pipvenv-as-the-baseline-uv-compatible) | pip/venv as the baseline, uv-compatible |
| [004](#004---optional-dependency-extras-per-layer) | Optional-dependency extras per layer |
| [003](#003---pandas-asof_join-with-strict-validation) | pandas `asof_join` with strict validation |
| [002](#002---stdlib-only-time-utilities) | stdlib-only time utilities |
| [001](#001---flat-top-level-packages) | Flat top-level packages |

## 025 - Risk overlay as a causal sizing layer, paper loop as the audit

Two quant upgrades close the research-to-desk gap.

- **Risk overlay** (`models/risk.py`: €3k/yr vol targeting, €1.5k day-loss halt,
  terminal €3k drawdown brake) sizes backtest trades from trailing state only;
  the dashboard's Trade Lab toggle ports the same math to TypeScript with
  trade-by-trade parity tests — one sizing semantic across Python and the UI.
- **Paper loop** (`research/paper_trade.py`: signal/settle/report) replays
  the daily routine with per-day refits and ledger-cumulative sizing, then
  reconciles settled paper against the weekly grid on overlapping hours only,
  plus feature-drift z-scores. The loop is deliberately CLI + cron, not
  Dagster: the repo has Dagster assets but no Definitions/code location, and a
  two-command cron is the honest orchestration for a daily gate.
- **Demo week** (9–15 Dec 2026, lgbm): +€4,260 paper on €6,170 edge, 0.98×/hour
  vs the grid on 48 shared hours.

## 024 - Live-data findings: direction, grain, lag-9, explicit gaps

Four synthetic-era assumptions broke against real ENTSO-E data.

- **A75 direction:** carries in/out series per fuel, so silver exposes
  `direction` and gold sums production only.
- **Quarter-hourly grain:** intervals need per-fuel hourly averaging before
  cross-fuel sums; a `gold_hourly_plausible` singular test now guards the
  physics bands.
- **Lag-9:** the 8-day embargo residual lag is never knowable at a D-1 noon
  gate, so `lag_residual_days` is 9 (minimum with ~12h margin).
- **Explicit gaps:** gap days and auction calendars flow through as NaN →
  flat-at-zero P&L, per-column forward-filled closes, and dropped target rows
  — never silent imputation.

All four are no-ops (or €1-scale moves) on synthetic bronze.

## 023 - Live ingestion: isolated root, chunked backfills, dual weather endpoints

Live data lands in `data-live/` (warehouse `data-live/desk.duckdb`, dbt
target `live`, results in `results-live/`) so it can never union with the
seeded synthetic bronze that dbt globs by partition path. One command
(`make pipeline-live`) runs backfill -> dbt -> backtests -> dashboard export
with `--source live`, reusing the exact synthetic protocol (train 120d, step
7d, embargo 7d) on the Dec 2024 – Dec 2026 window.

Backfills fetch ENTSO-E in monthly spans (halved recursively to daily on
failure), Open-Meteo in monthly ranges per location, and AGSI+ as one span
per scope; all three skip present partitions, so interrupted runs resume.
The Open-Meteo client routes dates older than 7 days to the Historical
Forecast endpoint after live probing proved the standard endpoint rejects
dates older than ~92 days while the archive serves genuine `_previous_dayN`
vintages. README carries both tables (synthetic `RESULTS` block plus a live
`LIVE-RESULTS` block, each spliced by its own backtest run), and the
dashboard stamps provenance from the export `--source` flag.

## 022 - Isolated dbt env with dbt-core<1.12 on the Windows dev machine

The sandbox proxy stalls pip's resolver on the combined dagster+dbt tree, so
local dbt runs in `.venv-dbt` (Makefile `DBT` variable, default `dbt` on PATH
for CI/nix). The `dbt-core<1.12` pin avoids `dbt-core-experimental-parser`,
whose source build downloads a wheel from GitHub, unreachable from the
sandbox. CI installs the full tree on Python 3.11, where neither issue applies.

## 021 - Static React dashboard fed by an exporter, not a live backend

The dashboard is a Vite + React + Tailwind app that renders static JSON written
by `research/export_dashboard.py`. No backend, no live SQL from the browser:
the numbers on screen are byte-identical to `results/`, and the header badge
stamps provenance (synthetic vs live) and window. This keeps the dashboard a
pure reporting surface that cannot drift from the pipeline.

## 020 - Agent SQL guardrails: whitelist + LIMIT wrap + thread timeout

DuckDB exposes no statement-timeout setting, so `SqlTool` wraps every query in
`LIMIT max_rows + 1` (bounding materialization before the row check) and runs
it on a daemon worker thread with a join deadline; expiry abandons the worker
(which owns its connection) and raises. Combined with the single-statement,
SELECT-only, `agent_v_*`-only whitelist, adversarial queries can neither
exfiltrate nor hang the loop. Proven by dedicated rejection/timeout tests.

## 019 - Eval oracles simulate a competent model; attacks prove the verifier

With a mocked LLM, "accuracy" cannot measure model intelligence, so the harness
splits the question: oracle clients copy observed tool values into reports
(measuring pipeline integrity: tools -> parsing -> verification), while eight
attack clients (wrong values, unknown query ids, false-premise support,
missing partitions, prompt injection, multi-cell claims) measure what the
verifier blocks. The headline metric is the unsupported-claim rate with vs
without the verifier (accept-all control), not raw accuracy.

## 018 - Walk-forward protocol: day-anchored splits, embargo, cost hurdle

`models/backtest.py` uses day-anchored splits (train 120d, step 7d) with a
7-day embargo between train end and test start, positions only when the
predicted edge clears the round-trip cost hurdle, and cash settlement against
realized day-ahead prices. Metrics (hit rate, Sharpe, drawdown from a zero
baseline, turnover, regime PnL, extreme-vs-rest attribution) plus a shuffled-
target placebo are all asserted in tests, including hand-computed accounting.

## 017 - Load-temperature model fit on a dropped calibration window

The weather-to-load sub-model is fit once on the first 60 days, which are then
dropped from the model frame entirely. Fitting and trading on the same hours
would leak (however mildly) through the sub-model; dropping the window removes
the question. A dedicated test proves early features are invariant to later
price tampering.

## 016 - Seeded synthetic bronze as the default offline dataset

`ingestion/synthetic.py` generates seven months of bronze for every source with
a fixed seed, an embedded dunkelflaute episode, and `generator=synthetic`
provenance on every sidecar. It is the default for CI, tests, backtests, and
the dashboard; live ingestion remains one command away when keys exist. The
generator reuses the shared physics curves so truth and desk model match by
construction.

## 015 - Day-2 weather only in tradeable features; day-1 quarantined to research

Decision 011 established the gate logic; the feature layer enforces it:
`build_model_frame` consumes only lead-2 vintages for the surprise signal, and
the gold weather mart keeps all leads for skill analysis. The case study uses
day-0 analysis temperatures descriptively (labeled as such), never as a
predictive input.

## 014 - Dagster-free materialize helpers with thin @asset wrappers

All bronze logic (fetch, write, freshness math) lives in `ingestion/materialize.py`
with zero Dagster imports, so it is unit-tested with fake clients. `assets.py`
only adapts those helpers to partitions/retries/checks, and `test_assets.py`
asserts the wiring (9 assets, 7 checks, job, schedule) plus one `materialize`
smoke test. This keeps the orchestration story real without making Dagster a
test dependency for logic.

## 013 - Source APIs verified December 2026 (not assumed)

ENTSO-E base URL/auth/document types/area params/400-per-minute limit, the A44
SDAC-vs-EXAA dual series, and the A03 omission rule were verified against
ENTSO-E's public REST guide and production write-ups. Open-Meteo Previous Runs
(`_previous_dayN`, archived from Jan 2024) was verified against Open-Meteo's own
docs, which also ruled out the stitched Historical Forecast series for vintage
work. AGSI+ endpoint/auth/params were verified against GIE docs and guides.
Each client module docstring records what was verified and what remains an
assumption.

## 012 - Constant, gated, labeled proxy prices

The `ProxyPriceProvider` emits constant TTF/EUA values that exist only for
pipeline plumbing. It refuses to run without `DDESK_ALLOW_PROXY_PRICES=true`,
warns on every call, and labels each row `PROXY_CONSTANT`. Constants were
chosen over "realistic-looking" synthesis precisely so no proxy output can be
mistaken for a market observation; provenance must propagate to gold.

## 011 - Weather signal uses day-2 leads (strictly pre-gate)

Open-Meteo `_previous_day1` for afternoon delivery hours is issued after the
12:45 auction gate, so it leaks. Day-2 leads are pre-gate for every delivery
hour (with margin for the ~1-3h publication lag behind nominal run time, which
is what `as_of_time` records). Both leads are bronzed; the tradeable signal
uses day-2, day-1 is for skill analysis only.

## 010 - Publication-rule as_of, not ingestion time

Bronze `as_of_time` records when information was knowable, not when we fetched
it: auction gate for DA prices, an assumed 12:00 CET D-1 publication for DA
forecasts, delivery-end + 7-day embargo for revised actuals, gas-day-end + 24h
for AGSI+. Ingestion-time as_of would silently exclude backfilled history from
point-in-time joins. Fetch time is still audited via bronze sidecars, and the
forecast-publication hour plus embargo are configurable parameters with tests.

## 009 - ENTSO-E traps are parsed, not wished away

A44 is queried with `contract_MarketAgreement.type=A01` and both SDAC/EXAA
series are kept with distinguishing metadata; curveType A03 gaps are
forward-filled; Reason 999 maps to empty only when the text says "no matching
data"; PT15M/PT30M/PT60M/PnD/PnW resolutions expand and month/year resolutions
raise. Series metadata rides in one JSON column so bronze schemas stay stable.

## 008 - Bronze layout with correction audit trail

Partitions are `<source>/<table>/<k>=<v>/` with `data.parquet` (UTC-normalized
raw rows), `_meta.json` (latest distinct write), and `_ingestions.jsonl` (one
line per distinct content hash). Pure re-runs leave the directory byte-identical
(idempotent); upstream corrections produce a new hash plus a log line instead
of silent history rewrites. Empty results write explicit zero-row partitions so
"no data" never looks like "missing partition".

## 007 - One retry/rate-limit/redaction path for all clients

`ingestion/http.py` implements exponential backoff (Retry-After aware, capped),
per-client minimum-interval throttling, and secret redaction in errors, with
injectable transports and clocks for deterministic offline tests. No jitter:
single-threaded backfills do not need it, and determinism keeps the tests exact.
Clients default to conservative rates (ENTSO-E 150/min vs the documented 400
plus temporary bans).

## 006 - Secrets via `DDESK_*` env vars with optional `.env` file

`common/config.py` reads `DDESK_*` variables and loads the repo-root `.env` file (if
present) without overriding real environment variables. This keeps local development
convenient while production injects secrets directly. `.env` is gitignored; `.env.example`
documents every variable.

## 005 - pip/venv as the baseline, uv-compatible

`pyproject.toml` follows PEP 621 so both `pip install -e ".[extra]"` and `uv sync` work.
CI uses pip for maximum runner compatibility; the Makefile only calls `python -m ...` so
it works under either installer. A `uv.lock` file can be added once dependency versions
stabilize (deferred to avoid churn during early phases).

## 004 - Optional-dependency extras per layer

`pyproject.toml` defines `orch` (Dagster, dbt-duckdb), `ml` (LightGBM, sklearn,
statsmodels, Pandera), and `dev` (pytest, ruff, mypy) extras; core adds
matplotlib + pydantic (agent plots, report schemas). The original `app`
(Streamlit) extra was retired when the dashboard moved to React + Tailwind
(decision 021): the frontend is a Node app with no Python footprint.
`make install` pulls everything for full development.

## 003 - pandas `asof_join` with strict validation

The reusable point-in-time join (`common/asof_join.py`) is implemented on pandas with
explicit contracts: tz-aware non-null keys, duplicate `(valid_time, as_of_time)` vintages
rejected, `<=` knowability semantics. DuckDB natively supports `ASOF JOIN`, but a pandas
utility is easier to unit-test in isolation and works wherever DataFrames flow (research,
backtest). A dbt/DuckDB equivalent can be added in Phase 4 if gold builds need it.

## 002 - stdlib-only time utilities

`common/time_utils.py` uses only `datetime` + `zoneinfo` (no pandas/numpy) so auction-gate
and DST logic has zero heavy dependencies and is trivially portable. DST edge cases are
pinned by unit tests against known transition dates.

## 001 - Flat top-level packages

`common`, `ingestion`, `research`, `models`, `agent`, `dashboard` are top-level packages
matching the requested repo structure, instead of a `src/dunkelflaute_desk` layout. This
keeps the repo navigable line by line for review. The trade-off (generic top-level names)
is acceptable for a portfolio project and is fenced by the `known-first-party` ruff
setting.
