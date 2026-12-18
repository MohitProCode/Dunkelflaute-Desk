# Deploying to Render

One web service with an attached disk serves the dashboard and re-runs the
live pipeline daily. There is deliberately no static-site/cron split: Render
disks attach to a single service, and the refresh output (dashboard JSON) has
to land where the server reads it.

```mermaid
flowchart LR
    GH["GitHub push"] --> B["Render Docker build<br/>Node: dashboard dist<br/>Python: pipeline image"]
    B --> S["Web service + 5 GB disk<br/>serve dist/ + fresh JSON"]
    S --> J["Daily 08:30 UTC refresh<br/>backfill → dbt → dataset<br/>paper → export"]
    J --> S
```

## How it works

`deploy/server.py` (stdlib only) serves `dashboard/dist/` plus fresh JSON
from the disk export dir, and runs the pipeline on a schedule:

| Trigger | Piece | What happens |
|---|---|---|
| Every deploy | Boot refresh | Background refresh so data is never older than the deploy; the port binds immediately either way |
| Daily 08:30 UTC | Light refresh | Incremental backfill (present partitions are skipped) → dbt build → dataset rebuild → paper settle (yesterday) + signal (today) + report → dashboard export |
| Mondays | Full refresh | Light chain, plus the backtest grid, risk overlay, marts, eval, and case study first |
| On demand | Manual | `POST /refresh` with `Authorization: Bearer $REFRESH_TOKEN` |
| Always | Health | `GET /healthz` returns status plus the last refresh outcome; refresh failures never crash the server |

## Prerequisites

1. The repo pushed to GitHub (Render builds from git).
2. The price legs force-added — `data/` is gitignored, so without this the
   Docker build fails loudly at the `ttf_eua.csv` check:

   ```bash
   git add -f data/live/ttf_eua.csv data/live/SOURCES.md
   ```

3. ENTSO-E and AGSI+ API keys.

## Deploy steps

1. In Render: **New → Blueprint**, point it at the repo (`render.yaml`).
2. Fill in `DDESK_ENTSOE_API_KEY` and `DDESK_AGSI_API_KEY` when prompted
   (`REFRESH_TOKEN` is generated).
3. Deploy. The first boot backfills the full window (~1 hour, resumable), so
   the dashboard shows its missing-data state until the first refresh lands.
   Watch progress in the service logs (`[refresh] ...` lines).
4. Verify: `https://<service>.onrender.com/healthz` reports `"status": "ok"`
   and, after the first refresh, `"last_ok": true`.

> [!IMPORTANT]
> Stay on a paid plan (starter or better): free services spin down, which
> would stop the scheduler. The disk is 5 GB against ~160 MB of live data, so
> headroom is comfortable.

## Environment

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `8000` | Injected by Render; binds `0.0.0.0`. |
| `DATA_DIR` | `data-live` | Live data root on the disk. |
| `RESULTS_DIR` | `results-live` | Results + paper ledger on the disk. |
| `EXPORT_DIR` | `$RESULTS_DIR/dash` | Dashboard JSON goes to `<export>/public/data`. |
| `DIST_DIR` | `dashboard/dist` | Built frontend (baked into the image). |
| `REFRESH_AT` | `08:30` | Daily refresh time (UTC, `HH:MM`). |
| `FULL_WEEKDAY` | `mon` | Full-refresh weekday, or `never`. |
| `REFRESH_ON_BOOT` | `true` | Background refresh after every deploy. |
| `REFRESH_TOKEN` | (unset) | Bearer token for `POST /refresh`. |
| `WINDOW_START` | `2024-12-16` | Backfill window start (end is always today). |
| `PAPER_MODEL` | `lgbm` | Model the daily signal trades. |
| `DDESK_ENTSOE_API_KEY` | (secret) | ENTSO-E Transparency Platform key. |
| `DDESK_AGSI_API_KEY` | (secret) | AGSI+ key. |
| `DDESK_PRICE_CSV_PATH` | (secret) | `/app/data/live/ttf_eua.csv` on Render. |

## Local rehearsal (Windows, no Docker needed)

```powershell
cd dashboard; npm ci; npm run build; cd ..
$env:REFRESH_ON_BOOT = "false"
.venv/Scripts/python -m deploy.server
# open http://localhost:8000 ; /healthz shows the (idle) refresh status
```

This serves your local `data-live/` + `results-live/` exactly as Render
would after a refresh. Set `REFRESH_ON_BOOT=true` to rehearse the refresh
itself (it runs the real pipeline against your keys).

## Limitations

- **Price legs freeze past CSV end.** The TTF/EUA stopgap CSV ends with the
  window; later dates forward-fill the last values until the legs are
  extended (see [LIVE_RUN](LIVE_RUN.md)). Power data keeps flowing.
- **The dashboard URL is public.** There is no auth; this deploys a showcase
  desk, not a multi-user product.
- **One region, one disk, no failover.** Fine for a personal desk; the
  migrate-to-AWS/GCP triggers are data outgrowing a single disk, a real
  always-on API, or VPC/compliance needs.
- **Free tier cannot host this.** The scheduler needs an always-on service.
