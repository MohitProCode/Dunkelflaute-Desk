# Architecture

As-built architecture of the finished platform. All boxes are implemented and
tested; `make pipeline` runs bronze → dashboard data end to end on the seeded
synthetic dataset, and the same commands run against live ingestion when API
keys are configured.

```mermaid
flowchart LR
    subgraph Sources["Sources (verify API terms; see code comments)"]
        ENTSOE["ENTSO-E Transparency<br/>DA prices, load, wind/solar"]
        OM["Open-Meteo Historical Forecast API<br/>archived vintages: temp, wind100m, radiation"]
        AGSI["AGSI+ (GIE)<br/>gas storage fill"]
        PX["TTF gas + EUA carbon<br/>CSV loader + labeled proxy"]
    end

    subgraph Ingest["Ingestion (Dagster assets, partitioned)"]
        ING["API clients<br/>retry + backoff + rate limits<br/>freshness SLAs"]
    end

    subgraph Bronze["Bronze (raw, immutable Parquet)"]
        BQ[("bronze.*<br/>valid_time, as_of_time<br/>ingestion metadata")]
    end

    subgraph Silver["Silver (dbt + Pandera)"]
        SV[("silver.*<br/>typed, deduped, UTC-normalized")]
        QU[("quarantine<br/>failing rows + reason code")]
    end

    subgraph Gold["Gold (dbt marts)"]
        GD[("gold.*<br/>features, spark spread<br/>forecast-surprise signal")]
    end

    subgraph Models["Models + backtest"]
        MO["baselines, LightGBM quantiles<br/>walk-forward + purge/embargo<br/>costs, sizing, attribution"]
    end

    subgraph Agent["Governed agent"]
        AG["read-only tools: run_sql, make_plot, run_backtest<br/>structured JSON claims<br/>deterministic verifier + eval harness"]
    end

    DB["Dashboard (React + Tailwind, static JSON)"]

    ENTSOE --> ING
    OM --> ING
    AGSI --> ING
    PX --> ING
    ING --> BQ
    BQ --> SV
    SV --> QU
    SV --> GD
    GD --> MO
    GD --> AG
    MO --> AG
    MO --> DB
    GD --> DB
```

## Layers at a glance

| Layer | Technology | Holds | Key code |
|---|---|---|---|
| Sources | ENTSO-E, Open-Meteo, AGSI+, CSV | DA prices, load, wind/solar, storage, TTF/EUA | `ingestion/` clients |
| Ingestion | Dagster assets, partitioned | Retry, backoff, rate limits, freshness SLAs | `ingestion/materialize.py` |
| Bronze | Immutable Parquet | Raw rows + `valid_time` / `as_of_time` + metadata | `bronze.*` partitions |
| Silver | dbt + Pandera | Typed, deduped, UTC-normalized rows | `silver.*` + quarantine |
| Gold | dbt marts | Features, spark spread, forecast-surprise signal | `gold.*` |
| Models + backtest | OLS, LightGBM, walk-forward | Baselines, quantiles, costs, sizing, attribution | `models/` |
| Agent | Read-only tools + verifier | SQL/plot/backtest tools, JSON claims, eval harness | `agent/` |
| Dashboard | React + Tailwind, static JSON | Tabs over the exported bundle, provenance badge | `dashboard/` |

## Key invariants

| # | Invariant | Enforced by |
|---|---|---|
| 1 | Bitemporal facts: every row carries `valid_time` + `as_of_time`; joins use `asof_join`, never naive equality on `valid_time` | `common/asof_join.py` |
| 2 | UTC everywhere; Europe/Berlin only at the auction-gate and DST boundaries | `common/time_utils.py` |
| 3 | Bronze is append-only and idempotent per partition; silver/gold rebuild from bronze | Partition layout |
| 4 | Silver rejects nothing silently — failing rows land in quarantine with a reason code | Pandera + quarantine |
| 5 | Secrets come from `DDESK_*` environment variables, never from code or data files | `common/config.py` |
