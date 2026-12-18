"""Live bronze backfill into an isolated data root (CLI).

Fetches ENTSO-E day-ahead prices/load/wind-solar/generation (one partition
per day per kind), Open-Meteo weather vintages (bulk ranges, standard +
historical endpoints), AGSI+ gas storage (bulk ranges), and the live TTF/EUA
CSV into ``<data>/bronze``. Partitions that already exist are skipped, so the
command is safe to re-run after an interruption::

    python -m research.backfill_live --start 2024-12-16 --end 2026-12-16 --data data-live

Expect ~1-2 hours for a two-year window (API rate limits); progress is
printed per stage. Requires ``DDESK_ENTSOE_API_KEY`` and
``DDESK_AGSI_API_KEY`` plus the CSV at ``DDESK_PRICE_CSV_PATH``.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from common.config import Settings
from ingestion.agsi import AgsiClient
from ingestion.bronze import list_bronze_partitions
from ingestion.entsoe import EntsoeClient
from ingestion.http import RetryConfig
from ingestion.materialize import (
    ENTSOE_KINDS,
    check_bronze_freshness,
    materialize_agsi_range,
    materialize_entsoe_range,
    materialize_open_meteo_range,
    materialize_prices_csv,
)
from ingestion.open_meteo import OpenMeteoClient
from ingestion.prices import PriceProvider

__all__ = ["backfill", "main"]

DEFAULT_START = date(2024, 12, 16)
DEFAULT_END = date(2026, 12, 16)
#: Sturdier than the per-request default: an hour-long backfill must ride out
#: transient gateway timeouts instead of dying on them.
BACKFILL_RETRY_CONFIG = RetryConfig(max_attempts=6, base_delay_seconds=2.0)


def backfill(
    start: date,
    end: date,
    data_dir: Path,
    *,
    kinds: tuple[str, ...] = ("entsoe", "weather", "agsi", "prices"),
    chunk_days: int = 31,
    settings: Settings | None = None,
    entsoe_client: EntsoeClient | None = None,
    open_meteo_client: OpenMeteoClient | None = None,
    agsi_client: AgsiClient | None = None,
    price_provider: PriceProvider | None = None,
) -> dict[str, int]:
    """Run the backfill; returns per-stage counts of newly written partitions.

    Clients and settings are injectable so tests run offline; production
    calls use the defaults (keys from the environment).
    """
    if end < start:
        raise ValueError("end must not be before start")
    base = settings if settings is not None else Settings.from_env()
    data_dir = data_dir.resolve()
    resolved = replace(base, data_dir=data_dir, duckdb_path=data_dir / "desk.duckdb")
    _require_keys(resolved, kinds, has_price_provider=price_provider is not None)
    counts: dict[str, int] = {}
    if "entsoe" in kinds:
        counts["entsoe"] = _backfill_entsoe(resolved, start, end, chunk_days, client=entsoe_client)
    if "weather" in kinds:
        results = materialize_open_meteo_range(
            start,
            end,
            settings=resolved,
            client=open_meteo_client
            if open_meteo_client is not None
            else OpenMeteoClient(
                model=resolved.open_meteo_model, retry_config=BACKFILL_RETRY_CONFIG
            ),
            chunk_days=chunk_days,
        )
        counts["weather"] = len(results)
        print(f"[weather] wrote {len(results)} partitions", flush=True)
    if "agsi" in kinds:
        results = materialize_agsi_range(
            start,
            end,
            settings=resolved,
            client=agsi_client
            if agsi_client is not None
            else AgsiClient(resolved.agsi_api_key, retry_config=BACKFILL_RETRY_CONFIG),
        )
        counts["agsi"] = len(results)
        print(f"[agsi] wrote {len(results)} partitions", flush=True)
    if "prices" in kinds:
        result = materialize_prices_csv(settings=resolved, provider=price_provider)
        counts["prices"] = 1 if result.changed else 0
        print(f"[prices] history=full rows={result.rows} changed={result.changed}", flush=True)
    _report_gaps(resolved, start, end)
    _print_freshness(resolved)
    return counts


def _require_keys(
    settings: Settings, kinds: tuple[str, ...], *, has_price_provider: bool = False
) -> None:
    """Fail fast when a requested stage lacks its API key or CSV."""
    if "entsoe" in kinds and not settings.entsoe_api_key:
        raise SystemExit("missing DDESK_ENTSOE_API_KEY (see .env)")
    if "agsi" in kinds and not settings.agsi_api_key:
        raise SystemExit("missing DDESK_AGSI_API_KEY (see .env)")
    if (
        "prices" in kinds
        and not has_price_provider
        and (settings.price_csv_path is None or not settings.price_csv_path.is_file())
    ):
        raise SystemExit(f"price CSV not found: {settings.price_csv_path}")


def _backfill_entsoe(
    settings: Settings,
    start: date,
    end: date,
    chunk_days: int = 31,
    *,
    client: EntsoeClient | None = None,
) -> int:
    """Fetch every ENTSO-E kind over the range, skipping present partitions."""
    resolved_client = (
        client
        if client is not None
        else EntsoeClient(settings.entsoe_api_key, retry_config=BACKFILL_RETRY_CONFIG)
    )
    written = 0
    begun = time.monotonic()
    for kind in ENTSOE_KINDS:
        print(f"[entsoe/{kind}] fetching {start}..{end} ...", flush=True)
        results = materialize_entsoe_range(
            start, end, kind, settings=settings, client=resolved_client, chunk_days=chunk_days
        )
        written += len(results)
        elapsed = time.monotonic() - begun
        print(
            f"[entsoe/{kind}] done: {len(results)} new partitions ({elapsed / 60:.1f} min elapsed)",
            flush=True,
        )
    return written


def _report_gaps(settings: Settings, start: date, end: date) -> None:
    """List days in ``[start, end]`` still missing a bronze partition per table."""
    wanted = {
        (start + timedelta(days=offset)).isoformat() for offset in range((end - start).days + 1)
    }
    tables = [
        ("entsoe", "da_prices", "delivery_date"),
        ("entsoe", "load_actual", "delivery_date"),
        ("entsoe", "load_forecast", "delivery_date"),
        ("entsoe", "wind_solar_forecast", "delivery_date"),
        ("entsoe", "generation_actual", "delivery_date"),
        ("open_meteo", "weather_vintages", "valid_date"),
        ("agsi", "storage", "gas_day"),
    ]
    for source, table, key in tables:
        present = {
            partition[key]
            for partition in list_bronze_partitions(settings.bronze_dir, source, table)
            if key in partition
        }
        missing = sorted(wanted - present)
        if missing:
            preview = ", ".join(missing[:5]) + ("..." if len(missing) > 5 else "")
            print(f"[gaps] {source}.{table}: {len(missing)} missing ({preview})", flush=True)
        else:
            print(f"[gaps] {source}.{table}: complete ({len(wanted)} days)", flush=True)


def _print_freshness(settings: Settings) -> None:
    """Print the bronze freshness table for the backfilled root."""
    now = datetime.now(timezone.utc)
    checks = [
        ("entsoe", "da_prices", "delivery_date", 36.0),
        ("entsoe", "load_actual", "delivery_date", 36.0),
        ("entsoe", "load_forecast", "delivery_date", 36.0),
        ("entsoe", "wind_solar_forecast", "delivery_date", 36.0),
        ("entsoe", "generation_actual", "delivery_date", 36.0),
        ("open_meteo", "weather_vintages", "valid_date", 36.0),
        ("agsi", "storage", "gas_day", 36.0),
    ]
    for source, table, key, sla in checks:
        report = check_bronze_freshness(
            settings.bronze_dir, source, table, partition_key=key, sla_hours=sla, now=now
        )
        status = "FRESH" if report.passed else "STALE"
        print(f"[freshness/{status}] {source}.{table}: {report.detail}", flush=True)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (returns process exit code)."""
    parser = argparse.ArgumentParser(description="Backfill live bronze into --data.")
    parser.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START.isoformat())
    parser.add_argument("--end", type=date.fromisoformat, default=DEFAULT_END.isoformat())
    parser.add_argument("--data", default="data-live")
    parser.add_argument(
        "--kinds",
        default="entsoe,weather,agsi,prices",
        help="comma subset of entsoe,weather,agsi,prices",
    )
    parser.add_argument("--chunk-days", type=int, default=31)
    args = parser.parse_args(argv)
    kinds = tuple(part.strip() for part in args.kinds.split(",") if part.strip())
    unknown = [kind for kind in kinds if kind not in ("entsoe", "weather", "agsi", "prices")]
    if unknown:
        print(f"unknown kinds {unknown}", file=sys.stderr)
        return 2
    try:
        counts = backfill(
            args.start, args.end, Path(args.data), kinds=kinds, chunk_days=args.chunk_days
        )
    except KeyboardInterrupt:
        print("interrupted: re-run the same command to resume", file=sys.stderr)
        return 130
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"backfill complete: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
