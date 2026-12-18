"""Bronze materialization logic (Dagster-free).

The ``materialize_*`` helpers fetch one partition per source and write it with
:func:`ingestion.bronze.write_bronze_partition`. They take explicit settings and
clients so tests inject fakes; the ``@asset`` wrappers in
:mod:`ingestion.assets` only adapt them to Dagster. Freshness evaluation lives
here too, as the pure :func:`check_bronze_freshness`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from datetime import time as dt_time
from pathlib import Path

import pandas as pd

from common.config import Settings
from common.time_utils import delivery_day_bounds_utc, ensure_utc
from ingestion.agsi import BASE_URL as AGSI_BASE_URL
from ingestion.agsi import AgsiClient
from ingestion.bronze import BronzeWriteResult, list_bronze_partitions, write_bronze_partition
from ingestion.entsoe import BASE_URL as ENTSOE_BASE_URL
from ingestion.entsoe import (
    EntsoeClient,
    EntsoeError,
    EntsoeQuery,
    actuals_as_of,
    da_forecast_as_of,
    da_prices_as_of,
    da_prices_query,
    fetch_da_prices,
    fetch_generation_actual,
    fetch_load_actual,
    fetch_load_forecast,
    fetch_wind_solar_forecast,
    generation_actual_query,
    load_actual_query,
    load_forecast_query,
    to_facts,
    wind_solar_forecast_query,
)
from ingestion.open_meteo import BASE_URL as OPEN_METEO_BASE_URL
from ingestion.open_meteo import LOCATIONS, OpenMeteoClient
from ingestion.prices import CsvPriceProvider, PriceProvider, PriceProviderError, ProxyPriceProvider

__all__ = [
    "ENTSOE_KINDS",
    "FreshnessReport",
    "check_bronze_freshness",
    "materialize_agsi_day",
    "materialize_agsi_range",
    "materialize_entsoe_range",
    "materialize_entsoe_table",
    "materialize_open_meteo_day",
    "materialize_open_meteo_range",
    "materialize_prices_csv",
    "materialize_proxy_prices",
]

_ENTSOE_FETCHERS: dict[
    str, tuple[Callable[[EntsoeClient, date], pd.DataFrame], Callable[..., EntsoeQuery], str]
] = {
    "da_prices": (fetch_da_prices, da_prices_query, "da_prices"),
    "load_actual": (fetch_load_actual, load_actual_query, "load_actual"),
    "load_forecast": (fetch_load_forecast, load_forecast_query, "load_forecast"),
    "wind_solar_forecast": (
        fetch_wind_solar_forecast,
        wind_solar_forecast_query,
        "wind_solar_forecast",
    ),
    "generation_actual": (
        fetch_generation_actual,
        generation_actual_query,
        "generation_actual",
    ),
}
ENTSOE_KINDS = tuple(sorted(_ENTSOE_FETCHERS))


@dataclass(frozen=True)
class FreshnessReport:
    """Outcome of a bronze freshness evaluation."""

    source: str
    table: str
    latest_partition: str | None
    age_hours: float | None
    sla_hours: float
    passed: bool
    detail: str


def _day_range(start: date, end: date) -> list[date]:
    """Inclusive list of dates from ``start`` to ``end``."""
    return [start + timedelta(days=offset) for offset in range((end - start).days + 1)]


def _consecutive_spans(days: list[date], chunk_days: int) -> list[tuple[date, date]]:
    """Group sorted ``days`` into consecutive spans of at most ``chunk_days``."""
    spans: list[tuple[date, date]] = []
    index = 0
    while index < len(days):
        last = index
        while (
            last + 1 < len(days)
            and days[last + 1] == days[last] + timedelta(days=1)
            and last + 1 - index < chunk_days
        ):
            last += 1
        spans.append((days[index], days[last]))
        index = last + 1
    return spans


def materialize_entsoe_table(
    delivery_day: date,
    kind: str,
    *,
    settings: Settings | None = None,
    client: EntsoeClient | None = None,
) -> BronzeWriteResult:
    """Fetch ENTSO-E ``kind`` for ``delivery_day`` and write one bronze partition."""
    try:
        fetcher, builder, table = _ENTSOE_FETCHERS[kind]
    except KeyError:
        raise ValueError(
            f"unknown ENTSO-E kind {kind!r} (expected one of {ENTSOE_KINDS})"
        ) from None
    resolved_settings = settings if settings is not None else Settings.from_env()
    resolved_client = (
        client if client is not None else EntsoeClient(resolved_settings.entsoe_api_key)
    )
    facts = fetcher(resolved_client, delivery_day)
    return write_bronze_partition(
        facts,
        root=resolved_settings.bronze_dir,
        source="entsoe",
        table=table,
        partition={"delivery_date": delivery_day.isoformat()},
        request_params=builder(delivery_day).to_params("***REDACTED***"),
        source_url=ENTSOE_BASE_URL,
    )


def materialize_entsoe_range(
    start: date,
    end: date,
    kind: str,
    *,
    settings: Settings | None = None,
    client: EntsoeClient | None = None,
    chunk_days: int = 31,
) -> list[BronzeWriteResult]:
    """Backfill ENTSO-E ``kind`` for ``[start, end]``, skipping present partitions.

    Missing days are fetched in consecutive spans of at most ``chunk_days``
    (one request per span) and written as one bronze partition per
    Berlin-local delivery day, each with its kind-specific ``as_of_time``.
    Spans that fail are halved recursively down to single days, so an
    over-long period degrades to daily fetches instead of failing the range.
    Days with no returned rows are left unwritten so a later run retries them.
    """
    if end < start:
        raise ValueError("end must not be before start")
    if chunk_days < 1:
        raise ValueError("chunk_days must be >= 1")
    try:
        _, builder, table = _ENTSOE_FETCHERS[kind]
    except KeyError:
        raise ValueError(
            f"unknown ENTSO-E kind {kind!r} (expected one of {ENTSOE_KINDS})"
        ) from None
    resolved_settings = settings if settings is not None else Settings.from_env()
    resolved_client = (
        client if client is not None else EntsoeClient(resolved_settings.entsoe_api_key)
    )
    existing = {
        partition["delivery_date"]
        for partition in list_bronze_partitions(resolved_settings.bronze_dir, "entsoe", table)
        if "delivery_date" in partition
    }
    missing = [day for day in _day_range(start, end) if day.isoformat() not in existing]
    if not missing:
        return []
    wanted = {day.isoformat() for day in missing}
    per_day: dict[str, list[pd.DataFrame]] = {}
    span_of: dict[str, str] = {}
    for (span_start, span_end), points in _fetch_entsoe_spans(
        resolved_client, builder, _consecutive_spans(missing, chunk_days)
    ):
        if points.empty:
            continue
        berlin_days = (
            pd.to_datetime(points["valid_start"], utc=True).dt.tz_convert("Europe/Berlin").dt.date
        )
        for day_key, group in points.groupby(berlin_days):
            key = day_key.isoformat()
            if key in wanted:
                per_day.setdefault(key, []).append(group)
                span_of[key] = f"{span_start.isoformat()}/{span_end.isoformat()}"
    results: list[BronzeWriteResult] = []
    for key in sorted(per_day):
        day = date.fromisoformat(key)
        facts = to_facts(pd.concat(per_day[key], ignore_index=True), _entsoe_day_as_of(kind, day))
        query = builder(day, end=day)
        results.append(
            write_bronze_partition(
                facts,
                root=resolved_settings.bronze_dir,
                source="entsoe",
                table=table,
                partition={"delivery_date": key},
                request_params={
                    **query.to_params("***REDACTED***"),
                    "day": key,
                    "span": span_of[key],
                },
                source_url=ENTSOE_BASE_URL,
            )
        )
    results.sort(key=lambda result: str(result.path))
    return results


def _entsoe_day_as_of(kind: str, day: date) -> datetime:
    """Kind-specific knowability instant for one delivery day."""
    if kind == "da_prices":
        return da_prices_as_of(day)
    if kind in ("load_forecast", "wind_solar_forecast"):
        return da_forecast_as_of(day)
    _, delivery_end = delivery_day_bounds_utc(day)
    return actuals_as_of(delivery_end)


def _fetch_entsoe_spans(
    client: EntsoeClient,
    builder: Callable[..., EntsoeQuery],
    spans: list[tuple[date, date]],
) -> list[tuple[tuple[date, date], pd.DataFrame]]:
    """Fetch spans, halving failures recursively down to single days."""
    pending = list(spans)
    fetched: list[tuple[tuple[date, date], pd.DataFrame]] = []
    while pending:
        span_start, span_end = pending.pop()
        try:
            frame = client.fetch(builder(span_start, end=span_end))
        except EntsoeError:
            if span_start == span_end:
                raise
            mid = span_start + (span_end - span_start) // 2
            pending.append((span_start, mid))
            pending.append((mid + timedelta(days=1), span_end))
            continue
        fetched.append(((span_start, span_end), frame))
    return fetched


def _resolve_location_names(locations: Sequence[str] | None) -> list[str]:
    """Validate the requested location subset (defaults to all locations)."""
    names = list(locations) if locations is not None else sorted(LOCATIONS)
    if not names:
        raise ValueError("at least one location is required")
    unknown = [name for name in names if name not in LOCATIONS]
    if unknown:
        raise ValueError(f"unknown locations {unknown} (expected one of {sorted(LOCATIONS)})")
    return names


def materialize_open_meteo_day(
    valid_day: date,
    *,
    settings: Settings | None = None,
    client: OpenMeteoClient | None = None,
    locations: Sequence[str] | None = None,
) -> BronzeWriteResult:
    """Fetch weather vintages for ``valid_day`` and write one bronze partition."""
    resolved_settings = settings if settings is not None else Settings.from_env()
    resolved_client = (
        client if client is not None else OpenMeteoClient(model=resolved_settings.open_meteo_model)
    )
    names = _resolve_location_names(locations)
    facts = pd.concat(
        [resolved_client.fetch_day(name, valid_day) for name in names], ignore_index=True
    ).sort_values(["valid_time", "location", "variable", "lead_days"], ignore_index=True)
    return write_bronze_partition(
        facts,
        root=resolved_settings.bronze_dir,
        source="open_meteo",
        table="weather_vintages",
        partition={"valid_date": valid_day.isoformat()},
        request_params={
            "locations": ",".join(names),
            "model": resolved_settings.open_meteo_model or "default",
            "day": valid_day.isoformat(),
        },
        source_url=OPEN_METEO_BASE_URL,
    )


def materialize_open_meteo_range(
    start: date,
    end: date,
    *,
    settings: Settings | None = None,
    client: OpenMeteoClient | None = None,
    locations: Sequence[str] | None = None,
    chunk_days: int = 31,
) -> list[BronzeWriteResult]:
    """Backfill weather vintages for ``[start, end]``, skipping present partitions.

    Missing days are fetched in consecutive spans of at most ``chunk_days``
    (the client routes each span to the standard/historical endpoint) and
    written as one bronze partition per UTC day. Days with no returned rows
    are left unwritten so a later run retries them.
    """
    if end < start:
        raise ValueError("end must not be before start")
    if chunk_days < 1:
        raise ValueError("chunk_days must be >= 1")
    resolved_settings = settings if settings is not None else Settings.from_env()
    resolved_client = (
        client if client is not None else OpenMeteoClient(model=resolved_settings.open_meteo_model)
    )
    names = _resolve_location_names(locations)
    existing = {
        partition["valid_date"]
        for partition in list_bronze_partitions(
            resolved_settings.bronze_dir, "open_meteo", "weather_vintages"
        )
        if "valid_date" in partition
    }
    missing = [day for day in _day_range(start, end) if day.isoformat() not in existing]
    if not missing:
        return []
    wanted = {day.isoformat() for day in missing}
    model = resolved_settings.open_meteo_model or "default"
    per_day: dict[str, list[pd.DataFrame]] = {}
    for name in names:
        for span_start, span_end in _consecutive_spans(missing, chunk_days):
            frame = resolved_client.fetch_range(name, span_start, span_end)
            days = pd.to_datetime(frame["valid_time"], utc=True).dt.date
            for day_key, group in frame.groupby(days):
                key = day_key.isoformat()
                if key in wanted:
                    per_day.setdefault(key, []).append(group)
    results: list[BronzeWriteResult] = []
    for key in sorted(per_day):
        facts = pd.concat(per_day[key], ignore_index=True).sort_values(
            ["valid_time", "location", "variable", "lead_days"], ignore_index=True
        )
        results.append(
            write_bronze_partition(
                facts,
                root=resolved_settings.bronze_dir,
                source="open_meteo",
                table="weather_vintages",
                partition={"valid_date": key},
                request_params={
                    "locations": ",".join(names),
                    "model": model,
                    "day": key,
                    "span": f"{start.isoformat()}/{end.isoformat()}",
                },
                source_url=OPEN_METEO_BASE_URL,
            )
        )
    results.sort(key=lambda result: str(result.path))
    return results


def materialize_agsi_day(
    gas_day: date,
    *,
    settings: Settings | None = None,
    client: AgsiClient | None = None,
    country: str = "DE",
    include_eu: bool = True,
) -> BronzeWriteResult:
    """Fetch gas storage for ``gas_day`` (country + EU aggregate) into bronze."""
    resolved_settings = settings if settings is not None else Settings.from_env()
    resolved_client = client if client is not None else AgsiClient(resolved_settings.agsi_api_key)
    frames = [resolved_client.fetch_country(country, gas_day, gas_day)]
    scopes = [f"country:{country.upper()}"]
    if include_eu:
        frames.append(resolved_client.fetch_eu(gas_day, gas_day))
        scopes.append("eu")
    facts = pd.concat(frames, ignore_index=True).sort_values(
        ["gas_day", "scope"], ignore_index=True
    )
    return write_bronze_partition(
        facts,
        root=resolved_settings.bronze_dir,
        source="agsi",
        table="storage",
        partition={"gas_day": gas_day.isoformat()},
        request_params={"scopes": ",".join(scopes), "day": gas_day.isoformat()},
        source_url=AGSI_BASE_URL,
    )


def materialize_agsi_range(
    start: date,
    end: date,
    *,
    settings: Settings | None = None,
    client: AgsiClient | None = None,
    country: str = "DE",
    include_eu: bool = True,
) -> list[BronzeWriteResult]:
    """Backfill gas storage for ``[start, end]``, skipping present partitions.

    Fetches the missing span once per scope (the API paginates) and writes
    one bronze partition per gas day. Days with no returned rows are left
    unwritten so a later run retries them.
    """
    if end < start:
        raise ValueError("end must not be before start")
    resolved_settings = settings if settings is not None else Settings.from_env()
    resolved_client = client if client is not None else AgsiClient(resolved_settings.agsi_api_key)
    existing = {
        partition["gas_day"]
        for partition in list_bronze_partitions(resolved_settings.bronze_dir, "agsi", "storage")
        if "gas_day" in partition
    }
    missing = [day for day in _day_range(start, end) if day.isoformat() not in existing]
    if not missing:
        return []
    wanted = {day.isoformat() for day in missing}
    frames = [resolved_client.fetch_country(country, missing[0], missing[-1])]
    scopes = [f"country:{country.upper()}"]
    if include_eu:
        frames.append(resolved_client.fetch_eu(missing[0], missing[-1]))
        scopes.append("eu")
    combined = pd.concat(frames, ignore_index=True)
    keys = combined["gas_day"].map(
        lambda day: day.isoformat() if isinstance(day, date) else str(day)
    )
    results: list[BronzeWriteResult] = []
    for key in sorted(set(keys) & wanted):
        facts = combined[keys == key].sort_values(["gas_day", "scope"], ignore_index=True)
        results.append(
            write_bronze_partition(
                facts,
                root=resolved_settings.bronze_dir,
                source="agsi",
                table="storage",
                partition={"gas_day": key},
                request_params={
                    "scopes": ",".join(scopes),
                    "day": key,
                    "span": f"{start.isoformat()}/{end.isoformat()}",
                },
                source_url=AGSI_BASE_URL,
            )
        )
    results.sort(key=lambda result: str(result.path))
    return results


def materialize_prices_csv(
    *,
    settings: Settings | None = None,
    provider: PriceProvider | None = None,
    extra_params: Mapping[str, str] | None = None,
) -> BronzeWriteResult:
    """Load the full CSV price history into one bronze partition.

    Args:
        extra_params: Extra ``request_params`` sidecar entries (e.g. the
            synthetic generator's provenance stamp).
    """
    resolved_settings = settings if settings is not None else Settings.from_env()
    if provider is None:
        if resolved_settings.price_csv_path is None:
            raise PriceProviderError("DDESK_PRICE_CSV_PATH is not set")
        resolved_provider: PriceProvider = CsvPriceProvider(resolved_settings.price_csv_path)
    else:
        resolved_provider = provider
    facts = resolved_provider.get_prices(None, None)
    return write_bronze_partition(
        facts,
        root=resolved_settings.bronze_dir,
        source="prices",
        table="ttf_eua",
        partition={"history": "full"},
        request_params={
            "provider": resolved_provider.name,
            "is_proxy": str(resolved_provider.is_proxy),
            **dict(extra_params or {}),
        },
    )


def materialize_proxy_prices(
    start: date,
    end: date,
    *,
    settings: Settings | None = None,
    provider: ProxyPriceProvider | None = None,
    extra_params: Mapping[str, str] | None = None,
) -> BronzeWriteResult:
    """Write one explicitly bounded proxy-price partition (plumbing only).

    Args:
        extra_params: Extra ``request_params`` sidecar entries (e.g. the
            synthetic generator's provenance stamp).
    """
    resolved_settings = settings if settings is not None else Settings.from_env()
    resolved_provider = (
        provider
        if provider is not None
        else ProxyPriceProvider(allow_proxy=resolved_settings.allow_proxy_prices)
    )
    facts = resolved_provider.get_prices(start, end)
    return write_bronze_partition(
        facts,
        root=resolved_settings.bronze_dir,
        source="prices",
        table="ttf_eua_proxy",
        partition={"start_date": start.isoformat(), "end_date": end.isoformat()},
        request_params={
            "provider": resolved_provider.name,
            "start": start.isoformat(),
            "end": end.isoformat(),
            **dict(extra_params or {}),
        },
    )


def check_bronze_freshness(
    root: Path,
    source: str,
    table: str,
    *,
    partition_key: str,
    sla_hours: float,
    now: datetime,
) -> FreshnessReport:
    """Evaluate whether the latest ``partition_key`` partition is within the SLA.

    Age is measured from the end of the latest partition day: data for day D is
    expected once D is over, plus ``sla_hours``. Unparseable partition values
    and missing partitions fail the check instead of passing silently.
    """
    moment = ensure_utc(now)
    values = [
        partition[partition_key]
        for partition in list_bronze_partitions(root, source, table)
        if partition_key in partition
    ]
    if not values:
        return FreshnessReport(source, table, None, None, sla_hours, False, "no partitions found")
    latest = max(values)
    try:
        day = date.fromisoformat(latest)
    except ValueError:
        return FreshnessReport(
            source,
            table,
            latest,
            None,
            sla_hours,
            False,
            f"partition {latest!r} is not an ISO date",
        )
    day_end = datetime.combine(day + timedelta(days=1), dt_time.min, tzinfo=timezone.utc)
    age_hours = (moment - day_end).total_seconds() / 3600
    passed = age_hours <= sla_hours
    return FreshnessReport(
        source,
        table,
        latest,
        age_hours,
        sla_hours,
        passed,
        f"latest {partition_key}={latest} is {age_hours:.1f}h old (SLA {sla_hours:.0f}h)",
    )
