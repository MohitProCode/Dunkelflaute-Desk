"""Dagster assets, freshness checks, job, and schedule for bronze ingestion.

Every ``@asset`` here is a thin adapter over :mod:`ingestion.materialize` (pure
logic, tested without Dagster); this module only wires partitioning, retries,
freshness checks, and the daily schedule. Partitioned assets share daily
``delivery_date``/``valid_date``/``gas_day`` partitions starting 2024-01-01; the
price assets are manual (CSV snapshot) or config-driven (proxy range).

Note: this module deliberately omits ``from __future__ import annotations``.
Dagster compares the ``context`` and return annotations by identity at
decoration time, and stringified annotations fail that check.
"""

from collections.abc import Mapping
from datetime import date, datetime, timezone

from dagster import (
    AssetCheckResult,
    AssetExecutionContext,
    AssetSelection,
    Backoff,
    Config,
    DailyPartitionsDefinition,
    MaterializeResult,
    MetadataValue,
    RetryPolicy,
    asset,
    asset_check,
    build_schedule_from_partitioned_job,
    define_asset_job,
)

from common.config import Settings
from ingestion.bronze import BronzeWriteResult
from ingestion.materialize import (
    check_bronze_freshness,
    materialize_agsi_day,
    materialize_entsoe_table,
    materialize_open_meteo_day,
    materialize_prices_csv,
    materialize_proxy_prices,
)

__all__ = [
    "AGSI_SLA_HOURS",
    "BRONZE_PARTITIONS",
    "ENTSOE_SLA_HOURS",
    "OPEN_METEO_SLA_HOURS",
    "RETRY_POLICY",
    "ProxyRangeConfig",
    "agsi_storage_bronze",
    "agsi_storage_fresh",
    "bronze_daily_job",
    "bronze_daily_schedule",
    "entsoe_da_prices_bronze",
    "entsoe_da_prices_fresh",
    "entsoe_generation_actual_bronze",
    "entsoe_generation_actual_fresh",
    "entsoe_load_actual_bronze",
    "entsoe_load_actual_fresh",
    "entsoe_load_forecast_bronze",
    "entsoe_load_forecast_fresh",
    "entsoe_wind_solar_forecast_bronze",
    "entsoe_wind_solar_forecast_fresh",
    "open_meteo_weather_bronze",
    "open_meteo_weather_fresh",
    "prices_csv_bronze",
    "proxy_prices_bronze",
    "run_agsi_partition",
    "run_entsoe_partition",
    "run_open_meteo_partition",
]

#: Daily partitions (delivery/valid/gas day) from the start of the Open-Meteo
#: previous-runs archive.
BRONZE_PARTITIONS = DailyPartitionsDefinition(start_date="2024-01-01")
RETRY_POLICY = RetryPolicy(max_retries=3, delay=30, backoff=Backoff.EXPONENTIAL)
#: Starting freshness SLAs (hours after the partition day ends); tune from ops.
ENTSOE_SLA_HOURS = 36.0
OPEN_METEO_SLA_HOURS = 36.0
AGSI_SLA_HOURS = 36.0


class ProxyRangeConfig(Config):
    """Explicit date range for the proxy-price asset (keeps it idempotent)."""

    start_date: str
    end_date: str


def _result_metadata(result: BronzeWriteResult) -> Mapping[str, MetadataValue]:
    return {
        "rows": MetadataValue.int(result.rows),
        "sha256": MetadataValue.text(result.sha256),
        "changed": MetadataValue.bool(result.changed),
        "path": MetadataValue.path(str(result.path)),
    }


def run_entsoe_partition(partition_key: str, kind: str) -> MaterializeResult:
    """Run one ENTSO-E partition (asset body, directly testable)."""
    result = materialize_entsoe_table(date.fromisoformat(partition_key), kind)
    return MaterializeResult(metadata=_result_metadata(result))


def run_open_meteo_partition(partition_key: str) -> MaterializeResult:
    """Run one weather-vintage partition (asset body, directly testable)."""
    result = materialize_open_meteo_day(date.fromisoformat(partition_key))
    return MaterializeResult(metadata=_result_metadata(result))


def run_agsi_partition(partition_key: str) -> MaterializeResult:
    """Run one storage partition (asset body, directly testable)."""
    result = materialize_agsi_day(date.fromisoformat(partition_key))
    return MaterializeResult(metadata=_result_metadata(result))


def _freshness_check_result(
    source: str, table: str, partition_key: str, sla_hours: float
) -> AssetCheckResult:
    settings = Settings.from_env()
    report = check_bronze_freshness(
        settings.bronze_dir,
        source,
        table,
        partition_key=partition_key,
        sla_hours=sla_hours,
        now=datetime.now(timezone.utc),
    )
    age: MetadataValue = (
        MetadataValue.float(report.age_hours)
        if report.age_hours is not None
        else MetadataValue.text("unknown")
    )
    return AssetCheckResult(
        passed=report.passed,
        metadata={
            "latest_partition": MetadataValue.text(report.latest_partition or "none"),
            "age_hours": age,
            "sla_hours": MetadataValue.float(sla_hours),
            "detail": MetadataValue.text(report.detail),
        },
    )


@asset(
    partitions_def=BRONZE_PARTITIONS,
    retry_policy=RETRY_POLICY,
    group_name="bronze",
    description="ENTSO-E A44 day-ahead prices (SDAC + EXAA series) as raw bronze.",
)
def entsoe_da_prices_bronze(context: AssetExecutionContext) -> MaterializeResult:
    return run_entsoe_partition(context.partition_key, "da_prices")


@asset(
    partitions_def=BRONZE_PARTITIONS,
    retry_policy=RETRY_POLICY,
    group_name="bronze",
    description="ENTSO-E A65 realised total load as raw bronze.",
)
def entsoe_load_actual_bronze(context: AssetExecutionContext) -> MaterializeResult:
    return run_entsoe_partition(context.partition_key, "load_actual")


@asset(
    partitions_def=BRONZE_PARTITIONS,
    retry_policy=RETRY_POLICY,
    group_name="bronze",
    description="ENTSO-E A65 day-ahead load forecast as raw bronze.",
)
def entsoe_load_forecast_bronze(context: AssetExecutionContext) -> MaterializeResult:
    return run_entsoe_partition(context.partition_key, "load_forecast")


@asset(
    partitions_def=BRONZE_PARTITIONS,
    retry_policy=RETRY_POLICY,
    group_name="bronze",
    description="ENTSO-E A69 day-ahead wind/solar forecast as raw bronze.",
)
def entsoe_wind_solar_forecast_bronze(context: AssetExecutionContext) -> MaterializeResult:
    return run_entsoe_partition(context.partition_key, "wind_solar_forecast")


@asset(
    partitions_def=BRONZE_PARTITIONS,
    retry_policy=RETRY_POLICY,
    group_name="bronze",
    description="ENTSO-E A75 realised generation per type as raw bronze.",
)
def entsoe_generation_actual_bronze(context: AssetExecutionContext) -> MaterializeResult:
    return run_entsoe_partition(context.partition_key, "generation_actual")


@asset(
    partitions_def=BRONZE_PARTITIONS,
    retry_policy=RETRY_POLICY,
    group_name="bronze",
    description="Open-Meteo day-0/day-1/day-2 weather vintages as raw bronze.",
)
def open_meteo_weather_bronze(context: AssetExecutionContext) -> MaterializeResult:
    return run_open_meteo_partition(context.partition_key)


@asset(
    partitions_def=BRONZE_PARTITIONS,
    retry_policy=RETRY_POLICY,
    group_name="bronze",
    description="GIE AGSI+ gas storage (DE + EU) as raw bronze.",
)
def agsi_storage_bronze(context: AssetExecutionContext) -> MaterializeResult:
    return run_agsi_partition(context.partition_key)


@asset(
    group_name="bronze_manual",
    description="Full CSV TTF/EUA price history as one bronze partition.",
)
def prices_csv_bronze() -> MaterializeResult:
    return MaterializeResult(metadata=_result_metadata(materialize_prices_csv()))


@asset(
    group_name="bronze_manual",
    description="Explicitly bounded proxy TTF/EUA prices (plumbing only, never tradable).",
)
def proxy_prices_bronze(config: ProxyRangeConfig) -> MaterializeResult:
    result = materialize_proxy_prices(
        date.fromisoformat(config.start_date), date.fromisoformat(config.end_date)
    )
    return MaterializeResult(metadata=_result_metadata(result))


@asset_check(asset=entsoe_da_prices_bronze, description="Latest DA-price partition is within SLA.")
def entsoe_da_prices_fresh() -> AssetCheckResult:
    return _freshness_check_result("entsoe", "da_prices", "delivery_date", ENTSOE_SLA_HOURS)


@asset_check(asset=entsoe_load_actual_bronze, description="Latest load-actual partition is fresh.")
def entsoe_load_actual_fresh() -> AssetCheckResult:
    return _freshness_check_result("entsoe", "load_actual", "delivery_date", ENTSOE_SLA_HOURS)


@asset_check(
    asset=entsoe_load_forecast_bronze, description="Latest load-forecast partition is fresh."
)
def entsoe_load_forecast_fresh() -> AssetCheckResult:
    return _freshness_check_result("entsoe", "load_forecast", "delivery_date", ENTSOE_SLA_HOURS)


@asset_check(
    asset=entsoe_wind_solar_forecast_bronze,
    description="Latest wind/solar-forecast partition is fresh.",
)
def entsoe_wind_solar_forecast_fresh() -> AssetCheckResult:
    return _freshness_check_result(
        "entsoe", "wind_solar_forecast", "delivery_date", ENTSOE_SLA_HOURS
    )


@asset_check(
    asset=entsoe_generation_actual_bronze,
    description="Latest generation-actual partition is fresh.",
)
def entsoe_generation_actual_fresh() -> AssetCheckResult:
    return _freshness_check_result("entsoe", "generation_actual", "delivery_date", ENTSOE_SLA_HOURS)


@asset_check(
    asset=open_meteo_weather_bronze, description="Latest weather-vintage partition is fresh."
)
def open_meteo_weather_fresh() -> AssetCheckResult:
    return _freshness_check_result(
        "open_meteo", "weather_vintages", "valid_date", OPEN_METEO_SLA_HOURS
    )


@asset_check(asset=agsi_storage_bronze, description="Latest storage partition is fresh.")
def agsi_storage_fresh() -> AssetCheckResult:
    return _freshness_check_result("agsi", "storage", "gas_day", AGSI_SLA_HOURS)


bronze_daily_job = define_asset_job("bronze_daily", selection=AssetSelection.groups("bronze"))
bronze_daily_schedule = build_schedule_from_partitioned_job(bronze_daily_job)
