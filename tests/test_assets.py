"""Tests for ingestion.assets/definitions: Dagster wiring only.

Materialization logic is tested via ingestion.materialize without Dagster; these
tests assert the schedule/partitions/retry wiring and that the ``run_*``
partition bodies translate partition keys into helper calls. Full job execution
is left to ``dagster dev``/CI: this sandbox forbids even localhost sockets,
which Dagster's executor needs.
"""

from __future__ import annotations

import pytest

dagster = pytest.importorskip("dagster")

from pydantic import ValidationError  # noqa: E402

from ingestion import assets, definitions  # noqa: E402
from ingestion.bronze import BronzeWriteResult  # noqa: E402


def test_definitions_wire_nine_assets_seven_checks_job_and_schedule() -> None:
    assert len(definitions.defs.assets) == 9
    assert len(definitions.defs.asset_checks) == 7
    assert [job.name for job in definitions.defs.jobs] == ["bronze_daily"]
    assert len(definitions.defs.schedules) == 1


def test_partitioned_assets_share_partitions_and_retry_policy() -> None:
    partitioned = [
        assets.entsoe_da_prices_bronze,
        assets.entsoe_load_actual_bronze,
        assets.entsoe_load_forecast_bronze,
        assets.entsoe_wind_solar_forecast_bronze,
        assets.entsoe_generation_actual_bronze,
        assets.open_meteo_weather_bronze,
        assets.agsi_storage_bronze,
    ]
    for asset_def in partitioned:
        assert asset_def.partitions_def is assets.BRONZE_PARTITIONS
        assert asset_def.op.retry_policy is not None
        assert asset_def.op.retry_policy.max_retries == 3
        assert asset_def.op.retry_policy.delay == 30
    assert assets.prices_csv_bronze.partitions_def is None
    assert assets.proxy_prices_bronze.partitions_def is None


def test_manual_assets_live_outside_the_daily_group() -> None:
    assert set(assets.proxy_prices_bronze.group_names_by_key.values()) == {"bronze_manual"}
    assert set(assets.prices_csv_bronze.group_names_by_key.values()) == {"bronze_manual"}
    assert set(assets.entsoe_da_prices_bronze.group_names_by_key.values()) == {"bronze"}


def test_proxy_config_requires_explicit_bounds() -> None:
    config = assets.ProxyRangeConfig(start_date="2025-01-02", end_date="2025-01-03")
    assert (config.start_date, config.end_date) == ("2025-01-02", "2025-01-03")
    with pytest.raises(ValidationError):
        assets.ProxyRangeConfig(start_date="2025-01-02")  # type: ignore[call-arg]


def test_partition_bodies_translate_keys_into_helper_calls(tmp_path, monkeypatch) -> None:
    seen: dict = {}

    def stub(delivery_day, kind, *, settings=None, client=None) -> BronzeWriteResult:
        seen["day"] = delivery_day.isoformat()
        seen["kind"] = kind
        return BronzeWriteResult(path=tmp_path / "data.parquet", rows=3, sha256="abc", changed=True)

    monkeypatch.setattr(assets, "materialize_entsoe_table", stub)
    result = assets.run_entsoe_partition("2024-01-15", "da_prices")
    assert seen == {"day": "2024-01-15", "kind": "da_prices"}
    assert result.metadata["rows"].value == 3
    assert result.metadata["changed"].value is True
    with pytest.raises(ValueError, match="Invalid isoformat"):
        assets.run_entsoe_partition("not-a-date", "da_prices")
