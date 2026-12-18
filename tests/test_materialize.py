"""Tests for ingestion.materialize (Dagster-free; no dagster import needed)."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from common.config import Settings
from ingestion.agsi import gas_day_bounds_utc, parse_storage_response
from ingestion.bronze import read_bronze_meta, read_bronze_partition
from ingestion.entsoe import EntsoeError, EntsoeQuery, parse_response
from ingestion.materialize import (
    ENTSOE_KINDS,
    check_bronze_freshness,
    materialize_agsi_day,
    materialize_agsi_range,
    materialize_entsoe_range,
    materialize_entsoe_table,
    materialize_open_meteo_day,
    materialize_open_meteo_range,
    materialize_prices_csv,
    materialize_proxy_prices,
)
from ingestion.open_meteo import Location, parse_forecast_response
from ingestion.prices import CsvPriceProvider, PriceProviderError, ProxyNotAllowedError

FIXTURES = Path(__file__).parent / "fixtures"
UTC = timezone.utc


def _settings(tmp_path: Path, **env: str) -> Settings:
    return Settings.from_env(env, project_root_dir=tmp_path)


class StubEntsoeClient:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.queries: list[EntsoeQuery] = []

    def fetch(self, query: EntsoeQuery) -> pd.DataFrame:
        self.queries.append(query)
        return parse_response(self.payload)


class StubOpenMeteoClient:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def fetch_day(self, location: str | Location, day: date) -> pd.DataFrame:
        name = location if isinstance(location, str) else location.name
        return parse_forecast_response(self.payload, name)


class StubAgsiClient:
    def __init__(self, records: list) -> None:
        self.records = records

    def fetch_country(self, country: str, start: date, end: date) -> pd.DataFrame:
        return parse_storage_response(self.records, f"country:{country}")

    def fetch_eu(self, start: date, end: date) -> pd.DataFrame:
        return parse_storage_response(self.records, "eu")


def _open_meteo_payload() -> dict:
    return json.loads((FIXTURES / "open_meteo_day.json").read_text())


def _agsi_records() -> list:
    records = []
    for name in ("agsi_de_p1.json", "agsi_de_p2.json"):
        records.extend(json.loads((FIXTURES / name).read_text())["data"])
    return records


def test_entsoe_kinds_cover_all_tables() -> None:
    assert ENTSOE_KINDS == (
        "da_prices",
        "generation_actual",
        "load_actual",
        "load_forecast",
        "wind_solar_forecast",
    )


def test_materialize_entsoe_table(tmp_path: Path) -> None:
    settings = _settings(tmp_path, DDESK_ENTSOE_API_KEY="KEY")
    payload = (FIXTURES / "entsoe_a44.xml").read_bytes()
    result = materialize_entsoe_table(
        date(2025, 1, 6), "da_prices", settings=settings, client=StubEntsoeClient(payload)
    )
    assert result.rows == 4
    assert result.path.parent.name == "delivery_date=2025-01-06"
    frame = read_bronze_partition(result.path.parent)
    assert set(frame["as_of_time"]) == {pd.Timestamp("2025-01-05 11:45", tz="UTC")}
    meta = read_bronze_meta(result.path.parent)
    assert meta["request_params"]["documentType"] == "A44"
    assert meta["request_params"]["securityToken"] == "***REDACTED***"
    assert "KEY" not in json.dumps(meta)


def test_materialize_entsoe_rejects_unknown_kind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown ENTSO-E kind"):
        materialize_entsoe_table(date(2025, 1, 6), "nope", settings=_settings(tmp_path))


class StubRangeEntsoeClient:
    """Serves one hourly point per UTC hour of the queried period."""

    def __init__(self, fail_spans: bool = False) -> None:
        self.fail_spans = fail_spans
        self.queries: list[EntsoeQuery] = []

    def fetch(self, query: EntsoeQuery) -> pd.DataFrame:
        self.queries.append(query)
        hours = int((query.period_end - query.period_start).total_seconds() // 3600)
        if self.fail_spans and hours > 24:
            raise EntsoeError("period too long")
        starts = pd.date_range(query.period_start, periods=hours, freq="h", tz="UTC")
        return pd.DataFrame(
            {
                "valid_start": starts,
                "valid_end": starts + pd.Timedelta(hours=1),
                "value": 100.0,
                "value_type": "price.amount",
                "series_metadata": '{"position": "1"}',
            }
        )


def test_materialize_entsoe_range_splits_berlin_days_with_day_as_of(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    client = StubRangeEntsoeClient()
    results = materialize_entsoe_range(
        date(2025, 1, 6), date(2025, 1, 7), "da_prices", settings=settings, client=client
    )
    assert len(client.queries) == 1  # one request for the whole span
    assert [result.path.parent.name for result in results] == [
        "delivery_date=2025-01-06",
        "delivery_date=2025-01-07",
    ]
    first = read_bronze_partition(results[0].path.parent)
    assert len(first) == 24
    assert set(first["as_of_time"]) == {pd.Timestamp("2025-01-05 11:45", tz="UTC")}
    second = read_bronze_partition(results[1].path.parent)
    assert set(second["as_of_time"]) == {pd.Timestamp("2025-01-06 11:45", tz="UTC")}
    meta = read_bronze_meta(results[0].path.parent)
    assert meta["request_params"]["documentType"] == "A44"
    assert meta["request_params"]["securityToken"] == "***REDACTED***"
    assert meta["request_params"]["day"] == "2025-01-06"
    # Re-run writes nothing: every partition is present.
    rerun = materialize_entsoe_range(
        date(2025, 1, 6), date(2025, 1, 7), "da_prices", settings=settings, client=client
    )
    assert rerun == []
    with pytest.raises(ValueError, match="unknown ENTSO-E kind"):
        materialize_entsoe_range(
            date(2025, 1, 6), date(2025, 1, 7), "nope", settings=settings, client=client
        )


def test_materialize_entsoe_range_halves_failing_spans(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    client = StubRangeEntsoeClient(fail_spans=True)
    results = materialize_entsoe_range(
        date(2025, 1, 6),
        date(2025, 1, 8),
        "load_actual",
        settings=settings,
        client=client,
    )
    assert [result.path.parent.name for result in results] == [
        "delivery_date=2025-01-06",
        "delivery_date=2025-01-07",
        "delivery_date=2025-01-08",
    ]
    # One failed 3-day span, one failed 2-day span, three daily fetches.
    assert len(client.queries) == 5
    frame = read_bronze_partition(results[0].path.parent)
    # Actuals as_of: delivery end + 7-day embargo.
    assert set(frame["as_of_time"]) == {pd.Timestamp("2025-01-13 23:00", tz="UTC")}


def test_materialize_entsoe_is_idempotent(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    payload = (FIXTURES / "entsoe_a65.xml").read_bytes()
    first = materialize_entsoe_table(
        date(2025, 1, 6), "load_actual", settings=settings, client=StubEntsoeClient(payload)
    )
    second = materialize_entsoe_table(
        date(2025, 1, 6), "load_actual", settings=settings, client=StubEntsoeClient(payload)
    )
    assert first.changed is True
    assert second.changed is False
    assert second.sha256 == first.sha256
    assert second.path.read_bytes() == first.path.read_bytes()


def test_materialize_open_meteo_day(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    result = materialize_open_meteo_day(
        date(2025, 1, 15),
        settings=settings,
        client=StubOpenMeteoClient(_open_meteo_payload()),
        locations=["north", "south"],
    )
    assert result.rows == 54
    frame = read_bronze_partition(result.path.parent)
    assert sorted(frame["location"].unique()) == ["north", "south"]
    meta = read_bronze_meta(result.path.parent)
    assert meta["request_params"]["locations"] == "north,south"


def test_materialize_open_meteo_validates_locations(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    client = StubOpenMeteoClient(_open_meteo_payload())
    with pytest.raises(ValueError, match="unknown locations"):
        materialize_open_meteo_day(
            date(2025, 1, 15), settings=settings, client=client, locations=["atlantis"]
        )
    with pytest.raises(ValueError, match="at least one location"):
        materialize_open_meteo_day(
            date(2025, 1, 15), settings=settings, client=client, locations=[]
        )


def test_materialize_agsi_day(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    result = materialize_agsi_day(
        date(2025, 1, 15), settings=settings, client=StubAgsiClient(_agsi_records())
    )
    assert result.rows == 6
    frame = read_bronze_partition(result.path.parent)
    assert sorted(frame["scope"].unique()) == ["country:DE", "eu"]
    single = materialize_agsi_day(
        date(2025, 1, 16),
        settings=settings,
        client=StubAgsiClient(_agsi_records()),
        include_eu=False,
    )
    assert read_bronze_partition(single.path.parent)["scope"].unique().tolist() == ["country:DE"]


class StubRangeOpenMeteoClient:
    """Serves one synthetic row per UTC day in the requested span."""

    def __init__(self, skip: set[date] | None = None) -> None:
        self.skip = skip or set()
        self.spans: list[tuple[str, date, date]] = []

    def fetch_range(self, location: str | Location, start: date, end: date) -> pd.DataFrame:
        name = location if isinstance(location, str) else location.name
        self.spans.append((name, start, end))
        rows = []
        day = start
        while day <= end:
            if day not in self.skip:
                valid = datetime(day.year, day.month, day.day, tzinfo=UTC)
                rows.append(
                    {
                        "valid_time": valid,
                        "valid_end": valid + pd.Timedelta(hours=1),
                        "as_of_time": valid - pd.Timedelta(days=2),
                        "location": name,
                        "variable": "temperature_2m",
                        "lead_days": 2,
                        "value": 1.5,
                    }
                )
            day += timedelta(days=1)
        frame = pd.DataFrame(
            rows,
            columns=[
                "valid_time",
                "valid_end",
                "as_of_time",
                "location",
                "variable",
                "lead_days",
                "value",
            ],
        )
        for column in ("valid_time", "valid_end", "as_of_time"):
            frame[column] = pd.to_datetime(frame[column], utc=True)
        return frame


def test_materialize_open_meteo_range_chunks_and_skips_present(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    client = StubRangeOpenMeteoClient()
    results = materialize_open_meteo_range(
        date(2025, 1, 10),
        date(2025, 1, 14),
        settings=settings,
        client=client,  # type: ignore[arg-type]
        locations=["north"],
        chunk_days=2,
    )
    assert [span[1:] for span in client.spans] == [
        (date(2025, 1, 10), date(2025, 1, 11)),
        (date(2025, 1, 12), date(2025, 1, 13)),
        (date(2025, 1, 14), date(2025, 1, 14)),
    ]
    assert len(results) == 5
    assert results[0].path.parent.name == "valid_date=2025-01-10"
    # Re-run writes nothing: every partition is present.
    rerun = materialize_open_meteo_range(
        date(2025, 1, 10),
        date(2025, 1, 14),
        settings=settings,
        client=client,  # type: ignore[arg-type]
        locations=["north"],
    )
    assert rerun == []
    with pytest.raises(ValueError, match="end must not be before start"):
        materialize_open_meteo_range(
            date(2025, 1, 14),
            date(2025, 1, 10),
            settings=settings,
            client=client,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="chunk_days"):
        materialize_open_meteo_range(
            date(2025, 1, 10),
            date(2025, 1, 14),
            settings=settings,
            client=client,  # type: ignore[arg-type]
            chunk_days=0,
        )


def test_materialize_open_meteo_range_leaves_gaps_for_retry(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    client = StubRangeOpenMeteoClient(skip={date(2025, 1, 11)})
    results = materialize_open_meteo_range(
        date(2025, 1, 10),
        date(2025, 1, 12),
        settings=settings,
        client=client,  # type: ignore[arg-type]
        locations=["north"],
    )
    assert [result.path.parent.name for result in results] == [
        "valid_date=2025-01-10",
        "valid_date=2025-01-12",
    ]


class StubRangeAgsiClient:
    """Serves one storage row per gas day in the requested span."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, date, date]] = []

    def _frame(self, scope: str, start: date, end: date) -> pd.DataFrame:
        self.calls.append((scope, start, end))
        rows = []
        day = start
        while day <= end:
            bounds_start, bounds_end = gas_day_bounds_utc(day)
            rows.append(
                {
                    "valid_time": bounds_start,
                    "valid_end": bounds_end,
                    "as_of_time": bounds_end + pd.Timedelta(hours=24),
                    "gas_day": day,
                    "scope": scope,
                    "full_pct": 60.0,
                    "gas_in_storage": 150.0,
                    "working_gas_volume": 240.0,
                    "injection": 300.0,
                    "withdrawal": 4000.0,
                }
            )
            day += timedelta(days=1)
        frame = pd.DataFrame(rows)
        for column in ("valid_time", "valid_end", "as_of_time"):
            frame[column] = pd.to_datetime(frame[column], utc=True)
        return frame

    def fetch_country(self, country: str, start: date, end: date) -> pd.DataFrame:
        return self._frame(f"country:{country}", start, end)

    def fetch_eu(self, start: date, end: date) -> pd.DataFrame:
        return self._frame("eu", start, end)


def test_materialize_agsi_range_fetches_once_and_splits_days(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    client = StubRangeAgsiClient()
    results = materialize_agsi_range(
        date(2025, 1, 14),
        date(2025, 1, 16),
        settings=settings,
        client=client,  # type: ignore[arg-type]
    )
    assert client.calls == [
        ("country:DE", date(2025, 1, 14), date(2025, 1, 16)),
        ("eu", date(2025, 1, 14), date(2025, 1, 16)),
    ]
    assert [result.path.parent.name for result in results] == [
        "gas_day=2025-01-14",
        "gas_day=2025-01-15",
        "gas_day=2025-01-16",
    ]
    frame = read_bronze_partition(results[0].path.parent)
    assert sorted(frame["scope"].unique()) == ["country:DE", "eu"]
    rerun = materialize_agsi_range(
        date(2025, 1, 14),
        date(2025, 1, 16),
        settings=settings,
        client=client,  # type: ignore[arg-type]
    )
    assert rerun == []
    with pytest.raises(ValueError, match="end must not be before start"):
        materialize_agsi_range(
            date(2025, 1, 16),
            date(2025, 1, 14),
            settings=settings,
            client=client,  # type: ignore[arg-type]
        )


def test_materialize_prices_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "prices.csv"
    csv_path.write_text("date,commodity,price\n2025-01-02,TTF,42.5\n2025-01-02,EUA,78.1\n")
    settings = _settings(tmp_path, DDESK_PRICE_CSV_PATH=str(csv_path))
    result = materialize_prices_csv(settings=settings)
    assert result.rows == 2
    assert result.path.parent.name == "history=full"
    meta = read_bronze_meta(result.path.parent)
    assert meta["request_params"]["is_proxy"] == "False"
    with pytest.raises(PriceProviderError, match="DDESK_PRICE_CSV_PATH"):
        materialize_prices_csv(settings=_settings(tmp_path))


def test_materialize_proxy_prices(tmp_path: Path) -> None:
    settings = _settings(tmp_path, DDESK_ALLOW_PROXY_PRICES="true")
    with pytest.warns(UserWarning, match="PROXY_CONSTANT"):
        result = materialize_proxy_prices(date(2025, 1, 2), date(2025, 1, 3), settings=settings)
    assert result.rows == 4
    assert "start_date=2025-01-02" in {part.name for part in result.path.parents}
    meta = read_bronze_meta(result.path.parent)
    assert meta["request_params"]["provider"] == "proxy-constant"
    with pytest.raises(ProxyNotAllowedError, match="DDESK_ALLOW_PROXY_PRICES"):
        materialize_proxy_prices(date(2025, 1, 2), date(2025, 1, 3), settings=_settings(tmp_path))


def test_check_bronze_freshness(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    payload = (FIXTURES / "entsoe_a65.xml").read_bytes()
    materialize_entsoe_table(
        date(2025, 1, 6), "load_actual", settings=settings, client=StubEntsoeClient(payload)
    )
    fresh = check_bronze_freshness(
        settings.bronze_dir,
        "entsoe",
        "load_actual",
        partition_key="delivery_date",
        sla_hours=36.0,
        now=datetime(2025, 1, 7, 12, 0, tzinfo=UTC),
    )
    assert fresh.passed is True
    assert fresh.latest_partition == "2025-01-06"
    assert fresh.age_hours == pytest.approx(12.0)
    stale = check_bronze_freshness(
        settings.bronze_dir,
        "entsoe",
        "load_actual",
        partition_key="delivery_date",
        sla_hours=36.0,
        now=datetime(2025, 1, 10, 12, 0, tzinfo=UTC),
    )
    assert stale.passed is False
    missing = check_bronze_freshness(
        settings.bronze_dir,
        "entsoe",
        "da_prices",
        partition_key="delivery_date",
        sla_hours=36.0,
        now=datetime(2025, 1, 7, 12, 0, tzinfo=UTC),
    )
    assert missing.passed is False
    assert missing.latest_partition is None
    with pytest.raises(TypeError, match="tz-aware"):
        check_bronze_freshness(
            settings.bronze_dir,
            "entsoe",
            "load_actual",
            partition_key="delivery_date",
            sla_hours=36.0,
            now=datetime(2025, 1, 7, 12, 0),
        )


def test_check_bronze_freshness_rejects_unparseable_partition(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    payload = (FIXTURES / "entsoe_a65.xml").read_bytes()
    client = StubEntsoeClient(payload)
    materialize_entsoe_table(date(2025, 1, 6), "load_actual", settings=settings, client=client)
    bad_dir = settings.bronze_dir / "entsoe" / "load_actual" / "delivery_date=not-a-date"
    bad_dir.mkdir(parents=True)
    (bad_dir / "data.parquet").write_bytes(b"junk")
    report = check_bronze_freshness(
        settings.bronze_dir,
        "entsoe",
        "load_actual",
        partition_key="delivery_date",
        sla_hours=36.0,
        now=datetime(2025, 1, 7, 12, 0, tzinfo=UTC),
    )
    assert report.passed is False
    assert "not-a-date" in report.detail


def test_csv_provider_name_recorded_for_explicit_provider(tmp_path: Path) -> None:
    csv_path = tmp_path / "prices.csv"
    csv_path.write_text("date,commodity,price\n2025-01-02,TTF,42.5\n")
    result = materialize_prices_csv(
        settings=_settings(tmp_path), provider=CsvPriceProvider(csv_path)
    )
    assert result.rows == 1
