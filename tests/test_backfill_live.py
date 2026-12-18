"""Tests for research.backfill_live (offline, stub clients)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from common.config import Settings
from ingestion.agsi import gas_day_bounds_utc
from ingestion.bronze import list_bronze_partitions
from ingestion.entsoe import EntsoeQuery
from ingestion.open_meteo import Location
from ingestion.prices import CsvPriceProvider
from research.backfill_live import backfill, main

UTC = timezone.utc


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {"DDESK_ENTSOE_API_KEY": "KEY", "DDESK_AGSI_API_KEY": "KEY"},
        project_root_dir=tmp_path,
    )


class StubEntsoe:
    def fetch(self, query: EntsoeQuery) -> pd.DataFrame:
        hours = int((query.period_end - query.period_start).total_seconds() // 3600)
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


class StubOpenMeteo:
    def fetch_range(self, location: str | Location, start: date, end: date) -> pd.DataFrame:
        name = location if isinstance(location, str) else location.name
        rows = []
        day = start
        while day <= end:
            valid = datetime(day.year, day.month, day.day, tzinfo=UTC)
            rows.append(
                {
                    "valid_time": valid,
                    "valid_end": valid + timedelta(hours=1),
                    "as_of_time": valid - timedelta(days=2),
                    "location": name,
                    "variable": "temperature_2m",
                    "lead_days": 2,
                    "value": 1.5,
                }
            )
            day += timedelta(days=1)
        frame = pd.DataFrame(rows)
        for column in ("valid_time", "valid_end", "as_of_time"):
            frame[column] = pd.to_datetime(frame[column], utc=True)
        return frame


class StubAgsi:
    def _frame(self, scope: str, start: date, end: date) -> pd.DataFrame:
        rows = []
        day = start
        while day <= end:
            bounds_start, bounds_end = gas_day_bounds_utc(day)
            rows.append(
                {
                    "valid_time": bounds_start,
                    "valid_end": bounds_end,
                    "as_of_time": bounds_end + timedelta(hours=24),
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


def test_backfill_all_stages_and_resumes(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    csv_path = tmp_path / "prices.csv"
    csv_path.write_text("date,commodity,price\n2025-01-06,TTF,42.5\n2025-01-06,EUA,78.1\n")
    args: dict = {
        "settings": _settings(tmp_path),
        "entsoe_client": StubEntsoe(),
        "open_meteo_client": StubOpenMeteo(),
        "agsi_client": StubAgsi(),
        "price_provider": CsvPriceProvider(csv_path),
    }
    counts = backfill(date(2025, 1, 6), date(2025, 1, 7), tmp_path / "live", **args)
    assert counts == {"entsoe": 10, "weather": 2, "agsi": 2, "prices": 1}
    out = capsys.readouterr().out
    assert "[gaps] entsoe.da_prices: complete (2 days)" in out
    assert "[freshness/" in out
    bronze = tmp_path / "live" / "bronze"
    assert len(list_bronze_partitions(bronze, "entsoe", "da_prices")) == 2
    assert len(list_bronze_partitions(bronze, "open_meteo", "weather_vintages")) == 2
    assert len(list_bronze_partitions(bronze, "agsi", "storage")) == 2
    # Re-run writes nothing: every partition is present.
    rerun = backfill(date(2025, 1, 6), date(2025, 1, 7), tmp_path / "live", **args)
    assert rerun == {"entsoe": 0, "weather": 0, "agsi": 0, "prices": 0}


def test_backfill_validates_inputs(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    with pytest.raises(ValueError, match="end must not be before start"):
        backfill(date(2025, 1, 7), date(2025, 1, 6), tmp_path / "live", settings=settings)
    bare = Settings.from_env({}, project_root_dir=tmp_path)
    with pytest.raises(SystemExit, match="DDESK_ENTSOE_API_KEY"):
        backfill(
            date(2025, 1, 6),
            date(2025, 1, 7),
            tmp_path / "live",
            kinds=("entsoe",),
            settings=bare,
        )
    with pytest.raises(SystemExit, match="price CSV not found"):
        backfill(
            date(2025, 1, 6),
            date(2025, 1, 7),
            tmp_path / "live",
            kinds=("prices",),
            settings=bare,
        )
    assert main(["--kinds", "nope"]) == 2
