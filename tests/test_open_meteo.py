"""Tests for ingestion.open_meteo: params, vintage mapping, error shapes."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import requests

from ingestion.http import RetryConfig
from ingestion.open_meteo import (
    BASE_URL,
    HISTORICAL_BASE_URL,
    LOCATIONS,
    OpenMeteoClient,
    OpenMeteoError,
    hourly_variables,
    parse_forecast_response,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _payload() -> dict:
    return json.loads((FIXTURES / "open_meteo_day.json").read_text())


def _transport_with(payload: object, calls: list, status: int = 200):
    def transport(url: str, params: dict, headers: dict) -> requests.Response:
        calls.append((url, params, headers))
        response = requests.Response()
        response.status_code = status
        response._content = json.dumps(payload).encode()
        response.url = url
        return response

    return transport


def test_hourly_variables_cover_day0_and_both_leads() -> None:
    names = hourly_variables()
    assert len(names) == 9
    for variable in ("temperature_2m", "wind_speed_100m", "shortwave_radiation"):
        assert variable in names
        assert f"{variable}_previous_day1" in names
        assert f"{variable}_previous_day2" in names


def test_fetch_day_sends_documented_params() -> None:
    calls: list = []
    client = OpenMeteoClient(today=date(2025, 1, 16), transport=_transport_with(_payload(), calls))
    frame = client.fetch_day("north", date(2025, 1, 15))
    assert len(frame) == 27  # 3 hours x 3 variables x 3 leads
    assert len(calls) == 1
    url, params, _ = calls[0]
    assert url == BASE_URL
    assert params["latitude"] == "53.5511"
    assert params["longitude"] == "9.9937"
    assert params["timezone"] == "UTC"
    assert params["temperature_unit"] == "celsius"
    assert params["wind_speed_unit"] == "ms"
    assert params["start_date"] == "2025-01-15"
    assert params["end_date"] == "2025-01-15"
    assert "models" not in params
    assert set(params["hourly"].split(",")) == set(hourly_variables())


def test_fetch_day_passes_model_override() -> None:
    calls: list = []
    client = OpenMeteoClient(model="icon_seamless", transport=_transport_with(_payload(), calls))
    client.fetch_day(LOCATIONS["south"], date(2025, 1, 15))
    assert calls[0][1]["models"] == "icon_seamless"
    assert calls[0][1]["latitude"] == "48.1351"


def test_parse_maps_vintages_and_keeps_null_as_nan() -> None:
    frame = parse_forecast_response(_payload(), "north")

    def value(variable: str, lead: int, hour: str) -> float:
        rows = frame[
            (frame["variable"] == variable)
            & (frame["lead_days"] == lead)
            & (frame["valid_time"] == pd.Timestamp(hour, tz="UTC"))
        ]
        assert len(rows) == 1
        return float(rows["value"].iloc[0])

    assert value("temperature_2m", 0, "2025-01-15 00:00") == 1.5
    assert value("wind_speed_100m", 2, "2025-01-15 02:00") == 13.0
    assert pd.isna(value("wind_speed_100m", 1, "2025-01-15 02:00"))
    day2 = frame[(frame["variable"] == "temperature_2m") & (frame["lead_days"] == 2)]
    assert (day2["as_of_time"] == day2["valid_time"] - pd.Timedelta(days=2)).all()
    day0 = frame[frame["lead_days"] == 0]
    assert (day0["as_of_time"] == day0["valid_time"]).all()
    assert (frame["valid_end"] == frame["valid_time"] + pd.Timedelta(hours=1)).all()
    assert set(frame["location"]) == {"north"}
    assert frame["valid_time"].is_monotonic_increasing


def test_unknown_location_raises() -> None:
    client = OpenMeteoClient(transport=_transport_with(_payload(), []))
    with pytest.raises(OpenMeteoError, match="unknown location"):
        client.fetch_day("atlantis", date(2025, 1, 15))


def test_api_error_payload_raises() -> None:
    with pytest.raises(OpenMeteoError, match="exceeded"):
        parse_forecast_response({"error": True, "reason": "quota exceeded"}, "north")


def test_structural_defects_raise() -> None:
    with pytest.raises(OpenMeteoError, match="'hourly'"):
        parse_forecast_response({"hourly": None}, "north")
    with pytest.raises(OpenMeteoError, match="hourly.time"):
        parse_forecast_response({"hourly": {"time": []}}, "north")
    payload = _payload()
    del payload["hourly"]["wind_speed_100m_previous_day2"]
    with pytest.raises(OpenMeteoError, match="wind_speed_100m_previous_day2"):
        parse_forecast_response(payload, "north")
    payload = _payload()
    payload["hourly"]["temperature_2m"].append(9.9)
    with pytest.raises(OpenMeteoError, match="ragged length"):
        parse_forecast_response(payload, "north")
    payload = _payload()
    payload["utc_offset_seconds"] = 3600
    with pytest.raises(OpenMeteoError, match="UTC"):
        parse_forecast_response(payload, "north")
    with pytest.raises(OpenMeteoError, match="unexpected JSON shape"):
        parse_forecast_response([1, 2, 3], "north")  # type: ignore[arg-type]


def test_bad_values_raise() -> None:
    payload = _payload()
    payload["hourly"]["temperature_2m"][0] = "hot"
    with pytest.raises(OpenMeteoError, match="bad value"):
        parse_forecast_response(payload, "north")
    payload = _payload()
    payload["hourly"]["time"][0] = "not-a-time"
    with pytest.raises(OpenMeteoError, match="hourly.time entry"):
        parse_forecast_response(payload, "north")


def test_transport_failures_wrapped() -> None:
    client = OpenMeteoClient(
        transport=_transport_with({"error": False}, [], status=500),
        retry_config=RetryConfig(max_attempts=1),
    )
    with pytest.raises(OpenMeteoError, match="status 500"):
        client.fetch_day("north", date(2025, 1, 15))

    def bad_json(url: str, params: dict, headers: dict) -> requests.Response:
        response = requests.Response()
        response.status_code = 200
        response._content = b"<html>nope</html>"
        response.url = url
        return response

    with pytest.raises(OpenMeteoError, match="not valid JSON"):
        OpenMeteoClient(transport=bad_json).fetch_day("north", date(2025, 1, 15))


def test_client_validates_options() -> None:
    with pytest.raises(ValueError, match="rate_per_minute"):
        OpenMeteoClient(rate_per_minute=0)
    with pytest.raises(ValueError, match="timeout_seconds"):
        OpenMeteoClient(timeout_seconds=0)
    with pytest.raises(ValueError, match="recent_days"):
        OpenMeteoClient(recent_days=-1)


def test_routing_old_dates_go_historical_recent_stay_standard() -> None:
    calls: list = []
    client = OpenMeteoClient(today=date(2026, 12, 18), transport=_transport_with(_payload(), calls))
    client.fetch_day("north", date(2025, 1, 15))
    assert calls[-1][0] == HISTORICAL_BASE_URL
    client.fetch_day("north", date(2026, 12, 15))
    assert calls[-1][0] == BASE_URL
    # Boundary: exactly recent_days old routes historical.
    client.fetch_day("north", date(2026, 12, 11))
    assert calls[-1][0] == HISTORICAL_BASE_URL


def test_routing_can_pin_standard_endpoint() -> None:
    calls: list = []
    client = OpenMeteoClient(
        historical_base_url=None,
        today=date(2026, 12, 18),
        transport=_transport_with(_payload(), calls),
    )
    client.fetch_day("north", date(2025, 1, 15))
    assert calls[-1][0] == BASE_URL


def test_fetch_range_sends_span_and_splits_straddle() -> None:
    calls: list = []
    client = OpenMeteoClient(today=date(2026, 12, 18), transport=_transport_with(_payload(), calls))
    client.fetch_range("central", date(2025, 1, 10), date(2025, 1, 15))
    url, params, _ = calls[-1]
    assert url == HISTORICAL_BASE_URL
    assert params["start_date"] == "2025-01-10"
    assert params["end_date"] == "2025-01-15"
    with pytest.raises(ValueError, match="end must not be before start"):
        client.fetch_range("central", date(2025, 1, 15), date(2025, 1, 10))
    # Straddling range: one historical request + one standard request.
    before = len(calls)
    frame = client.fetch_range("central", date(2026, 12, 1), date(2026, 12, 18))
    assert len(calls) == before + 2
    assert calls[-2][0] == HISTORICAL_BASE_URL
    assert calls[-2][1]["start_date"] == "2026-12-01"
    assert calls[-2][1]["end_date"] == "2026-12-11"
    assert calls[-1][0] == BASE_URL
    assert calls[-1][1]["start_date"] == "2026-12-12"
    assert calls[-1][1]["end_date"] == "2026-12-18"
    assert len(frame) == 54  # fixture served twice, concatenated
