"""Tests for ingestion.agsi: gas days, pagination, parsing, as-of rules."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
import requests

from ingestion.agsi import AgsiClient, AgsiError, gas_day_bounds_utc, parse_storage_response
from ingestion.http import RetryConfig

FIXTURES = Path(__file__).parent / "fixtures"
UTC = timezone.utc


def _page(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def _json_response(payload: object, status: int = 200) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(payload).encode()
    response.url = "https://agsi.gie.eu/api"
    return response


def test_gas_day_bounds_winter() -> None:
    start, end = gas_day_bounds_utc(date(2025, 1, 15))
    assert start == datetime(2025, 1, 15, 5, 0, tzinfo=UTC)
    assert end == datetime(2025, 1, 16, 5, 0, tzinfo=UTC)


def test_gas_day_spring_forward_is_23_hours() -> None:
    # The 02:00 -> 03:00 transition on 2025-03-30 falls inside gas day 2025-03-29.
    start, end = gas_day_bounds_utc(date(2025, 3, 29))
    assert start == datetime(2025, 3, 29, 5, 0, tzinfo=UTC)
    assert end == datetime(2025, 3, 30, 4, 0, tzinfo=UTC)
    assert end - start == pd.Timedelta(hours=23)


def test_gas_day_fall_back_is_25_hours() -> None:
    # The 03:00 -> 02:00 transition on 2025-10-26 falls inside gas day 2025-10-25.
    start, end = gas_day_bounds_utc(date(2025, 10, 25))
    assert start == datetime(2025, 10, 25, 4, 0, tzinfo=UTC)
    assert end == datetime(2025, 10, 26, 5, 0, tzinfo=UTC)
    assert end - start == pd.Timedelta(hours=25)


def test_fetch_country_paginates_and_sorts_ascending() -> None:
    calls: list = []
    pages = {"1": _page("agsi_de_p1.json"), "2": _page("agsi_de_p2.json")}

    def transport(url: str, params: dict, headers: dict) -> requests.Response:
        calls.append((params, headers))
        return _json_response(pages[params["page"]])

    client = AgsiClient("KEY", page_size=2, transport=transport)
    frame = client.fetch_country("de", date(2025, 1, 14), date(2025, 1, 16))
    assert [params["page"] for params, _ in calls] == ["1", "2"]
    params, headers = calls[0]
    assert params["country"] == "DE"
    assert params["from"] == "2025-01-14"
    assert params["to"] == "2025-01-16"
    assert headers == {"x-key": "KEY"}
    assert frame["gas_day"].tolist() == [date(2025, 1, 14), date(2025, 1, 15), date(2025, 1, 16)]
    assert frame["full_pct"].tolist() == [63.7, 63.0, 62.4]
    assert set(frame["scope"]) == {"country:DE"}
    expected_as_of = datetime(2025, 1, 15, 5, 0, tzinfo=UTC) + pd.Timedelta(hours=24)
    assert frame["as_of_time"].iloc[0] == expected_as_of


def test_fetch_eu_uses_type_param() -> None:
    calls: list = []

    def transport(url: str, params: dict, headers: dict) -> requests.Response:
        calls.append(params)
        return _json_response({"data": []})

    frame = AgsiClient("KEY", transport=transport).fetch_eu(date(2025, 1, 15), date(2025, 1, 15))
    assert calls[0]["type"] == "eu"
    assert "country" not in calls[0]
    assert len(frame) == 0


def test_full_outside_range_raises() -> None:
    records = [{"gasDayStart": "2025-01-15", "full": 101.0}]
    with pytest.raises(AgsiError, match="outside \\[0, 100\\]"):
        parse_storage_response(records, "country:DE")


def test_optional_nulls_become_nan() -> None:
    records = [{"gasDayStart": "2025-01-15", "full": 63.0, "injection": None}]
    frame = parse_storage_response(records, "country:DE")
    assert pd.isna(frame["injection"].iloc[0])
    assert pd.isna(frame["gas_in_storage"].iloc[0])


def test_malformed_records_raise() -> None:
    with pytest.raises(AgsiError, match="bad record"):
        parse_storage_response(["nope"], "country:DE")
    with pytest.raises(AgsiError, match="bad gasDayStart"):
        parse_storage_response([{"gasDayStart": "15.01.2025", "full": 63.0}], "country:DE")
    with pytest.raises(AgsiError, match="missing full"):
        parse_storage_response([{"gasDayStart": "2025-01-15"}], "country:DE")
    with pytest.raises(AgsiError, match="bad withdrawal value"):
        parse_storage_response(
            [{"gasDayStart": "2025-01-15", "full": 63.0, "withdrawal": "lots"}], "country:DE"
        )


def test_bad_json_shapes_raise() -> None:
    def transport(url: str, params: dict, headers: dict) -> requests.Response:
        return _json_response({"nope": []})

    client = AgsiClient("KEY", transport=transport)
    with pytest.raises(AgsiError, match="'data' array"):
        client.fetch_country("DE", date(2025, 1, 15), date(2025, 1, 15))


def test_pagination_guard_refuses_silent_truncation() -> None:
    def transport(url: str, params: dict, headers: dict) -> requests.Response:
        return _json_response({"data": [{"gasDayStart": "2025-01-15", "full": 63.0}]})

    client = AgsiClient("KEY", page_size=1, max_pages=2, transport=transport)
    with pytest.raises(AgsiError, match="max_pages"):
        client.fetch_country("DE", date(2025, 1, 15), date(2025, 1, 15))


def test_transport_error_redacts_key() -> None:
    def transport(url: str, params: dict, headers: dict) -> requests.Response:
        return _json_response({"data": []}, status=500)

    client = AgsiClient("SECRET-KEY", transport=transport, retry_config=RetryConfig(max_attempts=1))
    with pytest.raises(AgsiError) as exc_info:
        client.fetch_country("DE", date(2025, 1, 15), date(2025, 1, 15))
    assert "SECRET-KEY" not in str(exc_info.value)


def test_client_validation() -> None:
    with pytest.raises(AgsiError, match="DDESK_AGSI_API_KEY"):
        AgsiClient(None).fetch_country("DE", date(2025, 1, 15), date(2025, 1, 15))
    client = AgsiClient("KEY")
    with pytest.raises(ValueError, match="end must not be before start"):
        client.fetch_country("DE", date(2025, 1, 16), date(2025, 1, 15))
    with pytest.raises(ValueError, match="page_size"):
        AgsiClient("KEY", page_size=0)
    with pytest.raises(ValueError, match="max_pages"):
        AgsiClient("KEY", max_pages=0)
    with pytest.raises(ValueError, match="rate_per_minute"):
        AgsiClient("KEY", rate_per_minute=0)


def test_string_encoded_numbers_parse() -> None:
    # Live API returns numbers as strings (Dec 2026).
    records = [
        {
            "gasDayStart": "2025-01-15",
            "full": "66.05",
            "gasInStorage": " 158.2 ",
            "workingGasVolume": "240",
            "injection": "310.5",
            "withdrawal": "4100",
        }
    ]
    frame = parse_storage_response(records, "country:DE")
    assert frame["full_pct"].iloc[0] == 66.05
    assert frame["gas_in_storage"].iloc[0] == 158.2
    assert frame["working_gas_volume"].iloc[0] == 240.0
    assert frame["injection"].iloc[0] == 310.5
    assert frame["withdrawal"].iloc[0] == 4100.0


def test_blank_and_garbage_strings_rejected() -> None:
    blank = [{"gasDayStart": "2025-01-15", "full": "  ", "injection": ""}]
    with pytest.raises(AgsiError, match="missing full"):
        parse_storage_response(blank, "country:DE")
    optional_blank = [{"gasDayStart": "2025-01-15", "full": 63.0, "injection": "  "}]
    assert pd.isna(parse_storage_response(optional_blank, "country:DE")["injection"].iloc[0])
    garbage = [{"gasDayStart": "2025-01-15", "full": "sixty"}]
    with pytest.raises(AgsiError, match="bad full value"):
        parse_storage_response(garbage, "country:DE")
    boolean = [{"gasDayStart": "2025-01-15", "full": True}]
    with pytest.raises(AgsiError, match="bad full value"):
        parse_storage_response(boolean, "country:DE")
