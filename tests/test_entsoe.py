"""Tests for ingestion.entsoe: queries, as-of rules, and XML parsing traps."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
import requests

from ingestion.entsoe import (
    BASE_URL,
    DE_LU_EIC,
    EntsoeClient,
    EntsoeError,
    EntsoeQuery,
    actuals_as_of,
    da_forecast_as_of,
    da_prices_as_of,
    da_prices_query,
    fetch_da_prices,
    fetch_load_actual,
    generation_actual_query,
    load_actual_query,
    load_forecast_query,
    parse_response,
    to_facts,
    wind_solar_forecast_query,
)
from ingestion.http import RetryConfig

FIXTURES = Path(__file__).parent / "fixtures"
UTC = timezone.utc


def _fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def _doc(inner: str) -> bytes:
    return (
        "<Publication_MarketDocument>"
        "<mRID>x</mRID><revisionNumber>1</revisionNumber><type>A65</type>"
        f"{inner}</Publication_MarketDocument>"
    ).encode()


def _series(
    points: str,
    *,
    curve: str = "A01",
    resolution: str = "PT60M",
    start: str = "2025-01-05T23:00Z",
    end: str = "2025-01-06T01:00Z",
) -> str:
    return (
        "<TimeSeries><mRID>s</mRID>"
        f"<curveType>{curve}</curveType>"
        "<Period><timeInterval>"
        f"<start>{start}</start><end>{end}</end>"
        f"</timeInterval><resolution>{resolution}</resolution>{points}</Period>"
        "</TimeSeries>"
    )


def _transport_with(payload: bytes, calls: list, status: int = 200):
    def transport(url: str, params: dict, headers: dict) -> requests.Response:
        calls.append((url, params, headers))
        response = requests.Response()
        response.status_code = status
        response._content = payload
        response.url = url
        return response

    return transport


def test_da_prices_query() -> None:
    query = da_prices_query(date(2025, 1, 6))
    params = query.to_params("KEY")
    assert params == {
        "securityToken": "KEY",
        "documentType": "A44",
        "periodStart": "202501052300",
        "periodEnd": "202501062300",
        "in_Domain": DE_LU_EIC,
        "out_Domain": DE_LU_EIC,
        "contract_MarketAgreement.type": "A01",
    }


def test_kind_queries() -> None:
    day = date(2025, 7, 7)
    assert load_actual_query(day).to_params("k")["processType"] == "A16"
    assert load_actual_query(day).to_params("k")["outBiddingZone_Domain"] == DE_LU_EIC
    assert load_forecast_query(day).to_params("k")["processType"] == "A01"
    wind = wind_solar_forecast_query(day).to_params("k")
    assert (wind["documentType"], wind["processType"], wind["in_Domain"]) == (
        "A69",
        "A01",
        DE_LU_EIC,
    )
    gen = generation_actual_query(day).to_params("k")
    assert (gen["documentType"], gen["processType"], gen["in_Domain"]) == ("A75", "A16", DE_LU_EIC)
    # Summer Berlin day in UTC: 2025-07-06 22:00Z .. 2025-07-07 22:00Z.
    assert wind["periodStart"] == "202507062200"
    assert wind["periodEnd"] == "202507072200"


def test_query_validation() -> None:
    start = datetime(2025, 1, 5, 23, 0, tzinfo=UTC)
    with pytest.raises(TypeError, match="tz-aware"):
        EntsoeQuery("A44", datetime(2025, 1, 5, 23, 0), start)
    with pytest.raises(ValueError, match="period_end"):
        EntsoeQuery("A44", start, start)


def test_query_span_end() -> None:
    query = da_prices_query(date(2025, 1, 6), end=date(2025, 1, 7))
    params = query.to_params("KEY")
    assert params["periodStart"] == "202501052300"
    assert params["periodEnd"] == "202501072300"
    assert (
        load_actual_query(date(2025, 1, 6), end=date(2025, 1, 6)).to_params("k")["periodEnd"]
        == "202501062300"
    )
    with pytest.raises(ValueError, match="end must not be before"):
        da_prices_query(date(2025, 1, 7), end=date(2025, 1, 6))


def test_as_of_rules() -> None:
    assert da_prices_as_of(date(2025, 1, 6)) == datetime(2025, 1, 5, 11, 45, tzinfo=UTC)
    assert da_forecast_as_of(date(2025, 1, 6)) == datetime(2025, 1, 5, 11, 0, tzinfo=UTC)
    assert da_forecast_as_of(date(2025, 7, 7)) == datetime(2025, 7, 6, 10, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="publication_hour_cet"):
        da_forecast_as_of(date(2025, 1, 6), publication_hour_cet=24)
    end = datetime(2025, 1, 6, 23, 0, tzinfo=UTC)
    assert actuals_as_of(end) == datetime(2025, 1, 13, 23, 0, tzinfo=UTC)
    with pytest.raises(TypeError, match="tz-aware"):
        actuals_as_of(datetime(2025, 1, 6, 23, 0))
    with pytest.raises(ValueError, match="embargo_days"):
        actuals_as_of(end, embargo_days=-1)


def test_parse_a44_keeps_both_auction_series() -> None:
    frame = parse_response(_fixture("entsoe_a44.xml"))
    assert frame["value"].tolist() == [120.5, 110.0, 119.75, 109.25]
    assert set(frame["value_type"]) == {"price.amount"}
    assert (
        frame["valid_start"].tolist()
        == [
            pd.Timestamp("2025-01-05 23:00", tz="UTC"),
            pd.Timestamp("2025-01-06 00:00", tz="UTC"),
        ]
        * 2
    )
    positions = sorted(
        json.loads(meta)["classificationSequence_AttributeInstanceComponent.position"]
        for meta in frame["series_metadata"]
    )
    assert positions == ["1", "1", "2", "2"]


def test_parse_a65_expands_quarter_hours() -> None:
    frame = parse_response(_fixture("entsoe_a65.xml"))
    assert frame["value"].tolist() == [55010.0, 54880.0, 54750.0, 54620.0]
    assert frame["valid_start"].tolist() == [
        pd.Timestamp("2025-01-05 23:00", tz="UTC"),
        pd.Timestamp("2025-01-05 23:15", tz="UTC"),
        pd.Timestamp("2025-01-05 23:30", tz="UTC"),
        pd.Timestamp("2025-01-05 23:45", tz="UTC"),
    ]
    assert (frame["valid_end"] - frame["valid_start"]).unique().tolist() == [
        pd.Timedelta(minutes=15)
    ]


def test_parse_a03_forward_fills_omitted_points() -> None:
    frame = parse_response(_fixture("entsoe_a03.xml"))
    assert frame["value"].tolist() == [54000.0, 54000.0]
    assert frame["valid_start"].tolist() == [
        pd.Timestamp("2025-01-05 23:00", tz="UTC"),
        pd.Timestamp("2025-01-06 00:00", tz="UTC"),
    ]


def test_parse_a75_keeps_fuel_metadata() -> None:
    frame = parse_response(_fixture("entsoe_a75.xml"))
    assert frame["value"].tolist() == [0.0, 18230.0]
    fuels = sorted(json.loads(meta)["MktPSRType.psrType"] for meta in frame["series_metadata"])
    assert fuels == ["B16", "B19"]


def test_no_matching_data_returns_typed_empty_frame() -> None:
    frame = parse_response(_fixture("entsoe_ack_empty.xml"))
    assert len(frame) == 0
    assert list(frame.columns) == [
        "valid_start",
        "valid_end",
        "value",
        "value_type",
        "series_metadata",
    ]
    assert str(frame["valid_start"].dtype) == "datetime64[ns, UTC]"


def test_ambiguous_999_with_other_text_raises() -> None:
    ack = (
        b"<Acknowledgement_MarketDocument><Reason><code>999</code>"
        b"<text>The requested time period is too long</text>"
        b"</Reason></Acknowledgement_MarketDocument>"
    )
    with pytest.raises(EntsoeError, match="period is too long"):
        parse_response(ack)


def test_other_acknowledgement_raises() -> None:
    ack = (
        b"<Acknowledgement_MarketDocument><Reason><code>998</code>"
        b"<text>Invalid bidding zone</text>"
        b"</Reason></Acknowledgement_MarketDocument>"
    )
    with pytest.raises(EntsoeError, match="Invalid bidding zone"):
        parse_response(ack)


def test_malformed_responses_raise() -> None:
    with pytest.raises(EntsoeError, match="not valid XML"):
        parse_response(b"<broken")
    with pytest.raises(EntsoeError, match="ZIP archive"):
        parse_response(b"PK\x03\x04junk")
    with pytest.raises(EntsoeError, match="unexpected root"):
        parse_response(b"<SomethingElse/>")


def test_unsupported_resolution_raises() -> None:
    point = "<Point><position>1</position><quantity>1</quantity></Point>"
    doc = _doc(_series(point, resolution="P1M", start="2025-01-01T00:00Z", end="2025-02-01T00:00Z"))
    with pytest.raises(EntsoeError, match="unsupported resolution 'P1M'"):
        parse_response(doc)


def test_non_multiple_period_raises() -> None:
    point = "<Point><position>1</position><quantity>1</quantity></Point>"
    doc = _doc(_series(point, start="2025-01-05T23:00Z", end="2025-01-05T23:30Z"))
    with pytest.raises(EntsoeError, match="not a multiple of resolution"):
        parse_response(doc)


def test_point_defects_raise() -> None:
    dup = (
        "<Point><position>1</position><quantity>1</quantity></Point>"
        "<Point><position>1</position><quantity>2</quantity></Point>"
    )
    with pytest.raises(EntsoeError, match="duplicated position"):
        parse_response(_doc(_series(dup)))
    mixed = (
        "<Point><position>1</position><quantity>1</quantity></Point>"
        "<Point><position>2</position><price.amount>2</price.amount></Point>"
    )
    with pytest.raises(EntsoeError, match="mixes"):
        parse_response(_doc(_series(mixed)))
    bad_value = "<Point><position>1</position><quantity>oops</quantity></Point>"
    with pytest.raises(EntsoeError, match="bad quantity value"):
        parse_response(_doc(_series(bad_value)))
    with pytest.raises(EntsoeError, match="no Point elements"):
        parse_response(_doc(_series("")))


def test_fetch_sends_redactable_params_and_parses() -> None:
    calls: list = []
    transport = _transport_with(_fixture("entsoe_a44.xml"), calls)
    client = EntsoeClient("SECRET-KEY", transport=transport)
    frame = client.fetch(da_prices_query(date(2025, 1, 6)))
    assert len(frame) == 4
    assert len(calls) == 1
    url, params, _ = calls[0]
    assert url == BASE_URL
    assert params["securityToken"] == "SECRET-KEY"
    assert params["documentType"] == "A44"


def test_fetch_requires_api_key() -> None:
    with pytest.raises(EntsoeError, match="DDESK_ENTSOE_API_KEY"):
        EntsoeClient(None).fetch(da_prices_query(date(2025, 1, 6)))


def test_fetch_error_redacts_key() -> None:
    def transport(url: str, params: dict, headers: dict) -> requests.Response:
        response = requests.Response()
        response.status_code = 500
        response._content = b"oops"
        response.url = f"{url}?securityToken=SECRET-KEY"
        return response

    client = EntsoeClient(
        "SECRET-KEY", transport=transport, retry_config=RetryConfig(max_attempts=1)
    )
    with pytest.raises(EntsoeError) as exc_info:
        client.fetch(da_prices_query(date(2025, 1, 6)))
    assert "SECRET-KEY" not in str(exc_info.value)
    assert "***" in str(exc_info.value)


def test_client_validates_options() -> None:
    with pytest.raises(ValueError, match="rate_per_minute"):
        EntsoeClient("k", rate_per_minute=0)
    with pytest.raises(ValueError, match="timeout_seconds"):
        EntsoeClient("k", timeout_seconds=0)


def test_to_facts_attaches_as_of() -> None:
    points = parse_response(_fixture("entsoe_a65.xml"))
    facts = to_facts(points, datetime(2025, 1, 5, 11, 45, tzinfo=UTC))
    assert (facts["valid_time"] == points["valid_start"]).all()
    assert set(facts["as_of_time"]) == {pd.Timestamp("2025-01-05 11:45", tz="UTC")}
    assert list(facts.columns) == [
        "valid_time",
        "valid_end",
        "as_of_time",
        "value",
        "value_type",
        "series_metadata",
    ]
    empty = to_facts(parse_response(_fixture("entsoe_ack_empty.xml")), datetime.now(UTC))
    assert len(empty) == 0
    assert str(empty["as_of_time"].dtype) == "datetime64[ns, UTC]"
    with pytest.raises(TypeError, match="tz-aware"):
        to_facts(points, datetime(2025, 1, 5, 11, 45))
    with pytest.raises(KeyError, match="value_type"):
        to_facts(points.drop(columns=["value_type"]), datetime.now(UTC))


def test_kind_fetchers_attach_kind_as_of() -> None:
    calls: list = []
    client = EntsoeClient("k", transport=_transport_with(_fixture("entsoe_a44.xml"), calls))
    prices = fetch_da_prices(client, date(2025, 1, 6))
    assert set(prices["as_of_time"]) == {pd.Timestamp("2025-01-05 11:45", tz="UTC")}
    client2 = EntsoeClient("k", transport=_transport_with(_fixture("entsoe_a65.xml"), []))
    actual = fetch_load_actual(client2, date(2025, 1, 6))
    assert set(actual["as_of_time"]) == {pd.Timestamp("2025-01-13 23:00", tz="UTC")}


def test_gl_market_document_parses_like_publication_document() -> None:
    # Live A65/A69/A75 answers arrive as GL_MarketDocument (Dec 2026).
    points = (
        "<Point><position>1</position><quantity>52000</quantity></Point>"
        "<Point><position>2</position><quantity>51000</quantity></Point>"
    )
    inner = _series(points)
    payload = (
        '<GL_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:'
        'generationloaddocument:3:0">'
        "<mRID>x</mRID><revisionNumber>1</revisionNumber><type>A65</type>"
        f"{inner}</GL_MarketDocument>"
    ).encode()
    frame = parse_response(payload)
    assert frame["value"].tolist() == [52000.0, 51000.0]
    assert frame["value_type"].tolist() == ["quantity", "quantity"]
