"""ENTSO-E Transparency Platform client.

Access (verified December 2026 against ENTSO-E's public REST guide and
production write-ups; re-verify on new error shapes): register at
transparency.entsoe.eu, email transparency@entsoe.eu with subject "Restful API
access", then generate a security token under My Account. Requests are GETs to
https://web-api.tp.entsoe.eu/api with ``securityToken``, ``documentType``, area
codes, and a UTC ``yyyyMMddHHmm`` period. Answers are XML (IEC 62325). ENTSO-E
allows 400 requests/minute per token and bans the token for ~10 minutes on
excess, so this client defaults to 150/minute.

Traps encoded here (all covered by tests):

* A44 day-ahead prices carry TWO series for DE-LU: SDAC (classificationSequence
  position 1) and the EXAA auction (position 2). Both are bronzed with their
  series metadata; silver picks the trading series.
* Prices and load are quarter-hourly (PT15M) for DE-LU. The parser expands any
  PT15M/PT30M/PT60M/PT1H/PnD/PnW resolution and rejects month/year resolutions
  loudly instead of guessing.
* Under curveType A03, points repeating the previous value are OMITTED: the
  parser forward-fills them to the period end.
* Generation/load answers (A65/A69/A75) arrive as GL_MarketDocument, prices
  (A44) as Publication_MarketDocument. Both carry identical TimeSeries bodies
  and are parsed the same way (confirmed against live responses, Dec 2026).
* Reason code 999 is ambiguous ("no matching data" vs "period too long"). Only
  the "no matching data" text maps to an empty result; everything else raises.
* Actuals are revised after first publication. ``as_of_time`` for actuals adds a
  configurable embargo (default 7 days) to the delivery end; day-ahead prices
  use the auction gate and day-ahead forecasts a documented publication rule.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from datetime import time as dt_time
from functools import partial

import pandas as pd
import requests

from common.time_utils import BERLIN_TZ, auction_gate_utc, delivery_day_bounds_utc, ensure_utc
from ingestion.http import HttpRequestError, RateLimiter, RetryConfig, request_with_retry

__all__ = [
    "ACTUALS_EMBARGO_DAYS",
    "BASE_URL",
    "DA_FORECAST_PUBLICATION_HOUR_CET",
    "DE_LU_EIC",
    "EntsoeClient",
    "EntsoeError",
    "EntsoeQuery",
    "actuals_as_of",
    "da_forecast_as_of",
    "da_prices_as_of",
    "da_prices_query",
    "fetch_da_prices",
    "fetch_generation_actual",
    "fetch_load_actual",
    "fetch_load_forecast",
    "fetch_wind_solar_forecast",
    "generation_actual_query",
    "load_actual_query",
    "load_forecast_query",
    "parse_response",
    "to_facts",
    "wind_solar_forecast_query",
]

BASE_URL = "https://web-api.tp.entsoe.eu/api"
DE_LU_EIC = "10Y1001A1001A82H"
PERIOD_FORMAT = "%Y%m%d%H%M"
REQUEST_TIMEOUT_SECONDS = 60.0
#: Conservative default vs the documented 400 requests/minute + temporary ban.
DEFAULT_RATE_PER_MINUTE = 150.0
#: Actuals are treated as knowable this long after the delivery end, because
#: ENTSO-E revises realised values after first publication.
ACTUALS_EMBARGO_DAYS = 7
#: Day-ahead TSO forecasts for delivery day D are assumed published by this
#: Berlin-local hour on D-1. This is an assumption (see docs/decisions.md):
#: TSO schedules differ, so operations must confirm it against observed data.
DA_FORECAST_PUBLICATION_HOUR_CET = 12

_RESOLUTION = re.compile(r"^P(?:(\d+)W|(\d+)D|T(?:(\d+)H)?(?:(\d+)M)?)$")
_POINT_COLUMNS = ("valid_start", "valid_end", "value", "value_type", "series_metadata")
_FACT_COLUMNS = ("valid_time", "valid_end", "as_of_time", "value", "value_type", "series_metadata")


class EntsoeError(Exception):
    """Configuration, transport, or response error from the ENTSO-E client."""


@dataclass(frozen=True)
class EntsoeQuery:
    """One ENTSO-E Transparency request (without the API key)."""

    document_type: str
    period_start: datetime
    period_end: datetime
    process_type: str | None = None
    in_domain: str | None = None
    out_domain: str | None = None
    out_bidding_zone_domain: str | None = None
    contract_market_agreement_type: str | None = None

    def __post_init__(self) -> None:
        for label, value in (("period_start", self.period_start), ("period_end", self.period_end)):
            if value.tzinfo is None or value.utcoffset() is None:
                raise TypeError(f"{label} must be tz-aware")
        if self.period_end <= self.period_start:
            raise ValueError("period_end must be after period_start")

    def to_params(self, api_key: str) -> dict[str, str]:
        """Render query parameters (callers must redact the key before logging)."""
        params = {
            "securityToken": api_key,
            "documentType": self.document_type,
            "periodStart": _period_format(self.period_start),
            "periodEnd": _period_format(self.period_end),
        }
        optionals = {
            "processType": self.process_type,
            "in_Domain": self.in_domain,
            "out_Domain": self.out_domain,
            "outBiddingZone_Domain": self.out_bidding_zone_domain,
            "contract_MarketAgreement.type": self.contract_market_agreement_type,
        }
        for key, value in optionals.items():
            if value is not None:
                params[key] = value
        return params


def _span_bounds(start_day: date, end_day: date | None) -> tuple[datetime, datetime]:
    """UTC ``[start, end)`` covering Berlin-local delivery days ``[start_day, end]``."""
    last = end_day if end_day is not None else start_day
    if last < start_day:
        raise ValueError("end must not be before delivery_day")
    start, _ = delivery_day_bounds_utc(start_day)
    _, stop = delivery_day_bounds_utc(last)
    return start, stop


def da_prices_query(delivery_day: date, *, end: date | None = None) -> EntsoeQuery:
    """A44 day-ahead prices (SDAC + EXAA series) for Berlin-local delivery days."""
    start, stop = _span_bounds(delivery_day, end)
    return EntsoeQuery(
        document_type="A44",
        period_start=start,
        period_end=stop,
        in_domain=DE_LU_EIC,
        out_domain=DE_LU_EIC,
        contract_market_agreement_type="A01",
    )


def load_actual_query(delivery_day: date, *, end: date | None = None) -> EntsoeQuery:
    """A65 realised total load for Berlin-local delivery days."""
    start, stop = _span_bounds(delivery_day, end)
    return EntsoeQuery(
        document_type="A65",
        period_start=start,
        period_end=stop,
        process_type="A16",
        out_bidding_zone_domain=DE_LU_EIC,
    )


def load_forecast_query(delivery_day: date, *, end: date | None = None) -> EntsoeQuery:
    """A65 day-ahead total load forecast for Berlin-local delivery days."""
    start, stop = _span_bounds(delivery_day, end)
    return EntsoeQuery(
        document_type="A65",
        period_start=start,
        period_end=stop,
        process_type="A01",
        out_bidding_zone_domain=DE_LU_EIC,
    )


def wind_solar_forecast_query(delivery_day: date, *, end: date | None = None) -> EntsoeQuery:
    """A69 day-ahead wind/solar forecast (one series per fuel) for delivery days."""
    start, stop = _span_bounds(delivery_day, end)
    return EntsoeQuery(
        document_type="A69",
        period_start=start,
        period_end=stop,
        process_type="A01",
        in_domain=DE_LU_EIC,
    )


def generation_actual_query(delivery_day: date, *, end: date | None = None) -> EntsoeQuery:
    """A75 realised generation per type (one series per fuel) for delivery days."""
    start, stop = _span_bounds(delivery_day, end)
    return EntsoeQuery(
        document_type="A75",
        period_start=start,
        period_end=stop,
        process_type="A16",
        in_domain=DE_LU_EIC,
    )


def da_prices_as_of(delivery_day: date) -> datetime:
    """Knowability of day-ahead prices: the auction gate on D-1."""
    return auction_gate_utc(delivery_day)


def da_forecast_as_of(
    delivery_day: date, *, publication_hour_cet: int = DA_FORECAST_PUBLICATION_HOUR_CET
) -> datetime:
    """Knowability of day-ahead forecasts: assumed publication on D-1 (see note above)."""
    if not 0 <= publication_hour_cet <= 23:
        raise ValueError("publication_hour_cet must be within 0..23")
    local = datetime.combine(
        delivery_day - timedelta(days=1),
        dt_time(publication_hour_cet, 0),
        tzinfo=BERLIN_TZ,
    )
    return local.astimezone(timezone.utc)


def actuals_as_of(
    delivery_end_utc: datetime, *, embargo_days: int = ACTUALS_EMBARGO_DAYS
) -> datetime:
    """Knowability of realised values: delivery end plus the revision embargo."""
    if embargo_days < 0:
        raise ValueError("embargo_days must be >= 0")
    return ensure_utc(delivery_end_utc) + timedelta(days=embargo_days)


class EntsoeClient:
    """Thin client over the ENTSO-E Transparency REST API."""

    def __init__(
        self,
        api_key: str | None,
        *,
        base_url: str = BASE_URL,
        retry_config: RetryConfig | None = None,
        rate_per_minute: float = DEFAULT_RATE_PER_MINUTE,
        timeout_seconds: float = REQUEST_TIMEOUT_SECONDS,
        transport: Callable[[str, Mapping[str, str], Mapping[str, str]], requests.Response]
        | None = None,
    ) -> None:
        if rate_per_minute <= 0:
            raise ValueError("rate_per_minute must be > 0")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        self._api_key = api_key
        self._base_url = base_url
        self._retry_config = retry_config
        self._limiter = RateLimiter(60.0 / rate_per_minute)
        self._transport: Callable[[str, Mapping[str, str], Mapping[str, str]], requests.Response]
        if transport is None:
            timeout = timeout_seconds

            def _get(
                url: str, params: Mapping[str, str], headers: Mapping[str, str]
            ) -> requests.Response:
                return requests.get(
                    url, params=dict(params), headers=dict(headers), timeout=timeout
                )

            self._transport = _get
        else:
            self._transport = transport

    def fetch(self, query: EntsoeQuery) -> pd.DataFrame:
        """Run ``query`` and return raw point rows (no ``as_of_time`` attached)."""
        if not self._api_key:
            raise EntsoeError("missing ENTSO-E API key: set DDESK_ENTSOE_API_KEY")
        key = self._api_key
        params = query.to_params(key)
        try:
            response = request_with_retry(
                partial(self._transport, self._base_url, params, {}),
                retry_config=self._retry_config,
                limiter=self._limiter,
                secrets=(key,),
            )
        except HttpRequestError as exc:
            raise EntsoeError(str(exc)) from exc
        return parse_response(response.content)


def fetch_da_prices(client: EntsoeClient, delivery_day: date) -> pd.DataFrame:
    """Day-ahead prices for ``delivery_day`` with gate-time ``as_of_time``."""
    return to_facts(client.fetch(da_prices_query(delivery_day)), da_prices_as_of(delivery_day))


def fetch_load_actual(client: EntsoeClient, delivery_day: date) -> pd.DataFrame:
    """Realised load for ``delivery_day`` with embargoed ``as_of_time``."""
    _, end = delivery_day_bounds_utc(delivery_day)
    return to_facts(client.fetch(load_actual_query(delivery_day)), actuals_as_of(end))


def fetch_load_forecast(client: EntsoeClient, delivery_day: date) -> pd.DataFrame:
    """Day-ahead load forecast for ``delivery_day`` with publication ``as_of_time``."""
    return to_facts(
        client.fetch(load_forecast_query(delivery_day)), da_forecast_as_of(delivery_day)
    )


def fetch_wind_solar_forecast(client: EntsoeClient, delivery_day: date) -> pd.DataFrame:
    """Day-ahead wind/solar forecast with publication ``as_of_time``."""
    return to_facts(
        client.fetch(wind_solar_forecast_query(delivery_day)), da_forecast_as_of(delivery_day)
    )


def fetch_generation_actual(client: EntsoeClient, delivery_day: date) -> pd.DataFrame:
    """Realised generation per type with embargoed ``as_of_time``."""
    _, end = delivery_day_bounds_utc(delivery_day)
    return to_facts(client.fetch(generation_actual_query(delivery_day)), actuals_as_of(end))


def to_facts(points: pd.DataFrame, as_of_time: datetime) -> pd.DataFrame:
    """Attach ``valid_time``/``as_of_time`` to parsed point rows."""
    if as_of_time.tzinfo is None or as_of_time.utcoffset() is None:
        raise TypeError("as_of_time must be tz-aware")
    missing = [column for column in _POINT_COLUMNS if column not in points.columns]
    if missing:
        raise KeyError(f"point rows lack columns: {missing}")
    facts = points.copy()
    facts["valid_time"] = facts["valid_start"]
    facts["as_of_time"] = pd.to_datetime(pd.Series([as_of_time] * len(facts)), utc=True)
    return facts[list(_FACT_COLUMNS)]


def parse_response(content: bytes) -> pd.DataFrame:
    """Parse one ENTSO-E XML answer into raw point rows.

    Returns:
        Points with ``valid_start``/``valid_end`` (UTC), ``value``,
        ``value_type`` (``quantity`` or ``price.amount``), and ``series_metadata``
        (JSON object of the flattened TimeSeries fields).

    Raises:
        EntsoeError: On invalid XML, unexpected shapes, refused queries, or
            archive responses. A "no matching data" acknowledgement returns an
            empty frame instead.
    """
    if content[:2] == b"PK":
        raise EntsoeError("unexpected ZIP archive response from ENTSO-E")
    try:
        root = ET.fromstring(content)
    except ET.ParseError as exc:
        raise EntsoeError(f"response is not valid XML ({len(content)} bytes)") from exc
    kind = _local(root.tag)
    if kind == "Acknowledgement_MarketDocument":
        return _parse_acknowledgement(root)
    if kind not in ("Publication_MarketDocument", "GL_MarketDocument"):
        raise EntsoeError(f"unexpected root element {root.tag!r}")
    frames = [
        _parse_series(element) for element in root.iter() if _local(element.tag) == "TimeSeries"
    ]
    if not frames:
        return _empty_points()
    return pd.concat(frames, ignore_index=True)


def _parse_acknowledgement(root: ET.Element) -> pd.DataFrame:
    code: str | None = None
    text = ""
    for element in root.iter():
        if _local(element.tag) == "Reason":
            code = _optional_child_text(element, "code") or code
            text = _optional_child_text(element, "text") or text
            break
    if code == "999" and "no matching" in text.lower():
        return _empty_points()
    raise EntsoeError(f"ENTSO-E acknowledgement (Reason {code}): {text or 'no reason text'}")


def _empty_points() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "valid_start": pd.Series([], dtype="datetime64[ns, UTC]"),
            "valid_end": pd.Series([], dtype="datetime64[ns, UTC]"),
            "value": pd.Series([], dtype="float64"),
            "value_type": pd.Series([], dtype="object"),
            "series_metadata": pd.Series([], dtype="object"),
        }
    )


def _parse_series(series: ET.Element) -> pd.DataFrame:
    meta = _flatten_metadata(series)
    forward_fill = meta.get("curveType") == "A03"
    value_field: str | None = None
    starts: list[datetime] = []
    ends: list[datetime] = []
    values: list[float] = []
    for period in series:
        if _local(period.tag) != "Period":
            continue
        start, end = _parse_time_interval(period)
        resolution_text = _required_child_text(period, "resolution")
        step = _parse_resolution(resolution_text)
        field, points = _parse_points(period)
        if end < start:
            raise EntsoeError(f"Period ends before it starts: {start}..{end}")
        if (end - start) % step != timedelta(0):
            raise EntsoeError(
                f"Period {start}..{end} is not a multiple of resolution {resolution_text}"
            )
        if value_field is None:
            value_field = field
        elif value_field != field:
            raise EntsoeError("TimeSeries mixes quantity and price.amount points")
        last: float | None = None
        for position in range(1, int((end - start) // step) + 1):
            if position in points:
                last = points[position]
            elif not forward_fill or last is None:
                continue
            instant = start + (position - 1) * step
            starts.append(instant)
            ends.append(instant + step)
            values.append(last)
    metadata_json = json.dumps(meta, sort_keys=True)
    return pd.DataFrame(
        {
            "valid_start": pd.to_datetime(starts, utc=True),
            "valid_end": pd.to_datetime(ends, utc=True),
            "value": values,
            "value_type": [value_field] * len(values),
            "series_metadata": [metadata_json] * len(values),
        }
    )


def _parse_time_interval(period: ET.Element) -> tuple[datetime, datetime]:
    interval = _child(period, "timeInterval")
    if interval is None:
        raise EntsoeError("Period without timeInterval")
    return (
        _parse_instant(_required_child_text(interval, "start")),
        _parse_instant(_required_child_text(interval, "end")),
    )


def _parse_points(period: ET.Element) -> tuple[str, dict[int, float]]:
    field: str | None = None
    values: dict[int, float] = {}
    for point in period:
        if _local(point.tag) != "Point":
            continue
        position_text = _required_child_text(point, "position")
        try:
            position = int(position_text)
        except ValueError:
            raise EntsoeError(f"bad position {position_text!r}") from None
        if position in values:
            raise EntsoeError(f"duplicated position {position}")
        amount = _child(point, "price.amount")
        quantity = _child(point, "quantity")
        if amount is not None and quantity is not None:
            raise EntsoeError(f"Point {position} has both price.amount and quantity")
        element = amount if amount is not None else quantity
        if element is None:
            raise EntsoeError(f"Point {position} has neither price.amount nor quantity")
        name = "price.amount" if amount is not None else "quantity"
        if field is None:
            field = name
        elif field != name:
            raise EntsoeError("Period mixes price.amount and quantity points")
        raw = (element.text or "").strip()
        try:
            values[position] = float(raw)
        except ValueError:
            raise EntsoeError(f"bad {name} value {raw!r} at position {position}") from None
    if field is None:
        raise EntsoeError("Period has no Point elements")
    return field, values


def _flatten_metadata(series: ET.Element) -> dict[str, str]:
    """Flatten direct TimeSeries children (two levels max) into string fields."""
    meta: dict[str, str] = {}
    for child in series:
        name = _local(child.tag)
        if name == "Period":
            continue
        leaves = list(child)
        if not leaves:
            meta[name] = (child.text or "").strip()
        else:
            for leaf in leaves:
                if len(leaf):
                    raise EntsoeError(f"unsupported nested metadata {name}.{_local(leaf.tag)}")
                meta[f"{name}.{_local(leaf.tag)}"] = (leaf.text or "").strip()
    return meta


def _parse_resolution(text: str) -> timedelta:
    match = _RESOLUTION.match(text.strip())
    groups = match.groups() if match else ()
    if not match or not any(groups):
        raise EntsoeError(f"unsupported resolution {text!r} (expected PTnM, PTnH, PnD, or PnW)")
    weeks, days, hours, minutes = (int(group) if group else 0 for group in groups)
    total = timedelta(weeks=weeks, days=days, hours=hours, minutes=minutes)
    if total <= timedelta(0):
        raise EntsoeError(f"non-positive resolution {text!r}")
    return total


def _parse_instant(text: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise EntsoeError(f"bad instant {text!r}") from None
    if parsed.tzinfo is None:
        raise EntsoeError(f"naive instant {text!r}")
    return parsed


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child(parent: ET.Element, name: str) -> ET.Element | None:
    for element in parent:
        if _local(element.tag) == name:
            return element
    return None


def _required_child_text(parent: ET.Element, name: str) -> str:
    element = _child(parent, name)
    if element is None:
        raise EntsoeError(f"missing element {name!r} in {_local(parent.tag)}")
    return (element.text or "").strip()


def _optional_child_text(parent: ET.Element, name: str) -> str | None:
    element = _child(parent, name)
    if element is None:
        return None
    return (element.text or "").strip()


def _period_format(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime(PERIOD_FORMAT)
