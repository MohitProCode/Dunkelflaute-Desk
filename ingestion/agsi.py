"""GIE AGSI+ client (European underground gas storage).

Verified December 2026: GET https://agsi.gie.eu/api with a free personal key
(register at agsi.gie.eu/account) in the ``x-key`` header. ``country=DE`` scopes
to Germany, ``type=eu`` to the EU aggregate; ``from``/``to`` bound the gas days
and ``size``/``page`` paginate (pages start at 1 in the only published example,
so that is the default, overridable per client). The ``data`` array arrives
newest-first with ``gasDayStart``, ``gasInStorage``, ``full`` (percent),
``injection``, ``withdrawal``, and ``workingGasVolume``. Live responses encode
all numbers as strings (confirmed Dec 2026); the parser accepts both.

Units note: only ``full`` (percent) is unit-free and therefore the only field
this project trusts numerically so far. Absolute volumes are bronzed verbatim
under their API names with their units unverified (TWh/GWh per GIE docs, to
confirm); silver must not derive ratios from them until then.

A gas day runs 06:00 Berlin time to 06:00 the next day (23/25 hours across DST).
``as_of_time`` is the gas-day end plus 24h, a deliberately conservative
publication rule (GIE typically publishes the day after; see docs/decisions.md).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import date, datetime, timedelta, timezone
from datetime import time as dt_time
from functools import partial
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from ingestion.http import HttpRequestError, RateLimiter, RetryConfig, request_with_retry

__all__ = [
    "BASE_URL",
    "PUBLICATION_LAG_HOURS",
    "AgsiClient",
    "AgsiError",
    "gas_day_bounds_utc",
    "parse_storage_response",
]

BASE_URL = "https://agsi.gie.eu/api"
BERLIN_TZ = ZoneInfo("Europe/Berlin")
DEFAULT_PAGE_SIZE = 300
DEFAULT_START_PAGE = 1
MAX_PAGES = 100
#: Conservative publication lag: values are treated as knowable one day after
#: the gas day ends.
PUBLICATION_LAG_HOURS = 24
REQUEST_TIMEOUT_SECONDS = 60.0
#: Polite default (GIE publishes no numeric limit; override if needed).
DEFAULT_RATE_PER_MINUTE = 60.0

_STORAGE_COLUMNS = (
    "valid_time",
    "valid_end",
    "as_of_time",
    "gas_day",
    "scope",
    "full_pct",
    "gas_in_storage",
    "working_gas_volume",
    "injection",
    "withdrawal",
)


class AgsiError(Exception):
    """Configuration, transport, or response error from the AGSI+ client."""


def gas_day_bounds_utc(gas_day: date) -> tuple[datetime, datetime]:
    """Return the ``[start, end)`` UTC bounds of gas day ``gas_day``."""
    start_local = datetime.combine(gas_day, dt_time(6, 0), tzinfo=BERLIN_TZ)
    end_local = datetime.combine(gas_day + timedelta(days=1), dt_time(6, 0), tzinfo=BERLIN_TZ)
    return (start_local.astimezone(timezone.utc), end_local.astimezone(timezone.utc))


class AgsiClient:
    """Thin client over the GIE AGSI+ REST API."""

    def __init__(
        self,
        api_key: str | None,
        *,
        base_url: str = BASE_URL,
        page_size: int = DEFAULT_PAGE_SIZE,
        start_page: int = DEFAULT_START_PAGE,
        max_pages: int = MAX_PAGES,
        retry_config: RetryConfig | None = None,
        rate_per_minute: float = DEFAULT_RATE_PER_MINUTE,
        timeout_seconds: float = REQUEST_TIMEOUT_SECONDS,
        transport: Callable[[str, Mapping[str, str], Mapping[str, str]], requests.Response]
        | None = None,
    ) -> None:
        if page_size < 1:
            raise ValueError("page_size must be >= 1")
        if start_page < 0:
            raise ValueError("start_page must be >= 0")
        if max_pages < 1:
            raise ValueError("max_pages must be >= 1")
        if rate_per_minute <= 0:
            raise ValueError("rate_per_minute must be > 0")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        self._api_key = api_key
        self._base_url = base_url
        self._page_size = page_size
        self._start_page = start_page
        self._max_pages = max_pages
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

    def fetch_country(self, country: str, start: date, end: date) -> pd.DataFrame:
        """Fetch storage rows for one country code (e.g. ``"DE"``)."""
        scope = f"country:{country.upper()}"
        return self._fetch({"country": country.upper()}, scope, start, end)

    def fetch_eu(self, start: date, end: date) -> pd.DataFrame:
        """Fetch EU-aggregate storage rows."""
        return self._fetch({"type": "eu"}, "eu", start, end)

    def _fetch(
        self, scope_params: Mapping[str, str], scope: str, start: date, end: date
    ) -> pd.DataFrame:
        if not self._api_key:
            raise AgsiError("missing GIE API key: set DDESK_AGSI_API_KEY")
        if end < start:
            raise ValueError("end must not be before start")
        key = self._api_key
        headers = {"x-key": key}
        records: list[object] = []
        page = self._start_page
        while True:
            params = {
                **scope_params,
                "from": start.isoformat(),
                "to": end.isoformat(),
                "size": str(self._page_size),
                "page": str(page),
            }
            try:
                response = request_with_retry(
                    partial(self._transport, self._base_url, params, headers),
                    retry_config=self._retry_config,
                    limiter=self._limiter,
                    secrets=(key,),
                )
            except HttpRequestError as exc:
                raise AgsiError(str(exc)) from exc
            data = _response_data(response)
            records.extend(data)
            if len(data) < self._page_size:
                break
            if page - self._start_page + 1 >= self._max_pages:
                raise AgsiError(
                    f"pagination exceeded max_pages={self._max_pages}; "
                    "refusing to truncate silently"
                )
            page += 1
        return parse_storage_response(records, scope)


def parse_storage_response(records: list[object], scope: str) -> pd.DataFrame:
    """Parse AGSI+ ``data`` records (any order) into ascending fact rows.

    Raises:
        AgsiError: On malformed records, unparseable gas days, non-numeric
            values, or ``full`` outside [0, 100].
    """
    rows: list[dict[str, object]] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise AgsiError(f"bad record {record!r} in scope {scope}")
        gas_day = _parse_gas_day(record.get("gasDayStart"), scope)
        full = _parse_float(record.get("full"), "full", gas_day, scope, required=True)
        if not 0.0 <= full <= 100.0:
            raise AgsiError(f"full={full} outside [0, 100] for gas day {gas_day} ({scope})")
        start_utc, end_utc = gas_day_bounds_utc(gas_day)
        rows.append(
            {
                "valid_time": start_utc,
                "valid_end": end_utc,
                "as_of_time": end_utc + timedelta(hours=PUBLICATION_LAG_HOURS),
                "gas_day": gas_day,
                "scope": scope,
                "full_pct": full,
                "gas_in_storage": _parse_float(
                    record.get("gasInStorage"), "gasInStorage", gas_day, scope
                ),
                "working_gas_volume": _parse_float(
                    record.get("workingGasVolume"), "workingGasVolume", gas_day, scope
                ),
                "injection": _parse_float(record.get("injection"), "injection", gas_day, scope),
                "withdrawal": _parse_float(record.get("withdrawal"), "withdrawal", gas_day, scope),
            }
        )
    if not rows:
        return _empty_storage()
    frame = pd.DataFrame(rows, columns=list(_STORAGE_COLUMNS))
    frame = frame.sort_values("gas_day", ignore_index=True)
    frame["valid_time"] = pd.to_datetime(frame["valid_time"], utc=True)
    frame["valid_end"] = pd.to_datetime(frame["valid_end"], utc=True)
    frame["as_of_time"] = pd.to_datetime(frame["as_of_time"], utc=True)
    return frame


def _empty_storage() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "valid_time": pd.Series([], dtype="datetime64[ns, UTC]"),
            "valid_end": pd.Series([], dtype="datetime64[ns, UTC]"),
            "as_of_time": pd.Series([], dtype="datetime64[ns, UTC]"),
            "gas_day": pd.Series([], dtype="object"),
            "scope": pd.Series([], dtype="object"),
            "full_pct": pd.Series([], dtype="float64"),
            "gas_in_storage": pd.Series([], dtype="float64"),
            "working_gas_volume": pd.Series([], dtype="float64"),
            "injection": pd.Series([], dtype="float64"),
            "withdrawal": pd.Series([], dtype="float64"),
        }
    )


def _response_data(response: requests.Response) -> list[object]:
    try:
        payload = response.json()
    except ValueError as exc:
        raise AgsiError(f"response is not valid JSON ({len(response.content)} bytes)") from exc
    if not isinstance(payload, Mapping):
        raise AgsiError(f"unexpected JSON shape: {type(payload).__name__}")
    data = payload.get("data")
    if not isinstance(data, list):
        raise AgsiError("response lacks the 'data' array")
    return data


def _parse_gas_day(value: object, scope: str) -> date:
    if not isinstance(value, str):
        raise AgsiError(f"bad gasDayStart {value!r} in scope {scope}")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise AgsiError(f"bad gasDayStart {value!r} in scope {scope}") from None


def _parse_float(
    value: object, field: str, gas_day: date, scope: str, *, required: bool = False
) -> float:
    if value is None:
        if required:
            raise AgsiError(f"missing {field} for gas day {gas_day} ({scope})")
        return float("nan")
    if isinstance(value, bool):
        raise AgsiError(f"bad {field} value {value!r} for gas day {gas_day} ({scope})")
    if isinstance(value, str):
        # Live API returns numbers as strings (e.g. "66.05"); accept them.
        text = value.strip()
        if not text:
            if required:
                raise AgsiError(f"missing {field} for gas day {gas_day} ({scope})")
            return float("nan")
        try:
            return float(text)
        except ValueError:
            raise AgsiError(
                f"bad {field} value {value!r} for gas day {gas_day} ({scope})"
            ) from None
    if not isinstance(value, (int, float)):
        raise AgsiError(f"bad {field} value {value!r} for gas day {gas_day} ({scope})")
    return float(value)
