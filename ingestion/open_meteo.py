"""Open-Meteo Previous Runs client (archived forecast vintages).

No API key needed. True lead-time vintages come from the Previous Runs
variables: ``<variable>_previous_dayN`` is the value predicted N*24h before
valid time. We ingest day-1 and day-2 leads for temperature (2m), 100m wind
speed, and shortwave radiation at three representative German locations.

Two endpoints serve the same variables (verified against live responses,
December 2026): the standard forecast endpoint only accepts dates from ~92
days ago onwards, while the Historical Forecast endpoint serves
``_previous_dayN`` vintages for older dates (genuinely distinct leads,
confirmed on a January 2025 date; the archive itself starts January 2024 for
most models). The client routes by date automatically, so backfills can span
years while the daily asset stays on the standard endpoint.

Point-in-time note: ``as_of_time`` is the nominal run time
(``valid_time - lead_days``). Real publication lags by ~1-3h, and day-1 runs for
afternoon delivery hours are issued AFTER the 12:45 auction gate. Day-2 is
strictly pre-gate for every delivery hour, so the tradeable signal must use
day-2; day-1 is kept for skill analysis with that caveat (see docs/decisions.md).
Day-0 values are the stitched analysis, not station observations.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import partial

import pandas as pd
import requests

from ingestion.http import HttpRequestError, RateLimiter, RetryConfig, request_with_retry

__all__ = [
    "BASE_URL",
    "HISTORICAL_BASE_URL",
    "LEAD_DAYS",
    "LOCATIONS",
    "VARIABLES",
    "Location",
    "OpenMeteoClient",
    "OpenMeteoError",
    "hourly_variables",
    "parse_forecast_response",
]

BASE_URL = "https://api.open-meteo.com/v1/forecast"
HISTORICAL_BASE_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
VARIABLES = ("temperature_2m", "wind_speed_100m", "shortwave_radiation")
LEAD_DAYS = (1, 2)
REQUEST_TIMEOUT_SECONDS = 60.0
#: Polite default for the free tier (documented fair-use; override if needed).
DEFAULT_RATE_PER_MINUTE = 60.0


@dataclass(frozen=True)
class Location:
    """One representative model grid point."""

    name: str
    latitude: float
    longitude: float


#: Hamburg (wind-heavy North), Kassel (geographic/load centre), Munich
#: (solar-heavy South). A coarse but documented starting grid; Phase 4 research
#: may refine it against TSO control-area weights.
LOCATIONS: dict[str, Location] = {
    "north": Location("north", 53.5511, 9.9937),
    "central": Location("central", 51.3127, 9.4797),
    "south": Location("south", 48.1351, 11.5820),
}


class OpenMeteoError(Exception):
    """Configuration, transport, or response error from the Open-Meteo client."""


def hourly_variables() -> list[str]:
    """Day-0 plus previous-run variable names for one request."""
    names = list(VARIABLES)
    for lead in LEAD_DAYS:
        names.extend(f"{variable}_previous_day{lead}" for variable in VARIABLES)
    return names


class OpenMeteoClient:
    """Thin client over the Open-Meteo forecast/previous-runs endpoints.

    Dates up to ``recent_days`` old go to the standard endpoint; older dates
    go to the Historical Forecast endpoint, which archives the same
    ``_previous_dayN`` vintages. Pass ``historical_base_url=None`` to pin all
    requests to the standard endpoint, or ``today=...`` to fix the routing
    date (tests, reproducible backfills).
    """

    def __init__(
        self,
        *,
        base_url: str = BASE_URL,
        historical_base_url: str | None = HISTORICAL_BASE_URL,
        recent_days: int = 7,
        today: date | None = None,
        model: str | None = None,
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
        if recent_days < 0:
            raise ValueError("recent_days must be >= 0")
        self._base_url = base_url
        self._historical_base_url = historical_base_url
        self._recent_days = recent_days
        self._today = today
        self._model = model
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

    def fetch_day(self, location: str | Location, day: date) -> pd.DataFrame:
        """Fetch day-0 plus previous-run values for one location and UTC day."""
        return self.fetch_range(location, day, day)

    def fetch_range(self, location: str | Location, start: date, end: date) -> pd.DataFrame:
        """Fetch day-0 plus previous-run values for an inclusive UTC date range.

        Ranges straddling the standard/historical routing cutoff are fetched
        as two requests (one per endpoint) and concatenated.

        Raises:
            ValueError: If ``end`` precedes ``start``.
        """
        if end < start:
            raise ValueError("end must not be before start")
        resolved = self._resolve_location(location)
        url_start = self._base_url_for(start)
        url_end = self._base_url_for(end)
        if url_start == url_end:
            return self._request(resolved, start, end, url_end)
        cutoff = self._cutoff()
        first = self._request(resolved, start, cutoff, url_start)
        second = self._request(resolved, cutoff + timedelta(days=1), end, url_end)
        combined = pd.concat([first, second], ignore_index=True)
        return combined.sort_values(["valid_time", "variable", "lead_days"], ignore_index=True)

    def _request(self, resolved: Location, start: date, end: date, url: str) -> pd.DataFrame:
        """Run one forecast request for ``[start, end]`` against ``url``."""
        params = {
            "latitude": f"{resolved.latitude:.4f}",
            "longitude": f"{resolved.longitude:.4f}",
            "hourly": ",".join(hourly_variables()),
            "timezone": "UTC",
            "temperature_unit": "celsius",
            "wind_speed_unit": "ms",
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
        }
        if self._model is not None:
            params["models"] = self._model
        try:
            response = request_with_retry(
                partial(self._transport, url, params, {}),
                retry_config=self._retry_config,
                limiter=self._limiter,
            )
        except HttpRequestError as exc:
            raise OpenMeteoError(str(exc)) from exc
        try:
            payload = response.json()
        except ValueError as exc:
            raise OpenMeteoError(
                f"response is not valid JSON ({len(response.content)} bytes)"
            ) from exc
        return parse_forecast_response(payload, resolved.name)

    def _cutoff(self) -> date:
        """Last date served by the historical endpoint (``today - recent_days``)."""
        today = self._today if self._today is not None else date.today()
        return today - timedelta(days=self._recent_days)

    def _base_url_for(self, day: date) -> str:
        """Route ``day`` to the standard or historical endpoint."""
        if self._historical_base_url is None:
            return self._base_url
        if day > self._cutoff():
            return self._base_url
        return self._historical_base_url

    @staticmethod
    def _resolve_location(location: str | Location) -> Location:
        if isinstance(location, Location):
            return location
        try:
            return LOCATIONS[location]
        except KeyError:
            raise OpenMeteoError(
                f"unknown location {location!r} (expected one of {sorted(LOCATIONS)})"
            ) from None


def parse_forecast_response(payload: Mapping[str, object], location: str) -> pd.DataFrame:
    """Parse one forecast/previous-runs answer into long fact rows.

    Returns:
        Rows with ``valid_time``/``valid_end`` (UTC hours), ``as_of_time``
        (nominal run time), ``location``, ``variable``, ``lead_days``, and
        ``value``. JSON nulls become NaN (kept, never silently dropped).

    Raises:
        OpenMeteoError: On API errors, missing variables, ragged arrays,
            non-UTC answers, or non-numeric values.
    """
    if not isinstance(payload, Mapping):
        raise OpenMeteoError(f"unexpected JSON shape: {type(payload).__name__}")
    if payload.get("error"):
        raise OpenMeteoError(f"Open-Meteo error: {payload.get('reason', 'no reason given')}")
    hourly = payload.get("hourly")
    if not isinstance(hourly, Mapping):
        raise OpenMeteoError("response lacks the 'hourly' object")
    times = hourly.get("time")
    if not isinstance(times, list) or not times:
        raise OpenMeteoError("response hourly.time is missing or empty")
    expected = hourly_variables()
    missing = [name for name in expected if name not in hourly]
    if missing:
        available = sorted(str(key) for key in hourly)
        raise OpenMeteoError(f"response lacks hourly variables {missing}; have: {available}")
    if payload.get("utc_offset_seconds", 0) != 0:
        raise OpenMeteoError(
            f"expected a UTC response, got utc_offset_seconds={payload.get('utc_offset_seconds')!r}"
        )
    series: dict[str, list[object]] = {}
    for name in expected:
        values = hourly[name]
        if not isinstance(values, list) or len(values) != len(times):
            raise OpenMeteoError(f"hourly.{name} has ragged length (time has {len(times)})")
        series[name] = values
    rows: list[dict[str, object]] = []
    for index, stamp in enumerate(times):
        valid = _parse_valid_time(stamp)
        for variable in VARIABLES:
            rows.append(_row(valid, location, variable, 0, series[variable][index], stamp))
            for lead in LEAD_DAYS:
                key = f"{variable}_previous_day{lead}"
                rows.append(_row(valid, location, variable, lead, series[key][index], stamp))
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
    frame["valid_time"] = pd.to_datetime(frame["valid_time"], utc=True)
    frame["valid_end"] = pd.to_datetime(frame["valid_end"], utc=True)
    frame["as_of_time"] = pd.to_datetime(frame["as_of_time"], utc=True)
    return frame.sort_values(["valid_time", "variable", "lead_days"], ignore_index=True)


def _row(
    valid: datetime,
    location: str,
    variable: str,
    lead_days: int,
    value: object,
    stamp: object,
) -> dict[str, object]:
    if value is None:
        numeric: float = float("nan")
    elif isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OpenMeteoError(f"bad value {value!r} for {variable} at {stamp!r}")
    else:
        numeric = float(value)
    return {
        "valid_time": valid,
        "valid_end": valid + timedelta(hours=1),
        "as_of_time": valid - timedelta(days=lead_days),
        "location": location,
        "variable": variable,
        "lead_days": lead_days,
        "value": numeric,
    }


def _parse_valid_time(stamp: object) -> datetime:
    if not isinstance(stamp, str):
        raise OpenMeteoError(f"bad hourly.time entry {stamp!r}")
    try:
        parsed = datetime.fromisoformat(stamp)
    except ValueError:
        raise OpenMeteoError(f"bad hourly.time entry {stamp!r}") from None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)
