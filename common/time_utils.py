"""UTC-first time helpers for the DE-LU day-ahead market.

Conventions
-----------
* Every timestamp stored or compared by this project is timezone-aware, in UTC.
* Europe/Berlin local time is used only at two boundaries: the day-ahead auction
  gate (defined in Berlin wall-clock time) and delivery-day construction (where
  DST transitions produce 23/25-hour days).

Auction gate
------------
EPEX SPOT publishes DE-LU day-ahead results for delivery day D at roughly
12:40-13:00 Berlin local time on D-1. We model knowability conservatively with a
configurable gate defaulting to 12:45 local. The gate never falls inside a DST
transition (those happen at 02:00-03:00 local), so no fold/gap handling is needed.

This module is stdlib-only on purpose (see docs/decisions.md).
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

__all__ = [
    "BERLIN_TZ",
    "DEFAULT_AUCTION_GATE",
    "UTC",
    "auction_gate_utc",
    "delivery_day_bounds_utc",
    "delivery_hours_utc",
    "ensure_utc",
    "floor_hour_utc",
    "is_known_at",
]

# timezone.utc (not datetime.UTC) so local runs still work on Python 3.10;
# datetime.UTC is 3.11-only. See the UP017 ignore in pyproject.toml.
UTC = timezone.utc
BERLIN_TZ = ZoneInfo("Europe/Berlin")

#: Day-ahead auction gate in Berlin wall-clock time on the day before delivery.
DEFAULT_AUCTION_GATE = time(12, 45)


def ensure_utc(value: datetime) -> datetime:
    """Return ``value`` converted to UTC.

    Raises:
        TypeError: If ``value`` is naive (a naive datetime has no knowable
            instant, so refusing it loudly is safer than assuming a zone).
    """
    if value.tzinfo is None or value.utcoffset() is None:
        raise TypeError("naive datetime has no knowable instant; pass a tz-aware datetime")
    return value.astimezone(UTC)


def auction_gate_utc(delivery_day: date, *, gate: time = DEFAULT_AUCTION_GATE) -> datetime:
    """Return the UTC instant when DE-LU day-ahead prices for ``delivery_day`` are known.

    Args:
        delivery_day: The delivery date (Berlin local calendar day).
        gate: Auction gate as Berlin wall-clock time on the day before delivery.

    Raises:
        ValueError: If ``gate`` carries tzinfo (it must be wall-clock time; the
            Berlin zone is applied by this function).
    """
    if gate.tzinfo is not None:
        raise ValueError("gate must be wall-clock time without tzinfo")
    local_gate = datetime.combine(delivery_day - timedelta(days=1), gate, tzinfo=BERLIN_TZ)
    return local_gate.astimezone(UTC)


def is_known_at(as_of: datetime, delivery_day: date, *, gate: time = DEFAULT_AUCTION_GATE) -> bool:
    """Return True iff day-ahead prices for ``delivery_day`` are known at ``as_of``.

    Knowability is inclusive of the gate instant: ``as_of == gate`` counts as known.
    """
    return ensure_utc(as_of) >= auction_gate_utc(delivery_day, gate=gate)


def delivery_day_bounds_utc(delivery_day: date) -> tuple[datetime, datetime]:
    """Return the ``[start, end)`` UTC bounds of a Berlin-local delivery day."""
    start_local = datetime.combine(delivery_day, time.min, tzinfo=BERLIN_TZ)
    end_local = datetime.combine(delivery_day + timedelta(days=1), time.min, tzinfo=BERLIN_TZ)
    return (start_local.astimezone(UTC), end_local.astimezone(UTC))


def delivery_hours_utc(delivery_day: date) -> list[datetime]:
    """Return the hourly delivery-interval starts (UTC) covering ``delivery_day``.

    A normal day yields 24 hourly starts; the spring-forward day yields 23 and the
    fall-back day yields 25, because the intervals tile the Berlin-local day.

    Raises:
        ValueError: If the day does not span a whole number of hours (a guard
            against tz-database surprises; never expected for Europe/Berlin).
    """
    start, end = delivery_day_bounds_utc(delivery_day)
    span = end - start
    hours = span.total_seconds() / 3600
    if hours != int(hours):
        raise ValueError(f"delivery day {delivery_day} spans a non-hour span: {span}")
    return [start + timedelta(hours=i) for i in range(int(hours))]


def floor_hour_utc(value: datetime) -> datetime:
    """Return ``value`` truncated down to the UTC hour."""
    floored = ensure_utc(value)
    return floored.replace(minute=0, second=0, microsecond=0)
