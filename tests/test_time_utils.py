"""Tests for common.time_utils: auction gate, DST days, and UTC guards."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pytest

from common.time_utils import (
    BERLIN_TZ,
    UTC,
    auction_gate_utc,
    delivery_day_bounds_utc,
    delivery_hours_utc,
    ensure_utc,
    floor_hour_utc,
    is_known_at,
)


def test_ensure_utc_converts_berlin_winter_to_utc() -> None:
    local = datetime(2025, 1, 15, 12, 0, tzinfo=BERLIN_TZ)
    assert ensure_utc(local) == datetime(2025, 1, 15, 11, 0, tzinfo=UTC)


def test_ensure_utc_converts_berlin_summer_to_utc() -> None:
    local = datetime(2025, 7, 15, 12, 0, tzinfo=BERLIN_TZ)
    assert ensure_utc(local) == datetime(2025, 7, 15, 10, 0, tzinfo=UTC)


def test_ensure_utc_rejects_naive() -> None:
    with pytest.raises(TypeError, match="naive datetime"):
        ensure_utc(datetime(2025, 1, 15, 12, 0))


def test_auction_gate_winter_is_cet() -> None:
    # Delivery Monday 2025-01-06; gate is 12:45 CET (= UTC+1) on 2025-01-05.
    assert auction_gate_utc(date(2025, 1, 6)) == datetime(2025, 1, 5, 11, 45, tzinfo=UTC)


def test_auction_gate_summer_is_cest() -> None:
    # Delivery Monday 2025-07-07; gate is 12:45 CEST (= UTC+2) on 2025-07-06.
    assert auction_gate_utc(date(2025, 7, 7)) == datetime(2025, 7, 6, 10, 45, tzinfo=UTC)


def test_auction_gate_accepts_custom_wall_time() -> None:
    gate = auction_gate_utc(date(2025, 1, 6), gate=time(13, 0))
    assert gate == datetime(2025, 1, 5, 12, 0, tzinfo=UTC)


def test_auction_gate_rejects_aware_time() -> None:
    with pytest.raises(ValueError, match="wall-clock"):
        auction_gate_utc(date(2025, 1, 6), gate=time(12, 45, tzinfo=UTC))


def test_is_known_at_boundary_is_inclusive() -> None:
    gate = auction_gate_utc(date(2025, 1, 6))
    assert is_known_at(gate - timedelta(seconds=1), date(2025, 1, 6)) is False
    assert is_known_at(gate, date(2025, 1, 6)) is True
    assert is_known_at(gate + timedelta(hours=3), date(2025, 1, 6)) is True


def test_is_known_at_accepts_any_zone() -> None:
    gate = auction_gate_utc(date(2025, 7, 7))
    berlin = gate.astimezone(BERLIN_TZ)
    assert is_known_at(berlin, date(2025, 7, 7)) is True


def test_delivery_day_bounds_winter() -> None:
    start, end = delivery_day_bounds_utc(date(2025, 1, 15))
    assert start == datetime(2025, 1, 14, 23, 0, tzinfo=UTC)
    assert end == datetime(2025, 1, 15, 23, 0, tzinfo=UTC)


def test_delivery_hours_normal_day_has_24_hours() -> None:
    hours = delivery_hours_utc(date(2025, 1, 15))
    assert len(hours) == 24
    assert hours[0] == datetime(2025, 1, 14, 23, 0, tzinfo=UTC)


def test_delivery_hours_spring_forward_has_23_hours() -> None:
    # EU spring forward: Sunday 2025-03-30 (02:00 -> 03:00 local).
    hours = delivery_hours_utc(date(2025, 3, 30))
    assert len(hours) == 23
    assert hours[0] == datetime(2025, 3, 29, 23, 0, tzinfo=UTC)
    assert hours[-1] + timedelta(hours=1) == datetime(2025, 3, 30, 22, 0, tzinfo=UTC)


def test_delivery_hours_fall_back_has_25_hours() -> None:
    # EU fall back: Sunday 2025-10-26 (03:00 -> 02:00 local).
    hours = delivery_hours_utc(date(2025, 10, 26))
    assert len(hours) == 25
    assert hours[0] == datetime(2025, 10, 25, 22, 0, tzinfo=UTC)
    assert hours[-1] + timedelta(hours=1) == datetime(2025, 10, 26, 23, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    "day",
    [
        date(2025, 1, 15),
        date(2025, 3, 29),
        date(2025, 3, 30),
        date(2025, 3, 31),
        date(2025, 10, 25),
        date(2025, 10, 26),
        date(2025, 10, 27),
    ],
)
def test_delivery_hours_tile_bounds(day: date) -> None:
    start, end = delivery_day_bounds_utc(day)
    hours = delivery_hours_utc(day)
    assert hours[0] == start
    assert hours[-1] + timedelta(hours=1) == end
    assert all(b - a == timedelta(hours=1) for a, b in zip(hours, hours[1:], strict=False))
    assert all(h.tzinfo is UTC for h in hours)


def test_floor_hour_utc() -> None:
    local = datetime(2025, 1, 15, 12, 34, 56, tzinfo=BERLIN_TZ)
    assert floor_hour_utc(local) == datetime(2025, 1, 15, 11, 0, tzinfo=UTC)


def test_floor_hour_utc_rejects_naive() -> None:
    with pytest.raises(TypeError, match="naive datetime"):
        floor_hour_utc(datetime(2025, 1, 15, 12, 34))
