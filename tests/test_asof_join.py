"""Tests for common.asof_join: point-in-time correctness and contract validation.

The core property under test: a left row with cutoff T must only ever see right
vintages with ``as_of_time <= T``. Several tests below pin exact leakage scenarios
(future vintage present but not knowable) rather than just the happy path.
"""

from __future__ import annotations

import pandas as pd
import pytest

from common.asof_join import asof_join, asof_join_at

DELIVERY = "2025-01-15 12:00"


def _utc(*stamps: str) -> pd.DatetimeIndex:
    return pd.to_datetime(list(stamps), utc=True)


def _right() -> pd.DataFrame:
    """One delivery hour, three vintages: 10.0 / 20.0 / 30.0 MW."""
    return pd.DataFrame(
        {
            "valid_time": _utc(DELIVERY, DELIVERY, DELIVERY),
            "as_of_time": _utc("2025-01-14 00:00", "2025-01-14 06:00", "2025-01-14 12:00"),
            "forecast_mw": [10.0, 20.0, 30.0],
        }
    )


def _left(*cutoffs: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "valid_time": _utc(*([DELIVERY] * len(cutoffs))),
            "as_of_time": _utc(*cutoffs),
        }
    )


def test_picks_latest_knowable_vintage_and_excludes_future() -> None:
    # Cutoff 08:00 knows the 00:00 and 06:00 vintages; 12:00 must not leak.
    out = asof_join(_left("2025-01-14 08:00"), _right())
    assert out["forecast_mw"].tolist() == [20.0]


def test_boundary_cutoff_includes_equal_vintage() -> None:
    out = asof_join(_left("2025-01-14 06:00"), _right())
    assert out["forecast_mw"].tolist() == [20.0]


def test_cutoff_before_all_vintages_yields_nan() -> None:
    out = asof_join(_left("2025-01-13 23:59"), _right())
    assert len(out) == 1
    assert pd.isna(out["forecast_mw"].iloc[0])


def test_unknown_valid_time_yields_nan_but_keeps_row() -> None:
    left = pd.DataFrame(
        {
            "valid_time": _utc("2025-01-16 12:00"),
            "as_of_time": _utc("2025-01-14 08:00"),
        }
    )
    out = asof_join(left, _right())
    assert len(out) == 1
    assert pd.isna(out["forecast_mw"].iloc[0])


def test_per_valid_time_independence() -> None:
    right = pd.DataFrame(
        {
            "valid_time": _utc(DELIVERY, DELIVERY, "2025-01-15 13:00", "2025-01-15 13:00"),
            "as_of_time": _utc(
                "2025-01-14 00:00", "2025-01-14 12:00", "2025-01-14 00:00", "2025-01-14 12:00"
            ),
            "forecast_mw": [10.0, 30.0, 110.0, 130.0],
        }
    )
    left = pd.DataFrame(
        {
            "valid_time": _utc(DELIVERY, "2025-01-15 13:00"),
            "as_of_time": _utc("2025-01-14 08:00", "2025-01-14 13:00"),
        }
    )
    out = asof_join(left, right)
    assert out["forecast_mw"].tolist() == [10.0, 130.0]


def test_matches_independent_oracle_across_48_cutoffs() -> None:
    vintages = _utc("2025-01-14 00:00", "2025-01-14 06:00", "2025-01-14 12:00", "2025-01-14 18:00")
    values = [10.0, 20.0, 30.0, 40.0]
    right = pd.DataFrame(
        {
            "valid_time": _utc(DELIVERY, DELIVERY, DELIVERY, DELIVERY),
            "as_of_time": vintages,
            "forecast_mw": values,
        }
    )
    cutoffs = pd.date_range("2025-01-13 12:00", periods=48, freq="h", tz="UTC")
    left = pd.DataFrame({"valid_time": _utc(*([DELIVERY] * 48)), "as_of_time": cutoffs})
    out = asof_join(left, right)
    assert len(out) == 48
    for i, cutoff in enumerate(cutoffs):
        known = [
            value for vintage, value in zip(vintages, values, strict=True) if vintage <= cutoff
        ]
        got = out["forecast_mw"].iloc[i]
        if known:
            assert got == known[-1]
        else:
            assert pd.isna(got)


def test_left_order_preserved_and_index_reset() -> None:
    left = pd.DataFrame(
        {
            "id": [3, 1, 2],
            "valid_time": _utc(DELIVERY, DELIVERY, DELIVERY),
            "as_of_time": _utc("2025-01-14 08:00", "2025-01-14 01:00", "2025-01-14 23:00"),
        },
        index=[7, 8, 9],
    )
    out = asof_join(left, _right())
    assert out["id"].tolist() == [3, 1, 2]
    assert out["forecast_mw"].tolist() == [20.0, 10.0, 30.0]
    assert out.index.tolist() == [0, 1, 2]


def test_does_not_mutate_inputs() -> None:
    left, right = _left("2025-01-14 08:00"), _right()
    left_before, right_before = left.copy(), right.copy()
    asof_join(left, right)
    pd.testing.assert_frame_equal(left, left_before)
    pd.testing.assert_frame_equal(right, right_before)


def test_duplicate_right_versions_raise() -> None:
    right = pd.concat([_right(), _right().iloc[[1]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicated"):
        asof_join(_left("2025-01-14 08:00"), right)


def test_naive_keys_raise() -> None:
    naive = pd.DataFrame(
        {
            "valid_time": pd.to_datetime(["2025-01-15 12:00"]),
            "as_of_time": pd.to_datetime(["2025-01-14 08:00"]),
        }
    )
    with pytest.raises(TypeError, match="tz-aware"):
        asof_join(naive, _right())
    with pytest.raises(TypeError, match="tz-aware"):
        asof_join(_left("2025-01-14 08:00"), naive)


def test_null_keys_raise() -> None:
    left = _left("2025-01-14 08:00")
    left.loc[0, "as_of_time"] = pd.NaT
    with pytest.raises(ValueError, match="must not contain nulls"):
        asof_join(left, _right())


def test_missing_column_raises() -> None:
    with pytest.raises(KeyError, match="as_of_time"):
        asof_join(_left("2025-01-14 08:00").drop(columns=["as_of_time"]), _right())


def test_colliding_value_column_gets_suffix() -> None:
    left = _left("2025-01-14 08:00")
    left["forecast_mw"] = [999.0]
    out = asof_join(left, _right())
    assert out["forecast_mw"].tolist() == [999.0]
    assert out["forecast_mw_right"].tolist() == [20.0]


def test_double_collision_raises_with_clear_message() -> None:
    left = _left("2025-01-14 08:00")
    left["forecast_mw"] = [999.0]
    left["forecast_mw_right"] = [888.0]
    with pytest.raises(ValueError, match="still collide"):
        asof_join(left, _right())


def test_select_limits_columns() -> None:
    right = _right()
    right["extra"] = ["a", "b", "c"]
    out = asof_join(_left("2025-01-14 08:00"), right, select=["extra"])
    assert out["extra"].tolist() == ["b"]
    assert "forecast_mw" not in out.columns


def test_select_rejects_join_keys_and_duplicates() -> None:
    with pytest.raises(ValueError, match="value columns only"):
        asof_join(_left("2025-01-14 08:00"), _right(), select=["valid_time"])
    with pytest.raises(ValueError, match="duplicated"):
        asof_join(_left("2025-01-14 08:00"), _right(), select=["forecast_mw", "forecast_mw"])


def test_empty_right_yields_nan_columns() -> None:
    right = pd.DataFrame(
        {
            "valid_time": pd.Series([], dtype="datetime64[ns, UTC]"),
            "as_of_time": pd.Series([], dtype="datetime64[ns, UTC]"),
            "forecast_mw": pd.Series([], dtype="float64"),
        }
    )
    out = asof_join(_left("2025-01-14 08:00", "2025-01-14 09:00"), right)
    assert len(out) == 2
    assert out["forecast_mw"].isna().all()


def test_empty_left_returns_empty_with_value_columns() -> None:
    left = pd.DataFrame(
        {
            "valid_time": pd.Series([], dtype="datetime64[ns, UTC]"),
            "as_of_time": pd.Series([], dtype="datetime64[ns, UTC]"),
        }
    )
    out = asof_join(left, _right())
    assert len(out) == 0
    assert "forecast_mw" in out.columns


def test_right_without_value_columns_returns_left() -> None:
    out = asof_join(_left("2025-01-14 08:00"), _right().drop(columns=["forecast_mw"]))
    assert out.columns.tolist() == ["valid_time", "as_of_time"]


def test_asof_join_at_picks_latest_knowable_per_valid_time() -> None:
    right = pd.DataFrame(
        {
            "valid_time": _utc(DELIVERY, DELIVERY, "2025-01-15 13:00", "2025-01-15 13:00"),
            "as_of_time": _utc(
                "2025-01-14 00:00", "2025-01-14 12:00", "2025-01-14 00:00", "2025-01-14 12:00"
            ),
            "forecast_mw": [10.0, 30.0, 110.0, 130.0],
        }
    )
    left = pd.DataFrame({"valid_time": _utc(DELIVERY, "2025-01-15 13:00")})
    out = asof_join_at(left, right, pd.Timestamp("2025-01-14 08:00", tz="UTC"))
    assert out["forecast_mw"].tolist() == [10.0, 110.0]


def test_asof_join_at_boundary_is_inclusive() -> None:
    left = pd.DataFrame({"valid_time": _utc(DELIVERY)})
    out = asof_join_at(left, _right(), pd.Timestamp("2025-01-14 06:00", tz="UTC"))
    assert out["forecast_mw"].tolist() == [20.0]


def test_asof_join_at_without_knowable_vintage_yields_nan() -> None:
    left = pd.DataFrame({"valid_time": _utc(DELIVERY)})
    out = asof_join_at(left, _right(), pd.Timestamp("2025-01-13 00:00", tz="UTC"))
    assert len(out) == 1
    assert pd.isna(out["forecast_mw"].iloc[0])


def test_asof_join_at_rejects_naive_cutoff() -> None:
    left = pd.DataFrame({"valid_time": _utc(DELIVERY)})
    with pytest.raises(TypeError, match="tz-aware"):
        asof_join_at(left, _right(), pd.Timestamp("2025-01-14 08:00"))
