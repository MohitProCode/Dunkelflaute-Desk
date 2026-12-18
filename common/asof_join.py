"""Point-in-time (as-of) joins for bitemporal fact tables.

Every fact table in this project carries two timestamps:

* ``valid_time``: the UTC delivery interval the row describes.
* ``as_of_time``: the UTC instant when the row's contents became knowable.

A naive equality join on ``valid_time`` leaks the future: it can attach a forecast
vintage (or a revised actual) that was published *after* the decision time. These
helpers implement the only sanctioned pattern: for each left row, attach the right
row with the same ``valid_time`` whose ``as_of_time`` is the latest one at or
before the left row's knowledge cutoff (``<=`` semantics; equality counts as known).

Contracts (violations raise; nothing is silently coerced or dropped):

* Key columns must be tz-aware ``datetime64`` and non-null in both frames.
* ``right`` must not contain duplicated ``(valid_time, as_of_time)`` pairs; silver
  is responsible for deduplicating vintages before joining.
* Output preserves left row order with a fresh RangeIndex, followed by the joined
  value columns. Right value columns that collide with left columns (other than
  the join key) are renamed with ``suffix``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import pandas as pd

__all__ = ["asof_join", "asof_join_at"]

#: Internal helper column names. Double-underscore prefixing keeps collisions with
#: real columns unlikely; a collision would surface as a merge error, not bad data.
_LEFT_ROW_ID = "__ddesk_left_row_id__"
_RIGHT_ASOF = "__ddesk_right_asof__"


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], frame_name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"{frame_name} is missing required columns: {missing}")


def _require_tz_aware(frame: pd.DataFrame, column: str, frame_name: str) -> None:
    dtype = frame[column].dtype
    if not isinstance(dtype, pd.DatetimeTZDtype):
        raise TypeError(
            f"{frame_name}[{column!r}] must be tz-aware datetime64, got {dtype}. "
            "Store UTC; never join on naive timestamps."
        )
    if bool(frame[column].isna().any()):
        raise ValueError(f"{frame_name}[{column!r}] must not contain nulls")


def _check_right_versions(right: pd.DataFrame, on: str, right_as_of: str) -> None:
    duplicates = int(right.duplicated(subset=[on, right_as_of]).sum())
    if duplicates:
        raise ValueError(
            f"right has {duplicates} duplicated ({on}, {right_as_of}) rows; "
            "deduplicate vintages in silver before joining"
        )


def _value_columns(
    right: pd.DataFrame,
    on: str,
    right_as_of: str,
    select: Sequence[str] | None,
) -> list[str]:
    if select is None:
        return [column for column in right.columns if column not in (on, right_as_of)]
    columns = list(select)
    if on in columns or right_as_of in columns:
        raise ValueError("select must list value columns only, not the join keys")
    if len(set(columns)) != len(columns):
        raise ValueError(f"select lists duplicated columns: {columns}")
    _require_columns(right, columns, "right")
    return columns


def _prepare_right(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: str,
    right_as_of: str,
    value_columns: Sequence[str],
    suffix: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Rename the right as-of column and any colliding value columns."""
    rename = {right_as_of: _RIGHT_ASOF}
    for column in value_columns:
        if column in left.columns:
            rename[column] = f"{column}{suffix}"
    prepared = right[[on, right_as_of, *value_columns]].rename(columns=rename)
    targets = [rename.get(column, column) for column in value_columns]
    clashes = [target for target in targets if target in left.columns]
    if clashes:
        raise ValueError(
            f"suffixed columns still collide with left: {clashes}; pick another suffix"
        )
    return prepared, targets


def asof_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    on: str = "valid_time",
    left_as_of: str = "as_of_time",
    right_as_of: str = "as_of_time",
    select: Sequence[str] | None = None,
    suffix: str = "_right",
) -> pd.DataFrame:
    """Join each left row to the latest right vintage knowable at its cutoff.

    For every left row, candidate right rows share the same ``on`` value and have
    ``right_as_of <= left_as_of``; the candidate with the greatest ``right_as_of``
    wins. Left rows with no knowable candidate keep their left values and get NaN
    (NaT for datetimes) in the joined columns.

    Args:
        left: Left frame with ``on`` and ``left_as_of`` columns.
        right: Right (vintaged) frame with ``on`` and ``right_as_of`` columns.
        on: Delivery-time column present in both frames.
        left_as_of: Knowledge-cutoff column in ``left``.
        right_as_of: Vintage column in ``right``.
        select: Right value columns to attach (default: all non-key columns).
        suffix: Suffix for right value columns colliding with left columns.

    Returns:
        A new frame with left's columns (in left row order, RangeIndex) plus the
        joined value columns.

    Raises:
        KeyError: If a required column is missing.
        TypeError: If a key column is not tz-aware datetime64.
        ValueError: If a key column contains nulls, if ``right`` has duplicated
            ``(on, right_as_of)`` pairs, if ``select`` names a join key or lists
            duplicates, or if a suffixed column still collides with ``left``.
    """
    _require_columns(left, [on, left_as_of], "left")
    _require_columns(right, [on, right_as_of], "right")
    _require_tz_aware(left, on, "left")
    _require_tz_aware(left, left_as_of, "left")
    _require_tz_aware(right, on, "right")
    _require_tz_aware(right, right_as_of, "right")
    _check_right_versions(right, on, right_as_of)
    value_columns = _value_columns(right, on, right_as_of, select)
    prepared, targets = _prepare_right(left, right, on, right_as_of, value_columns, suffix)

    ranked = left.reset_index(drop=True)
    ranked[_LEFT_ROW_ID] = range(len(ranked))
    merged = ranked.merge(prepared, on=on, how="left")
    knowable = merged[_RIGHT_ASOF].isna() | (merged[_RIGHT_ASOF] <= merged[left_as_of])
    winners = (
        merged.loc[knowable]
        .sort_values(_RIGHT_ASOF)
        .drop_duplicates(subset=[_LEFT_ROW_ID], keep="last")
        .set_index(_LEFT_ROW_ID)[targets]
    )
    return ranked.drop(columns=[_LEFT_ROW_ID]).join(winners, how="left")


def asof_join_at(
    left: pd.DataFrame,
    right: pd.DataFrame,
    as_of: datetime,
    *,
    on: str = "valid_time",
    right_as_of: str = "as_of_time",
    select: Sequence[str] | None = None,
    suffix: str = "_right",
) -> pd.DataFrame:
    """Join each left row to the latest right vintage knowable at scalar ``as_of``.

    This is the single-cutoff variant of :func:`asof_join`, for the common case of
    reconstructing "everything the desk knew at time T". ``left`` needs only the
    ``on`` column. Knowability is inclusive: vintages with ``right_as_of == as_of``
    count as known.

    Raises:
        TypeError: If ``as_of`` is naive or a key column is not tz-aware datetime64.
        KeyError: If a required column is missing.
        ValueError: If a key column contains nulls, if ``right`` has duplicated
            ``(on, right_as_of)`` pairs, if ``select`` names a join key or lists
            duplicates, or if a suffixed column still collides with ``left``.
    """
    as_of_ts = pd.Timestamp(as_of)
    if as_of_ts.tzinfo is None:
        raise TypeError("as_of must be tz-aware")
    _require_columns(left, [on], "left")
    _require_columns(right, [on, right_as_of], "right")
    _require_tz_aware(left, on, "left")
    _require_tz_aware(right, on, "right")
    _require_tz_aware(right, right_as_of, "right")
    _check_right_versions(right, on, right_as_of)
    value_columns = _value_columns(right, on, right_as_of, select)
    prepared, targets = _prepare_right(left, right, on, right_as_of, value_columns, suffix)

    vintage = (
        prepared[prepared[_RIGHT_ASOF] <= as_of_ts]
        .sort_values(_RIGHT_ASOF)
        .drop_duplicates(subset=[on], keep="last")
    )
    return left.merge(vintage[[on, *targets]], on=on, how="left")
