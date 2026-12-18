"""Tests for ingestion.bronze: layout, atomicity, idempotency, audit log."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from ingestion.bronze import (
    BronzeWriteResult,
    list_bronze_partitions,
    partition_dir,
    read_bronze_meta,
    read_bronze_partition,
    write_bronze_partition,
)

FIXED_NOW = datetime(2025, 6, 1, 12, 0, tzinfo=timezone.utc)


def _facts(rows: int = 2, *, value: float = 1.0) -> pd.DataFrame:
    starts = pd.date_range("2025-01-05 23:00", periods=rows, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "valid_time": starts,
            "as_of_time": pd.Timestamp("2025-01-05 11:45", tz="UTC"),
            "value": [value] * rows,
        }
    )


def _write(
    root: Path,
    df: pd.DataFrame | None = None,
    *,
    partition: dict[str, str] | None = None,
    ingested_at: datetime | None = None,
) -> BronzeWriteResult:
    return write_bronze_partition(
        _facts() if df is None else df,
        root=root,
        source="entsoe",
        table="da_prices",
        partition={"delivery_date": "2025-01-06"} if partition is None else partition,
        request_params={"documentType": "A44"},
        source_url="https://example.com/api",
        ingested_at=FIXED_NOW if ingested_at is None else ingested_at,
        code_version="test",
    )


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def test_write_read_roundtrip(tmp_path: Path) -> None:
    result = _write(tmp_path)
    assert result.rows == 2
    assert result.changed is True
    frame = read_bronze_partition(result.path.parent)
    pd.testing.assert_frame_equal(frame, _facts(), check_dtype=False)
    # The datetime unit (ns/us/ms) varies by pyarrow/pandas version; the UTC
    # instant and tz-awareness are what matter.
    for column in ("valid_time", "as_of_time"):
        assert isinstance(frame[column].dtype, pd.DatetimeTZDtype)
        assert str(frame[column].dtype).endswith(", UTC]")


def test_rewrite_with_identical_content_leaves_directory_untouched(tmp_path: Path) -> None:
    first = _write(tmp_path)
    before = _snapshot(first.path.parent)
    second = _write(tmp_path, ingested_at=FIXED_NOW + timedelta(hours=1))
    assert second.changed is False
    assert second.sha256 == first.sha256
    assert _snapshot(second.path.parent) == before


def test_changed_content_updates_data_and_appends_log(tmp_path: Path) -> None:
    first = _write(tmp_path)
    second = _write(tmp_path, _facts(value=2.0))
    assert second.changed is True
    assert second.sha256 != first.sha256
    log_lines = (second.path.parent / "_ingestions.jsonl").read_text().splitlines()
    assert len(log_lines) == 2
    assert [json.loads(line)["sha256"] for line in log_lines] == [first.sha256, second.sha256]
    frame = read_bronze_partition(second.path.parent)
    assert frame["value"].tolist() == [2.0, 2.0]


def test_empty_frame_writes_explicit_empty_partition(tmp_path: Path) -> None:
    empty = pd.DataFrame(
        {
            "valid_time": pd.Series([], dtype="datetime64[ns, UTC]"),
            "as_of_time": pd.Series([], dtype="datetime64[ns, UTC]"),
            "value": pd.Series([], dtype="float64"),
        }
    )
    result = _write(tmp_path, empty)
    assert result.rows == 0
    frame = read_bronze_partition(result.path.parent)
    assert len(frame) == 0
    assert list(frame.columns) == ["valid_time", "as_of_time", "value"]


def test_meta_sidecar_contents(tmp_path: Path) -> None:
    result = _write(tmp_path)
    meta = read_bronze_meta(result.path.parent)
    assert meta["source"] == "entsoe"
    assert meta["table"] == "da_prices"
    assert meta["partition"] == {"delivery_date": "2025-01-06"}
    assert meta["request_params"] == {"documentType": "A44"}
    assert meta["rows"] == 2
    assert meta["columns"] == ["valid_time", "as_of_time", "value"]
    assert meta["sha256"] == result.sha256
    assert meta["code_version"] == "test"


def test_no_temp_files_left_behind(tmp_path: Path) -> None:
    result = _write(tmp_path)
    leftovers = [path for path in result.path.parent.iterdir() if path.suffix == ".tmp"]
    assert leftovers == []


def test_list_partitions(tmp_path: Path) -> None:
    _write(tmp_path, partition={"delivery_date": "2025-01-07"})
    _write(tmp_path, partition={"delivery_date": "2025-01-06"})
    assert list_bronze_partitions(tmp_path, "entsoe", "da_prices") == [
        {"delivery_date": "2025-01-06"},
        {"delivery_date": "2025-01-07"},
    ]
    assert list_bronze_partitions(tmp_path, "entsoe", "missing_table") == []


def test_list_partitions_rejects_stray_files(tmp_path: Path) -> None:
    stray_dir = tmp_path / "entsoe" / "da_prices"
    stray_dir.mkdir(parents=True)
    (stray_dir / "data.parquet").write_bytes(b"junk")
    with pytest.raises(ValueError, match="key=value layout"):
        list_bronze_partitions(tmp_path, "entsoe", "da_prices")


def test_partition_dir_sorts_keys(tmp_path: Path) -> None:
    directory = partition_dir(tmp_path, "s", "t", {"b": "2", "a": "1"})
    assert directory == tmp_path / "s" / "t" / "a=1" / "b=2"


def test_unsafe_segments_raise(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="safe path segment"):
        partition_dir(tmp_path, "../x", "t", {"a": "1"})
    with pytest.raises(ValueError, match="safe path segment"):
        partition_dir(tmp_path, "s", "t", {"a": "1/2"})
    with pytest.raises(ValueError, match="at least one key"):
        partition_dir(tmp_path, "s", "t", {})
    with pytest.raises(TypeError, match="must be str"):
        partition_dir(tmp_path, "s", "t", {"a": 1})


def test_bitemporal_contract_enforced(tmp_path: Path) -> None:
    naive = _facts()
    naive["valid_time"] = pd.to_datetime(["2025-01-05 23:00", "2025-01-06 00:00"])
    with pytest.raises(TypeError, match="tz-aware"):
        _write(tmp_path, naive)
    nulled = _facts()
    nulled.loc[0, "as_of_time"] = pd.NaT
    with pytest.raises(ValueError, match="must not contain nulls"):
        _write(tmp_path, nulled)
    with pytest.raises(KeyError, match="valid_time"):
        _write(tmp_path, _facts().drop(columns=["valid_time"]))
    with pytest.raises(TypeError, match="tz-aware"):
        _write(tmp_path, ingested_at=datetime(2025, 6, 1, 12, 0))


def test_non_utc_aware_keys_are_normalized_to_utc(tmp_path: Path) -> None:
    frame = _facts()
    frame["valid_time"] = frame["valid_time"].dt.tz_convert("Europe/Berlin")
    result = _write(tmp_path, frame)
    stored = read_bronze_partition(result.path.parent)
    assert isinstance(stored["valid_time"].dtype, pd.DatetimeTZDtype)
    assert stored["valid_time"].tolist() == _facts()["valid_time"].tolist()


def test_read_missing_paths_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no bronze partition"):
        read_bronze_partition(tmp_path / "nowhere")
    with pytest.raises(FileNotFoundError, match="no bronze metadata"):
        read_bronze_meta(tmp_path / "nowhere")
