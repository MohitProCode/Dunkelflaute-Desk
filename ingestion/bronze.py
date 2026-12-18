"""Bronze writers: raw immutable partitioned Parquet plus ingestion sidecars.

Layout per partition::

    <root>/<source>/<table>/<key>=<value>/.../data.parquet
                                              _meta.json
                                              _ingestions.jsonl

``data.parquet`` holds raw rows with ``valid_time``/``as_of_time`` normalized to
UTC. ``_meta.json`` describes the latest write whose content changed, and
``_ingestions.jsonl`` appends one line per such write, so upstream corrections
stay auditable while pure re-runs leave the directory byte-identical. Writes are
atomic (temporary file plus rename), so a failed run can never leave a torn
partition behind.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import common

__all__ = [
    "BronzeWriteResult",
    "list_bronze_partitions",
    "partition_dir",
    "read_bronze_meta",
    "read_bronze_partition",
    "write_bronze_partition",
]

DATA_FILENAME = "data.parquet"
META_FILENAME = "_meta.json"
LOG_FILENAME = "_ingestions.jsonl"
_SAFE_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*")


@dataclass(frozen=True)
class BronzeWriteResult:
    """Outcome of one bronze write."""

    path: Path
    rows: int
    sha256: str
    changed: bool


def partition_dir(root: Path, source: str, table: str, partition: Mapping[str, str]) -> Path:
    """Return the directory for a bronze partition (keys sorted for stable paths)."""
    _check_part("source", source)
    _check_part("table", table)
    if not partition:
        raise ValueError("partition must map at least one key to a value")
    segments = []
    for key in sorted(partition):
        value = partition[key]
        if not isinstance(value, str):
            raise TypeError(f"partition value for {key!r} must be str, got {type(value).__name__}")
        _check_part(f"partition key {key!r}", key)
        _check_part(f"partition value for {key!r}", value)
        segments.append(f"{key}={value}")
    return root.joinpath(source, table, *segments)


def write_bronze_partition(
    df: pd.DataFrame,
    *,
    root: Path,
    source: str,
    table: str,
    partition: Mapping[str, str],
    request_params: Mapping[str, str],
    source_url: str | None = None,
    ingested_at: datetime | None = None,
    code_version: str | None = None,
) -> BronzeWriteResult:
    """Write one bronze partition atomically and return its receipt.

    Args:
        df: Raw rows with tz-aware, non-null ``valid_time``/``as_of_time``.
            Empty frames are allowed: they record an explicit "no data" state
            that reads back as zero rows (distinct from a missing partition).
        root: Bronze root directory.
        source: Source name (e.g. ``"entsoe"``).
        table: Table name within the source (e.g. ``"da_prices"``).
        partition: Partition keys to values (e.g. ``{"delivery_date": "2025-01-06"}``).
        request_params: Request that produced the rows (secrets must be redacted
            by the caller).
        source_url: Source endpoint, if any.
        ingested_at: Ingestion instant (defaults to now, UTC).
        code_version: Code version stamp (defaults to the package version).

    Raises:
        KeyError: If a bitemporal key column is missing.
        TypeError: If a key column is not tz-aware datetime64, or a partition
            value is not a string.
        ValueError: If a key column contains nulls, or a path segment is unsafe.
    """
    _require_bitemporal_keys(df)
    canonical = df.copy()
    for column in ("valid_time", "as_of_time"):
        canonical[column] = canonical[column].dt.tz_convert("UTC")
    directory = partition_dir(root, source, table, partition)
    directory.mkdir(parents=True, exist_ok=True)
    observed_at = _resolve_ingested_at(ingested_at)
    version = code_version if code_version is not None else common.__version__
    arrow_table = pa.Table.from_pandas(canonical, preserve_index=False)
    digest = _write_parquet_atomically(arrow_table, directory / DATA_FILENAME)
    entry: dict[str, object] = {
        "ingested_at": observed_at.isoformat(),
        "sha256": digest,
        "rows": len(canonical),
        "code_version": version,
    }
    changed = _record_ingestion(directory, entry)
    if changed:
        meta: dict[str, object] = {
            "source": source,
            "table": table,
            "partition": {key: partition[key] for key in sorted(partition)},
            "source_url": source_url,
            "request_params": dict(request_params),
            "columns": list(canonical.columns),
            **entry,
        }
        _write_json_atomically(directory / META_FILENAME, meta)
    return BronzeWriteResult(
        path=directory / DATA_FILENAME, rows=len(canonical), sha256=digest, changed=changed
    )


def read_bronze_partition(directory: Path) -> pd.DataFrame:
    """Read back the rows of one bronze partition directory."""
    path = directory / DATA_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"no bronze partition at {directory}")
    frame: pd.DataFrame = pq.read_table(path).to_pandas()
    return frame


def read_bronze_meta(directory: Path) -> dict[str, Any]:
    """Read back the ``_meta.json`` sidecar of one bronze partition directory."""
    path = directory / META_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"no bronze metadata at {directory}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"corrupt bronze metadata at {path}")
    return data


def list_bronze_partitions(root: Path, source: str, table: str) -> list[dict[str, str]]:
    """List partition mappings holding a ``data.parquet`` file, sorted by path."""
    base = root / source / table
    if not base.is_dir():
        return []
    found = []
    for data_file in sorted(base.rglob(DATA_FILENAME)):
        partition: dict[str, str] = {}
        for segment in data_file.parent.relative_to(base).parts:
            key, separator, value = segment.partition("=")
            if not separator or not key or not value:
                raise ValueError(f"bronze file outside key=value layout: {data_file}")
            partition[key] = value
        if not partition:
            raise ValueError(f"bronze file outside key=value layout: {data_file}")
        found.append(partition)
    return found


def _check_part(label: str, value: str) -> None:
    if not _SAFE_PART.fullmatch(value):
        raise ValueError(f"{label} {value!r} is not a safe path segment")


def _require_bitemporal_keys(df: pd.DataFrame) -> None:
    for column in ("valid_time", "as_of_time"):
        if column not in df.columns:
            raise KeyError(f"bronze rows lack required column {column!r}")
        dtype = df[column].dtype
        if not isinstance(dtype, pd.DatetimeTZDtype):
            raise TypeError(f"bronze column {column!r} must be tz-aware datetime64, got {dtype}")
        if bool(df[column].isna().any()):
            raise ValueError(f"bronze column {column!r} must not contain nulls")


def _resolve_ingested_at(ingested_at: datetime | None) -> datetime:
    if ingested_at is None:
        return datetime.now(timezone.utc)
    if ingested_at.tzinfo is None or ingested_at.utcoffset() is None:
        raise TypeError("ingested_at must be tz-aware")
    return ingested_at.astimezone(timezone.utc)


def _write_parquet_atomically(table: pa.Table, path: Path) -> str:
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        tmp_path = Path(handle.name)
    try:
        pq.write_table(table, tmp_path, compression="snappy", version="2.6")
        digest = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return digest


def _write_json_atomically(path: Path, payload: Mapping[str, object]) -> None:
    with NamedTemporaryFile(
        dir=path.parent, suffix=".tmp", delete=False, mode="w", encoding="utf-8"
    ) as handle:
        json.dump(payload, handle, sort_keys=True, indent=2)
        handle.write("\n")
        tmp_path = Path(handle.name)
    try:
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _record_ingestion(directory: Path, entry: Mapping[str, object]) -> bool:
    """Append ``entry`` unless the last logged write has identical content."""
    log_path = directory / LOG_FILENAME
    if log_path.exists():
        lines = log_path.read_text(encoding="utf-8").splitlines()
        if lines:
            last = json.loads(lines[-1])
            if last.get("sha256") == entry["sha256"] and last.get("rows") == entry["rows"]:
                return False
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
    return True
