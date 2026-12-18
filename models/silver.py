"""Silver validation runner: Pandera contracts over dbt-built silver tables.

Reads each silver table from DuckDB, splits rows with
:func:`models.contracts.split_quarantine`, and writes failures to the quarantine
area. Run after ``dbt build`` via ``python -m models.silver``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from common.config import Settings
from models.contracts import TABLE_SCHEMAS, split_quarantine, write_quarantine

__all__ = ["SilverValidationError", "ValidationReport", "main", "validate_silver_layer"]


class SilverValidationError(Exception):
    """Silver tables are missing or unreadable (run dbt build first)."""


@dataclass(frozen=True)
class ValidationReport:
    """Per-table validation outcome."""

    table: str
    rows: int
    quarantined: int
    reasons: dict[str, int]


def validate_silver_layer(
    settings: Settings,
    connection: duckdb.DuckDBPyConnection,
    *,
    run_date: date | None = None,
    tables: Sequence[str] | None = None,
) -> list[ValidationReport]:
    """Validate silver tables (default all); quarantine failures; return reports.

    Args:
        tables: Subset of TABLE_SCHEMAS to validate (e.g. everything but the
            proxy table in live warehouses, where it is disabled).
    """
    wanted = list(tables) if tables is not None else sorted(TABLE_SCHEMAS)
    unknown = [table for table in wanted if table not in TABLE_SCHEMAS]
    if unknown:
        raise ValueError(f"unknown silver tables {unknown} (expected {sorted(TABLE_SCHEMAS)})")
    today = run_date if run_date is not None else datetime.now(timezone.utc).date()
    reports = []
    for table in wanted:
        schema = TABLE_SCHEMAS[table]
        try:
            # Table names come from the TABLE_SCHEMAS registry, never user input.
            frame = connection.execute(f"select * from {table}").fetchdf()
        except duckdb.Error as exc:
            raise SilverValidationError(f"cannot read silver table {table}: {exc}") from exc
        frame = _normalize(frame)
        _, bad = split_quarantine(frame, schema)
        reasons: dict[str, int] = {}
        if not bad.empty:
            write_quarantine(bad, root=settings.quarantine_dir, table=table, run_date=today)
            for code in bad["reason_code"].tolist():
                reasons[str(code)] = reasons.get(str(code), 0) + 1
        reports.append(
            ValidationReport(table=table, rows=len(frame), quarantined=len(bad), reasons=reasons)
        )
    return reports


def _normalize(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize DuckDB-returned dtypes to contract dtypes (lossless)."""
    normalized = frame.copy()
    if "gas_day" in normalized.columns:
        normalized["gas_day"] = pd.to_datetime(normalized["gas_day"]).dt.date
    return normalized


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: validate silver tables in the configured DuckDB file."""
    parser = argparse.ArgumentParser(description="Validate silver tables, quarantine failures.")
    parser.add_argument("--run-date", type=date.fromisoformat, default=None)
    parser.add_argument("--duckdb-path", type=str, default=None)
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="data root for quarantine output (default: DDESK_DATA_DIR)",
    )
    parser.add_argument(
        "--tables",
        type=str,
        default=None,
        help="comma-separated subset of silver tables (default: all)",
    )
    args = parser.parse_args(argv)
    settings = Settings.from_env()
    if args.data_dir:
        settings = replace(settings, data_dir=Path(args.data_dir))
    duckdb_path = args.duckdb_path or str(settings.duckdb_path)
    tables = args.tables.split(",") if args.tables else None
    connection = duckdb.connect(duckdb_path)
    try:
        reports = validate_silver_layer(settings, connection, run_date=args.run_date, tables=tables)
    finally:
        connection.close()
    print(
        json.dumps(
            [
                {
                    "table": report.table,
                    "rows": report.rows,
                    "quarantined": report.quarantined,
                    "reasons": report.reasons,
                }
                for report in reports
            ],
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
