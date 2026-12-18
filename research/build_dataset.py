"""Assemble the model frame from gold marts (CLI: python -m research.build_dataset).

Reads the dbt warehouse (default ``data/desk.duckdb``), builds point-in-time
features, and writes ``data/model_frame.parquet`` + ``data/model_meta.json``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from research.gold import build_and_save, load_gold

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (returns process exit code)."""
    parser = argparse.ArgumentParser(description="Build the model frame.")
    parser.add_argument("--db", default="data/desk.duckdb")
    parser.add_argument("--out", default="data")
    parser.add_argument("--calibration-days", type=int, default=60)
    args = parser.parse_args(argv)
    from models.dataset import DatasetConfig

    gold = load_gold(Path(args.db))
    data = build_and_save(
        gold,
        Path(args.out),
        DatasetConfig(calibration_days=args.calibration_days),
    )
    print(
        f"rows={len(data.frame)} features={len(data.feature_names)} "
        f"calibration_end={data.calibration_end}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
