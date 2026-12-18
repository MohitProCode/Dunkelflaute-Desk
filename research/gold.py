"""Gold-mart IO: load dbt outputs and persist assembled model frames."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from models.dataset import DatasetConfig, ModelFrame, build_model_frame

__all__ = [
    "GOLD_TABLES",
    "build_and_save",
    "load_gold",
    "load_model_frame",
    "load_spark_spread",
]

GOLD_TABLES = ("gold_hourly", "gold_weather_hourly", "gold_fundamentals_daily")


def _normalize_time(frame: pd.DataFrame) -> pd.DataFrame:
    """Cast every datetime64 column to ns-UTC (DuckDB returns us; pandas makes ns).

    Mixed units raise MergeError in joins, so the load boundary speaks one unit.
    """
    out = frame.copy()
    for column in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[column]):
            out[column] = pd.to_datetime(out[column], utc=True).astype("datetime64[ns, UTC]")
    return out


def load_gold(db_path: str | Path) -> dict[str, pd.DataFrame]:
    """Load the three gold marts from the dbt DuckDB warehouse."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"gold warehouse not found: {db_path}")
    with duckdb.connect(str(db_path), read_only=True) as conn:
        return {
            name: _normalize_time(conn.execute(f"SELECT * FROM {name}").fetch_df())
            for name in GOLD_TABLES
        }


def load_spark_spread(db_path: str | Path) -> pd.DataFrame:
    """Load the descriptive CSV-fed spark-spread mart (never the proxy one)."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"gold warehouse not found: {db_path}")
    with duckdb.connect(str(db_path), read_only=True) as conn:
        return _normalize_time(conn.execute("SELECT * FROM gold_spark_spread").fetch_df())


def build_and_save(
    gold: dict[str, pd.DataFrame], output_dir: str | Path, config: DatasetConfig | None = None
) -> ModelFrame:
    """Assemble the model frame and persist it as parquet + JSON sidecar."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = build_model_frame(
        gold["gold_hourly"],
        gold["gold_weather_hourly"],
        gold["gold_fundamentals_daily"],
        config,
    )
    data.frame.to_parquet(output_dir / "model_frame.parquet")
    sidecar = {
        "feature_names": data.feature_names,
        "target_name": data.target_name,
        "calibration_end": data.calibration_end.isoformat(),
    }
    (output_dir / "model_meta.json").write_text(json.dumps(sidecar, indent=2))
    return data


def load_model_frame(output_dir: str | Path) -> ModelFrame:
    """Reload a persisted model frame (parquet + JSON sidecar)."""
    output_dir = Path(output_dir)
    sidecar = json.loads((output_dir / "model_meta.json").read_text())
    frame = pd.read_parquet(output_dir / "model_frame.parquet")
    frame.index = pd.to_datetime(frame.index, utc=True)
    return ModelFrame(
        frame=frame,
        feature_names=list(sidecar["feature_names"]),
        target_name=str(sidecar["target_name"]),
        calibration_end=pd.Timestamp(sidecar["calibration_end"]),
    )
