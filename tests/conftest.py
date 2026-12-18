"""Shared fixtures: tiny agent database and model frame (offline, fast)."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from models.dataset import TARGET, ModelFrame


@pytest.fixture()
def agent_db(tmp_path: Path) -> Path:
    """Minimal governed database with all four ``agent_v_*`` marts."""
    db = tmp_path / "agent.duckdb"
    hours = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    # All four frames below are referenced by name in the CREATE TABLE
    # statements via DuckDB's Python-object replacement scan.
    hourly = pd.DataFrame(  # noqa: F841
        {
            "hour_utc": hours,
            "da_price_eur_mwh": 50.0 + (hours.hour % 12),
            "load_gw": 55.0,
            "wind_gw": 10.0,
            "solar_gw": 2.0,
            "residual_gw": 43.0,
            "residual_fc_gw": 42.0,
            "surprise_gw": 1.0,
            "spark_eur_mwh": 20.0,
            "source": "synthetic",
        }
    )
    daily = pd.DataFrame(  # noqa: F841
        {
            "day": [pd.Timestamp("2024-01-01").date(), pd.Timestamp("2024-01-02").date()],
            "avg_price": [55.0, 56.0],
            "max_price": [61.0, 62.0],
            "min_price": [50.0, 51.0],
            "avg_residual": [43.0, 44.0],
            "max_residual": [45.0, 46.0],
            "dunkel_hours": [0, 8],
            "source": "synthetic",
        }
    )
    funds = pd.DataFrame(  # noqa: F841
        {
            "gas_day": [pd.Timestamp("2024-01-01").date(), pd.Timestamp("2024-01-02").date()],
            "de_full_pct": [90.0, 89.0],
            "eu_full_pct": [88.0, 87.5],
            "ttf_eur_mwh": [40.0, 41.0],
            "eua_eur_t": [70.0, 71.0],
            "source": "synthetic",
        }
    )
    backtest = pd.DataFrame(  # noqa: F841
        [
            {
                "model": "linear",
                "train_days": 120,
                "cost_eur_mwh": 1.5,
                "metric": "sharpe",
                "value": 0.5,
                "source": "synthetic",
            },
            {
                "model": "linear",
                "train_days": 120,
                "cost_eur_mwh": 1.5,
                "metric": "total_pnl",
                "value": 100.0,
                "source": "synthetic",
            },
            {
                "model": "linear",
                "train_days": 120,
                "cost_eur_mwh": 1.5,
                "metric": "hit_rate",
                "value": 0.55,
                "source": "synthetic",
            },
        ]
    )
    with duckdb.connect(str(db)) as conn:
        conn.execute("CREATE TABLE agent_v_hourly AS SELECT * FROM hourly")
        conn.execute("CREATE TABLE agent_v_daily AS SELECT * FROM daily")
        conn.execute("CREATE TABLE agent_v_fundamentals AS SELECT * FROM funds")
        conn.execute("CREATE TABLE agent_v_backtest AS SELECT * FROM backtest")
    return db


@pytest.fixture()
def tiny_model_frame() -> ModelFrame:
    """200-day frame with a perfect linear signal (fits the tool grid)."""
    hours = pd.date_range("2024-01-01", periods=200 * 24, freq="h", tz="UTC")
    magnitude = np.where(np.arange(len(hours)) % 2 == 0, 5.0, 3.0)
    edge = np.where(np.arange(len(hours)) % 4 < 2, magnitude, -magnitude)
    frame = pd.DataFrame(
        {
            "x": edge,
            "lag_price_d1": 50.0,
            "lag_price_wk": 50.0,
            "residual_fc_gw": 40.0,
            "residual_gw": np.arange(len(hours), dtype=float),
            TARGET: 50.0 + edge,
        },
        index=hours,
    )
    return ModelFrame(
        frame=frame, feature_names=["x"], target_name=TARGET, calibration_end=hours[0]
    )
