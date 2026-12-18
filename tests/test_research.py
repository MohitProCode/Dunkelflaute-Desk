"""Tests for the research CLIs: marts, case study, export, eval report."""

from __future__ import annotations

import json
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from models.dataset import DatasetConfig
from research.build_dataset import main as build_dataset_main
from research.case_study import WINDOW_HOURS, find_tradeable_window, run_case_study
from research.eval_report import main as eval_report_main
from research.export_dashboard import export
from research.gold import build_and_save, load_gold, load_model_frame
from research.marts import build_marts
from research.merit_order import main as merit_order_main
from research.run_backtests import splice_readme

LOCS = ("north", "central", "south")
VARS = ("temperature_2m", "wind_speed_100m", "shortwave_radiation")


@pytest.fixture()
def gold_frames() -> dict[str, pd.DataFrame]:
    """12 days of gold-shaped fixtures with a mid-window residual spike."""
    rng = np.random.default_rng(13)
    hours = pd.date_range("2024-01-01", periods=12 * 24, freq="h", tz="UTC")
    n = len(hours)
    temp = rng.normal(5, 4, n)
    load = 55 + 0.6 * (15 - temp)
    wind = np.clip(rng.normal(15, 5, n), 0, 40)
    solar = np.clip(8 * np.sin(2 * np.pi * (hours.hour - 6) / 24), 0, None)
    # Dunkel-like spike on Jan 6-7: calm, dark, cold.
    spike = (hours >= "2024-01-06") & (hours < "2024-01-08")
    wind = np.where(spike, 2.0, wind)
    solar = np.where(spike, 0.0, solar)
    load = np.where(spike, load + 6.0, load)
    residual = load - wind - solar
    price = 30 + 1.5 * residual + rng.normal(0, 2, n)
    hourly = pd.DataFrame(
        {
            "hour_utc": hours,
            "load_gw": load,
            "wind_gw": wind,
            "solar_gw": solar,
            "residual_gw": residual,
            "load_fc_gw": load + rng.normal(0, 0.5, n),
            "wind_fc_gw": wind + rng.normal(0, 0.5, n),
            "solar_fc_gw": solar,
            "residual_fc_gw": residual + rng.normal(0, 0.5, n),
            "da_price_eur_mwh": price,
            "price_as_of": hours - pd.Timedelta(hours=20),
            "forecast_as_of": hours - pd.Timedelta(hours=20),
            "actuals_as_of": hours + pd.Timedelta(days=2),
        }
    )
    rows = []
    for hour, t in zip(hours, temp, strict=True):
        for loc in LOCS:
            for var in VARS:
                val = {"temperature_2m": t, "wind_speed_100m": 8.0, "shortwave_radiation": 100.0}[
                    var
                ]
                for lead in (0, 1, 2):
                    rows.append((hour, loc, var, lead, val))
    weather = pd.DataFrame(rows, columns=["hour_utc", "location", "variable", "lead_days", "value"])
    gas_days = pd.date_range("2024-01-01", periods=12, freq="D")
    fundamentals = pd.DataFrame(
        {
            "gas_day": gas_days.date,
            "de_full_pct": np.linspace(90, 86, 12),
            "eu_full_pct": np.linspace(88, 85, 12),
            "ttf_eur_mwh": 40.0,
            "eua_eur_t": 70.0,
            "storage_as_of": gas_days + pd.Timedelta(hours=18),
            "prices_as_of": gas_days + pd.Timedelta(hours=18),
        }
    )
    return {
        "gold_hourly": hourly,
        "gold_weather_hourly": weather,
        "gold_fundamentals_daily": fundamentals,
    }


@pytest.fixture()
def desk_db(tmp_path: Path, gold_frames: dict[str, pd.DataFrame]) -> Path:
    """DuckDB warehouse with the gold tables plus the spark-spread mart."""
    db = tmp_path / "desk.duckdb"
    with duckdb.connect(str(db)) as conn:
        # `frame` is referenced by name in the SQL via DuckDB replacement scan.
        for name, frame in gold_frames.items():  # noqa: B007
            conn.execute(f"CREATE TABLE {name} AS SELECT * FROM frame")
        # Referenced by name in the SQL below via DuckDB replacement scan.
        spark = pd.DataFrame(  # noqa: F841
            {
                "hour_utc": gold_frames["gold_hourly"]["hour_utc"],
                "da_price_eur_mwh": gold_frames["gold_hourly"]["da_price_eur_mwh"],
                "ttf_eur_mwh": 40.0,
                "eua_eur_t": 70.0,
                "eta": 0.55,
                "ef": 0.37,
                "spark_eur_mwh": gold_frames["gold_hourly"]["da_price_eur_mwh"]
                - 40.0 / 0.55
                - 0.37 * 70.0,
                "price_provenance": "CSV",
            }
        )
        conn.execute("CREATE TABLE gold_spark_spread AS SELECT * FROM spark")
    return db


@pytest.fixture()
def model_dir(tmp_path: Path, gold_frames: dict[str, pd.DataFrame]) -> Path:
    """Model-frame directory assembled from fixtures (7-day calibration)."""
    out = tmp_path / "model"
    build_and_save(gold_frames, out, DatasetConfig(calibration_days=7))
    return out


@pytest.fixture()
def results_dir(tmp_path: Path) -> Path:
    """Minimal backtest-metrics payload for marts/export tests."""
    out = tmp_path / "results"
    out.mkdir()
    metrics = {
        "linear@1.50": {
            "n_hours": 100.0,
            "n_traded": 50.0,
            "hit_rate": 0.55,
            "total_pnl": 100.0,
            "sharpe": 0.5,
            "max_drawdown": -20.0,
            "turnover": 0.5,
            "mae": 3.0,
            "rmse": 4.0,
        }
    }
    (out / "backtest_metrics.json").write_text(json.dumps(metrics))
    (out / "attribution.json").write_text(
        json.dumps(
            {
                "linear@1.50": {
                    "pnl_extreme": 60.0,
                    "pnl_rest": 40.0,
                    "n_extreme": 10.0,
                    "threshold_gw": 45.0,
                }
            }
        )
    )
    return out


def test_load_gold_roundtrip(desk_db: Path) -> None:
    gold = load_gold(desk_db)
    assert set(gold) == {"gold_hourly", "gold_weather_hourly", "gold_fundamentals_daily"}
    assert len(gold["gold_hourly"]) == 12 * 24
    with pytest.raises(FileNotFoundError):
        load_gold(desk_db.parent / "missing.duckdb")


def test_model_frame_save_and_reload(model_dir: Path) -> None:
    data = load_model_frame(model_dir)
    assert len(data.frame) == 5 * 24  # 12 days minus 7 calibration days
    assert data.target_name == "da_price_eur_mwh"
    assert "surprise_gw" in data.feature_names


def test_build_dataset_main(desk_db: Path, tmp_path: Path) -> None:
    out = tmp_path / "cli-model"
    code = build_dataset_main(["--db", str(desk_db), "--out", str(out), "--calibration-days", "7"])
    assert code == 0
    assert (out / "model_frame.parquet").exists()
    assert (out / "model_meta.json").exists()


def test_marts_build_governed_tables(
    desk_db: Path, model_dir: Path, results_dir: Path, tmp_path: Path
) -> None:
    agent_db = build_marts(
        desk_db, model_dir, results_dir, tmp_path / "agent.duckdb", source="synthetic"
    )
    with duckdb.connect(str(agent_db), read_only=True) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_name LIKE 'agent_v_%'"
            ).fetchall()
        }
    assert tables == {"agent_v_hourly", "agent_v_daily", "agent_v_fundamentals", "agent_v_backtest"}
    with duckdb.connect(str(agent_db), read_only=True) as conn:
        spark = conn.execute(
            "SELECT spark_eur_mwh, price_provenance FROM agent_v_hourly LIMIT 1"
        ).fetchone()
        backtest = conn.execute(
            "SELECT COUNT(*) FROM agent_v_backtest WHERE model = 'linear'"
        ).fetchone()
    assert spark is not None and spark[0] is not None and spark[1] == "CSV"
    assert backtest is not None and backtest[0] == 9


def test_case_study_finds_the_spike(desk_db: Path, model_dir: Path, tmp_path: Path) -> None:
    results = tmp_path / "case"
    out = run_case_study(desk_db, model_dir, results)
    text = out.read_text()
    window = re.search(r"Window \(UTC\): (\S+ \S+) \.\. (\S+ \S+)", text)
    assert window is not None
    start = pd.Timestamp(window.group(1))
    end = pd.Timestamp(window.group(2))
    # Discovered window must cover the Jan 6-8 residual spike.
    assert start <= pd.Timestamp("2024-01-06", tz="UTC")
    assert end >= pd.Timestamp("2024-01-08", tz="UTC")
    assert (results / "case_study_episode.png").exists()


def test_find_tradeable_window_covers_and_ranks() -> None:
    hours = pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC")
    residual = np.ones(200)
    residual[10:82] = 100.0  # best window, but outside trade coverage
    residual[120:192] = 50.0  # best covered window
    hourly = pd.DataFrame({"hour_utc": hours, "residual_gw": residual})
    window = find_tradeable_window(hourly, hours[100:])
    assert len(window) == WINDOW_HOURS
    assert window["hour_utc"].min() >= hours[100]
    assert window["residual_gw"].mean() == pytest.approx(50.0)
    with pytest.raises(ValueError, match="trade coverage"):
        find_tradeable_window(hourly, hours[:10])


def test_merit_order_main(desk_db: Path, tmp_path: Path) -> None:
    results = tmp_path / "merit"
    assert merit_order_main(["--db", str(desk_db), "--results", str(results)]) == 0
    assert (results / "merit_order.png").exists()


def test_eval_report_main_end_to_end(
    desk_db: Path, model_dir: Path, results_dir: Path, tmp_path: Path
) -> None:
    agent_db = build_marts(
        desk_db, model_dir, results_dir, tmp_path / "agent.duckdb", source="synthetic"
    )
    code = eval_report_main(
        [
            "--agent-db",
            str(agent_db),
            "--data",
            str(model_dir),
            "--results",
            str(results_dir),
            "--plots",
            str(tmp_path / "plots"),
        ]
    )
    assert code == 0
    payload = json.loads((results_dir / "eval.json").read_text())
    assert payload["n_cases"] >= 59
    assert payload["numeric_accuracy"] == 1.0
    assert payload["unsupported_with_verifier"] == 0.0
    assert (results_dir / "eval.md").exists()


def test_export_dashboard_writes_bundle(
    desk_db: Path, model_dir: Path, results_dir: Path, tmp_path: Path
) -> None:
    dashboard = tmp_path / "dashboard"
    out = export(results_dir, desk_db, model_dir, dashboard, source="synthetic")
    names = {path.name for path in out.glob("*.json")}
    assert names == {
        "manifest.json",
        "metrics.json",
        "equity.json",
        "regimes.json",
        "episode.json",
        "eval.json",
        "lab.json",
    }
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["rows"] == 5 * 24
    assert manifest["source"] == "synthetic"
    assert manifest["coverage"]["entsoe.da_prices"]["partitions"] == 0
    assert manifest["warehouse"]["gold_hourly"] == 12 * 24
    lab = json.loads((out / "lab.json").read_text())
    assert lab["models"] == []  # no trades fixture: honest empty
    assert lab["hours"] == []
    assert lab["trace"] is None
    episode = json.loads((out / "episode.json").read_text())
    assert len(episode["hourly"]) == 72
    assert episode["trade_pnl"] is None  # no trades fixture: honest null
    assert all(hour["pos"] is None for hour in episode["hourly"])
    equity = json.loads((out / "equity.json").read_text())
    assert equity["curves"] == []


def test_export_dashboard_risk_daily_and_positions(
    desk_db: Path, model_dir: Path, results_dir: Path, tmp_path: Path
) -> None:
    # 96 traded hours over the Jan 6-9 spike: 48 long then 48 short.
    hours = pd.date_range("2024-01-06", periods=96, freq="h", tz="UTC")
    pnl = np.array([10.0] * 48 + [-4.0] * 48)
    trades = pd.DataFrame(
        {
            "pred": 50.0,
            "actual": 55.0,
            "anchor": 52.0,
            "position": np.array([1.0] * 48 + [-1.0] * 48),
            "pnl": pnl,
            "residual_fc_gw": 40.0,
            "residual_gw": 41.0,
        },
        index=hours,
    )
    trades.to_parquet(results_dir / "trades_linear@1.50.parquet")
    dashboard = tmp_path / "dashboard-risk"
    out = export(results_dir, desk_db, model_dir, dashboard, source="synthetic")
    equity = json.loads((out / "equity.json").read_text())
    assert len(equity["curves"]) == 1
    curve = equity["curves"][0]
    assert curve["model"] == "linear"
    assert [point["pnl"] for point in curve["daily"]] == [240.0, 240.0, -96.0, -96.0]
    assert [point["equity"] for point in curve["points"]] == [240.0, 480.0, 384.0, 288.0]
    risk = curve["risk"]
    assert risk["var95_daily"] == pytest.approx(-96.0)
    assert risk["best_day"] == 240.0
    assert risk["worst_day"] == -96.0
    assert risk["profit_factor"] == pytest.approx(2.5)
    assert (risk["win_days"], risk["loss_days"]) == (2, 2)
    assert risk["avg_win"] == 240.0
    assert risk["avg_loss"] == -96.0
    assert risk["exposure_long"] == pytest.approx(0.5)
    assert risk["exposure_short"] == pytest.approx(0.5)
    episode = json.loads((out / "episode.json").read_text())
    # Best covered 72h window starts at the spike open: 48 long + 24 short.
    positions = [hour["pos"] for hour in episode["hourly"]]
    assert positions == [1] * 48 + [-1] * 24
    assert episode["trade_pnl"] == pytest.approx(48 * 10.0 + 24 * -4.0)
    assert episode["trade_n"] == 72


def test_export_dashboard_lab_passthrough(
    desk_db: Path, model_dir: Path, results_dir: Path, tmp_path: Path
) -> None:
    hours = pd.date_range("2024-01-06", periods=96, freq="h", tz="UTC")
    actual = np.full(96, 55.0)
    actual[60] = 99.0  # peak at 2024-01-08T12:00Z
    trades = pd.DataFrame(
        {
            "pred": 50.0,
            "actual": actual,
            "anchor": 52.0,
            "position": 1.0,
            "pnl": 10.0,
            "residual_fc_gw": 40.0,
            "residual_gw": 41.0,
        },
        index=hours,
    )
    trades.to_parquet(results_dir / "trades_linear@1.50.parquet")
    dashboard = tmp_path / "dashboard-lab"
    out = export(results_dir, desk_db, model_dir, dashboard, source="synthetic")
    lab = json.loads((out / "lab.json").read_text())
    assert lab["edge_multiple"] == 1.0
    assert lab["models"] == ["linear"]
    assert len(lab["hours"]) == 96
    first = lab["hours"][0]
    assert first["t"] == "2024-01-06T00:00:00+00:00"
    # Money fields pass through exactly (client recompute matches backtest).
    assert (first["actual"], first["anchor"], first["pred"]["linear"]) == (55.0, 52.0, 50.0)
    # Gate stamps precede the hour (knowability, not leakage).
    assert first["gate"] < first["t"]
    # Hours covered by the model frame (Jan 8+) carry feature snapshots;
    # earlier hours honestly show nulls.
    assert first["feat"]["residual_fc_gw"] is None
    assert lab["hours"][48]["feat"]["residual_fc_gw"] is not None
    # Lag as-of stamps: D-1 source gate and embargo-cleared residual source.
    assert first["asof"]["lag_price_d1"] == "2024-01-04T11:45:00+00:00"
    assert first["asof"]["lag_residual_wk"] == "2024-01-04T23:00:00+00:00"
    assert all(hour["asof"]["lag_price_d1"] <= hour["gate"] for hour in lab["hours"])
    assert all(hour["asof"]["lag_price_wk"] <= hour["gate"] for hour in lab["hours"])
    assert all(hour["asof"]["lag_residual_wk"] <= hour["gate"] for hour in lab["hours"])
    assert lab["trace"]["t"] == "2024-01-08T12:00:00+00:00"
    parts = lab["trace"]["partitions"]
    assert parts["entsoe.*"] == "2024-01-08"  # Berlin delivery day
    assert parts["open_meteo.weather_vintages"] == "2024-01-08"  # UTC day
    assert parts["agsi.storage"] == "2024-01-08"  # gas day
    assert parts["prices.ttf_eua"] == "history=full"


def test_apply_all_sizes_every_traded_key(tmp_path: Path) -> None:
    from research.risk_overlay import apply_all

    results = tmp_path / "results"
    results.mkdir()
    hours = pd.date_range("2024-01-06", periods=48, freq="h", tz="UTC")
    trades = pd.DataFrame(
        {
            "pred": 55.0,
            "actual": 56.0,
            "anchor": 50.0,
            "position": 1.0,
            "pnl": 4.5,
            "residual_fc_gw": 40.0,
            "residual_gw": 41.0,
        },
        index=hours,
    )
    trades.to_parquet(results / "trades_linear@1.50.parquet")
    (results / "backtest_metrics.json").write_text(
        json.dumps({"linear@1.50": {"total_pnl": 216.0}, "ghost@1.50": {}})
    )
    payload = apply_all(results)
    assert payload["config"]["target_vol_annual_eur"] == 3000.0
    assert set(payload) == {"config", "linear@1.50"}  # ghost key skipped
    entry = payload["linear@1.50"]
    assert entry["unsized"] == {"total_pnl": 216.0}
    # Constant tape: size 1 for the 24h warmup, then max leverage 2 on zero vol.
    assert entry["sized"]["total_pnl"] == pytest.approx(24 * 4.5 + 24 * 4.5 * 2.0)
    assert (results / "trades_risk_linear@1.50.parquet").exists()
    assert json.loads((results / "risk_metrics.json").read_text()) == payload


def test_splice_readme_supports_custom_markers(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Demo\n\n<!-- SYN:BEGIN -->\nold\n<!-- SYN:END -->\n\n"
        "<!-- LIVE:BEGIN -->\nold\n<!-- LIVE:END -->\n"
    )
    splice_readme(
        tmp_path, "| live |\n", begin_marker="<!-- LIVE:BEGIN -->", end_marker="<!-- LIVE:END -->"
    )
    text = readme.read_text()
    assert "<!-- SYN:BEGIN -->\nold\n<!-- SYN:END -->" in text
    assert "<!-- LIVE:BEGIN -->\n| live |\n<!-- LIVE:END -->" in text
