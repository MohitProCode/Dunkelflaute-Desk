"""Export static JSON for the React dashboard (CLI).

Reads backtest/case-study/eval results plus gold marts and writes
``dashboard/public/data/*.json``. Most series are downsampled to dashboard
scale (daily equity, 72 hourly episode points); the full-resolution artifacts
stay in ``results/``. The exception is ``lab.json``: every test-fold hour
with per-model predictions and feature snapshots, so the Trade Lab tab can
recompute positions for any cost assumption client-side.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

import duckdb
import pandas as pd

from common.time_utils import delivery_day_bounds_utc
from ingestion.bronze import list_bronze_partitions
from ingestion.entsoe import actuals_as_of
from models.backtest import BacktestConfig
from models.dataset import DatasetConfig
from models.features import gate_cutoffs
from research.case_study import find_tradeable_window
from research.gold import load_gold, load_spark_spread

__all__ = ["export", "main"]

#: Model-frame columns worth showing in the trade inspector (interpretable
#: subset; the full frame stays in ``model_frame.parquet``).
_LAB_FEATURES = (
    "residual_fc_gw",
    "load_fc_gw",
    "wind_fc_gw",
    "solar_fc_gw",
    "implied_residual_gw",
    "surprise_gw",
    "lag_price_wk",
    "lag_residual_wk",
    "de_full_pct",
    "storage_dev_pct",
    "ttf_eur_mwh",
    "eua_eur_t",
    "central_temperature_2m_d2",
    "central_wind_speed_100m_d2",
    "central_shortwave_radiation_d2",
)

_LAB_MODELS = ("persistence", "last_week", "linear", "lgbm")

_COVERAGE_TABLES = (
    ("entsoe", "da_prices", "delivery_date"),
    ("entsoe", "load_actual", "delivery_date"),
    ("entsoe", "load_forecast", "delivery_date"),
    ("entsoe", "wind_solar_forecast", "delivery_date"),
    ("entsoe", "generation_actual", "delivery_date"),
    ("open_meteo", "weather_vintages", "valid_date"),
    ("agsi", "storage", "gas_day"),
    ("prices", "ttf_eua", "history"),
    ("prices", "ttf_eua_proxy", "start_date"),
)


def export(
    results_dir: str | Path,
    db_path: str | Path,
    data_dir: str | Path,
    dashboard_dir: str | Path,
    source: str = "synthetic",
) -> Path:
    """Write the dashboard JSON bundle; returns the data directory."""
    results_dir, dashboard_dir = Path(results_dir), Path(dashboard_dir)
    data_dir = Path(data_dir)
    out = dashboard_dir / "public" / "data"
    out.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((results_dir / "backtest_metrics.json").read_text())
    manifest = _manifest(results_dir, data_dir, db_path, source)
    _write(out / "manifest.json", manifest)
    _write(out / "metrics.json", _metrics_payload(metrics, manifest, results_dir))
    _write(out / "equity.json", _equity_payload(results_dir, manifest))
    _write(out / "regimes.json", _regimes_payload(results_dir, manifest))
    _write(out / "episode.json", _episode_payload(results_dir, db_path))
    _write(out / "eval.json", _eval_payload(results_dir))
    _write(out / "lab.json", _lab_payload(results_dir, data_dir))
    return out


def _manifest(
    results_dir: Path, data_dir: Path, db_path: str | Path, source: str
) -> dict[str, Any]:
    meta = json.loads((Path(data_dir) / "model_meta.json").read_text())
    frame = pd.read_parquet(Path(data_dir) / "model_frame.parquet")
    stamps = pd.to_datetime(frame.index, utc=True)
    return {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "source": source,
        "rows": len(frame),
        "calibration_end": meta["calibration_end"],
        "window_start": stamps.min().date().isoformat(),
        "window_end": stamps.max().date().isoformat(),
        "coverage": _coverage_payload(Path(data_dir)),
        "warehouse": _warehouse_payload(Path(db_path)),
    }


def _warehouse_payload(db_path: Path) -> dict[str, int]:
    """Row counts per silver/gold table (missing warehouse -> empty)."""
    if not db_path.exists():
        return {}
    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        names = [
            row[0]
            for row in connection.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        ]
        out = {}
        for name in sorted(names):
            if name.startswith("silver_") or name.startswith("gold_"):
                row = connection.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()
                out[name] = int(row[0]) if row is not None else 0
        return out
    finally:
        connection.close()


def _coverage_payload(data_dir: Path) -> dict[str, dict[str, Any]]:
    """Bronze partition counts and spans per table (zeros when absent)."""
    bronze = data_dir / "bronze"
    coverage: dict[str, dict[str, Any]] = {}
    for source, table, key in _COVERAGE_TABLES:
        values = sorted(
            partition[key]
            for partition in list_bronze_partitions(bronze, source, table)
            if key in partition
        )
        coverage[f"{source}.{table}"] = {
            "partitions": len(values),
            "first": values[0] if values else None,
            "last": values[-1] if values else None,
        }
    return coverage


def _metrics_payload(
    metrics: dict[str, Any], manifest: dict[str, Any], results_dir: Path
) -> dict[str, Any]:
    attribution_path = results_dir / "attribution.json"
    models = []
    for key in sorted(m for m in metrics if "@" in m):
        model, cost = key.split("@")
        values = metrics[key]
        models.append(
            {
                "model": model,
                "cost": float(cost),
                "n_traded": int(values["n_traded"]),
                "hit_rate": _num(values["hit_rate"]),
                "total_pnl": float(values["total_pnl"]),
                "sharpe": float(values["sharpe"]),
                "max_drawdown": float(values["max_drawdown"]),
                "turnover": float(values["turnover"]),
                "mae": float(values["mae"]),
            }
        )
    return {
        "generated_at": manifest["generated_at"],
        "source": manifest["source"],
        "models": models,
        "quantile": metrics.get("lgbm_quantile_diagnostic", {}),
        "attribution": json.loads(attribution_path.read_text())
        if attribution_path.exists()
        else {},
    }


def _equity_payload(results_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    curves = []
    for key in ("persistence@1.50", "last_week@1.50", "linear@1.50", "lgbm@1.50"):
        path = results_dir / f"trades_{key}.parquet"
        if not path.exists():
            continue
        trades = pd.read_parquet(path)
        trades.index = pd.to_datetime(trades.index, utc=True)
        daily = trades["pnl"].resample("D").sum()
        equity = daily.cumsum()
        curves.append(
            {
                "model": key.split("@")[0],
                "points": [
                    {"t": pd.Timestamp(cast(Any, ts)).isoformat(), "equity": round(float(eq), 2)}
                    for ts, eq in equity.items()
                ],
                "daily": [
                    {"t": pd.Timestamp(cast(Any, ts)).isoformat(), "pnl": round(float(pnl), 2)}
                    for ts, pnl in daily.items()
                ],
                "risk": _risk_stats(trades, daily),
            }
        )
    return {"generated_at": manifest["generated_at"], "curves": curves}


def _risk_stats(trades: pd.DataFrame, daily: pd.Series) -> dict[str, Any]:
    """Desk risk facts from hourly positions and the daily P&L series."""
    pnl = pd.to_numeric(daily, errors="coerce").dropna()
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(losses.sum()) if len(losses) else 0.0
    positions = pd.to_numeric(trades["position"], errors="coerce").fillna(0.0)
    hours = len(positions)
    return {
        "var95_daily": _num(float(pnl.quantile(0.05))) if len(pnl) else None,
        "best_day": _num(float(pnl.max())) if len(pnl) else None,
        "worst_day": _num(float(pnl.min())) if len(pnl) else None,
        "profit_factor": _num(gross_win / abs(gross_loss)) if gross_loss < 0 else None,
        "win_days": int(len(wins)),
        "loss_days": int(len(losses)),
        "avg_win": _num(gross_win / len(wins)) if len(wins) else None,
        "avg_loss": _num(gross_loss / len(losses)) if len(losses) else None,
        "exposure_long": _num(float((positions > 0).mean())) if hours else None,
        "exposure_short": _num(float((positions < 0).mean())) if hours else None,
    }


def _regimes_payload(results_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    path = results_dir / "trades_linear@1.50.parquet"
    rows: list[dict[str, Any]] = []
    if path.exists():
        trades = pd.read_parquet(path)
        try:
            bins = pd.qcut(trades["residual_fc_gw"], 10, labels=False, duplicates="drop")
        except ValueError:
            bins = None
        if bins is not None and not pd.isna(bins).all():
            for key, group in trades.assign(decile=bins).groupby("decile", observed=True):
                taken = group[group["position"] != 0]
                rows.append(
                    {
                        "decile": int(cast(Any, key)),
                        "n_hours": len(group),
                        "n_traded": len(taken),
                        "pnl": round(float(group["pnl"].sum()), 2),
                        "hit_rate": _num(
                            float((taken["pnl"] > 0).mean()) if len(taken) else float("nan")
                        ),
                    }
                )
    return {"generated_at": manifest["generated_at"], "model": "linear@1.50", "rows": rows}


def _episode_payload(results_dir: Path, db_path: str | Path) -> dict[str, Any]:
    gold = load_gold(db_path)
    hourly = gold["gold_hourly"].copy()
    hourly["hour_utc"] = pd.to_datetime(hourly["hour_utc"], utc=True)
    trades_path = Path(results_dir) / "trades_linear@1.50.parquet"
    trades_index = (
        pd.to_datetime(pd.read_parquet(trades_path).index, utc=True)
        if trades_path.exists()
        else None
    )
    window = find_tradeable_window(hourly, trades_index)
    spark_mart = load_spark_spread(db_path)
    spark_mart["hour_utc"] = pd.to_datetime(spark_mart["hour_utc"], utc=True)
    window = window.merge(spark_mart[["hour_utc", "spark_eur_mwh"]], on="hour_utc", how="left")
    spark = pd.Series(
        pd.to_numeric(window["spark_eur_mwh"], errors="coerce").to_numpy(dtype=float),
        index=window.index,
    )
    trade_pnl: float | None = None
    trade_n: int | None = None
    positions: dict[pd.Timestamp, int] = {}
    if trades_path.exists():
        trades = pd.read_parquet(trades_path)
        trades.index = pd.to_datetime(trades.index, utc=True)
        start, end = window["hour_utc"].iloc[0], window["hour_utc"].iloc[-1]
        sliced = trades[(trades.index >= start) & (trades.index <= end)]
        trade_pnl = round(float(sliced["pnl"].sum()), 2)
        trade_n = int((sliced["position"] != 0).sum())
        pos = pd.to_numeric(sliced["position"], errors="coerce").dropna()
        positions = {pd.Timestamp(cast(Any, ts)): int(v) for ts, v in pos.items()}
    return {
        "start": window["hour_utc"].iloc[0].isoformat(),
        "end": window["hour_utc"].iloc[-1].isoformat(),
        "mean_residual": round(float(window["residual_gw"].mean()), 2),
        "peak_residual": round(float(window["residual_gw"].max()), 2),
        "mean_price": round(float(window["da_price_eur_mwh"].mean()), 2),
        "max_price": round(float(window["da_price_eur_mwh"].max()), 2),
        "mean_spark": round(float(spark.mean()), 2),
        "min_spark": round(float(spark.min()), 2),
        "trade_pnl": trade_pnl,
        "trade_n": trade_n,
        "hourly": [
            {
                "t": ts.isoformat(),
                "residual": _num(row["residual_gw"]),
                "residual_fc": _num(row["residual_fc_gw"]),
                "price": _num(row["da_price_eur_mwh"]),
                "spark": _num(sp),
                "pos": positions.get(pd.Timestamp(ts)),
            }
            for ts, row, sp in zip(
                window["hour_utc"], window.to_dict("records"), spark, strict=True
            )
        ],
    }


def _eval_payload(results_dir: Path) -> dict[str, Any]:
    path = results_dir / "eval.json"
    if not path.exists():
        return {
            "n_cases": 0,
            "numeric_accuracy": 0.0,
            "unsupported_with_verifier": 0.0,
            "unsupported_without_verifier": 0.0,
            "abstention_rate": 0.0,
            "mean_latency_seconds": 0.0,
            "mean_tokens": 0.0,
        }
    payload = json.loads(path.read_text())
    return {
        key: payload[key]
        for key in (
            "n_cases",
            "numeric_accuracy",
            "unsupported_with_verifier",
            "unsupported_without_verifier",
            "abstention_rate",
            "mean_latency_seconds",
            "mean_tokens",
        )
    }


def _num(value: float | int | str | None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def _lab_payload(results_dir: Path, data_dir: Path) -> dict[str, Any]:
    """Hourly Trade Lab rows: money fields exact, features display-rounded.

    ``actual``/``anchor``/``pred`` keep full precision so the client can
    recompute positions for any cost assumption bit-for-bit with
    ``models.backtest`` (``edge_multiple`` recorded here, not duplicated).
    """
    edge_multiple = BacktestConfig(model="linear").edge_multiple
    trades: dict[str, pd.DataFrame] = {}
    for model in _LAB_MODELS:
        path = results_dir / f"trades_{model}@1.50.parquet"
        if path.exists():
            frame = pd.read_parquet(path)
            frame.index = pd.to_datetime(frame.index, utc=True)
            trades[model] = frame
    if not trades:
        return {"edge_multiple": edge_multiple, "models": [], "hours": [], "trace": None}
    base = trades["linear"] if "linear" in trades else next(iter(trades.values()))
    hours = pd.to_datetime(base.index, utc=True).sort_values()
    model_frame = pd.read_parquet(data_dir / "model_frame.parquet")
    model_frame.index = pd.to_datetime(model_frame.index, utc=True)
    feats = model_frame.reindex(hours)
    preds = {model: frame["pred"].reindex(hours) for model, frame in trades.items()}
    cuts = gate_cutoffs(pd.Series(hours, index=hours))
    asofs = _lag_asofs(hours)
    rows: list[dict[str, Any]] = []
    for pos, ts in enumerate(hours):
        pred = {model: _raw(series.iloc[pos]) for model, series in preds.items()}
        rows.append(
            {
                "t": pd.Timestamp(ts).isoformat(),
                "gate": pd.Timestamp(cuts["cutoff"].iloc[pos]).isoformat(),
                "actual": _raw(base["actual"].iloc[pos]),
                "anchor": _raw(base["anchor"].iloc[pos]),
                "pred": pred,
                "residual_fc": _num(base["residual_fc_gw"].iloc[pos]),
                "residual": _num(base["residual_gw"].iloc[pos]),
                "asof": {
                    "lag_price_d1": asofs["lag_price_d1"][pos],
                    "lag_price_wk": asofs["lag_price_wk"][pos],
                    "lag_residual_wk": asofs["lag_residual_wk"][pos],
                },
                "feat": {
                    name: _num(feats[name].iloc[pos]) if name in feats else None
                    for name in _LAB_FEATURES
                },
            }
        )
    peak = max(
        (row for row in rows if row["actual"] is not None),
        key=lambda row: cast(float, row["actual"]),
        default=None,
    )
    return {
        "edge_multiple": edge_multiple,
        "models": sorted(trades),
        "hours": rows,
        "trace": _trace_payload(peak) if peak is not None else None,
    }


def _lag_asofs(hours: pd.DatetimeIndex) -> dict[str, list[str]]:
    """Knowability stamps for the lag features (lags from DatasetConfig).

    Price lags clear at the source hour's auction gate; the residual lag
    clears at the source delivery-day end plus the 7-day actuals embargo.
    """
    cfg = DatasetConfig()
    out: dict[str, list[str]] = {}
    for name, lag in (
        ("lag_price_d1", cfg.lag_price_days),
        ("lag_price_wk", cfg.lag_week_days),
    ):
        sources = pd.Series(hours - pd.Timedelta(days=lag), index=hours)
        cuts = gate_cutoffs(sources)
        out[name] = [pd.Timestamp(ts).isoformat() for ts in cuts["cutoff"]]
    res_sources = hours - pd.Timedelta(days=cfg.lag_residual_days)
    berlin_days = res_sources.tz_convert("Europe/Berlin").date
    ends = {day: delivery_day_bounds_utc(day)[1] for day in set(berlin_days)}
    out["lag_residual_wk"] = [actuals_as_of(ends[day]).isoformat() for day in berlin_days]
    return out


def _trace_payload(peak: dict[str, Any]) -> dict[str, Any]:
    """Bronze partition keys holding the peak hour's raw inputs."""
    ts = pd.Timestamp(peak["t"])
    berlin = ts.tz_convert("Europe/Berlin")
    gas_day = (ts - pd.Timedelta(hours=6)).tz_convert("Europe/Berlin").date().isoformat()
    return {
        "t": peak["t"],
        "gate": peak["gate"],
        "partitions": {
            "entsoe.*": berlin.date().isoformat(),
            "open_meteo.weather_vintages": ts.date().isoformat(),
            "agsi.storage": gas_day,
            "prices.ttf_eua": "history=full",
        },
    }


def _raw(value: Any) -> float | None:
    """Full-precision nullable float (money fields; NaN/NaT -> None)."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2))


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (returns process exit code)."""
    parser = argparse.ArgumentParser(description="Export dashboard JSON.")
    parser.add_argument("--results", default="results")
    parser.add_argument("--db", default="data/desk.duckdb")
    parser.add_argument("--data", default="data")
    parser.add_argument("--dashboard", default="dashboard")
    parser.add_argument("--source", default="synthetic")
    args = parser.parse_args(argv)
    out = export(
        Path(args.results), Path(args.db), Path(args.data), Path(args.dashboard), args.source
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
