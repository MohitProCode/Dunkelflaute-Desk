"""Build the governed agent database: ``agent_v_*`` semantic marts.

Materializes self-contained tables (not live views) so the agent database is
portable and readable under a read-only connection: hourly and daily power
marts, fundamentals, and the backtest results mart. Spark spreads come from
the CSV-fed ``gold_spark_spread`` mart (same-day closes, descriptive only,
never a model feature) with its price provenance carried per row. Dataset
provenance is stamped per row via ``--source`` (default ``synthetic``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import pandas as pd

from research.gold import load_gold, load_spark_spread

__all__ = ["build_marts", "main"]


def build_marts(
    db_path: str | Path,
    data_dir: str | Path,
    results_dir: str | Path,
    agent_db: str | Path,
    source: str = "synthetic",
) -> Path:
    """Build ``agent_db`` from gold, the model frame, and backtest results."""
    agent_db = Path(agent_db)
    if agent_db.exists():
        agent_db.unlink()
    gold = load_gold(db_path)
    hourly = gold["gold_hourly"].copy()
    hourly["hour_utc"] = pd.to_datetime(hourly["hour_utc"], utc=True)
    frame = pd.read_parquet(Path(data_dir) / "model_frame.parquet")
    frame.index = pd.to_datetime(frame.index, utc=True)
    surprise = frame["surprise_gw"]
    funds = gold["gold_fundamentals_daily"].copy()
    spark = load_spark_spread(db_path)
    spark["hour_utc"] = pd.to_datetime(spark["hour_utc"], utc=True)
    merged = hourly.merge(
        spark[["hour_utc", "spark_eur_mwh", "price_provenance"]],
        on="hour_utc",
        how="left",
    )
    merged["surprise_gw"] = merged["hour_utc"].map(surprise).to_numpy(dtype=float)
    merged["source"] = source
    # Referenced by name inside the CREATE TABLE ... SELECT statements below
    # via DuckDB's Python-object replacement scan (invisible to ruff).
    agent_hourly = merged[  # noqa: F841
        [
            "hour_utc",
            "da_price_eur_mwh",
            "load_gw",
            "wind_gw",
            "solar_gw",
            "residual_gw",
            "residual_fc_gw",
            "surprise_gw",
            "spark_eur_mwh",
            "price_provenance",
            "source",
        ]
    ]
    berlin_days = merged["hour_utc"].dt.tz_convert("Europe/Berlin").dt.date
    threshold = float(merged["residual_gw"].quantile(0.9))
    daily = (
        merged.assign(day=berlin_days)
        .groupby("day", observed=True)
        .agg(
            avg_price=("da_price_eur_mwh", "mean"),
            max_price=("da_price_eur_mwh", "max"),
            min_price=("da_price_eur_mwh", "min"),
            avg_residual=("residual_gw", "mean"),
            max_residual=("residual_gw", "max"),
            dunkel_hours=("residual_gw", lambda s: int((s >= threshold).sum())),
        )
        .reset_index()
    )
    daily["source"] = source
    agent_funds = funds[
        ["gas_day", "de_full_pct", "eu_full_pct", "ttf_eur_mwh", "eua_eur_t"]
    ].copy()
    agent_funds["source"] = source
    metrics = json.loads((Path(results_dir) / "backtest_metrics.json").read_text())
    backtest_rows = [
        {
            "model": key.split("@")[0],
            "train_days": 120,
            "cost_eur_mwh": float(key.split("@")[1]),
            "metric": metric,
            "value": value,
            "source": source,
        }
        for key, values in metrics.items()
        if "@" in key
        for metric, value in values.items()
    ]
    # Used by name in the CREATE TABLE below via DuckDB replacement scan.
    agent_backtest = pd.DataFrame(backtest_rows)  # noqa: F841
    with duckdb.connect(str(agent_db)) as conn:
        conn.execute("CREATE TABLE agent_v_hourly AS SELECT * FROM agent_hourly")
        conn.execute("CREATE TABLE agent_v_daily AS SELECT * FROM daily")
        conn.execute("CREATE TABLE agent_v_fundamentals AS SELECT * FROM agent_funds")
        conn.execute("CREATE TABLE agent_v_backtest AS SELECT * FROM agent_backtest")
        conn.execute(
            "COMMENT ON TABLE agent_v_hourly IS "
            "'Governed hourly mart. spark_eur_mwh comes from gold_spark_spread "
            "(same-day closes, descriptive only, not a model feature).'"
        )
    return agent_db


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (returns process exit code)."""
    parser = argparse.ArgumentParser(description="Build the agent database.")
    parser.add_argument("--db", default="data/desk.duckdb")
    parser.add_argument("--data", default="data")
    parser.add_argument("--results", default="results")
    parser.add_argument("--agent-db", default="data/agent.duckdb")
    parser.add_argument("--source", default="synthetic")
    args = parser.parse_args(argv)
    out = build_marts(
        Path(args.db), Path(args.data), Path(args.results), Path(args.agent_db), args.source
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
