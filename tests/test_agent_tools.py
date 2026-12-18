"""Tests for agent.tools: SQL whitelist, plots, bounded backtests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from agent.tools import AgentToolError, BacktestTool, PlotTool, SqlTool
from models.dataset import ModelFrame


def test_sql_accepts_select_and_cte(agent_db: Path) -> None:
    sql = SqlTool(agent_db)
    assert sql.views == (
        "agent_v_backtest",
        "agent_v_daily",
        "agent_v_fundamentals",
        "agent_v_hourly",
    )
    frame, call = sql.run("SELECT AVG(da_price_eur_mwh) AS v FROM agent_v_hourly")
    assert frame["v"].iloc[0] == pytest.approx(55.5)
    assert call.query_id.startswith("sql_")
    cte, _ = sql.run("WITH x AS (SELECT * FROM agent_v_hourly) SELECT COUNT(*) AS n FROM x")
    assert cte["n"].iloc[0] == 48


def test_sql_rejects_writes_multi_statements_and_foreign_tables(
    agent_db: Path,
) -> None:
    sql = SqlTool(agent_db)
    for bad in (
        "DROP TABLE agent_v_hourly",
        "DELETE FROM agent_v_hourly",
        "INSERT INTO agent_v_hourly SELECT * FROM agent_v_hourly",
        "SELECT * FROM agent_v_hourly; SELECT 1",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM agent_v_nope",
        "",
    ):
        with pytest.raises(AgentToolError):
            sql.run(bad)


def test_sql_enforces_row_limit(agent_db: Path) -> None:
    sql = SqlTool(agent_db, max_rows=10)
    with pytest.raises(AgentToolError, match="row limit"):
        sql.run("SELECT * FROM agent_v_hourly")


def test_sql_enforces_timeout(agent_db: Path) -> None:
    # A zero deadline cannot be met: the worker is always still starting.
    sql = SqlTool(agent_db, timeout_seconds=0.0)
    with pytest.raises(AgentToolError, match="timed out"):
        sql.run("SELECT * FROM agent_v_hourly")


def test_sql_reports_execution_errors(agent_db: Path) -> None:
    sql = SqlTool(agent_db)
    with pytest.raises(AgentToolError, match="failed"):
        sql.run("SELECT nope FROM agent_v_hourly")


def test_plot_renders_png_and_validates(tmp_path: Path) -> None:
    plots = PlotTool(tmp_path)
    frame = pd.DataFrame({"x": [1, 2, 3], "y": [1.0, 4.0, 9.0]})
    for plot_type in ("line", "bar", "scatter"):
        path, call = plots.run(frame, plot_type, "t", "x", "y")
        assert path.exists() and path.suffix == ".png"
        assert call.tool == "make_plot"
    with pytest.raises(AgentToolError, match="plot type"):
        plots.run(frame, "pie", "t", "x", "y")
    with pytest.raises(AgentToolError, match="missing"):
        plots.run(frame, "line", "t", "x", "z")
    with pytest.raises(AgentToolError, match="empty"):
        plots.run(frame.iloc[0:0], "line", "t", "x", "y")


def test_backtest_tool_grid_and_metrics(tiny_model_frame: ModelFrame) -> None:
    tool = BacktestTool(tiny_model_frame)
    metrics, call = tool.run("linear", train_days=60, cost_eur_mwh=0.0)
    assert call.tool == "run_backtest"
    assert metrics["hit_rate"] == pytest.approx(1.0)
    assert metrics["total_pnl"] > 0
    with pytest.raises(AgentToolError, match="model"):
        tool.run("oracle")
    with pytest.raises(AgentToolError, match="train_days"):
        tool.run("linear", train_days=45)
    with pytest.raises(AgentToolError, match="cost_eur_mwh"):
        tool.run("linear", cost_eur_mwh=2.0)
