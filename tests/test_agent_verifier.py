"""Tests for agent.verifier: replay matching, tolerance, rejections."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.tools import BacktestTool, SqlTool
from agent.verifier import Verification, Verifier, VerifierConfig
from models.dataset import ModelFrame

AVG_SQL = "SELECT AVG(da_price_eur_mwh) AS value FROM agent_v_hourly"


def _verifier(
    agent_db: Path, tiny_model_frame: ModelFrame, config: VerifierConfig | None = None
) -> Verifier:
    sql = SqlTool(agent_db)
    backtest = BacktestTool(tiny_model_frame)
    return Verifier(sql, backtest, config or VerifierConfig())


def test_accepts_replayed_sql_value(agent_db: Path, tiny_model_frame: ModelFrame) -> None:
    verifier = _verifier(agent_db, tiny_model_frame)
    frame, call = verifier.sql.run(AVG_SQL)
    verifier.record(call.query_id, "run_sql", call.arguments)
    verdict = verifier.verify_claim(call.query_id, float(frame.iat[0, 0]))
    assert verdict.accepted
    assert isinstance(verdict, Verification)


def test_rejects_unknown_query_and_mismatch(agent_db: Path, tiny_model_frame: ModelFrame) -> None:
    verifier = _verifier(agent_db, tiny_model_frame)
    assert not verifier.verify_claim("sql_missing0000", 1.0).accepted
    _, call = verifier.sql.run(AVG_SQL)
    verifier.record(call.query_id, "run_sql", call.arguments)
    verdict = verifier.verify_claim(call.query_id, -999.0)
    assert not verdict.accepted
    assert "mismatch" in verdict.reason


def test_tolerance_boundary(agent_db: Path, tiny_model_frame: ModelFrame) -> None:
    verifier = _verifier(agent_db, tiny_model_frame, VerifierConfig(rtol=0.01, atol=0.0))
    frame, call = verifier.sql.run(AVG_SQL)
    verifier.record(call.query_id, "run_sql", call.arguments)
    expected = float(frame.iat[0, 0])
    assert verifier.verify_claim(call.query_id, expected * 1.005).accepted
    assert not verifier.verify_claim(call.query_id, expected * 1.05).accepted


def test_rejects_multi_cell_null_and_unknown_metric(
    agent_db: Path, tiny_model_frame: ModelFrame
) -> None:
    verifier = _verifier(agent_db, tiny_model_frame)
    _, multi = verifier.sql.run("SELECT * FROM agent_v_hourly LIMIT 2")
    verifier.record(multi.query_id, "run_sql", multi.arguments)
    assert "exactly one cell" in verifier.verify_claim(multi.query_id, 1.0).reason
    _, null = verifier.sql.run(
        "SELECT AVG(da_price_eur_mwh) AS value FROM agent_v_hourly WHERE 1 = 0"
    )
    verifier.record(null.query_id, "run_sql", null.arguments)
    assert "NULL" in verifier.verify_claim(null.query_id, 0.0).reason
    _, back = BacktestTool(tiny_model_frame).run("linear", 60, 0.0)
    verifier.record(back.query_id, "run_backtest", {**back.arguments, "metric": "nope"})
    assert "unknown backtest metric" in verifier.verify_claim(back.query_id, 0.0).reason


def test_accepts_replayed_backtest_metric(agent_db: Path, tiny_model_frame: ModelFrame) -> None:
    verifier = _verifier(agent_db, tiny_model_frame)
    metrics, call = BacktestTool(tiny_model_frame).run("linear", 60, 0.0)
    verifier.record(call.query_id, "run_backtest", {**call.arguments, "metric": "total_pnl"})
    verdict = verifier.verify_claim(call.query_id, metrics["total_pnl"])
    assert verdict.accepted


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="tolerances"):
        VerifierConfig(rtol=-1.0)
    with pytest.raises(ValueError, match="max_retries"):
        VerifierConfig(max_retries=-1)
