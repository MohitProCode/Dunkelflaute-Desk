"""Tests for agent.runtime: governed loop, retry, abstention (mocked LLM)."""

from __future__ import annotations

import json
from pathlib import Path

from agent.runtime import AgentRuntime, MockLLMClient
from agent.tools import AgentToolError, BacktestTool, PlotTool, SqlTool
from agent.verifier import Verifier
from models.dataset import ModelFrame

AVG_SQL = "SELECT AVG(da_price_eur_mwh) AS value FROM agent_v_hourly"


def _runtime(
    agent_db: Path,
    tmp_path: Path,
    tiny_model_frame: ModelFrame,
    script: list[str],
    max_retries: int = 2,
) -> AgentRuntime:
    sql = SqlTool(agent_db)
    plots = PlotTool(tmp_path / "plots")
    backtest = BacktestTool(tiny_model_frame)
    verifier = Verifier(sql, backtest)
    return AgentRuntime(
        sql, plots, backtest, verifier, MockLLMClient(script), max_retries=max_retries
    )


def _plan(*calls: dict) -> str:
    return json.dumps({"tool_calls": list(calls)})


def _report(value: float, query_id: str) -> str:
    return json.dumps(
        {
            "summary": "done",
            "abstained": False,
            "claims": [
                {"statement": "avg price", "value": value, "unit": "EUR/MWh", "query_id": query_id}
            ],
        }
    )


def test_happy_path_accepts_first_try(
    agent_db: Path, tmp_path: Path, tiny_model_frame: ModelFrame
) -> None:
    probe = SqlTool(agent_db)
    frame, call = probe.run(AVG_SQL)
    script = [
        _plan({"tool": "run_sql", "arguments": {"sql": AVG_SQL}}),
        _report(float(frame.iat[0, 0]), call.query_id),
    ]
    outcome = _runtime(agent_db, tmp_path, tiny_model_frame, script).answer("avg?")
    assert len(outcome.report.claims) == 1
    assert not outcome.report.abstained
    assert outcome.retries_used == 0
    assert outcome.verifications[0].accepted


def test_retry_then_accept(agent_db: Path, tmp_path: Path, tiny_model_frame: ModelFrame) -> None:
    frame, call = SqlTool(agent_db).run(AVG_SQL)
    script = [
        _plan({"tool": "run_sql", "arguments": {"sql": AVG_SQL}}),
        _report(-1.0, call.query_id),
        _report(float(frame.iat[0, 0]), call.query_id),
    ]
    outcome = _runtime(agent_db, tmp_path, tiny_model_frame, script).answer("avg?")
    assert outcome.retries_used == 1
    assert len(outcome.report.claims) == 1
    assert not outcome.report.abstained


def test_exhausted_retries_abstain_and_drop(
    agent_db: Path, tmp_path: Path, tiny_model_frame: ModelFrame
) -> None:
    _, call = SqlTool(agent_db).run(AVG_SQL)
    script = [
        _plan({"tool": "run_sql", "arguments": {"sql": AVG_SQL}}),
        _report(-1.0, call.query_id),
        _report(-2.0, call.query_id),
    ]
    outcome = _runtime(agent_db, tmp_path, tiny_model_frame, script, max_retries=1).answer("avg?")
    assert outcome.retries_used == 1
    assert outcome.report.abstained
    assert outcome.report.claims == []


def test_unparseable_report_abstains(
    agent_db: Path, tmp_path: Path, tiny_model_frame: ModelFrame
) -> None:
    script = [_plan({"tool": "run_sql", "arguments": {"sql": AVG_SQL}}), "not json"]
    outcome = _runtime(agent_db, tmp_path, tiny_model_frame, script).answer("avg?")
    assert outcome.report.abstained
    assert outcome.report.claims == []


def test_rejected_tool_call_cannot_back_a_claim(
    agent_db: Path, tmp_path: Path, tiny_model_frame: ModelFrame
) -> None:
    script = [
        _plan({"tool": "run_sql", "arguments": {"sql": "DROP TABLE agent_v_hourly"}}),
        _report(1.0, "sql_fake00000000"),
        _report(2.0, "sql_fake00000000"),
    ]
    outcome = _runtime(agent_db, tmp_path, tiny_model_frame, script, max_retries=1).answer("avg?")
    assert outcome.report.abstained
    assert outcome.report.claims == []


def test_backtest_claim_verifies(
    agent_db: Path, tmp_path: Path, tiny_model_frame: ModelFrame
) -> None:
    metrics, call = BacktestTool(tiny_model_frame).run("linear", 60, 0.0)
    script = [
        _plan(
            {
                "tool": "run_backtest",
                "arguments": {
                    "model": "linear",
                    "train_days": 60,
                    "cost_eur_mwh": 0.0,
                    "metric": "total_pnl",
                },
            }
        ),
        _report(metrics["total_pnl"], call.query_id),
    ]
    outcome = _runtime(agent_db, tmp_path, tiny_model_frame, script).answer("pnl?")
    assert len(outcome.report.claims) == 1
    assert outcome.verifications[0].accepted


def test_mock_script_exhaustion_raises() -> None:
    client = MockLLMClient([])
    try:
        client.complete("s", "u")
    except AgentToolError as exc:
        assert "exhausted" in str(exc)
    else:
        raise AssertionError("expected AgentToolError")
