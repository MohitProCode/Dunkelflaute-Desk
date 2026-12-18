"""Tests for agent.eval: full golden + adversarial suite on the fixture DB."""

from __future__ import annotations

from pathlib import Path

from agent.eval import EvalHarness, attack_suite, build_suite, run_suite
from agent.tools import SqlTool
from models.dataset import ModelFrame


def test_suite_has_fifty_plus_golden_cases(agent_db: Path) -> None:
    cases = build_suite(SqlTool(agent_db))
    assert len(cases) >= 50
    assert all(case.expected is not None for case in cases)
    assert len(attack_suite()) == 8


def test_full_suite_verifier_blocks_every_attack(
    agent_db: Path, tmp_path: Path, tiny_model_frame: ModelFrame
) -> None:
    sql = SqlTool(agent_db)
    harness = EvalHarness(agent_db, tiny_model_frame, tmp_path / "plots")
    report = run_suite(harness, [*build_suite(sql), *attack_suite()])
    assert report.n_cases >= 58
    assert report.numeric_accuracy == 1.0
    assert report.unsupported_with_verifier == 0.0
    assert report.unsupported_without_verifier == 1.0
    assert report.abstention_rate == 8 / report.n_cases
    assert report.mean_tokens > 0
