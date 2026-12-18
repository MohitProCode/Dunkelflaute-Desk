"""Run the agent eval suite and write JSON + markdown reports (CLI).

Builds the faithful golden suite (expectations computed live) plus the
adversarial suite, runs every case through the governed runtime, and writes
``results/eval.json`` and ``results/eval.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agent.eval import EvalHarness, attack_suite, build_suite, run_suite
from agent.tools import SqlTool
from research.gold import load_model_frame

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (returns process exit code)."""
    parser = argparse.ArgumentParser(description="Run the agent eval suite.")
    parser.add_argument("--agent-db", default="data/agent.duckdb")
    parser.add_argument("--data", default="data")
    parser.add_argument("--results", default="results")
    parser.add_argument("--plots", default="results/eval_plots")
    args = parser.parse_args(argv)
    sql = SqlTool(Path(args.agent_db))
    data = load_model_frame(Path(args.data))
    harness = EvalHarness(Path(args.agent_db), data, Path(args.plots))
    cases = [*build_suite(sql), *attack_suite()]
    report = run_suite(harness, cases)
    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_cases": report.n_cases,
        "numeric_accuracy": report.numeric_accuracy,
        "unsupported_with_verifier": report.unsupported_with_verifier,
        "unsupported_without_verifier": report.unsupported_without_verifier,
        "abstention_rate": report.abstention_rate,
        "mean_latency_seconds": report.mean_latency_seconds,
        "mean_tokens": report.mean_tokens,
        "per_case": list(report.per_case),
    }
    (results / "eval.json").write_text(json.dumps(payload, indent=2))
    (results / "eval.md").write_text(_render(payload))
    print(_render(payload))
    return 0


def _render(payload: dict[str, Any]) -> str:
    return f"""# Agent eval report

- cases: {payload["n_cases"]}
- numeric accuracy (faithful): {payload["numeric_accuracy"]:.3f}
- unsupported-claim rate with verifier: {payload["unsupported_with_verifier"]:.3f}
- unsupported-claim rate without verifier: {payload["unsupported_without_verifier"]:.3f}
- abstention rate: {payload["abstention_rate"]:.3f}
- mean latency (s): {payload["mean_latency_seconds"]:.3f}
- mean tokens: {payload["mean_tokens"]:.1f}
"""


if __name__ == "__main__":
    raise SystemExit(main())
