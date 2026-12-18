"""Deterministic verifier: re-executes queries, compares within tolerance.

For every claim, the verifier replays the referenced ``query_id`` through the
recorded tool call, extracts the single numeric value from the replayed result,
and accepts the claim when it matches within ``rtol``/``atol``. Anything else
-- unknown query_id, replay failure, or ambiguous multi-value result --
is rejected. Units ride along for display; the replayed value is the check.
No LLM-as-judge anywhere on this path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from agent.tools import AgentToolError, BacktestTool, SqlTool

__all__ = ["Verification", "Verifier", "VerifierConfig"]


@dataclass(frozen=True)
class VerifierConfig:
    """Comparison tolerances and retry budget."""

    rtol: float = 1e-6
    atol: float = 1e-8
    max_retries: int = 2

    def __post_init__(self) -> None:
        if self.rtol < 0 or self.atol < 0:
            raise ValueError("tolerances must be >= 0")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")


@dataclass(frozen=True)
class Verification:
    """Per-claim verdict."""

    query_id: str
    accepted: bool
    expected: float | None
    claimed: float
    reason: str


@dataclass
class Verifier:
    """Replays recorded tool calls and judges claims (see module docstring)."""

    sql: SqlTool
    backtest: BacktestTool
    config: VerifierConfig = field(default_factory=VerifierConfig)

    def __post_init__(self) -> None:
        self._calls: dict[str, tuple[str, dict[str, Any]]] = {}

    def record(self, query_id: str, tool: str, arguments: dict[str, Any]) -> None:
        """Register a tool call the agent made, keyed by query_id."""
        self._calls[query_id] = (tool, dict(arguments))

    def verify_claim(self, query_id: str, claimed: float) -> Verification:
        """Verify one claim value against a fresh replay of its query."""
        if query_id not in self._calls:
            return Verification(query_id, False, None, claimed, "unknown query_id: never recorded")
        tool, arguments = self._calls[query_id]
        try:
            if tool == "run_sql":
                value = self._replay_sql(arguments)
            elif tool == "run_backtest":
                value = self._replay_backtest(arguments)
            else:
                return Verification(
                    query_id, False, None, claimed, f"tool has no numeric replay: {tool}"
                )
        except AgentToolError as exc:
            return Verification(query_id, False, None, claimed, f"replay failed: {exc}")
        tolerance = self.config.atol + self.config.rtol * abs(value)
        if abs(claimed - value) <= tolerance:
            return Verification(query_id, True, value, claimed, "match")
        return Verification(
            query_id,
            False,
            value,
            claimed,
            f"value mismatch: claimed {claimed} vs replayed {value}",
        )

    def verify_report(self, claims: list[dict[str, Any]]) -> list[Verification]:
        """Verify every claim dict (keys: query_id, value)."""
        return [
            self.verify_claim(str(claim["query_id"]), float(claim["value"])) for claim in claims
        ]

    def _replay_sql(self, arguments: dict[str, Any]) -> float:
        frame, _ = self.sql.run(str(arguments["sql"]))
        return _single_value(frame)

    def _replay_backtest(self, arguments: dict[str, Any]) -> float:
        metrics, _ = self.backtest.run(
            str(arguments["model"]),
            int(arguments.get("train_days", 120)),
            float(arguments.get("cost_eur_mwh", 1.5)),
        )
        metric = str(arguments.get("metric", "total_pnl"))
        if metric not in metrics:
            raise AgentToolError(f"unknown backtest metric: {metric}")
        return float(metrics[metric])


def _single_value(frame: pd.DataFrame) -> float:
    if frame.shape != (1, 1):
        raise AgentToolError(f"claim queries must return exactly one cell, got shape {frame.shape}")
    value: Any = frame.iat[0, 0]
    if value is None or (isinstance(value, float) and value != value):
        raise AgentToolError("claim query returned NULL")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise AgentToolError(f"claim query returned non-numeric {value!r}") from exc
