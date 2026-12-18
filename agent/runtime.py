"""Agent runtime: tool-calling loop, bounded retry, and abstention.

Protocol: the LLM first emits tool calls (JSON), the runtime executes them
through the governed tools and records every call in the verifier, the LLM
then writes a ``Report`` citing ``query_id``s, and the verifier replays each
claim. Rejected claims trigger one feedback round per retry budget; when
retries are exhausted the runtime drops rejected claims and marks the report
``abstained`` if any claim failed. LLM access is behind ``LLMProvider`` so
tests and evals run offline against scripted mocks.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError

from agent.schemas import Report
from agent.tools import AgentToolError, BacktestTool, PlotTool, SqlTool
from agent.verifier import Verification, Verifier

__all__ = [
    "AgentRuntime",
    "LLMProvider",
    "LLMUsage",
    "MockLLMClient",
    "RunOutcome",
    "ToolPlan",
    "ToolRequest",
]


class ToolRequest(BaseModel):
    """One requested tool call."""

    tool: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolPlan(BaseModel):
    """Turn-1 LLM output: the tool calls to execute."""

    tool_calls: list[ToolRequest] = Field(default_factory=list)


class LLMUsage(BaseModel):
    """Token/latency accounting for one completion (mock counts are word-based)."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_seconds: float = 0.0


class LLMProvider(Protocol):
    """Provider-agnostic chat completion returning JSON text plus usage."""

    def complete(self, system: str, user: str) -> tuple[str, LLMUsage]:
        """Return (response_text, usage) for the given prompts."""
        ...  # pragma: no cover - interface only


@dataclass
class MockLLMClient:
    """Scripted offline stand-in: pops one JSON response per completion."""

    script: list[str]
    prompts: list[dict[str, str]] = field(default_factory=list)

    def complete(self, system: str, user: str) -> tuple[str, LLMUsage]:
        """Return the next scripted response (raises when the script is empty)."""
        began = time.monotonic()
        self.prompts.append({"system": system, "user": user})
        if not self.script:
            raise AgentToolError("mock LLM script exhausted")
        text = self.script.pop(0)
        usage = LLMUsage(
            prompt_tokens=len(system.split()) + len(user.split()),
            completion_tokens=len(text.split()),
            latency_seconds=time.monotonic() - began,
        )
        return text, usage


@dataclass(frozen=True)
class RunOutcome:
    """Full result of answering one question."""

    report: Report
    verifications: tuple[Verification, ...]
    usage: LLMUsage
    retries_used: int


@dataclass
class AgentRuntime:
    """Executes the governed loop (see module docstring)."""

    sql: SqlTool
    plots: PlotTool
    backtest: BacktestTool
    verifier: Verifier
    llm: LLMProvider
    max_retries: int = 2

    def answer(self, question: str) -> RunOutcome:
        """Answer ``question`` end to end, verifying every numeric claim."""
        usage = LLMUsage()
        plan_text, step = self.llm.complete(_PLAN_SYSTEM, self._plan_prompt(question))
        usage = _combine(usage, step)
        observations = self._execute_plan(_parse_plan(plan_text))
        report = self._draft_report(question, observations, usage, feedback=None)
        usage = _combine(usage, report[2])
        draft, verifications, _ = report
        retries_used = 0
        while any(not item.accepted for item in verifications) and retries_used < self.max_retries:
            retries_used += 1
            feedback = _rejection_feedback(verifications)
            redraft, redone, step = self._draft_report(
                question, observations, usage, feedback=feedback
            )
            usage = _combine(usage, step)
            draft, verifications = redraft, redone
        return RunOutcome(
            report=_finalize(draft, verifications),
            verifications=tuple(verifications),
            usage=usage,
            retries_used=retries_used,
        )

    def _plan_prompt(self, question: str) -> str:
        views = ", ".join(self.sql.views)
        return (
            f"Question: {question}\nViews: {views}\n"
            "Emit a ToolPlan: run_sql needs {sql}, run_backtest needs "
            "{model, train_days, cost_eur_mwh, metric}, make_plot needs "
            "{plot_type, title, x, y, query_id}."
        )

    def _execute_plan(self, plan: ToolPlan) -> list[dict[str, Any]]:
        observations: list[dict[str, Any]] = []
        frames: dict[str, object] = {}
        for request in plan.tool_calls:
            try:
                if request.tool == "run_sql":
                    frame, call = self.sql.run(str(request.arguments["sql"]))
                    self.verifier.record(call.query_id, "run_sql", call.arguments)
                    frames[call.query_id] = frame
                    observations.append(
                        {
                            "query_id": call.query_id,
                            "rows": call.rows,
                            "preview": frame.head(5).to_dict("records"),
                        }
                    )
                elif request.tool == "run_backtest":
                    metrics, call = self.backtest.run(
                        str(request.arguments["model"]),
                        int(request.arguments.get("train_days", 120)),
                        float(request.arguments.get("cost_eur_mwh", 1.5)),
                    )
                    recorded = {
                        **call.arguments,
                        "metric": str(request.arguments.get("metric", "total_pnl")),
                    }
                    self.verifier.record(call.query_id, "run_backtest", recorded)
                    observations.append(
                        {"query_id": call.query_id, "rows": call.rows, "metrics": metrics}
                    )
                elif request.tool == "make_plot":
                    query_id = str(request.arguments["query_id"])
                    if query_id not in frames:
                        raise AgentToolError(f"plot references unknown query_id: {query_id}")
                    path, call = self.plots.run(
                        frames[query_id],  # type: ignore[arg-type]
                        str(request.arguments["plot_type"]),
                        str(request.arguments.get("title", "")),
                        str(request.arguments["x"]),
                        str(request.arguments["y"]),
                    )
                    self.verifier.record(call.query_id, "make_plot", call.arguments)
                    observations.append({"query_id": call.query_id, "path": str(path)})
                else:
                    observations.append(
                        {"tool": request.tool, "error": f"unknown tool: {request.tool}"}
                    )
            except (AgentToolError, KeyError) as exc:
                observations.append({"tool": request.tool, "error": str(exc)})
        return observations

    def _draft_report(
        self,
        question: str,
        observations: list[dict[str, Any]],
        _usage: LLMUsage,
        feedback: str | None,
    ) -> tuple[Report, list[Verification], LLMUsage]:
        user = f"Question: {question}\nObservations: {json.dumps(observations)}\n"
        if feedback:
            user += f"Rejected claims (fix or drop them): {feedback}\n"
        user += "Emit a Report: summary plus claims [{statement, value, unit, query_id}]."
        text, step = self.llm.complete(_REPORT_SYSTEM, user)
        try:
            draft = Report.model_validate_json(text)
        except ValidationError:
            draft = Report(summary="unparseable model output", claims=[], abstained=True)
            return draft, [], step
        verifications = self.verifier.verify_report(
            [{"query_id": c.query_id, "value": c.value} for c in draft.claims]
        )
        return draft, verifications, step


def _parse_plan(text: str) -> ToolPlan:
    try:
        return ToolPlan.model_validate_json(text)
    except ValidationError:
        return ToolPlan(tool_calls=[])


def _rejection_feedback(verifications: list[Verification]) -> str:
    notes = [f"{item.query_id}: {item.reason}" for item in verifications if not item.accepted]
    return "; ".join(notes)


def _finalize(draft: Report, verifications: list[Verification]) -> Report:
    accepted = {item.query_id for item in verifications if item.accepted}
    kept = [claim for claim in draft.claims if claim.query_id in accepted]
    abstained = draft.abstained or len(kept) != len(draft.claims)
    return Report(summary=draft.summary, claims=kept, abstained=abstained)


def _combine(first: LLMUsage, second: LLMUsage) -> LLMUsage:
    return LLMUsage(
        prompt_tokens=first.prompt_tokens + second.prompt_tokens,
        completion_tokens=first.completion_tokens + second.completion_tokens,
        latency_seconds=first.latency_seconds + second.latency_seconds,
    )


_PLAN_SYSTEM = (
    "You are a read-only energy data analyst. Emit only tool calls as JSON. "
    "Never invent values; every number in the final report must cite a query_id."
)
_REPORT_SYSTEM = (
    "You are a read-only energy data analyst. Emit only a Report as JSON. "
    "Every numeric claim needs value, unit, and the query_id that produced it."
)
