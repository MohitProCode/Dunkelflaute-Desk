"""Governed agent tools: whitelisted SQL, plots, and backtests.

``run_sql`` executes read-only SELECT/WITH queries against the agent's
semantic views only -- DDL/DML, multi-statements, non-view tables, row counts
above the limit, and slow queries are all rejected. ``make_plot`` renders a
small closed set of PNG chart types to disk. ``run_backtest`` replays the
walk-forward engine on a fixed snapshot with a bounded config grid. Every call
returns a ``query_id`` that the verifier re-executes deterministically.
"""

from __future__ import annotations

import hashlib
import queue
import re
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from models.backtest import BacktestConfig, run_backtest
from models.dataset import ModelFrame

__all__ = [
    "AgentToolError",
    "BacktestTool",
    "PlotTool",
    "SqlTool",
    "ToolCall",
]

VIEW_PREFIX = "agent_v_"
MAX_ROWS = 500
TIMEOUT_SECONDS = 10.0
PLOT_TYPES = ("line", "bar", "scatter")
STATEMENT_SPLIT = re.compile(r";\s*\S")
WRITE_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|MERGE|DROP|ALTER|CREATE|TRUNCATE|COPY|VACUUM|"
    r"ATTACH|DETACH|INSTALL|LOAD|PRAGMA|CALL|EXECUTE)\b",
    re.IGNORECASE,
)


class AgentToolError(RuntimeError):
    """A tool call was rejected or failed (safe to surface to the agent)."""


@dataclass(frozen=True)
class ToolCall:
    """A recorded tool invocation with a stable query_id for verification."""

    query_id: str
    tool: str
    arguments: dict[str, Any]
    rows: int
    elapsed_seconds: float


def _query_id(tool: str, arguments: dict[str, Any]) -> str:
    payload = f"{tool}:{sorted(arguments.items())}"
    digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
    return f"{tool}_{digest}"


class SqlTool:
    """Read-only SQL over the ``agent_v_*`` semantic marts (tables or views)."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        max_rows: int = MAX_ROWS,
        timeout_seconds: float = TIMEOUT_SECONDS,
    ) -> None:
        self._db_path = str(db_path)
        self._max_rows = max_rows
        self._timeout = timeout_seconds
        self._views = self._discover_views()

    @property
    def views(self) -> tuple[str, ...]:
        """Whitelisted semantic view names."""
        return self._views

    def _discover_views(self) -> tuple[str, ...]:
        with duckdb.connect(self._db_path, read_only=True) as conn:
            rows = conn.execute(
                "SELECT table_name FROM information_schema.tables "
                f"WHERE table_name LIKE '{VIEW_PREFIX}%'"
            ).fetchall()
        return tuple(sorted(name for (name,) in rows))

    def _reject(self, message: str) -> AgentToolError:
        return AgentToolError(f"sql rejected: {message}")

    def run(self, sql: str) -> tuple[pd.DataFrame, ToolCall]:
        """Execute a read-only query; raises AgentToolError on rejection."""
        text = (sql or "").strip().rstrip(";").strip()
        if not text:
            raise self._reject("empty query")
        if STATEMENT_SPLIT.search(text):
            raise self._reject("only a single statement is allowed")
        if WRITE_KEYWORDS.search(text):
            raise self._reject("only SELECT/WITH reads are allowed")
        if not re.match(r"(?is)^\s*(SELECT|WITH)\b", text):
            raise self._reject("query must start with SELECT or WITH")
        lowered = text.lower()
        referenced = re.findall(r"(?i)\bFROM\s+([a-zA-Z_][\w]*)|\bJOIN\s+([a-zA-Z_][\w]*)", text)
        tables = {name for pair in referenced for name in pair if name}
        tables |= {
            name
            for name in re.findall(r"(?i)\b([a-zA-Z_][\w]*)\b", lowered)
            if name.startswith(VIEW_PREFIX)
        }
        cte_names = set(re.findall(r"(?i)\bWITH\s+([a-zA-Z_]\w*)\s+AS\b", text))
        cte_names |= set(re.findall(r"(?i)\),\s*([a-zA-Z_]\w*)\s+AS\b", text))
        unknown = {name for name in tables - cte_names if not name.startswith(VIEW_PREFIX)}
        if unknown:
            raise self._reject(f"tables outside the whitelist: {sorted(unknown)}")
        missing = {name for name in tables - cte_names if name not in self._views}
        if missing:
            raise self._reject(f"unknown semantic views: {sorted(missing)}")
        frame, elapsed = self._execute_guarded(text)
        if len(frame) > self._max_rows:
            raise self._reject(f"row limit exceeded: {len(frame)} > {self._max_rows}")
        call = ToolCall(
            query_id=_query_id("sql", {"sql": text}),
            tool="run_sql",
            arguments={"sql": text},
            rows=len(frame),
            elapsed_seconds=elapsed,
        )
        return frame, call

    def _execute_guarded(self, text: str) -> tuple[pd.DataFrame, float]:
        """Run the query in a daemon worker so ``timeout`` is enforceable.

        DuckDB exposes no statement-timeout setting, so the timeout is a join
        deadline: on expiry the worker is abandoned (it owns its connection
        and finishes harmlessly in the background) and the caller gets an
        error. The query is wrapped in ``LIMIT max_rows + 1`` so a runaway
        result cannot materialize unboundedly before the row check runs.
        """
        results: queue.Queue[tuple[str, Any]] = queue.Queue()
        worker = threading.Thread(target=self._worker, args=(text, results), daemon=True)
        began = time.monotonic()
        worker.start()
        worker.join(timeout=self._timeout)
        if worker.is_alive():
            raise AgentToolError(f"sql timed out after {self._timeout} seconds")
        status, payload = results.get_nowait()
        if status == "error":
            raise AgentToolError(f"sql failed: {payload}")
        return payload, time.monotonic() - began

    def _worker(self, text: str, results: queue.Queue[tuple[str, Any]]) -> None:
        limited = f"SELECT * FROM ({text}) AS _agent_limited LIMIT {self._max_rows + 1}"
        try:
            with duckdb.connect(self._db_path, read_only=True) as conn:
                results.put(("ok", conn.execute(limited).fetch_df()))
        except Exception as exc:  # surface any DuckDB/pandas failure as a rejection
            results.put(("error", exc))


class PlotTool:
    """Closed-set PNG chart renderer (line/bar/scatter)."""

    def __init__(self, output_dir: str | Path) -> None:
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self, frame: pd.DataFrame, plot_type: str, title: str, x: str, y: str
    ) -> tuple[Path, ToolCall]:
        """Render ``frame`` to PNG; returns the path and the tool call record."""
        if plot_type not in PLOT_TYPES:
            raise AgentToolError(f"unknown plot type: {plot_type}")
        for column in (x, y):
            if column not in frame.columns:
                raise AgentToolError(f"plot column missing: {column}")
        if frame.empty:
            raise AgentToolError("cannot plot an empty frame")
        began = time.monotonic()
        figure, axes = plt.subplots(figsize=(8, 4.5))
        try:
            if plot_type == "line":
                axes.plot(frame[x], frame[y])
            elif plot_type == "bar":
                axes.bar(frame[x].astype(str), frame[y])
            else:
                axes.scatter(frame[x], frame[y])
            axes.set_title(title)
            axes.set_xlabel(x)
            axes.set_ylabel(y)
            figure.tight_layout()
            path = self._output_dir / f"{uuid.uuid4().hex}.png"
            figure.savefig(path, dpi=110)
        finally:
            plt.close(figure)
        call = ToolCall(
            query_id=_query_id(
                "plot", {"type": plot_type, "title": title, "x": x, "y": y, "rows": len(frame)}
            ),
            tool="make_plot",
            arguments={"plot_type": plot_type, "title": title, "x": x, "y": y},
            rows=len(frame),
            elapsed_seconds=time.monotonic() - began,
        )
        return path, call


@dataclass(frozen=True)
class BacktestSpec:
    """Bounded backtest config grid the agent may request."""

    model: str
    train_days: int
    cost_eur_mwh: float


class BacktestTool:
    """Walk-forward backtest replay on a fixed dataset snapshot."""

    MODELS = ("persistence", "last_week", "linear", "lgbm")
    TRAIN_DAYS = (60, 120)
    COSTS = (0.0, 1.5, 3.0)

    def __init__(self, data: ModelFrame) -> None:
        self._data = data

    def run(
        self, model: str, train_days: int = 120, cost_eur_mwh: float = 1.5
    ) -> tuple[dict[str, float], ToolCall]:
        """Run the backtest; raises AgentToolError outside the bounded grid."""
        if model not in self.MODELS:
            raise AgentToolError(f"unknown model: {model}")
        if train_days not in self.TRAIN_DAYS:
            raise AgentToolError(f"train_days must be one of {self.TRAIN_DAYS}")
        if cost_eur_mwh not in self.COSTS:
            raise AgentToolError(f"cost_eur_mwh must be one of {self.COSTS}")
        began = time.monotonic()
        try:
            result = run_backtest(
                self._data,
                BacktestConfig(model=model, train_days=train_days, cost_eur_mwh=cost_eur_mwh),
            )
        except ValueError as exc:
            raise AgentToolError(f"backtest failed: {exc}") from exc
        call = ToolCall(
            query_id=_query_id(
                "backtest", {"model": model, "train_days": train_days, "cost": cost_eur_mwh}
            ),
            tool="run_backtest",
            arguments={"model": model, "train_days": train_days, "cost_eur_mwh": cost_eur_mwh},
            rows=len(result.trades),
            elapsed_seconds=time.monotonic() - began,
        )
        return dict(result.metrics), call
