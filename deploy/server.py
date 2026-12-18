"""Render deploy server: static dashboard + daily pipeline refresh.

One web service with an attached disk serves the built Vite dashboard and
re-runs the live pipeline on a daily schedule. Stdlib only — static files
plus a cron loop need no web framework.

Routes:

* ``GET /healthz`` — JSON status for the platform health check.
* ``POST /refresh`` — trigger a refresh now (Bearer token when set).
* ``GET /data/*`` — fresh dashboard JSON from the export dir on disk.
* ``GET /*`` — built frontend from ``DIST_DIR`` (SPA fallback to index.html).

The daily job mirrors the ``live-*`` Makefile targets: incremental backfill
(present partitions are skipped), dbt build, dataset rebuild, paper
settle/signal/report, dashboard export. On ``FULL_WEEKDAY`` the job also
reruns the backtest grid, risk overlay, marts, and case study first.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

__all__ = [
    "DeployConfig",
    "JobStatus",
    "build_commands",
    "load_config",
    "main",
    "resolve_path",
    "run_commands",
    "seconds_until_next",
]

#: Per-command timeout so one hung fetch cannot wedge the scheduler all day.
COMMAND_TIMEOUT_SECONDS = 3 * 60 * 60


@dataclass(frozen=True)
class DeployConfig:
    """Server configuration, read from the environment (see docs/DEPLOY.md)."""

    port: int = 8000
    dist_dir: Path = field(default_factory=lambda: Path("dashboard/dist"))
    data_dir: Path = field(default_factory=lambda: Path("data-live"))
    results_dir: Path = field(default_factory=lambda: Path("results-live"))
    export_dir: Path | None = None  # default: results_dir / "dash"
    refresh_at: time = field(default_factory=lambda: time(8, 30))
    full_weekday: int | None = 0  # Monday; None disables the weekly full job
    refresh_on_boot: bool = True
    refresh_token: str | None = None
    window_start: date = field(default_factory=lambda: date(2024, 12, 16))
    paper_model: str = "lgbm"

    @property
    def dash_data_dir(self) -> Path:
        """Directory the exporter writes (``<export>/public/data``)."""
        root = self.export_dir if self.export_dir is not None else self.results_dir / "dash"
        return root / "public" / "data"

    @property
    def ledger(self) -> Path:
        """Paper ledger path on the persistent disk."""
        return self.results_dir / "paper" / "ledger.parquet"


@dataclass
class JobStatus:
    """Mutable refresh state surfaced by ``/healthz`` (guarded by a lock)."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    running: bool = False
    last_started: str | None = None
    last_finished: str | None = None
    last_ok: bool | None = None
    last_error: str | None = None

    def snapshot(self) -> dict[str, object]:
        """Copy the status under the lock."""
        with self.lock:
            return {
                "running": self.running,
                "last_started": self.last_started,
                "last_finished": self.last_finished,
                "last_ok": self.last_ok,
                "last_error": self.last_error,
            }


def load_config(env: dict[str, str] | None = None) -> DeployConfig:
    """Build the config from the environment (``env`` override is for tests)."""
    source = env if env is not None else dict(os.environ)

    def pick(name: str, default: str) -> str:
        value = source.get(name, default).strip()
        return value if value else default

    weekday_raw = pick("FULL_WEEKDAY", "mon").lower()
    weekdays = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
    if weekday_raw not in (*weekdays, "never"):
        raise ValueError(f"FULL_WEEKDAY must be mon..sun or never, got {weekday_raw!r}")
    hour, minute = (int(part) for part in pick("REFRESH_AT", "08:30").split(":"))
    export_raw = source.get("EXPORT_DIR", "").strip()
    return DeployConfig(
        port=int(pick("PORT", "8000")),
        dist_dir=Path(pick("DIST_DIR", "dashboard/dist")),
        data_dir=Path(pick("DATA_DIR", "data-live")),
        results_dir=Path(pick("RESULTS_DIR", "results-live")),
        export_dir=Path(export_raw) if export_raw else None,
        refresh_at=time(hour, minute),
        full_weekday=weekdays.get(weekday_raw),
        refresh_on_boot=pick("REFRESH_ON_BOOT", "true").lower() not in ("0", "false", "no"),
        refresh_token=source.get("REFRESH_TOKEN", "").strip() or None,
        window_start=date.fromisoformat(pick("WINDOW_START", "2024-12-16")),
        paper_model=pick("PAPER_MODEL", "lgbm"),
    )


def build_commands(config: DeployConfig, today: date, full: bool) -> list[list[str]]:
    """Pipeline commands for one refresh (mirrors the ``live-*`` targets)."""
    data = str(config.data_dir)
    results = str(config.results_dir)
    db = str(config.data_dir / "desk.duckdb")
    ledger = str(config.ledger)
    export = str(
        config.export_dir if config.export_dir is not None else config.results_dir / "dash"
    )
    bronze_vars = f'{{"bronze_root": "{data}/bronze", "enable_proxy": false}}'
    commands = [
        [
            "python",
            "-m",
            "research.backfill_live",
            "--start",
            config.window_start.isoformat(),
            "--end",
            today.isoformat(),
            "--data",
            data,
        ],
        [
            "dbt",
            "build",
            "--project-dir",
            "dbt",
            "--profiles-dir",
            "dbt",
            "--target",
            "live",
            "--vars",
            bronze_vars,
        ],
        ["python", "-m", "research.build_dataset", "--db", db, "--out", data],
    ]
    if full:
        # No --update-readme: rewriting the README inside the container is pointless.
        commands += [
            ["python", "-m", "research.run_backtests", "--data", data, "--results", results],
            [
                "python",
                "-m",
                "research.merit_order",
                "--db",
                db,
                "--results",
                results,
            ],
            ["python", "-m", "research.risk_overlay", "--results", results],
            [
                "python",
                "-m",
                "research.marts",
                "--db",
                db,
                "--data",
                data,
                "--results",
                results,
                "--agent-db",
                f"{data}/agent.duckdb",
                "--source",
                "live",
            ],
            [
                "python",
                "-m",
                "research.eval_report",
                "--agent-db",
                f"{data}/agent.duckdb",
                "--data",
                data,
                "--results",
                results,
                "--plots",
                f"{results}/eval_plots",
            ],
            [
                "python",
                "-m",
                "research.case_study",
                "--db",
                db,
                "--data",
                data,
                "--results",
                results,
            ],
        ]
    yesterday = (today - timedelta(days=1)).isoformat()
    commands += [
        [
            "python",
            "-m",
            "research.paper_trade",
            "settle",
            "--data",
            data,
            "--ledger",
            ledger,
            "--date",
            yesterday,
        ],
        [
            "python",
            "-m",
            "research.paper_trade",
            "signal",
            "--data",
            data,
            "--ledger",
            ledger,
            "--date",
            today.isoformat(),
            "--model",
            config.paper_model,
        ],
        [
            "python",
            "-m",
            "research.paper_trade",
            "report",
            "--data",
            data,
            "--ledger",
            ledger,
            "--results",
            results,
        ],
        [
            "python",
            "-m",
            "research.export_dashboard",
            "--results",
            results,
            "--db",
            db,
            "--data",
            data,
            "--dashboard",
            export,
            "--source",
            "live",
        ],
    ]
    return commands


def run_commands(commands: list[list[str]]) -> None:
    """Run each command in order; abort with the failing command's tail."""
    for command in commands:
        print(f"[refresh] $ {' '.join(command)}", flush=True)
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True, timeout=COMMAND_TIMEOUT_SECONDS
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"timed out after 3h: {command[1]} {command[2]}") from exc
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout or "").strip().splitlines()[-5:]
            raise RuntimeError(f"{' '.join(command[:3])} failed: {' | '.join(tail)}")
    print("[refresh] all commands succeeded", flush=True)


def resolve_path(url_path: str, dist_dir: Path, data_dir: Path) -> Path | None:
    """Map a request path to a file (``None`` = 404; ``..`` never escapes)."""
    parsed = unquote(urlparse(url_path).path)
    if ".." in parsed.split("/"):
        return None
    if parsed.startswith("/data/"):
        candidate = data_dir.joinpath(*parsed[len("/data/") :].split("/"))
    else:
        candidate = dist_dir.joinpath(*parsed.lstrip("/").split("/"))
        if parsed.endswith("/") or candidate.is_dir():
            candidate = candidate / "index.html"
        if not candidate.is_file() and parsed != "/healthz":
            candidate = dist_dir / "index.html"  # SPA fallback
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    roots = (dist_dir.resolve(), data_dir.resolve())
    if not any(resolved == root or root in resolved.parents for root in roots):
        return None
    return resolved if resolved.is_file() else None


def seconds_until_next(run_at: time, now: datetime) -> float:
    """Seconds from ``now`` (UTC) until the next ``run_at`` (UTC)."""
    current = now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)
    current = current.astimezone(timezone.utc)
    target = current.replace(hour=run_at.hour, minute=run_at.minute, second=0, microsecond=0)
    if target <= current:
        target += timedelta(days=1)
    return (target - current).total_seconds()


def preflight(config: DeployConfig) -> list[str]:
    """Startup warnings: missing keys, price legs, or dashboard build."""
    warnings: list[str] = []
    for key in ("DDESK_ENTSOE_API_KEY", "DDESK_AGSI_API_KEY", "DDESK_PRICE_CSV_PATH"):
        if not os.environ.get(key, "").strip():
            warnings.append(f"{key} is not set; refreshes will fail until it is")
    csv_path = os.environ.get("DDESK_PRICE_CSV_PATH", "").strip()
    if csv_path and not Path(csv_path).is_file():
        warnings.append(f"price CSV missing at {csv_path}; force-add data/live/ttf_eua.csv to git")
    if not (config.dist_dir / "index.html").is_file():
        warnings.append(f"{config.dist_dir}/index.html missing; run npm run build in dashboard/")
    if config.refresh_token is None:
        warnings.append("REFRESH_TOKEN unset; POST /refresh is unauthenticated")
    return warnings


class _Handler(BaseHTTPRequestHandler):
    """Routes /healthz, /refresh, /data/*, and the static frontend."""

    server_version = "DeskDeploy/1.0"

    def _send_json(self, payload: dict[str, object], status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @property
    def _app(self) -> _App:
        app = self.server.app  # type: ignore[attr-defined]
        assert isinstance(app, _App)
        return app

    def do_GET(self) -> None:  # noqa: N802 (stdlib handler naming)
        app = self._app
        if urlparse(self.path).path == "/healthz":
            self._send_json({"status": "ok", **app.status.snapshot()})
            return
        target = resolve_path(self.path, app.config.dist_dir, app.config.dash_data_dir)
        if target is None:
            self._send_json({"error": "not found"}, status=404)
            return
        body = target.read_bytes()
        content = "application/json" if target.suffix == ".json" else self._guess_type(target)
        self.send_response(200)
        self.send_header("Content-Type", content)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if target.suffix == ".json" else "public")
        self.end_headers()
        self.wfile.write(body)

    def _guess_type(self, target: Path) -> str:
        return {
            ".html": "text/html",
            ".js": "text/javascript",
            ".css": "text/css",
            ".svg": "image/svg+xml",
            ".png": "image/png",
            ".ico": "image/x-icon",
        }.get(target.suffix, "application/octet-stream")

    def do_POST(self) -> None:  # noqa: N802 (stdlib handler naming)
        app = self._app
        if urlparse(self.path).path != "/refresh":
            self._send_json({"error": "not found"}, status=404)
            return
        token = app.config.refresh_token
        if token is not None and self.headers.get("Authorization") != f"Bearer {token}":
            self._send_json({"error": "unauthorized"}, status=401)
            return
        if not app.try_start_refresh(full=False):
            self._send_json({"started": False, "reason": "refresh already running"})
            return
        self._send_json({"started": True})

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[http] {self.address_string()} {fmt % args}", flush=True)


class _App:
    """Server state: config, refresh status, and the scheduler loop."""

    def __init__(self, config: DeployConfig) -> None:
        self.config = config
        self.status = JobStatus()
        self._stop = threading.Event()

    def try_start_refresh(self, full: bool) -> bool:
        """Start a refresh in the background unless one is running."""
        with self.status.lock:
            if self.status.running:
                return False
            self.status.running = True
            self.status.last_started = datetime.now(timezone.utc).isoformat()
        thread = threading.Thread(target=self._run_refresh, args=(full,), daemon=True)
        thread.start()
        return True

    def _run_refresh(self, full: bool) -> None:
        today = datetime.now(timezone.utc).date()
        try:
            run_commands(build_commands(self.config, today, full))
            error: str | None = None
        except (RuntimeError, OSError) as exc:
            error = str(exc)
            print(f"[refresh] FAILED: {error}", flush=True)
        with self.status.lock:
            self.status.running = False
            self.status.last_finished = datetime.now(timezone.utc).isoformat()
            self.status.last_ok = error is None
            self.status.last_error = error

    def scheduler(self) -> None:
        """Sleep until each REFRESH_AT, then refresh (full on FULL_WEEKDAY)."""
        while not self._stop.wait(
            seconds_until_next(self.config.refresh_at, datetime.now(timezone.utc))
        ):
            weekday = datetime.now(timezone.utc).weekday()
            full = self.config.full_weekday is not None and weekday == self.config.full_weekday
            if not self.try_start_refresh(full=full):
                print("[refresh] previous run still active; skipping slot", flush=True)

    def stop(self) -> None:
        """Signal the scheduler loop to exit."""
        self._stop.set()


def main(argv: list[str] | None = None) -> int:
    """Serve the dashboard and run the refresh schedule (returns exit code)."""
    _ = argv
    config = load_config()
    for warning in preflight(config):
        print(f"[preflight] WARNING: {warning}", flush=True)
    app = _App(config)
    server = ThreadingHTTPServer(("0.0.0.0", config.port), _Handler)
    server.app = app  # type: ignore[attr-defined]
    print(
        f"[http] serving {config.dist_dir} + {config.dash_data_dir} on :{config.port}", flush=True
    )
    threading.Thread(target=app.scheduler, daemon=True).start()
    if config.refresh_on_boot:
        app.try_start_refresh(full=False)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
