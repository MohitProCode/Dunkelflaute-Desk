"""Tests for deploy.server: config, commands, routing, and scheduling (no binds)."""

from __future__ import annotations

import sys
import threading
import time as time_module
from datetime import date, datetime, time, timezone
from pathlib import Path

import pytest

from deploy.server import (
    build_commands,
    load_config,
    preflight,
    resolve_path,
    run_commands,
    seconds_until_next,
)


def _config(**overrides):
    base = {
        "PORT": "8123",
        "DIST_DIR": "dashboard/dist",
        "DATA_DIR": "data-live",
        "RESULTS_DIR": "results-live",
        "REFRESH_AT": "08:30",
        "FULL_WEEKDAY": "mon",
        "REFRESH_ON_BOOT": "true",
        "WINDOW_START": "2024-12-16",
        "PAPER_MODEL": "lgbm",
    }
    base.update(overrides)
    return load_config(base)


def test_load_config_defaults_and_overrides() -> None:
    cfg = load_config({})
    assert cfg.port == 8000
    assert cfg.refresh_at == time(8, 30)
    assert cfg.full_weekday == 0
    assert cfg.refresh_on_boot is True
    assert cfg.refresh_token is None
    assert cfg.dash_data_dir == Path("results-live/dash/public/data")
    assert cfg.ledger == Path("results-live/paper/ledger.parquet")

    cfg = _config(
        PORT="10000",
        REFRESH_AT="11:50",
        FULL_WEEKDAY="never",
        REFRESH_ON_BOOT="false",
        REFRESH_TOKEN="s3cret",
        EXPORT_DIR="/disk/dash",
    )
    assert cfg.port == 10000
    assert cfg.refresh_at == time(11, 50)
    assert cfg.full_weekday is None
    assert cfg.refresh_on_boot is False
    assert cfg.refresh_token == "s3cret"
    assert cfg.dash_data_dir == Path("/disk/dash/public/data")

    with pytest.raises(ValueError, match="FULL_WEEKDAY"):
        _config(FULL_WEEKDAY="funday")


def test_build_commands_mirror_the_live_targets() -> None:
    cfg = _config()
    today = date(2026, 12, 18)
    light = build_commands(cfg, today, full=False)
    assert [cmd[1:3] for cmd in light[:3]] == [
        ["-m", "research.backfill_live"],
        ["build", "--project-dir"],
        ["-m", "research.build_dataset"],
    ]
    assert "--update-readme" not in [part for cmd in light for part in cmd]
    settle, signal, report, export = light[3:]
    assert settle[2:4] == ["research.paper_trade", "settle"] and settle[-1] == "2026-12-17"
    assert signal[2:4] == ["research.paper_trade", "signal"] and signal[-3] == "2026-12-18"
    assert signal[-1] == "lgbm"
    assert report[2:4] == ["research.paper_trade", "report"]
    assert export[1:3] == ["-m", "research.export_dashboard"] and export[-1] == "live"

    full = build_commands(cfg, today, full=True)
    assert len(full) == len(light) + 6
    assert ["-m", "research.run_backtests"] in [cmd[1:3] for cmd in full]
    assert ["-m", "research.risk_overlay"] in [cmd[1:3] for cmd in full]


def test_run_commands_aborts_on_first_failure() -> None:
    run_commands([[sys.executable, "-c", "print('ok')"]])
    with pytest.raises(RuntimeError, match="boom"):
        run_commands([[sys.executable, "-c", "raise SystemExit('boom')"]])


def test_resolve_path_serves_data_static_and_spa_fallback(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<app/>")
    (dist / "assets" / "app.js").write_text("js")
    data = tmp_path / "dash" / "public" / "data"
    data.mkdir(parents=True)
    (data / "metrics.json").write_text("{}")

    assert resolve_path("/data/metrics.json", dist, data) == data / "metrics.json"
    assert resolve_path("/data/missing.json", dist, data) is None
    assert resolve_path("/assets/app.js", dist, data) == dist / "assets" / "app.js"
    assert resolve_path("/trade-lab/lgbm", dist, data) == dist / "index.html"
    assert resolve_path("/", dist, data) == dist / "index.html"
    # Traversal never escapes either root.
    assert resolve_path("/data/../../dist/index.html", dist, data) is None
    assert resolve_path("/..%2Fsecret", dist, data) is None


def test_seconds_until_next() -> None:
    run_at = time(8, 30)
    assert seconds_until_next(run_at, datetime(2026, 12, 18, 7, 0, tzinfo=timezone.utc)) == (
        pytest.approx(90 * 60)
    )
    assert seconds_until_next(run_at, datetime(2026, 12, 18, 9, 0, tzinfo=timezone.utc)) == (
        pytest.approx(23.5 * 60 * 60)
    )
    # Naive datetimes are treated as UTC, matching Render's container clock.
    assert seconds_until_next(run_at, datetime(2026, 12, 18, 7, 0)) == pytest.approx(90 * 60)


def test_preflight_flags_missing_keys_csv_and_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("DDESK_ENTSOE_API_KEY", "DDESK_AGSI_API_KEY", "DDESK_PRICE_CSV_PATH"):
        monkeypatch.delenv(key, raising=False)
    cfg = _config(DIST_DIR=str(tmp_path / "dist"))
    warnings = preflight(cfg)
    assert any("DDESK_ENTSOE_API_KEY" in w for w in warnings)
    assert any("index.html missing" in w for w in warnings)
    assert any("REFRESH_TOKEN" in w for w in warnings)

    csv = tmp_path / "prices.csv"
    csv.write_text("date,commodity,price\n")
    index = tmp_path / "dist" / "index.html"
    index.parent.mkdir(parents=True)
    index.write_text("<app/>")
    monkeypatch.setenv("DDESK_ENTSOE_API_KEY", "x")
    monkeypatch.setenv("DDESK_AGSI_API_KEY", "y")
    monkeypatch.setenv("DDESK_PRICE_CSV_PATH", str(csv))
    assert preflight(_config(DIST_DIR=str(tmp_path / "dist"), REFRESH_TOKEN="t")) == []


def test_try_start_refresh_is_single_flight(monkeypatch: pytest.MonkeyPatch) -> None:
    import deploy.server as server

    started = threading.Event()
    release = threading.Event()

    def fake_run(commands: list[list[str]]) -> None:
        started.set()
        assert release.wait(timeout=10)

    monkeypatch.setattr(server, "run_commands", fake_run)
    app = server._App(_config())
    assert app.try_start_refresh(full=False) is True
    assert started.wait(timeout=10)
    assert app.try_start_refresh(full=False) is False
    release.set()
    for _ in range(100):
        if not app.status.snapshot()["running"]:
            break
        time_module.sleep(0.05)
    assert app.status.snapshot()["last_ok"] is True
