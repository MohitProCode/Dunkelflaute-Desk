"""Tests for common.config and common.paths."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from common.config import Settings
from common.paths import ensure_dir, project_root

DDESK_VARS = (
    "DDESK_DATA_DIR",
    "DDESK_DUCKDB_PATH",
    "DDESK_LOG_LEVEL",
    "DDESK_ENTSOE_API_KEY",
    "DDESK_AGSI_API_KEY",
    "DDESK_OPEN_METEO_MODEL",
    "DDESK_PRICE_CSV_PATH",
    "DDESK_ALLOW_PROXY_PRICES",
)


@pytest.fixture
def isolated_ddesk_env() -> Iterator[None]:
    """Remove DDESK_* vars for the test, restoring them afterwards.

    Needed because from_env(None) reads the real environment (and .env loading
    writes into it), so tests must not leak variables in either direction.
    """
    snapshot = {var: os.environ.get(var) for var in DDESK_VARS}
    for var in DDESK_VARS:
        os.environ.pop(var, None)
    yield
    for var in DDESK_VARS:
        os.environ.pop(var, None)
    for var, value in snapshot.items():
        if value is not None:
            os.environ[var] = value


def test_project_root_contains_pyproject() -> None:
    assert (project_root() / "pyproject.toml").is_file()


def test_ensure_dir_creates_nested(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b"
    assert ensure_dir(target) == target
    assert target.is_dir()
    assert ensure_dir(target) == target  # idempotent


def test_defaults(tmp_path: Path) -> None:
    settings = Settings.from_env({}, project_root_dir=tmp_path)
    assert settings.data_dir == tmp_path / "data"
    assert settings.duckdb_path == tmp_path / "data" / "desk.duckdb"
    assert settings.log_level == "INFO"
    assert settings.entsoe_api_key is None
    assert settings.agsi_api_key is None
    assert settings.open_meteo_model is None
    assert settings.price_csv_path is None
    assert settings.allow_proxy_prices is False
    assert settings.bronze_dir == tmp_path / "data" / "bronze"
    assert settings.silver_dir == tmp_path / "data" / "silver"
    assert settings.gold_dir == tmp_path / "data" / "gold"
    assert settings.quarantine_dir == tmp_path / "data" / "quarantine"


def test_explicit_values(tmp_path: Path) -> None:
    settings = Settings.from_env(
        {
            "DDESK_DATA_DIR": "custom",
            "DDESK_LOG_LEVEL": "debug",
            "DDESK_ENTSOE_API_KEY": "  secret  ",
        },
        project_root_dir=tmp_path,
    )
    assert settings.data_dir == tmp_path / "custom"
    assert settings.duckdb_path == tmp_path / "custom" / "desk.duckdb"
    assert settings.log_level == "DEBUG"
    assert settings.entsoe_api_key == "secret"


def test_absolute_duckdb_path_is_respected(tmp_path: Path) -> None:
    settings = Settings.from_env(
        {"DDESK_DUCKDB_PATH": str(tmp_path / "elsewhere.duckdb")}, project_root_dir=tmp_path
    )
    assert settings.duckdb_path == tmp_path / "elsewhere.duckdb"


def test_blank_key_is_none(tmp_path: Path) -> None:
    settings = Settings.from_env({"DDESK_ENTSOE_API_KEY": "   "}, project_root_dir=tmp_path)
    assert settings.entsoe_api_key is None


def test_invalid_log_level_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="DDESK_LOG_LEVEL"):
        Settings.from_env({"DDESK_LOG_LEVEL": "TRACE"}, project_root_dir=tmp_path)


def test_loads_dotenv_file(tmp_path: Path, isolated_ddesk_env: None) -> None:
    del isolated_ddesk_env
    (tmp_path / ".env").write_text("DDESK_LOG_LEVEL=warning\nDDESK_ENTSOE_API_KEY=file-key\n")
    settings = Settings.from_env(None, project_root_dir=tmp_path)
    assert settings.log_level == "WARNING"
    assert settings.entsoe_api_key == "file-key"


def test_real_environment_wins_over_dotenv(tmp_path: Path, isolated_ddesk_env: None) -> None:
    del isolated_ddesk_env
    (tmp_path / ".env").write_text("DDESK_LOG_LEVEL=warning\n")
    os.environ["DDESK_LOG_LEVEL"] = "ERROR"
    settings = Settings.from_env(None, project_root_dir=tmp_path)
    assert settings.log_level == "ERROR"


def test_explicit_env_mapping_ignores_dotenv(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("DDESK_LOG_LEVEL=warning\n")
    settings = Settings.from_env({"DDESK_LOG_LEVEL": "ERROR"}, project_root_dir=tmp_path)
    assert settings.log_level == "ERROR"


def test_phase2_settings(tmp_path: Path) -> None:
    settings = Settings.from_env(
        {
            "DDESK_AGSI_API_KEY": "gie-key",
            "DDESK_OPEN_METEO_MODEL": "icon_seamless",
            "DDESK_PRICE_CSV_PATH": "pric es/prices.csv",
            "DDESK_ALLOW_PROXY_PRICES": "yes",
        },
        project_root_dir=tmp_path,
    )
    assert settings.agsi_api_key == "gie-key"
    assert settings.open_meteo_model == "icon_seamless"
    assert settings.price_csv_path == tmp_path / "pric es" / "prices.csv"
    assert settings.allow_proxy_prices is True


def test_allow_proxy_prices_parsing(tmp_path: Path) -> None:
    for raw in ("1", "true", "True", "YES", "on"):
        settings = Settings.from_env({"DDESK_ALLOW_PROXY_PRICES": raw}, project_root_dir=tmp_path)
        assert settings.allow_proxy_prices is True
    for raw in ("0", "false", "no", "off", ""):
        settings = Settings.from_env({"DDESK_ALLOW_PROXY_PRICES": raw}, project_root_dir=tmp_path)
        assert settings.allow_proxy_prices is False
    with pytest.raises(ValueError, match="boolean"):
        Settings.from_env({"DDESK_ALLOW_PROXY_PRICES": "maybe"}, project_root_dir=tmp_path)


def test_absolute_price_csv_path_respected(tmp_path: Path) -> None:
    settings = Settings.from_env(
        {"DDESK_PRICE_CSV_PATH": str(tmp_path / "p.csv")}, project_root_dir=tmp_path
    )
    assert settings.price_csv_path == tmp_path / "p.csv"
