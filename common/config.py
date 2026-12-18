"""Environment-based configuration.

All settings are read from ``DDESK_*`` environment variables so secrets never live
in code. When reading from the real environment, ``Settings.from_env()`` first
loads the repo-root ``.env`` file if present (without overriding variables that
are already set). Pass an explicit ``env`` mapping in tests to avoid touching the
process environment or the filesystem.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from common.paths import project_root

__all__ = ["Settings"]

DEFAULT_DATA_DIR = "data"
DEFAULT_LOG_LEVEL = "INFO"
VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


@dataclass(frozen=True)
class Settings:
    """Resolved project settings.

    Attributes:
        data_dir: Root directory for bronze/silver/gold/quarantine data.
        duckdb_path: Path of the DuckDB warehouse file.
        log_level: One of DEBUG/INFO/WARNING/ERROR/CRITICAL.
        entsoe_api_key: ENTSO-E Transparency API key, or None if unset.
        agsi_api_key: GIE AGSI+ API key, or None if unset.
        open_meteo_model: Open-Meteo ``models`` override, or None for default.
        price_csv_path: Licensed TTF/EUA CSV extract, or None if unset.
        allow_proxy_prices: Explicit opt-in to constant proxy prices.
    """

    data_dir: Path
    duckdb_path: Path
    log_level: str
    entsoe_api_key: str | None
    agsi_api_key: str | None
    open_meteo_model: str | None
    price_csv_path: Path | None
    allow_proxy_prices: bool

    @classmethod
    def from_env(
        cls, env: Mapping[str, str] | None = None, *, project_root_dir: Path | None = None
    ) -> Settings:
        """Build settings from ``DDESK_*`` variables.

        Args:
            env: Variable mapping (defaults to the process environment, after
                loading the repo-root ``.env`` file if present).
            project_root_dir: Base for resolving relative paths (defaults to the
                repository root).

        Raises:
            ValueError: If ``DDESK_LOG_LEVEL`` is not a valid level name.
        """
        root = project_root_dir if project_root_dir is not None else project_root()
        if env is None:
            load_dotenv(root / ".env")
            env = os.environ
        data_dir = _resolve_path(env.get("DDESK_DATA_DIR", DEFAULT_DATA_DIR), root)
        duckdb_raw = (env.get("DDESK_DUCKDB_PATH") or "").strip()
        duckdb_path = _resolve_path(duckdb_raw, root) if duckdb_raw else data_dir / "desk.duckdb"
        log_level = env.get("DDESK_LOG_LEVEL", DEFAULT_LOG_LEVEL).strip().upper()
        if log_level not in VALID_LOG_LEVELS:
            raise ValueError(f"DDESK_LOG_LEVEL must be one of {sorted(VALID_LOG_LEVELS)}")
        api_key = (env.get("DDESK_ENTSOE_API_KEY") or "").strip() or None
        agsi_key = (env.get("DDESK_AGSI_API_KEY") or "").strip() or None
        model = (env.get("DDESK_OPEN_METEO_MODEL") or "").strip() or None
        csv_raw = (env.get("DDESK_PRICE_CSV_PATH") or "").strip()
        csv_path = _resolve_path(csv_raw, root) if csv_raw else None
        return cls(
            data_dir=data_dir,
            duckdb_path=duckdb_path,
            log_level=log_level,
            entsoe_api_key=api_key,
            agsi_api_key=agsi_key,
            open_meteo_model=model,
            price_csv_path=csv_path,
            allow_proxy_prices=_parse_bool(env.get("DDESK_ALLOW_PROXY_PRICES", "false")),
        )

    @property
    def bronze_dir(self) -> Path:
        """Raw immutable layer root."""
        return self.data_dir / "bronze"

    @property
    def silver_dir(self) -> Path:
        """Typed, validated layer root."""
        return self.data_dir / "silver"

    @property
    def gold_dir(self) -> Path:
        """Feature/signal mart root."""
        return self.data_dir / "gold"

    @property
    def quarantine_dir(self) -> Path:
        """Quarantined-row root."""
        return self.data_dir / "quarantine"


def _resolve_path(raw: str, root: Path) -> Path:
    path = Path(raw.strip())
    return path if path.is_absolute() else root / path


_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
_FALSE_WORDS = frozenset({"0", "false", "no", "off", ""})


def _parse_bool(raw: str) -> bool:
    word = raw.strip().lower()
    if word in _TRUE_WORDS:
        return True
    if word in _FALSE_WORDS:
        return False
    raise ValueError(f"cannot parse boolean from {raw!r}")
