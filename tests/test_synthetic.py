"""Tests for ingestion.synthetic: determinism, provenance, dunkel episode."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from common.config import Settings
from ingestion.bronze import read_bronze_meta
from ingestion.synthetic import SyntheticConfig, generate_all


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env({}, project_root_dir=tmp_path)


def _parquet_bytes(root: Path) -> bytes:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.parquet")):
        digest.update(path.read_bytes())
    return digest.digest()


def test_generate_is_deterministic(tmp_path: Path) -> None:
    cfg = SyntheticConfig(date(2024, 1, 1), date(2024, 1, 7))
    first = tmp_path / "a"
    second = tmp_path / "b"
    generate_all(_settings(first), cfg)
    generate_all(_settings(second), cfg)
    assert _parquet_bytes(first) == _parquet_bytes(second)


def test_sidecars_record_synthetic_provenance(tmp_path: Path) -> None:
    cfg = SyntheticConfig(date(2024, 1, 1), date(2024, 1, 3), seed=7)
    report = generate_all(_settings(tmp_path), cfg)
    assert report.seed == 7
    assert len(report.tables) == 9
    metas = list(tmp_path.rglob("_meta.json"))
    assert metas
    for meta_path in metas:
        meta = read_bronze_meta(meta_path.parent)
        assert meta["request_params"]["generator"] == "synthetic"
        assert meta["request_params"]["seed"] == "7"


def test_dunkel_episode_raises_residual_load(tmp_path: Path) -> None:
    cfg = SyntheticConfig(
        date(2024, 1, 1), date(2024, 1, 31), dunkel_start=date(2024, 1, 15), dunkel_days=7
    )
    generate_all(_settings(tmp_path), cfg)
    bronze = tmp_path / "data" / "bronze" / "entsoe"
    load = pd.read_parquet(bronze / "load_actual")
    gen = pd.read_parquet(bronze / "generation_actual")
    load["valid_time"] = pd.to_datetime(load["valid_time"], utc=True)
    gen["valid_time"] = pd.to_datetime(gen["valid_time"], utc=True)
    hourly_load = load.groupby(load["valid_time"].dt.floor("h"))["value"].mean()
    hourly_gen = gen.groupby(gen["valid_time"].dt.floor("h"))["value"].sum()
    residual = (hourly_load - hourly_gen).dropna()
    dunkel = residual["2024-01-15":"2024-01-21"].mean()
    rest = residual.drop(residual["2024-01-15":"2024-01-21"].index).mean()
    assert dunkel > rest + 5000.0  # native MW; dunkelflaute lifts residual load


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="end must not be before start"):
        SyntheticConfig(date(2024, 2, 1), date(2024, 1, 1))
    with pytest.raises(ValueError, match="dunkel_days"):
        SyntheticConfig(date(2024, 1, 1), date(2024, 1, 2), dunkel_days=0)
