"""Tests for models.dataset: assembly, calibration discipline, no leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.dataset import DatasetConfig, build_model_frame

LOCS = ("north", "central", "south")
VARS = ("temperature_2m", "wind_speed_100m", "shortwave_radiation")


def _gold_fixture(days: int = 20, seed: int = 5) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2024-01-01", periods=days * 24, freq="h", tz="UTC")
    n = len(hours)
    temp = 5 + 8 * np.sin(2 * np.pi * np.arange(n) / (24 * 30)) + rng.normal(0, 1, n)
    load = 55 + 0.6 * (15 - temp) + rng.normal(0, 1, n)
    wind = np.clip(rng.normal(15, 6, n), 0, 40)
    solar = np.clip(10 * np.sin(2 * np.pi * (hours.hour - 6) / 24), 0, None)
    residual = load - wind - solar
    price = 30 + 1.5 * residual + rng.normal(0, 2, n)
    hourly = pd.DataFrame(
        {
            "hour_utc": hours,
            "load_gw": load,
            "wind_gw": wind,
            "solar_gw": solar,
            "residual_gw": residual,
            "load_fc_gw": load + rng.normal(0, 0.5, n),
            "wind_fc_gw": wind + rng.normal(0, 0.5, n),
            "solar_fc_gw": solar + rng.normal(0, 0.2, n),
            "da_price_eur_mwh": price,
            "price_as_of": hours - pd.Timedelta(hours=20),
            "forecast_as_of": hours - pd.Timedelta(hours=20),
            "actuals_as_of": hours + pd.Timedelta(days=2),
        }
    )
    hourly["residual_fc_gw"] = hourly["load_fc_gw"] - hourly["wind_fc_gw"] - hourly["solar_fc_gw"]
    rows = []
    for hour, t in zip(hours, temp, strict=True):
        for loc in LOCS:
            for var in VARS:
                val = {"temperature_2m": t, "wind_speed_100m": 8.0, "shortwave_radiation": 100.0}[
                    var
                ]
                for lead in (0, 1, 2):
                    rows.append((hour, loc, var, lead, val))
    weather = pd.DataFrame(rows, columns=["hour_utc", "location", "variable", "lead_days", "value"])
    gas_days = pd.date_range("2024-01-01", periods=days, freq="D")
    fundamentals = pd.DataFrame(
        {
            "gas_day": gas_days.date,
            "de_full_pct": np.linspace(90, 70, days),
            "eu_full_pct": np.linspace(88, 72, days),
            "ttf_eur_mwh": 40.0,
            "eua_eur_t": 70.0,
            "storage_as_of": gas_days + pd.Timedelta(hours=18),
            "prices_as_of": gas_days + pd.Timedelta(hours=18),
        }
    )
    return hourly, weather, fundamentals


def test_build_drops_calibration_window() -> None:
    hourly, weather, fundamentals = _gold_fixture()
    data = build_model_frame(hourly, weather, fundamentals, DatasetConfig(calibration_days=10))
    assert data.frame.index.min() >= pd.Timestamp("2024-01-11T00:00:00Z")
    assert data.target_name == "da_price_eur_mwh"
    assert "da_price_eur_mwh" not in data.feature_names
    assert "residual_gw" not in data.feature_names  # actuals are meta, not features
    assert "surprise_gw" in data.feature_names
    assert np.all(np.isfinite(data.frame["surprise_gw"].dropna()))


def test_lag_resolves_to_exact_prior_price() -> None:
    hourly, weather, fundamentals = _gold_fixture()
    data = build_model_frame(hourly, weather, fundamentals, DatasetConfig(calibration_days=10))
    frame = data.frame
    probe = frame.index[30]
    expected = hourly.set_index(pd.to_datetime(hourly["hour_utc"], utc=True))[
        "da_price_eur_mwh"
    ].loc[probe - pd.Timedelta(days=1)]
    assert frame.loc[probe, "lag_price_d1"] == pytest.approx(expected)


def test_early_features_ignore_later_prices() -> None:
    hourly, weather, fundamentals = _gold_fixture()
    early = build_model_frame(
        hourly, weather, fundamentals, DatasetConfig(calibration_days=10)
    ).frame
    tampered = hourly.copy()
    mask = pd.to_datetime(tampered["hour_utc"], utc=True) >= pd.Timestamp("2024-01-16", tz="UTC")
    tampered.loc[mask, "da_price_eur_mwh"] = 9999.0
    rebuilt = build_model_frame(
        tampered, weather, fundamentals, DatasetConfig(calibration_days=10)
    ).frame
    cutoff = pd.Timestamp("2024-01-15", tz="UTC")
    overlap = early.index[early.index < cutoff]
    cols = [c for c in early.columns if c != "da_price_eur_mwh"]
    pd.testing.assert_frame_equal(early.loc[overlap, cols], rebuilt.loc[overlap, cols])


def test_weekly_lag_nan_before_history_exists() -> None:
    hourly, weather, fundamentals = _gold_fixture(days=10)
    data = build_model_frame(hourly, weather, fundamentals, DatasetConfig(calibration_days=7))
    first = data.frame.iloc[0]
    assert np.isnan(first["lag_price_wk"])
    assert np.isnan(first["lag_residual_wk"])


def test_weekly_residual_lag_knowable_under_7d_embargo() -> None:
    # Production-like embargo: actuals knowable at delivery-end + 7d. The
    # 9-day residual lag clears it with margin (8 days never does).
    hourly, weather, fundamentals = _gold_fixture()
    ends = pd.to_datetime(hourly["hour_utc"], utc=True).dt.floor("D") + pd.Timedelta(days=8)
    gapped = hourly.copy()
    gapped["actuals_as_of"] = ends
    data = build_model_frame(gapped, weather, fundamentals, DatasetConfig(calibration_days=10))
    assert data.frame["lag_residual_wk"].notna().all()


def test_fundamentals_forward_fill_auction_gaps() -> None:
    hourly, weather, fundamentals = _gold_fixture()
    gapped = fundamentals.copy()
    gapped.loc[4:6, "ttf_eur_mwh"] = np.nan  # weekend with no closes
    gapped.loc[5, "eua_eur_t"] = np.nan  # non-auction day
    data = build_model_frame(hourly, weather, gapped, DatasetConfig(calibration_days=10))
    assert data.frame[["ttf_eur_mwh", "eua_eur_t"]].notna().all().all()
    # Gates after the gap see the last close (40.0/70.0), not NaN.
    assert (data.frame["ttf_eur_mwh"] == 40.0).all()
    assert (data.frame["eua_eur_t"] == 70.0).all()


def test_build_survives_null_price_gap_days() -> None:
    hourly, weather, fundamentals = _gold_fixture()
    gapped = hourly.copy()
    mask = pd.to_datetime(gapped["hour_utc"], utc=True).dt.date == pd.Timestamp("2024-01-15").date()
    gapped.loc[mask, "da_price_eur_mwh"] = np.nan
    gapped.loc[mask, "price_as_of"] = pd.NaT
    data = build_model_frame(gapped, weather, fundamentals, DatasetConfig(calibration_days=10))
    assert data.frame["da_price_eur_mwh"].notna().all()
    assert len(data.frame) == len(hourly) - 10 * 24 - 24  # calibration + gap day


def test_build_rejects_bad_inputs() -> None:
    hourly, weather, fundamentals = _gold_fixture()
    with pytest.raises(KeyError):
        build_model_frame(hourly.drop(columns=["load_gw"]), weather, fundamentals)
    with pytest.raises(ValueError, match="calibration"):
        build_model_frame(
            hourly.iloc[:24], weather, fundamentals, DatasetConfig(calibration_days=7)
        )
    with pytest.raises(ValueError, match="calibration_days"):
        DatasetConfig(calibration_days=3)
