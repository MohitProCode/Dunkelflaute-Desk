"""Tests for models.features: calendar/DST, physics mapping, point-in-time lags."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.features import (
    calendar_features,
    fit_load_temp_model,
    fit_merit_order_ols,
    forecast_surprise,
    gate_cutoffs,
    lagged_via_asof,
    latest_known_asof,
    residual_load,
    storage_deviation,
    weather_implied_residual,
)


def test_residual_load_arithmetic() -> None:
    load = pd.Series([50.0, 60.0])
    assert residual_load(load, pd.Series([10.0, 20.0]), pd.Series([5.0, 5.0])).tolist() == [
        35.0,
        35.0,
    ]


def test_forecast_surprise_inner_aligns() -> None:
    implied = pd.Series([60.0, 61.0], index=[1, 2])
    official = pd.Series([58.0, 59.0], index=[2, 3])
    out = forecast_surprise(implied, official)
    assert out.tolist() == [3.0]
    assert out.index.tolist() == [2]


def test_calendar_dst_spring_forward_skips_berlin_hour_2() -> None:
    hours = pd.Series(pd.to_datetime(["2024-03-31T00:30:00Z", "2024-03-31T01:30:00Z"], utc=True))
    cal = calendar_features(hours)
    assert cal["hour"].tolist() == [1, 3]


def test_calendar_dst_fall_back_repeats_berlin_hour_2() -> None:
    hours = pd.Series(pd.to_datetime(["2024-10-27T00:30:00Z", "2024-10-27T01:30:00Z"], utc=True))
    cal = calendar_features(hours)
    assert cal["hour"].tolist() == [2, 2]


def test_calendar_holiday_and_weekend() -> None:
    hours = pd.Series(pd.to_datetime(["2024-12-25T12:00:00Z"], utc=True))
    cal = calendar_features(hours)
    assert cal["is_holiday"].iloc[0] == 1.0
    assert cal["dow"].iloc[0] == 2
    weekend = pd.Series(pd.to_datetime(["2024-01-06T12:00:00Z"], utc=True))
    assert calendar_features(weekend)["is_weekend"].iloc[0] == 1.0


def test_gate_cutoffs_use_berlin_delivery_day() -> None:
    hours = pd.Series(pd.to_datetime(["2024-01-10T00:30:00Z", "2024-01-09T23:30:00Z"], utc=True))
    cuts = gate_cutoffs(hours)
    # Both hours fall on Berlin delivery day 2024-01-10 (CET): gate Jan 9 11:45Z.
    expected = pd.Timestamp("2024-01-09T11:45:00Z")
    assert cuts["cutoff"].tolist() == [expected, expected]


def test_lagged_via_asof_uses_only_pre_gate_revisions() -> None:
    right = pd.DataFrame(
        {
            "valid_time": pd.to_datetime(["2024-01-05T00:00:00Z"] * 2),
            "as_of_time": pd.to_datetime(["2024-01-04T12:00:00Z", "2024-01-06T12:00:00Z"]),
            "value": [100.0, 200.0],
        }
    )
    hours = pd.Series(pd.to_datetime(["2024-01-06T00:00:00Z", "2024-01-12T00:00:00Z"], utc=True))
    # Jan 6 delivery, lag 1 -> valid Jan 5, gate Jan 5 11:45Z: only v100 knowable.
    first = lagged_via_asof(hours.iloc[[0]], right, 1, "value")
    assert first.iloc[0] == 100.0
    # Jan 12 delivery, lag 7 -> valid Jan 5, gate Jan 11: revision v200 knowable.
    second = lagged_via_asof(hours.iloc[[1]], right, 7, "value")
    assert second.iloc[0] == 200.0


def test_lagged_via_asof_nan_when_nothing_knowable() -> None:
    right = pd.DataFrame(
        {
            "valid_time": pd.to_datetime(["2024-01-05T00:00:00Z"]),
            "as_of_time": pd.to_datetime(["2024-01-09T12:00:00Z"]),
            "value": [200.0],
        }
    )
    hours = pd.Series(pd.to_datetime(["2024-01-06T00:00:00Z"], utc=True))
    assert np.isnan(lagged_via_asof(hours, right, 1, "value").iloc[0])


def test_lagged_via_asof_ignores_null_keys() -> None:
    # Null keys are gold's left-join artifact on gap days: no lag source.
    right = pd.DataFrame(
        {
            "valid_time": pd.to_datetime(["2024-01-05T00:00:00Z", "2024-01-05T00:00:00Z"]),
            "as_of_time": pd.to_datetime(["2024-01-04T12:00:00Z", None]),
            "value": [100.0, 999.0],
        }
    )
    hours = pd.Series(pd.to_datetime(["2024-01-06T00:00:00Z"], utc=True))
    assert lagged_via_asof(hours, right, 1, "value").iloc[0] == 100.0
    assert np.isnan(lagged_via_asof(hours, right.iloc[[1]], 1, "value").iloc[0])


def test_latest_known_asof_picks_newest_knowable() -> None:
    cutoffs = pd.DataFrame(
        {"cutoff": pd.to_datetime(["2024-01-05T00:00:00Z", "2024-01-10T00:00:00Z"])}
    )
    right = pd.DataFrame(
        {
            "valid_time": pd.to_datetime(["2024-01-01", "2024-01-07"], utc=True),
            "as_of_time": pd.to_datetime(["2024-01-01T12:00:00Z", "2024-01-07T12:00:00Z"]),
            "level": [80.0, 70.0],
        }
    )
    out = latest_known_asof(cutoffs, right, ["level"])
    assert out["level"].tolist() == [80.0, 70.0]


def _history(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    hours = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    temp = rng.normal(5, 5, n)
    berlin_hour = (hours.tz_convert("Europe/Berlin").hour).to_numpy()
    load = 50 + 0.8 * (15 - temp) + 4 * np.sin(2 * np.pi * berlin_hour / 24)
    return pd.DataFrame({"hour_utc": hours, "temp_c": temp, "load_gw": load})


def test_load_temp_model_recovers_temperature_sign() -> None:
    model = fit_load_temp_model(_history())
    base = pd.DataFrame(
        {
            "temp_c": [0.0, 10.0],
            "temp_sq": [0.0, 100.0],
            "hour_sin": [0.0, 0.0],
            "hour_cos": [1.0, 1.0],
            "is_weekend": [0.0, 0.0],
        }
    )
    preds = model.predict(base)
    assert preds.iloc[0] > preds.iloc[1]  # colder -> more load


def test_load_temp_model_rejects_bad_inputs() -> None:
    with pytest.raises(KeyError):
        fit_load_temp_model(pd.DataFrame({"temp_c": [1.0]}))
    with pytest.raises(ValueError, match="empty"):
        fit_load_temp_model(pd.DataFrame({"temp_c": [], "hour_utc": [], "load_gw": []}))


def _weather_lead2(hours: pd.DatetimeIndex, temp_c: float) -> pd.DataFrame:
    rows = []
    for hour in hours:
        for loc in ("north", "central", "south"):
            rows.append((hour, loc, "temperature_2m", temp_c))
            rows.append((hour, loc, "wind_speed_100m", 8.0))
            rows.append((hour, loc, "shortwave_radiation", 100.0))
    return pd.DataFrame(rows, columns=["hour_utc", "location", "variable", "value"])


def test_weather_implied_residual_colder_means_higher() -> None:
    model = fit_load_temp_model(_history())
    hours = pd.date_range("2024-03-01", periods=3, freq="h", tz="UTC")
    cold = weather_implied_residual(_weather_lead2(hours, -5.0), model)
    mild = weather_implied_residual(_weather_lead2(hours, 15.0), model)
    assert len(cold) == 3
    assert np.all(np.isfinite(cold))
    assert (cold > mild).all()


def test_storage_deviation_trailing_median() -> None:
    days = pd.date_range("2024-01-01", periods=30, freq="D")
    frame = pd.DataFrame({"gas_day": days.date, "de_full_pct": np.arange(30.0)})
    out = storage_deviation(frame, window_days=28)
    assert out["storage_dev_pct"].iloc[-1] == pytest.approx(29.0 - np.median(np.arange(2.0, 30.0)))
    with pytest.raises(ValueError, match="window_days"):
        storage_deviation(frame, window_days=0)


def test_merit_order_ols_recovers_slope() -> None:
    rng = np.random.default_rng(3)
    x = rng.uniform(20, 60, 200)
    frame = pd.DataFrame(
        {"residual_gw": x, "da_price_eur_mwh": 2 + 3 * x + rng.normal(0, 0.5, 200)}
    )
    fit = fit_merit_order_ols(frame)
    assert fit["slope"] == pytest.approx(3.0, abs=0.05)
    assert fit["intercept"] == pytest.approx(2.0, abs=0.5)
    assert fit["rsquared"] > 0.99
    assert fit["slope_se"] > 0
    with pytest.raises(ValueError, match="at least 3"):
        fit_merit_order_ols(frame.iloc[:2])
