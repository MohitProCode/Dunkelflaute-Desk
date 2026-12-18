"""Model-frame assembly: gold marts -> (X, y) with calibration discipline.

The load-temperature sub-model is fit on an early calibration window that is
then DROPPED from the frame, so no test fold can leak through it. Lagged
features join point-in-time at per-day gate cutoffs
(:func:`models.features.lagged_via_asof`); storage and fuel prices attach as
latest-known values at the gate (:func:`models.features.latest_known_asof`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pandas as pd

from models.features import (
    LoadTempModel,
    calendar_features,
    fit_load_temp_model,
    forecast_surprise,
    gate_cutoffs,
    lagged_via_asof,
    latest_known_asof,
    storage_deviation,
    weather_implied_residual,
)

__all__ = ["DatasetConfig", "ModelFrame", "build_model_frame"]

TARGET = "da_price_eur_mwh"


@dataclass(frozen=True)
class DatasetConfig:
    """Assembly parameters."""

    calibration_days: int = 60
    lag_price_days: int = 1
    lag_week_days: int = 8
    # Residual lags draw on embargoed actuals (knowable delivery-end + 7d) at
    # a D-1 noon gate, so 8 days is never knowable; 9 is the minimum with a
    # ~12h margin (live data proved 8 yields all-NaN, Dec 2026).
    lag_residual_days: int = 9

    def __post_init__(self) -> None:
        if self.calibration_days < 7:
            raise ValueError("calibration_days must be >= 7")
        for label in ("lag_price_days", "lag_week_days", "lag_residual_days"):
            if getattr(self, label) < 0:
                raise ValueError(f"{label} must be >= 0")


@dataclass(frozen=True)
class ModelFrame:
    """Assembled frame (hourly index) plus metadata."""

    frame: pd.DataFrame
    feature_names: list[str]
    target_name: str
    calibration_end: pd.Timestamp


def build_model_frame(
    hourly: pd.DataFrame,
    weather: pd.DataFrame,
    fundamentals: pd.DataFrame,
    config: DatasetConfig | None = None,
) -> ModelFrame:
    """Assemble features/target from gold marts (see module docstring).

    Args:
        hourly: gold_hourly rows (hour_utc, actuals, forecasts, prices, as-of).
        weather: gold_weather_hourly rows (all leads; lead 2 drives the signal).
        fundamentals: gold_fundamentals_daily rows (storage + fuel prices).

    Returns:
        ModelFrame with feature columns, the DA-price target, and meta columns
        (``residual_gw`` actuals for regime attribution -- never a feature).
    """
    cfg = config if config is not None else DatasetConfig()
    _require(
        hourly,
        {
            "hour_utc",
            "load_gw",
            "wind_gw",
            "solar_gw",
            "residual_gw",
            "load_fc_gw",
            "wind_fc_gw",
            "solar_fc_gw",
            "residual_fc_gw",
            TARGET,
            "price_as_of",
            "forecast_as_of",
            "actuals_as_of",
        },
        "hourly",
    )
    _require(weather, {"hour_utc", "location", "variable", "lead_days", "value"}, "weather")
    _require(
        fundamentals,
        {
            "gas_day",
            "de_full_pct",
            "eu_full_pct",
            "ttf_eur_mwh",
            "eua_eur_t",
            "storage_as_of",
            "prices_as_of",
        },
        "fundamentals",
    )
    hours = pd.to_datetime(hourly["hour_utc"], utc=True).sort_values()
    calibration_end = hours.iloc[0] + pd.Timedelta(days=cfg.calibration_days)

    lead2 = weather[weather["lead_days"] == 2].copy()
    lead0 = weather[weather["lead_days"] == 0].copy()
    load_model = _fit_calibration_model(hourly, lead0, hours.iloc[0], calibration_end)
    implied = weather_implied_residual(lead2, load_model)
    official = hourly.set_index(pd.to_datetime(hourly["hour_utc"], utc=True))["residual_fc_gw"]
    surprise = forecast_surprise(implied, official)

    base = hourly.set_index(pd.to_datetime(hourly["hour_utc"], utc=True)).sort_index()
    frame = pd.DataFrame(index=base.index)
    frame["residual_fc_gw"] = base["residual_fc_gw"]
    frame["load_fc_gw"] = base["load_fc_gw"]
    frame["wind_fc_gw"] = base["wind_fc_gw"]
    frame["solar_fc_gw"] = base["solar_fc_gw"]
    frame["implied_residual_gw"] = implied.reindex(frame.index)
    frame["surprise_gw"] = surprise.reindex(frame.index)
    frame = frame.join(_weather_wide(lead2), how="left")

    price_right = pd.DataFrame(
        {
            "valid_time": pd.to_datetime(base.index, utc=True),
            "as_of_time": pd.to_datetime(base["price_as_of"], utc=True),
            "price": pd.to_numeric(base[TARGET], errors="coerce"),
        }
    )
    residual_right = pd.DataFrame(
        {
            "valid_time": pd.to_datetime(base.index, utc=True),
            "as_of_time": pd.to_datetime(base["actuals_as_of"], utc=True),
            "residual": pd.to_numeric(base["residual_gw"], errors="coerce"),
        }
    )
    hour_series = pd.Series(frame.index, index=frame.index)
    frame["lag_price_d1"] = lagged_via_asof(
        hour_series, price_right, cfg.lag_price_days, "price"
    ).to_numpy()
    frame["lag_price_wk"] = lagged_via_asof(
        hour_series, price_right, cfg.lag_week_days, "price"
    ).to_numpy()
    frame["lag_residual_wk"] = lagged_via_asof(
        hour_series, residual_right, cfg.lag_residual_days, "residual"
    ).to_numpy()

    frame = frame.join(calendar_features(hour_series), how="left")
    frame = frame.join(_daily_known(pd.DatetimeIndex(frame.index), fundamentals), how="left")
    frame[TARGET] = pd.to_numeric(base[TARGET], errors="coerce").to_numpy()
    frame["residual_gw"] = pd.to_numeric(base["residual_gw"], errors="coerce").to_numpy()

    feature_names = [c for c in frame.columns if c not in (TARGET, "residual_gw")]
    frame = frame.dropna(subset=[TARGET])
    frame = frame[frame.index >= calibration_end]
    if frame.empty:
        raise ValueError("no rows remain after calibration cutoff")
    return ModelFrame(
        frame=frame,
        feature_names=feature_names,
        target_name=TARGET,
        calibration_end=calibration_end,
    )


def _require(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = columns - set(frame.columns)
    if missing:
        raise KeyError(f"{name} lacks columns: {sorted(missing)}")


def _fit_calibration_model(
    hourly: pd.DataFrame,
    lead0: pd.DataFrame,
    start: pd.Timestamp,
    calibration_end: pd.Timestamp,
) -> LoadTempModel:
    window = hourly[
        (pd.to_datetime(hourly["hour_utc"], utc=True) >= start)
        & (pd.to_datetime(hourly["hour_utc"], utc=True) < calibration_end)
    ]
    temps = lead0[lead0["variable"] == "temperature_2m"].groupby("hour_utc")["value"].mean()
    history = pd.DataFrame(
        {
            "hour_utc": pd.to_datetime(window["hour_utc"], utc=True).to_numpy(),
            "load_gw": pd.to_numeric(window["load_gw"], errors="coerce").to_numpy(),
        }
    )
    history["temp_c"] = history["hour_utc"].map(temps).to_numpy(dtype=float)
    history = history.dropna()
    return fit_load_temp_model(history)


def _weather_wide(lead2: pd.DataFrame) -> pd.DataFrame:
    wide = lead2.pivot_table(
        index="hour_utc", columns=["location", "variable"], values="value", aggfunc="mean"
    )
    pairs = cast(pd.MultiIndex, wide.columns)
    wide.columns = [f"{loc}_{var}_d2" for loc, var in pairs]
    wide.index = pd.to_datetime(wide.index, utc=True)
    return wide


def _daily_known(hours: pd.DatetimeIndex, fundamentals: pd.DataFrame) -> pd.DataFrame:
    enriched = storage_deviation(fundamentals)
    cutoffs = gate_cutoffs(pd.Series(hours, index=hours))
    unique = pd.DataFrame({"cutoff": pd.to_datetime(cutoffs["cutoff"].drop_duplicates(), utc=True)})
    cols = ["de_full_pct", "storage_dev_pct", "ttf_eur_mwh", "eua_eur_t"]
    right = pd.DataFrame(
        {
            "valid_time": pd.to_datetime(enriched["gas_day"], utc=True),
            "as_of_time": pd.to_datetime(enriched["storage_as_of"], utc=True),
            "de_full_pct": pd.to_numeric(enriched["de_full_pct"], errors="coerce"),
            "storage_dev_pct": pd.to_numeric(enriched["storage_dev_pct"], errors="coerce"),
            "ttf_eur_mwh": pd.to_numeric(enriched["ttf_eur_mwh"], errors="coerce"),
            "eua_eur_t": pd.to_numeric(enriched["eua_eur_t"], errors="coerce"),
        }
    )
    # Auction-calendar gaps (weekends, 3x-weekly EUA auctions) carry no close:
    # forward-fill each column in knowability order so every gate sees the
    # latest known value. Pre-first-print NaNs survive as genuinely unknowable.
    right = right.sort_values("as_of_time").reset_index(drop=True)
    right[cols] = right[cols].ffill()
    known = latest_known_asof(unique, right, cols)
    by_cutoff = known.set_index("cutoff")[cols].to_dict("index")
    rows = [by_cutoff.get(cutoff, {}) for cutoff in cutoffs["cutoff"]]
    return pd.DataFrame(rows, index=hours)
