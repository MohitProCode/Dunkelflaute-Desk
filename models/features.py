"""Feature engineering: residual load, weather mapping, surprise, lags, calendar.

All features for delivery hour H use only information knowable at the--gate of
H's delivery day: official day-ahead forecasts (published pre-gate), day-2
weather vintages (strictly pre-gate), lagged series joined with
:func:`common.asof_join.asof_join` at per-day gate cutoffs, and latest-known
storage/prices via backward as-of merges. The load-temperature sub-model is fit
once on an early calibration window that strictly precedes every test fold, so
walk-forward evaluation cannot leak through it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from common.asof_join import asof_join_at
from common.physics import DE_CAPS_GW, solar_capacity_factor, wind_capacity_factor
from common.time_utils import auction_gate_utc

__all__ = [
    "DE_HOLIDAYS",
    "LoadTempModel",
    "calendar_features",
    "fit_load_temp_model",
    "fit_merit_order_ols",
    "forecast_surprise",
    "gate_cutoffs",
    "lagged_via_asof",
    "latest_known_asof",
    "residual_load",
    "storage_deviation",
    "weather_implied_residual",
]

#: Nationwide German public holidays 2024-2026 (regional ones excluded).
DE_HOLIDAYS = frozenset(
    {
        date(2024, 1, 1),
        date(2024, 3, 29),
        date(2024, 4, 1),
        date(2024, 5, 1),
        date(2024, 5, 9),
        date(2024, 5, 20),
        date(2024, 10, 3),
        date(2024, 12, 25),
        date(2024, 12, 26),
        date(2025, 1, 1),
        date(2025, 4, 18),
        date(2025, 4, 21),
        date(2025, 5, 1),
        date(2025, 5, 29),
        date(2025, 6, 9),
        date(2025, 10, 3),
        date(2025, 12, 25),
        date(2025, 12, 26),
        date(2026, 1, 1),
        date(2026, 4, 3),
        date(2026, 4, 6),
        date(2026, 5, 1),
        date(2026, 5, 14),
        date(2026, 5, 25),
        date(2026, 10, 3),
        date(2026, 12, 25),
        date(2026, 12, 26),
    }
)

_LOAD_FEATURES = ("temp_c", "temp_sq", "hour_sin", "hour_cos", "is_weekend")


@dataclass(frozen=True)
class LoadTempModel:
    """Linear load ~ temperature + daily cycle + weekend model."""

    model: LinearRegression

    def predict(self, frame: pd.DataFrame) -> pd.Series:
        """Predict load for rows with temp/hour/weekend columns (see module docs)."""
        missing = [column for column in _LOAD_FEATURES if column not in frame.columns]
        if missing:
            raise KeyError(f"load-temp design lacks columns: {missing}")
        design = frame[[*_LOAD_FEATURES]].to_numpy(dtype=float)
        return pd.Series(self.model.predict(design), index=frame.index)


def fit_load_temp_model(history: pd.DataFrame) -> LoadTempModel:
    """Fit the load-temperature model on actuals (calibration window only).

    Args:
        history: Rows with ``temp_c``, ``hour_utc`` (tz-aware), and ``load_gw``.
    """
    missing = {"temp_c", "hour_utc", "load_gw"} - set(history.columns)
    if missing:
        raise KeyError(f"load-temp history lacks columns: {sorted(missing)}")
    if history.empty:
        raise ValueError("load-temp history is empty")
    calendar = calendar_features(pd.to_datetime(history["hour_utc"], utc=True))
    design = pd.DataFrame(
        {
            "temp_c": pd.to_numeric(history["temp_c"], errors="raise"),
            "temp_sq": pd.to_numeric(history["temp_c"], errors="raise") ** 2,
            "hour_sin": calendar["hour_sin"],
            "hour_cos": calendar["hour_cos"],
            "is_weekend": calendar["is_weekend"],
        }
    )
    target = pd.to_numeric(history["load_gw"], errors="raise")
    model = LinearRegression()
    model.fit(design.to_numpy(dtype=float), target.to_numpy(dtype=float))
    return LoadTempModel(model=model)


def calendar_features(hours: pd.Series) -> pd.DataFrame:
    """Calendar/hour/holiday features for tz-aware UTC hours (Berlin calendar)."""
    stamps = pd.to_datetime(hours, utc=True)
    berlin = stamps.dt.tz_convert("Europe/Berlin")
    hour = berlin.dt.hour.to_numpy(dtype=float)
    dates = [ts.date() for ts in berlin]
    return pd.DataFrame(
        {
            "hour": berlin.dt.hour.to_numpy(dtype=int),
            "dow": berlin.dt.dayofweek.to_numpy(dtype=int),
            "month": berlin.dt.month.to_numpy(dtype=int),
            "is_weekend": (berlin.dt.dayofweek >= 5).to_numpy(dtype=float),
            "is_holiday": pd.Series([d in DE_HOLIDAYS for d in dates]).to_numpy(dtype=float),
            "hour_sin": np.sin(2 * np.pi * hour / 24.0),
            "hour_cos": np.cos(2 * np.pi * hour / 24.0),
        },
        index=hours.index,
    )


def residual_load(load: pd.Series, wind: pd.Series, solar: pd.Series) -> pd.Series:
    """Residual load = load - wind - solar (unit-agnostic; GW in practice)."""
    return pd.Series(
        load.to_numpy(dtype=float) - wind.to_numpy(dtype=float) - solar.to_numpy(dtype=float),
        index=load.index,
    )


def forecast_surprise(implied: pd.Series, official: pd.Series) -> pd.Series:
    """Core signal: weather-implied residual minus official-forecast residual."""
    aligned_implied, aligned_official = implied.align(official, join="inner")
    return pd.Series(
        aligned_implied.to_numpy(dtype=float) - aligned_official.to_numpy(dtype=float),
        index=aligned_implied.index,
    )


def weather_implied_residual(
    weather_lead2: pd.DataFrame,
    load_model: LoadTempModel,
    *,
    caps_gw: dict[str, float] | None = None,
) -> pd.Series:
    """Weather-implied residual load from day-2 vintages (strictly pre-gate).

    Args:
        weather_lead2: Long rows (hour_utc, location, variable, value) at lead 2.
        load_model: Fitted load-temperature model (calibration window).
        caps_gw: Installed capacities (defaults to DE_CAPS_GW).
    """
    missing = {"hour_utc", "location", "variable", "value"} - set(weather_lead2.columns)
    if missing:
        raise KeyError(f"weather frame lacks columns: {sorted(missing)}")
    caps = caps_gw if caps_gw is not None else DE_CAPS_GW
    wide = weather_lead2.pivot_table(
        index="hour_utc", columns=["location", "variable"], values="value", aggfunc="mean"
    )
    # xs() is DataFrame-typed at runtime here (one column per location); the
    # stubs type it as a Series, so cast to keep strict mypy honest.
    temps = cast(pd.DataFrame, wide.xs("temperature_2m", level="variable", axis=1)).mean(axis=1)
    winds = cast(pd.DataFrame, wide.xs("wind_speed_100m", level="variable", axis=1))
    rads = cast(pd.DataFrame, wide.xs("shortwave_radiation", level="variable", axis=1))
    hours = pd.to_datetime(wide.index, utc=True)
    calendar = calendar_features(pd.Series(hours, index=wide.index))
    design = pd.DataFrame(
        {
            "temp_c": temps.to_numpy(dtype=float),
            "temp_sq": temps.to_numpy(dtype=float) ** 2,
            "hour_sin": calendar["hour_sin"].to_numpy(dtype=float),
            "hour_cos": calendar["hour_cos"].to_numpy(dtype=float),
            "is_weekend": calendar["is_weekend"].to_numpy(dtype=float),
        },
        index=wide.index,
    )
    load_pred = load_model.predict(design)
    wind_mean = winds.mean(axis=1).to_numpy(dtype=float)
    wind_cf = pd.Series([wind_capacity_factor(float(v)) for v in wind_mean], index=wide.index)
    north = winds["north"].to_numpy(dtype=float) if "north" in winds.columns else wind_mean
    wind_off_cf = pd.Series([wind_capacity_factor(float(v)) for v in north], index=wide.index)
    rad_mean = rads.mean(axis=1).to_numpy(dtype=float)
    solar_cf = pd.Series([solar_capacity_factor(float(v)) for v in rad_mean], index=wide.index)
    wind_gw = caps["wind_onshore"] * wind_cf + caps["wind_offshore"] * wind_off_cf
    solar_gw = caps["solar"] * solar_cf
    return pd.Series(
        load_pred.to_numpy(dtype=float)
        - wind_gw.to_numpy(dtype=float)
        - solar_gw.to_numpy(dtype=float),
        index=wide.index,
    )


def storage_deviation(fundamentals: pd.DataFrame, *, window_days: int = 28) -> pd.DataFrame:
    """Storage fill plus deviation from a trailing-median seasonal norm.

    A trailing 28-day median stands in for the true multi-year seasonal norm
    (documented approximation until several winters are ingested).
    """
    missing = {"gas_day", "de_full_pct"} - set(fundamentals.columns)
    if missing:
        raise KeyError(f"fundamentals lack columns: {sorted(missing)}")
    if window_days < 1:
        raise ValueError("window_days must be >= 1")
    ordered = fundamentals.sort_values("gas_day").reset_index(drop=True)
    norm = ordered["de_full_pct"].rolling(window_days, min_periods=1).median()
    out = ordered.copy()
    out["storage_norm_pct"] = norm
    out["storage_dev_pct"] = ordered["de_full_pct"] - norm
    return out


def fit_merit_order_ols(hourly: pd.DataFrame) -> dict[str, float]:
    """OLS price ~ residual load with robust SE (research diagnostic).

    Returns slope, intercept, R-squared, and observation count. statsmodels is
    used for heteroskedasticity-robust standard errors; the slope SE is
    returned for the case-study invalidation discussion.
    """
    import statsmodels.api as sm

    missing = {"residual_gw", "da_price_eur_mwh"} - set(hourly.columns)
    if missing:
        raise KeyError(f"hourly frame lacks columns: {sorted(missing)}")
    clean = hourly.dropna(subset=["residual_gw", "da_price_eur_mwh"])
    if len(clean) < 3:
        raise ValueError("need at least 3 complete rows for the merit-order fit")
    design = sm.add_constant(clean["residual_gw"].to_numpy(dtype=float))
    target = clean["da_price_eur_mwh"].to_numpy(dtype=float)
    fit = sm.OLS(target, design).fit(cov_type="HC1")
    params = [float(value) for value in fit.params]
    errors = [float(value) for value in fit.bse]
    return {
        "intercept": params[0],
        "slope": params[1],
        "slope_se": errors[1],
        "rsquared": float(fit.rsquared),
        "nobs": float(fit.nobs),
    }


def gate_cutoffs(hours: pd.Series) -> pd.DataFrame:
    """Per-hour gate cutoffs: each hour maps to its delivery day's auction gate.

    Delivery days follow the Berlin calendar; the gate is 12:45 Berlin time on
    the previous day. Returns ``valid_time`` (= hour) and ``cutoff`` columns.
    """
    stamps = pd.to_datetime(hours, utc=True).astype("datetime64[ns, UTC]")
    berlin_days = [ts.date() for ts in stamps.dt.tz_convert("Europe/Berlin")]
    cutoffs = [auction_gate_utc(day) for day in berlin_days]
    # Positional (.to_numpy) construction: hours may carry any index, and
    # aligning two Series with different indexes here would inject NaNs.
    return pd.DataFrame(
        {
            "valid_time": stamps.to_numpy(),
            "cutoff": pd.to_datetime(pd.Series(cutoffs), utc=True).to_numpy(),
        },
        index=hours.index,
    )


def lagged_via_asof(
    hours: pd.Series,
    right: pd.DataFrame,
    lag_days: int,
    value_column: str,
) -> pd.Series:
    """Lagged values joined point-in-time: value at (hour - lag) knowable at gate.

    Args:
        hours: Delivery hours (tz-aware UTC).
        right: Long facts with ``valid_time``/``as_of_time``/``value_column``.
        lag_days: Whole-day lag (e.g. 1 for D-1, 9 for embargo-safe weekly
            residual lags under a 7-day embargo at a D-1 noon gate).
        value_column: Value column to attach (NaN where unknowable).
    """
    if lag_days < 0:
        raise ValueError("lag_days must be >= 0")
    cuts = gate_cutoffs(hours)
    right = _ns_keys(right, ["valid_time", "as_of_time"])
    # Hours with nothing knowable (null keys from gold's left joins on gap
    # days) contribute no lag source; dependents get NaN, never a leak.
    right = right.dropna(subset=["valid_time", "as_of_time"])
    shifted = pd.DataFrame(
        {
            "valid_time": cuts["valid_time"] - pd.Timedelta(days=lag_days),
            "as_of_time": cuts["cutoff"],
        },
        index=hours.index,
    )
    # asof_join_at takes one cutoff; days share one gate, so grouping by
    # cutoff is exact and avoids one join per hour.
    pieces = []
    for key, group in shifted.groupby("as_of_time", sort=True):
        # Group keys are Timestamps at runtime; the stubs widen them to a union.
        cutoff = pd.Timestamp(cast(Any, key))
        part = asof_join_at(
            group.drop(columns=["as_of_time"]),
            right,
            cutoff,
            select=[value_column],
        )
        pieces.append(part.set_index(group.index))
    combined = pd.concat(pieces).sort_index()
    return pd.Series(combined[value_column].to_numpy(dtype=float), index=hours.index)


def latest_known_asof(
    cutoffs: pd.DataFrame, right: pd.DataFrame, value_columns: list[str]
) -> pd.DataFrame:
    """Latest-known rows: for each cutoff, the newest right row with as_of <= cutoff.

    Args:
        cutoffs: Rows with ``cutoff`` (tz-aware) datetimes.
        right: Facts with ``as_of_time`` plus ``value_columns``.
        value_columns: Columns to attach (plus ``known_valid_time``).
    """
    missing = {"cutoff"} - set(cutoffs.columns)
    if missing:
        raise KeyError("cutoffs lack the 'cutoff' column")
    missing_right = {"valid_time", "as_of_time"}.union(value_columns) - set(right.columns)
    if missing_right:
        raise KeyError(f"right lacks columns: {sorted(missing_right)}")
    left = _ns_keys(cutoffs[["cutoff"]], ["cutoff"]).sort_values("cutoff")
    known = _ns_keys(right, ["as_of_time"]).sort_values("as_of_time")
    merged = pd.merge_asof(
        left, known, left_on="cutoff", right_on="as_of_time", direction="backward"
    )
    merged = merged.rename(columns={"valid_time": "known_valid_time"})
    return merged.set_index(left.index).sort_index()


def _ns_keys(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Cast join-key columns to ns-UTC (DuckDB returns us; mixed units break merges)."""
    out = frame.copy()
    for column in columns:
        out[column] = pd.to_datetime(out[column], utc=True).astype("datetime64[ns, UTC]")
    return out
