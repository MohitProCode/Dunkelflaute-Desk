"""Shared weather-to-power physics: capacity factors, capacities, spark spread.

Both the synthetic generator (truth) and the feature layer (desk model) use
these documented curves, so any mismatch between them is explicit rather than
accidental. Capacities are approximate German 2024 values (assumptions recorded
in docs/decisions.md, easy to override at call sites).
"""

from __future__ import annotations

import pandas as pd

__all__ = [
    "DE_CAPS_GW",
    "clean_spark_spread",
    "solar_capacity_factor",
    "wind_capacity_factor",
]

#: Approximate German installed capacities in GW (documented assumptions).
DE_CAPS_GW = {"wind_onshore": 60.0, "wind_offshore": 9.0, "solar": 90.0}

_WIND_CUT_IN = 3.0
_WIND_RATED = 12.0
_WIND_CUT_OUT = 25.0


def wind_capacity_factor(wind_speed_ms: float) -> float:
    """Normalized wind power curve: cubic ramp, rated plateau, cut-out.

    Args:
        wind_speed_ms: Hub-height wind speed in m/s (100m proxy).

    Returns:
        Capacity factor in [0, 1].
    """
    if wind_speed_ms < _WIND_CUT_IN or wind_speed_ms >= _WIND_CUT_OUT:
        return 0.0
    if wind_speed_ms >= _WIND_RATED:
        return 1.0
    span = _WIND_RATED - _WIND_CUT_IN
    return ((wind_speed_ms - _WIND_CUT_IN) / span) ** 3


def solar_capacity_factor(radiation_wm2: float, *, performance_ratio: float = 0.85) -> float:
    """Linear solar curve: irradiance over standard test conditions, derated.

    Args:
        radiation_wm2: Shortwave radiation in W/m2 (clip negatives to 0).
        performance_ratio: System derate (documented default 0.85).

    Returns:
        Capacity factor in [0, performance_ratio].
    """
    if radiation_wm2 <= 0:
        return 0.0
    return min(radiation_wm2 / 1000.0, 1.0) * performance_ratio


def clean_spark_spread(
    power_eur_mwh: pd.Series,
    gas_eur_mwh: float | pd.Series,
    eua_eur_t: float | pd.Series,
    *,
    eta: float = 0.55,
    emission_factor: float = 0.37,
) -> pd.Series:
    """Clean spark spread: power - gas/eta - EF*EUA, in EUR/MWh_e.

    Units: power in EUR/MWh of electricity; gas in EUR/MWh of thermal energy
    (TTF, higher heating value basis -- no HHV/LHV conversion applied, see
    docs/decisions.md); EUA in EUR/tCO2. ``eta`` is the CCGT net electrical
    efficiency (default 0.55) and ``emission_factor`` the tCO2 emitted per
    MWh_e at that efficiency (default 0.37). Gas and carbon legs accept a
    scalar (daily close broadcast over the power index) or a Series.
    """
    if eta <= 0:
        raise ValueError(f"eta must be > 0, got {eta}")
    if emission_factor < 0:
        raise ValueError(f"emission_factor must be >= 0, got {emission_factor}")
    power = pd.Series(pd.to_numeric(power_eur_mwh, errors="coerce"), index=power_eur_mwh.index)
    if isinstance(gas_eur_mwh, pd.Series):
        gas = pd.Series(pd.to_numeric(gas_eur_mwh, errors="coerce"), index=gas_eur_mwh.index)
        gas = gas.reindex(power.index)
    else:
        gas = pd.Series(float(gas_eur_mwh), index=power.index)
    if isinstance(eua_eur_t, pd.Series):
        carbon = pd.Series(pd.to_numeric(eua_eur_t, errors="coerce"), index=eua_eur_t.index)
        carbon = carbon.reindex(power.index)
    else:
        carbon = pd.Series(float(eua_eur_t), index=power.index)
    return pd.Series(
        power.to_numpy(dtype=float)
        - gas.to_numpy(dtype=float) / eta
        - emission_factor * carbon.to_numpy(dtype=float),
        index=power.index,
    )
