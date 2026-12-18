"""Tests for common.physics: power-curve anchors and the spark spread."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from common.physics import (
    DE_CAPS_GW,
    clean_spark_spread,
    solar_capacity_factor,
    wind_capacity_factor,
)


def test_wind_curve_anchors() -> None:
    assert wind_capacity_factor(0.0) == 0.0
    assert wind_capacity_factor(2.9) == 0.0
    assert wind_capacity_factor(3.0) == 0.0
    assert wind_capacity_factor(7.5) == pytest.approx(0.125)
    assert wind_capacity_factor(12.0) == 1.0
    assert wind_capacity_factor(20.0) == 1.0
    assert wind_capacity_factor(25.0) == 0.0
    assert wind_capacity_factor(40.0) == 0.0


def test_solar_curve_anchors() -> None:
    assert solar_capacity_factor(-5.0) == 0.0
    assert solar_capacity_factor(0.0) == 0.0
    assert solar_capacity_factor(500.0) == pytest.approx(0.425)
    assert solar_capacity_factor(1000.0) == pytest.approx(0.85)
    assert solar_capacity_factor(1400.0) == pytest.approx(0.85)
    assert solar_capacity_factor(1000.0, performance_ratio=1.0) == pytest.approx(1.0)


def test_caps_positive() -> None:
    assert set(DE_CAPS_GW) == {"wind_onshore", "wind_offshore", "solar"}
    assert all(value > 0 for value in DE_CAPS_GW.values())


def test_clean_spark_spread_formula_and_broadcast() -> None:
    power = pd.Series([100.0, 80.0])
    out = clean_spark_spread(power, 40.0, 70.0)
    assert out.tolist() == pytest.approx([100 - 40 / 0.55 - 0.37 * 70, 80 - 40 / 0.55 - 0.37 * 70])
    series_gas = pd.Series([40.0, 44.0])
    out2 = clean_spark_spread(power, series_gas, 70.0, eta=0.5, emission_factor=0.4)
    assert out2.tolist() == pytest.approx([100 - 80 - 28, 80 - 88 - 28])


def test_clean_spark_spread_rejects_bad_params() -> None:
    power = pd.Series([100.0])
    with pytest.raises(ValueError, match="eta"):
        clean_spark_spread(power, 40.0, 70.0, eta=0.0)
    with pytest.raises(ValueError, match="emission_factor"):
        clean_spark_spread(power, 40.0, 70.0, emission_factor=-1.0)


def test_clean_spark_spread_propagates_nan() -> None:
    power = pd.Series([100.0, np.nan])
    out = clean_spark_spread(power, 40.0, 70.0)
    assert np.isnan(out.iloc[1])
