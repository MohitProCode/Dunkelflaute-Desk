"""Tests for models.risk: sizing math and kill switches (hand-computed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.risk import RiskConfig, apply_overlay


def _trades(pnl: list[float], start: str = "2024-01-06T00:00:00Z") -> pd.DataFrame:
    hours = pd.date_range(start, periods=len(pnl), freq="h", tz="UTC")
    return pd.DataFrame(
        {"position": [1.0 if v >= 0 else -1.0 for v in pnl], "pnl": pnl}, index=hours
    )


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="vol_lookback_hours"):
        RiskConfig(vol_lookback_hours=1)
    with pytest.raises(ValueError, match="vol_min_hours"):
        RiskConfig(vol_min_hours=1)
    with pytest.raises(ValueError, match="max_leverage"):
        RiskConfig(max_leverage=-1.0)
    with pytest.raises(ValueError, match="target_vol_annual_eur"):
        RiskConfig(target_vol_annual_eur=0.0)
    with pytest.raises(ValueError, match="daily_loss_limit_eur"):
        RiskConfig(daily_loss_limit_eur=-5.0)


def test_disabled_legs_leave_unit_size() -> None:
    trades = _trades([10.0, -4.0, 6.0])
    cfg = RiskConfig(target_vol_annual_eur=None, daily_loss_limit_eur=None, max_drawdown_eur=None)
    sized = apply_overlay(trades, cfg)
    assert sized["size"].tolist() == [1.0, 1.0, 1.0]
    assert sized["pnl_sized"].tolist() == [10.0, -4.0, 6.0]
    assert apply_overlay(trades.iloc[0:0]).empty


def test_vol_targeting_scales_from_strictly_past_pnl() -> None:
    trades = _trades([10.0, -4.0, 6.0, -2.0, 8.0, -6.0])
    cfg = RiskConfig(
        target_vol_annual_eur=1000.0,
        vol_lookback_hours=4,
        vol_min_hours=2,
        max_leverage=2.0,
        daily_loss_limit_eur=None,
        max_drawdown_eur=None,
    )
    sized = apply_overlay(trades, cfg)
    # Hours 0-1: insufficient history -> size 1. Hour 2 sees [10, -4]:
    # std(ddof=1) = sqrt(98) ~= 9.899, ann ~= 926.6 -> size 1000/926.6.
    assert sized["size"].iloc[0] == 1.0
    assert sized["size"].iloc[1] == 1.0
    assert sized["size"].iloc[2] == pytest.approx(1000.0 / (np.sqrt(98) * np.sqrt(8760)))
    # Hour 4 sees [10, -4, 6, -2] (lookback 4, strictly past).
    window = np.array([10.0, -4.0, 6.0, -2.0])
    expected = 1000.0 / (window.std(ddof=1) * np.sqrt(8760))
    assert sized["size"].iloc[4] == pytest.approx(expected)
    assert (sized["size"] <= 2.0).all()
    assert (sized["size"] >= 0.0).all()


def test_vol_targeting_caps_and_handles_zero_vol() -> None:
    trades = _trades([5.0, 5.0, 5.0])
    cfg = RiskConfig(
        target_vol_annual_eur=1000.0,
        vol_lookback_hours=4,
        vol_min_hours=2,
        max_leverage=2.0,
        daily_loss_limit_eur=None,
        max_drawdown_eur=None,
    )
    sized = apply_overlay(trades, cfg)
    assert sized["size"].tolist() == [1.0, 1.0, 2.0]  # zero vol -> max leverage
    rich = RiskConfig(
        target_vol_annual_eur=1e9,
        vol_lookback_hours=4,
        vol_min_hours=2,
        max_leverage=1.5,
        daily_loss_limit_eur=None,
        max_drawdown_eur=None,
    )
    assert apply_overlay(_trades([10.0, -4.0, 6.0]), rich)["size"].iloc[2] == 1.5


def test_daily_loss_limit_halts_rest_of_day_only() -> None:
    # Day 1 breaches (-6 <= -5); day 2 resumes at full size.
    trades = _trades([3.0, -9.0, 4.0] + [2.0] * 21 + [7.0, -1.0])
    cfg = RiskConfig(target_vol_annual_eur=None, daily_loss_limit_eur=5.0, max_drawdown_eur=None)
    sized = apply_overlay(trades, cfg)
    assert sized["size"].iloc[0:2].tolist() == [1.0, 1.0]
    assert (sized["size"].iloc[2:24] == 0.0).all()
    assert sized["size"].iloc[24:].tolist() == [1.0, 1.0]
    assert sized["pnl_sized"].iloc[2:24].sum() == 0.0


def test_drawdown_brake_is_a_terminal_gate() -> None:
    trades = _trades([5.0, 5.0, -8.0, -8.0, 5.0])
    cfg = RiskConfig(target_vol_annual_eur=None, daily_loss_limit_eur=None, max_drawdown_eur=10.0)
    sized = apply_overlay(trades, cfg)
    # Equity 5, 10, 2, -6: hour 4 opens 16 underwater -> gated, stays flat.
    assert sized["size"].tolist() == [1.0, 1.0, 1.0, 1.0, 0.0]
    assert sized["pnl_sized"].tolist() == [5.0, 5.0, -8.0, -8.0, 0.0]


def test_legs_compose_multiplicatively() -> None:
    trades = _trades([10.0, -4.0, 6.0])
    cfg = RiskConfig(
        target_vol_annual_eur=1000.0,
        vol_lookback_hours=4,
        vol_min_hours=2,
        max_leverage=2.0,
        daily_loss_limit_eur=1.0,
        max_drawdown_eur=None,
    )
    sized = apply_overlay(trades, cfg)
    # Hour 1 ends the day at +6; hour 2 opens above the -1 limit -> vol size kept.
    assert sized["size"].iloc[2] == pytest.approx(1000.0 / (np.sqrt(98) * np.sqrt(8760)))
    assert sized["pnl_sized"].iloc[2] == pytest.approx(sized["size"].iloc[2] * 6.0)
