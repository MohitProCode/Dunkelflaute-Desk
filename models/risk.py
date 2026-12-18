"""Position sizing and kill switches applied to backtest trades.

Three causal overlays turn the unit-size backtest into a risk-managed book:

* **Volatility targeting**: each hour's size is
  ``target_vol_annual / trailing_vol_annual`` from strictly-past unsized
  PnL, clipped to ``[0, max_leverage]``. Hours with fewer than
  ``vol_min_hours`` of history keep size 1.
* **Daily loss limit**: once the current UTC day's sized PnL reaches
  ``-daily_loss_limit_eur``, the rest of the day trades size 0. The
  breaching hour keeps its size; the halt starts the next hour.
* **Drawdown brake**: once running drawdown from the sized-equity peak
  reaches ``max_drawdown_eur``, the book goes flat for the rest of the
  sample (terminal gate, like a fund kill-switch — frozen equity can never
  recover, so the halt is sticky by construction).

All three compose multiplicatively and are evaluated from state known
before the hour, so the overlay is exactly portable to the dashboard's
TypeScript twin (``dashboard/src/lab.ts`` ``applyRisk``). Costs scale with
size: ``pnl_sized = size * pnl_unsized`` holds because the unsized leg
already nets ``|position| * cost``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from models.backtest import HOURS_PER_YEAR

__all__ = ["RiskConfig", "apply_overlay"]

#: Hours of trailing history for the vol estimate (30 days).
VOL_LOOKBACK_HOURS = 720


@dataclass(frozen=True)
class RiskConfig:
    """Overlay parameters (``None`` disables that leg)."""

    target_vol_annual_eur: float | None = 3000.0
    vol_lookback_hours: int = VOL_LOOKBACK_HOURS
    vol_min_hours: int = 24
    max_leverage: float = 2.0
    daily_loss_limit_eur: float | None = 1500.0
    max_drawdown_eur: float | None = 3000.0

    def __post_init__(self) -> None:
        if self.vol_lookback_hours < 2:
            raise ValueError("vol_lookback_hours must be >= 2")
        if not 2 <= self.vol_min_hours <= self.vol_lookback_hours:
            raise ValueError("vol_min_hours must be in [2, vol_lookback_hours]")
        if self.max_leverage < 0:
            raise ValueError("max_leverage must be >= 0")
        for label in (
            "target_vol_annual_eur",
            "daily_loss_limit_eur",
            "max_drawdown_eur",
        ):
            value = getattr(self, label)
            if value is not None and value <= 0:
                raise ValueError(f"{label} must be > 0")


def apply_overlay(trades: pd.DataFrame, config: RiskConfig | None = None) -> pd.DataFrame:
    """Size ``trades`` (``position``/``pnl`` columns, UTC hourly index).

    Returns a copy with ``size`` (0..max_leverage multiplier),
    ``position_sized``, and ``pnl_sized`` columns. Empty input returns empty.
    """
    cfg = config if config is not None else RiskConfig()
    sized = trades.copy()
    if sized.empty:
        sized["size"] = pd.Series(dtype=float)
        sized["position_sized"] = pd.Series(dtype=float)
        sized["pnl_sized"] = pd.Series(dtype=float)
        return sized
    pnl = pd.to_numeric(sized["pnl"], errors="coerce").to_numpy(dtype=float)
    pos = pd.to_numeric(sized["position"], errors="coerce").to_numpy(dtype=float)
    stamps = pd.to_datetime(sized.index, utc=True)
    vol_mult = _vol_multipliers(pnl, cfg)
    size = np.ones(len(sized))
    pnl_sized = np.zeros(len(sized))
    equity = 0.0
    peak = 0.0
    day_pnl = 0.0
    day: object = None
    for i in range(len(sized)):
        key = stamps[i].date()
        if key != day:
            day = key
            day_pnl = 0.0
        halted = cfg.max_drawdown_eur is not None and peak - equity >= cfg.max_drawdown_eur
        day_halted = cfg.daily_loss_limit_eur is not None and day_pnl <= -cfg.daily_loss_limit_eur
        size[i] = 0.0 if (halted or day_halted) else vol_mult[i]
        pnl_sized[i] = size[i] * pnl[i]
        equity += pnl_sized[i]
        day_pnl += pnl_sized[i]
        peak = max(peak, equity)
    sized["size"] = size
    sized["position_sized"] = pos * size
    sized["pnl_sized"] = pnl_sized
    return sized


def _vol_multipliers(pnl: NDArray[np.float64], cfg: RiskConfig) -> NDArray[np.float64]:
    """Trailing-vol size per hour from strictly-past unsized PnL."""
    mult = np.ones(len(pnl))
    if cfg.target_vol_annual_eur is None:
        return mult
    for i in range(len(pnl)):
        window = pnl[max(0, i - cfg.vol_lookback_hours) : i]
        window = window[~np.isnan(window)]
        if len(window) < cfg.vol_min_hours:
            continue
        std = float(np.std(window, ddof=1))
        if std <= 0:
            mult[i] = cfg.max_leverage
            continue
        ann = std * np.sqrt(HOURS_PER_YEAR)
        mult[i] = min(cfg.max_leverage, cfg.target_vol_annual_eur / ann)
    return mult
