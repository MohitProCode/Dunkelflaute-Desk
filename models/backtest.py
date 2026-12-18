"""Walk-forward backtest engine with purge/embargo, costs, and attribution.

Protocol: day-anchored splits (train ``train_days``, step ``step_days``),
``embargo_days`` purged between train end and test start so lagged features
cannot leak across the boundary. The signal trades the predicted day-on-day
move: ``position = sign(pred - lag_price_d1)`` when the predicted edge clears
``2 * cost`` (round-trip), else flat. PnL per traded hour is
``position * (actual - lag_price_d1) - cost``; the trade is cash-settled
against the realized day-ahead price, so ``lag_price_d1`` is both the model's
reference and the counterfactual.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from models.dataset import ModelFrame
from models.train import (
    fit_lgbm_quantile_predict,
    fit_linear_predict,
    mae,
    predict_last_week,
    predict_persistence,
    rmse,
)

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "HOURS_PER_YEAR",
    "daily_splits",
    "run_backtest",
    "trade_metrics",
]

#: Annualization factor for hourly PnL Sharpe ratios.
HOURS_PER_YEAR = 8760

_BASELINES = ("persistence", "last_week")


@dataclass(frozen=True)
class BacktestConfig:
    """Backtest protocol parameters."""

    model: str = "linear"
    train_days: int = 120
    step_days: int = 7
    embargo_days: int = 7
    cost_eur_mwh: float = 1.5
    edge_multiple: float = 1.0

    def __post_init__(self) -> None:
        if self.model not in (*_BASELINES, "linear", "lgbm"):
            raise ValueError(f"unknown model: {self.model}")
        if self.train_days < 7:
            raise ValueError("train_days must be >= 7")
        if self.step_days < 1:
            raise ValueError("step_days must be >= 1")
        if self.embargo_days < 0:
            raise ValueError("embargo_days must be >= 0")
        if self.cost_eur_mwh < 0:
            raise ValueError("cost_eur_mwh must be >= 0")
        if self.edge_multiple <= 0:
            raise ValueError("edge_multiple must be > 0")


@dataclass(frozen=True)
class BacktestResult:
    """Backtest outputs: metrics, per-hour trades, regimes, attribution."""

    metrics: dict[str, float]
    trades: pd.DataFrame
    by_regime: pd.DataFrame
    attribution: dict[str, float] = field(default_factory=dict)


def daily_splits(
    days: pd.DatetimeIndex,
    train_days: int,
    step_days: int,
    embargo_days: int,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Day-anchored (train_start, train_end, test_start, test_end) splits.

    Train windows are ``train_days`` long; test windows ``step_days`` long and
    starting ``embargo_days`` after the train end. ``days`` must be sorted
    unique midnights.
    """
    if train_days < 1 or step_days < 1 or embargo_days < 0:
        raise ValueError("invalid split geometry")
    ordered = pd.DatetimeIndex(sorted(set(days)))
    splits = []
    first_test = train_days + embargo_days
    for start in range(first_test, len(ordered), step_days):
        test = ordered[start : start + step_days]
        if len(test) < step_days:
            break
        train = ordered[start - embargo_days - train_days : start - embargo_days]
        if len(train) < train_days:
            continue
        splits.append((train[0], train[-1], test[0], test[-1]))
    return splits


def run_backtest(data: ModelFrame, config: BacktestConfig | None = None) -> BacktestResult:
    """Run the walk-forward protocol over ``data`` (see module docstring)."""
    cfg = config if config is not None else BacktestConfig()
    frame = data.frame.sort_index()
    stamps = pd.DatetimeIndex(frame.index)
    berlin_days = stamps.floor("D").tz_convert("Europe/Berlin").tz_convert("UTC")
    days = pd.DatetimeIndex(berlin_days.unique())
    splits = daily_splits(days, cfg.train_days, cfg.step_days, cfg.embargo_days)
    if not splits:
        raise ValueError("no walk-forward splits fit the available days")
    frames = []
    for train_start, train_end, test_start, test_end in splits:
        train_mask = (frame.index >= train_start) & (frame.index < train_end + pd.Timedelta(days=1))
        test_mask = (frame.index >= test_start) & (frame.index < test_end + pd.Timedelta(days=1))
        train = frame.loc[train_mask]
        test = frame.loc[test_mask]
        if train.empty or test.empty:
            continue
        preds = _predict(cfg.model, train, test, data.feature_names, data.target_name)
        frames.append(_to_trades(test, preds, data.target_name, cfg))
    if not frames:
        raise ValueError("all walk-forward test folds are empty")
    trades = pd.concat(frames).sort_index()
    metrics = trade_metrics(trades)
    return BacktestResult(
        metrics=metrics,
        trades=trades,
        by_regime=_by_regime(trades),
        attribution=_attribution(trades),
    )


def _predict(
    model: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    target: str,
) -> pd.Series:
    train_x, test_x = train[features], test[features]
    train_y = pd.to_numeric(train[target], errors="coerce")
    if model == "persistence":
        return predict_persistence(test)
    if model == "last_week":
        return predict_last_week(test)
    if model == "linear":
        return fit_linear_predict(train_x, train_y, test_x)
    return fit_lgbm_quantile_predict(train_x, train_y, test_x, 0.5)


def _to_trades(
    test: pd.DataFrame, preds: pd.Series, target: str, cfg: BacktestConfig
) -> pd.DataFrame:
    actual = pd.to_numeric(test[target], errors="coerce")
    anchor = pd.to_numeric(test["lag_price_d1"], errors="coerce")
    edge = preds - anchor
    hurdle = 2.0 * cfg.cost_eur_mwh * cfg.edge_multiple
    position = pd.Series(np.zeros(len(test)), index=test.index)
    tradable = edge.notna() & anchor.notna() & (edge.abs() > hurdle)
    position.loc[tradable] = np.sign(edge.loc[tradable])
    # Flat hours earn exactly zero: 0 * NaN would poison the P&L otherwise
    # (e.g. lags into an upstream gap day), and no trade means no cost.
    pnl = (position * (actual - anchor)).where(tradable, 0.0) - position.abs() * cfg.cost_eur_mwh
    return pd.DataFrame(
        {
            "pred": preds.to_numpy(dtype=float),
            "actual": actual.to_numpy(dtype=float),
            "anchor": anchor.to_numpy(dtype=float),
            "position": position.to_numpy(dtype=float),
            "pnl": pnl.to_numpy(dtype=float),
            "residual_fc_gw": pd.to_numeric(test["residual_fc_gw"], errors="coerce").to_numpy(
                dtype=float
            ),
            "residual_gw": pd.to_numeric(test["residual_gw"], errors="coerce").to_numpy(
                dtype=float
            ),
        },
        index=test.index,
    )


def trade_metrics(trades: pd.DataFrame) -> dict[str, float]:
    """Descriptive metrics over a trades frame (also used for risk-sized PnL)."""
    taken = trades[trades["position"] != 0]
    pnl = taken["pnl"].to_numpy(dtype=float)
    # Equity starts at 0: the running peak must include the pre-trade baseline,
    # otherwise the first period's move is invisible to the drawdown.
    equity = np.concatenate([[0.0], np.cumsum(pnl)]) if len(pnl) else np.array([0.0])
    peak = np.maximum.accumulate(equity)
    drawdown = float((equity - peak).min())
    std = float(np.std(pnl, ddof=1)) if len(pnl) > 1 else 0.0
    mean = float(np.mean(pnl)) if len(pnl) else 0.0
    sharpe = mean / std * np.sqrt(HOURS_PER_YEAR) if std > 0 else 0.0
    return {
        "n_hours": float(len(trades)),
        "n_traded": float(len(taken)),
        "hit_rate": float((taken["pnl"] > 0).mean()) if len(taken) else float("nan"),
        "total_pnl": float(np.sum(pnl)) if len(pnl) else 0.0,
        "sharpe": float(sharpe),
        "max_drawdown": float(drawdown),
        "turnover": float(trades["position"].abs().mean()) if len(trades) else 0.0,
        "mae": mae(trades["actual"], trades["pred"]),
        "rmse": rmse(trades["actual"], trades["pred"]),
    }


def _by_regime(trades: pd.DataFrame) -> pd.DataFrame:
    fc = trades["residual_fc_gw"]
    try:
        bins = pd.qcut(fc, 10, labels=False, duplicates="drop")
        if pd.isna(bins).all():
            raise ValueError("qcut produced no bins (constant input)")
    except ValueError:
        bins = pd.Series(np.zeros(len(trades), dtype=int), index=trades.index)
    rows = []
    for decile, group in trades.assign(decile=bins).groupby("decile", observed=True):
        taken = group[group["position"] != 0]
        rows.append(
            {
                "residual_fc_decile": decile,
                "n_hours": len(group),
                "n_traded": len(taken),
                "pnl": float(group["pnl"].sum()),
                "hit_rate": float((taken["pnl"] > 0).mean()) if len(taken) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _attribution(trades: pd.DataFrame) -> dict[str, float]:
    actual = trades["residual_gw"].dropna()
    if actual.empty:
        return {
            "pnl_extreme": 0.0,
            "pnl_rest": float(trades["pnl"].sum()),
            "n_extreme": 0.0,
            "threshold_gw": float("nan"),
        }
    threshold = float(actual.quantile(0.9))
    extreme = trades["residual_gw"] >= threshold
    return {
        "pnl_extreme": float(trades.loc[extreme, "pnl"].sum()),
        "pnl_rest": float(trades.loc[~extreme, "pnl"].sum()),
        "n_extreme": float(int(extreme.sum())),
        "threshold_gw": threshold,
    }
