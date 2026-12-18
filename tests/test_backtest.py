"""Tests for models.backtest: splits, hurdle/cost mechanics, metrics, placebo."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.backtest import BacktestConfig, daily_splits, run_backtest
from models.dataset import TARGET, ModelFrame


def test_daily_splits_geometry_and_embargo() -> None:
    days = pd.DatetimeIndex(pd.date_range("2024-01-01", periods=30, freq="D", tz="UTC"))
    splits = daily_splits(days, train_days=10, step_days=5, embargo_days=2)
    assert len(splits) == 3
    for train_start, train_end, test_start, test_end in splits:
        assert (train_end - train_start).days == 9
        assert (test_end - test_start).days == 4
        assert (test_start - train_end).days == 3  # embargo gap
    assert splits[0][2] == pd.Timestamp("2024-01-13", tz="UTC")
    with pytest.raises(ValueError, match="geometry"):
        daily_splits(days, 0, 5, 2)


def _model_frame(days: int = 40) -> ModelFrame:
    hours = pd.date_range("2024-01-01", periods=days * 24, freq="h", tz="UTC")
    n = len(hours)
    magnitude = np.where(np.arange(n) % 2 == 0, 5.0, 3.0)
    edge = np.where(np.arange(n) % 4 < 2, magnitude, -magnitude)
    anchor = np.full(n, 50.0)
    frame = pd.DataFrame(
        {
            # NOTE: x equals the realized move by construction. This is a
            # mechanics fixture, not a leakage claim (see test_dataset leakage
            # tests). It lets the linear model predict perfectly on purpose.
            "x": edge,
            "lag_price_d1": anchor,
            "lag_price_wk": anchor,
            "residual_fc_gw": 40.0,
            "residual_gw": np.arange(n, dtype=float),
            TARGET: anchor + edge,
        },
        index=hours,
    )
    return ModelFrame(
        frame=frame, feature_names=["x"], target_name=TARGET, calibration_end=hours[0]
    )


def _config(**overrides) -> BacktestConfig:
    params: dict = {
        "model": "linear",
        "train_days": 10,
        "step_days": 5,
        "embargo_days": 2,
        "cost_eur_mwh": 1.0,
    }
    params.update(overrides)
    return BacktestConfig(**params)


def test_perfect_signal_accounting() -> None:
    result = run_backtest(_model_frame(), _config())
    m = result.metrics
    assert m["n_traded"] == m["n_hours"]  # |edge| in {3,5} clears hurdle 2
    assert m["hit_rate"] == pytest.approx(1.0)
    assert m["turnover"] == pytest.approx(1.0)
    assert m["max_drawdown"] == pytest.approx(0.0)  # monotone gains
    pnl = result.trades["pnl"].to_numpy()
    assert m["total_pnl"] == pytest.approx(float(pnl.sum()))
    assert m["sharpe"] == pytest.approx(float(pnl.mean() / pnl.std(ddof=1) * np.sqrt(8760)))
    assert (result.trades["position"].abs() == 1.0).all()


def test_flat_hours_with_nan_anchor_earn_zero() -> None:
    # Lags into an upstream gap day are NaN: those hours stay flat with
    # exactly 0.0 PnL (0 * NaN must never poison the totals).
    data = _model_frame()
    frame = data.frame.copy()
    frame.iloc[12 * 24 : 17 * 24, frame.columns.get_loc("lag_price_d1")] = np.nan
    data = ModelFrame(
        frame=frame,
        feature_names=["x"],
        target_name=TARGET,
        calibration_end=data.calibration_end,
    )
    result = run_backtest(data, _config())
    assert not result.trades["pnl"].isna().any()
    gapped = result.trades.iloc[0:120]
    assert (gapped["position"] == 0.0).all()
    assert (gapped["pnl"] == 0.0).all()
    assert np.isfinite(result.metrics["total_pnl"])


def test_hurdle_blocks_small_edges() -> None:
    data = _model_frame()
    frame = data.frame.copy()
    frame["x"] = np.where(np.arange(len(frame)) % 2 == 0, 1.0, -1.0)
    frame[TARGET] = frame["lag_price_d1"] + frame["x"]
    data = ModelFrame(
        frame=frame, feature_names=["x"], target_name=TARGET, calibration_end=data.calibration_end
    )
    result = run_backtest(data, _config())
    assert result.metrics["n_traded"] == 0.0
    assert result.metrics["total_pnl"] == 0.0
    assert result.metrics["turnover"] == 0.0
    assert np.isnan(result.metrics["hit_rate"])


def test_losses_produce_negative_drawdown() -> None:
    # Cost above the edge with a permissive hurdle: every trade loses 1 EUR.
    result = run_backtest(_model_frame(), _config(cost_eur_mwh=6.0, edge_multiple=0.1))
    m = result.metrics
    assert m["total_pnl"] < 0
    assert m["max_drawdown"] == pytest.approx(m["total_pnl"])  # monotone losses
    assert m["hit_rate"] == pytest.approx(0.0)


def test_attribution_and_regimes_reconcile() -> None:
    result = run_backtest(_model_frame(), _config())
    attr = result.attribution
    assert attr["pnl_extreme"] + attr["pnl_rest"] == pytest.approx(result.metrics["total_pnl"])
    assert attr["n_extreme"] == float((result.trades["residual_gw"] >= attr["threshold_gw"]).sum())
    assert result.by_regime["pnl"].sum() == pytest.approx(result.metrics["total_pnl"])
    assert result.by_regime["n_hours"].sum() == len(result.trades)


def test_shuffled_targets_destroy_the_edge() -> None:
    honest = run_backtest(_model_frame(), _config()).metrics["total_pnl"]
    data = _model_frame()
    frame = data.frame.copy()
    rng = np.random.default_rng(4)
    frame[TARGET] = rng.permutation(frame[TARGET].to_numpy())
    shuffled = ModelFrame(
        frame=frame, feature_names=["x"], target_name=TARGET, calibration_end=data.calibration_end
    )
    result = run_backtest(shuffled, _config())
    assert result.metrics["total_pnl"] < honest / 2


def test_coin_flip_placebo_pays_costs_and_finds_no_edge() -> None:
    # Randomized positions must lose ~cost per traded hour: with coin independent
    # of moves, E[coin * move] = 0 and only costs remain. Fixed seed, 3-sigma band.
    # (Shuffling the target alone is NOT a valid placebo with a varying anchor:
    # fading the real anchor toward the mean while settling against shuffled
    # prices is mechanically profitable. See the build report.)
    result = run_backtest(_model_frame(), _config())
    trades = result.trades
    rng = np.random.default_rng(7)
    coin = pd.Series(rng.choice([-1.0, 0.0, 1.0], size=len(trades)), index=trades.index)
    pnl = coin * (trades["actual"] - trades["anchor"]) - coin.abs() * 1.0
    n_traded = float((coin != 0).sum())
    assert n_traded > 0
    assert float(pnl.sum()) < 0
    moves_std = float((trades["actual"] - trades["anchor"]).std())
    assert abs(float(pnl.sum()) + n_traded) < 3 * moves_std * np.sqrt(n_traded)


def test_persistence_baseline_never_trades() -> None:
    result = run_backtest(_model_frame(), _config(model="persistence"))
    assert result.metrics["n_traded"] == 0.0
    assert result.metrics["mae"] > 0


def test_lgbm_smoke() -> None:
    pytest.importorskip("lightgbm")
    result = run_backtest(_model_frame(), _config(model="lgbm"))
    assert result.metrics["n_traded"] > 0


def test_config_validation_and_empty_splits() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        BacktestConfig(model="oracle")
    with pytest.raises(ValueError, match="train_days"):
        BacktestConfig(train_days=3)
    with pytest.raises(ValueError, match="cost_eur_mwh"):
        BacktestConfig(cost_eur_mwh=-1.0)
    tiny = _model_frame(days=5)
    with pytest.raises(ValueError, match="no walk-forward splits"):
        run_backtest(tiny, _config())
