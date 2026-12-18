"""Tests for models.train: baselines, linear fit, LightGBM quantiles, metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.train import (
    fit_lgbm_quantile_predict,
    fit_linear_predict,
    mae,
    pinball,
    predict_last_week,
    predict_persistence,
    rmse,
)


def _regression_frame(n: int = 300, seed: int = 9, noise: float = 0.1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    frame = pd.DataFrame({"x1": x1, "x2": x2})
    frame["y"] = 1.0 + 2.0 * x1 - 3.0 * x2 + rng.normal(0, noise, n)
    return frame


def test_baselines_read_lag_columns() -> None:
    frame = pd.DataFrame({"lag_price_d1": [10.0, 11.0], "lag_price_wk": [9.0, 8.0]})
    assert predict_persistence(frame).tolist() == [10.0, 11.0]
    assert predict_last_week(frame).tolist() == [9.0, 8.0]


def test_linear_recovers_signal_with_nan_features() -> None:
    frame = _regression_frame()
    frame.loc[5, "x1"] = np.nan
    train, test = frame.iloc[:250], frame.iloc[250:]
    preds = fit_linear_predict(train[["x1", "x2"]], train["y"], test[["x1", "x2"]])
    assert mae(test["y"], preds) < 0.3
    assert rmse(test["y"], preds) < 0.4


def test_lgbm_quantile_orders_and_covers() -> None:
    pytest.importorskip("lightgbm")
    frame = _regression_frame(n=600, noise=1.0)
    train, test = frame.iloc[:500], frame.iloc[500:]
    preds = {
        alpha: fit_lgbm_quantile_predict(train[["x1", "x2"]], train["y"], test[["x1", "x2"]], alpha)
        for alpha in (0.1, 0.5, 0.9)
    }
    # Independent quantile fits can cross; require crossings to be rare.
    ordered = ((preds[0.1] <= preds[0.5]) & (preds[0.5] <= preds[0.9])).mean()
    assert ordered > 0.95
    coverage = ((test["y"] >= preds[0.1].to_numpy()) & (test["y"] <= preds[0.9].to_numpy())).mean()
    # Tree quantiles under-cover on small samples; require a sane band only.
    assert coverage > 0.5
    assert (preds[0.9] > preds[0.1]).mean() > 0.9
    assert pinball(test["y"], preds[0.5], 0.5) < pinball(test["y"], preds[0.1], 0.5)


def test_lgbm_rejects_bad_alpha() -> None:
    frame = _regression_frame()
    with pytest.raises(ValueError, match="alpha"):
        fit_lgbm_quantile_predict(frame[["x1"]], frame["y"], frame[["x1"]], 1.5)


def test_metrics_handle_nan_and_empty() -> None:
    actual = pd.Series([1.0, 2.0, np.nan])
    predicted = pd.Series([1.5, np.nan, 3.0])
    assert mae(actual, predicted) == pytest.approx(0.5)
    assert rmse(actual, predicted) == pytest.approx(0.5)
    assert pinball(actual, predicted, 0.5) == pytest.approx(0.25)
    empty = pd.Series([], dtype=float)
    assert np.isnan(mae(empty, empty))
    assert np.isnan(rmse(empty, empty))
    assert np.isnan(pinball(empty, empty, 0.5))
    with pytest.raises(ValueError, match="alpha"):
        pinball(actual, predicted, 0.0)
