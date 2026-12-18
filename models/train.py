"""Forecast models: persistence/last-week baselines, linear, LightGBM quantiles.

Every function takes explicit train/test frames (split ownership stays in the
backtest engine), imputes missing lag features with the training median, and
returns plain ``pd.Series`` predictions indexed like the test frame. LightGBM
is imported lazily so environments without it can still run the baselines.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

__all__ = [
    "fit_linear_predict",
    "fit_lgbm_quantile_predict",
    "mae",
    "pinball",
    "predict_last_week",
    "predict_persistence",
    "rmse",
]

LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
    "random_state": 7,
    "deterministic": True,
    "verbose": -1,
}


def predict_persistence(frame: pd.DataFrame) -> pd.Series:
    """Baseline (a): yesterday's same-hour price (``lag_price_d1``)."""
    return pd.Series(pd.to_numeric(frame["lag_price_d1"], errors="coerce"), index=frame.index)


def predict_last_week(frame: pd.DataFrame) -> pd.Series:
    """Baseline (b): same-hour price 8 days ago (embargo-safe weekly lag)."""
    return pd.Series(pd.to_numeric(frame["lag_price_wk"], errors="coerce"), index=frame.index)


def fit_linear_predict(
    train_x: pd.DataFrame, train_y: pd.Series, test_x: pd.DataFrame
) -> pd.Series:
    """Median-imputed OLS linear regression, fit on train, predicted on test."""
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("ols", LinearRegression())])
    pipe.fit(train_x.to_numpy(dtype=float), train_y.to_numpy(dtype=float))
    preds = pipe.predict(test_x.to_numpy(dtype=float))
    return pd.Series(preds, index=test_x.index)


def fit_lgbm_quantile_predict(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    test_x: pd.DataFrame,
    alpha: float,
) -> pd.Series:
    """LightGBM quantile regression for one ``alpha`` (lazy lightgbm import).

    Args:
        train_x: Training features (may contain NaN; LightGBM handles natively).
        train_y: Training targets.
        test_x: Test features.
        alpha: Quantile in (0, 1) -- 0.1/0.5/0.9 for P10/P50/P90.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    try:
        import lightgbm as lgb
    except ImportError as exc:  # pragma: no cover - exercised only without lgb
        raise ImportError("lightgbm is required for quantile models; install the ml extra") from exc
    train = lgb.Dataset(train_x, label=train_y.to_numpy(dtype=float))
    params = {**LGBM_PARAMS, "objective": "quantile", "alpha": alpha}
    booster = lgb.train(params, train)
    preds = booster.predict(test_x)
    return pd.Series(np.asarray(preds, dtype=float), index=test_x.index)


def mae(actual: pd.Series, predicted: pd.Series) -> float:
    """Mean absolute error over pairwise-complete rows."""
    paired = pd.DataFrame({"a": actual, "p": predicted}).dropna()
    if paired.empty:
        return float("nan")
    return float((paired["a"] - paired["p"]).abs().mean())


def rmse(actual: pd.Series, predicted: pd.Series) -> float:
    """Root mean squared error over pairwise-complete rows."""
    paired = pd.DataFrame({"a": actual, "p": predicted}).dropna()
    if paired.empty:
        return float("nan")
    return float(np.sqrt(((paired["a"] - paired["p"]) ** 2).mean()))


def pinball(actual: pd.Series, predicted: pd.Series, alpha: float) -> float:
    """Pinball (quantile) loss at ``alpha`` over pairwise-complete rows."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    paired = pd.DataFrame({"a": actual, "p": predicted}).dropna()
    if paired.empty:
        return float("nan")
    errors = paired["a"] - paired["p"]
    loss = np.where(errors >= 0, alpha * errors, (alpha - 1.0) * errors)
    return float(np.mean(loss))
