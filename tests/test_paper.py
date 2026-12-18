"""Tests for research.paper_trade: signal/settle mechanics and drift report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.backtest import BacktestConfig, daily_splits, run_backtest
from models.dataset import TARGET, ModelFrame
from models.risk import RiskConfig
from research.paper_trade import drift_report, load_ledger, main, settle_day, signal_day


def _model_frame(days: int = 40) -> ModelFrame:
    hours = pd.date_range("2024-01-01", periods=days * 24, freq="h", tz="UTC")
    n = len(hours)
    magnitude = np.where(np.arange(n) % 2 == 0, 5.0, 3.0)
    edge = np.where(np.arange(n) % 4 < 2, magnitude, -magnitude)
    anchor = np.full(n, 50.0)
    frame = pd.DataFrame(
        {
            # Same mechanics fixture as test_backtest: x equals the move, so
            # the linear model predicts perfectly on purpose.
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
    params: dict = {"model": "linear", "train_days": 10, "embargo_days": 2, "cost_eur_mwh": 1.0}
    params.update(overrides)
    return BacktestConfig(**params)


def _persist_frame(path: Path, data: ModelFrame) -> None:
    path.mkdir(parents=True, exist_ok=True)
    data.frame.to_parquet(path / "model_frame.parquet")
    (path / "model_meta.json").write_text(
        json.dumps(
            {
                "feature_names": data.feature_names,
                "target_name": data.target_name,
                "calibration_end": data.calibration_end.isoformat(),
            }
        )
    )


def _test_dates(data: ModelFrame, cfg: BacktestConfig) -> list[str]:
    stamps = pd.DatetimeIndex(data.frame.sort_index().index)
    days = pd.DatetimeIndex(
        stamps.floor("D").tz_convert("Europe/Berlin").tz_convert("UTC").unique()
    )
    splits = daily_splits(days, cfg.train_days, 1, cfg.embargo_days)
    return [s[2].strftime("%Y-%m-%d") for s in splits]


def test_signal_settle_roundtrip_and_idempotency() -> None:
    data = _model_frame()
    cfg = _config()
    date = _test_dates(data, cfg)[0]
    ledger = load_ledger(Path("does-not-exist.parquet"))
    assert ledger.empty

    rows = signal_day(data, date, ledger, cfg)
    assert len(rows) == 24
    assert (rows["signal_date"] == date).all()
    assert not rows["settled"].any()
    assert rows["pnl_unit"].isna().all()
    # |edge| in {3,5} clears hurdle 2 -> every hour traded, unit size, no history.
    assert set(rows["position"].unique()) <= {-1.0, 1.0}
    assert (rows["size"] == 1.0).all()

    ledger = pd.concat([ledger, rows]).sort_index()
    assert signal_day(data, date, ledger, cfg).empty  # idempotent re-signal
    assert signal_day(data, date.replace("-0", "-"), ledger, cfg).empty  # spelling-proof

    settled = settle_day(data, ledger, date)
    day = settled[settled["signal_date"] == date]
    assert day["settled"].all()
    expected = (
        day["position"] * (day["actual"] - day["anchor"]) - day["position"].abs() * day["cost"]
    )
    pd.testing.assert_series_equal(day["pnl_unit"], expected, check_names=False)
    pd.testing.assert_series_equal(day["pnl_realized"], day["size"] * expected, check_names=False)
    # Perfect signal: realized PnL equals the ex-ante edge.
    assert day["pnl_realized"].sum() == pytest.approx(day["edge_net"].sum())
    assert settle_day(data, settled, date).equals(settled)  # re-settle is a no-op


def test_paper_matches_daily_refit_backtest() -> None:
    """Signal+settle every day == run_backtest(step_days=1) on shared hours."""
    data = _model_frame()
    cfg = _config()
    reference = run_backtest(data, BacktestConfig(**{**cfg.__dict__, "step_days": 1}))
    ledger = load_ledger(Path("does-not-exist.parquet"))
    for date in _test_dates(data, cfg):
        rows = signal_day(data, date, ledger, cfg)
        ledger = settle_day(data, pd.concat([ledger, rows]).sort_index(), date)
    paper = ledger.sort_index()
    ref = reference.trades.sort_index()
    assert paper.index.equals(ref.index)
    for col, ref_col in [("pred", "pred"), ("position", "position"), ("pnl_unit", "pnl")]:
        np.testing.assert_allclose(paper[col].to_numpy(), ref[ref_col].to_numpy(), rtol=1e-9)


def test_vol_targeting_levers_up_on_constant_history() -> None:
    data = _model_frame()
    cfg = _config()
    dates = _test_dates(data, cfg)
    ledger = load_ledger(Path("does-not-exist.parquet"))
    for date in dates[:3]:  # 72 settled hours > 24h min-obs
        ledger = settle_day(
            data, pd.concat([ledger, signal_day(data, date, ledger, cfg)]).sort_index(), date
        )
    rows = signal_day(data, dates[3], ledger, cfg)
    # Constant unit PnL -> zero trailing vol -> max leverage.
    assert (rows["size"] == 2.0).all()


def test_sizes_ignore_unsettled_and_future_rows() -> None:
    """Unsettled rows are NaN to the vol window, never realized zeros."""
    data = _model_frame()
    cfg = _config()
    dates = _test_dates(data, cfg)
    settled_only = load_ledger(Path("does-not-exist.parquet"))
    for date in dates[:3]:
        settled_only = settle_day(
            data,
            pd.concat([settled_only, signal_day(data, date, settled_only, cfg)]).sort_index(),
            date,
        )
    with_pending = pd.concat(
        [settled_only, signal_day(data, dates[3], settled_only, cfg)]
    ).sort_index()
    next_clean = signal_day(data, dates[4], settled_only, cfg)
    next_pending = signal_day(data, dates[4], with_pending, cfg)
    pd.testing.assert_series_equal(next_clean["size"], next_pending["size"], check_names=False)


def test_drawdown_halt_freezes_new_signals() -> None:
    data = _model_frame()
    cfg = _config()
    dates = _test_dates(data, cfg)
    ledger = load_ledger(Path("does-not-exist.parquet"))
    rows = signal_day(data, dates[0], ledger, cfg)
    ledger = pd.concat([ledger, rows]).sort_index()
    # Simulate a catastrophic first day, far past the brake.
    ledger.loc[ledger["signal_date"] == dates[0], ["pnl_unit", "pnl_realized"]] = -1000.0
    ledger.loc[ledger["signal_date"] == dates[0], "settled"] = True
    frozen = signal_day(data, dates[1], ledger, cfg, RiskConfig(max_drawdown_eur=3000.0))
    assert (frozen["size"] == 0.0).all()
    assert (frozen["position"] != 0).any()  # the signal persists; the size is gated


def test_settle_refuses_unknowable_actuals() -> None:
    data = _model_frame()
    cfg = _config()
    date = _test_dates(data, cfg)[0]
    ledger = pd.concat(
        [
            load_ledger(Path("x.parquet")),
            signal_day(data, date, load_ledger(Path("x.parquet")), cfg),
        ]
    )
    blind = ModelFrame(
        frame=data.frame.drop(data.frame.loc[date].index),
        feature_names=data.feature_names,
        target_name=data.target_name,
        calibration_end=data.calibration_end,
    )
    with pytest.raises(ValueError, match="not knowable"):
        settle_day(blind, ledger, date)
    with pytest.raises(ValueError, match="no ledger rows"):
        settle_day(data, ledger, "2024-02-01")
    with pytest.raises(ValueError, match="no daily-refit split"):
        signal_day(data, "2024-01-02", ledger, cfg)  # inside the train window


def test_report_reconciles_and_flags_halts(tmp_path: Path) -> None:
    data = _model_frame()
    cfg = _config()
    dates = _test_dates(data, cfg)[:5]
    ledger = load_ledger(tmp_path / "ledger.parquet")
    for date in dates:
        ledger = settle_day(
            data, pd.concat([ledger, signal_day(data, date, ledger, cfg)]).sort_index(), date
        )
    # Halt the final day: signal stands, size forced to zero.
    ledger.loc[ledger["signal_date"] == dates[-1], ["size", "position_sized"]] = 0.0
    key = "linear@1.00"
    ref = run_backtest(data, BacktestConfig(**{**cfg.__dict__, "step_days": 7}))
    results = tmp_path / "results"
    results.mkdir()
    ref.trades.to_parquet(results / f"trades_{key}.parquet")
    out = tmp_path / "paper"
    payload = drift_report(data, ledger, results, out, train_days=10)
    assert (out / "drift.json").exists() and (out / "drift.md").exists()
    assert payload["paper_dates"] == dates
    book = payload["books"][key]
    assert book["gaps"]["hit_rate_gap"] == pytest.approx(0.0)
    # Sizes 1,2,2,2 then halted: (1+2+2+2+0)/5 of the ex-ante edge realizes.
    assert book["gaps"]["realization_ratio"] == pytest.approx(1.4)
    assert book["gaps"]["overlap_hours"] == 120.0
    assert book["paper"]["halted_hours"] == 24.0
    assert any("halted 24 hours" in flag for flag in payload["flags"])
    assert not any("hit-rate gap" in flag for flag in payload["flags"])
    text = (out / "drift.md").read_text()
    assert "| linear@1.00 |" in text and "Feature drift" in text


def test_report_gaps_use_backtest_overlap_only(tmp_path: Path) -> None:
    """Bench gaps stay like-for-like when the grid ends before the paper window."""
    data = _model_frame()
    cfg = _config()
    dates = _test_dates(data, cfg)[:3]
    ledger = load_ledger(tmp_path / "ledger.parquet")
    for date in dates:
        ledger = settle_day(
            data, pd.concat([ledger, signal_day(data, date, ledger, cfg)]).sort_index(), date
        )
    ref = run_backtest(data, BacktestConfig(**{**cfg.__dict__, "step_days": 7}))
    results = tmp_path / "results"
    results.mkdir()
    first_day = ledger[ledger["signal_date"] == dates[0]].index
    ref.trades.loc[ref.trades.index.isin(first_day)].to_parquet(
        results / "trades_linear@1.00.parquet"
    )
    payload = drift_report(data, ledger, results, tmp_path / "paper", train_days=10)
    book = payload["books"]["linear@1.00"]
    assert book["gaps"]["overlap_hours"] == 24.0
    assert book["paper"]["n_hours"] == 72.0  # full book still reported ...
    assert book["backtest"]["n_hours"] == 24.0  # ... while the bench is overlap-only
    assert book["gaps"]["hit_rate_gap"] == pytest.approx(0.0)


def test_report_flags_feature_drift(tmp_path: Path) -> None:
    data = _model_frame()
    rng = np.random.default_rng(7)
    frame = data.frame.copy()
    noise = rng.normal(0, 1, len(frame))
    frame["residual_fc_gw"] = 40.0 + noise
    frame.iloc[-5 * 24 :, frame.columns.get_loc("residual_fc_gw")] += 5.0
    shifted = ModelFrame(
        frame=frame,
        feature_names=data.feature_names,
        target_name=data.target_name,
        calibration_end=data.calibration_end,
    )
    cfg = _config()
    dates = _test_dates(shifted, cfg)
    paper_dates = [d for d in dates if d >= "2024-02-05"][:3]
    ledger = load_ledger(tmp_path / "ledger.parquet")
    for date in paper_dates:
        ledger = settle_day(
            shifted, pd.concat([ledger, signal_day(shifted, date, ledger, cfg)]).sort_index(), date
        )
    ref = run_backtest(shifted, BacktestConfig(**{**cfg.__dict__, "step_days": 7}))
    results = tmp_path / "results"
    results.mkdir()
    ref.trades.to_parquet(results / "trades_linear@1.00.parquet")
    payload = drift_report(shifted, ledger, results, tmp_path / "paper", train_days=10)
    assert any("residual_fc_gw" in flag for flag in payload["flags"])


def test_cli_signal_settle_report(tmp_path: Path) -> None:
    data = _model_frame()
    frame_dir = tmp_path / "model"
    _persist_frame(frame_dir, data)
    ledger = tmp_path / "paper" / "ledger.parquet"
    results = tmp_path / "results"
    results.mkdir()
    cfg = _config()
    dates = _test_dates(data, cfg)[:2]
    for date in dates:
        assert (
            main(
                [
                    "signal",
                    "--data",
                    str(frame_dir),
                    "--ledger",
                    str(ledger),
                    "--date",
                    date,
                    "--model",
                    "linear",
                    "--train-days",
                    "10",
                    "--embargo-days",
                    "2",
                    "--cost",
                    "1.0",
                ]
            )
            == 0
        )
        assert (
            main(["settle", "--data", str(frame_dir), "--ledger", str(ledger), "--date", date]) == 0
        )
    ref = run_backtest(data, BacktestConfig(**{**cfg.__dict__, "step_days": 7}))
    ref.trades.to_parquet(results / "trades_linear@1.00.parquet")
    assert (
        main(
            [
                "report",
                "--data",
                str(frame_dir),
                "--ledger",
                str(ledger),
                "--results",
                str(results),
                "--train-days",
                "10",
            ]
        )
        == 0
    )
    assert ledger.exists()
    assert (tmp_path / "paper" / "drift.md").exists()
    assert len(load_ledger(ledger)) == 48
