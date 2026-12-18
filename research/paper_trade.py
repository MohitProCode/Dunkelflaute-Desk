"""Daily paper-trading loop: signal, settle, drift report (CLI).

Simulates the desk's daily routine against the model frame so research PnL
can be reconciled with production-like PnL:

* ``signal --date D`` fits the model on the trailing ``train_days`` ending
  ``embargo_days`` before D (the same geometry as
  :func:`models.backtest.run_backtest` with daily refits), predicts D's
  24 hours, applies the cost hurdle, sizes positions with the risk overlay
  from cumulative ledger state, and appends unsettled rows to the ledger.
* ``settle --date D`` fills realized day-ahead prices once the frame holds
  them and books sized PnL. Refuses to settle unknowable hours loudly.
* ``report`` reconciles settled paper PnL against the weekly-refit backtest
  grid and flags hit-rate, calibration, sizing, and feature drift.

Signal-time sizing is strictly causal: an hour's vol window sees settled
ledger history plus NaN for unknowable same-day hours, and the day-loss /
drawdown halts read realized ledger equity. (The backtest overlay in
:mod:`models.risk` instead sees realized same-day earlier hours, which a
day-ahead desk could not know at gate time — one of the gaps this loop
exists to measure.)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from models.backtest import HOURS_PER_YEAR, BacktestConfig, daily_splits
from models.dataset import ModelFrame
from models.risk import RiskConfig
from models.train import (
    fit_lgbm_quantile_predict,
    fit_linear_predict,
    predict_last_week,
    predict_persistence,
)
from research.gold import load_model_frame

__all__ = [
    "drift_report",
    "load_ledger",
    "main",
    "settle_day",
    "signal_day",
]

#: Features watched for distribution drift (subset to those present).
DRIFT_FEATURES = (
    "residual_fc_gw",
    "surprise_gw",
    "lag_price_wk",
    "ttf_eur_mwh",
    "de_full_pct",
)

_LEDGER_COLUMNS = (
    "signal_date",
    "model",
    "cost",
    "pred",
    "anchor",
    "edge_net",
    "position",
    "size",
    "position_sized",
    "actual",
    "pnl_unit",
    "pnl_realized",
    "settled",
    "signaled_at",
    "settled_at",
)


def load_ledger(path: str | Path) -> pd.DataFrame:
    """Load the paper ledger (empty schema when the file is missing)."""
    ledger = Path(path)
    if not ledger.exists():
        empty = pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in _dtypes()})
        empty.index = pd.to_datetime(empty.index, utc=True)
        return empty
    frame = pd.read_parquet(ledger)
    frame.index = pd.to_datetime(frame.index, utc=True)
    return frame.sort_index()


def _dtypes() -> list[tuple[str, str]]:
    return [
        ("signal_date", "str"),
        ("model", "str"),
        ("cost", "float"),
        ("pred", "float"),
        ("anchor", "float"),
        ("edge_net", "float"),
        ("position", "float"),
        ("size", "float"),
        ("position_sized", "float"),
        ("actual", "float"),
        ("pnl_unit", "float"),
        ("pnl_realized", "float"),
        ("settled", "bool"),
        ("signaled_at", "str"),
        ("settled_at", "str"),
    ]


def _normalize_date(date: str) -> str:
    """Canonicalize a signal date (``2026-12-9`` and ``2026-12-09`` agree)."""
    return pd.Timestamp(date).strftime("%Y-%m-%d")


def _berlin_days(index: pd.Index) -> pd.DatetimeIndex:
    stamps = pd.DatetimeIndex(index)
    return pd.DatetimeIndex(
        stamps.floor("D").tz_convert("Europe/Berlin").tz_convert("UTC").unique()
    )


def _split_for(
    data: ModelFrame, date: str, train_days: int, embargo_days: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train/test frames for signal date ``date`` (Berlin day, daily refit)."""
    frame = data.frame.sort_index()
    days = _berlin_days(frame.index)
    target = pd.Timestamp(date, tz="UTC")
    splits = daily_splits(days, train_days, 1, embargo_days)
    match = [s for s in splits if s[2] == target]
    if not match:
        raise ValueError(f"no daily-refit split covers signal date {date}")
    train_start, train_end, test_start, test_end = match[0]
    day = pd.Timedelta(days=1)
    train = frame[(frame.index >= train_start) & (frame.index < train_end + day)]
    test = frame[(frame.index >= test_start) & (frame.index < test_end + day)]
    if train.empty or test.empty:
        raise ValueError(f"empty train/test fold for signal date {date}")
    return train, test


def _predict(model: str, data: ModelFrame, train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """Same model dispatch as the backtest engine (parity-tested)."""
    features, target = data.feature_names, data.target_name
    train_y = pd.to_numeric(train[target], errors="coerce")
    if model == "persistence":
        return predict_persistence(test)
    if model == "last_week":
        return predict_last_week(test)
    if model == "linear":
        return fit_linear_predict(train[features], train_y, test[features])
    if model == "lgbm":
        return fit_lgbm_quantile_predict(train[features], train_y, test[features], 0.5)
    raise ValueError(f"unknown model: {model}")


def _vol_mult(history: list[float], cfg: RiskConfig) -> float:
    """Trailing-vol multiplier from strictly-past unit PnL (NaN-filtered)."""
    if cfg.target_vol_annual_eur is None:
        return 1.0
    window = np.array([v for v in history[-cfg.vol_lookback_hours :] if not np.isnan(v)])
    if len(window) < cfg.vol_min_hours:
        return 1.0
    std = float(np.std(window, ddof=1))
    if std <= 0:
        return cfg.max_leverage
    target = cfg.target_vol_annual_eur
    assert target is not None  # narrowed above; mypy needs the hint
    return float(min(cfg.max_leverage, target / (std * np.sqrt(HOURS_PER_YEAR))))


def _ledger_state(ledger: pd.DataFrame) -> tuple[list[float], float, float]:
    """(unit-pnl history, realized equity, realized peak) from the ledger."""
    if ledger.empty:
        return [], 0.0, 0.0
    ordered = ledger.sort_index()
    # Unsettled rows hold NaN unit PnL: unknown to the vol window, never a
    # realized zero.
    history = [
        float("nan") if not settled else value
        for value, settled in zip(
            ordered["pnl_unit"].tolist(), ordered["settled"].tolist(), strict=True
        )
    ]
    equity = float(np.nansum(ordered["pnl_realized"].to_numpy(dtype=float)))
    curve = np.concatenate([[0.0], np.nancumsum(ordered["pnl_realized"].to_numpy(dtype=float))])
    return history, equity, float(np.maximum.accumulate(curve).max())


def signal_day(
    data: ModelFrame,
    date: str,
    ledger: pd.DataFrame,
    config: BacktestConfig | None = None,
    risk: RiskConfig | None = None,
) -> pd.DataFrame:
    """Generate one signal day's unsettled ledger rows (idempotent).

    Returns an empty frame when ``date`` is already in ``ledger``. Positions
    follow the backtest hurdle; sizes follow the risk overlay from cumulative
    ledger state (same-day future hours are unknowable NaN).
    """
    cfg = config if config is not None else BacktestConfig()
    risk_cfg = risk if risk is not None else RiskConfig()
    date = _normalize_date(date)
    if not ledger.empty and (ledger["signal_date"] == date).any():
        return ledger.iloc[0:0]
    train, test = _split_for(data, date, cfg.train_days, cfg.embargo_days)
    preds = _predict(cfg.model, data, train, test)
    anchor = pd.to_numeric(test["lag_price_d1"], errors="coerce")
    edge = preds - anchor
    hurdle = 2.0 * cfg.cost_eur_mwh * cfg.edge_multiple
    tradable = edge.notna() & anchor.notna() & (edge.abs() > hurdle)
    position = pd.Series(np.zeros(len(test)), index=test.index)
    position.loc[tradable] = np.sign(edge.loc[tradable])
    edge_net = (position * edge).where(tradable, 0.0) - position.abs() * cfg.cost_eur_mwh

    history, equity, peak = _ledger_state(ledger)
    sizes: list[float] = []
    # The signal day has no realized PnL yet, so the day-loss halt reads 0.0
    # here: for day-ahead auctions the halt can only bite on later days, once
    # losses realize. (Intraday halts would need an intraday product, which
    # this desk does not trade.)
    day_halted = risk_cfg.daily_loss_limit_eur is not None and 0.0 <= -risk_cfg.daily_loss_limit_eur
    halted = risk_cfg.max_drawdown_eur is not None and peak - equity >= risk_cfg.max_drawdown_eur
    for _ in range(len(position)):
        sizes.append(0.0 if (halted or day_halted) else _vol_mult(history, risk_cfg))
        history.append(float("nan"))  # this hour's PnL is unknowable at gate
    now = datetime.now(timezone.utc).isoformat()
    rows = pd.DataFrame(
        {
            "signal_date": date,
            "model": cfg.model,
            "cost": cfg.cost_eur_mwh,
            "pred": preds.to_numpy(dtype=float),
            "anchor": anchor.to_numpy(dtype=float),
            "edge_net": edge_net.to_numpy(dtype=float),
            "position": position.to_numpy(dtype=float),
            "size": np.array(sizes, dtype=float),
            "position_sized": position.to_numpy(dtype=float) * np.array(sizes, dtype=float),
            "actual": np.nan,
            "pnl_unit": np.nan,
            "pnl_realized": np.nan,
            "settled": False,
            "signaled_at": now,
            "settled_at": "",
        },
        index=test.index,
    )
    return rows[list(_LEDGER_COLUMNS)]


def settle_day(data: ModelFrame, ledger: pd.DataFrame, date: str) -> pd.DataFrame:
    """Book realized PnL for ``date``'s rows from frame actuals.

    Raises ``ValueError`` when the frame cannot settle a traded hour (its
    price is not knowable yet) or when ``date`` has no ledger rows.
    """
    date = _normalize_date(date)
    if ledger.empty or not (ledger["signal_date"] == date).any():
        raise ValueError(f"no ledger rows for signal date {date}")
    frame = data.frame.sort_index()
    target = pd.to_numeric(frame[data.target_name], errors="coerce")
    out = ledger.copy()
    mask = (out["signal_date"] == date) & (~out["settled"])
    if not mask.any():
        return out
    hours = out.index[mask]
    missing = [h for h in hours if h not in target.index]
    if missing:
        raise ValueError(f"actuals not knowable for {len(missing)} hours of {date}")
    actual = target.loc[hours].to_numpy(dtype=float)
    pos = out.loc[mask, "position"].to_numpy(dtype=float)
    anchor = out.loc[mask, "anchor"].to_numpy(dtype=float)
    cost = out.loc[mask, "cost"].to_numpy(dtype=float)
    traded = pos != 0
    if np.isnan(actual[traded]).any():
        bad = int(np.isnan(actual[traded]).sum())
        raise ValueError(f"actuals not knowable for {bad} traded hours of {date}")
    pnl_unit = np.zeros(len(hours))
    pnl_unit[traded] = (
        pos[traded] * (actual[traded] - anchor[traded]) - np.abs(pos[traded]) * cost[traded]
    )
    size = out.loc[mask, "size"].to_numpy(dtype=float)
    out.loc[mask, "actual"] = actual
    out.loc[mask, "pnl_unit"] = pnl_unit
    out.loc[mask, "pnl_realized"] = size * pnl_unit
    out.loc[mask, "settled"] = True
    out.loc[mask, "settled_at"] = datetime.now(timezone.utc).isoformat()
    return out.sort_index()


def drift_report(
    data: ModelFrame,
    ledger: pd.DataFrame,
    results_dir: str | Path,
    out_dir: str | Path,
    train_days: int = 120,
) -> dict[str, object]:
    """Reconcile settled paper PnL vs the backtest grid; write JSON + Markdown.

    Compares each settled (model, cost) book against its weekly-refit
    ``trades_{key}.parquet`` reference over the same dates, then checks
    feature drift of the paper window against the trailing train window.
    """
    settled = ledger[ledger["settled"]].sort_index()
    if settled.empty:
        raise ValueError("no settled paper rows to report on")
    frame = data.frame.sort_index()
    paper_dates = sorted(set(settled["signal_date"].tolist()))
    books: dict[str, dict[str, object]] = {}
    for (model, _cost), book in settled.groupby(["model", "cost"], observed=True):
        key = f"{model}@{float(book['cost'].iloc[0]):.2f}"
        ref_path = Path(results_dir) / f"trades_{key}.parquet"
        if not ref_path.exists():
            raise ValueError(f"backtest reference missing: {ref_path}")
        ref = pd.read_parquet(ref_path)
        ref.index = pd.to_datetime(ref.index, utc=True)
        ref = ref[ref.index.isin(book.index)]
        books[key] = _book_drift(book, ref)
    features = [f for f in DRIFT_FEATURES if f in frame.columns]
    drift = _feature_drift(frame, features, settled.index.min(), train_days)
    flags = _flags(books, drift)
    payload: dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "paper_dates": paper_dates,
        "n_settled_hours": int(len(settled)),
        "books": books,
        "feature_drift": drift,
        "flags": flags,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "drift.json").write_text(json.dumps(payload, indent=2, default=float))
    (out / "drift.md").write_text(_render_drift(payload))
    return payload


def _summarize(trades: pd.DataFrame, pnl_col: str) -> dict[str, float]:
    taken = trades[trades["position"] != 0]
    pnl = taken[pnl_col].to_numpy(dtype=float) if pnl_col in taken else np.array([])
    pnl = pnl[~np.isnan(pnl)]
    return {
        "n_hours": float(len(trades)),
        "n_traded": float(len(taken)),
        "hit_rate": float((pnl > 0).mean()) if len(pnl) else float("nan"),
        "total_pnl": float(np.sum(pnl)) if len(pnl) else 0.0,
        "per_traded_hour": float(np.mean(pnl)) if len(pnl) else 0.0,
    }


def _book_drift(book: pd.DataFrame, ref: pd.DataFrame) -> dict[str, object]:
    paper = _summarize(book.assign(position=book["position_sized"]), "pnl_realized")
    paper["avg_size"] = float(book["size"].mean())
    paper["halted_hours"] = float(int(((book["position"] != 0) & (book["size"] == 0)).sum()))
    paper["expected_edge"] = float(book["edge_net"].sum())
    paper["mae"] = float(np.nanmean(np.abs(book["actual"] - book["pred"])))
    # Bench gaps compare like-for-like: the weekly grid's last fold can end
    # before the paper window (dropped tail < step_days), so restrict both
    # sides to overlapping hours instead of mixing samples.
    shared = book.index.intersection(ref.index)
    if shared.empty:
        raise ValueError("paper book and backtest reference share no hours")
    paper_ov = _summarize(
        book.loc[shared].assign(position=book.loc[shared, "position_sized"]), "pnl_realized"
    )
    bench = _summarize(ref.loc[shared], "pnl")
    bench["mae"] = (
        float(np.nanmean(np.abs(ref.loc[shared, "actual"] - ref.loc[shared, "pred"])))
        if len(shared)
        else float("nan")
    )
    gaps: dict[str, float] = {"overlap_hours": float(len(shared))}
    if bench["per_traded_hour"] != 0:
        gaps["pnl_ratio"] = paper_ov["per_traded_hour"] / bench["per_traded_hour"]
    if not (np.isnan(paper_ov["hit_rate"]) or np.isnan(bench["hit_rate"])):
        gaps["hit_rate_gap"] = paper_ov["hit_rate"] - bench["hit_rate"]
    if paper["expected_edge"] != 0:
        gaps["realization_ratio"] = paper["total_pnl"] / paper["expected_edge"]
    return {"paper": paper, "backtest": bench, "gaps": gaps}


def _feature_drift(
    frame: pd.DataFrame, features: list[str], since: pd.Timestamp, train_days: int
) -> dict[str, dict[str, float]]:
    start = since - pd.Timedelta(days=train_days)
    base = frame[(frame.index >= start) & (frame.index < since)]
    current = frame[frame.index >= since]
    out: dict[str, dict[str, float]] = {}
    for feat in features:
        b = pd.to_numeric(base[feat], errors="coerce").dropna()
        c = pd.to_numeric(current[feat], errors="coerce").dropna()
        if b.empty or c.empty or float(b.std(ddof=1)) == 0:
            out[feat] = {"z": float("nan"), "base_mean": float("nan"), "paper_mean": float("nan")}
            continue
        z = (float(c.mean()) - float(b.mean())) / float(b.std(ddof=1))
        out[feat] = {"z": z, "base_mean": float(b.mean()), "paper_mean": float(c.mean())}
    return out


def _flags(books: dict[str, dict[str, object]], drift: dict[str, dict[str, float]]) -> list[str]:
    flags: list[str] = []
    for key, entry in books.items():
        gaps = entry["gaps"]
        assert isinstance(gaps, dict)
        if "hit_rate_gap" in gaps and abs(float(gaps["hit_rate_gap"])) > 0.10:
            flags.append(f"{key}: hit-rate gap {float(gaps['hit_rate_gap']):+.3f} exceeds 0.10")
        if "pnl_ratio" in gaps and float(gaps["pnl_ratio"]) < 0.5:
            flags.append(
                f"{key}: per-traded-hour PnL ratio {float(gaps['pnl_ratio']):.2f} below 0.50"
            )
        if "realization_ratio" in gaps and float(gaps["realization_ratio"]) < 0.5:
            flags.append(
                f"{key}: realization ratio {float(gaps['realization_ratio']):.2f} below 0.50"
            )
        paper = entry["paper"]
        assert isinstance(paper, dict)
        if float(paper["halted_hours"]) > 0:
            flags.append(f"{key}: risk overlay halted {float(paper['halted_hours']):.0f} hours")
    for feat, stats in drift.items():
        if not np.isnan(stats["z"]) and abs(stats["z"]) > 2.0:
            flags.append(f"feature {feat}: z={stats['z']:+.2f} vs trailing mean exceeds 2.0")
    return flags


def _render_drift(payload: dict[str, object]) -> str:
    dates = payload["paper_dates"]
    assert isinstance(dates, list)
    lines = [
        "# Paper drift report",
        "",
        f"Generated: {payload['generated_at']}",
        f"Settled dates: {dates[0]} .. {dates[-1]} ({len(dates)} days, "
        f"{payload['n_settled_hours']} hours)",
        "",
        "Paper (daily refits, risk-sized, causal) vs backtest (weekly refits, unit size).",
        "",
        "Paper PnL/edge cover all settled hours; per-hour ratio and hit-rate gap",
        "are like-for-like on the overlap with the backtest grid.",
        "",
        "| book | paper PnL | edge expected | realized | per-hour ratio | hit-rate gap | ov h |",
        "|---|---|---|---|---|---|---|",
    ]
    books = payload["books"]
    assert isinstance(books, dict)
    for key in sorted(books):
        entry = books[key]
        assert isinstance(entry, dict)
        paper = entry["paper"]
        gaps = entry["gaps"]
        assert isinstance(paper, dict) and isinstance(gaps, dict)
        lines.append(
            f"| {key} | {paper['total_pnl']:.1f} | {paper['expected_edge']:.1f} | "
            f"{gaps.get('realization_ratio', float('nan')):.2f} | "
            f"{gaps.get('pnl_ratio', float('nan')):.2f} | "
            f"{gaps.get('hit_rate_gap', float('nan')):+.3f} | "
            f"{gaps.get('overlap_hours', float('nan')):.0f} |"
        )
    lines += ["", "## Feature drift (paper window vs trailing mean)", ""]
    drift = payload["feature_drift"]
    assert isinstance(drift, dict)
    for feat in sorted(drift):
        stats = drift[feat]
        assert isinstance(stats, dict)
        lines.append(
            f"- {feat}: z={stats['z']:+.2f} "
            f"(base {stats['base_mean']:.2f} -> paper {stats['paper_mean']:.2f})"
        )
    lines += ["", "## Flags", ""]
    flags = payload["flags"]
    assert isinstance(flags, list)
    lines += [f"- {flag}" for flag in flags] if flags else ["- none"]
    lines.append("")
    return "\n".join(lines)


def _risk_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--target-vol", type=float, default=3000.0)
    parser.add_argument("--day-limit", type=float, default=1500.0)
    parser.add_argument("--max-dd", type=float, default=3000.0)
    parser.add_argument("--max-leverage", type=float, default=2.0)


def _risk_config(args: argparse.Namespace) -> RiskConfig:
    return RiskConfig(
        target_vol_annual_eur=args.target_vol,
        max_leverage=args.max_leverage,
        daily_loss_limit_eur=args.day_limit,
        max_drawdown_eur=args.max_dd,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (returns process exit code)."""
    parser = argparse.ArgumentParser(description="Daily paper-trading loop.")
    sub = parser.add_subparsers(dest="command", required=True)

    sig = sub.add_parser("signal", help="Generate one signal day into the ledger.")
    sig.add_argument("--data", default="data")
    sig.add_argument("--ledger", default="results/paper/ledger.parquet")
    sig.add_argument("--date", required=True, help="Signal date (Berlin day, YYYY-MM-DD).")
    sig.add_argument("--model", default="lgbm")
    sig.add_argument("--train-days", type=int, default=120)
    sig.add_argument("--embargo-days", type=int, default=7)
    sig.add_argument("--cost", type=float, default=1.5)
    _risk_args(sig)

    stl = sub.add_parser("settle", help="Book realized PnL for one signal day.")
    stl.add_argument("--data", default="data")
    stl.add_argument("--ledger", default="results/paper/ledger.parquet")
    stl.add_argument("--date", required=True)

    rep = sub.add_parser("report", help="Reconcile paper vs backtest; write drift.json/md.")
    rep.add_argument("--data", default="data")
    rep.add_argument("--ledger", default="results/paper/ledger.parquet")
    rep.add_argument("--results", default="results")
    rep.add_argument("--out", default=None, help="Report dir (default: ledger parent).")
    rep.add_argument("--train-days", type=int, default=120)

    args = parser.parse_args(argv)
    ledger_path = Path(args.ledger)
    if args.command == "signal":
        data = load_model_frame(Path(args.data))
        ledger = load_ledger(ledger_path)
        cfg = BacktestConfig(
            model=args.model,
            train_days=args.train_days,
            embargo_days=args.embargo_days,
            cost_eur_mwh=args.cost,
        )
        rows = signal_day(data, args.date, ledger, cfg, _risk_config(args))
        if rows.empty:
            print(f"signal {args.date}: already in ledger, skipped")
            return 0
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        combined = pd.concat([ledger, rows]).sort_index()
        combined.to_parquet(ledger_path)
        n = int((rows["position"] != 0).sum())
        print(
            f"signal {args.date}: {len(rows)} hours, {n} traded, edge {rows['edge_net'].sum():.1f}"
        )
        return 0
    if args.command == "settle":
        data = load_model_frame(Path(args.data))
        ledger = load_ledger(ledger_path)
        updated = settle_day(data, ledger, args.date)
        updated.to_parquet(ledger_path)
        day = updated[(updated["signal_date"] == args.date) & (updated["settled"])]
        print(f"settle {args.date}: realized {day['pnl_realized'].sum():.1f} over {len(day)} hours")
        return 0
    data = load_model_frame(Path(args.data))
    ledger = load_ledger(ledger_path)
    payload = drift_report(data, ledger, Path(args.results), Path(args.out or ledger_path.parent))
    books = payload["books"]
    assert isinstance(books, dict)
    for key in sorted(books):
        entry = books[key]
        assert isinstance(entry, dict)
        paper = entry["paper"]
        assert isinstance(paper, dict)
        print(f"{key}: paper {paper['total_pnl']:.1f} vs edge {paper['expected_edge']:.1f}")
    flags = payload["flags"]
    assert isinstance(flags, list)
    for flag in flags:
        print(f"FLAG: {flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
