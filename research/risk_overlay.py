"""Apply the risk overlay to backtest trades (CLI).

Reads ``trades_{key}.parquet`` for every grid key in ``backtest_metrics.json``,
sizes them with :mod:`models.risk`, and writes ``risk_metrics.json`` plus
per-key ``trades_risk_{key}.parquet`` audit files. Prints an
unsized-vs-sized comparison table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from models.backtest import trade_metrics
from models.risk import RiskConfig, apply_overlay

__all__ = ["apply_all", "main"]


def apply_all(
    results_dir: str | Path, config: RiskConfig | None = None
) -> dict[str, dict[str, object]]:
    """Size every traded grid key; returns the ``risk_metrics.json`` payload."""
    cfg = config if config is not None else RiskConfig()
    results = Path(results_dir)
    metrics = json.loads((results / "backtest_metrics.json").read_text())
    payload: dict[str, dict[str, object]] = {
        "config": {
            "target_vol_annual_eur": cfg.target_vol_annual_eur,
            "vol_lookback_hours": cfg.vol_lookback_hours,
            "vol_min_hours": cfg.vol_min_hours,
            "max_leverage": cfg.max_leverage,
            "daily_loss_limit_eur": cfg.daily_loss_limit_eur,
            "max_drawdown_eur": cfg.max_drawdown_eur,
        }
    }
    for key in sorted(metrics):
        trades_path = results / f"trades_{key}.parquet"
        if not trades_path.exists():
            continue
        trades = pd.read_parquet(trades_path)
        trades.index = pd.to_datetime(trades.index, utc=True)
        sized = apply_overlay(trades, cfg)
        sized.to_parquet(results / f"trades_risk_{key}.parquet")
        sized_frame = sized.assign(position=sized["position_sized"], pnl=sized["pnl_sized"])
        payload[key] = {
            "unsized": metrics[key],
            "sized": trade_metrics(sized_frame),
            "avg_size": float(sized["size"].mean()),
        }
    (results / "risk_metrics.json").write_text(json.dumps(payload, indent=2))
    return payload


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (returns process exit code)."""
    parser = argparse.ArgumentParser(description="Apply the risk overlay to backtest trades.")
    parser.add_argument("--results", default="results")
    parser.add_argument("--target-vol", type=float, default=3000.0)
    parser.add_argument("--day-limit", type=float, default=1500.0)
    parser.add_argument("--max-dd", type=float, default=3000.0)
    parser.add_argument("--max-leverage", type=float, default=2.0)
    args = parser.parse_args(argv)
    cfg = RiskConfig(
        target_vol_annual_eur=args.target_vol,
        max_leverage=args.max_leverage,
        daily_loss_limit_eur=args.day_limit,
        max_drawdown_eur=args.max_dd,
    )
    payload = apply_all(Path(args.results), cfg)
    print(f"{'key':<18} {'unsized':>10} {'sized':>10} {'sharpe':>6} {'maxDD':>8} {'avg_sz':>6}")
    for key in sorted(payload):
        if key == "config":
            continue
        entry = payload[key]
        unsized = entry["unsized"]
        sized = entry["sized"]
        assert isinstance(unsized, dict) and isinstance(sized, dict)
        print(
            f"{key:<18} {unsized['total_pnl']:>10.0f} {sized['total_pnl']:>10.0f} "
            f"{sized['sharpe']:>6.1f} {sized['max_drawdown']:>8.0f} {entry['avg_size']:>6.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
