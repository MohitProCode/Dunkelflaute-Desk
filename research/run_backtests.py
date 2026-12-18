"""Run the model × cost backtest grid and generate the results table.

Grid: all four models at the base cost (1.50 EUR/MWh) plus cost sensitivity
(0.00/3.00) for the linear model. Writes ``results/backtest_metrics.json``,
per-model trades/equity parquet, a quantile diagnostic for LightGBM on the
final split, and ``results/table.md``; with ``--update-readme`` the table is
spliced into README.md between the RESULTS markers, so README numbers are
always generated, never hand-edited.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from models.backtest import BacktestConfig, BacktestResult, daily_splits, run_backtest
from models.dataset import ModelFrame
from models.train import fit_lgbm_quantile_predict, pinball
from research.gold import load_model_frame

__all__ = ["main", "run_grid"]

BASE_COST = 1.5
RESULTS_BEGIN = "<!-- RESULTS:BEGIN -->"
RESULTS_END = "<!-- RESULTS:END -->"


def run_grid(
    data_frame_dir: str | Path, results_dir: str | Path, train_days: int = 120
) -> dict[str, BacktestResult]:
    """Run the grid; persist metrics, trades, and the generated table."""
    data = load_model_frame(data_frame_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    plan = [
        ("persistence", BASE_COST),
        ("last_week", BASE_COST),
        ("linear", BASE_COST),
        ("lgbm", BASE_COST),
        ("linear", 0.0),
        ("linear", 3.0),
    ]
    outcomes: dict[str, BacktestResult] = {}
    metrics: dict[str, dict[str, float]] = {}
    for model, cost in plan:
        key = f"{model}@{cost:.2f}"
        result = run_backtest(
            data, BacktestConfig(model=model, train_days=train_days, cost_eur_mwh=cost)
        )
        outcomes[key] = result
        metrics[key] = result.metrics
        result.trades.to_parquet(results_dir / f"trades_{key}.parquet")
    metrics["lgbm_quantile_diagnostic"] = _quantile_diagnostic(data, train_days)
    (results_dir / "backtest_metrics.json").write_text(json.dumps(metrics, indent=2))
    attribution = {key: result.attribution for key, result in outcomes.items()}
    (results_dir / "attribution.json").write_text(json.dumps(attribution, indent=2))
    table = _render_table(outcomes)
    (results_dir / "table.md").write_text(table)
    return outcomes


def _quantile_diagnostic(data: ModelFrame, train_days: int) -> dict[str, float]:
    frame = data.frame.sort_index()
    stamps = pd.DatetimeIndex(frame.index)
    berlin_days = stamps.floor("D").tz_convert("Europe/Berlin").tz_convert("UTC")
    days = pd.DatetimeIndex(berlin_days.unique())
    splits = daily_splits(days, train_days, 7, 7)
    if not splits:
        return {"note": float("nan")}
    train_start, train_end, test_start, test_end = splits[-1]
    day = pd.Timedelta(days=1)
    train = frame[(frame.index >= train_start) & (frame.index < train_end + day)]
    test = frame[(frame.index >= test_start) & (frame.index < test_end + day)]
    target = pd.to_numeric(test[data.target_name], errors="coerce")
    out: dict[str, float] = {}
    for alpha in (0.1, 0.5, 0.9):
        preds = fit_lgbm_quantile_predict(
            train[data.feature_names],
            pd.to_numeric(train[data.target_name]),
            test[data.feature_names],
            alpha,
        )
        out[f"pinball_p{int(alpha * 100)}"] = pinball(target, preds, alpha)
        out[f"coverage_p{int(alpha * 100)}"] = float((target <= preds).mean())
    return out


def _render_table(outcomes: dict[str, BacktestResult]) -> str:
    header = (
        "| model | cost | n traded | hit rate | total PnL (EUR) | Sharpe | "
        "max DD (EUR) | turnover | MAE |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = []
    for key in sorted(outcomes):
        model, cost = key.split("@")
        m = outcomes[key].metrics
        rows.append(
            f"| {model} | {float(cost):.2f} | {m['n_traded']:.0f} | "
            f"{m['hit_rate']:.3f} | {m['total_pnl']:.1f} | {m['sharpe']:.2f} | "
            f"{m['max_drawdown']:.1f} | {m['turnover']:.3f} | {m['mae']:.2f} |"
        )
    return header + "\n".join(rows) + "\n"


def splice_readme(
    repo_root: str | Path,
    table: str,
    *,
    begin_marker: str = RESULTS_BEGIN,
    end_marker: str = RESULTS_END,
) -> None:
    """Replace the marker-delimited block in README.md with the generated table."""
    readme = Path(repo_root) / "README.md"
    text = readme.read_text()
    begin = text.index(begin_marker) + len(begin_marker)
    end = text.index(end_marker)
    readme.write_text(text[:begin] + "\n" + table + text[end:])


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (returns process exit code)."""
    parser = argparse.ArgumentParser(description="Run the backtest grid.")
    parser.add_argument("--data", default="data")
    parser.add_argument("--results", default="results")
    parser.add_argument("--train-days", type=int, default=120)
    parser.add_argument("--update-readme", action="store_true")
    parser.add_argument("--readme-begin", default=RESULTS_BEGIN)
    parser.add_argument("--readme-end", default=RESULTS_END)
    args = parser.parse_args(argv)
    run_grid(Path(args.data), Path(args.results), train_days=args.train_days)
    if args.update_readme:
        table = (Path(args.results) / "table.md").read_text()
        splice_readme(Path("."), table, begin_marker=args.readme_begin, end_marker=args.readme_end)
    print((Path(args.results) / "table.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
