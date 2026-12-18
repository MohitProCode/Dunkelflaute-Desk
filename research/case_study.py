"""Case study: the highest tradeable 72h residual-load stretch.

Finds the 72-hour window with the highest mean actual residual load among
windows fully covered by backtest trades, then reports forecast vintage vs
actuals, price response, spark spread, the hypothetical linear-model trade
over the window, and explicit invalidation conditions. Discovery is by query
(ranked rolling means), never by input dates; the trade-coverage constraint
exists so the physics and the PnL describe the same hours. Every number is
computed from pipeline outputs; outputs are ``results/case_study.md`` plus
PNG figures.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from models.features import fit_merit_order_ols
from research.gold import load_gold, load_spark_spread

__all__ = ["WINDOW_HOURS", "find_tradeable_window", "main", "run_case_study"]

WINDOW_HOURS = 72


def find_tradeable_window(
    hourly: pd.DataFrame, trades_index: pd.DatetimeIndex | None
) -> pd.DataFrame:
    """Highest-mean-residual 72h window, restricted to trade-covered hours.

    Args:
        hourly: Contiguous hourly rows with ``hour_utc``/``residual_gw``.
        trades_index: Traded hours, or None to search the full frame.

    Ranks every complete 72h rolling window by mean residual load and returns
    the first whose hours are all in ``trades_index``.
    """
    ordered = hourly.sort_values("hour_utc").reset_index(drop=True)
    rolling = ordered["residual_gw"].rolling(WINDOW_HOURS, min_periods=WINDOW_HOURS).mean()
    ranked = rolling.sort_values(ascending=False).index
    for end_pos in ranked:
        if pd.isna(rolling.loc[end_pos]):
            continue
        window = ordered.iloc[int(end_pos) - WINDOW_HOURS + 1 : int(end_pos) + 1]
        if len(window) < WINDOW_HOURS:
            continue
        if trades_index is None:
            return window
        if window["hour_utc"].isin(trades_index).all():
            return window
    raise ValueError("no 72h window with full trade coverage")


def run_case_study(db_path: str | Path, data_dir: str | Path, results_dir: str | Path) -> Path:
    """Run the case study; returns the markdown report path."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    gold = load_gold(db_path)
    hourly = gold["gold_hourly"].copy()
    hourly["hour_utc"] = pd.to_datetime(hourly["hour_utc"], utc=True)
    trades_path = Path(results_dir) / "trades_linear@1.50.parquet"
    trades_index = (
        pd.to_datetime(pd.read_parquet(trades_path).index, utc=True)
        if trades_path.exists()
        else None
    )
    window = find_tradeable_window(hourly, trades_index)
    start, end = window["hour_utc"].iloc[0], window["hour_utc"].iloc[-1]

    weather = gold["gold_weather_hourly"]
    temps = weather[(weather["variable"] == "temperature_2m") & (weather["lead_days"] == 0)]
    temp_mean = temps[temps["hour_utc"].between(start, end)]["value"].mean()
    spark_mart = load_spark_spread(db_path)
    spark_mart["hour_utc"] = pd.to_datetime(spark_mart["hour_utc"], utc=True)
    windowed = window.merge(
        spark_mart[["hour_utc", "spark_eur_mwh", "ttf_eur_mwh", "eua_eur_t"]],
        on="hour_utc",
        how="left",
    )
    spark = pd.Series(
        pd.to_numeric(windowed["spark_eur_mwh"], errors="coerce").to_numpy(dtype=float),
        index=window.index,
    )
    ttf = float(pd.to_numeric(windowed["ttf_eur_mwh"], errors="coerce").mean())
    eua = float(pd.to_numeric(windowed["eua_eur_t"], errors="coerce").mean())
    merit = fit_merit_order_ols(hourly[["residual_gw", "da_price_eur_mwh"]])
    trade_text = "linear-model trades unavailable (run_backtests first)."
    window_pnl = float("nan")
    if trades_path.exists():
        trades = pd.read_parquet(trades_path)
        trades.index = pd.to_datetime(trades.index, utc=True)
        sliced = trades[(trades.index >= start) & (trades.index <= end)]
        window_pnl = float(sliced["pnl"].sum())
        taken = sliced[sliced["position"] != 0]
        trade_text = (
            f"{len(taken)} of {len(sliced)} hours traded, "
            f"window PnL {window_pnl:.1f} EUR, "
            f"hit rate {(taken['pnl'] > 0).mean() if len(taken) else float('nan'):.2f}."
        )
    _figures(window, spark, results_dir, start, end)
    report = _render(
        start,
        end,
        window,
        temp_mean,
        ttf,
        eua,
        spark,
        merit,
        trade_text,
        window_pnl,
        results_dir=results_dir,
    )
    out = results_dir / "case_study.md"
    out.write_text(report)
    return out


def _figures(
    window: pd.DataFrame,
    spark: pd.Series,
    results_dir: Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> None:
    hours = window["hour_utc"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(hours, window["residual_gw"], label="actual residual")
    axes[0].plot(hours, window["residual_fc_gw"], label="day-ahead forecast")
    axes[0].set_ylabel("GW")
    axes[0].legend()
    axes[0].set_title(f"Residual load: forecast vintage vs actual ({start.date()}..{end.date()})")
    axes[1].plot(hours, window["da_price_eur_mwh"], label="day-ahead price")
    axes[1].plot(hours, spark.to_numpy(), label="clean spark spread")
    axes[1].set_ylabel("EUR/MWh")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(results_dir / "case_study_episode.png", dpi=110)
    plt.close(fig)


def _render(
    start: pd.Timestamp,
    end: pd.Timestamp,
    window: pd.DataFrame,
    temp_mean: float,
    ttf: float,
    eua: float,
    spark: pd.Series,
    merit: dict[str, float],
    trade_text: str,
    window_pnl: float,
    *,
    results_dir: Path,
) -> str:
    peak = window.loc[window["residual_gw"].idxmax()]
    return f"""# Case study: highest tradeable 72h residual-load stretch

Window (UTC): {start} .. {end} ({WINDOW_HOURS} hours).
Discovery: ranked 72h rolling means of actual residual load over all hours,
restricted to windows fully covered by backtest trades (so the physics and
the PnL describe the same hours).

## What the data show

- Mean residual load: {window["residual_gw"].mean():.2f} GW; peak
  {peak["residual_gw"]:.2f} GW at {peak["hour_utc"]}.
- Mean temperature (day-0 vintage, DE average): {temp_mean:.1f} C.
- Day-ahead price: mean {window["da_price_eur_mwh"].mean():.1f} EUR/MWh, max
  {window["da_price_eur_mwh"].max():.1f} EUR/MWh.
- Clean spark spread from gold_spark_spread (window-mean TTF {ttf:.1f}, EUA {eua:.1f}):
  mean {spark.mean():.1f} EUR/MWh, min {spark.min():.1f} EUR/MWh.
- Merit-order fit (all hours): price = {merit["intercept"]:.2f} +
  {merit["slope"]:.3f} x residual (SE {merit["slope_se"]:.3f},
  R2 {merit["rsquared"]:.3f}, n={merit["nobs"]:.0f}).

## Forecast vintage vs actual

Mean absolute forecast error of residual load over the window:
{(window["residual_gw"] - window["residual_fc_gw"]).abs().mean():.2f} GW
(baseline over all hours:
see `{results_dir}/` full-sample diagnostics).

## Hypothetical trade

Linear model at 1.50 EUR/MWh cost: {trade_text}

## Invalidation conditions

1. If the merit-order slope is re-estimated excluding this window and moves by
   more than 2 SE, the episode is an outlier, not a regime.
2. If the day-ahead forecast error over the window is inside the full-sample
   interquartile range, there was no tradeable surprise.
3. If the window PnL ({window_pnl:.1f} EUR) turns negative after doubling the
   cost assumption, the trade is cost-fragile.

![episode](case_study_episode.png)
"""


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (returns process exit code)."""
    parser = argparse.ArgumentParser(description="Run the case study.")
    parser.add_argument("--db", default="data/desk.duckdb")
    parser.add_argument("--data", default="data")
    parser.add_argument("--results", default="results")
    args = parser.parse_args(argv)
    out = run_case_study(Path(args.db), Path(args.data), Path(args.results))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
