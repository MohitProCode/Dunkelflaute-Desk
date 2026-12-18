"""Merit-order EDA: OLS price ~ residual load with robust SE (CLI).

Prints the fit and writes ``results/merit_order.png`` (binned scatter with the
OLS line). Research diagnostic only; not a trading input.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from models.features import fit_merit_order_ols
from research.gold import load_gold

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (returns process exit code)."""
    parser = argparse.ArgumentParser(description="Fit the merit-order OLS.")
    parser.add_argument("--db", default="data/desk.duckdb")
    parser.add_argument("--results", default="results")
    args = parser.parse_args(argv)
    gold = load_gold(Path(args.db))
    hourly = gold["gold_hourly"][["residual_gw", "da_price_eur_mwh"]].dropna()
    fit = fit_merit_order_ols(hourly)
    print(
        f"intercept={fit['intercept']:.2f} slope={fit['slope']:.3f} "
        f"(SE {fit['slope_se']:.3f}) R2={fit['rsquared']:.3f} n={fit['nobs']:.0f}"
    )
    binned = (
        hourly.assign(bin=pd.qcut(hourly["residual_gw"], 40, labels=False, duplicates="drop"))
        .groupby("bin", observed=True)
        .mean()
    )
    fig, axes = plt.subplots(figsize=(8, 4.5))
    axes.scatter(binned["residual_gw"], binned["da_price_eur_mwh"], s=12)
    grid = np.linspace(hourly["residual_gw"].min(), hourly["residual_gw"].max(), 100)
    axes.plot(grid, fit["intercept"] + fit["slope"] * grid, color="red")
    axes.set_xlabel("residual load (GW)")
    axes.set_ylabel("day-ahead price (EUR/MWh)")
    axes.set_title("Merit order: binned price vs residual load + OLS")
    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(results / "merit_order.png", dpi=110)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
