"""Deterministic synthetic bronze generator (clearly labeled SYNTHETIC).

Fills bronze with seeded, realistic-shaped data for every source so the full
pipeline (silver/gold/models/agent/dashboard) runs offline and in CI. Nothing
here is market data: every sidecar records ``generator=synthetic`` plus the
seed, and all downstream artifacts inherit that provenance.

The generator embeds one dunkelflaute episode (cold, calm, dark) whose dates are
*inputs* here but must be *discovered* by querying the data (the case study
does exactly that). Run with ``python -m ingestion.synthetic``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
from numpy import typing as npt

from common.config import Settings
from common.paths import ensure_dir
from common.physics import DE_CAPS_GW, solar_capacity_factor, wind_capacity_factor
from common.time_utils import delivery_day_bounds_utc
from ingestion.agsi import gas_day_bounds_utc
from ingestion.bronze import write_bronze_partition
from ingestion.entsoe import actuals_as_of, da_forecast_as_of, da_prices_as_of
from ingestion.materialize import materialize_prices_csv, materialize_proxy_prices
from ingestion.open_meteo import LOCATIONS
from ingestion.prices import CsvPriceProvider, ProxyPriceProvider

__all__ = ["SyntheticConfig", "SyntheticReport", "generate_all", "main"]

UTC = timezone.utc
DEFAULT_SEED = 42
DEFAULT_DUNKEL_START = date(2024, 1, 15)
DEFAULT_DUNKEL_DAYS = 7
EIC = "10Y1001A1001A82H"
SERIES_META = (
    '{"businessType": "A60", "curveType": "A01", "mRID": "synthetic", '
    f'"outBiddingZone_Domain.mRID": "{EIC}", "quantity_Measure_Unit.name": "MWH"}}'
)
PRICE_META = (
    '"businessType": "A62", "contract_MarketAgreement.type": "A01", '
    '"currency_Measure_Unit.name": "EUR", "curveType": "A01", '
    f'"in_Domain.mRID": "{EIC}", "out_Domain.mRID": "{EIC}", "price_Measure_Unit.name": "MWH"'
)
FUEL_META = (
    '"curveType": "A01", "mRID": "synthetic", '
    f'"inBiddingZone_Domain.mRID": "{EIC}", "quantity_Measure_Unit.name": "MWH"'
)


@dataclass(frozen=True)
class SyntheticConfig:
    """Synthetic world parameters."""

    start: date
    end: date
    seed: int = DEFAULT_SEED
    dunkel_start: date = DEFAULT_DUNKEL_START
    dunkel_days: int = DEFAULT_DUNKEL_DAYS

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError("end must not be before start")
        if self.dunkel_days < 1:
            raise ValueError("dunkel_days must be >= 1")


@dataclass(frozen=True)
class SyntheticReport:
    """Outcome of one generation run."""

    tables: dict[str, tuple[int, int]]
    dunkel_start: date
    dunkel_days: int
    seed: int


def generate_all(
    settings: Settings | None = None, config: SyntheticConfig | None = None
) -> SyntheticReport:
    """Generate the full synthetic bronze (idempotent for fixed config+seed)."""
    resolved_settings = settings if settings is not None else Settings.from_env()
    cfg = config if config is not None else SyntheticConfig(date(2024, 1, 1), date(2024, 1, 31))
    world = _simulate(cfg)
    tables: dict[str, tuple[int, int]] = {}
    tables["entsoe.da_prices"] = _bronze_entsoe(resolved_settings, cfg, world, "da_prices")
    tables["entsoe.load_actual"] = _bronze_entsoe(resolved_settings, cfg, world, "load_a")
    tables["entsoe.load_forecast"] = _bronze_entsoe(resolved_settings, cfg, world, "load_f")
    tables["entsoe.wind_solar_forecast"] = _bronze_entsoe(resolved_settings, cfg, world, "ren_f")
    tables["entsoe.generation_actual"] = _bronze_entsoe(resolved_settings, cfg, world, "ren_a")
    tables["open_meteo.weather_vintages"] = _bronze_weather(resolved_settings, cfg, world)
    tables["agsi.storage"] = _bronze_storage(resolved_settings, cfg, world)
    tables["prices.ttf_eua"] = _bronze_prices(resolved_settings, cfg, world)
    tables["prices.ttf_eua_proxy"] = _bronze_proxy(resolved_settings, cfg)
    return SyntheticReport(
        tables=tables, dunkel_start=cfg.dunkel_start, dunkel_days=cfg.dunkel_days, seed=cfg.seed
    )


def _simulate(cfg: SyntheticConfig) -> pd.DataFrame:
    """Simulate the hourly synthetic world (UTC-indexed frame)."""
    hours_utc = pd.date_range(
        datetime.combine(cfg.start, datetime.min.time(), tzinfo=UTC),
        datetime.combine(cfg.end + timedelta(days=1), datetime.min.time(), tzinfo=UTC),
        freq="h",
        inclusive="left",
    )
    rng = np.random.default_rng(cfg.seed)
    n = len(hours_utc)
    hour_of_day = np.array([ts.hour for ts in hours_utc])
    day_of_year = np.array([ts.timetuple().tm_yday for ts in hours_utc], dtype=float)
    weekday = np.array([ts.weekday() for ts in hours_utc])
    dunkel = _dunkel_mask(hours_utc, cfg)

    temps = {}
    winds = {}
    rads = {}
    for name, _loc in LOCATIONS.items():
        offset = {"north": -1.0, "central": 0.0, "south": 0.5}[name]
        seasonal = 10.0 - 8.0 * np.cos(2 * math.pi * (day_of_year + 10.0) / 365.0)
        diurnal = 3.0 * np.sin(2 * math.pi * (hour_of_day - 9.0) / 24.0)
        temps[name] = seasonal + offset + diurnal + _ar1(rng, n, 0.9, 1.2) - dunkel * 8.0
        wind_base = 8.5 + 2.0 * np.cos(2 * math.pi * day_of_year / 365.0) + _ar1(rng, n, 0.95, 1.5)
        winds[name] = np.clip(wind_base * (1.0 - 0.85 * dunkel) + dunkel * 2.0, 0.0, 35.0)
        # np.where evaluates both branches, so clip before the fractional power
        # to avoid invalid-value warnings (and NaNs) at night hours.
        daylight = np.clip(np.sin(math.pi * (hour_of_day - 6.0) / 12.0), 0.0, None) ** 1.3
        bell = np.where(
            (hour_of_day >= 6) & (hour_of_day < 18),
            daylight,
            0.0,
        )
        scale = 0.35 + 0.65 * (0.5 - 0.5 * np.cos(2 * math.pi * (day_of_year - 30.0) / 365.0))
        cloud = np.clip(0.7 + _ar1(rng, n, 0.9, 0.15), 0.05, 1.0)
        rads[name] = 900.0 * bell * scale * cloud * (1.0 - 0.88 * dunkel)

    wind_cf_on = np.array(
        [wind_capacity_factor(float(v)) for v in (winds["north"] + winds["central"]) / 2.0]
    )
    wind_cf_off = np.array([wind_capacity_factor(float(v)) for v in winds["north"]])
    solar_cf = np.array(
        [solar_capacity_factor(float(v)) for v in (rads["south"] + rads["central"]) / 2.0]
    )
    wind_on = DE_CAPS_GW["wind_onshore"] * wind_cf_on
    wind_off = DE_CAPS_GW["wind_offshore"] * wind_cf_off
    solar = DE_CAPS_GW["solar"] * solar_cf

    morning = 4.5 * np.exp(-(((hour_of_day - 9.0) / 2.5) ** 2))
    evening = 7.0 * np.exp(-(((hour_of_day - 19.0) / 2.0) ** 2))
    weekend = np.where(weekday == 5, -5.0, np.where(weekday == 6, -8.0, 0.0))
    heat = 0.5 * np.maximum(0.0, 16.0 - temps["central"])
    cool = 0.3 * np.maximum(0.0, temps["central"] - 22.0)
    load = np.clip(
        52.0 + morning + evening + weekend + heat + cool + _ar1(rng, n, 0.8, 0.8), 30.0, 95.0
    )
    load_fc = load + _ar1(rng, n, 0.7, 1.5)
    wind_on_fc = wind_on * (1.0 + _ar1(rng, n, 0.8, 0.06))
    wind_off_fc = wind_off * (1.0 + _ar1(rng, n, 0.8, 0.06))
    solar_fc = solar * (1.0 + _ar1(rng, n, 0.8, 0.08))
    residual = load - wind_on - wind_off - solar
    scarcity = 60.0 / (1.0 + np.exp(-(residual - 55.0) / 3.0))
    price = np.clip(25.0 + 1.1 * residual + scarcity + rng.normal(0.0, 4.0, n), -20.0, 500.0)
    exaa = np.clip(price * (1.0 + rng.normal(0.0, 0.008, n)), -20.0, 500.0)

    frame = pd.DataFrame(
        {
            "valid_time": hours_utc,
            "load": load,
            "load_fc": load_fc,
            "wind_on": wind_on,
            "wind_off": wind_off,
            "solar": solar,
            "wind_on_fc": wind_on_fc,
            "wind_off_fc": wind_off_fc,
            "solar_fc": solar_fc,
            "price": price,
            "exaa": exaa,
            "dunkel": dunkel,
        }
    )
    for name in LOCATIONS:
        frame[f"temp_{name}"] = temps[name]
        frame[f"wind_{name}"] = winds[name]
        frame[f"rad_{name}"] = rads[name]
        frame[f"temp_{name}_d1"] = temps[name] + rng.normal(0.0, 0.8, n)
        frame[f"wind_{name}_d1"] = np.clip(winds[name] + rng.normal(0.0, 0.9, n), 0.0, None)
        frame[f"rad_{name}_d1"] = np.clip(rads[name] + rng.normal(0.0, 30.0, n), 0.0, None)
        frame[f"temp_{name}_d2"] = temps[name] + rng.normal(0.0, 1.5, n)
        frame[f"wind_{name}_d2"] = np.clip(winds[name] + rng.normal(0.0, 1.8, n), 0.0, None)
        frame[f"rad_{name}_d2"] = np.clip(rads[name] + rng.normal(0.0, 60.0, n), 0.0, None)
    return frame


def _ar1(rng: np.random.Generator, n: int, phi: float, sigma: float) -> npt.NDArray[np.float64]:
    noise = rng.normal(0.0, sigma, n)
    out = np.zeros(n)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + noise[i]
    out[0] = noise[0]
    return out


def _dunkel_mask(hours: pd.DatetimeIndex, cfg: SyntheticConfig) -> npt.NDArray[np.float64]:
    start = datetime.combine(cfg.dunkel_start, datetime.min.time(), tzinfo=UTC)
    end = start + timedelta(days=cfg.dunkel_days)
    # Compare against Timestamps (the stubs reject raw datetimes here).
    mask = (hours >= pd.Timestamp(start)) & (hours < pd.Timestamp(end))
    return np.asarray(mask, dtype=float)


def _day_bounds_utc(day: date) -> tuple[datetime, datetime]:
    return delivery_day_bounds_utc(day)


def _bronze_entsoe(
    settings: Settings, cfg: SyntheticConfig, world: pd.DataFrame, kind: str
) -> tuple[int, int]:
    params = {"generator": "synthetic", "seed": str(cfg.seed), "kind": kind}
    partitions = 0
    rows = 0
    day = cfg.start
    while day <= cfg.end:
        start_utc, end_utc = _day_bounds_utc(day)
        window = world[(world["valid_time"] >= start_utc) & (world["valid_time"] < end_utc)]
        if kind == "da_prices":
            as_of = da_prices_as_of(day)
            frames = [
                _points(window, as_of, "price", "price.amount", _price_meta("1", "sdac")),
                _points(window, as_of, "exaa", "price.amount", _price_meta("2", "exaa")),
            ]
        elif kind == "load_a":
            as_of = actuals_as_of(end_utc)
            # Native MW, mirroring ENTSO-E; silver converts to GW.
            frames = [_points(window, as_of, "load", "quantity", SERIES_META, scale=1000.0)]
        elif kind == "load_f":
            as_of = da_forecast_as_of(day)
            frames = [_points(window, as_of, "load_fc", "quantity", SERIES_META, scale=1000.0)]
        elif kind == "ren_f":
            as_of = da_forecast_as_of(day)
            frames = [
                _points(
                    window,
                    as_of,
                    "wind_off_fc",
                    "quantity",
                    _fuel_meta("B18", "A93"),
                    scale=1000.0,
                ),
                _points(
                    window,
                    as_of,
                    "wind_on_fc",
                    "quantity",
                    _fuel_meta("B19", "A93"),
                    scale=1000.0,
                ),
                _points(
                    window, as_of, "solar_fc", "quantity", _fuel_meta("B16", "A94"), scale=1000.0
                ),
            ]
        else:
            as_of = actuals_as_of(end_utc)
            frames = [
                _points(
                    window, as_of, "wind_off", "quantity", _fuel_meta("B18", "A01"), scale=1000.0
                ),
                _points(
                    window, as_of, "wind_on", "quantity", _fuel_meta("B19", "A01"), scale=1000.0
                ),
                _points(window, as_of, "solar", "quantity", _fuel_meta("B16", "A01"), scale=1000.0),
            ]
        facts = pd.concat(frames, ignore_index=True)
        table = {
            "da_prices": "da_prices",
            "load_a": "load_actual",
            "load_f": "load_forecast",
            "ren_f": "wind_solar_forecast",
            "ren_a": "generation_actual",
        }[kind]
        result = write_bronze_partition(
            facts,
            root=settings.bronze_dir,
            source="entsoe",
            table=table,
            partition={"delivery_date": day.isoformat()},
            request_params=params,
        )
        partitions += 1
        rows += result.rows
        day += timedelta(days=1)
    return partitions, rows


def _price_meta(position: str, auction: str) -> str:
    return (
        '{"classificationSequence_AttributeInstanceComponent.position": '
        f'"{position}", "mRID": "synthetic-{auction}", {PRICE_META}}}'
    )


def _fuel_meta(psr: str, business: str) -> str:
    return f'{{"MktPSRType.psrType": "{psr}", "businessType": "{business}", {FUEL_META}}}'


def _points(
    window: pd.DataFrame,
    as_of: datetime,
    column: str,
    value_type: str,
    meta: str,
    *,
    scale: float = 1.0,
) -> pd.DataFrame:
    valid = pd.to_datetime(window["valid_time"], utc=True)
    return pd.DataFrame(
        {
            "valid_time": valid,
            "valid_end": valid + pd.Timedelta(hours=1),
            "as_of_time": pd.Timestamp(as_of),
            "value": window[column].to_numpy(dtype=float) * scale,
            "value_type": value_type,
            "series_metadata": meta,
        }
    )


def _bronze_weather(
    settings: Settings, cfg: SyntheticConfig, world: pd.DataFrame
) -> tuple[int, int]:
    params = {"generator": "synthetic", "seed": str(cfg.seed)}
    partitions = 0
    rows = 0
    day = cfg.start
    while day <= cfg.end:
        day_start = datetime.combine(day, datetime.min.time(), tzinfo=UTC)
        day_end = day_start + timedelta(days=1)
        window = world[(world["valid_time"] >= day_start) & (world["valid_time"] < day_end)]
        records: list[dict[str, object]] = []
        for _, hour in window.iterrows():
            valid = hour["valid_time"]
            for loc in LOCATIONS:
                records.append(_wrow(valid, loc, "temperature_2m", 0, hour[f"temp_{loc}"]))
                records.append(_wrow(valid, loc, "wind_speed_100m", 0, hour[f"wind_{loc}"]))
                records.append(_wrow(valid, loc, "shortwave_radiation", 0, hour[f"rad_{loc}"]))
                records.append(_wrow(valid, loc, "temperature_2m", 1, hour[f"temp_{loc}_d1"]))
                records.append(_wrow(valid, loc, "wind_speed_100m", 1, hour[f"wind_{loc}_d1"]))
                records.append(_wrow(valid, loc, "shortwave_radiation", 1, hour[f"rad_{loc}_d1"]))
                records.append(_wrow(valid, loc, "temperature_2m", 2, hour[f"temp_{loc}_d2"]))
                records.append(_wrow(valid, loc, "wind_speed_100m", 2, hour[f"wind_{loc}_d2"]))
                records.append(_wrow(valid, loc, "shortwave_radiation", 2, hour[f"rad_{loc}_d2"]))
        facts = pd.DataFrame(
            records,
            columns=[
                "valid_time",
                "valid_end",
                "as_of_time",
                "location",
                "variable",
                "lead_days",
                "value",
            ],
        )
        for column in ("valid_time", "valid_end", "as_of_time"):
            facts[column] = pd.to_datetime(facts[column], utc=True)
        result = write_bronze_partition(
            facts,
            root=settings.bronze_dir,
            source="open_meteo",
            table="weather_vintages",
            partition={"valid_date": day.isoformat()},
            request_params=params,
        )
        partitions += 1
        rows += result.rows
        day += timedelta(days=1)
    return partitions, rows


def _wrow(
    valid: datetime, location: str, variable: str, lead: int, value: float
) -> dict[str, object]:
    valid_utc = valid if valid.tzinfo is not None else valid.replace(tzinfo=UTC)
    return {
        "valid_time": valid_utc,
        "valid_end": valid_utc + timedelta(hours=1),
        "as_of_time": valid_utc - timedelta(days=lead),
        "location": location,
        "variable": variable,
        "lead_days": lead,
        "value": float(value),
    }


def _bronze_storage(
    settings: Settings, cfg: SyntheticConfig, world: pd.DataFrame
) -> tuple[int, int]:
    del world
    rng = np.random.default_rng(cfg.seed + 7)
    params = {"generator": "synthetic", "seed": str(cfg.seed)}
    partitions = 0
    rows = 0
    day = cfg.start
    index = 0
    while day <= cfg.end:
        full_de = float(np.clip(88.0 - 0.38 * index + rng.normal(0.0, 0.4), 5.0, 100.0))
        full_eu = float(np.clip(full_de + 4.0 + rng.normal(0.0, 0.3), 5.0, 100.0))
        start_utc, end_utc = gas_day_bounds_utc(day)
        as_of = end_utc + timedelta(hours=24)
        facts = pd.DataFrame(
            {
                "valid_time": pd.to_datetime([start_utc, start_utc], utc=True),
                "valid_end": pd.to_datetime([end_utc, end_utc], utc=True),
                "as_of_time": pd.to_datetime([as_of, as_of], utc=True),
                "gas_day": [day, day],
                "scope": ["country:DE", "eu"],
                "full_pct": [full_de, full_eu],
                "gas_in_storage": [full_de / 100.0 * 240.0, full_eu / 100.0 * 1100.0],
                "working_gas_volume": [240.0, 1100.0],
                "injection": [float(rng.normal(300.0, 150.0)), float(rng.normal(1500.0, 600.0))],
                "withdrawal": [
                    float(rng.normal(4000.0, 800.0)),
                    float(rng.normal(18000.0, 3000.0)),
                ],
            }
        )
        result = write_bronze_partition(
            facts,
            root=settings.bronze_dir,
            source="agsi",
            table="storage",
            partition={"gas_day": day.isoformat()},
            request_params=params,
        )
        partitions += 1
        rows += result.rows
        day += timedelta(days=1)
        index += 1
    return partitions, rows


def _bronze_prices(
    settings: Settings, cfg: SyntheticConfig, world: pd.DataFrame
) -> tuple[int, int]:
    del world
    rng = np.random.default_rng(cfg.seed + 13)
    days = (cfg.end - cfg.start).days + 1
    ttf = np.clip(38.0 + np.cumsum(rng.normal(0.0, 0.7, days)), 15.0, 80.0)
    eua = np.clip(76.0 + np.cumsum(rng.normal(0.0, 0.9, days)), 40.0, 150.0)
    lines = ["date,commodity,price"]
    for offset in range(days):
        day = cfg.start + timedelta(days=offset)
        lines.append(f"{day.isoformat()},TTF,{ttf[offset]:.2f}")
        lines.append(f"{day.isoformat()},EUA,{eua[offset]:.2f}")
    csv_dir = ensure_dir(settings.data_dir / "synthetic")
    csv_path = csv_dir / "ttf_eua.csv"
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = materialize_prices_csv(
        settings=settings,
        provider=CsvPriceProvider(csv_path),
        extra_params={"generator": "synthetic", "seed": str(cfg.seed)},
    )
    return 1, result.rows


def _bronze_proxy(settings: Settings, cfg: SyntheticConfig) -> tuple[int, int]:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = materialize_proxy_prices(
            cfg.start,
            cfg.end,
            settings=settings,
            provider=ProxyPriceProvider(allow_proxy=True),
            extra_params={"generator": "synthetic", "seed": str(cfg.seed)},
        )
    return 1, result.rows


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``python -m ingestion.synthetic --start ... --end ...``."""
    parser = argparse.ArgumentParser(description="Generate deterministic synthetic bronze.")
    parser.add_argument("--start", type=date.fromisoformat, default="2024-01-01")
    parser.add_argument("--end", type=date.fromisoformat, default="2024-01-31")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dunkel-start", type=date.fromisoformat, default="2024-01-15")
    parser.add_argument("--dunkel-days", type=int, default=DEFAULT_DUNKEL_DAYS)
    args = parser.parse_args(argv)
    config = SyntheticConfig(
        start=args.start,
        end=args.end,
        seed=args.seed,
        dunkel_start=args.dunkel_start,
        dunkel_days=args.dunkel_days,
    )
    report = generate_all(config=config)
    print(json.dumps({"tables": report.tables, "seed": report.seed}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
