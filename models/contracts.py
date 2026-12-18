"""Pandera data contracts at the silver boundary.

Each silver table has a DataFrameModel checking nullability, plausible ranges,
and membership. :func:`split_quarantine` validates a frame and splits it into
valid rows plus quarantined rows carrying ``reason_code``/``reason_detail``;
nothing is ever dropped silently. dbt schema tests separately enforce key
uniqueness; these contracts enforce value plausibility.
"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import pandas as pd
import pandera.pandas as pa
import pyarrow as pa_arrow
import pyarrow.parquet as pq
from pandera.typing import Series

__all__ = [
    "GENERATION_FUELS",
    "TABLE_SCHEMAS",
    "DaPricesContract",
    "GasStorageContract",
    "GenerationActualContract",
    "LoadActualContract",
    "LoadForecastContract",
    "TtfEuaContract",
    "TtfEuaProxyContract",
    "WeatherVintagesContract",
    "WindSolarForecastContract",
    "split_quarantine",
    "write_quarantine",
]

#: tz-aware UTC datetime annotation. The string form is what pandera parses;
#: the ignore silences mypy, which cannot resolve numpy dtype expressions.
UTCDateTime = Series["datetime64[ns, UTC]"]  # type: ignore[name-defined]


class _SilverBase(pa.DataFrameModel):
    class Config:
        strict = True
        coerce = False


class DaPricesContract(_SilverBase):
    """Silver ENTSO-E day-ahead prices (both auction series)."""

    valid_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    valid_end: UTCDateTime = pa.Field(nullable=False, coerce=True)
    as_of_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    price_eur_mwh: Series[float] = pa.Field(nullable=False, ge=-1000.0, le=5000.0)
    value_type: Series[str] = pa.Field(nullable=False, isin=["price.amount"])
    auction_position: Series[str] = pa.Field(nullable=False, isin=["1", "2"])
    series_metadata: Series[str] = pa.Field(nullable=False)
    bkey: Series[str] = pa.Field(nullable=False)


class LoadActualContract(_SilverBase):
    """Silver realised total load in GW."""

    valid_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    valid_end: UTCDateTime = pa.Field(nullable=False, coerce=True)
    as_of_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    load_gw: Series[float] = pa.Field(nullable=False, ge=20.0, le=100.0)
    value_type: Series[str] = pa.Field(nullable=False, isin=["quantity"])
    series_metadata: Series[str] = pa.Field(nullable=False)
    bkey: Series[str] = pa.Field(nullable=False)


class LoadForecastContract(_SilverBase):
    """Silver day-ahead load forecast in GW."""

    valid_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    valid_end: UTCDateTime = pa.Field(nullable=False, coerce=True)
    as_of_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    load_fc_gw: Series[float] = pa.Field(nullable=False, ge=20.0, le=100.0)
    value_type: Series[str] = pa.Field(nullable=False, isin=["quantity"])
    series_metadata: Series[str] = pa.Field(nullable=False)
    bkey: Series[str] = pa.Field(nullable=False)


class WindSolarForecastContract(_SilverBase):
    """Silver day-ahead wind/solar forecast in GW per fuel."""

    valid_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    valid_end: UTCDateTime = pa.Field(nullable=False, coerce=True)
    as_of_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    value_gw: Series[float] = pa.Field(nullable=False, ge=0.0, le=100.0)
    value_type: Series[str] = pa.Field(nullable=False, isin=["quantity"])
    fuel: Series[str] = pa.Field(nullable=False, isin=["B16", "B18", "B19"])
    direction: Series[str] = pa.Field(nullable=False, isin=["in", "out"])
    series_metadata: Series[str] = pa.Field(nullable=False)
    bkey: Series[str] = pa.Field(nullable=False)


#: Full A75 psrType enumeration observed for DE-LU (Dec 2024 - Dec 2026).
GENERATION_FUELS = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B09",
    "B10",
    "B11",
    "B12",
    "B15",
    "B16",
    "B17",
    "B18",
    "B19",
    "B20",
)


class GenerationActualContract(_SilverBase):
    """Silver realised generation in GW per fuel (all A75 fuels)."""

    valid_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    valid_end: UTCDateTime = pa.Field(nullable=False, coerce=True)
    as_of_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    value_gw: Series[float] = pa.Field(nullable=False, ge=0.0, le=100.0)
    value_type: Series[str] = pa.Field(nullable=False, isin=["quantity"])
    fuel: Series[str] = pa.Field(nullable=False, isin=list(GENERATION_FUELS))
    direction: Series[str] = pa.Field(nullable=False, isin=["in", "out"])
    series_metadata: Series[str] = pa.Field(nullable=False)
    bkey: Series[str] = pa.Field(nullable=False)


class WeatherVintagesContract(_SilverBase):
    """Silver weather vintages (value nullable: API nulls ride through)."""

    valid_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    valid_end: UTCDateTime = pa.Field(nullable=False, coerce=True)
    as_of_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    location: Series[str] = pa.Field(nullable=False)
    variable: Series[str] = pa.Field(
        nullable=False, isin=["temperature_2m", "wind_speed_100m", "shortwave_radiation"]
    )
    lead_days: Series[int] = pa.Field(nullable=False, coerce=True, isin=[0, 1, 2])
    value: Series[float] = pa.Field(nullable=True, ge=-60.0, le=1500.0)
    unit: Series[str] = pa.Field(nullable=False, isin=["celsius", "ms", "W/m2"])
    bkey: Series[str] = pa.Field(nullable=False)


class GasStorageContract(_SilverBase):
    """Silver gas storage (fill percent trusted; volumes carried verbatim)."""

    valid_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    valid_end: UTCDateTime = pa.Field(nullable=False, coerce=True)
    as_of_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    gas_day: Series[object] = pa.Field(nullable=False)
    scope: Series[str] = pa.Field(nullable=False, isin=["country:DE", "eu"])
    full_pct: Series[float] = pa.Field(nullable=False, ge=0.0, le=100.0)
    gas_in_storage: Series[float] = pa.Field(nullable=True, ge=0.0)
    working_gas_volume: Series[float] = pa.Field(nullable=True, ge=0.0)
    injection: Series[float] = pa.Field(nullable=True, ge=0.0)
    withdrawal: Series[float] = pa.Field(nullable=True, ge=0.0)
    bkey: Series[str] = pa.Field(nullable=False)


class TtfEuaContract(_SilverBase):
    """Silver CSV-fed TTF/EUA prices."""

    valid_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    as_of_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    commodity: Series[str] = pa.Field(nullable=False, isin=["TTF", "EUA"])
    price: Series[float] = pa.Field(nullable=False, ge=0.0, le=500.0)
    currency: Series[str] = pa.Field(nullable=False, isin=["EUR"])
    unit: Series[str] = pa.Field(nullable=False)
    provenance: Series[str] = pa.Field(nullable=False, isin=["CSV"])
    bkey: Series[str] = pa.Field(nullable=False)


class TtfEuaProxyContract(_SilverBase):
    """Silver proxy TTF/EUA prices (plumbing only)."""

    valid_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    as_of_time: UTCDateTime = pa.Field(nullable=False, coerce=True)
    commodity: Series[str] = pa.Field(nullable=False, isin=["TTF", "EUA"])
    price: Series[float] = pa.Field(nullable=False, ge=0.0, le=500.0)
    currency: Series[str] = pa.Field(nullable=False, isin=["EUR"])
    unit: Series[str] = pa.Field(nullable=False)
    provenance: Series[str] = pa.Field(nullable=False, isin=["PROXY_CONSTANT"])
    bkey: Series[str] = pa.Field(nullable=False)


TABLE_SCHEMAS: dict[str, type[pa.DataFrameModel]] = {
    "silver_entsoe_da_prices": DaPricesContract,
    "silver_entsoe_load_actual": LoadActualContract,
    "silver_entsoe_load_forecast": LoadForecastContract,
    "silver_entsoe_wind_solar_forecast": WindSolarForecastContract,
    "silver_entsoe_generation_actual": GenerationActualContract,
    "silver_weather_vintages": WeatherVintagesContract,
    "silver_gas_storage": GasStorageContract,
    "silver_ttf_eua": TtfEuaContract,
    "silver_ttf_eua_proxy": TtfEuaProxyContract,
}


def split_quarantine(
    df: pd.DataFrame, schema: type[pa.DataFrameModel]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate ``df`` and split it into (valid, quarantined) rows.

    Quarantined rows keep all original columns plus ``reason_code``
    (``column:check`` pairs) and ``reason_detail`` (offending values).
    Systemic failures (missing columns) quarantine the whole frame.
    """
    work = df.reset_index(drop=True)
    if work.empty:
        empty_bad = work.copy()
        empty_bad["reason_code"] = pd.Series([], dtype="object")
        empty_bad["reason_detail"] = pd.Series([], dtype="object")
        return work, empty_bad
    try:
        schema.validate(work, lazy=True)
    except pa.errors.SchemaErrors as exc:
        return _split_from_failure_cases(work, exc.failure_cases)
    except pa.errors.SchemaError as exc:
        bad = work.copy()
        bad["reason_code"] = "schema_error"
        bad["reason_detail"] = str(exc)[:300]
        return work.iloc[0:0], bad
    good = work.copy()
    bad = work.iloc[0:0].copy()
    bad["reason_code"] = pd.Series([], dtype="object")
    bad["reason_detail"] = pd.Series([], dtype="object")
    return good, bad


def _split_from_failure_cases(
    work: pd.DataFrame, cases: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    codes: dict[int, list[str]] = {}
    details: dict[int, list[str]] = {}
    systemic: list[str] = []
    for _, row in cases.iterrows():
        case = row.to_dict()
        label = case.get("index")
        code = f"{case.get('column')}:{case.get('check')}"
        detail = str(case.get("failure_case"))[:80]
        if label is None or (isinstance(label, float) and pd.isna(label)):
            systemic.append(code)
            continue
        try:
            position = int(label)
        except (TypeError, ValueError):
            systemic.append(code)
            continue
        codes.setdefault(position, []).append(code)
        details.setdefault(position, []).append(detail)
    if systemic:
        bad = work.copy()
        bad["reason_code"] = ";".join(sorted(set(systemic)))[:500]
        bad["reason_detail"] = ""
        return work.iloc[0:0], bad
    bad_positions = sorted(position for position in codes if 0 <= position < len(work))
    bad = work.iloc[bad_positions].copy()
    bad["reason_code"] = [";".join(codes[position])[:500] for position in bad_positions]
    bad["reason_detail"] = [";".join(details[position])[:500] for position in bad_positions]
    good = work.drop(index=bad_positions).reset_index(drop=True)
    return good, bad.reset_index(drop=True)


def write_quarantine(df: pd.DataFrame, *, root: Path, table: str, run_date: date) -> Path:
    """Write quarantined rows to ``root/<table>/run_date=.../data.parquet`` + meta."""
    directory = root / table / f"run_date={run_date.isoformat()}"
    directory.mkdir(parents=True, exist_ok=True)
    arrow_table = pa_arrow.Table.from_pandas(df.reset_index(drop=True), preserve_index=False)
    with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as handle:
        tmp_path = Path(handle.name)
    try:
        pq.write_table(arrow_table, tmp_path, compression="snappy", version="2.6")
        os.replace(tmp_path, directory / "data.parquet")
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    reasons: dict[str, int] = {}
    if "reason_code" in df.columns:
        for code in df["reason_code"].tolist():
            reasons[str(code)] = reasons.get(str(code), 0) + 1
    meta: dict[str, Any] = {
        "table": table,
        "run_date": run_date.isoformat(),
        "rows": len(df),
        "reasons": reasons,
    }
    (directory / "_meta.json").write_text(json.dumps(meta, sort_keys=True, indent=2))
    return directory / "data.parquet"
