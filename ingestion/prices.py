"""Pluggable TTF/EUA price providers.

Free access to TTF gas and EUA carbon prices is limited (see LIMITATIONS.md), so
the pipeline accepts prices from two providers behind one interface:

* :class:`CsvPriceProvider`: loads a user-supplied CSV (e.g. a licensed
  EEX/ICE extract). Expected columns: ``date,commodity,price`` with optional
  ``currency,unit``.
* :class:`ProxyPriceProvider`: deterministic constant stand-ins that exist only
  so the pipeline runs end-to-end without licensed data. Every value carries
  ``provenance="PROXY_CONSTANT"``, the provider refuses to run unless
  explicitly enabled, and it warns on every call. Proxy-fed PnL is meaningless.

Both emit daily rows with ``valid_time`` at the UTC midnight opening the price
day and ``as_of_time`` one day later (close-of-day knowability assumption).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from datetime import time as dt_time
from pathlib import Path
from typing import Protocol

import pandas as pd

__all__ = [
    "COMMODITIES",
    "CsvPriceProvider",
    "PriceProvider",
    "PriceProviderError",
    "ProxyNotAllowedError",
    "ProxyPriceProvider",
]

COMMODITIES = ("TTF", "EUA")
PROVENANCE_CSV = "CSV"
PROVENANCE_PROXY = "PROXY_CONSTANT"
DEFAULT_CURRENCY = "EUR"
DEFAULT_UNITS = {"TTF": "EUR/MWh", "EUA": "EUR/tCO2"}
PRICE_COLUMNS = ("valid_time", "as_of_time", "commodity", "price", "currency", "unit", "provenance")


class PriceProvider(Protocol):
    """Daily TTF/EUA price source."""

    @property
    def name(self) -> str:
        """Human-readable provider identity (recorded in bronze metadata)."""
        ...

    @property
    def is_proxy(self) -> bool:
        """True for non-market stand-ins; must propagate to gold provenance."""
        ...

    def get_prices(self, start: date | None, end: date | None) -> pd.DataFrame:
        """Return prices for the inclusive ``[start, end]`` range.

        ``None`` bounds mean unbounded (CSV only; the proxy requires explicit
        bounds). Columns: ``valid_time``/``as_of_time`` (UTC), ``commodity``,
        ``price``, ``currency``, ``unit``, ``provenance``.
        """
        ...


class PriceProviderError(Exception):
    """Missing file, malformed rows, or invalid bounds."""


class ProxyNotAllowedError(PriceProviderError):
    """Proxy prices were requested without the explicit opt-in."""


@dataclass(frozen=True)
class CsvPriceProvider:
    """Loads daily TTF/EUA prices from a CSV file."""

    path: Path

    @property
    def name(self) -> str:
        return f"csv:{self.path}"

    @property
    def is_proxy(self) -> bool:
        return False

    def get_prices(self, start: date | None, end: date | None) -> pd.DataFrame:
        """Load, validate, and bound the CSV rows (see module docstring)."""
        if start is not None and end is not None and end < start:
            raise ValueError("end must not be before start")
        if not self.path.is_file():
            raise PriceProviderError(f"price CSV not found: {self.path} (set DDESK_PRICE_CSV_PATH)")
        try:
            raw = pd.read_csv(self.path)
        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
            OSError,
        ) as exc:
            raise PriceProviderError(f"cannot read price CSV {self.path}: {exc}") from exc
        missing = {"date", "commodity", "price"} - set(raw.columns)
        if missing:
            raise PriceProviderError(
                f"price CSV lacks columns {sorted(missing)} (need date,commodity,price)"
            )
        days = _parse_days(raw)
        commodities = _parse_commodities(raw)
        prices = _parse_prices(raw)
        currencies = _parse_optional_text(raw, "currency", DEFAULT_CURRENCY)
        units = _parse_units(raw, commodities)
        frame = pd.DataFrame(
            {
                "day": days,
                "commodity": commodities,
                "price": prices,
                "currency": currencies,
                "unit": units,
            }
        )
        duplicates = frame[frame.duplicated(subset=["day", "commodity"])]
        if not duplicates.empty:
            keys = sorted(
                f"{row.day} {row.commodity}" for row in duplicates.itertuples(index=False)
            )
            raise PriceProviderError(f"price CSV has duplicated rows: {keys[:5]}")
        if start is not None:
            frame = frame[frame["day"] >= start]
        if end is not None:
            frame = frame[frame["day"] <= end]
        valid = pd.to_datetime(frame["day"], utc=True)
        return pd.DataFrame(
            {
                "valid_time": valid,
                "as_of_time": valid + pd.Timedelta(days=1),
                "commodity": frame["commodity"].to_numpy(),
                "price": frame["price"].to_numpy(),
                "currency": frame["currency"].to_numpy(),
                "unit": frame["unit"].to_numpy(),
                "provenance": PROVENANCE_CSV,
            }
        ).sort_values(["valid_time", "commodity"], ignore_index=True)


@dataclass(frozen=True)
class ProxyPriceProvider:
    """Constant, explicitly labeled TTF/EUA stand-ins (never tradable)."""

    ttf_eur_per_mwh: float = 40.0
    eua_eur_per_t: float = 80.0
    allow_proxy: bool = False

    def __post_init__(self) -> None:
        for label, value in (
            ("ttf_eur_per_mwh", self.ttf_eur_per_mwh),
            ("eua_eur_per_t", self.eua_eur_per_t),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{label} must be a positive finite number")

    @property
    def name(self) -> str:
        return "proxy-constant"

    @property
    def is_proxy(self) -> bool:
        return True

    def get_prices(self, start: date | None, end: date | None) -> pd.DataFrame:
        """Generate constant prices for every calendar day in ``[start, end]``."""
        if not self.allow_proxy:
            raise ProxyNotAllowedError(
                "proxy prices are disabled: set DDESK_ALLOW_PROXY_PRICES=true to opt in "
                "(see LIMITATIONS.md)"
            )
        if start is None or end is None:
            raise ValueError("proxy prices require explicit start/end bounds")
        if end < start:
            raise ValueError("end must not be before start")
        warnings.warn(
            "using PROXY_CONSTANT TTF/EUA prices: pipeline plumbing only, not tradable",
            UserWarning,
            stacklevel=2,
        )
        days = [start + timedelta(days=offset) for offset in range((end - start).days + 1)]
        rows: list[dict[str, object]] = []
        for day in days:
            valid = datetime.combine(day, dt_time.min, tzinfo=timezone.utc)
            as_of = valid + timedelta(days=1)
            rows.append(_proxy_row(valid, as_of, "TTF", float(self.ttf_eur_per_mwh)))
            rows.append(_proxy_row(valid, as_of, "EUA", float(self.eua_eur_per_t)))
        frame = pd.DataFrame(rows, columns=list(PRICE_COLUMNS))
        frame["valid_time"] = pd.to_datetime(frame["valid_time"], utc=True)
        frame["as_of_time"] = pd.to_datetime(frame["as_of_time"], utc=True)
        return frame


def _proxy_row(valid: datetime, as_of: datetime, commodity: str, price: float) -> dict[str, object]:
    return {
        "valid_time": valid,
        "as_of_time": as_of,
        "commodity": commodity,
        "price": price,
        "currency": DEFAULT_CURRENCY,
        "unit": DEFAULT_UNITS[commodity],
        "provenance": PROVENANCE_PROXY,
    }


def _parse_days(raw: pd.DataFrame) -> pd.Series:
    parsed = pd.to_datetime(raw["date"], errors="coerce", utc=True)
    bad = raw.loc[parsed.isna(), "date"].tolist()
    if bad:
        raise PriceProviderError(f"price CSV has unparseable dates: {bad[:5]}")
    return parsed.dt.date


def _parse_commodities(raw: pd.DataFrame) -> pd.Series:
    commodities = raw["commodity"].astype(str).str.strip().str.upper()
    unknown = sorted(set(commodities) - set(COMMODITIES))
    if unknown:
        raise PriceProviderError(
            f"price CSV has unknown commodities {unknown} (expected {list(COMMODITIES)})"
        )
    return commodities


def _parse_prices(raw: pd.DataFrame) -> pd.Series:
    prices = pd.to_numeric(raw["price"], errors="coerce")
    bad = raw.loc[~prices.ge(0).fillna(False)]
    if not bad.empty:
        samples = [
            f"{day} {comm}"
            for day, comm in zip(
                bad["date"].tolist()[:5], bad["commodity"].tolist()[:5], strict=True
            )
        ]
        raise PriceProviderError(
            f"price CSV has missing/negative prices at rows: {samples} (prices must be >= 0)"
        )
    return prices


def _parse_optional_text(raw: pd.DataFrame, column: str, default: str) -> pd.Series:
    if column not in raw.columns:
        return pd.Series([default] * len(raw), index=raw.index)
    values = raw[column].astype(str).str.strip()
    blanks = values == ""
    if bool(blanks.any()):
        raise PriceProviderError(f"price CSV column {column!r} has blank entries")
    return values


def _parse_units(raw: pd.DataFrame, commodities: pd.Series) -> pd.Series:
    if "unit" not in raw.columns:
        return commodities.map(DEFAULT_UNITS)
    values = raw["unit"].astype(str).str.strip()
    if bool((values == "").any()):
        raise PriceProviderError("price CSV column 'unit' has blank entries")
    return values
