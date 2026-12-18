"""Tests for ingestion.prices: CSV loading, validation, and the proxy gate."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from ingestion.prices import (
    CsvPriceProvider,
    PriceProviderError,
    ProxyNotAllowedError,
    ProxyPriceProvider,
)

VALID_CSV = """date,commodity,price
2025-01-02,ttf,42.5
2025-01-02,EUA,78.1
2025-01-03,TTF,43.0
"""


def _csv_file(tmp_path: Path, content: str = VALID_CSV) -> Path:
    path = tmp_path / "prices.csv"
    path.write_text(content)
    return path


def test_csv_happy_path_with_defaults(tmp_path: Path) -> None:
    frame = CsvPriceProvider(_csv_file(tmp_path)).get_prices(None, None)
    assert frame["commodity"].tolist() == ["EUA", "TTF", "TTF"]
    assert frame["price"].tolist() == [78.1, 42.5, 43.0]
    assert set(frame["currency"]) == {"EUR"}
    assert set(frame["provenance"]) == {"CSV"}
    ttf_units = frame[frame["commodity"] == "TTF"]["unit"].tolist()
    eua_units = frame[frame["commodity"] == "EUA"]["unit"].tolist()
    assert set(ttf_units) == {"EUR/MWh"}
    assert set(eua_units) == {"EUR/tCO2"}
    assert frame["valid_time"].tolist() == [
        pd.Timestamp("2025-01-02", tz="UTC"),
        pd.Timestamp("2025-01-02", tz="UTC"),
        pd.Timestamp("2025-01-03", tz="UTC"),
    ]
    assert (frame["as_of_time"] == frame["valid_time"] + pd.Timedelta(days=1)).all()


def test_csv_explicit_currency_unit_respected(tmp_path: Path) -> None:
    content = "date,commodity,price,currency,unit\n2025-01-02,TTF,42.5,EUR,EUR/MWh_th\n"
    frame = CsvPriceProvider(_csv_file(tmp_path, content)).get_prices(None, None)
    assert frame["unit"].tolist() == ["EUR/MWh_th"]


def test_csv_bounds_filter_inclusively(tmp_path: Path) -> None:
    provider = CsvPriceProvider(_csv_file(tmp_path))
    frame = provider.get_prices(date(2025, 1, 3), date(2025, 1, 3))
    assert len(frame) == 1
    assert provider.get_prices(date(2026, 1, 1), None).empty
    with pytest.raises(ValueError, match="end must not be before start"):
        provider.get_prices(date(2025, 1, 3), date(2025, 1, 2))


def test_csv_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(PriceProviderError, match="DDESK_PRICE_CSV_PATH"):
        CsvPriceProvider(tmp_path / "absent.csv").get_prices(None, None)


def test_csv_malformed_content_raises(tmp_path: Path) -> None:
    with pytest.raises(PriceProviderError, match="lacks columns"):
        CsvPriceProvider(_csv_file(tmp_path, "day,fuel,cost\n2025-01-02,TTF,1\n")).get_prices(
            None, None
        )
    with pytest.raises(PriceProviderError, match="unparseable dates"):
        CsvPriceProvider(_csv_file(tmp_path, "date,commodity,price\nsomeday,TTF,1\n")).get_prices(
            None, None
        )
    with pytest.raises(PriceProviderError, match="unknown commodities"):
        content = "date,commodity,price\n2025-01-02,COAL,1\n"
        CsvPriceProvider(_csv_file(tmp_path, content)).get_prices(None, None)
    with pytest.raises(PriceProviderError, match="missing/negative prices"):
        content = "date,commodity,price\n2025-01-02,TTF,-5\n"
        CsvPriceProvider(_csv_file(tmp_path, content)).get_prices(None, None)
    duplicated = "date,commodity,price\n2025-01-02,TTF,1\n2025-01-02,ttf,2\n"
    with pytest.raises(PriceProviderError, match="duplicated rows"):
        CsvPriceProvider(_csv_file(tmp_path, duplicated)).get_prices(None, None)
    blank_unit = "date,commodity,price,unit\n2025-01-02,TTF,1, \n"
    with pytest.raises(PriceProviderError, match="blank entries"):
        CsvPriceProvider(_csv_file(tmp_path, blank_unit)).get_prices(None, None)
    with pytest.raises(PriceProviderError, match="cannot read"):
        CsvPriceProvider(_csv_file(tmp_path, "")).get_prices(None, None)


def test_provider_identities(tmp_path: Path) -> None:
    csv = CsvPriceProvider(_csv_file(tmp_path))
    assert csv.is_proxy is False
    assert csv.name.startswith("csv:")
    proxy = ProxyPriceProvider(allow_proxy=True)
    assert proxy.is_proxy is True
    assert proxy.name == "proxy-constant"


def test_proxy_requires_opt_in() -> None:
    with pytest.raises(ProxyNotAllowedError, match="DDESK_ALLOW_PROXY_PRICES"):
        ProxyPriceProvider().get_prices(date(2025, 1, 2), date(2025, 1, 3))


def test_proxy_generates_bounded_labeled_constants() -> None:
    with pytest.warns(UserWarning, match="PROXY_CONSTANT"):
        frame = ProxyPriceProvider(
            ttf_eur_per_mwh=40.0, eua_eur_per_t=80.0, allow_proxy=True
        ).get_prices(date(2025, 1, 2), date(2025, 1, 3))
    assert len(frame) == 4
    assert frame["price"].tolist() == [40.0, 80.0, 40.0, 80.0]
    assert set(frame["provenance"]) == {"PROXY_CONSTANT"}
    assert (frame["as_of_time"] == frame["valid_time"] + pd.Timedelta(days=1)).all()


def test_proxy_validates_bounds_and_constants() -> None:
    proxy = ProxyPriceProvider(allow_proxy=True)
    with pytest.raises(ValueError, match="explicit start/end"):
        proxy.get_prices(None, date(2025, 1, 3))
    with pytest.raises(ValueError, match="end must not be before start"):
        proxy.get_prices(date(2025, 1, 3), date(2025, 1, 2))
    with pytest.raises(ValueError, match="positive finite"):
        ProxyPriceProvider(ttf_eur_per_mwh=0.0, allow_proxy=True)
    with pytest.raises(ValueError, match="positive finite"):
        ProxyPriceProvider(eua_eur_per_t=float("nan"), allow_proxy=True)
