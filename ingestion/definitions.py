"""Dagster Definitions: the deployable object (``dagster dev -m ingestion.definitions``)."""

from __future__ import annotations

from dagster import Definitions

from ingestion.assets import (
    agsi_storage_bronze,
    agsi_storage_fresh,
    bronze_daily_job,
    bronze_daily_schedule,
    entsoe_da_prices_bronze,
    entsoe_da_prices_fresh,
    entsoe_generation_actual_bronze,
    entsoe_generation_actual_fresh,
    entsoe_load_actual_bronze,
    entsoe_load_actual_fresh,
    entsoe_load_forecast_bronze,
    entsoe_load_forecast_fresh,
    entsoe_wind_solar_forecast_bronze,
    entsoe_wind_solar_forecast_fresh,
    open_meteo_weather_bronze,
    open_meteo_weather_fresh,
    prices_csv_bronze,
    proxy_prices_bronze,
)

__all__ = ["defs"]

defs = Definitions(
    assets=[
        entsoe_da_prices_bronze,
        entsoe_load_actual_bronze,
        entsoe_load_forecast_bronze,
        entsoe_wind_solar_forecast_bronze,
        entsoe_generation_actual_bronze,
        open_meteo_weather_bronze,
        agsi_storage_bronze,
        prices_csv_bronze,
        proxy_prices_bronze,
    ],
    asset_checks=[
        entsoe_da_prices_fresh,
        entsoe_load_actual_fresh,
        entsoe_load_forecast_fresh,
        entsoe_wind_solar_forecast_fresh,
        entsoe_generation_actual_fresh,
        open_meteo_weather_fresh,
        agsi_storage_fresh,
    ],
    jobs=[bronze_daily_job],
    schedules=[bronze_daily_schedule],
)
