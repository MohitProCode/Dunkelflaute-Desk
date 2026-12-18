-- Singular plausibility test for gold_hourly: fails when German power
-- physics leave credible bands (e.g. a grain bug summing sub-hourly
-- intervals instead of averaging them, which quadruples wind/solar).
-- Bounds are wide on purpose: tripwire, not a forecast.

select hour_utc, 'residual_gw' as column_name, residual_gw as value
from {{ ref('gold_hourly') }}
where residual_gw is not null and (residual_gw < -120 or residual_gw > 100)

union all

select hour_utc, 'load_gw', load_gw
from {{ ref('gold_hourly') }}
where load_gw is not null and (load_gw < 20 or load_gw > 100)

union all

select hour_utc, 'wind_gw', wind_gw
from {{ ref('gold_hourly') }}
where wind_gw is not null and (wind_gw < 0 or wind_gw > 100)

union all

select hour_utc, 'solar_gw', solar_gw
from {{ ref('gold_hourly') }}
where solar_gw is not null and (solar_gw < 0 or solar_gw > 100)

union all

select hour_utc, 'da_price_eur_mwh', da_price_eur_mwh
from {{ ref('gold_hourly') }}
where da_price_eur_mwh is not null
  and (da_price_eur_mwh < -1000 or da_price_eur_mwh > 5000)
