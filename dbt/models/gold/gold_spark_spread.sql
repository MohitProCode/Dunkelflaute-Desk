-- Clean spark spread (descriptive, post-hoc): hourly SDAC price minus the
-- short-run cost of a gas plant burning daily TTF and EUA closes.
--
--   spark = power - ttf / eta - ef * eua
--
-- Units: power EUR/MWh_e, ttf EUR/MWh_th, eta in (0, 1) MWh_e/MWh_th,
-- eua EUR/tCO2, ef in tCO2/MWh_e. Defaults eta=0.55, ef=0.37 via dbt vars.
-- Same-day closes (descriptive mart, not decision-time features).
-- CSV-fed only; the proxy variant lives in gold_spark_spread_proxy.

with
hourly as (
    select
        hour_utc,
        da_price_eur_mwh,
        cast(hour_utc at time zone 'UTC' as date) as price_day
    from {{ ref('gold_hourly') }}
),
daily as (
    select
        gas_day,
        ttf_eur_mwh,
        eua_eur_t
    from {{ ref('gold_fundamentals_daily') }}
)
select
    h.hour_utc,
    h.da_price_eur_mwh,
    d.ttf_eur_mwh,
    d.eua_eur_t,
    {{ var("eta") }} as eta,
    {{ var("ef") }} as ef,
    h.da_price_eur_mwh - d.ttf_eur_mwh / {{ var("eta") }} - {{ var("ef") }} * d.eua_eur_t
        as spark_eur_mwh,
    'CSV' as price_provenance
from hourly h
left join daily d on d.gas_day = h.price_day
