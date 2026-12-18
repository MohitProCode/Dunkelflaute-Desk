-- Grain: one UTC hour. Power in GW, prices in EUR/MWh.
-- Sub-hourly intervals average into the hour (mean MW); fuels sum within it.
-- Hour bucketing uses epoch math, which is session-timezone-proof (DuckDB
-- date_trunc on timestamptz follows the session TimeZone).
-- Generation sums production (direction = 'in') only, never the consumption
-- leg; residual_gw = load - wind - solar (actuals); residual_fc_gw likewise.
-- Per-column as_of preserves knowability: prices at the gate, forecasts at
-- publication, actuals after the revision embargo.

with
load_h as (
    select
        to_timestamp((epoch(valid_time)::bigint // 3600) * 3600) as hour_utc,
        avg(load_gw) as load_gw,
        max(as_of_time) as actuals_as_of
    from {{ ref('silver_entsoe_load_actual') }}
    group by 1
),
gen_fuel_h as (
    -- Average sub-hourly intervals within (hour, fuel) FIRST: summing raw
    -- quarter-hours would quadruple every fuel (a live-data-only trap;
    -- hourly synthetic bronze never exposed it).
    select
        to_timestamp((epoch(valid_time)::bigint // 3600) * 3600) as hour_utc,
        fuel,
        avg(value_gw) as value_gw,
        max(as_of_time) as gen_as_of
    from {{ ref('silver_entsoe_generation_actual') }}
    where direction = 'in'
    group by 1, 2
),
gen_h as (
    select
        hour_utc,
        sum(case when fuel in ('B18', 'B19') then value_gw else 0 end) as wind_gw,
        sum(case when fuel = 'B16' then value_gw else 0 end) as solar_gw,
        max(gen_as_of) as gen_as_of
    from gen_fuel_h
    group by 1
),
load_fc_h as (
    select
        to_timestamp((epoch(valid_time)::bigint // 3600) * 3600) as hour_utc,
        avg(load_fc_gw) as load_fc_gw,
        max(as_of_time) as fc_as_of
    from {{ ref('silver_entsoe_load_forecast') }}
    group by 1
),
ren_fuel_fc_h as (
    -- Same per-fuel hourly averaging as generation (see gen_fuel_h).
    select
        to_timestamp((epoch(valid_time)::bigint // 3600) * 3600) as hour_utc,
        fuel,
        avg(value_gw) as value_gw,
        max(as_of_time) as ren_fc_as_of
    from {{ ref('silver_entsoe_wind_solar_forecast') }}
    where direction = 'in'
    group by 1, 2
),
ren_fc_h as (
    select
        hour_utc,
        sum(case when fuel in ('B18', 'B19') then value_gw else 0 end) as wind_fc_gw,
        sum(case when fuel = 'B16' then value_gw else 0 end) as solar_fc_gw,
        max(ren_fc_as_of) as ren_fc_as_of
    from ren_fuel_fc_h
    group by 1
),
price_h as (
    select
        to_timestamp((epoch(valid_time)::bigint // 3600) * 3600) as hour_utc,
        avg(price_eur_mwh) as da_price_eur_mwh,
        max(as_of_time) as price_as_of
    from {{ ref('silver_entsoe_da_prices') }}
    where auction_position = '1'
    group by 1
),
hours as (
    select hour_utc from load_h
    union
    select hour_utc from gen_h
    union
    select hour_utc from load_fc_h
    union
    select hour_utc from ren_fc_h
    union
    select hour_utc from price_h
)
select
    h.hour_utc,
    l.load_gw,
    g.wind_gw,
    g.solar_gw,
    l.load_gw - coalesce(g.wind_gw, 0) - coalesce(g.solar_gw, 0) as residual_gw,
    lf.load_fc_gw,
    rf.wind_fc_gw,
    rf.solar_fc_gw,
    lf.load_fc_gw - coalesce(rf.wind_fc_gw, 0) - coalesce(rf.solar_fc_gw, 0)
        as residual_fc_gw,
    p.da_price_eur_mwh,
    p.price_as_of,
    lf.fc_as_of as forecast_as_of,
    l.actuals_as_of
from hours h
left join load_h l on h.hour_utc = l.hour_utc
left join gen_h g on h.hour_utc = g.hour_utc
left join load_fc_h lf on h.hour_utc = lf.hour_utc
left join ren_fc_h rf on h.hour_utc = rf.hour_utc
left join price_h p on h.hour_utc = p.hour_utc
