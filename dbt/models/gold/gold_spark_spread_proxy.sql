-- Proxy-fed spark spread (plumbing only, never tradable). Same math as
-- gold_spark_spread with PROXY_CONSTANT TTF/EUA. Physically separate so proxy
-- values cannot leak into market-fed analysis.
-- Disabled in live builds (enable_proxy=false).

{{ config(enabled=var("enable_proxy", true)) }}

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
        cast(valid_time at time zone 'UTC' as date) as price_day,
        max(case when commodity = 'TTF' then price end) as ttf_eur_mwh,
        max(case when commodity = 'EUA' then price end) as eua_eur_t
    from {{ ref('silver_ttf_eua_proxy') }}
    group by 1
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
    'PROXY_CONSTANT' as price_provenance
from hourly h
left join daily d on d.price_day = h.price_day
