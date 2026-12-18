-- Grain: one gas day. Storage fill plus daily TTF/EUA closes.
-- UTC-date derivation uses AT TIME ZONE (session-timezone-proof).

with
storage as (
    select
        gas_day,
        max(case when scope = 'country:DE' then full_pct end) as de_full_pct,
        max(case when scope = 'eu' then full_pct end) as eu_full_pct,
        max(as_of_time) as storage_as_of
    from {{ ref('silver_gas_storage') }}
    group by 1
),
prices as (
    select
        cast(valid_time at time zone 'UTC' as date) as price_day,
        max(case when commodity = 'TTF' then price end) as ttf_eur_mwh,
        max(case when commodity = 'EUA' then price end) as eua_eur_t,
        max(as_of_time) as prices_as_of
    from {{ ref('silver_ttf_eua') }}
    group by 1
)
select
    s.gas_day,
    s.de_full_pct,
    s.eu_full_pct,
    p.ttf_eur_mwh,
    p.eua_eur_t,
    s.storage_as_of,
    p.prices_as_of
from storage s
left join prices p on p.price_day = s.gas_day
