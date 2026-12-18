-- Grain: one row per (delivery interval, reported series).
-- Converts native MW to GW. Fuel comes from MktPSRType (full A75
-- enumeration for DE-LU, not just wind/solar). Live A75 carries two series
-- per fuel for pumped storage (B10: turbining vs pumping) and, until July
-- 2025, for solar/onshore wind (consumption leg, always zero): `direction`
-- tells them apart ('in' = production into the zone, 'out' = consumption
-- out of it). Downstream sums only direction = 'in'.

with
raw as (
    select *
    from read_parquet(
        '{{ var("bronze_root") }}/entsoe/generation_actual/delivery_date=*/data.parquet',
        hive_partitioning = true,
        union_by_name = true
    )
),
deduped as (
    select
        valid_time::timestamptz as valid_time,
        valid_end::timestamptz as valid_end,
        as_of_time::timestamptz as as_of_time,
        value::double / 1000.0 as value_gw,
        value_type,
        json_extract_string(series_metadata, '$."MktPSRType.psrType"') as fuel,
        case
            when json_extract_string(series_metadata, '$."inBiddingZone_Domain.mRID"')
                is not null
                and json_extract_string(series_metadata, '$."outBiddingZone_Domain.mRID"')
                is null
                then 'in'
            when json_extract_string(series_metadata, '$."outBiddingZone_Domain.mRID"')
                is not null
                and json_extract_string(series_metadata, '$."inBiddingZone_Domain.mRID"')
                is null
                then 'out'
            else 'ambiguous'
        end as direction,
        series_metadata
    from raw
    qualify
        row_number() over (
            partition by valid_time, series_metadata order by as_of_time desc
        ) = 1
)
select
    *,
    md5(concat(valid_time::varchar, '|', coalesce(series_metadata, ''))) as bkey
from deduped
