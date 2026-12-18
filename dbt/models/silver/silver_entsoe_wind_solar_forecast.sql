-- Grain: one row per (delivery interval, reported series).
-- Converts native MW to GW. Fuel comes from MktPSRType (B16 solar, B18/B19 wind).
-- `direction` mirrors the generation-actual model ('in' = production into the
-- zone); live A69 is in-only, but gold filters on it so a future
-- consumption leg can never double-count silently.

with
raw as (
    select *
    from read_parquet(
        '{{ var("bronze_root") }}/entsoe/wind_solar_forecast/delivery_date=*/data.parquet',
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
