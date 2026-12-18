-- Grain: one row per (delivery interval, auction series).
-- Keeps both SDAC (auction_position 1) and EXAA (position 2) series with their
-- metadata; downstream picks the trading series. Deduplicates vintages by
-- latest as_of_time. bkey is the unique bitemporal key for tests.

with
raw as (
    select *
    from read_parquet(
        '{{ var("bronze_root") }}/entsoe/da_prices/delivery_date=*/data.parquet',
        hive_partitioning = true,
        union_by_name = true
    )
),
deduped as (
    select
        valid_time::timestamptz as valid_time,
        valid_end::timestamptz as valid_end,
        as_of_time::timestamptz as as_of_time,
        value::double as price_eur_mwh,
        value_type,
        json_extract_string(
            series_metadata, '$."classificationSequence_AttributeInstanceComponent.position"'
        ) as auction_position,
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
