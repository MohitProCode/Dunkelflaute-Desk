-- Grain: one row per delivery interval (native resolution, PT15M for DE).
-- Converts native MW to GW. Deduplicates vintages by latest as_of_time.

with
raw as (
    select *
    from read_parquet(
        '{{ var("bronze_root") }}/entsoe/load_forecast/delivery_date=*/data.parquet',
        hive_partitioning = true,
        union_by_name = true
    )
),
deduped as (
    select
        valid_time::timestamptz as valid_time,
        valid_end::timestamptz as valid_end,
        as_of_time::timestamptz as as_of_time,
        value::double / 1000.0 as load_fc_gw,
        value_type,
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
