-- Grain: one row per (price day, commodity) from the licensed CSV extract.
-- Daily: valid_time is the UTC midnight opening the price day.

with
raw as (
    select *
    from read_parquet(
        '{{ var("bronze_root") }}/prices/ttf_eua/history=*/data.parquet',
        hive_partitioning = true,
        union_by_name = true
    )
),
deduped as (
    select
        valid_time::timestamptz as valid_time,
        as_of_time::timestamptz as as_of_time,
        commodity,
        price::double as price,
        currency,
        unit,
        provenance
    from raw
    qualify
        row_number() over (
            partition by valid_time, commodity order by as_of_time desc
        ) = 1
)
select
    *,
    md5(concat(valid_time::varchar, '|', commodity)) as bkey
from deduped
