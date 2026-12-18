-- Grain: one row per (gas day, scope).
-- full_pct is the trusted field; absolute volumes carry unverified units.

with
raw as (
    select *
    from read_parquet(
        '{{ var("bronze_root") }}/agsi/storage/gas_day=*/data.parquet',
        hive_partitioning = true,
        union_by_name = true
    )
),
deduped as (
    select
        valid_time::timestamptz as valid_time,
        valid_end::timestamptz as valid_end,
        as_of_time::timestamptz as as_of_time,
        gas_day::date as gas_day,
        scope,
        full_pct::double as full_pct,
        gas_in_storage::double as gas_in_storage,
        working_gas_volume::double as working_gas_volume,
        injection::double as injection,
        withdrawal::double as withdrawal
    from raw
    qualify
        row_number() over (
            partition by valid_time, scope order by as_of_time desc
        ) = 1
)
select
    *,
    md5(concat(valid_time::varchar, '|', scope)) as bkey
from deduped
