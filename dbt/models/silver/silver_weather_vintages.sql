-- Grain: one row per (valid hour, location, variable, lead).
-- Units: temperature_2m in C, wind_speed_100m in m/s, shortwave_radiation in W/m2.
-- lead_days 0 is the stitched analysis; 1/2 are previous-run vintages with
-- as_of_time = valid_time - lead_days (nominal run time).

with
raw as (
    select *
    from read_parquet(
        '{{ var("bronze_root") }}/open_meteo/weather_vintages/valid_date=*/data.parquet',
        hive_partitioning = true,
        union_by_name = true
    )
),
deduped as (
    select
        valid_time::timestamptz as valid_time,
        valid_end::timestamptz as valid_end,
        as_of_time::timestamptz as as_of_time,
        location,
        variable,
        lead_days::integer as lead_days,
        value::double as value,
        case variable
            when 'temperature_2m' then 'celsius'
            when 'wind_speed_100m' then 'ms'
            when 'shortwave_radiation' then 'W/m2'
        end as unit
    from raw
    qualify
        row_number() over (
            partition by valid_time, location, variable, lead_days
            order by as_of_time desc
        ) = 1
)
select
    *,
    md5(
        concat(
            valid_time::varchar, '|', location, '|', variable, '|', lead_days::varchar
        )
    ) as bkey
from deduped
