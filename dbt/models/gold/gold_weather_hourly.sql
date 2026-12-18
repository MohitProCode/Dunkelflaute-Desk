-- Grain: one row per (UTC hour, location, variable, lead).
-- Thin tidy mart over silver vintages for research, features, and the agent.

select
    to_timestamp((epoch(valid_time)::bigint // 3600) * 3600) as hour_utc,
    location,
    variable,
    lead_days,
    avg(value) as value,
    max(as_of_time) as as_of_time,
    max(unit) as unit
from {{ ref('silver_weather_vintages') }}
group by 1, 2, 3, 4
