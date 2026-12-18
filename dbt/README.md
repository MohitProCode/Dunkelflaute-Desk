# dbt project

Staging, silver, and gold models land here in Phases 3-4. Conventions (enforced
then, stated now so ingestion matches them):

- Every model carries `valid_time` and `as_of_time` (UTC, non-null).
- Sources read bronze Parquet; nothing reads raw APIs from dbt.
- Silver models have uniqueness tests on their bitemporal keys and feed the
  quarantine table on contract failure (via the Pandera boundary, Phase 3).
