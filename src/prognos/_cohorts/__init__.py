"""Optional OHDSI CircePy cohort-generation adapter."""

from prognos._cohorts.circe import (
    CIRCE_DIALECTS,
    GENERATED_COHORT_TABLE,
    cohort_statements,
    cohort_table_ddl,
    definition_cohort_id,
    definition_sha256,
    ensure_generated_cohorts,
    import_circe,
    scoped_generated_cohorts,
    validate_definition_cohorts,
)

__all__ = [
    "CIRCE_DIALECTS",
    "GENERATED_COHORT_TABLE",
    "cohort_statements",
    "cohort_table_ddl",
    "definition_cohort_id",
    "definition_sha256",
    "ensure_generated_cohorts",
    "import_circe",
    "scoped_generated_cohorts",
    "validate_definition_cohorts",
]
