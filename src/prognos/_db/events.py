"""SQL for `Events`: dated events for sequence models.

An event is a record in one of the chosen domains whose start date lies in the window.
The query returns one row per entry, concept and day: ``covariate_key`` is the concept
id, ``value`` is 1 and ``day_offset`` is the number of days from the index date to the
record (negative before it). Records with concept id 0 (no mapping) are left out.

Two records of the same concept on the same day, in one domain or in two, give one row.
An event carries presence only, so a second record on that day adds nothing a sequence
model could use, and a repeated row would make a token look more frequent than it is.
Records of one concept on different days give one row each; models that do not use time
see the concept once, as 1 (``prognos._engine.csr`` takes the value 1 for repeated
records of a binary covariate).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from prognos._db.covariates import (
    DOMAIN_TABLES,
    _included_condition,
    cohort_select_hint,
    in_window,
)
from prognos._db.dialect import dialect_for

if TYPE_CHECKING:
    from prognos.covariates import Events
    from prognos.extend import ExtractionContext

__all__ = ["events_sql"]


def events_sql(analysis: Events, context: ExtractionContext, *, names: bool = True) -> str:
    """Return the query for `Events`.

    One row per entry, concept and day: ``row_id``, ``covariate_key`` (the concept id),
    ``covariate_name`` (the concept name), ``value`` (1) and ``day_offset`` (days from
    the index date; negative before it).
    """
    d = dialect_for(context.dialect)
    hint = cohort_select_hint(context)
    parts = []
    for domain in analysis.domains:
        table, concept_column, date_column, _ = DOMAIN_TABLES[domain]
        offset = d.date_diff("c.index_date", f"x.{date_column}")
        included = _included_condition(f"x.{concept_column}", analysis.include_concepts)
        parts.append(
            f"    SELECT {hint}DISTINCT c.row_id AS row_id, x.{concept_column} AS concept_id,\n"
            f"      {offset} AS day_offset\n"
            f"    FROM {context.cohort_table} c\n"
            f"    INNER JOIN {d.qualify(context.cdm_schema, table)} x\n"
            f"      ON x.person_id = c.person_id\n"
            f"    WHERE {in_window(d, f'x.{date_column}', analysis.window)}\n"
            f"      AND x.{concept_column} <> 0{included}"
        )
    # DISTINCT removes repeated (entry, concept, day) within a domain (with one domain
    # there is no UNION to do it), and UNION removes them across domains.
    events = "\n    UNION\n".join(parts)
    if not names:
        # run_analyses looks the names up once per concept instead of on every row.
        return (
            f"SELECT e.row_id AS row_id, {d.cast('e.concept_id', 'bigint')} AS covariate_key,\n"
            f"  {d.cast('1', 'real')} AS value, {d.cast('e.day_offset', 'int')} AS day_offset\n"
            f"FROM (\n{events}\n) e"
        )
    concept = d.qualify(context.cdm_schema, "concept")
    fallback = d.concat(d.literal("concept "), d.cast("e.concept_id", "text"))
    name = d.cast(f"COALESCE(k.concept_name, {fallback})", "text")
    return (
        f"SELECT e.row_id AS row_id, {d.cast('e.concept_id', 'bigint')} AS covariate_key,\n"
        f"  {name} AS covariate_name, {d.cast('1', 'real')} AS value,\n"
        f"  {d.cast('e.day_offset', 'int')} AS day_offset\n"
        f"FROM (\n{events}\n) e\n"
        f"LEFT JOIN {concept} k ON k.concept_id = e.concept_id"
    )
