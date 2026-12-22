"""SQL for the built-in covariate analyses, covariate identity and the reference table.

Each analysis returns ``row_id``, ``covariate_key``, ``covariate_name`` and ``value``,
and optionally ``day_offset``, ``unit_concept_id`` and ``value_concept_id``, for the rows
of the cohort-row table, which the query calls ``c``. A covariate is identified by its
structured key (analysis, concept id, unit, value concept, window start, window end),
where the concept id is ``covariate_key`` and a missing optional column is null;
``covariate_id`` is the first 63 bits of the SHA-256 of the key's canonical text.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from prognos._db.dialect import Dialect, dialect_for
from prognos._engine.native import native_module
from prognos._errors import DataError, SpecError, message
from prognos._progress import ProgressScope, format_rows, progress_scope, safe_log_count

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray

    from prognos._db.connection import Adapter, ScratchSpace
    from prognos.covariates import (
        CohortPresence,
        ConceptCounts,
        Concepts,
        CovariateAnalysis,
        Demographics,
        MeasurementValues,
        Window,
    )
    from prognos.extend import ExtractionContext

__all__ = [
    "AGE_YEARS_KEY",
    "ATTRIBUTE_CODES",
    "COVARIATE_TAG",
    "DATABRICKS_BROADCAST_MAX_ROWS",
    "DOMAIN_TABLES",
    "analysis_identity",
    "analysis_label",
    "cohort_presence_sql",
    "cohort_select_hint",
    "concept_counts_sql",
    "concept_groups_for_descendants_sql",
    "concept_groups_sql",
    "concepts_base_sql",
    "concepts_multi_window_sql",
    "concepts_sql",
    "covariate_id",
    "covariates_schema",
    "demographics_sql",
    "in_window",
    "measurement_values_sql",
    "overlaps_window",
    "reference_schema",
    "run_analyses",
]

COVARIATE_TAG = "/* prognos:covariates */"
"""The comment that starts every covariate query, so that tests can count them."""

logger = logging.getLogger("prognos")

AGE_YEARS_KEY = -1
"""The covariate key of age in years; other non-concept demographics are negative too."""

ATTRIBUTE_CODES = {"race": -4, "ethnicity": -5}
"""The ``value_concept_id`` that tells race and ethnicity covariates apart.

Both are keyed by the person's concept, and an ETL may store the same concept in both
columns; without a code of their own the two would be one covariate. The codes are
negative, like the range groups of measurement values (-1 to -3), so they cannot be a
recorded value concept, and echo FeatureExtraction's analysis ids 4 and 5.
"""

DOMAIN_TABLES: dict[str, tuple[str, str, str, str | None]] = {
    # domain: (occurrence table, concept column, start date column, era table)
    "condition": (
        "condition_occurrence",
        "condition_concept_id",
        "condition_start_date",
        "condition_era",
    ),
    "drug": ("drug_exposure", "drug_concept_id", "drug_exposure_start_date", "drug_era"),
    "procedure": ("procedure_occurrence", "procedure_concept_id", "procedure_date", None),
    "measurement": ("measurement", "measurement_concept_id", "measurement_date", None),
    "observation": ("observation", "observation_concept_id", "observation_date", None),
    "device": ("device_exposure", "device_concept_id", "device_exposure_start_date", None),
    "visit": ("visit_occurrence", "visit_concept_id", "visit_start_date", None),
}

DATABRICKS_BROADCAST_MAX_ROWS = 250_000
"""Maximum cohort row count for emitting Spark ``/*+ BROADCAST(c) */`` hints on Databricks."""

_IN_CLAUSE_CHUNK_SIZE = 10_000
"""Maximum integer concept IDs per ``IN (...)`` query on dialects without temp tables."""


def cohort_select_hint(context: ExtractionContext) -> str:
    """Return a Spark ``/*+ BROADCAST(c) */ `` hint for small Databricks cohorts, else ``""``."""
    if (
        context.dialect == "databricks"
        and context.cohort_rows is not None
        and 0 < context.cohort_rows <= DATABRICKS_BROADCAST_MAX_ROWS
    ):
        return "/*+ BROADCAST(c) */ "
    return ""


def in_window(dialect: Dialect, date_column: str, window: Window) -> str:
    """Return the condition: ``date_column`` lies in the window around ``c.index_date``."""
    end = f"{date_column} <= {dialect.add_days('c.index_date', str(int(window.end)))}"
    if window.start is None:
        return end
    start = f"{date_column} >= {dialect.add_days('c.index_date', str(int(window.start)))}"
    return f"{start} AND {end}"


def overlaps_window(dialect: Dialect, start_column: str, end_column: str, window: Window) -> str:
    """Return the condition: the period from start to end overlaps the window."""
    start = f"{start_column} <= {dialect.add_days('c.index_date', str(int(window.end)))}"
    if window.start is None:
        return start
    end = f"{end_column} >= {dialect.add_days('c.index_date', str(int(window.start)))}"
    return f"{start} AND {end}"


def demographics_sql(analysis: Demographics, context: ExtractionContext) -> str:
    """Return the query for `Demographics`."""
    d = dialect_for(context.dialect)
    hint = cohort_select_hint(context)
    person = d.qualify(context.cdm_schema, "person")
    concept = d.qualify(context.cdm_schema, "concept")
    age = f"({d.year('c.index_date')} - p.year_of_birth)"
    parts: list[str] = []
    attributes = analysis.race or analysis.ethnicity

    def part(
        key: str,
        name: str,
        value: str = "1",
        where: str = "",
        join: str = "",
        code: int | None = None,
    ) -> None:
        # Only race and ethnicity carry a value_concept_id; every other covariate has
        # null there, which gives the same structured key as having no such column.
        attribute = (
            f", {d.cast('NULL' if code is None else str(code), 'bigint')} AS value_concept_id"
            if attributes
            else ""
        )
        parts.append(
            f"SELECT {hint}c.row_id AS row_id, {d.cast(key, 'bigint')} AS covariate_key,\n"
            f"  {d.cast(name, 'text')} AS covariate_name, {d.cast(value, 'real')} AS value"
            f"{attribute}\n"
            f"FROM {context.cohort_table} c\n"
            f"INNER JOIN {person} p ON p.person_id = c.person_id\n"
            f"{join}" + (f"WHERE {where}\n" if where else "")
        )

    if analysis.age == "five_year_groups":
        group = d.cast(f"FLOOR({d.cast(age, 'double')} / 5)", "int")
        part(
            f"-(100 + {group})",
            d.concat(
                d.literal("age group: "),
                d.cast(f"{group} * 5", "text"),
                d.literal("-"),
                d.cast(f"{group} * 5 + 4", "text"),
            ),
            where=f"{age} >= 0",
        )
    elif analysis.age == "years":
        part(str(AGE_YEARS_KEY), "'age in years'", value=age, where=f"{age} >= 0")
    if analysis.sex:
        part(
            "p.gender_concept_id",
            "CASE p.gender_concept_id WHEN 8532 THEN 'sex = female' ELSE 'sex = male' END",
            where="p.gender_concept_id IN (8507, 8532)",
        )
    for attribute in ("race", "ethnicity"):
        if getattr(analysis, attribute):
            column = f"p.{attribute}_concept_id"
            part(
                column,
                d.concat(
                    d.literal(f"{attribute} = "),
                    f"COALESCE(k.concept_name, {d.cast(column, 'text')})",
                ),
                where=f"{column} <> 0",
                join=f"LEFT JOIN {concept} k ON k.concept_id = {column}\n",
                code=ATTRIBUTE_CODES[attribute],
            )
    if analysis.index_year:
        year = d.year("c.index_date")
        part(f"-({year})", d.concat(d.literal("index year: "), d.cast(year, "text")))
    if analysis.index_month:
        month = d.month("c.index_date")
        part(f"-(200 + {month})", d.concat(d.literal("index month: "), d.cast(month, "text")))
    if not parts:
        empty_name = d.cast(d.literal(""), "text")
        return (
            f"SELECT {d.cast('c.row_id', 'bigint')} AS row_id, "
            f"{d.cast('0', 'bigint')} AS covariate_key, "
            f"{empty_name} AS covariate_name, {d.cast('1', 'real')} AS value\n"
            f"FROM {context.cohort_table} c WHERE 1 = 0"
        )
    return "UNION ALL\n".join(parts)


def _recency_days_expr(d: Dialect, date_expr: str, window: Window) -> str:
    """Return non-negative days before ``c.index_date``, capped at ``window.end``."""
    raw_days = d.date_diff(date_expr, "c.index_date")
    min_days = max(0, -int(window.end))
    return f"CASE WHEN {raw_days} < {min_days} THEN {min_days} ELSE {raw_days} END"


def _recency_score_expr(d: Dialect, min_days_agg: str) -> str:
    """Return bounded smooth recency ``1 / (1 + ln(1 + days))`` in ``(0, 1]``."""
    days_dbl = d.cast(min_days_agg, "double")
    return d.cast(f"(1.0 / (1.0 + {d.ln(f'1.0 + {days_dbl}')}))", "real")


def concepts_sql(
    analysis: Concepts,
    context: ExtractionContext,
    *,
    names: bool = True,
    groups_table: str | None = None,
    exclude_concepts: Sequence[int] = (),
    exclude_descendants: bool = True,
) -> str:
    """Return the query for `Concepts`.

    Args:
        analysis: The analysis.
        context: Table names and the dialect.
        names: Return ``covariate_name``. `run_analyses` passes ``False`` and
            looks the names up once per concept, which is much faster than carrying
            them on every row.
        groups_table: The quoted name of a table that holds the result of
            `concept_groups_sql`. Without it the groups are computed inside the
            query, which the database may plan badly.
        exclude_concepts: Concepts whose records are not read at all. Dropping the
            covariate of an excluded concept afterwards is not enough when groups are
            on: its records would still give the covariates of its groups (the ATC
            class of the excluded drug).
        exclude_descendants: Also leave out records of descendants of those concepts.
    """
    d = dialect_for(context.dialect)
    table, concept_column, date_column, era_table = DOMAIN_TABLES[analysis.domain]
    window = analysis.window
    if analysis.eras:
        if era_table is None:
            raise SpecError(
                message(
                    f"The {analysis.domain} domain has no era table.",
                    "Only conditions and drugs have eras in the OMOP CDM.",
                    "Use eras=False for this domain.",
                    analysis,
                )
            )
        table = era_table
        prefix = era_table
        condition = overlaps_window(d, f"x.{prefix}_start_date", f"x.{prefix}_end_date", window)
    else:
        condition = in_window(d, f"x.{date_column}", window)
    concept = d.qualify(context.cdm_schema, "concept")
    source = (
        f"FROM {context.cohort_table} c\n"
        f"INNER JOIN {d.qualify(context.cdm_schema, table)} x ON x.person_id = c.person_id\n"
    )
    excluded = _excluded_condition(
        d, context.cdm_schema, f"x.{concept_column}", exclude_concepts, exclude_descendants
    )
    included = _included_condition(f"x.{concept_column}", analysis.include_concepts)
    where = f"WHERE {condition} AND x.{concept_column} <> 0{excluded}{included}\n"
    is_value = analysis.value != "presence"
    one = d.cast("1", "real")
    hint = cohort_select_hint(context)
    if analysis.ancestors:
        groups = groups_table or (
            "(\n"
            + concept_groups_sql(d, context.cdm_schema, analysis.domain, eras=analysis.eras)
            + "\n)"
        )
    if is_value:
        if analysis.value == "count":
            base_val = "COUNT(*)"
            single_val = d.cast("COUNT(*)", "real")
            rollup_val = d.cast("SUM(e.val)", "real")
        else:
            rec_date = (
                f"COALESCE(x.{table}_end_date, x.{table}_start_date)"
                if analysis.eras
                else f"x.{date_column}"
            )
            days_expr = _recency_days_expr(d, rec_date, window)
            single_val = _recency_score_expr(d, f"MIN({days_expr})")
            base_val = single_val
            rollup_val = d.cast("MAX(e.val)", "real")
        if not names and not analysis.ancestors:
            return (
                f"SELECT {hint}c.row_id AS row_id,\n"
                f"  {d.cast(f'x.{concept_column}', 'bigint')} AS covariate_key,\n"
                f"  {single_val} AS value\n"
                f"{source}{where}"
                f"GROUP BY c.row_id, x.{concept_column}"
            )
        if not names:
            return (
                f"WITH base AS (\n"
                f"  SELECT {hint}c.row_id AS row_id, x.{concept_column} AS concept_id,\n"
                f"    {base_val} AS val\n"
                f"  {source.rstrip()}\n"
                f"  {where.rstrip()}\n"
                f"  GROUP BY c.row_id, x.{concept_column}\n"
                f")\n"
                f"SELECT e.row_id AS row_id, {d.cast('e.concept_id', 'bigint')} AS covariate_key,\n"
                f"  {rollup_val} AS value\n"
                f"FROM (\n"
                f"  SELECT row_id, concept_id, val FROM base\n"
                f"  UNION ALL\n"
                f"  SELECT b.row_id AS row_id, g.ancestor_concept_id AS concept_id, b.val AS val\n"
                f"  FROM base b\n"
                f"  INNER JOIN {groups} g\n"
                f"    ON g.descendant_concept_id = b.concept_id\n"
                f"   AND g.ancestor_concept_id <> b.concept_id\n"
                f") e\n"
                f"GROUP BY e.row_id, e.concept_id"
            )
        if not analysis.ancestors:
            key = f"x.{concept_column}"
            fallback = d.concat(d.literal("concept "), d.cast(key, "text"))
            name = d.cast(f"COALESCE(MAX(k.concept_name), {fallback})", "text")
            return (
                f"SELECT {hint}c.row_id AS row_id, {d.cast(key, 'bigint')} AS covariate_key,\n"
                f"  {name} AS covariate_name,\n"
                f"  {single_val} AS value\n"
                f"{source}"
                f"LEFT JOIN {concept} k ON k.concept_id = {key}\n"
                f"{where}"
                f"GROUP BY c.row_id, {key}"
            )
        fallback = d.concat(d.literal("concept "), d.cast("e.concept_id", "text"))
        name = d.cast(f"COALESCE(MAX(k.concept_name), {fallback})", "text")
        return (
            f"WITH base AS (\n"
            f"  SELECT {hint}c.row_id AS row_id, x.{concept_column} AS concept_id,\n"
            f"    {base_val} AS val\n"
            f"  {source.rstrip()}\n"
            f"  {where.rstrip()}\n"
            f"  GROUP BY c.row_id, x.{concept_column}\n"
            f")\n"
            f"SELECT e.row_id AS row_id, {d.cast('e.concept_id', 'bigint')} AS covariate_key,\n"
            f"  {name} AS covariate_name,\n"
            f"  {rollup_val} AS value\n"
            f"FROM (\n"
            f"  SELECT row_id, concept_id, val FROM base\n"
            f"  UNION ALL\n"
            f"  SELECT b.row_id AS row_id, g.ancestor_concept_id AS concept_id, b.val AS val\n"
            f"  FROM base b\n"
            f"  INNER JOIN {groups} g\n"
            f"    ON g.descendant_concept_id = b.concept_id\n"
            f"   AND g.ancestor_concept_id <> b.concept_id\n"
            f") e\n"
            f"LEFT JOIN {concept} k ON k.concept_id = e.concept_id\n"
            f"GROUP BY e.row_id, e.concept_id"
        )
    if not names and not analysis.ancestors:
        return (
            f"SELECT {hint}DISTINCT c.row_id AS row_id,\n"
            f"  {d.cast(f'x.{concept_column}', 'bigint')} AS covariate_key, {one} AS value\n"
            f"{source}{where}"
        ).rstrip("\n")
    if not names:
        # Single scan over the occurrence/era table, then expand ancestor groups once per
        # (row_id, concept_id); UNION removes overlaps cleanly.
        return (
            f"WITH base AS (\n"
            f"  SELECT {hint}DISTINCT c.row_id AS row_id, x.{concept_column} AS concept_id\n"
            f"  {source.rstrip()}"
            f"\n  {where.rstrip()}\n"
            f")\n"
            f"SELECT row_id, {d.cast('concept_id', 'bigint')} AS covariate_key, {one} AS value\n"
            f"FROM base\n"
            f"UNION\n"
            f"SELECT b.row_id AS row_id,\n"
            f"  {d.cast('g.ancestor_concept_id', 'bigint')} AS covariate_key, {one} AS value\n"
            f"FROM base b\n"
            f"INNER JOIN {groups} g ON g.descendant_concept_id = b.concept_id"
        )
    if not analysis.ancestors:
        key = f"x.{concept_column}"
        fallback = d.concat(d.literal("concept "), d.cast(key, "text"))
        name = d.cast(f"COALESCE(MAX(k.concept_name), {fallback})", "text")
        return (
            f"SELECT {hint}c.row_id AS row_id, {d.cast(key, 'bigint')} AS covariate_key,\n"
            f"  {name} AS covariate_name,\n"
            f"  {d.cast('1', 'real')} AS value\n"
            f"{source}"
            f"LEFT JOIN {concept} k ON k.concept_id = {key}\n"
            f"{where}"
            f"GROUP BY c.row_id, {key}"
        )
    # The recorded concept itself, plus every group it belongs to.
    fallback = d.concat(d.literal("concept "), d.cast("e.concept_id", "text"))
    name = d.cast(f"COALESCE(MAX(k.concept_name), {fallback})", "text")
    return (
        f"SELECT e.row_id AS row_id, {d.cast('e.concept_id', 'bigint')} AS covariate_key,\n"
        f"  {name} AS covariate_name,\n"
        f"  {d.cast('1', 'real')} AS value\n"
        f"FROM (\n"
        f"SELECT {hint}c.row_id AS row_id, x.{concept_column} AS concept_id\n"
        f"{source}{where}"
        f"UNION ALL\n"
        f"SELECT {hint}c.row_id AS row_id, g.ancestor_concept_id AS concept_id\n"
        f"{source}"
        f"INNER JOIN {groups} g ON g.descendant_concept_id = x.{concept_column}\n"
        f"{where}"
        f") e\n"
        f"LEFT JOIN {concept} k ON k.concept_id = e.concept_id\n"
        f"GROUP BY e.row_id, e.concept_id"
    )


def _window_contains(outer: Window, inner: Window) -> bool:
    """Return whether every day covered by ``inner`` also lies inside ``outer``."""
    return outer.end >= inner.end and (
        outer.start is None or (inner.start is not None and outer.start <= inner.start)
    )


def _concepts_window_preamble(
    analyses: Sequence[Concepts],
    context: ExtractionContext,
    *,
    exclude_concepts: Sequence[int] = (),
    exclude_descendants: bool = True,
) -> tuple[
    Dialect,
    str,
    str,
    str,
    str,
    list[str],
    int | None,
    list[int],
    str,
    str,
]:
    """Build shared FROM/WHERE/window expressions for single- or multi-window Concepts SQL."""
    if not analyses:
        raise ValueError("At least one Concepts analysis is required")
    first = analyses[0]
    first_included = tuple(sorted(set(first.include_concepts)))
    if any(
        a.domain != first.domain
        or a.eras != first.eras
        or a.ancestors != first.ancestors
        or a.value != first.value
        or tuple(sorted(set(a.include_concepts))) != first_included
        for a in analyses[1:]
    ):
        raise ValueError("All analyses passed to concepts_multi_window_sql must match shape")

    d = dialect_for(context.dialect)
    table, concept_column, date_column, era_table = DOMAIN_TABLES[first.domain]
    if first.eras:
        if era_table is None:
            raise SpecError(
                message(
                    f"The {first.domain} domain has no era table.",
                    "Only conditions and drugs have eras in the OMOP CDM.",
                    "Use eras=False for this domain.",
                    first,
                )
            )
        table = era_table
        prefix = era_table
        conds = [
            overlaps_window(d, f"x.{prefix}_start_date", f"x.{prefix}_end_date", a.window)
            for a in analyses
        ]
    else:
        conds = [in_window(d, f"x.{date_column}", a.window) for a in analyses]

    enclosing_idx = next(
        (
            i
            for i, a in enumerate(analyses)
            if all(_window_contains(a.window, b.window) for b in analyses)
        ),
        None,
    )
    where_cond = (
        conds[enclosing_idx]
        if enclosing_idx is not None
        else "(" + " OR ".join(f"({c})" for c in conds) + ")"
    )
    source = (
        f"FROM {context.cohort_table} c\n"
        f"INNER JOIN {d.qualify(context.cdm_schema, table)} x ON x.person_id = c.person_id\n"
    )
    excluded = _excluded_condition(
        d, context.cdm_schema, f"x.{concept_column}", exclude_concepts, exclude_descendants
    ) + _included_condition(f"x.{concept_column}", first.include_concepts)
    if first.value == "count":
        flag_indices = list(range(len(analyses)))
        exprs = [
            (
                f"{d.cast('COUNT(*)', 'real')} AS _w{j}"
                if j == enclosing_idx
                else f"{d.cast(f'SUM(CASE WHEN {conds[j]} THEN 1 ELSE 0 END)', 'real')} AS _w{j}"
            )
            for j in flag_indices
        ]
        flag_exprs = ",\n  ".join(exprs)
        enclosing_out: int | None = None
    elif first.value == "recency":
        flag_indices = list(range(len(analyses)))
        rec_date = (
            f"COALESCE(x.{table}_end_date, x.{table}_start_date)"
            if first.eras
            else f"x.{date_column}"
        )
        exprs = []
        for j in flag_indices:
            days_j = _recency_days_expr(d, rec_date, analyses[j].window)
            agg_days = (
                f"MIN({days_j})"
                if j == enclosing_idx
                else f"MIN(CASE WHEN {conds[j]} THEN {days_j} ELSE NULL END)"
            )
            exprs.append(f"{_recency_score_expr(d, agg_days)} AS _w{j}")
        flag_exprs = ",\n  ".join(exprs)
        enclosing_out = None
    else:
        flag_indices = [j for j in range(len(analyses)) if j != enclosing_idx]
        flag_exprs = ",\n  ".join(
            f"MAX(CASE WHEN {conds[j]} THEN 1 ELSE 0 END) AS _w{j}" for j in flag_indices
        )
        enclosing_out = enclosing_idx
    return (
        d,
        table,
        concept_column,
        source,
        where_cond,
        conds,
        enclosing_out,
        flag_indices,
        excluded,
        flag_exprs,
    )


def concepts_base_sql(
    analyses: Sequence[Concepts],
    context: ExtractionContext,
    *,
    exclude_concepts: Sequence[int] = (),
    exclude_descendants: bool = True,
) -> tuple[str, int | None, list[int]]:
    """Return the unexpanded base concept query for client-side ancestor expansion.

    Emits ``row_id``, ``concept_id``, and ``_w{j}`` indicator (or count) columns for each
    window in ``flag_indices``, returning ``(sql, enclosing_idx, flag_indices)``.
    """
    first = analyses[0]
    (
        d,
        _table,
        concept_column,
        source,
        where_cond,
        _conds,
        enclosing_idx,
        flag_indices,
        excluded,
        flag_exprs,
    ) = _concepts_window_preamble(
        analyses,
        context,
        exclude_concepts=exclude_concepts,
        exclude_descendants=exclude_descendants,
    )
    cid_expr = d.cast(f"x.{concept_column}", "bigint")
    hint = cohort_select_hint(context)
    if len(analyses) == 1 and first.value == "presence":
        sql = (
            f"SELECT {hint}DISTINCT c.row_id AS row_id,\n"
            f"  {cid_expr} AS concept_id\n"
            f"{source}"
            f"WHERE {where_cond} AND x.{concept_column} <> 0{excluded}"
        )
        return sql, 0, []

    extra_cols = f",\n  {flag_exprs}" if flag_exprs else ""
    sql = (
        f"SELECT {hint}c.row_id AS row_id, {cid_expr} AS concept_id{extra_cols}\n"
        f"{source}"
        f"WHERE {where_cond} AND x.{concept_column} <> 0{excluded}\n"
        f"GROUP BY c.row_id, x.{concept_column}"
    )
    return sql, enclosing_idx, flag_indices


def concepts_multi_window_sql(
    analyses: Sequence[Concepts],
    context: ExtractionContext,
    *,
    groups_table: str | None = None,
    exclude_concepts: Sequence[int] = (),
    exclude_descendants: bool = True,
) -> tuple[str, int | None]:
    """Return one consolidated SQL query across ``Concepts`` windows on the same domain/table.

    Emits ``row_id``, ``covariate_key``, and ``_w{j}`` indicator (or count) columns for every
    window index not covered unconditionally by a single enclosing window, returning
    ``(sql, enclosing_idx)``.
    """
    if len(analyses) < 2:
        raise ValueError("concepts_multi_window_sql requires at least two Concepts analyses")
    first = analyses[0]
    (
        d,
        _table,
        concept_column,
        source,
        where_cond,
        _conds,
        enclosing_idx,
        flag_indices,
        excluded,
        flag_exprs,
    ) = _concepts_window_preamble(
        analyses,
        context,
        exclude_concepts=exclude_concepts,
        exclude_descendants=exclude_descendants,
    )
    hint = cohort_select_hint(context)
    if not first.ancestors:
        sql = (
            f"SELECT {hint}c.row_id AS row_id,\n"
            f"  {d.cast(f'x.{concept_column}', 'bigint')} AS covariate_key,\n"
            f"  {flag_exprs}\n"
            f"{source}"
            f"WHERE {where_cond} AND x.{concept_column} <> 0{excluded}\n"
            f"GROUP BY c.row_id, x.{concept_column}"
        )
        return sql, enclosing_idx

    groups = groups_table or (
        "(\n" + concept_groups_sql(d, context.cdm_schema, first.domain, eras=first.eras) + "\n)"
    )
    b_flags = ", ".join(f"_w{j}" for j in flag_indices)
    b_prefixed = ", ".join(f"b._w{j}" for j in flag_indices)
    is_count = first.value == "count"
    is_recency = first.value == "recency"
    agg_flags = ", ".join(
        (
            f"{d.cast(f'SUM(_w{j})', 'real')} AS _w{j}"
            if is_count
            else f"{d.cast(f'MAX(_w{j})', 'real')} AS _w{j}"
            if is_recency
            else f"MAX(_w{j}) AS _w{j}"
        )
        for j in flag_indices
    )
    self_guard = " AND g.ancestor_concept_id <> b.concept_id" if (is_count or is_recency) else ""
    sql = (
        f"WITH base AS (\n"
        f"  SELECT {hint}c.row_id AS row_id, x.{concept_column} AS concept_id,\n"
        f"    {flag_exprs}\n"
        f"  {source}"
        f"  WHERE {where_cond} AND x.{concept_column} <> 0{excluded}\n"
        f"  GROUP BY c.row_id, x.{concept_column}\n"
        f"),\n"
        f"expanded AS (\n"
        f"  SELECT row_id, {d.cast('concept_id', 'bigint')} AS covariate_key, {b_flags}\n"
        f"  FROM base\n"
        f"  UNION ALL\n"
        f"  SELECT b.row_id AS row_id, "
        f"{d.cast('g.ancestor_concept_id', 'bigint')} AS covariate_key, {b_prefixed}\n"
        f"  FROM base b\n"
        f"  INNER JOIN {groups} g ON g.descendant_concept_id = b.concept_id{self_guard}\n"
        f")\n"
        f"SELECT row_id, covariate_key, {agg_flags}\n"
        f"FROM expanded\n"
        f"GROUP BY row_id, covariate_key"
    )
    return sql, enclosing_idx


CLINICAL_FINDING = 441840
"""SNOMED "Clinical finding", the root that condition groups hang under."""

CONDITION_GROUPS_KEPT = (
    433736, 433595, 441408, 72404, 192671, 137977, 434621, 437312, 439847, 4171917,
    438555, 4299449, 375258, 76784, 40483532, 4145627, 434157, 433778, 258449, 313878,
)  # fmt: skip
"""Conditions at most two levels below "Clinical finding" that are still kept as groups."""

CONDITION_GROUP_NAMES_LEFT_OUT = (
    "%finding", "Disorder of%", "Finding of%", "Disease of%", "Injury of%", "%by site",
    "%by body site", "%by mechanism", "%of body region", "%of anatomical site",
    "%of specific body structure%",
)  # fmt: skip
"""Name patterns of conditions too vague to be a group."""


def _concept_groups_select(
    d: Dialect,
    cdm_schema: str,
    domain: str,
    *,
    eras: bool,
    descendants_table: str | None = None,
    descendant_ids: Sequence[int] | None = None,
) -> str:
    if descendants_table is not None and descendant_ids is not None:
        raise ValueError("Pass either descendants_table or descendant_ids, not both")
    ancestor = d.qualify(cdm_schema, "concept_ancestor")
    concept = d.qualify(cdm_schema, "concept")
    distinct = "DISTINCT " if (descendants_table is not None or descendant_ids is not None) else ""
    desc_join = (
        f"INNER JOIN {descendants_table} d ON d.concept_id = ca.descendant_concept_id\n"
        if descendants_table is not None
        else ""
    )
    desc_pred: str | None = None
    if descendant_ids is not None:
        if descendant_ids:
            in_list = ", ".join(str(int(c)) for c in descendant_ids)
            desc_pred = f"ca.descendant_concept_id IN ({in_list})"
        else:
            desc_pred = "1 = 0"
    if domain == "drug":
        ingredient = " AND g.concept_class_id = 'Ingredient'" if eras else ""
        desc_expr = d.cast("ca.descendant_concept_id", "bigint")
        anc_expr = d.cast("ca.ancestor_concept_id", "bigint")
        desc_where = f"{desc_pred} AND " if desc_pred is not None else ""
        return (
            f"SELECT {distinct}{desc_expr} AS descendant_concept_id,\n"
            f"  {anc_expr} AS ancestor_concept_id\n"
            f"FROM {ancestor} ca\n"
            f"{desc_join}"
            f"INNER JOIN {concept} g ON g.concept_id = ca.ancestor_concept_id\n"
            f"WHERE {desc_where}g.concept_id <> 0 AND (\n"
            f"  (g.vocabulary_id = 'ATC' AND {d.string_length('g.concept_code')} IN (1, 3, 4, 5))\n"
            f"  OR (g.standard_concept = 'S' AND g.domain_id = 'Drug'{ingredient}))"
        )
    if domain == "condition":
        kept = ", ".join(str(c) for c in CONDITION_GROUPS_KEPT)
        names = "".join(
            f"    AND g.concept_name NOT LIKE {d.literal(pattern)}\n"
            for pattern in CONDITION_GROUP_NAMES_LEFT_OUT
        )
        desc_expr = d.cast("ca.descendant_concept_id", "bigint")
        anc_expr = d.cast("ca.ancestor_concept_id", "bigint")
        outer_where = f"\nWHERE {desc_pred}" if desc_pred is not None else ""
        return (
            f"SELECT {distinct}{desc_expr} AS descendant_concept_id,\n"
            f"  {anc_expr} AS ancestor_concept_id\n"
            f"FROM {ancestor} ca\n"
            f"{desc_join}"
            f"INNER JOIN (\n"
            f"  SELECT DISTINCT g.concept_id\n"
            f"  FROM {concept} g\n"
            f"  INNER JOIN {ancestor} top ON top.descendant_concept_id = g.concept_id\n"
            f"  WHERE top.ancestor_concept_id = {CLINICAL_FINDING}\n"
            f"    AND (top.min_levels_of_separation > 2 OR top.descendant_concept_id IN ({kept}))\n"
            f"{names}"
            f"    AND g.domain_id = 'Condition'\n"
            f") v ON v.concept_id = ca.ancestor_concept_id{outer_where}"
        )
    raise SpecError(
        message(
            f"The {domain} domain has no concept groups.",
            "Groups are defined for conditions (broader SNOMED conditions) and drugs "
            "(ATC classes and ingredients).",
            "Use ancestors=False for this domain.",
            domain,
        )
    )


def concept_groups_sql(d: Dialect, cdm_schema: str, domain: str, *, eras: bool) -> str:
    """Return a query for the groups of each concept: descendant and ancestor concept id.

    The rule is the one R FeatureExtraction uses for its group covariates, so that the
    covariates are the same in both packages. For drugs a group is an ATC class (first
    to fourth level) or a standard drug concept, which for eras means an ingredient. For
    conditions a group is a condition more than two levels below SNOMED "Clinical
    finding" (or one of a short list of higher ones) whose name is not a vague heading
    such as "Disorder of ...".

    Raises:
        SpecError: If the domain has no groups.
    """
    return _concept_groups_select(d, cdm_schema, domain, eras=eras)


def concept_groups_for_descendants_sql(
    d: Dialect,
    cdm_schema: str,
    domain: str,
    *,
    eras: bool,
    descendants_table: str | None = None,
    descendant_ids: Sequence[int] | None = None,
) -> str:
    """Return filtered ``concept_groups_sql`` edges restricted to a table or ``IN`` ID list."""
    if descendants_table is None and descendant_ids is None:
        raise ValueError("Pass either descendants_table or descendant_ids")
    return _concept_groups_select(
        d,
        cdm_schema,
        domain,
        eras=eras,
        descendants_table=descendants_table,
        descendant_ids=descendant_ids,
    )


COUNT_SOURCES: dict[str, tuple[str, str, str, str | None, bool]] = {
    # domain: (table, concept column, start date column, end date column, distinct)
    # As in R FeatureExtraction: conditions and drugs are counted from the era tables (so
    # drugs count ingredients), and a record counts if it overlaps the window. Visits are
    # counted, not their distinct concepts.
    "condition": (
        "condition_era",
        "condition_concept_id",
        "condition_era_start_date",
        "condition_era_end_date",
        True,
    ),
    "drug": ("drug_era", "drug_concept_id", "drug_era_start_date", "drug_era_end_date", True),
    "procedure": ("procedure_occurrence", "procedure_concept_id", "procedure_date", None, True),
    "measurement": ("measurement", "measurement_concept_id", "measurement_date", None, True),
    "observation": ("observation", "observation_concept_id", "observation_date", None, True),
    "device": (
        "device_exposure",
        "device_concept_id",
        "device_exposure_start_date",
        "device_exposure_end_date",
        True,
    ),
    "visit": (
        "visit_occurrence",
        "visit_concept_id",
        "visit_start_date",
        "visit_end_date",
        False,
    ),
}

RANGE_GROUPS: dict[str, int] = {"below": -1, "within": -2, "above": -3}
"""The ``value_concept_id`` of each range group of ``MeasurementValues(as_range_groups=True)``.

They are negative, like the keys of demographics that are not concepts, so that they can
never be mistaken for a value concept recorded in the CDM.
"""


def _included_condition(column: str, concepts: Sequence[int]) -> str:
    """Return an ``AND`` condition restricting ``column`` to ``concepts``, when non-empty."""
    if not concepts:
        return ""
    ids = ", ".join(str(int(c)) for c in sorted(set(concepts)))
    return f"\n  AND {column} IN ({ids})"


def _excluded_condition(
    d: Dialect,
    cdm_schema: str,
    column: str,
    concepts: Sequence[int],
    descendants: bool,
) -> str:
    """Return ``AND`` conditions that drop excluded concepts (and their descendants)."""
    if not concepts:
        return ""
    ids = ", ".join(str(int(c)) for c in sorted(set(concepts)))
    condition = f"\n  AND {column} NOT IN ({ids})"
    if descendants:
        condition += (
            f"\n  AND {column} NOT IN (SELECT ca.descendant_concept_id FROM "
            f"{d.qualify(cdm_schema, 'concept_ancestor')} ca "
            f"WHERE ca.ancestor_concept_id IN ({ids}))"
        )
    return condition


def concept_counts_sql(
    analysis: ConceptCounts,
    context: ExtractionContext,
    *,
    exclude_concepts: Sequence[int] = (),
    exclude_descendants: bool = True,
) -> str:
    """Return the query for `ConceptCounts`.

    One row per entry that has at least one record: the number of distinct concepts (or,
    for visits, the number of visits) whose record overlaps the window, with
    ``covariate_key`` 0. An entry without a record has no row, which means 0: the
    analysis' covariates have ``missing_means_zero``. Conditions and drugs are counted
    from the era tables, so the drug count is a count of ingredients, as in R
    FeatureExtraction. Excluded concepts are not counted; `run_analyses` passes
    them, because the count's key is not a concept that could be filtered afterwards.
    """
    d = dialect_for(context.dialect)
    table, concept_column, start_column, end_column, distinct = COUNT_SOURCES[analysis.domain]
    start = f"x.{start_column}"
    end = start if end_column is None else f"COALESCE(x.{end_column}, x.{start_column})"
    condition = overlaps_window(d, start, end, analysis.window)
    count = f"COUNT(DISTINCT x.{concept_column})" if distinct else "COUNT(*)"
    what = {"drug": "distinct drug ingredients", "visit": "visits"}.get(
        analysis.domain, f"distinct {analysis.domain} concepts"
    )
    excluded = _excluded_condition(
        d, context.cdm_schema, f"x.{concept_column}", exclude_concepts, exclude_descendants
    )
    hint = cohort_select_hint(context)
    return (
        f"SELECT {hint}c.row_id AS row_id, {d.cast('0', 'bigint')} AS covariate_key,\n"
        f"  {d.cast(d.literal(what), 'text')} AS covariate_name,\n"
        f"  {d.cast(count, 'real')} AS value\n"
        f"FROM {context.cohort_table} c\n"
        f"INNER JOIN {d.qualify(context.cdm_schema, table)} x ON x.person_id = c.person_id\n"
        f"WHERE {condition} AND x.{concept_column} <> 0{excluded}\n"
        f"GROUP BY c.row_id"
    )


_MEASUREMENT_SOURCES: dict[str, tuple[str, str, str]] = {
    "measurement": ("measurement", "measurement_concept_id", "measurement_date"),
    "observation": ("observation", "observation_concept_id", "observation_date"),
}


def measurement_values_sql(analysis: MeasurementValues, context: ExtractionContext) -> str:
    """Return the query for `MeasurementValues`.

    Every row is one entry, one concept and one unit (0 when ``unit_concept_id`` is null);
    the query returns ``unit_concept_id`` beside ``covariate_key``.

    ``aggregate`` picks the summary when an entry has several values in the window:
    ``"last"`` takes the latest date (lowest value tie-break), ``"first"`` takes the
    earliest date (lowest value tie-break), ``"min"``, ``"max"``, ``"mean"``, ``"sum"``,
    ``"count"``, ``"std"`` (sample standard deviation, omitted when count < 2),
    ``"delta"`` (``last - mean``, omitted when count < 2), ``"trend"`` (``last - first``,
    omitted when count < 2), ``"range"`` (``max - min``, omitted when count < 2), and
    ``"slope"`` (OLS change per day vs date offset, omitted when fewer than two distinct
    dates are recorded).
    """
    d = dialect_for(context.dialect)
    table_name, concept_col, date_col = _MEASUREMENT_SOURCES[analysis.domain]
    table_ref = d.qualify(context.cdm_schema, table_name)
    concept = d.qualify(context.cdm_schema, "concept")
    condition = in_window(d, f"x.{date_col}", analysis.window)
    ranges = analysis.as_range_groups
    range_columns = (
        f",\n    {d.cast('x.range_low', 'double')} AS range_low,\n"
        f"    {d.cast('x.range_high', 'double')} AS range_high"
        if ranges
        else ""
    )
    offset_column = (
        f",\n    {d.cast(d.date_diff('c.index_date', f'x.{date_col}'), 'double')} AS day_offset"
        if analysis.aggregate == "slope"
        else ""
    )
    range_filter = (
        "\n    AND x.range_low IS NOT NULL AND x.range_high IS NOT NULL" if ranges else ""
    )
    included = _included_condition(f"x.{concept_col}", analysis.include_concepts)
    hint = cohort_select_hint(context)
    source = (
        "WITH m AS (\n"
        f"  SELECT {hint}c.row_id AS row_id, x.{concept_col} AS concept_id,\n"
        f"    {d.cast('COALESCE(x.unit_concept_id, 0)', 'bigint')} AS unit_concept_id,\n"
        f"    x.{date_col} AS event_date,\n"
        f"    {d.cast('x.value_as_number', 'double')} AS value{range_columns}{offset_column}\n"
        f"  FROM {context.cohort_table} c\n"
        f"  INNER JOIN {table_ref} x ON x.person_id = c.person_id\n"
        f"  WHERE {condition} AND x.{concept_col} <> 0\n"
        f"    AND x.value_as_number IS NOT NULL{range_filter}{included}\n"
        ")"
    )
    keys = "row_id, concept_id, unit_concept_id"
    below, within, above = RANGE_GROUPS["below"], RANGE_GROUPS["within"], RANGE_GROUPS["above"]

    def group_of(value: str, low: str, high: str) -> str:
        return (
            f"CASE WHEN {value} < {low} THEN {below} WHEN {value} > {high} THEN {above} "
            f"ELSE {within} END"
        )

    having_non_null = ""
    if analysis.aggregate in ("last", "first"):
        order_dir = "DESC" if analysis.aggregate == "last" else "ASC"
        group = group_of("value", "range_low", "range_high") if ranges else "0"
        aggregated = (
            ",\nranked AS (\n"
            f"  SELECT {keys}, value, {group} AS range_group,\n"
            f"    ROW_NUMBER() OVER (PARTITION BY {keys}\n"
            f"      ORDER BY event_date {order_dir}, value ASC) AS rn\n"
            "  FROM m\n"
            "),\n"
            f"a AS (SELECT {keys}, value, range_group FROM ranked WHERE rn = 1)\n"
        )
    elif ranges:
        if analysis.aggregate == "mean":
            group = group_of("AVG(value)", "AVG(range_low)", "AVG(range_high)")
        else:
            # Range groups are numbered so that below < within < above: -1 > -2 > -3.
            function = "MAX" if analysis.aggregate == "min" else "MIN"
            group = f"{function}({group_of('value', 'range_low', 'range_high')})"
        aggregated = (
            f",\na AS (\n  SELECT {keys}, {group} AS range_group\n  FROM m\n  GROUP BY {keys}\n)\n"
        )
    elif analysis.aggregate == "delta":
        aggregated = (
            ",\nranked AS (\n"
            f"  SELECT {keys}, value,\n"
            f"    ROW_NUMBER() OVER (PARTITION BY {keys}\n"
            "      ORDER BY event_date DESC, value ASC) AS rn,\n"
            f"    AVG(value) OVER (PARTITION BY {keys}) AS mean_val,\n"
            f"    COUNT(*) OVER (PARTITION BY {keys}) AS cnt\n"
            "  FROM m\n"
            "),\n"
            "a AS (\n"
            f"  SELECT {keys}, (value - mean_val) AS value, 0 AS range_group\n"
            "  FROM ranked\n"
            "  WHERE rn = 1 AND cnt >= 2\n"
            ")\n"
        )
    elif analysis.aggregate == "trend":
        aggregated = (
            ",\nranked AS (\n"
            f"  SELECT {keys}, value,\n"
            f"    ROW_NUMBER() OVER (PARTITION BY {keys}\n"
            "      ORDER BY event_date DESC, value ASC) AS rn_last,\n"
            f"    ROW_NUMBER() OVER (PARTITION BY {keys}\n"
            "      ORDER BY event_date ASC, value ASC) AS rn_first,\n"
            f"    COUNT(*) OVER (PARTITION BY {keys}) AS cnt\n"
            "  FROM m\n"
            "),\n"
            "a AS (\n"
            f"  SELECT {keys},\n"
            "    (MAX(CASE WHEN rn_last = 1 THEN value ELSE NULL END)\n"
            "     - MAX(CASE WHEN rn_first = 1 THEN value ELSE NULL END)) AS value,\n"
            "    0 AS range_group\n"
            "  FROM ranked\n"
            "  WHERE cnt >= 2 AND (rn_last = 1 OR rn_first = 1)\n"
            f"  GROUP BY {keys}\n"
            ")\n"
        )
    else:
        if analysis.aggregate == "count":
            agg_expr = d.cast("COUNT(*)", "double")
        elif analysis.aggregate == "std":
            agg_expr = d.stddev_samp("value")
            having_non_null = "\nWHERE a.value IS NOT NULL"
        elif analysis.aggregate == "range":
            agg_expr = "CASE WHEN COUNT(*) >= 2 THEN MAX(value) - MIN(value) ELSE NULL END"
            having_non_null = "\nWHERE a.value IS NOT NULL"
        elif analysis.aggregate == "slope":
            agg_expr = d.regr_slope("value", "day_offset")
            having_non_null = "\nWHERE a.value IS NOT NULL"
        else:
            function = {"min": "MIN", "max": "MAX", "mean": "AVG", "sum": "SUM"}[analysis.aggregate]
            agg_expr = f"{function}(value)"
        aggregated = (
            f",\na AS (\n  SELECT {keys}, {agg_expr} AS value, 0 AS range_group\n"
            f"  FROM m\n  GROUP BY {keys}\n)\n"
        )
    fallback = d.concat(d.literal("concept "), d.cast("a.concept_id", "text"))
    unit_name = (
        f"CASE WHEN a.unit_concept_id = 0 THEN {d.literal('no unit')} "
        f"ELSE COALESCE(u.concept_name, "
        f"{d.concat(d.literal('unit '), d.cast('a.unit_concept_id', 'text'))}) END"
    )
    name = d.concat(
        f"COALESCE(k.concept_name, {fallback})", d.literal(" ("), unit_name, d.literal(")")
    )
    if ranges:
        range_name = (
            f"CASE a.range_group WHEN {below} THEN 'below' WHEN {above} THEN 'above' "
            "ELSE 'within' END"
        )
        name = d.concat(name, d.literal(": "), range_name, d.literal(" normal range"))
        value = d.cast("1", "real")
        value_concept = d.cast("a.range_group", "bigint")
    else:
        value = d.cast("a.value", "real")
        value_concept = f"{d.cast('NULL', 'bigint')}"
    return (
        f"{source}{aggregated}"
        f"SELECT a.row_id AS row_id, {d.cast('a.concept_id', 'bigint')} AS covariate_key,\n"
        f"  {d.cast(name, 'text')} AS covariate_name,\n"
        f"  {value} AS value,\n"
        "  a.unit_concept_id AS unit_concept_id,\n"
        f"  {value_concept} AS value_concept_id\n"
        "FROM a\n"
        f"LEFT JOIN {concept} k ON k.concept_id = a.concept_id\n"
        f"LEFT JOIN {concept} u ON u.concept_id = a.unit_concept_id"
        f"{having_non_null}"
    )


def measurement_values_multi_sql(
    analyses: Sequence[MeasurementValues],
    context: ExtractionContext,
    *,
    exclude_concepts: Sequence[int] = (),
    exclude_descendants: bool = True,
) -> str:
    """Return one single-pass SQL query across multiple ``MeasurementValues`` analyses.

    All analyses must have ``as_range_groups=False`` and share ``(domain, include_concepts)``.
    On DuckDB, all aggregates (including ``"last"``, ``"first"``, ``"delta"``, and ``"trend"``
    via ``arg_min``) are fused into a single ``GROUP BY`` hash aggregate; on other dialects,
    pure aggregates (``count``, ``min``, ``max``, ``mean``, ``sum``, ``std``, ``range``,
    ``slope``) are fused.
    """
    if not analyses:
        raise ValueError("At least one MeasurementValues analysis is required")
    first = analyses[0]
    first_included = tuple(sorted(set(first.include_concepts)))
    if first.as_range_groups or any(
        a.as_range_groups
        or a.domain != first.domain
        or tuple(sorted(set(a.include_concepts))) != first_included
        for a in analyses[1:]
    ):
        raise ValueError("All analyses passed to measurement_values_multi_sql must match shape")

    d = dialect_for(context.dialect)
    is_duckdb = context.dialect == "duckdb"
    if not is_duckdb and any(a.aggregate in ("last", "first", "delta", "trend") for a in analyses):
        raise ValueError(
            "last/first/delta/trend multi-aggregate fusion requires the duckdb dialect"
        )

    table_name, concept_col, date_col = _MEASUREMENT_SOURCES[first.domain]
    table_ref = d.qualify(context.cdm_schema, table_name)
    conds = [in_window(d, f"x.{date_col}", a.window) for a in analyses]
    enclosing_idx = next(
        (
            i
            for i, a in enumerate(analyses)
            if all(_window_contains(a.window, b.window) for b in analyses)
        ),
        None,
    )
    where_cond = (
        conds[enclosing_idx]
        if enclosing_idx is not None
        else "(" + " OR ".join(f"({c})" for c in conds) + ")"
    )
    excluded = _excluded_condition(
        d, context.cdm_schema, f"x.{concept_col}", exclude_concepts, exclude_descendants
    )
    included = _included_condition(f"x.{concept_col}", first.include_concepts)
    val_expr = d.cast("x.value_as_number", "double")
    day_num = f"date_diff('day', DATE '1970-01-01', CAST(x.{date_col} AS DATE))"
    t_expr = d.cast(d.date_diff("c.index_date", f"x.{date_col}"), "double")

    agg_cols: list[str] = []
    for j, a in enumerate(analyses):
        is_enclosing = j == enclosing_idx or (
            enclosing_idx is not None and a.window == analyses[enclosing_idx].window
        )
        v_j = val_expr if is_enclosing else f"CASE WHEN {conds[j]} THEN {val_expr} ELSE NULL END"
        cnt_j = "COUNT(*)" if is_enclosing else f"COUNT({v_j})"
        if a.aggregate == "count":
            if is_enclosing:
                expr = d.cast("COUNT(*)", "real")
            else:
                expr = d.cast(f"NULLIF(SUM(CASE WHEN {conds[j]} THEN 1 ELSE 0 END), 0)", "real")
        elif a.aggregate in ("last", "first"):
            ord_day = f"-({day_num})" if a.aggregate == "last" else day_num
            key_struct = f"struct_pack(d := {ord_day}, v := {val_expr})"
            if is_enclosing:
                expr = d.cast(f"arg_min({val_expr}, {key_struct})", "real")
            else:
                expr = d.cast(
                    f"arg_min({val_expr}, CASE WHEN {conds[j]} THEN {key_struct} ELSE NULL END)",
                    "real",
                )
        elif a.aggregate == "delta":
            key_last = f"struct_pack(d := -({day_num}), v := {val_expr})"
            last_j = (
                f"arg_min({val_expr}, {key_last})"
                if is_enclosing
                else f"arg_min({val_expr}, CASE WHEN {conds[j]} THEN {key_last} ELSE NULL END)"
            )
            expr = d.cast(
                f"CASE WHEN {cnt_j} >= 2 THEN ({last_j} - AVG({v_j})) ELSE NULL END",
                "real",
            )
        elif a.aggregate == "trend":
            key_last = f"struct_pack(d := -({day_num}), v := {val_expr})"
            key_first = f"struct_pack(d := {day_num}, v := {val_expr})"
            last_j = (
                f"arg_min({val_expr}, {key_last})"
                if is_enclosing
                else f"arg_min({val_expr}, CASE WHEN {conds[j]} THEN {key_last} ELSE NULL END)"
            )
            first_j = (
                f"arg_min({val_expr}, {key_first})"
                if is_enclosing
                else f"arg_min({val_expr}, CASE WHEN {conds[j]} THEN {key_first} ELSE NULL END)"
            )
            expr = d.cast(
                f"CASE WHEN {cnt_j} >= 2 THEN ({last_j} - {first_j}) ELSE NULL END",
                "real",
            )
        elif a.aggregate == "range":
            expr = d.cast(
                f"CASE WHEN {cnt_j} >= 2 THEN (MAX({v_j}) - MIN({v_j})) ELSE NULL END",
                "real",
            )
        elif a.aggregate == "slope":
            t_j = t_expr if is_enclosing else f"CASE WHEN {conds[j]} THEN {t_expr} ELSE NULL END"
            expr = d.cast(d.regr_slope(v_j, t_j), "real")
        elif a.aggregate == "std":
            expr = d.cast(d.stddev_samp(v_j), "real")
        else:
            fn = {"min": "MIN", "max": "MAX", "mean": "AVG", "sum": "SUM"}[a.aggregate]
            expr = d.cast(f"{fn}({v_j})", "real")
        agg_cols.append(f"  {expr} AS _m{j}")

    hint = cohort_select_hint(context)
    unit_expr = d.cast("COALESCE(x.unit_concept_id, 0)", "bigint")
    aggs_sql = ",\n".join(agg_cols)
    return (
        f"SELECT {hint}c.row_id AS row_id,\n"
        f"  {d.cast(f'x.{concept_col}', 'bigint')} AS covariate_key,\n"
        f"  {unit_expr} AS unit_concept_id,\n"
        f"{aggs_sql}\n"
        f"FROM {context.cohort_table} c\n"
        f"INNER JOIN {table_ref} x ON x.person_id = c.person_id\n"
        f"WHERE {where_cond} AND x.{concept_col} <> 0\n"
        f"  AND x.value_as_number IS NOT NULL{excluded}{included}\n"
        f"GROUP BY c.row_id, x.{concept_col}, COALESCE(x.unit_concept_id, 0)"
    )


def cohort_presence_sql(
    analysis: CohortPresence,
    context: ExtractionContext,
    *,
    local_ids: Mapping[int, int] | None = None,
    definition_ids: Mapping[str, tuple[int, int]] | None = None,
    cohort_sources: Mapping[int, str] | None = None,
) -> str:
    """Return the query for `CohortPresence`.

    One binary covariate per cohort, with the cohort id as ``covariate_key``: 1 when an
    entry of the person in that cohort overlaps the window (it starts on or before the
    window's last day and ends on or after its first day). The cohorts are read from
    ``context.generated_cohorts``.

    ``local_ids`` says where a cohort is in this cohort table when its id here differs
    from the id in the specification: it maps the specification's id to the
    ``cohort_definition_id`` to read. ``definition_ids`` resolves cohorts given only as
    a definition (``id is None``) to ``(spec_id, read_id)`` once generated by extraction.
    ``cohort_sources`` optionally gives ``"existing"`` or ``"generated"`` per ``spec_id``
    when ``context.generated_cohorts`` unions both tables with a ``_source_kind`` column.
    The covariate keeps the specification's id, so a model lines up on the same covariate
    at every site.

    Raises:
        SpecError: If the context has no table of generated cohorts, or a cohort has no
            id and no resolved definition id.
    """
    if context.generated_cohorts is None:
        raise SpecError(
            message(
                "CohortPresence needs a table of generated cohorts, and there is none.",
                "Each covariate says whether the person was in a cohort, which is read "
                "from the cohort table.",
                "Extract through pg.extract with a database whose cohort table holds the "
                "cohorts, or pass generated_cohorts in the ExtractionContext.",
                analysis,
            )
        )
    d = dialect_for(context.dialect)
    with_source = cohort_sources is not None
    rows: list[tuple[str, ...]] = []
    for cohort in analysis.cohorts:
        if cohort.id is None:
            resolved = (
                definition_ids.get(cohort.definition)
                if definition_ids is not None and cohort.definition is not None
                else None
            )
            if resolved is None:
                raise SpecError(
                    message(
                        "A cohort of CohortPresence has no id.",
                        "Calling build_sql directly needs each cohort to have an id; "
                        "definition-only cohorts are assigned ids during pg.extract.",
                        "Pass an id on Cohort, use Cohort.from_file, or extract through "
                        "pg.extract.",
                        cohort,
                    )
                )
            spec_id, read = int(resolved[0]), int(resolved[1])
        else:
            spec_id = int(cohort.id)
            read = int((local_ids or {}).get(spec_id, spec_id))
        name = cohort.name if cohort.name is not None else f"Cohort {spec_id}"
        if with_source:
            assert cohort_sources is not None
            source_kind = cohort_sources.get(
                spec_id, "generated" if cohort.definition is not None else "existing"
            )
            rows.append((str(spec_id), str(read), d.literal(name), d.literal(source_kind)))
        else:
            rows.append((str(spec_id), str(read), d.literal(name)))
    condition = overlaps_window(d, "g.cohort_start_date", "g.cohort_end_date", analysis.window)
    columns = (
        ("cohort_id", "read_id", "cohort_name", "source_kind")
        if with_source
        else ("cohort_id", "read_id", "cohort_name")
    )
    cohort_values = d.inline_values("k", columns, rows)
    join_cond = (
        "ON g.cohort_definition_id = k.read_id AND g._source_kind = k.source_kind"
        if with_source
        else "ON g.cohort_definition_id = k.read_id"
    )
    hint = cohort_select_hint(context)
    return (
        f"SELECT {hint}c.row_id AS row_id, {d.cast('k.cohort_id', 'bigint')} AS covariate_key,\n"
        f"  {d.cast('MAX(k.cohort_name)', 'text')} AS covariate_name,\n"
        f"  {d.cast('1', 'real')} AS value\n"
        f"FROM {context.cohort_table} c\n"
        f"INNER JOIN {context.generated_cohorts} g ON g.subject_id = c.person_id\n"
        f"INNER JOIN {cohort_values}\n"
        f"  {join_cond}\n"
        f"WHERE {condition}\n"
        "GROUP BY c.row_id, k.cohort_id"
    )


IDENTITY_SETTINGS: dict[str, tuple[str, ...]] = {
    # The settings of each built-in analysis that change what one of its covariates
    # means. A list of things to cover (CohortPresence.cohorts, Events.domains) is not
    # one: adding a cohort or a domain must not change the id of any other covariate.
    # Names and descriptions never are.
    "Demographics": (),
    "Concepts": ("domain", "eras", "ancestors"),
    "ConceptCounts": ("domain",),
    "MeasurementValues": ("aggregate", "as_range_groups"),
    "RiskScore": ("score",),
    "CohortPresence": (),
    "Events": (),
}

_LABEL_FIELDS = frozenset({"name", "description"})


def _params(analysis: CovariateAnalysis, builtin: str | None) -> dict[str, Any]:
    if builtin is not None:
        params = {field: getattr(analysis, field) for field in IDENTITY_SETTINGS[builtin]}
        if builtin == "Concepts":
            val = getattr(analysis, "value", "presence")
            if val != "presence":
                params["value"] = val
        elif builtin == "MeasurementValues":
            dom = getattr(analysis, "domain", "measurement")
            if dom != "measurement":
                params["domain"] = dom
        return params
    # An analysis from outside prognos: every init field except name, window and allow_index_day,
    # with the labels of nested values (such as a cohort's name) left out.
    return {
        field.name: _jsonable(getattr(analysis, field.name))
        for field in dataclasses.fields(analysis)
        if field.init and field.name not in ("name", "window", "allow_index_day")
    }


def _jsonable(value: object) -> object:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _jsonable(getattr(value, f.name))
            for f in dataclasses.fields(value)
            if f.init and f.name not in _LABEL_FIELDS
        }
    if isinstance(value, Mapping):
        return {
            str(k): _jsonable(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, tuple | list):
        return [_jsonable(v) for v in value]
    if isinstance(value, set | frozenset):
        items = [_jsonable(v) for v in value]
        return sorted(
            items,
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"), default=str),
        )
    return value


def _builtin_name(analysis: CovariateAnalysis) -> str | None:
    """Return the class name if the analysis is one of prognos' own, else ``None``."""
    kind = type(analysis)
    if kind.__module__ == "prognos.covariates" and kind.__qualname__ in IDENTITY_SETTINGS:
        return kind.__qualname__
    return None


def analysis_identity(analysis: CovariateAnalysis) -> str:
    """Return the ``analysis`` part of the structured key of this analysis' covariates.

    It is the type name followed by the canonical JSON of the settings that change what
    a covariate means (`IDENTITY_SETTINGS`), or the bare type name when there are
    none. The name and the window are not part of it (the window has its own place in
    the key). An analysis from outside prognos is named by its registered extension name
    (or ``module.qualname`` if unregistered), and all its init fields except ``name``,
    ``window`` and ``allow_index_day`` count, without the names and descriptions of
    nested values.
    """
    builtin = _builtin_name(analysis)
    kind = type(analysis)
    if builtin is not None:
        name = builtin
    else:
        from prognos._codec import type_name

        try:
            name = type_name(kind)
        except SpecError:
            name = f"{kind.__module__}.{kind.__qualname__}"
    params = _params(analysis, builtin)
    if not params:
        return name
    return name + json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)


def analysis_label(analysis: CovariateAnalysis) -> str:
    """Return the label used in covariate names: the analysis name, or a default."""
    from prognos.covariates import (
        CohortPresence,
        ConceptCounts,
        Concepts,
        MeasurementValues,
        RiskScore,
    )

    if analysis.name is not None:
        return analysis.name
    window = analysis.window
    if window is None:
        span = ""
    elif window.start is None:
        span = f" (any time before, to day {window.end})"
    else:
        span = f" (days {window.start} to {window.end})"
    if isinstance(analysis, Concepts):
        kind = "era" if analysis.eras else "occurrence"
        if analysis.value != "presence":
            kind += f" {analysis.value}"
        if analysis.ancestors:
            kind += " or group"
        return f"{analysis.domain} {kind}{span}"
    if isinstance(analysis, ConceptCounts):
        return f"{analysis.domain} count{span}"
    if isinstance(analysis, MeasurementValues):
        prefix = analysis.domain
        if analysis.as_range_groups:
            return f"{prefix} {analysis.aggregate} range group{span}"
        if analysis.aggregate == "count":
            return f"{prefix} value count{span}"
        return f"{prefix} {analysis.aggregate} value{span}"
    if isinstance(analysis, CohortPresence):
        return f"cohort{span}"
    if isinstance(analysis, RiskScore):
        return f"{analysis.score} score{span}"
    return f"{type(analysis).__name__.lower()}{span}"


def covariate_id(key: Sequence[object]) -> int:
    """Return the covariate id of a structured key: 63 bits of SHA-256 of its JSON."""
    text = json.dumps(list(key), separators=(",", ":"), ensure_ascii=True)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") >> 1


def covariates_schema() -> pa.Schema:
    """Return the schema of long-format covariates."""
    import pyarrow as pa

    fields: list[pa.Field[Any]] = [
        pa.field("row_id", pa.int32()),
        pa.field("covariate_id", pa.int64()),
        pa.field("value", pa.float32()),
        pa.field("day_offset", pa.int32()),
    ]
    return pa.schema(fields)


def reference_schema() -> pa.Schema:
    """Return the schema of the covariate reference."""
    import pyarrow as pa

    fields: list[pa.Field[Any]] = [
        pa.field("covariate_id", pa.int64()),
        pa.field("name", pa.string()),
        pa.field("analysis", pa.string()),
        pa.field("concept_id", pa.int64()),
        pa.field("unit_concept_id", pa.int64()),
        pa.field("value_concept_id", pa.int64()),
        pa.field("window_start", pa.int32()),
        pa.field("window_end", pa.int32()),
        pa.field("is_binary", pa.bool_()),
        pa.field("missing_means_zero", pa.bool_()),
    ]
    return pa.schema(fields)


def _excluded_concepts(
    adapter: Adapter, cdm_schema: str, concepts: Sequence[int], descendants: bool
) -> set[int]:
    excluded = {int(c) for c in concepts}
    if excluded and descendants:
        d = adapter.dialect
        ids = ", ".join(str(c) for c in sorted(excluded))
        table = adapter.fetch_arrow(
            f"SELECT {d.cast('descendant_concept_id', 'bigint')} AS concept_id\n"
            f"FROM {d.qualify(cdm_schema, 'concept_ancestor')}\n"
            f"WHERE ancestor_concept_id IN ({ids})"
        )
        excluded.update(int(c) for c in table.column("concept_id").to_pylist() if c is not None)
    return excluded


def _keyed_by_concept(analysis: CovariateAnalysis) -> bool:
    """Whether ``covariate_key`` is a concept id that excluded concepts filter.

    It is for the analyses whose query is prognos' own and keys by concept (``Concepts``,
    ``MeasurementValues`` and ``Events``, and subclasses that keep their query). Any
    other analysis's key means what its author made it mean, so it is filtered only when
    the class says its key is a concept id with the class attribute
    ``covariate_key_is_concept = True``. Treating an arbitrary key as a concept id would
    drop covariates whose key happens to equal an excluded concept.
    """
    from prognos.covariates import Concepts, Events, MeasurementValues

    query = type(analysis).build_sql
    if query in (Concepts.build_sql, MeasurementValues.build_sql, Events.build_sql):
        return True
    return bool(getattr(type(analysis), "covariate_key_is_concept", False))


def _covariate_kind(analysis: CovariateAnalysis, key: int) -> tuple[bool, bool]:
    """Return ``is_binary`` and ``missing_means_zero`` of one covariate of an analysis."""
    from prognos.covariates import Concepts, Demographics, MeasurementValues

    if isinstance(analysis, Concepts) and analysis.value != "presence":
        return False, True
    if isinstance(analysis, MeasurementValues):
        if analysis.as_range_groups:
            # Indicators: a person not in a group has 0 for it.
            return True, True
        if analysis.aggregate == "count":
            return False, True
        return False, False
    if isinstance(analysis, Demographics) and key == AGE_YEARS_KEY:
        return False, bool(analysis.missing_means_zero)
    return bool(analysis.is_binary), bool(analysis.missing_means_zero)


def _optional_ids(
    result: pa.Table, column: str
) -> tuple[np.ndarray[Any, np.dtype[np.int64]], np.ndarray[Any, np.dtype[np.int64]]] | None:
    """Return an optional id column as values (nulls as 0) and a null flag, or ``None``."""
    if column not in result.column_names:
        return None
    import pyarrow as pa

    values = result.column(column)
    nulls = np.asarray(values.is_null().to_numpy(zero_copy_only=False), dtype=np.int64)
    filled = values.cast(pa.int64()).fill_null(pa.scalar(0, type=pa.int64()))
    return np.asarray(filled.to_numpy(zero_copy_only=False), dtype=np.int64), nulls


def _id_list(
    ids_and_nulls: tuple[np.ndarray[Any, np.dtype[np.int64]], np.ndarray[Any, np.dtype[np.int64]]]
    | None,
    first: np.ndarray[Any, np.dtype[np.intp]],
) -> list[int | None]:
    """Return the ids at the positions ``first``, with ``None`` for nulls."""
    if ids_and_nulls is None:
        return [None] * first.size
    ids, nulls = ids_and_nulls
    return [None if nulls[i] else int(ids[i]) for i in first.tolist()]


@dataclass(slots=True)
class _ExtractedCovariates:
    """In-memory Arrow table or sorted on-disk Parquet file holding extracted covariates."""

    table: pa.Table | None
    path: Path | None
    reference: pa.Table
    temp_dir: tempfile.TemporaryDirectory[str] | None = None


def run_analyses(
    adapter: Adapter,
    analyses: Sequence[CovariateAnalysis],
    context: ExtractionContext,
    *,
    exclude_concepts: Sequence[int] = (),
    exclude_descendants: bool = True,
    cohort_ids: Mapping[int, int] | None = None,
    definition_ids: Mapping[str, tuple[int, int]] | None = None,
    cohort_sources: Mapping[int, str] | None = None,
    scratch: ScratchSpace | None = None,
) -> tuple[pa.Table, pa.Table]:
    """Run each analysis against the cohort-row table.

    ``cohort_ids`` maps the id of a cohort used as a covariate to the id it has in this
    cohort table; ``definition_ids`` resolves definition-only covariate cohorts;
    ``cohort_sources`` maps ``spec_id`` to ``"existing"`` or ``"generated"`` when
    reading from a mixed union source; see `cohort_presence_sql`. ``scratch``
    manages temporary or work-schema tables; when omitted, a fresh
    `ScratchSpace` is opened and cleaned up automatically.

    Returns:
        The long-format covariates sorted by ``row_id`` and ``covariate_id``, and the
        reference sorted by ``covariate_id``.

    Raises:
        DataError: If two different structured keys give the same covariate id, or two
            analyses produce the same covariate.
    """
    extracted = run_analyses_disk_backed(
        adapter,
        analyses,
        context,
        exclude_concepts=exclude_concepts,
        exclude_descendants=exclude_descendants,
        cohort_ids=cohort_ids,
        definition_ids=definition_ids,
        cohort_sources=cohort_sources,
        scratch=scratch,
        allow_disk_backed=False,
    )
    assert extracted.table is not None
    return extracted.table, extracted.reference


def run_analyses_disk_backed(
    adapter: Adapter,
    analyses: Sequence[CovariateAnalysis],
    context: ExtractionContext,
    *,
    exclude_concepts: Sequence[int] = (),
    exclude_descendants: bool = True,
    cohort_ids: Mapping[int, int] | None = None,
    definition_ids: Mapping[str, tuple[int, int]] | None = None,
    cohort_sources: Mapping[int, str] | None = None,
    scratch: ScratchSpace | None = None,
    allow_disk_backed: bool = True,
) -> _ExtractedCovariates:
    """Run analyses, allowing spilled sorts to stay as an on-disk LZ4 Parquet file."""
    from prognos._db.connection import ScratchSpace

    group_tables: dict[tuple[str, bool], str] = {}
    if scratch is None:
        with ScratchSpace(adapter) as own_scratch:
            return _run_analyses(
                adapter,
                analyses,
                context,
                exclude_concepts=exclude_concepts,
                exclude_descendants=exclude_descendants,
                group_tables=group_tables,
                cohort_ids=cohort_ids,
                definition_ids=definition_ids,
                cohort_sources=cohort_sources,
                scratch=own_scratch,
                allow_disk_backed=allow_disk_backed,
            )
    try:
        return _run_analyses(
            adapter,
            analyses,
            context,
            exclude_concepts=exclude_concepts,
            exclude_descendants=exclude_descendants,
            group_tables=group_tables,
            cohort_ids=cohort_ids,
            definition_ids=definition_ids,
            cohort_sources=cohort_sources,
            scratch=scratch,
            allow_disk_backed=allow_disk_backed,
        )
    finally:
        for logical_name in list(group_tables.values()):
            scratch.drop(logical_name)


_SORT_DUCKDB_MIN_ROWS = 150_000_000
_SORT_DUCKDB_FALLBACK_ROWS = 250_000
_DEFAULT_SPILL_ROWS = 40_000_000
_DEFAULT_BASE_SPILL_ROWS = 25_000_000
_SPILL_ROWS = _DEFAULT_SPILL_ROWS
_BASE_SPILL_ROWS = _DEFAULT_BASE_SPILL_ROWS
_STREAM_FLUSH_ROWS = 2_000_000
_OBS_CONCEPTS_TABLE = "prognos_obs_concepts"


def _available_memory_bytes() -> int | None:
    """Return available system RAM in bytes from ``/proc/meminfo`` on Linux, or ``None``."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except (OSError, ValueError):
        return None
    return None


def _effective_spill_rows() -> int:
    """Return the RAM-aware row threshold above which covariate extraction spills to disk."""
    if _SPILL_ROWS != _DEFAULT_SPILL_ROWS:
        return _SPILL_ROWS
    avail = _available_memory_bytes()
    if avail is None:
        return 80_000_000
    return max(20_000_000, min(120_000_000, int((0.25 * avail) // 36)))


def _effective_base_spill_rows() -> int:
    """Return the RAM-aware row threshold above which client-side base rows spill to disk."""
    if _BASE_SPILL_ROWS != _DEFAULT_BASE_SPILL_ROWS:
        return _BASE_SPILL_ROWS
    avail = _available_memory_bytes()
    if avail is None:
        return 50_000_000
    return max(15_000_000, min(60_000_000, int((0.20 * avail) // 48)))


def _sort_long_covariates(data_parts: list[pa.Table]) -> pa.Table:
    """Concatenate and sort long covariate tables by ``(row_id, covariate_id, day_offset)``."""
    import pyarrow as pa

    if not data_parts:
        return covariates_schema().empty_table()
    total_rows = sum(part.num_rows for part in data_parts)
    if (
        total_rows > 0
        and (native := native_module()) is not None
        and all(
            part.column("day_offset").null_count == part.num_rows
            and part.column("row_id").null_count == 0
            and part.column("covariate_id").null_count == 0
            and part.column("value").null_count == 0
            for part in data_parts
        )
    ):
        row_chunks: list[NDArray[Any]] = []
        cov_chunks: list[NDArray[Any]] = []
        val_chunks: list[NDArray[Any]] = []
        for part in data_parts:
            row_idx = part.schema.get_field_index("row_id")
            cov_idx = part.schema.get_field_index("covariate_id")
            val_idx = part.schema.get_field_index("value")
            for batch in part.to_batches():
                if batch.num_rows == 0:
                    continue
                r = batch.column(row_idx).to_numpy(zero_copy_only=False)
                if r.dtype not in (np.int32, np.int64):
                    r = r.astype(np.int32, copy=False)
                c = batch.column(cov_idx).to_numpy(zero_copy_only=False)
                if c.dtype not in (np.int32, np.int64):
                    c = c.astype(np.int64, copy=False)
                v = batch.column(val_idx).to_numpy(zero_copy_only=False)
                if v.dtype not in (np.float32, np.float64):
                    v = v.astype(np.float32, copy=False)
                row_chunks.append(r)
                cov_chunks.append(c)
                val_chunks.append(v)
        sorted_out = native.sort_covariates_chunks(row_chunks, cov_chunks, val_chunks)
        del row_chunks, cov_chunks, val_chunks
        if sorted_out is not None:
            data_parts.clear()
            pa.default_memory_pool().release_unused()
            kept_r, kept_c, kept_v = sorted_out
            return pa.table(
                [
                    pa.array(kept_r, type=pa.int32()),
                    pa.array(kept_c, type=pa.int64()),
                    pa.array(kept_v, type=pa.float32()),
                    pa.nulls(kept_r.size, type=pa.int32()),
                ],
                schema=covariates_schema(),
            )
    data = pa.concat_tables(data_parts)
    data_parts.clear()
    pa.default_memory_pool().release_unused()
    if total_rows <= _SORT_DUCKDB_FALLBACK_ROWS:
        # day_offset breaks ties between dated events, so the order is the same on
        # every platform.
        return data.sort_by(
            [("row_id", "ascending"), ("covariate_id", "ascending"), ("day_offset", "ascending")]
        )

    from prognos._db.connection import duckdb_relation_to_arrow, import_duckdb

    duckdb = import_duckdb()
    schema = covariates_schema()
    threads = max(1, min(os.cpu_count() or 4, 8))
    with _make_spill_dir("prognos_sort_") as tmp_dir:
        con = duckdb.connect(":memory:")
        try:
            escaped_tmp = tmp_dir.replace("'", "''")
            con.execute(f"SET temp_directory = '{escaped_tmp}'")
            con.execute(f"SET memory_limit = '{_external_sort_memory_limit()}'")
            con.execute(f"SET threads = {threads}")
            con.register("__prognos_raw", data)
            sorted_rel = con.sql(
                "SELECT CAST(row_id AS INTEGER) AS row_id, "
                "CAST(covariate_id AS BIGINT) AS covariate_id, "
                "CAST(value AS REAL) AS value, "
                "CAST(day_offset AS INTEGER) AS day_offset "
                'FROM "__prognos_raw" '
                "ORDER BY row_id ASC, covariate_id ASC, day_offset ASC NULLS LAST"
            )
            sorted_table = duckdb_relation_to_arrow(sorted_rel)
            con.unregister("__prognos_raw")
        finally:
            con.close()
    if sorted_table.schema != schema:
        if sorted_table.column_names != schema.names:
            sorted_table = sorted_table.select(schema.names)
        sorted_table = sorted_table.cast(schema)
    return sorted_table


def _spill_root() -> str | None:
    """Return optional parent dir for spill/sort temp dirs (honors ``PROGNOS_SCRATCH_DIR``)."""
    root = os.environ.get("PROGNOS_SCRATCH_DIR")
    if root:
        path = Path(root).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        return str(path)
    return None


def _make_spill_dir(prefix: str) -> tempfile.TemporaryDirectory[str]:
    """Create a temporary directory under ``PROGNOS_SCRATCH_DIR`` if set, else system temp."""
    root = _spill_root()
    if root is None:
        return tempfile.TemporaryDirectory(prefix=prefix)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=root)


def _external_sort_memory_limit() -> str:
    """Return a RAM-aware DuckDB memory_limit string for external covariate sorting."""
    override = os.environ.get("PROGNOS_SORT_MEMORY_LIMIT")
    if override:
        return override.strip()
    avail = _available_memory_bytes()
    if avail is None:
        return "2GB"
    gb = max(2, min(16, int((0.25 * avail) // (1024**3))))
    return f"{gb}GB"


def _sort_spilled_to_parquet(paths: Sequence[str], spill_dir: Path, out_path: Path) -> Path:
    """Sort spilled Parquet chunks via external DuckDB directly into an LZ4 Parquet file."""
    from prognos._db.connection import import_duckdb

    duckdb = import_duckdb()
    threads = max(1, min(os.cpu_count() or 4, 8))
    duck_tmp = spill_dir / "duck_tmp"
    duck_tmp.mkdir(parents=True, exist_ok=True)
    file_list = ", ".join("'" + path.replace("'", "''") + "'" for path in paths)
    partial = out_path.with_name(out_path.name + ".partial")
    escaped_out = str(partial).replace("'", "''")
    mem_limit = _external_sort_memory_limit().replace("'", "''")
    con = duckdb.connect(":memory:")
    try:
        escaped_tmp = str(duck_tmp).replace("'", "''")
        con.execute(f"SET temp_directory = '{escaped_tmp}'")
        con.execute(f"SET memory_limit = '{mem_limit}'")
        con.execute(f"SET threads = {threads}")
        con.execute(
            f"COPY (SELECT CAST(row_id AS INTEGER) AS row_id, "
            f"CAST(covariate_id AS BIGINT) AS covariate_id, "
            f"CAST(value AS REAL) AS value, "
            f"CAST(day_offset AS INTEGER) AS day_offset "
            f"FROM read_parquet([{file_list}]) "
            f"ORDER BY row_id ASC, covariate_id ASC, day_offset ASC NULLS LAST) "
            f"TO '{escaped_out}' (FORMAT PARQUET, COMPRESSION LZ4, ROW_GROUP_SIZE 1000000)"
        )
    finally:
        con.close()
    os.replace(partial, out_path)
    for path in paths:
        Path(path).unlink(missing_ok=True)
    return out_path


def _sort_spilled_covariates(paths: Sequence[str], spill_dir: Path) -> pa.Table:
    """Sort spilled Parquet covariate chunks using bounded-memory external DuckDB sort."""
    from prognos._db.connection import duckdb_relation_to_arrow, import_duckdb

    duckdb = import_duckdb()
    schema = covariates_schema()
    threads = max(1, min(os.cpu_count() or 4, 8))
    duck_tmp = spill_dir / "duck_tmp"
    duck_tmp.mkdir(parents=True, exist_ok=True)
    file_list = ", ".join("'" + path.replace("'", "''") + "'" for path in paths)
    mem_limit = _external_sort_memory_limit().replace("'", "''")
    con = duckdb.connect(":memory:")
    try:
        escaped_tmp = str(duck_tmp).replace("'", "''")
        con.execute(f"SET temp_directory = '{escaped_tmp}'")
        con.execute(f"SET memory_limit = '{mem_limit}'")
        con.execute(f"SET threads = {threads}")
        sorted_rel = con.sql(
            "SELECT CAST(row_id AS INTEGER) AS row_id, "
            "CAST(covariate_id AS BIGINT) AS covariate_id, "
            "CAST(value AS REAL) AS value, "
            "CAST(day_offset AS INTEGER) AS day_offset "
            f"FROM read_parquet([{file_list}]) "
            "ORDER BY row_id ASC, covariate_id ASC, day_offset ASC NULLS LAST"
        )
        sorted_table = duckdb_relation_to_arrow(sorted_rel)
    finally:
        con.close()
    if sorted_table.schema != schema:
        if sorted_table.column_names != schema.names:
            sorted_table = sorted_table.select(schema.names)
        sorted_table = sorted_table.cast(schema)
    return sorted_table


def _concept_group_table(
    adapter: Adapter,
    context: ExtractionContext,
    concepts: Concepts,
    *,
    group_tables: dict[tuple[str, bool], str],
    scratch: ScratchSpace,
) -> str | None:
    """Return the cached scratch table holding ancestor concept groups, or ``None``."""
    if not concepts.ancestors:
        return None
    group = (concepts.domain, concepts.eras and concepts.domain == "drug")
    if group not in group_tables:
        logical = f"prognos_groups_{group[0]}{'_era' if group[1] else ''}"
        scratch.create(
            logical,
            concept_groups_sql(
                adapter.dialect, context.cdm_schema, concepts.domain, eras=concepts.eras
            ),
            indexes=(("descendant_concept_id",),),
        )
        group_tables[group] = logical
    return scratch.ref(group_tables[group])


def _filter_excluded_keys(
    result: pa.Table,
    excluded_array: pa.Array | None,
    analysis: CovariateAnalysis,
) -> pa.Table:
    """Drop concept rows present in ``excluded_array`` for concept-keyed analyses."""
    if excluded_array is None or not _keyed_by_concept(analysis):
        return result
    import pyarrow as pa
    import pyarrow.compute as pc

    key_col = result.column("covariate_key").cast(pa.int64())
    in_excluded = pc.fill_null(
        pc.is_in(key_col, value_set=excluded_array),
        pa.scalar(False, type=pa.bool_()),
    )
    keep_mask = pc.invert(in_excluded)
    assert isinstance(keep_mask, pa.Array | pa.ChunkedArray)
    return result.filter(keep_mask)


def _register_covariates(
    analysis: CovariateAnalysis,
    triples: Sequence[tuple[int, int | None, int | None]],
    names: Sequence[Any],
    *,
    named: bool,
    keys_by_id: dict[int, tuple[object, ...]],
    reference_rows: dict[int, dict[str, Any]],
    unnamed: list[tuple[int, str, int]],
) -> NDArray[np.int64]:
    """Hash ``triples`` into 63-bit covariate ids and register reference rows."""
    from prognos.covariates import Demographics

    identity = analysis_identity(analysis)
    label = analysis_label(analysis)
    window = analysis.window
    window_start = None if window is None else window.start
    window_end = None if window is None else window.end
    demographics = isinstance(analysis, Demographics)
    ids = np.empty(len(triples), dtype=np.int64)
    for i, ((key, unit, value_concept), raw_name) in enumerate(zip(triples, names, strict=True)):
        structured = (identity, key, unit, value_concept, window_start, window_end)
        cid = covariate_id(structured)
        if cid in keys_by_id:
            same = keys_by_id[cid] == structured
            raise DataError(
                message(
                    "Two analyses produce the same covariate."
                    if same
                    else "Two covariates have the same covariate id.",
                    "A covariate id must identify exactly one covariate."
                    if same
                    else "Covariate ids are 63 bits of a hash; two keys collided.",
                    "Remove the duplicate analysis."
                    if same
                    else "Report this to the prognos developers.",
                    (keys_by_id[cid], structured),
                )
            )
        keys_by_id[cid] = structured
        ids[i] = cid
        if not named:
            name = f"{label}: concept {key}"
            unnamed.append((cid, label, key))
        elif demographics:
            name = str(raw_name)
        else:
            name = f"{label}: {raw_name}"
        is_binary, missing_means_zero = _covariate_kind(analysis, key)
        reference_rows[cid] = {
            "covariate_id": cid,
            "name": name,
            "analysis": identity,
            "concept_id": key,
            "unit_concept_id": unit,
            "value_concept_id": value_concept,
            "window_start": window_start,
            "window_end": window_end,
            "is_binary": is_binary,
            "missing_means_zero": missing_means_zero,
        }
    return ids


def _stream_query_tables(
    adapter: Adapter,
    sql: str,
    *,
    max_rows: int = _STREAM_FLUSH_ROWS,
    required_columns: Sequence[str] = (),
    owner: str | None = None,
) -> Iterator[pa.Table]:
    """Stream SQL results via ``adapter.fetch_batches`` as bounded Arrow tables."""
    import pyarrow as pa

    buf: list[pa.RecordBatch] = []
    buffered_rows = 0
    checked = False
    for batch in adapter.fetch_batches(f"{COVARIATE_TAG}\n{sql}", batch_size=524_288):
        if required_columns and not checked:
            missing_cols = [col for col in required_columns if col not in batch.schema.names]
            if missing_cols:
                who = f"{owner}.build_sql" if owner else "Covariate query"
                raise DataError(
                    message(
                        f"{who} returned a query missing required column(s): "
                        f"{', '.join(missing_cols)}.",
                        "Every covariate query must select row_id, covariate_key, and "
                        "value (plus optional covariate_name, day_offset, "
                        "unit_concept_id, value_concept_id).",
                        "Update build_sql() to alias those columns.",
                        list(batch.schema.names),
                    )
                )
            checked = True
        if batch.num_rows == 0:
            continue
        buf.append(batch)
        buffered_rows += batch.num_rows
        if buffered_rows >= max_rows:
            yield pa.Table.from_batches(buf)
            buf.clear()
            buffered_rows = 0
    if buf:
        yield pa.Table.from_batches(buf)


def _group_progress_label(group_analyses: Sequence[Concepts]) -> str:
    """Return a concise human-readable label for a fused ``Concepts`` group."""
    first = group_analyses[0]
    kind = "era" if first.eras else "occurrence"
    if first.value != "presence":
        kind += f" {first.value}"
    base = f"{first.domain} {kind}"
    if first.ancestors:
        base += " + ancestors"
    if len(group_analyses) > 1:
        return f"{base} ({len(group_analyses)} windows)"
    return base


def _expand_concepts_group_client_side(
    adapter: Adapter,
    context: ExtractionContext,
    group_analyses: Sequence[Concepts],
    *,
    base_sql: str,
    enclosing_idx: int | None,
    flag_indices: Sequence[int],
    native: Any,  # noqa: ANN401
    excluded_np: NDArray[np.int64] | None,
    scratch: ScratchSpace,
    ancestor_edge_cache: dict[
        tuple[str, bool], tuple[set[int], list[NDArray[np.int64]], list[NDArray[np.int64]]]
    ],
    keys_by_id: dict[int, tuple[object, ...]],
    reference_rows: dict[int, dict[str, Any]],
    unnamed: list[tuple[int, str, int]],
    append_part: Any,  # noqa: ANN401
    progress: ProgressScope | None = None,
    progress_prefix: str = "",
) -> int:
    """Stream unexpanded base concept rows and expand ancestor groups in Rust."""
    import pyarrow as pa

    concepts = group_analyses[0]
    n_flags = len(flag_indices)
    row_chunks: list[NDArray[Any]] = []
    conc_chunks: list[NDArray[Any]] = []
    flag_chunks_by_w: list[list[NDArray[Any]]] = [[] for _ in flag_indices]
    obs_cid_chunks: list[NDArray[np.int64]] = []
    base_rows = 0
    emitted_rows = 0
    base_spill_limit = _effective_base_spill_rows()
    base_spill_dir: tempfile.TemporaryDirectory[str] | None = None
    base_writers: dict[int, Any] = {}
    base_bucket_paths: dict[int, Path] = {}
    base_schema = pa.schema(
        [
            pa.field("row_id", pa.int32()),
            pa.field("concept_id", pa.int64()),
            pa.field("mask", pa.uint64()),
        ]
    )

    def _spill_base_batch(
        r_arr: NDArray[Any],
        c_arr: NDArray[Any],
        m_arr: NDArray[np.uint64],
    ) -> None:
        import pyarrow.parquet as pq

        assert base_spill_dir is not None
        r32 = r_arr.astype(np.int32, copy=False)
        c64 = c_arr.astype(np.int64, copy=False)
        bids = (r32 >> 16) & 15
        for b_id in np.unique(bids).tolist():
            sel = bids == b_id
            tbl = pa.table(
                [
                    pa.array(r32[sel], type=pa.int32()),
                    pa.array(c64[sel], type=pa.int64()),
                    pa.array(m_arr[sel], type=pa.uint64()),
                ],
                schema=base_schema,
            )
            writer = base_writers.get(b_id)
            if writer is None:
                bpath = Path(base_spill_dir.name) / f"base_{b_id:02d}.parquet"
                base_bucket_paths[b_id] = bpath
                writer = pq.ParquetWriter(bpath, base_schema, compression="lz4")
                base_writers[b_id] = writer
            writer.write_table(tbl)

    try:
        try:
            for batch in adapter.fetch_batches(f"{COVARIATE_TAG}\n{base_sql}", batch_size=524_288):
                if batch.num_rows == 0:
                    continue
                r_i = batch.schema.get_field_index("row_id")
                c_i = batch.schema.get_field_index("concept_id")
                f_idx_cols = [batch.schema.get_field_index(f"_w{j}") for j in flag_indices]
                r_np = np.asarray(batch.column(r_i).to_numpy(zero_copy_only=False))
                if r_np.dtype not in (np.int32, np.int64):
                    r_np = r_np.astype(np.int32, copy=False)
                c_np = np.asarray(batch.column(c_i).to_numpy(zero_copy_only=False))
                if c_np.dtype not in (np.int32, np.int64):
                    c_np = c_np.astype(np.int64, copy=False)
                obs_cid_chunks.append(native.unique_int64_chunks([c_np]))
                f_np = []
                for fi in f_idx_cols:
                    f_col = batch.column(fi)
                    if f_col.null_count:
                        f_col = cast("Any", f_col).fill_null(0)
                    f_arr = np.asarray(f_col.to_numpy(zero_copy_only=False))
                    if f_arr.dtype not in (
                        np.bool_,
                        np.int8,
                        np.uint8,
                        np.int16,
                        np.int32,
                        np.int64,
                    ):
                        f_arr = f_arr.astype(np.int8, copy=False)
                    f_np.append(f_arr)
                base_rows += batch.num_rows
                if progress is not None:
                    progress.update(f"{progress_prefix} ({format_rows(base_rows)} base rows)")
                if base_spill_dir is None and base_rows > base_spill_limit:
                    base_spill_dir = _make_spill_dir("prognos_base_")
                    for k_i in range(len(row_chunks)):
                        m_k = (
                            native.pack_flag_columns(
                                [flag_chunks_by_w[w][k_i] for w in range(n_flags)]
                            )
                            if n_flags
                            else np.zeros(row_chunks[k_i].size, dtype=np.uint64)
                        )
                        _spill_base_batch(row_chunks[k_i], conc_chunks[k_i], m_k)
                    row_chunks.clear()
                    conc_chunks.clear()
                    for fc_list in flag_chunks_by_w:
                        fc_list.clear()
                if base_spill_dir is not None:
                    m_cur = (
                        native.pack_flag_columns(f_np)
                        if n_flags
                        else np.zeros(r_np.size, dtype=np.uint64)
                    )
                    _spill_base_batch(r_np, c_np, m_cur)
                else:
                    row_chunks.append(r_np)
                    conc_chunks.append(c_np)
                    for w_pos, f_arr in enumerate(f_np):
                        flag_chunks_by_w[w_pos].append(f_arr)
        finally:
            for writer in base_writers.values():
                writer.close()
            base_writers.clear()

        if base_rows == 0:
            return 0
        obs_uniq = native.unique_int64_chunks(obs_cid_chunks)
        del obs_cid_chunks
        gkey = (concepts.domain, concepts.eras and concepts.domain == "drug")
        cached = ancestor_edge_cache.get(gkey)
        if cached is None:
            queried_cids: set[int] = set()
            desc_parts: list[NDArray[np.int64]] = []
            anc_parts: list[NDArray[np.int64]] = []
            ancestor_edge_cache[gkey] = (queried_cids, desc_parts, anc_parts)
        else:
            queried_cids, desc_parts, anc_parts = cached
        unseen = [int(c) for c in obs_uniq.tolist() if int(c) not in queried_cids]
        del obs_uniq
        if unseen:
            if progress is not None:
                progress.update(f"{progress_prefix}: looking up {len(unseen):,} concept ancestors")
            if not adapter.dialect.has_temporary_tables:
                edge_tables: list[pa.Table] = []
                for start in range(0, len(unseen), _IN_CLAUSE_CHUNK_SIZE):
                    chunk = unseen[start : start + _IN_CLAUSE_CHUNK_SIZE]
                    part_edges = adapter.fetch_arrow(
                        concept_groups_for_descendants_sql(
                            adapter.dialect,
                            context.cdm_schema,
                            concepts.domain,
                            eras=concepts.eras,
                            descendant_ids=chunk,
                        )
                    )
                    if part_edges.num_rows > 0:
                        edge_tables.append(part_edges)
                edges = (
                    pa.concat_tables(edge_tables)
                    if len(edge_tables) > 1
                    else (
                        edge_tables[0]
                        if edge_tables
                        else pa.table(
                            {
                                "descendant_concept_id": pa.array([], type=pa.int64()),
                                "ancestor_concept_id": pa.array([], type=pa.int64()),
                            }
                        )
                    )
                )
            else:
                obs_ref = scratch.upload(
                    _OBS_CONCEPTS_TABLE,
                    pa.table({"concept_id": pa.array(unseen, type=pa.int64())}),
                    indexes=(("concept_id",),),
                )
                try:
                    edges = adapter.fetch_arrow(
                        concept_groups_for_descendants_sql(
                            adapter.dialect,
                            context.cdm_schema,
                            concepts.domain,
                            eras=concepts.eras,
                            descendants_table=obs_ref,
                        )
                    )
                finally:
                    scratch.drop(_OBS_CONCEPTS_TABLE)
            queried_cids.update(unseen)
            if edges.num_rows > 0:
                desc_parts.append(
                    np.asarray(
                        edges.column("descendant_concept_id").to_numpy(zero_copy_only=False),
                        dtype=np.int64,
                    )
                )
                anc_parts.append(
                    np.asarray(
                        edges.column("ancestor_concept_id").to_numpy(zero_copy_only=False),
                        dtype=np.int64,
                    )
                )
        if desc_parts:
            all_desc = desc_parts[0] if len(desc_parts) == 1 else np.concatenate(desc_parts)
            all_anc = anc_parts[0] if len(anc_parts) == 1 else np.concatenate(anc_parts)
            desc_keys, edge_off, edge_anc = native.build_ancestor_csr(
                all_desc, all_anc, excluded_np
            )
        else:
            empty = np.empty(0, dtype=np.int64)
            desc_keys, edge_off, edge_anc = empty, np.zeros(1, dtype=np.int64), empty

        has_enclosing = enclosing_idx is not None
        win_slots: list[int] = ([enclosing_idx] if enclosing_idx is not None else []) + list(
            flag_indices
        )
        win_maps: list[dict[int, int]] = [{} for _ in win_slots]
        expander = native.ConceptExpander(desc_keys, edge_off, edge_anc, excluded_np)

        def _expand_one_bucket(
            b_rows: NDArray[Any],
            b_concs: NDArray[Any],
            b_masks: NDArray[np.uint64],
        ) -> None:
            win_pairs, win_uniqs = expander.expand_bucket(
                b_rows,
                b_concs,
                b_masks,
                n_flags=n_flags,
                has_enclosing=has_enclosing,
            )
            for w_pos, a_pos in enumerate(win_slots):
                c_analysis = group_analyses[a_pos]
                out_r, out_k = win_pairs[w_pos]
                if out_r.size == 0:
                    continue
                uniq_arr = win_uniqs[w_pos]
                uniq_list = uniq_arr.tolist()
                kmap = win_maps[w_pos]
                new_keys = [int(k) for k in uniq_list if int(k) not in kmap]
                if new_keys:
                    new_ids = _register_covariates(
                        c_analysis,
                        [(k, None, None) for k in new_keys],
                        [None] * len(new_keys),
                        named=False,
                        keys_by_id=keys_by_id,
                        reference_rows=reference_rows,
                        unnamed=unnamed,
                    )
                    for k, cid in zip(new_keys, new_ids.tolist(), strict=True):
                        kmap[k] = int(cid)
                all_cids = np.array([kmap[int(k)] for k in uniq_list], dtype=np.int64)
                mapped_ids = native.map_int64_chunks_to_ids([out_k], uniq_arr, all_cids)
                n_kept = out_r.size
                nonlocal emitted_rows
                emitted_rows += n_kept
                append_part(
                    pa.table(
                        [
                            pa.array(out_r, type=pa.int32()),
                            pa.array(mapped_ids, type=pa.int64()),
                            pa.array(np.ones(n_kept, dtype=np.float32), type=pa.float32()),
                            pa.nulls(n_kept, pa.int32()),
                        ],
                        schema=covariates_schema(),
                    )
                )

        if progress is not None:
            progress.update(
                f"{progress_prefix}: expanding ancestors ({format_rows(base_rows)} base rows)"
            )
        if base_spill_dir is None:
            n_buckets = max(1, min(64, (base_rows + 1_999_999) // 2_000_000))
            buckets = native.partition_concept_base(
                row_chunks, conc_chunks, flag_chunks_by_w, n_buckets
            )
            del row_chunks, conc_chunks, flag_chunks_by_w
            for b_rows, b_concs, b_masks in buckets:
                _expand_one_bucket(b_rows, b_concs, b_masks)
            del buckets
        else:
            import pyarrow.parquet as pq

            for b_id in sorted(base_bucket_paths):
                bpath = base_bucket_paths[b_id]
                bt = pq.read_table(bpath)
                bpath.unlink(missing_ok=True)
                br = np.asarray(bt.column("row_id").to_numpy(zero_copy_only=False), dtype=np.int32)
                bc = np.asarray(
                    bt.column("concept_id").to_numpy(zero_copy_only=False), dtype=np.int64
                )
                bm = np.asarray(bt.column("mask").to_numpy(zero_copy_only=False), dtype=np.uint64)
                del bt
                _expand_one_bucket(br, bc, bm)
    finally:
        if base_spill_dir is not None:
            base_spill_dir.cleanup()
    pa.default_memory_pool().release_unused()
    return emitted_rows


def _expand_concepts_count_group_client_side(
    adapter: Adapter,
    context: ExtractionContext,
    group_analyses: Sequence[Concepts],
    *,
    base_sql: str,
    flag_indices: Sequence[int],
    native: Any,  # noqa: ANN401
    excluded_np: NDArray[np.int64] | None,
    scratch: ScratchSpace,
    ancestor_edge_cache: dict[
        tuple[str, bool], tuple[set[int], list[NDArray[np.int64]], list[NDArray[np.int64]]]
    ],
    keys_by_id: dict[int, tuple[object, ...]],
    reference_rows: dict[int, dict[str, Any]],
    unnamed: list[tuple[int, str, int]],
    append_part: Any,  # noqa: ANN401
    progress: ProgressScope | None = None,
    progress_prefix: str = "",
) -> int:
    """Stream unexpanded per-concept count rows and roll up ancestors additively in Rust."""
    import pyarrow as pa

    concepts = group_analyses[0]
    n_wins = len(flag_indices)
    row_chunks: list[NDArray[np.int32]] = []
    conc_chunks: list[NDArray[np.int64]] = []
    val_chunks_by_w: list[list[NDArray[np.float32]]] = [[] for _ in flag_indices]
    obs_cid_chunks: list[NDArray[np.int64]] = []
    base_rows = 0
    emitted_rows = 0
    base_spill_limit = _effective_base_spill_rows()
    base_spill_dir: tempfile.TemporaryDirectory[str] | None = None
    base_writers: dict[int, Any] = {}
    base_bucket_paths: dict[int, Path] = {}
    base_schema = pa.schema(
        [
            pa.field("row_id", pa.int32()),
            pa.field("concept_id", pa.int64()),
            *[pa.field(f"_w{j}", pa.float32()) for j in flag_indices],
        ]
    )

    def _spill_count_batch(
        r_arr: NDArray[np.int32],
        c_arr: NDArray[np.int64],
        v_arrs: Sequence[NDArray[np.float32]],
    ) -> None:
        import pyarrow.parquet as pq

        assert base_spill_dir is not None
        bids = (r_arr >> 16) & 15
        for b_id in np.unique(bids).tolist():
            sel = bids == b_id
            cols = [
                pa.array(r_arr[sel], type=pa.int32()),
                pa.array(c_arr[sel], type=pa.int64()),
                *[pa.array(va[sel], type=pa.float32()) for va in v_arrs],
            ]
            tbl = pa.table(cols, schema=base_schema)
            writer = base_writers.get(b_id)
            if writer is None:
                bpath = Path(base_spill_dir.name) / f"base_cnt_{b_id:02d}.parquet"
                base_bucket_paths[b_id] = bpath
                writer = pq.ParquetWriter(bpath, base_schema, compression="lz4")
                base_writers[b_id] = writer
            writer.write_table(tbl)

    try:
        try:
            for batch in adapter.fetch_batches(f"{COVARIATE_TAG}\n{base_sql}", batch_size=524_288):
                if batch.num_rows == 0:
                    continue
                r_i = batch.schema.get_field_index("row_id")
                c_i = batch.schema.get_field_index("concept_id")
                v_idx_cols = [batch.schema.get_field_index(f"_w{j}") for j in flag_indices]
                r_np = np.asarray(batch.column(r_i).to_numpy(zero_copy_only=False), dtype=np.int32)
                c_np = np.asarray(batch.column(c_i).to_numpy(zero_copy_only=False), dtype=np.int64)
                obs_cid_chunks.append(native.unique_int64_chunks([c_np]))
                v_np: list[NDArray[np.float32]] = []
                for vi in v_idx_cols:
                    v_col = batch.column(vi)
                    if v_col.null_count:
                        v_col = cast("Any", v_col).fill_null(0.0)
                    v_np.append(np.asarray(v_col.to_numpy(zero_copy_only=False), dtype=np.float32))
                base_rows += batch.num_rows
                if progress is not None:
                    progress.update(f"{progress_prefix} ({format_rows(base_rows)} base rows)")
                if base_spill_dir is None and base_rows > base_spill_limit:
                    base_spill_dir = _make_spill_dir("prognos_base_cnt_")
                    for k_i in range(len(row_chunks)):
                        _spill_count_batch(
                            row_chunks[k_i],
                            conc_chunks[k_i],
                            [val_chunks_by_w[w][k_i] for w in range(n_wins)],
                        )
                    row_chunks.clear()
                    conc_chunks.clear()
                    for vc_list in val_chunks_by_w:
                        vc_list.clear()
                if base_spill_dir is not None:
                    _spill_count_batch(r_np, c_np, v_np)
                else:
                    row_chunks.append(r_np)
                    conc_chunks.append(c_np)
                    for w_pos, v_arr in enumerate(v_np):
                        val_chunks_by_w[w_pos].append(v_arr)
        finally:
            for writer in base_writers.values():
                writer.close()
            base_writers.clear()

        if base_rows == 0:
            return 0
        obs_uniq = native.unique_int64_chunks(obs_cid_chunks)
        del obs_cid_chunks
        gkey = (concepts.domain, concepts.eras and concepts.domain == "drug")
        cached = ancestor_edge_cache.get(gkey)
        if cached is None:
            queried_cids: set[int] = set()
            desc_parts: list[NDArray[np.int64]] = []
            anc_parts: list[NDArray[np.int64]] = []
            ancestor_edge_cache[gkey] = (queried_cids, desc_parts, anc_parts)
        else:
            queried_cids, desc_parts, anc_parts = cached
        unseen = [int(c) for c in obs_uniq.tolist() if int(c) not in queried_cids]
        del obs_uniq
        if unseen:
            if progress is not None:
                progress.update(f"{progress_prefix}: looking up {len(unseen):,} concept ancestors")
            if not adapter.dialect.has_temporary_tables:
                edge_tables: list[pa.Table] = []
                for start in range(0, len(unseen), _IN_CLAUSE_CHUNK_SIZE):
                    chunk = unseen[start : start + _IN_CLAUSE_CHUNK_SIZE]
                    part_edges = adapter.fetch_arrow(
                        concept_groups_for_descendants_sql(
                            adapter.dialect,
                            context.cdm_schema,
                            concepts.domain,
                            eras=concepts.eras,
                            descendant_ids=chunk,
                        )
                    )
                    if part_edges.num_rows > 0:
                        edge_tables.append(part_edges)
                edges = (
                    pa.concat_tables(edge_tables)
                    if len(edge_tables) > 1
                    else (
                        edge_tables[0]
                        if edge_tables
                        else pa.table(
                            {
                                "descendant_concept_id": pa.array([], type=pa.int64()),
                                "ancestor_concept_id": pa.array([], type=pa.int64()),
                            }
                        )
                    )
                )
            else:
                obs_ref = scratch.upload(
                    _OBS_CONCEPTS_TABLE,
                    pa.table({"concept_id": pa.array(unseen, type=pa.int64())}),
                    indexes=(("concept_id",),),
                )
                try:
                    edges = adapter.fetch_arrow(
                        concept_groups_for_descendants_sql(
                            adapter.dialect,
                            context.cdm_schema,
                            concepts.domain,
                            eras=concepts.eras,
                            descendants_table=obs_ref,
                        )
                    )
                finally:
                    scratch.drop(_OBS_CONCEPTS_TABLE)
            queried_cids.update(unseen)
            if edges.num_rows > 0:
                desc_parts.append(
                    np.asarray(
                        edges.column("descendant_concept_id").to_numpy(zero_copy_only=False),
                        dtype=np.int64,
                    )
                )
                anc_parts.append(
                    np.asarray(
                        edges.column("ancestor_concept_id").to_numpy(zero_copy_only=False),
                        dtype=np.int64,
                    )
                )
        if desc_parts:
            all_desc = desc_parts[0] if len(desc_parts) == 1 else np.concatenate(desc_parts)
            all_anc = anc_parts[0] if len(anc_parts) == 1 else np.concatenate(anc_parts)
            desc_keys, edge_off, edge_anc = native.build_ancestor_csr(
                all_desc, all_anc, excluded_np
            )
        else:
            empty = np.empty(0, dtype=np.int64)
            desc_keys, edge_off, edge_anc = empty, np.zeros(1, dtype=np.int64), empty

        win_maps: list[dict[int, int]] = [{} for _ in flag_indices]
        expander = native.ConceptExpander(desc_keys, edge_off, edge_anc, excluded_np)

        rollup_mode = "max" if concepts.value == "recency" else "sum"

        def _expand_count_bucket(
            b_rows: NDArray[np.int32],
            b_concs: NDArray[np.int64],
            b_counts: list[NDArray[np.float32]],
        ) -> None:
            win_triples, win_uniqs = expander.expand_count_bucket(
                b_rows, b_concs, b_counts, mode=rollup_mode
            )
            for w_pos, a_pos in enumerate(flag_indices):
                c_analysis = group_analyses[a_pos]
                out_r, out_k, out_v = win_triples[w_pos]
                if out_r.size == 0:
                    continue
                uniq_arr = win_uniqs[w_pos]
                uniq_list = uniq_arr.tolist()
                kmap = win_maps[w_pos]
                new_keys = [int(k) for k in uniq_list if int(k) not in kmap]
                if new_keys:
                    new_ids = _register_covariates(
                        c_analysis,
                        [(k, None, None) for k in new_keys],
                        [None] * len(new_keys),
                        named=False,
                        keys_by_id=keys_by_id,
                        reference_rows=reference_rows,
                        unnamed=unnamed,
                    )
                    for k, cid in zip(new_keys, new_ids.tolist(), strict=True):
                        kmap[k] = int(cid)
                all_cids = np.array([kmap[int(k)] for k in uniq_list], dtype=np.int64)
                mapped_ids = native.map_int64_chunks_to_ids([out_k], uniq_arr, all_cids)
                n_kept = out_r.size
                nonlocal emitted_rows
                emitted_rows += n_kept
                append_part(
                    pa.table(
                        [
                            pa.array(out_r, type=pa.int32()),
                            pa.array(mapped_ids, type=pa.int64()),
                            pa.array(out_v, type=pa.float32()),
                            pa.nulls(n_kept, pa.int32()),
                        ],
                        schema=covariates_schema(),
                    )
                )

        if progress is not None:
            progress.update(
                f"{progress_prefix}: expanding count ancestors ({format_rows(base_rows)} base rows)"
            )
        if base_spill_dir is None:
            all_r = row_chunks[0] if len(row_chunks) == 1 else np.concatenate(row_chunks)
            all_c = conc_chunks[0] if len(conc_chunks) == 1 else np.concatenate(conc_chunks)
            all_vs = [vc[0] if len(vc) == 1 else np.concatenate(vc) for vc in val_chunks_by_w]
            del row_chunks, conc_chunks, val_chunks_by_w
            _expand_count_bucket(all_r, all_c, all_vs)
        else:
            import pyarrow.parquet as pq

            for b_id in sorted(base_bucket_paths):
                bpath = base_bucket_paths[b_id]
                bt = pq.read_table(bpath)
                bpath.unlink(missing_ok=True)
                br = np.asarray(bt.column("row_id").to_numpy(zero_copy_only=False), dtype=np.int32)
                bc = np.asarray(
                    bt.column("concept_id").to_numpy(zero_copy_only=False), dtype=np.int64
                )
                bvs = [
                    np.asarray(bt.column(f"_w{j}").to_numpy(zero_copy_only=False), dtype=np.float32)
                    for j in flag_indices
                ]
                del bt
                _expand_count_bucket(br, bc, bvs)
    finally:
        if base_spill_dir is not None:
            base_spill_dir.cleanup()
    pa.default_memory_pool().release_unused()
    return emitted_rows


def _run_analyses(
    adapter: Adapter,
    analyses: Sequence[CovariateAnalysis],
    context: ExtractionContext,
    *,
    exclude_concepts: Sequence[int] = (),
    exclude_descendants: bool,
    group_tables: dict[tuple[str, bool], str],
    cohort_ids: Mapping[int, int] | None = None,
    definition_ids: Mapping[str, tuple[int, int]] | None = None,
    cohort_sources: Mapping[int, str] | None = None,
    scratch: ScratchSpace,
    allow_disk_backed: bool = False,
) -> _ExtractedCovariates:
    """Do the work of `run_analyses`; it drops the tables named in ``group_tables``."""
    import pyarrow as pa
    import pyarrow.compute as pc

    from prognos._db.events import events_sql
    from prognos.covariates import (
        CohortPresence,
        ConceptCounts,
        Concepts,
        Events,
        MeasurementValues,
    )

    excluded = _excluded_concepts(
        adapter, context.cdm_schema, exclude_concepts, exclude_descendants
    )
    if not excluded and not exclude_concepts:
        sql_exclude_concepts: Sequence[int] = ()
        sql_exclude_descendants = False
    elif len(excluded) <= 256:
        sql_exclude_concepts = tuple(sorted(excluded | {int(c) for c in exclude_concepts}))
        sql_exclude_descendants = False
    else:
        sql_exclude_concepts = exclude_concepts
        sql_exclude_descendants = exclude_descendants
    excluded_array = pa.array(sorted(excluded), type=pa.int64()) if excluded else None
    excluded_np = np.array(sorted(excluded), dtype=np.int64) if excluded else None
    data_parts: list[pa.Table] = []
    reference_rows: dict[int, dict[str, Any]] = {}
    keys_by_id: dict[int, tuple[object, ...]] = {}
    unnamed: list[tuple[int, str, int]] = []
    unnamed_measurements: list[tuple[int, str, int, int]] = []
    total_rows = 0
    spill_dir: tempfile.TemporaryDirectory[str] | None = None
    spilled_paths: list[str] = []
    eff_spill = _effective_spill_rows()
    spill_limit = (
        min(_SORT_DUCKDB_MIN_ROWS, eff_spill)
        if native_module() is not None
        else min(_SORT_DUCKDB_MIN_ROWS, _SORT_DUCKDB_FALLBACK_ROWS, eff_spill)
    )

    ancestor_edge_cache: dict[
        tuple[str, bool], tuple[set[int], list[NDArray[np.int64]], list[NDArray[np.int64]]]
    ] = {}

    def _append_part(part: pa.Table) -> None:
        nonlocal total_rows, spill_dir
        if part.num_rows == 0:
            return
        total_rows += part.num_rows
        if spill_dir is None and total_rows > spill_limit:
            import pyarrow.parquet as pq

            spill_dir = _make_spill_dir("prognos_sort_")
            for existing in data_parts:
                spill_path = Path(spill_dir.name) / f"part_{len(spilled_paths):04d}.parquet"
                pq.write_table(existing, spill_path, compression="lz4")
                spilled_paths.append(str(spill_path))
            data_parts.clear()
        if spill_dir is not None:
            import pyarrow.parquet as pq

            spill_path = Path(spill_dir.name) / f"part_{len(spilled_paths):04d}.parquet"
            pq.write_table(part, spill_path, compression="lz4")
            spilled_paths.append(str(spill_path))
            del part
        else:
            data_parts.append(part)

    concept_groups: dict[tuple[str, bool, bool, str, tuple[int, ...]], list[int]] = {}
    measurement_groups: dict[tuple[str, tuple[int, ...]], list[int]] = {}
    measurement_group_idx: set[int] = set()
    for idx, analysis in enumerate(analyses):
        if type(analysis).build_sql is Concepts.build_sql:
            c = cast("Concepts", analysis)
            concept_groups.setdefault(
                (c.domain, c.eras, c.ancestors, c.value, tuple(sorted(set(c.include_concepts)))),
                [],
            ).append(idx)
        elif type(analysis).build_sql is MeasurementValues.build_sql:
            mv = cast("MeasurementValues", analysis)
            can_fuse = not mv.as_range_groups and (
                context.dialect == "duckdb"
                or mv.aggregate not in ("last", "first", "delta", "trend")
            )
            if can_fuse:
                measurement_groups.setdefault(
                    (mv.domain, tuple(sorted(set(mv.include_concepts)))), []
                ).append(idx)
                measurement_group_idx.add(idx)
    handled: set[int] = set()
    out_temp_dir: tempfile.TemporaryDirectory[str] | None = None
    total_units = (
        len(concept_groups)
        + len(measurement_groups)
        + sum(
            1
            for i, a in enumerate(analyses)
            if type(a).build_sql is not Concepts.build_sql and i not in measurement_group_idx
        )
    )
    unit_idx = 0

    try:
        with progress_scope(f"Extracting covariates [0/{max(total_units, 1)}]") as prog:
            for idx, analysis in enumerate(analyses):
                if idx in handled:
                    continue
                unit_idx += 1
                t_unit0 = time.perf_counter()
                if type(analysis).build_sql is Concepts.build_sql:
                    concepts = cast("Concepts", analysis)
                    group_indices = concept_groups[
                        (
                            concepts.domain,
                            concepts.eras,
                            concepts.ancestors,
                            concepts.value,
                            tuple(sorted(set(concepts.include_concepts))),
                        )
                    ]
                    group_analyses = [cast("Concepts", analyses[g]) for g in group_indices]
                    group_label = _group_progress_label(group_analyses)
                    unit_prefix = f"Covariates [{unit_idx}/{total_units}] {group_label}"
                    prog.update(unit_prefix)
                    native = native_module()

                    # Fast multi-DBMS client-side Rust ancestor expansion (single & multi-window).
                    if concepts.ancestors and native is not None:
                        base_sql, enclosing_idx, flag_indices = concepts_base_sql(
                            group_analyses,
                            context,
                            exclude_concepts=sql_exclude_concepts,
                            exclude_descendants=sql_exclude_descendants,
                        )
                        if concepts.value != "presence":
                            handled.update(group_indices)
                            group_rows = _expand_concepts_count_group_client_side(
                                adapter,
                                context,
                                group_analyses,
                                base_sql=base_sql,
                                flag_indices=flag_indices,
                                native=native,
                                excluded_np=excluded_np,
                                scratch=scratch,
                                ancestor_edge_cache=ancestor_edge_cache,
                                keys_by_id=keys_by_id,
                                reference_rows=reference_rows,
                                unnamed=unnamed,
                                append_part=_append_part,
                                progress=prog,
                                progress_prefix=unit_prefix,
                            )
                            logger.info(
                                "Covariates [%d/%d] %s: %s rows in %.1fs",
                                unit_idx,
                                total_units,
                                group_label,
                                safe_log_count(group_rows),
                                time.perf_counter() - t_unit0,
                            )
                            continue
                        if len(flag_indices) <= 64:
                            handled.update(group_indices)
                            group_rows = _expand_concepts_group_client_side(
                                adapter,
                                context,
                                group_analyses,
                                base_sql=base_sql,
                                enclosing_idx=enclosing_idx,
                                flag_indices=flag_indices,
                                native=native,
                                excluded_np=excluded_np,
                                scratch=scratch,
                                ancestor_edge_cache=ancestor_edge_cache,
                                keys_by_id=keys_by_id,
                                reference_rows=reference_rows,
                                unnamed=unnamed,
                                append_part=_append_part,
                                progress=prog,
                                progress_prefix=unit_prefix,
                            )
                            logger.info(
                                "Covariates [%d/%d] %s: %s rows in %.1fs",
                                unit_idx,
                                total_units,
                                group_label,
                                safe_log_count(group_rows),
                                time.perf_counter() - t_unit0,
                            )
                            continue

                    if len(group_indices) >= 2:
                        handled.update(group_indices)
                        rows_before = total_rows
                        groups_table = _concept_group_table(
                            adapter, context, concepts, group_tables=group_tables, scratch=scratch
                        )
                        sql, enclosing_idx = concepts_multi_window_sql(
                            group_analyses,
                            context,
                            groups_table=groups_table,
                            exclude_concepts=sql_exclude_concepts,
                            exclude_descendants=sql_exclude_descendants,
                        )
                        is_value_group = concepts.value != "presence"
                        seen_win_keys: list[dict[int, int]] = [{} for _ in group_analyses]
                        streamed_group_rows = 0
                        for result in _stream_query_tables(adapter, sql):
                            streamed_group_rows += result.num_rows
                            prog.update(f"{unit_prefix} ({format_rows(streamed_group_rows)} rows)")
                            result = _filter_excluded_keys(result, excluded_array, concepts)
                            if result.num_rows == 0:
                                continue
                            key_col = result.column("covariate_key").cast(pa.int64())
                            row_col = result.column("row_id").cast(pa.int32())
                            batches = [b for b in result.to_batches() if b.num_rows > 0]
                            use_native = (
                                not is_value_group
                                and native is not None
                                and key_col.null_count == 0
                                and row_col.null_count == 0
                            )
                            row_chunks_all: list[NDArray[Any]] | None = None
                            key_chunks_all: list[NDArray[Any]] | None = None
                            rows_arr: NDArray[np.int32] | None = None
                            keys_arr: NDArray[np.int64] | None = None
                            if use_native:
                                row_i = result.schema.get_field_index("row_id")
                                key_i = result.schema.get_field_index("covariate_key")
                                row_chunks_all = [
                                    np.asarray(
                                        b.column(row_i).to_numpy(zero_copy_only=False),
                                        dtype=np.int32,
                                    )
                                    for b in batches
                                ]
                                key_chunks_all = [
                                    np.asarray(
                                        b.column(key_i).to_numpy(zero_copy_only=False),
                                        dtype=np.int64,
                                    )
                                    for b in batches
                                ]
                            else:
                                rows_arr = np.asarray(
                                    row_col.to_numpy(zero_copy_only=False), dtype=np.int32
                                )
                                keys_arr = np.asarray(
                                    key_col.to_numpy(zero_copy_only=False), dtype=np.int64
                                )
                            for j, c_analysis in enumerate(group_analyses):
                                kmap = seen_win_keys[j]
                                if j == enclosing_idx:
                                    n_rows = result.num_rows
                                    if (
                                        native is not None
                                        and key_chunks_all is not None
                                        and row_chunks_all is not None
                                    ):
                                        uniq = native.unique_int64_chunks(key_chunks_all)
                                        uniq_list = uniq.tolist()
                                        new_keys = [int(k) for k in uniq_list if int(k) not in kmap]
                                        if new_keys:
                                            new_ids = _register_covariates(
                                                c_analysis,
                                                [(k, None, None) for k in new_keys],
                                                [None] * len(new_keys),
                                                named=False,
                                                keys_by_id=keys_by_id,
                                                reference_rows=reference_rows,
                                                unnamed=unnamed,
                                            )
                                            for k, cid in zip(
                                                new_keys, new_ids.tolist(), strict=True
                                            ):
                                                kmap[k] = int(cid)
                                        all_ids = np.array(
                                            [kmap[int(k)] for k in uniq_list], dtype=np.int64
                                        )
                                        mapped_ids = native.map_int64_chunks_to_ids(
                                            key_chunks_all, uniq, all_ids
                                        )
                                    else:
                                        assert keys_arr is not None
                                        unique_keys, inverse = np.unique(
                                            keys_arr, return_inverse=True
                                        )
                                        uniq_list = unique_keys.tolist()
                                        new_keys = [int(k) for k in uniq_list if int(k) not in kmap]
                                        if new_keys:
                                            new_ids = _register_covariates(
                                                c_analysis,
                                                [(k, None, None) for k in new_keys],
                                                [None] * len(new_keys),
                                                named=False,
                                                keys_by_id=keys_by_id,
                                                reference_rows=reference_rows,
                                                unnamed=unnamed,
                                            )
                                            for k, cid in zip(
                                                new_keys, new_ids.tolist(), strict=True
                                            ):
                                                kmap[k] = int(cid)
                                        all_ids = np.array(
                                            [kmap[int(k)] for k in uniq_list], dtype=np.int64
                                        )
                                        mapped_ids = all_ids[inverse]
                                    _append_part(
                                        pa.table(
                                            [
                                                row_col,
                                                pa.array(mapped_ids, type=pa.int64()),
                                                pa.array(
                                                    np.ones(n_rows, dtype=np.float32),
                                                    type=pa.float32(),
                                                ),
                                                pa.nulls(n_rows, pa.int32()),
                                            ],
                                            schema=covariates_schema(),
                                        )
                                    )
                                else:
                                    flag_name = f"_w{j}"
                                    flag_col = result.column(flag_name)
                                    if is_value_group:
                                        assert keys_arr is not None and rows_arr is not None
                                        if flag_col.null_count:
                                            flag_col = flag_col.fill_null(0.0)
                                        val_arr = np.asarray(
                                            flag_col.to_numpy(zero_copy_only=False),
                                            dtype=np.float32,
                                        )
                                        mask = val_arr > 0.0
                                        if not bool(np.any(mask)):
                                            continue
                                        kept_rows = rows_arr[mask]
                                        kept_keys = keys_arr[mask]
                                        kept_vals = val_arr[mask]
                                        if native is not None:
                                            uniq = native.unique_int64_chunks([kept_keys])
                                            uniq_list = uniq.tolist()
                                            new_keys = [
                                                int(k) for k in uniq_list if int(k) not in kmap
                                            ]
                                            if new_keys:
                                                new_ids = _register_covariates(
                                                    c_analysis,
                                                    [(k, None, None) for k in new_keys],
                                                    [None] * len(new_keys),
                                                    named=False,
                                                    keys_by_id=keys_by_id,
                                                    reference_rows=reference_rows,
                                                    unnamed=unnamed,
                                                )
                                                for k, cid in zip(
                                                    new_keys, new_ids.tolist(), strict=True
                                                ):
                                                    kmap[k] = int(cid)
                                            all_ids = np.array(
                                                [kmap[int(k)] for k in uniq_list], dtype=np.int64
                                            )
                                            mapped_ids = native.map_int64_chunks_to_ids(
                                                [kept_keys], uniq, all_ids
                                            )
                                        else:
                                            unique_keys, inverse = np.unique(
                                                kept_keys, return_inverse=True
                                            )
                                            uniq_list = unique_keys.tolist()
                                            new_keys = [
                                                int(k) for k in uniq_list if int(k) not in kmap
                                            ]
                                            if new_keys:
                                                new_ids = _register_covariates(
                                                    c_analysis,
                                                    [(k, None, None) for k in new_keys],
                                                    [None] * len(new_keys),
                                                    named=False,
                                                    keys_by_id=keys_by_id,
                                                    reference_rows=reference_rows,
                                                    unnamed=unnamed,
                                                )
                                                for k, cid in zip(
                                                    new_keys, new_ids.tolist(), strict=True
                                                ):
                                                    kmap[k] = int(cid)
                                            all_ids = np.array(
                                                [kmap[int(k)] for k in uniq_list], dtype=np.int64
                                            )
                                            mapped_ids = all_ids[inverse]
                                        n_kept = kept_rows.size
                                        _append_part(
                                            pa.table(
                                                [
                                                    pa.array(kept_rows, type=pa.int32()),
                                                    pa.array(mapped_ids, type=pa.int64()),
                                                    pa.array(kept_vals, type=pa.float32()),
                                                    pa.nulls(n_kept, pa.int32()),
                                                ],
                                                schema=covariates_schema(),
                                            )
                                        )
                                        continue
                                    if (
                                        native is not None
                                        and key_chunks_all is not None
                                        and row_chunks_all is not None
                                        and flag_col.null_count == 0
                                    ):
                                        flag_i = result.schema.get_field_index(flag_name)
                                        flag_chunks = [
                                            np.asarray(
                                                b.column(flag_i).to_numpy(zero_copy_only=False)
                                            )
                                            for b in batches
                                        ]
                                        kept_rows, kept_keys, uniq = native.filter_row_key_by_flag(
                                            row_chunks_all, key_chunks_all, flag_chunks
                                        )
                                        if kept_rows.size == 0:
                                            continue
                                        uniq_list = uniq.tolist()
                                        new_keys = [int(k) for k in uniq_list if int(k) not in kmap]
                                        if new_keys:
                                            new_ids = _register_covariates(
                                                c_analysis,
                                                [(k, None, None) for k in new_keys],
                                                [None] * len(new_keys),
                                                named=False,
                                                keys_by_id=keys_by_id,
                                                reference_rows=reference_rows,
                                                unnamed=unnamed,
                                            )
                                            for k, cid in zip(
                                                new_keys, new_ids.tolist(), strict=True
                                            ):
                                                kmap[k] = int(cid)
                                        all_ids = np.array(
                                            [kmap[int(k)] for k in uniq_list], dtype=np.int64
                                        )
                                        mapped_ids = native.map_int64_chunks_to_ids(
                                            [kept_keys], uniq, all_ids
                                        )
                                    else:
                                        assert keys_arr is not None and rows_arr is not None
                                        flag_arr = np.asarray(
                                            flag_col.to_numpy(zero_copy_only=False)
                                        )
                                        mask = flag_arr != 0
                                        if not bool(np.any(mask)):
                                            continue
                                        kept_rows = rows_arr[mask]
                                        kept_keys = keys_arr[mask]
                                        unique_keys, inverse = np.unique(
                                            kept_keys, return_inverse=True
                                        )
                                        uniq_list = unique_keys.tolist()
                                        new_keys = [int(k) for k in uniq_list if int(k) not in kmap]
                                        if new_keys:
                                            new_ids = _register_covariates(
                                                c_analysis,
                                                [(k, None, None) for k in new_keys],
                                                [None] * len(new_keys),
                                                named=False,
                                                keys_by_id=keys_by_id,
                                                reference_rows=reference_rows,
                                                unnamed=unnamed,
                                            )
                                            for k, cid in zip(
                                                new_keys, new_ids.tolist(), strict=True
                                            ):
                                                kmap[k] = int(cid)
                                        all_ids = np.array(
                                            [kmap[int(k)] for k in uniq_list], dtype=np.int64
                                        )
                                        mapped_ids = all_ids[inverse]
                                    n_kept = kept_rows.size
                                    _append_part(
                                        pa.table(
                                            [
                                                pa.array(kept_rows, type=pa.int32()),
                                                pa.array(mapped_ids, type=pa.int64()),
                                                pa.array(
                                                    np.ones(n_kept, dtype=np.float32),
                                                    type=pa.float32(),
                                                ),
                                                pa.nulls(n_kept, pa.int32()),
                                            ],
                                            schema=covariates_schema(),
                                        )
                                    )
                            del result, batches, key_col, row_col
                            del row_chunks_all, key_chunks_all, rows_arr, keys_arr
                        pa.default_memory_pool().release_unused()
                        logger.info(
                            "Covariates [%d/%d] %s: %s rows in %.1fs",
                            unit_idx,
                            total_units,
                            group_label,
                            safe_log_count(total_rows - rows_before),
                            time.perf_counter() - t_unit0,
                        )
                        continue

                if idx in measurement_group_idx:
                    mv = cast("MeasurementValues", analysis)
                    m_indices = measurement_groups[
                        (mv.domain, tuple(sorted(set(mv.include_concepts))))
                    ]
                    handled.update(m_indices)
                    m_analyses = [cast("MeasurementValues", analyses[g]) for g in m_indices]
                    m_label = (
                        f"{mv.domain} values ({len(m_analyses)} summaries)"
                        if len(m_analyses) > 1
                        else analysis_label(mv)
                    )
                    m_prefix = f"Covariates [{unit_idx}/{total_units}] {m_label}"
                    prog.update(m_prefix)
                    rows_before = total_rows
                    sql = measurement_values_multi_sql(
                        m_analyses,
                        context,
                        exclude_concepts=sql_exclude_concepts,
                        exclude_descendants=sql_exclude_descendants,
                    )
                    seen_mv_pairs: list[dict[tuple[int, int], int]] = [{} for _ in m_analyses]
                    streamed_mv_rows = 0
                    for result in _stream_query_tables(adapter, sql):
                        streamed_mv_rows += result.num_rows
                        prog.update(f"{m_prefix} ({format_rows(streamed_mv_rows)} rows)")
                        result = _filter_excluded_keys(result, excluded_array, mv)
                        if result.num_rows == 0:
                            continue
                        rows_arr = np.asarray(
                            result.column("row_id").cast(pa.int32()).to_numpy(zero_copy_only=False),
                            dtype=np.int32,
                        )
                        keys_arr = np.asarray(
                            result.column("covariate_key")
                            .cast(pa.int64())
                            .to_numpy(zero_copy_only=False),
                            dtype=np.int64,
                        )
                        units_arr = np.asarray(
                            result.column("unit_concept_id")
                            .cast(pa.int64())
                            .fill_null(pa.scalar(0, type=pa.int64()))
                            .to_numpy(zero_copy_only=False),
                            dtype=np.int64,
                        )
                        for j, m_analysis in enumerate(m_analyses):
                            col = result.column(f"_m{j}")
                            if col.null_count == result.num_rows:
                                continue
                            valid_mask = np.asarray(
                                pc.invert(col.is_null()).to_numpy(zero_copy_only=False),
                                dtype=np.bool_,
                            )
                            val_arr = np.asarray(
                                col.cast(pa.float32()).to_numpy(zero_copy_only=False),
                                dtype=np.float32,
                            )
                            valid_mask &= np.isfinite(val_arr)
                            if not bool(np.any(valid_mask)):
                                continue
                            kept_rows = rows_arr[valid_mask]
                            kept_keys = keys_arr[valid_mask]
                            kept_units = units_arr[valid_mask]
                            kept_vals = val_arr[valid_mask]
                            stacked = np.column_stack([kept_keys, kept_units])
                            unique_pairs, inverse = np.unique(stacked, axis=0, return_inverse=True)
                            pmap = seen_mv_pairs[j]
                            pair_list = [
                                (int(c_id), int(u_id)) for c_id, u_id in unique_pairs.tolist()
                            ]
                            new_pairs = [p for p in pair_list if p not in pmap]
                            if new_pairs:
                                m_analysis_label = analysis_label(m_analysis)
                                new_ids = _register_covariates(
                                    m_analysis,
                                    [(c_id, u_id, None) for c_id, u_id in new_pairs],
                                    [None] * len(new_pairs),
                                    named=True,
                                    keys_by_id=keys_by_id,
                                    reference_rows=reference_rows,
                                    unnamed=unnamed,
                                )
                                for (c_id, u_id), cid in zip(
                                    new_pairs, new_ids.tolist(), strict=True
                                ):
                                    pmap[(c_id, u_id)] = int(cid)
                                    unnamed_measurements.append(
                                        (int(cid), m_analysis_label, c_id, u_id)
                                    )
                            all_ids = np.array([pmap[p] for p in pair_list], dtype=np.int64)
                            mapped_ids = all_ids[inverse.reshape(-1)]
                            n_kept = kept_rows.size
                            _append_part(
                                pa.table(
                                    [
                                        pa.array(kept_rows, type=pa.int32()),
                                        pa.array(mapped_ids, type=pa.int64()),
                                        pa.array(kept_vals, type=pa.float32()),
                                        pa.nulls(n_kept, pa.int32()),
                                    ],
                                    schema=covariates_schema(),
                                )
                            )
                        del result, rows_arr, keys_arr, units_arr
                    pa.default_memory_pool().release_unused()
                    logger.info(
                        "Covariates [%d/%d] %s: %s rows in %.1fs",
                        unit_idx,
                        total_units,
                        m_label,
                        safe_log_count(total_rows - rows_before),
                        time.perf_counter() - t_unit0,
                    )
                    continue

                single_label = analysis_label(analysis)
                single_prefix = f"Covariates [{unit_idx}/{total_units}] {single_label}"
                prog.update(single_prefix)
                rows_before = total_rows

                if type(analysis).build_sql is ConceptCounts.build_sql:
                    # A count's key is not a concept, so excluded concepts are dropped in SQL.
                    sql = concept_counts_sql(
                        cast("ConceptCounts", analysis),
                        context,
                        exclude_concepts=sql_exclude_concepts,
                        exclude_descendants=sql_exclude_descendants,
                    )
                elif type(analysis).build_sql is Concepts.build_sql:
                    # Names are looked up once per concept after the loop, and the concept
                    # groups are stored once per extraction, not computed inside every query.
                    concepts = cast("Concepts", analysis)
                    groups_table = _concept_group_table(
                        adapter, context, concepts, group_tables=group_tables, scratch=scratch
                    )
                    sql = concepts_sql(
                        concepts,
                        context,
                        names=False,
                        groups_table=groups_table,
                        exclude_concepts=sql_exclude_concepts,
                        exclude_descendants=sql_exclude_descendants,
                    )
                elif type(analysis).build_sql is Events.build_sql:
                    sql = events_sql(cast("Events", analysis), context, names=False)
                elif (cohort_ids or definition_ids or cohort_sources) and (
                    type(analysis).build_sql is CohortPresence.build_sql
                ):
                    sql = cohort_presence_sql(
                        cast("CohortPresence", analysis),
                        context,
                        local_ids=cohort_ids,
                        definition_ids=definition_ids,
                        cohort_sources=cohort_sources,
                    )
                else:
                    sql = analysis.build_sql(context)

                seen_triples: dict[tuple[int, int | None, int | None], int] = {}
                streamed_single_rows = 0
                for result in _stream_query_tables(
                    adapter,
                    sql,
                    required_columns=("row_id", "covariate_key", "value"),
                    owner=type(analysis).__name__,
                ):
                    streamed_single_rows += result.num_rows
                    prog.update(f"{single_prefix} ({format_rows(streamed_single_rows)} rows)")
                    result = _filter_excluded_keys(result, excluded_array, analysis)
                    if result.num_rows == 0:
                        continue
                    units = _optional_ids(result, "unit_concept_id")
                    values = _optional_ids(result, "value_concept_id")
                    named = "covariate_name" in result.column_names
                    key_col = result.column("covariate_key").cast(pa.int64())
                    triples: list[tuple[int, int | None, int | None]]
                    names: list[Any]
                    key_chunks: list[NDArray[Any]] | None = None
                    native_keys: NDArray[np.int64] | None = None
                    inverse_map: NDArray[np.integer[Any]] | None = None
                    if (
                        units is None
                        and values is None
                        and not named
                        and key_col.null_count == 0
                        and (native := native_module()) is not None
                    ):
                        key_chunks = [
                            np.asarray(chunk.to_numpy(zero_copy_only=False), dtype=np.int64)
                            for chunk in key_col.chunks
                        ]
                        native_keys = native.unique_int64_chunks(key_chunks)
                        triples = [(int(k), None, None) for k in native_keys.tolist()]
                        names = [None] * len(triples)
                        del key_col
                    elif units is None and values is None and not named and key_col.null_count == 0:
                        flat_keys = key_col.combine_chunks()
                        encoded = cast("pa.DictionaryArray", pc.dictionary_encode(flat_keys))
                        unique_keys = np.asarray(
                            encoded.dictionary.to_numpy(zero_copy_only=False), dtype=np.int64
                        )
                        inverse_map = np.asarray(
                            encoded.indices.to_numpy(zero_copy_only=False), dtype=np.int32
                        )
                        triples = [(int(k), None, None) for k in unique_keys.tolist()]
                        names = [None] * len(triples)
                        del flat_keys, encoded, key_col
                    else:
                        keys = np.asarray(key_col.to_numpy(zero_copy_only=False), dtype=np.int64)
                        del key_col
                        if units is None and values is None:
                            unique_keys, first, inverse_map = np.unique(
                                keys, return_index=True, return_inverse=True
                            )
                            triples = [(int(k), None, None) for k in unique_keys.tolist()]
                        else:
                            columns = [keys]
                            for ids_and_nulls in (units, values):
                                if ids_and_nulls is not None:
                                    columns.extend(ids_and_nulls)
                            stacked = np.column_stack(columns)
                            unique_rows, first, inverse_map = np.unique(
                                stacked, axis=0, return_index=True, return_inverse=True
                            )
                            unit_list = _id_list(units, first)
                            value_list = _id_list(values, first)
                            triples = [
                                (int(k), unit, value)
                                for k, unit, value in zip(
                                    unique_rows[:, 0].tolist(), unit_list, value_list, strict=True
                                )
                            ]
                        names = (
                            result.column("covariate_name").take(first.tolist()).to_pylist()
                            if named
                            else [None] * len(triples)
                        )

                    new_pairs = [
                        (t, n) for t, n in zip(triples, names, strict=True) if t not in seen_triples
                    ]
                    if new_pairs:
                        new_triples = [p[0] for p in new_pairs]
                        new_names = [p[1] for p in new_pairs]
                        new_ids = _register_covariates(
                            analysis,
                            new_triples,
                            new_names,
                            named=named,
                            keys_by_id=keys_by_id,
                            reference_rows=reference_rows,
                            unnamed=unnamed,
                        )
                        for t, cid in zip(new_triples, new_ids.tolist(), strict=True):
                            seen_triples[t] = int(cid)
                    ids = np.array([seen_triples[t] for t in triples], dtype=np.int64)
                    day_offset = (
                        result.column("day_offset").cast(pa.int32())
                        if "day_offset" in result.column_names
                        else pa.nulls(result.num_rows, pa.int32())
                    )
                    if key_chunks is not None and native_keys is not None:
                        native = native_module()
                        assert native is not None
                        mapped_ids = native.map_int64_chunks_to_ids(key_chunks, native_keys, ids)
                        del key_chunks, native_keys
                    else:
                        assert inverse_map is not None
                        mapped_ids = ids[inverse_map.reshape(-1)]
                        del inverse_map
                    part = pa.table(
                        [
                            result.column("row_id").cast(pa.int32()),
                            pa.array(mapped_ids, type=pa.int64()),
                            result.column("value").cast(pa.float32()),
                            day_offset,
                        ],
                        schema=covariates_schema(),
                    )
                    del result, ids, mapped_ids, day_offset
                    _append_part(part)
                logger.info(
                    "Covariates [%d/%d] %s: %s rows in %.1fs",
                    unit_idx,
                    total_units,
                    single_label,
                    safe_log_count(total_rows - rows_before),
                    time.perf_counter() - t_unit0,
                )

            out_table: pa.Table | None = None
            out_path: Path | None = None
            t_sort0 = time.perf_counter()
            if total_rows > 0:
                prog.update(f"Sorting {format_rows(total_rows)} covariate rows")
            if spilled_paths:
                assert spill_dir is not None
                if allow_disk_backed:
                    out_temp_dir = _make_spill_dir("prognos_sorted_")
                    out_path = _sort_spilled_to_parquet(
                        spilled_paths,
                        Path(spill_dir.name),
                        Path(out_temp_dir.name) / "covariates.parquet",
                    )
                else:
                    out_table = _sort_spilled_covariates(spilled_paths, Path(spill_dir.name))
            else:
                out_table = _sort_long_covariates(data_parts)
            if total_rows > 0:
                logger.info(
                    "Sorted %s covariate rows in %.1fs",
                    safe_log_count(total_rows),
                    time.perf_counter() - t_sort0,
                )
    except Exception:
        if out_temp_dir is not None:
            out_temp_dir.cleanup()
        raise
    finally:
        if spill_dir is not None:
            spill_dir.cleanup()

    try:
        needed_concept_ids = {key for _, _, key in unnamed}
        for _, _, c_id, u_id in unnamed_measurements:
            needed_concept_ids.add(c_id)
            if u_id != 0:
                needed_concept_ids.add(u_id)
        concept_names = _concept_names(adapter, context.cdm_schema, needed_concept_ids, scratch)
        for cid, label, key in unnamed:
            if key in concept_names:
                reference_rows[cid]["name"] = f"{label}: {concept_names[key]}"
        for cid, label, c_id, u_id in unnamed_measurements:
            c_name = concept_names.get(c_id, f"concept {c_id}")
            u_name = "no unit" if u_id == 0 else concept_names.get(u_id, f"unit {u_id}")
            reference_rows[cid]["name"] = f"{label}: {c_name} ({u_name})"
        reference = pa.Table.from_pylist(
            [reference_rows[k] for k in sorted(reference_rows)], schema=reference_schema()
        )
    except Exception:
        if out_temp_dir is not None:
            out_temp_dir.cleanup()
        raise
    return _ExtractedCovariates(
        table=out_table,
        path=out_path,
        reference=reference,
        temp_dir=out_temp_dir,
    )


_KEYS_TABLE = "prognos_concept_keys"


def _concept_names(
    adapter: Adapter, cdm_schema: str, concept_ids: set[int], scratch: ScratchSpace
) -> dict[int, str]:
    """Return the name of each concept that the concept table holds."""
    import pyarrow as pa

    if not concept_ids:
        return {}
    t0 = time.perf_counter()
    d = adapter.dialect
    sorted_ids = sorted(int(c) for c in concept_ids)
    with progress_scope(f"Looking up {len(sorted_ids):,} concept names") as prog:
        if not d.has_temporary_tables:
            names: dict[int, str] = {}
            concept_tbl = d.qualify(cdm_schema, "concept")
            n_chunks = (len(sorted_ids) + _IN_CLAUSE_CHUNK_SIZE - 1) // _IN_CLAUSE_CHUNK_SIZE
            for chunk_i, start in enumerate(range(0, len(sorted_ids), _IN_CLAUSE_CHUNK_SIZE), 1):
                if n_chunks > 1:
                    prog.update(
                        f"Looking up {len(sorted_ids):,} concept names [{chunk_i}/{n_chunks}]"
                    )
                chunk = sorted_ids[start : start + _IN_CLAUSE_CHUNK_SIZE]
                in_list = ", ".join(str(cid) for cid in chunk)
                found = adapter.fetch_arrow(
                    f"SELECT {d.cast('k.concept_id', 'bigint')} AS concept_id,\n"
                    f"  {d.cast('MAX(k.concept_name)', 'text')} AS concept_name\n"
                    f"FROM {concept_tbl} k\n"
                    f"WHERE k.concept_id IN ({in_list})\n"
                    f"GROUP BY k.concept_id"
                )
                for concept_id, name in zip(
                    found.column("concept_id").to_pylist(),
                    found.column("concept_name").to_pylist(),
                    strict=True,
                ):
                    if concept_id is not None and name is not None:
                        names[int(concept_id)] = str(name)
            resolved = names
        else:
            keys_ref = scratch.upload(
                _KEYS_TABLE,
                pa.table({"concept_id": pa.array(sorted_ids, pa.int64())}),
                indexes=(("concept_id",),),
            )
            try:
                found = adapter.fetch_arrow(
                    f"SELECT {d.cast('k.concept_id', 'bigint')} AS concept_id,\n"
                    f"  {d.cast('MAX(k.concept_name)', 'text')} AS concept_name\n"
                    f"FROM {d.qualify(cdm_schema, 'concept')} k\n"
                    f"INNER JOIN {keys_ref} u ON u.concept_id = k.concept_id\n"
                    f"GROUP BY k.concept_id"
                )
            finally:
                scratch.drop(_KEYS_TABLE)
            resolved = {
                int(concept_id): str(name)
                for concept_id, name in zip(
                    found.column("concept_id").to_pylist(),
                    found.column("concept_name").to_pylist(),
                    strict=True,
                )
                if concept_id is not None and name is not None
            }
    logger.info(
        "Resolved %s concept names in %.1fs",
        f"{len(resolved):,}",
        time.perf_counter() - t0,
    )
    return resolved
