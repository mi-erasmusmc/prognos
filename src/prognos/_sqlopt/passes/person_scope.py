"""Pass 8.5: Restrict Circe CDM person-table scans to a caller-supplied ``person_id`` set.

Every construct in OHDSI Circe (``PrimaryCriteria``, ``AdditionalCriteria``,
``InclusionRules``, ``EndStrategy``, ``CensoringCriteria``, ``CollapseSettings``,
``ResultLimit``) is strictly per-person independent. When the caller only needs cohort rows
for a known subset of persons (for example, an outcome or covariate cohort evaluated for a
target cohort), restricting every OMOP person-level CDM table scan to a table of distinct
``person_id``s produces bit-for-bit identical cohort entries for those persons while
cutting CDM scan volume dramatically.

The caller guarantees that ``person_scope_table`` has a ``person_id`` column with unique
(distinct) values so ``INNER JOIN`` never duplicates clinical rows.
"""

from __future__ import annotations

from collections.abc import Sequence

from prognos._sqlopt.dialects import DialectSpec
from prognos._sqlopt.passes._circe_sql import (
    code_tokens,
    read_table_ref_at,
    replace_spans,
    unquoted_lower_parts,
)

__all__ = ["OMOP_PERSON_TABLES", "apply_person_scope"]

OMOP_PERSON_TABLES: frozenset[str] = frozenset(
    {
        "person",
        "observation_period",
        "visit_occurrence",
        "visit_detail",
        "condition_occurrence",
        "drug_exposure",
        "procedure_occurrence",
        "device_exposure",
        "measurement",
        "observation",
        "death",
        "note",
        "specimen",
        "drug_era",
        "dose_era",
        "condition_era",
        "payer_plan_period",
    }
)
"""OMOP CDM 5.3 / 5.4 clinical and demographic tables keyed by ``person_id``."""

_DATABRICKS_BROADCAST_MAX_ROWS = 250_000
_QUERY_START_KEYWORDS = frozenset({"CREATE", "SELECT", "WITH", "INSERT"})
_NON_ALIAS_KEYWORDS = frozenset(
    {
        "WHERE",
        "JOIN",
        "INNER",
        "LEFT",
        "RIGHT",
        "FULL",
        "CROSS",
        "OUTER",
        "NATURAL",
        "ON",
        "USING",
        "GROUP",
        "ORDER",
        "HAVING",
        "UNION",
        "EXCEPT",
        "INTERSECT",
        "LIMIT",
        "FETCH",
        "OFFSET",
        "QUALIFY",
        "WINDOW",
        "SET",
        "VALUES",
        "INTO",
        "WHEN",
        "THEN",
        "ELSE",
        "END",
    }
)


def _has_following_alias(code: Sequence[object], next_i: int) -> bool:
    """Return whether ``code[next_i]`` supplies an explicit or implicit table alias."""
    n = len(code)
    if next_i >= n:
        return False
    tok = code[next_i]
    kind = getattr(tok, "kind", "")
    text = str(getattr(tok, "text", ""))
    if kind == "quoted_ident":
        return True
    if kind != "word":
        return False
    upper = text.upper()
    if upper == "AS":
        if next_i + 1 >= n:
            return False
        alias_tok = code[next_i + 1]
        return getattr(alias_tok, "kind", "") in ("word", "quoted_ident")
    return upper not in _NON_ALIAS_KEYWORDS


def _scope_statement(
    sql: str,
    spec: DialectSpec,
    cdm_parts: tuple[str, ...],
    person_scope_table: str,
    *,
    broadcast_hint: str,
) -> tuple[str, int]:
    """Wrap aliased ``<cdm_schema>.<omop_person_table>`` scans with ``person_scope_table``."""
    code = code_tokens(sql)
    n = len(code)
    if n < 4:
        return sql, 0
    if code[0].kind != "word" or code[0].text.upper() not in _QUERY_START_KEYWORDS:
        return sql, 0

    edits: list[tuple[int, int, str]] = []
    cdm_len = len(cdm_parts)
    i = 1
    while i < n:
        tok = code[i]
        if tok.kind not in ("word", "quoted_ident"):
            i += 1
            continue
        prev = code[i - 1]
        if prev.kind != "word" or prev.text.upper() not in ("FROM", "JOIN"):
            i += 1
            continue
        if prev.text.upper() == "FROM" and i >= 2 and code[i - 2].text.upper() == "DELETE":
            i += 1
            continue
        read = read_table_ref_at(code, i, sql)
        if read is None:
            i += 1
            continue
        ref_text, next_i = read
        parts = unquoted_lower_parts(spec, ref_text)
        if (
            len(parts) == cdm_len + 1
            and parts[:-1] == cdm_parts
            and parts[-1] in OMOP_PERSON_TABLES
            and _has_following_alias(code, next_i)
        ):
            replacement = (
                f"(SELECT {broadcast_hint}_t.* FROM {ref_text} _t "
                f"INNER JOIN {person_scope_table} _ps ON _ps.person_id = _t.person_id)"
            )
            edits.append((code[i].start, code[next_i - 1].end, replacement))
        i = next_i

    if not edits:
        return sql, 0
    return replace_spans(sql, edits), len(edits)


def apply_person_scope(
    statements: Sequence[str],
    spec: DialectSpec,
    *,
    cdm_schema: str,
    person_scope_table: str,
    person_scope_rows: int | None = None,
    broadcast_max_rows: int = _DATABRICKS_BROADCAST_MAX_ROWS,
) -> tuple[list[str], int, str | None]:
    """Scope OMOP person-table scans in ``statements`` to ``person_scope_table``.

    Args:
        statements: Ordered SQL statements produced by earlier Circe optimization passes.
        spec: Target SQL dialect specification.
        cdm_schema: Schema (or ``catalog.schema``) containing the OMOP CDM tables.
        person_scope_table: Dialect-qualified SQL reference of a table/view with unique
            ``person_id`` values.
        person_scope_rows: Optional cardinality hint for ``person_scope_table``. On
            Databricks, emits ``/*+ BROADCAST(_ps) */`` when ``person_scope_rows`` is
            unknown or at most ``broadcast_max_rows``.
        broadcast_max_rows: Maximum row count for emitting Spark broadcast hints.

    Returns:
        ``(rewritten_statements, rewritten_scan_count, skip_reason)``.
    """
    scope_ref = person_scope_table.strip()
    if not scope_ref:
        return list(statements), 0, "empty person_scope_table"

    cdm_parts = unquoted_lower_parts(spec, cdm_schema)
    if not cdm_parts:
        return list(statements), 0, "empty cdm_schema"

    if (
        spec.name == "databricks"
        and person_scope_rows is not None
        and person_scope_rows > broadcast_max_rows
    ):
        return (
            list(statements),
            0,
            f"person_scope_rows ({person_scope_rows}) exceeds Databricks broadcast cap "
            f"({broadcast_max_rows})",
        )

    use_broadcast = spec.name == "databricks" and (
        person_scope_rows is None or 0 < person_scope_rows <= broadcast_max_rows
    )
    broadcast_hint = "/*+ BROADCAST(_ps) */ " if use_broadcast else ""

    out: list[str] = []
    total_rewrites = 0
    for stmt in statements:
        new_stmt, count = _scope_statement(
            stmt,
            spec,
            cdm_parts,
            scope_ref,
            broadcast_hint=broadcast_hint,
        )
        out.append(new_stmt)
        total_rewrites += count

    if total_rewrites == 0:
        return out, 0, "no eligible OMOP person-table scans found"
    return out, total_rewrites, None
