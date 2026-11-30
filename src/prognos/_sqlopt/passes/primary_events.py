"""Pass 2D: Materialize ``primary_events`` once when ``AdditionalCriteria`` duplicates it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from prognos._sqlopt.dialects import DialectSpec
from prognos._sqlopt.passes._circe_sql import (
    circe_create_scratch_sql,
    circe_drop_scratch_sql,
    circe_scratch_ref,
    code_tokens,
    created_logical_target,
    match_keyword_seq,
    match_paren_span,
    normalize_tokens,
    parse_circe_dict,
    replace_spans,
    statement_cleanup_target,
)
from prognos._sqlopt.passes.anti_join import rewrite_criteria_group_ac

__all__ = ["apply_primary_events_materialization"]


@dataclass(frozen=True, slots=True)
class _QualifiedEventsMatch:
    inner_select_span: tuple[int, int]
    pe_parens_span: tuple[int, int]
    pe_sql: str
    ac_parens_span: tuple[int, int]
    ac_sql: str
    sort_dir: str


def _find_qe_pe_ac_spans(stmt: str) -> _QualifiedEventsMatch | None:
    """Locate ``SELECT ... FROM (<PE>) pe JOIN (<AC>) AC ON ...`` inside ``qualified_events``."""
    code = code_tokens(stmt)
    n = len(code)
    qe_prefix = (
        "select",
        "pe",
        ".",
        "event_id",
        ",",
        "pe",
        ".",
        "person_id",
        ",",
        "pe",
        ".",
        "start_date",
        ",",
        "pe",
        ".",
        "end_date",
        ",",
        "pe",
        ".",
        "op_start_date",
        ",",
        "pe",
        ".",
        "op_end_date",
        ",",
        "row_number",
        "(",
        ")",
        "over",
        "(",
        "partition",
        "by",
        "pe",
        ".",
        "person_id",
        "order",
        "by",
        "pe",
        ".",
        "start_date",
    )
    mid_tokens = (
        ")",
        "as",
        "ordinal",
        ",",
        "cast",
        "(",
        "pe",
        ".",
        "visit_occurrence_id",
        "as",
    )
    post_cast = (")", "as", "visit_occurrence_id", "from", "(")
    min_needed = len(qe_prefix) + 1 + len(mid_tokens) + 1 + len(post_cast)

    i = 0
    while i + min_needed < n:
        if code[i].text.lower() != "select" or i == 0 or code[i - 1].text != "(":
            i += 1
            continue
        if [t.text.lower() for t in code[i : i + len(qe_prefix)]] != list(qe_prefix):
            i += 1
            continue

        dir_idx = i + len(qe_prefix)
        sort_dir = code[dir_idx].text.upper()
        if sort_dir not in ("ASC", "DESC"):
            i += 1
            continue
        cur = dir_idx + 1
        if [t.text.lower() for t in code[cur : cur + len(mid_tokens)]] != list(mid_tokens):
            i += 1
            continue
        cur += len(mid_tokens) + 1  # skip cast target type (bigint / long / etc.)
        if cur + len(post_cast) > n:
            i += 1
            continue
        if [t.text.lower() for t in code[cur : cur + len(post_cast)]] != list(post_cast):
            i += 1
            continue

        pe_open = cur + len(post_cast) - 1
        pe_close = match_paren_span(code, pe_open)
        if pe_close is None:
            i += 1
            continue

        ac_join_idx = match_keyword_seq(code, pe_close + 1, "PE", "JOIN")
        if ac_join_idx is None or ac_join_idx >= n or code[ac_join_idx].text != "(":
            i += 1
            continue

        ac_open = ac_join_idx
        ac_close = match_paren_span(code, ac_open)
        if ac_close is None:
            i += 1
            continue

        on_tail = [
            "ac",
            "on",
            "ac",
            ".",
            "person_id",
            "=",
            "pe",
            ".",
            "person_id",
            "and",
            "ac",
            ".",
            "event_id",
            "=",
            "pe",
            ".",
            "event_id",
        ]
        if ac_close + 1 + len(on_tail) >= n:
            i += 1
            continue
        if [t.text.lower() for t in code[ac_close + 1 : ac_close + 1 + len(on_tail)]] != on_tail:
            i += 1
            continue
        end_idx = ac_close + len(on_tail)
        # Next tokens close `( ... ) QE` wrapper.
        qe_close = end_idx + 1
        if (
            qe_close >= n
            or code[qe_close].text != ")"
            or qe_close + 1 >= n
            or code[qe_close + 1].text.upper() != "QE"
        ):
            i += 1
            continue

        pe_sql = stmt[code[pe_open].end : code[pe_close].start].strip()
        ac_sql = stmt[code[ac_open].end : code[ac_close].start].strip()
        return _QualifiedEventsMatch(
            inner_select_span=(code[i].start, code[end_idx].end),
            pe_parens_span=(code[pe_open].start, code[pe_close].end),
            pe_sql=pe_sql,
            ac_parens_span=(code[ac_open].start, code[ac_close].end),
            ac_sql=ac_sql,
            sort_dir=sort_dir,
        )

    return None


def _replace_duplicated_pe_subqueries(ac_sql: str, pe_sql: str, pe_ref: str) -> tuple[str, int]:
    """Replace all parenthesized subqueries inside ``ac_sql`` structurally equal to ``pe_sql``."""
    pe_norm = normalize_tokens(code_tokens(pe_sql))
    pe_len = len(pe_norm)
    if pe_len == 0:
        return ac_sql, 0

    ac_code = code_tokens(ac_sql)
    edits: list[tuple[int, int, str]] = []
    n = len(ac_code)
    i = 0
    while i < n:
        if ac_code[i].text == "(":
            close_i = match_paren_span(ac_code, i)
            if close_i is not None and (close_i - i - 1) == pe_len:
                if normalize_tokens(ac_code[i + 1 : close_i]) == pe_norm:
                    edits.append((ac_code[i].start, ac_code[close_i].end, pe_ref))
                    i = close_i + 1
                    continue
        i += 1
    if not edits:
        return ac_sql, 0
    return replace_spans(ac_sql, edits), len(edits)


def _group_is_non_empty(group: object) -> bool:
    if not isinstance(group, dict):
        return False
    return bool(
        group.get("CriteriaList")
        or group.get("criteriaList")
        or group.get("DemographicCriteriaList")
        or group.get("demographicCriteriaList")
        or group.get("Groups")
        or group.get("groups")
    )


def apply_primary_events_materialization(
    statements: Sequence[str],
    definition_json: str | None,
    spec: DialectSpec,
    *,
    work_schema: str | None = None,
    databricks_session_id: str | None = None,
    decompose_additional_criteria: bool = True,
) -> tuple[list[str], bool, str | None]:
    """Materialize ``primary_events`` once and decompose outer ``AdditionalCriteria``.

    Prevents Circe from evaluating duplicated inline ``primary_events`` subqueries across
    ``AdditionalCriteria`` and eliminates cross-subquery ``Parallel Append`` ``ROW_NUMBER()``
    non-determinism (OHDSI/circe-be #192 & #163/#164 gap).
    """
    parsed = parse_circe_dict(definition_json)
    if parsed is None:
        return list(statements), False, "missing or invalid Circe JSON"

    add_crit = parsed.get("AdditionalCriteria")
    if add_crit is None:
        add_crit = parsed.get("additionalCriteria")
    if not _group_is_non_empty(add_crit):
        return list(statements), False, "no AdditionalCriteria in Circe JSON"
    assert isinstance(add_crit, dict)

    qe_idx: int | None = None
    for idx, stmt in enumerate(statements):
        target = created_logical_target(
            stmt,
            spec,
            work_schema=work_schema,
            databricks_session_id=databricks_session_id,
        )
        if target is None:
            continue
        if target[1].lower() == "qualified_events":
            if qe_idx is not None:
                return list(statements), False, "multiple qualified_events statements"
            qe_idx = idx
    if qe_idx is None:
        return list(statements), False, "qualified_events statement not found"

    qe_stmt = statements[qe_idx]
    matched = _find_qe_pe_ac_spans(qe_stmt)
    if matched is None:
        return list(statements), False, "unrecognized qualified_events AdditionalCriteria shape"

    pe_ref = circe_scratch_ref(
        spec,
        "primary_events",
        work_schema=work_schema,
        databricks_session_id=databricks_session_id,
    )
    ac_rewritten, n_replaced = _replace_duplicated_pe_subqueries(
        matched.ac_sql, matched.pe_sql, pe_ref
    )
    if n_replaced == 0:
        return (
            list(statements),
            False,
            "no duplicated primary_events subquery inside AdditionalCriteria",
        )

    decomposed: tuple[str, str] | None = None
    if decompose_additional_criteria:
        decomposed = rewrite_criteria_group_ac(ac_rewritten, add_crit, pe_ref, spec)

    if decomposed is not None and decomposed[0] == "collapsed_where":
        new_inner = (
            "SELECT _oe.event_id, _oe.person_id, _oe.start_date, _oe.end_date, "
            "_oe.op_start_date, _oe.op_end_date,\n"
            "         row_number() OVER (PARTITION BY _oe.person_id "
            f"ORDER BY _oe.start_date {matched.sort_dir}) AS ordinal,\n"
            "         CAST(_oe.visit_occurrence_id AS bigint) AS visit_occurrence_id\n"
            f"  FROM {pe_ref} _oe\n"
            f"  WHERE {decomposed[1]}"
        )
        new_qe_stmt = replace_spans(
            qe_stmt, [(matched.inner_select_span[0], matched.inner_select_span[1], new_inner)]
        )
    else:
        final_ac_sql = decomposed[1] if decomposed is not None else ac_rewritten
        new_qe_stmt = replace_spans(
            qe_stmt,
            [
                (matched.pe_parens_span[0], matched.pe_parens_span[1], pe_ref),
                (matched.ac_parens_span[0], matched.ac_parens_span[1], f"(\n{final_ac_sql}\n)"),
            ],
        )

    pe_create_stmt = circe_create_scratch_sql(
        spec,
        "primary_events",
        matched.pe_sql,
        work_schema=work_schema,
        databricks_session_id=databricks_session_id,
    )
    pe_drop_stmt = circe_drop_scratch_sql(
        spec,
        "primary_events",
        work_schema=work_schema,
        databricks_session_id=databricks_session_id,
    )

    out_stmts: list[str] = []
    qe_analyzed_after = False
    if qe_idx + 1 < len(statements):
        next_cln = statement_cleanup_target(
            statements[qe_idx + 1], spec, databricks_session_id=databricks_session_id
        )
        if next_cln == ("analyze", "qualified_events"):
            qe_analyzed_after = True

    for idx, stmt in enumerate(statements):
        if idx == qe_idx:
            out_stmts.append(pe_create_stmt)
            out_stmts.append(new_qe_stmt)
            if not qe_analyzed_after:
                out_stmts.append(pe_drop_stmt)
            continue
        out_stmts.append(stmt)
        if qe_analyzed_after and idx == qe_idx + 1:
            out_stmts.append(pe_drop_stmt)

    return out_stmts, True, None
