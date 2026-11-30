"""Pass 2B: Factoring repeated nested correlated criteria (``wrap_criteria_query``)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from prognos._sqlopt.dialects import DialectSpec
from prognos._sqlopt.lexer import Token
from prognos._sqlopt.passes._circe_sql import (
    RuleStepMeta,
    circe_create_scratch_sql,
    circe_drop_scratch_sql,
    circe_scratch_ref,
    code_tokens,
    created_logical_target,
    match_keyword_seq,
    match_paren_span,
    normalize_tokens,
    parse_circe_dict,
    read_table_ref_at,
    replace_spans,
    statement_cleanup_target,
)

__all__ = ["apply_criteria_factoring"]

_WRAP_PE_PREFIX = (
    "select",
    "pe",
    ".",
    "person_id",
    ",",
    "pe",
    ".",
    "event_id",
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
    "visit_occurrence_id",
    ",",
    "pe",
    ".",
    "sort_date",
    "from",
    "(",
)

_QOP_SELECT_PREFIX = (
    "select",
    "q",
    ".",
    "person_id",
    ",",
    "q",
    ".",
    "event_id",
    ",",
    "q",
    ".",
    "start_date",
    ",",
    "q",
    ".",
    "end_date",
    ",",
    "q",
    ".",
    "visit_occurrence_id",
    ",",
    "op",
    ".",
    "observation_period_start_date",
    "as",
    "op_start_date",
    ",",
    "op",
    ".",
    "observation_period_end_date",
    "as",
    "op_end_date",
    "from",
    "(",
)


@dataclass(frozen=True, slots=True)
class _WrappedBlock:
    base_span: tuple[int, int]
    base_sql: str
    op_table_ref: str
    qop_spans: tuple[tuple[int, int], ...]


def _group_has_nested_correlated(group: object) -> bool:
    if not isinstance(group, dict):
        return False
    raw_cl = group.get("CriteriaList")
    if raw_cl is None:
        raw_cl = group.get("criteriaList")
    if isinstance(raw_cl, list):
        for item in raw_cl:
            if not isinstance(item, dict):
                continue
            crit_wrap = item.get("Criteria") or item.get("criteria")
            if isinstance(crit_wrap, dict):
                for val in crit_wrap.values():
                    if isinstance(val, dict):
                        corr = val.get("CorrelatedCriteria") or val.get("correlatedCriteria")
                        if isinstance(corr, dict) and (
                            corr.get("CriteriaList")
                            or corr.get("DemographicCriteriaList")
                            or corr.get("Groups")
                        ):
                            return True
    raw_gl = group.get("Groups")
    if raw_gl is None:
        raw_gl = group.get("groups")
    if isinstance(raw_gl, list):
        for sg in raw_gl:
            if _group_has_nested_correlated(sg):
                return True
    return False


def _primary_criteria_has_nested_correlated(parsed: dict[str, object]) -> bool:
    """Return ``True`` when ``PrimaryCriteria.CriteriaList`` nests ``CorrelatedCriteria``."""
    pc = parsed.get("PrimaryCriteria")
    if pc is None:
        pc = parsed.get("primaryCriteria")
    if not isinstance(pc, dict):
        return False
    raw_cl = pc.get("CriteriaList")
    if raw_cl is None:
        raw_cl = pc.get("criteriaList")
    if not isinstance(raw_cl, list):
        return False
    for item in raw_cl:
        if not isinstance(item, dict):
            continue
        for val in item.values():
            if not isinstance(val, dict):
                continue
            corr = val.get("CorrelatedCriteria") or val.get("correlatedCriteria")
            if isinstance(corr, dict) and (
                corr.get("CriteriaList")
                or corr.get("criteriaList")
                or corr.get("DemographicCriteriaList")
                or corr.get("demographicCriteriaList")
                or corr.get("Groups")
                or corr.get("groups")
            ):
                return True
    return False


def _matches_lower_seq(code: Sequence[Token], start: int, expected: tuple[str, ...]) -> bool:
    if start + len(expected) > len(code):
        return False
    return all(code[start + off].text.lower() == exp for off, exp in enumerate(expected))


def _has_nested_wrap_or_outer_aliases(code: Sequence[Token]) -> bool:
    """Reject factoring if ``<BASE_QUERY>`` itself nests ``wrap_criteria_query`` or ``P./E.``."""
    n = len(code)
    for i in range(n):
        if _matches_lower_seq(code, i, _WRAP_PE_PREFIX):
            return True
        tok = code[i]
        if tok.kind == "word" and tok.text.upper() in ("P", "PE", "E"):
            prev = code[i - 1] if i > 0 else None
            nxt = code[i + 1] if i + 1 < n else None
            if (prev is None or prev.text != ".") and nxt is not None and nxt.text == ".":
                return True
    return False


def _find_matching_qop_spans(
    sql: str,
    code: Sequence[Token],
    grp_open: int,
    grp_close: int,
    base_norm: tuple[str, ...],
) -> tuple[str, list[tuple[int, int]]] | None:
    """Find all ``(SELECT Q... FROM (<INNER_Q>) Q JOIN <OP_TBL> OP ...)`` matching ``base_norm``."""
    op_table_ref: str | None = None
    spans: list[tuple[int, int]] = []
    idx = grp_open + 1
    while idx < grp_close:
        if code[idx].text == "(" and _matches_lower_seq(code, idx + 1, _QOP_SELECT_PREFIX):
            qop_open = idx
            qop_close = match_paren_span(code, qop_open)
            if qop_close is not None and qop_close < grp_close:
                inner_open = qop_open + 1 + len(_QOP_SELECT_PREFIX) - 1
                inner_close = match_paren_span(code, inner_open)
                if inner_close is not None and inner_close < qop_close:
                    cur = match_keyword_seq(code, inner_close + 1, "Q", "JOIN")
                    if cur is not None:
                        op_read = read_table_ref_at(code, cur, sql)
                        if op_read is not None:
                            op_ref, after_op = op_read
                            tail_norm = [t.text.lower() for t in code[after_op:qop_close]]
                            expected_tail = [
                                "op",
                                "on",
                                "q",
                                ".",
                                "person_id",
                                "=",
                                "op",
                                ".",
                                "person_id",
                                "and",
                                "op",
                                ".",
                                "observation_period_start_date",
                                "<",
                                "=",
                                "q",
                                ".",
                                "start_date",
                                "and",
                                "op",
                                ".",
                                "observation_period_end_date",
                                ">",
                                "=",
                                "q",
                                ".",
                                "start_date",
                            ]
                            if (
                                tail_norm == expected_tail
                                and normalize_tokens(code[inner_open + 1 : inner_close])
                                == base_norm
                            ):
                                if op_table_ref is None:
                                    op_table_ref = op_ref
                                elif op_table_ref.lower() != op_ref.lower():
                                    return None
                                spans.append((code[qop_open].start, code[qop_close].end))
                                idx = qop_close + 1
                                continue
        idx += 1

    if op_table_ref is None or len(spans) < 2:
        return None
    return op_table_ref, spans


def _find_wrapped_blocks(sql: str) -> list[_WrappedBlock]:
    """Locate disjoint ``wrap_criteria_query`` blocks with ``>= 2`` repeated ``Q+OP`` scans."""
    code = code_tokens(sql)
    blocks: list[_WrappedBlock] = []
    n = len(code)
    i = 0
    while i < n:
        if _matches_lower_seq(code, i, _WRAP_PE_PREFIX):
            base_open = i + len(_WRAP_PE_PREFIX) - 1
            base_close = match_paren_span(code, base_open)
            if base_close is not None:
                cur = match_keyword_seq(code, base_close + 1, "PE", "JOIN")
                if cur is not None and cur < n and code[cur].text == "(":
                    grp_open = cur
                    grp_close = match_paren_span(code, grp_open)
                    if grp_close is not None:
                        ac_ok = match_keyword_seq(code, grp_close + 1, "AC", "ON")
                        tail = (
                            [t.text.lower() for t in code[ac_ok : ac_ok + 15]]
                            if ac_ok is not None
                            else []
                        )
                        expected_ac = [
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
                        base_code = code[base_open + 1 : base_close]
                        if tail == expected_ac and not _has_nested_wrap_or_outer_aliases(base_code):
                            base_norm = normalize_tokens(base_code)
                            qops = _find_matching_qop_spans(
                                sql, code, grp_open, grp_close, base_norm
                            )
                            if qops is not None:
                                op_ref, qop_spans = qops
                                blocks.append(
                                    _WrappedBlock(
                                        base_span=(
                                            code[base_open].start,
                                            code[base_close].end,
                                        ),
                                        base_sql=sql[
                                            code[base_open].end : code[base_close].start
                                        ].strip(),
                                        op_table_ref=op_ref,
                                        qop_spans=tuple(qop_spans),
                                    )
                                )
                                i = grp_close + 1
                                continue
        i += 1
    return blocks


def _build_factor_pair(
    blk: _WrappedBlock,
    base_logical: str,
    op_logical: str,
    spec: DialectSpec,
    *,
    prev_events_ref: str | None,
    work_schema: str | None,
    databricks_session_id: str | None,
) -> tuple[str, str, list[str], list[str]]:
    """Build ``fc_base`` + ``fc_op`` create/drop statements for one wrapped block."""
    base_ref = circe_scratch_ref(
        spec,
        base_logical,
        work_schema=work_schema,
        databricks_session_id=databricks_session_id,
    )
    op_ref = circe_scratch_ref(
        spec,
        op_logical,
        work_schema=work_schema,
        databricks_session_id=databricks_session_id,
    )
    where_filter = (
        f"\nWHERE EXISTS (SELECT 1 FROM {prev_events_ref} _fp WHERE _fp.person_id = _fb.person_id)"
        if prev_events_ref is not None
        else ""
    )
    base_select = (
        "SELECT _fb.person_id, _fb.event_id, _fb.start_date, _fb.end_date, "
        "_fb.visit_occurrence_id, _fb.sort_date\n"
        f"FROM (\n{blk.base_sql}\n) _fb{where_filter}"
    )
    op_select = (
        "SELECT Q.person_id, Q.event_id, Q.start_date, Q.end_date, "
        "Q.visit_occurrence_id,\n"
        "       OP.observation_period_start_date AS op_start_date,\n"
        "       OP.observation_period_end_date AS op_end_date\n"
        f"FROM {base_ref} Q\n"
        f"JOIN {blk.op_table_ref} OP ON Q.person_id = OP.person_id\n"
        "  AND OP.observation_period_start_date <= Q.start_date\n"
        "  AND OP.observation_period_end_date >= Q.start_date"
    )
    pre_stmts = [
        circe_create_scratch_sql(
            spec,
            base_logical,
            base_select,
            work_schema=work_schema,
            databricks_session_id=databricks_session_id,
        ),
        circe_create_scratch_sql(
            spec,
            op_logical,
            op_select,
            work_schema=work_schema,
            databricks_session_id=databricks_session_id,
        ),
    ]
    post_stmts = [
        circe_drop_scratch_sql(
            spec,
            op_logical,
            work_schema=work_schema,
            databricks_session_id=databricks_session_id,
        ),
        circe_drop_scratch_sql(
            spec,
            base_logical,
            work_schema=work_schema,
            databricks_session_id=databricks_session_id,
        ),
    ]
    return base_ref, op_ref, pre_stmts, post_stmts


def _factor_primary_events_stmt(
    stmt: str,
    spec: DialectSpec,
    *,
    work_schema: str | None,
    databricks_session_id: str | None,
) -> tuple[str, list[str], list[str], int]:
    """Factor repeated ``wrap_criteria_query`` blocks in PE and ``qualified_events``."""
    blocks = _find_wrapped_blocks(stmt)
    if not blocks:
        return stmt, [], [], 0

    edits: list[tuple[int, int, str]] = []
    pre_stmts: list[str] = []
    post_stmts: list[str] = []
    seen_blocks: dict[tuple[tuple[str, ...], str], tuple[str, str]] = {}
    unique_idx = 0

    for blk in blocks:
        key = (normalize_tokens(code_tokens(blk.base_sql)), blk.op_table_ref.lower())
        existing = seen_blocks.get(key)
        if existing is None:
            base_logical = f"fc_base_pe_{unique_idx}"
            op_logical = f"fc_op_pe_{unique_idx}"
            unique_idx += 1
            base_ref, op_ref, pre, post = _build_factor_pair(
                blk,
                base_logical,
                op_logical,
                spec,
                prev_events_ref=None,
                work_schema=work_schema,
                databricks_session_id=databricks_session_id,
            )
            seen_blocks[key] = (base_ref, op_ref)
            pre_stmts.extend(pre)
            post_stmts.extend(post)
        else:
            base_ref, op_ref = existing

        edits.append((blk.base_span[0], blk.base_span[1], base_ref))
        for q_start, q_end in blk.qop_spans:
            edits.append((q_start, q_end, op_ref))

    return replace_spans(stmt, edits), pre_stmts, post_stmts, len(blocks)


def apply_criteria_factoring(
    statements: Sequence[str],
    rule_meta_map: dict[int, RuleStepMeta],
    definition_json: str | None,
    spec: DialectSpec,
    *,
    work_schema: str | None = None,
    databricks_session_id: str | None = None,
) -> tuple[list[str], dict[int, RuleStepMeta], bool, str | None]:
    """Materialize repeated ``wrap_criteria_query`` base/OP slices once as scratch tables.

    Handles both nested ``CorrelatedCriteria`` inside ``PrimaryCriteria`` (materializing
    into ``fc_base_pe_*`` / ``fc_op_pe_*``) and inside ``InclusionRules`` (materializing into
    ``fc_base_<rule>_*`` / ``fc_op_<rule>_*`` filtered by surviving ``prev_events_ref``).
    """
    parsed = parse_circe_dict(definition_json)
    if parsed is None:
        return list(statements), dict(rule_meta_map), False, "missing or invalid Circe JSON"
    # On Databricks/Spark, unfiltered PrimaryCriteria factoring (prev_events_ref=None) writes
    # full-CDM clinical/observation_period slices to Delta on cloud storage, which is slower
    # than Spark Photon's in-memory ExchangeReuse on large CDM tables.
    # Cohort-filtered InclusionRules factoring (scoped to surviving active_events) still runs.
    has_primary_nested = spec.name != "databricks" and _primary_criteria_has_nested_correlated(
        parsed
    )
    raw_rules = parsed.get("InclusionRules")
    if raw_rules is None:
        raw_rules = parsed.get("inclusionRules")
    rules = raw_rules if isinstance(raw_rules, list) else []

    if not isinstance(raw_rules, list) and not has_primary_nested:
        return list(statements), dict(rule_meta_map), False, "no InclusionRules in Circe JSON"
    if not rule_meta_map and not has_primary_nested:
        return list(statements), {}, False, "no eligible inclusion rule statements to factor"

    pe_target_idx: int | None = None
    pe_logical_name = ""
    if has_primary_nested:
        qe_cand: int | None = None
        for idx, stmt in enumerate(statements):
            target = created_logical_target(
                stmt,
                spec,
                work_schema=work_schema,
                databricks_session_id=databricks_session_id,
            )
            if target is None:
                continue
            low = target[1].lower()
            if low == "primary_events":
                pe_target_idx = idx
                pe_logical_name = "primary_events"
                break
            if low == "qualified_events" and qe_cand is None:
                qe_cand = idx
        if pe_target_idx is None and qe_cand is not None:
            pe_target_idx = qe_cand
            pe_logical_name = "qualified_events"

    out_stmts: list[str] = []
    updated_meta: dict[int, RuleStepMeta] = {}
    factored_blocks = 0
    pending_pe_post: list[str] = []
    pe_analyze_idx: int | None = None
    if pe_target_idx is not None and pe_target_idx + 1 < len(statements):
        next_cln = statement_cleanup_target(
            statements[pe_target_idx + 1], spec, databricks_session_id=databricks_session_id
        )
        if next_cln == ("analyze", pe_logical_name):
            pe_analyze_idx = pe_target_idx + 1

    for stmt_idx, stmt in enumerate(statements):
        if stmt_idx == pe_target_idx:
            rw_pe, pre_pe, post_pe, n_pe = _factor_primary_events_stmt(
                stmt,
                spec,
                work_schema=work_schema,
                databricks_session_id=databricks_session_id,
            )
            if n_pe > 0:
                out_stmts.extend(pre_pe)
                out_stmts.append(rw_pe)
                if pe_analyze_idx is not None:
                    pending_pe_post = post_pe
                else:
                    out_stmts.extend(post_pe)
                factored_blocks += n_pe
                continue

        meta = rule_meta_map.get(stmt_idx)
        if meta is None or not (0 <= meta.orig_rule_idx < len(rules)):
            out_stmts.append(stmt)
            if pending_pe_post and stmt_idx == pe_analyze_idx:
                out_stmts.extend(pending_pe_post)
                pending_pe_post = []
            continue

        rule_obj = rules[meta.orig_rule_idx]
        expr = (
            rule_obj.get("expression") or rule_obj.get("Expression")
            if isinstance(rule_obj, dict)
            else None
        )
        if not _group_has_nested_correlated(expr):
            updated_meta[len(out_stmts)] = meta
            out_stmts.append(stmt)
            continue

        blocks = _find_wrapped_blocks(stmt)
        if not blocks:
            updated_meta[len(out_stmts)] = meta
            out_stmts.append(stmt)
            continue

        edits: list[tuple[int, int, str]] = []
        pre_stmts: list[str] = []
        post_stmts: list[str] = []
        step_tag = str(meta.orig_rule_idx)

        for b_idx, blk in enumerate(blocks):
            base_ref, op_ref, pre, post = _build_factor_pair(
                blk,
                f"fc_base_{step_tag}_{b_idx}",
                f"fc_op_{step_tag}_{b_idx}",
                spec,
                prev_events_ref=meta.prev_events_ref,
                work_schema=work_schema,
                databricks_session_id=databricks_session_id,
            )
            pre_stmts.extend(pre)
            post_stmts.extend(post)
            edits.append((blk.base_span[0], blk.base_span[1], base_ref))
            for q_start, q_end in blk.qop_spans:
                edits.append((q_start, q_end, op_ref))
            factored_blocks += 1

        rewritten_stmt = replace_spans(stmt, edits)
        out_stmts.extend(pre_stmts)
        updated_meta[len(out_stmts)] = meta
        out_stmts.append(rewritten_stmt)
        out_stmts.extend(post_stmts)

    if pending_pe_post:
        out_stmts.extend(pending_pe_post)

    if factored_blocks == 0:
        return (
            list(statements),
            dict(rule_meta_map),
            False,
            "no repeated nested CorrelatedCriteria blocks found",
        )
    return out_stmts, updated_meta, True, None
