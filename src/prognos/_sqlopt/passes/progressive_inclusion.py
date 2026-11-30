"""Pass 2A: Progressive ``active_events`` narrowing and cost-aware inclusion rule ordering."""

from __future__ import annotations

from collections.abc import Sequence

from prognos._sqlopt.dialects import DialectSpec
from prognos._sqlopt.lexer import Token
from prognos._sqlopt.passes._circe_sql import (
    RuleStepMeta,
    circe_create_scratch_sql,
    circe_drop_scratch_sql,
    circe_logical_name,
    circe_scratch_ref,
    code_tokens,
    created_logical_target,
    match_keyword_seq,
    match_paren_span,
    normalize_tokens,
    parse_circe_dict,
    read_table_ref_at,
    replace_table_ref_tokens,
    statement_cleanup_target,
    statements_touch_stats,
    unquoted_lower_parts,
    unwrap_statement_body,
)

__all__ = [
    "RuleStepMeta",
    "apply_progressive_inclusion",
    "collect_baseline_rule_meta",
]

_CRITERIA_COSTS: dict[str, int] = {
    "DemographicCriteria": 1,
    "ConditionEra": 5,
    "DrugEra": 5,
    "DoseEra": 5,
    "ProcedureOccurrence": 5,
    "DeviceExposure": 5,
    "Death": 5,
    "Specimen": 5,
    "ConditionOccurrence": 10,
    "Observation": 10,
    "VisitOccurrence": 10,
    "VisitDetail": 10,
    "ObservationPeriod": 10,
    "PayerPlanPeriod": 10,
    "LocationRegion": 10,
    "Episode": 10,
    "DrugExposure": 15,
    "Measurement": 15,
}


def _find_keyword_from(code: Sequence[Token], start: int, end: int, word: str) -> int | None:
    for idx in range(start, end):
        if code[idx].kind == "word" and code[idx].text.upper() == word:
            return idx
    return None


def _extract_inclusion_rule_ac_body(
    stmt: str,
    qe_parts_lower: tuple[str, ...],
    spec: DialectSpec,
) -> str | None:
    """Extract ``<AC_BODY>`` from Circe's ``Inclusion_r`` SQL wrapper, or ``None`` if unexpected."""
    unwrapped = unwrap_statement_body(stmt, spec)
    if unwrapped is None:
        return None
    body = unwrapped.body
    code = code_tokens(body)
    if not code:
        return None

    if unwrapped.kind == "select_into":
        # unwrap_statement_body already extracted the inner `( ... ) Results` subquery on T-SQL.
        inner_start = 0
        res_close = len(code)
    else:
        # Find top-level `FROM ( select pe.person_id... FROM <qe> pe JOIN ( <AC> ) AC ... ) Results`
        depth = 0
        from_idx: int | None = None
        for idx, tok in enumerate(code):
            if tok.text == "(":
                depth += 1
            elif tok.text == ")":
                depth -= 1
            elif depth == 0 and tok.kind == "word" and tok.text.upper() == "FROM":
                from_idx = idx
                break
        if from_idx is None or from_idx + 1 >= len(code) or code[from_idx + 1].text != "(":
            return None
        res_open = from_idx + 1
        res_close = match_paren_span(code, res_open)
        if res_close is None or res_close + 1 >= len(code):
            return None
        if code[res_close + 1].kind != "word" or code[res_close + 1].text.upper() != "RESULTS":
            return None
        if res_close + 2 != len(code):
            return None
        inner_start = res_open + 1

    # Inside ( ... ) Results, match:
    # SELECT pe . person_id , pe . event_id FROM <qe> pe JOIN ( <AC_BODY> ) AC
    # ON AC . person_id = pe . person_id AND AC . event_id = pe . event_id
    cur = match_keyword_seq(code, inner_start, "SELECT")
    if cur is None:
        return None
    expected_cols = ("pe", ".", "person_id", ",", "pe", ".", "event_id", "from")
    for tok_txt in expected_cols:
        if cur >= res_close or code[cur].text.lower() != tok_txt:
            return None
        cur += 1

    ref_read = read_table_ref_at(code, cur, body)
    if ref_read is None:
        return None
    ref_str, cur = ref_read
    if unquoted_lower_parts(spec, ref_str) != qe_parts_lower:
        return None

    cur = match_keyword_seq(code, cur, "PE", "JOIN")
    if cur is None or cur >= res_close or code[cur].text != "(":
        return None
    ac_open = cur
    ac_close = match_paren_span(code, ac_open)
    if ac_close is None or ac_close >= res_close:
        return None

    tail = [tok.text.lower() for tok in code[ac_close + 1 : res_close]]
    expected_tail = [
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
    if tail != expected_tail:
        return None

    return body[code[ac_open].end : code[ac_close].start].strip()


def _verify_included_events_sql(stmt: str, limit_type: str, spec: DialectSpec) -> bool:
    """Verify ``included_events`` SQL matches the expected Circe bitmask + limit shape."""
    del spec
    norm_joined = " ".join(normalize_tokens(code_tokens(stmt)))
    if "inclusion_rule_mask" not in norm_joined or "power (" not in norm_joined:
        return False
    if "qualified_events" not in norm_joined or "inclusion_events" not in norm_joined:
        return False
    has_ord_filter = "where results . ordinal = 1" in norm_joined
    if limit_type == "first":
        return has_ord_filter and "order by start_date asc" in norm_joined
    if limit_type == "last":
        return has_ord_filter and "order by start_date desc" in norm_joined
    if limit_type == "all":
        return not has_ord_filter
    return False


def _score_group_recursive(group: dict[str, object]) -> tuple[int, int, bool]:
    """Return ``(nested_cc_count, weighted_cost, has_positive_root_crit)`` for a rule group."""
    nested_cc = 0
    cost = 0

    raw_cl = group.get("CriteriaList")
    if raw_cl is None:
        raw_cl = group.get("criteriaList")
    criteria_list = raw_cl if isinstance(raw_cl, list) else []

    raw_dl = group.get("DemographicCriteriaList")
    if raw_dl is None:
        raw_dl = group.get("demographicCriteriaList")
    demo_list = raw_dl if isinstance(raw_dl, list) else []

    raw_gl = group.get("Groups")
    if raw_gl is None:
        raw_gl = group.get("groups")
    subgroups = raw_gl if isinstance(raw_gl, list) else []

    has_positive = bool(demo_list)
    cost += len(demo_list) * _CRITERIA_COSTS["DemographicCriteria"]

    for item in criteria_list:
        if not isinstance(item, dict):
            continue
        crit_wrap = item.get("Criteria") or item.get("criteria")
        crit_type = ""
        crit_body: dict[str, object] = {}
        if isinstance(crit_wrap, dict):
            for k, v in crit_wrap.items():
                crit_type = str(k)
                if isinstance(v, dict):
                    crit_body = v
                break
        cost += _CRITERIA_COSTS.get(crit_type, 10)
        if crit_body.get("First") or crit_body.get("first"):
            cost += 20
        corr = crit_body.get("CorrelatedCriteria") or crit_body.get("correlatedCriteria")
        if isinstance(corr, dict) and (
            corr.get("CriteriaList") or corr.get("DemographicCriteriaList") or corr.get("Groups")
        ):
            nested_cc += 1
            sub_n, sub_c, _ = _score_group_recursive(corr)
            nested_cc += sub_n
            cost += sub_c

        occ = item.get("Occurrence") or item.get("occurrence")
        if occ is None:
            has_positive = True
        elif isinstance(occ, dict):
            otype = occ.get("Type")
            if otype is None:
                otype = occ.get("type")
            ocount = occ.get("Count")
            if ocount is None:
                ocount = occ.get("count")
            if otype in (0, 2) and isinstance(ocount, int) and not isinstance(ocount, bool):
                if ocount >= 1:
                    has_positive = True

    for sg in subgroups:
        if isinstance(sg, dict):
            cost += 10
            sub_n, sub_c, _ = _score_group_recursive(sg)
            nested_cc += sub_n
            cost += sub_c

    return nested_cc, cost, has_positive


def _score_inclusion_rule(rule: dict[str, object], rule_idx: int) -> tuple[int, int, int, int]:
    """Return deterministic cost score tuple so cheap/positive rules execute before heavy ones."""
    expr = rule.get("expression") or rule.get("Expression")
    if not isinstance(expr, dict):
        return (1, 1, 1000, rule_idx)
    nested_cc, cost, has_positive = _score_group_recursive(expr)
    gtype = str(expr.get("Type") or expr.get("type") or "ALL").strip().upper()
    is_negative_flag = 0 if (gtype == "ALL" and has_positive) else 1
    return (nested_cc, is_negative_flag, cost, rule_idx)


def _locate_circe_pipeline_anchors(
    statements: Sequence[str],
    n_rules: int,
    spec: DialectSpec,
    *,
    work_schema: str | None = None,
    databricks_session_id: str | None = None,
) -> tuple[int, str, dict[int, tuple[int, str]], int, int] | None:
    """Locate ``qualified_events``, ``Inclusion_*``, ``inclusion_events``, ``included_events``."""
    qe_idx: int | None = None
    qe_ref: str | None = None
    incl_creates: dict[int, tuple[int, str]] = {}
    ie_idx: int | None = None
    inc_ev_idx: int | None = None

    expected_incl = {f"inclusion_{r}": r for r in range(n_rules)}

    for idx, stmt in enumerate(statements):
        target = created_logical_target(
            stmt,
            spec,
            work_schema=work_schema,
            databricks_session_id=databricks_session_id,
        )
        if target is None:
            continue
        ref_str, logical = target
        low = logical.lower()
        if low == "qualified_events":
            if qe_idx is not None:
                return None
            qe_idx = idx
            qe_ref = ref_str
        elif low in expected_incl:
            r = expected_incl[low]
            if r in incl_creates:
                return None
            incl_creates[r] = (idx, ref_str)
        elif low == "inclusion_events":
            if ie_idx is not None:
                return None
            ie_idx = idx
        elif low == "included_events":
            if inc_ev_idx is not None:
                return None
            inc_ev_idx = idx

    if qe_idx is None or qe_ref is None or ie_idx is None or inc_ev_idx is None:
        return None
    if len(incl_creates) != n_rules:
        return None
    max_incl = max(pos for pos, _ in incl_creates.values())
    min_incl = min(pos for pos, _ in incl_creates.values())
    if not (qe_idx < min_incl and max_incl < ie_idx < inc_ev_idx):
        return None
    return qe_idx, qe_ref, incl_creates, ie_idx, inc_ev_idx


def collect_baseline_rule_meta(
    statements: Sequence[str],
    definition_json: str | None,
    spec: DialectSpec,
    *,
    work_schema: str | None = None,
    databricks_session_id: str | None = None,
) -> dict[int, RuleStepMeta]:
    """Build ``RuleStepMeta`` for non-progressive ``Inclusion_r`` steps (e.g. 1-rule cohorts)."""
    parsed = parse_circe_dict(definition_json)
    if parsed is None:
        return {}
    rules = parsed.get("InclusionRules")
    if rules is None:
        rules = parsed.get("inclusionRules")
    if not isinstance(rules, list) or not rules:
        return {}
    if statements_touch_stats(statements, spec, databricks_session_id=databricks_session_id):
        return {}
    anchors = _locate_circe_pipeline_anchors(
        statements,
        len(rules),
        spec,
        work_schema=work_schema,
        databricks_session_id=databricks_session_id,
    )
    if anchors is None:
        return {}
    _, qe_ref, incl_creates, _, _ = anchors
    return {
        pos: RuleStepMeta(
            orig_rule_idx=r,
            prev_events_ref=qe_ref,
            out_table_ref=ref_str,
            is_progressive=False,
        )
        for r, (pos, ref_str) in incl_creates.items()
    }


def _statements_reference_only_cleanups(
    statements: Sequence[str],
    allowed_indices: set[int],
    forbidden_logicals: frozenset[str],
    spec: DialectSpec,
    *,
    databricks_session_id: str | None = None,
) -> set[int] | None:
    """Verify non-create references to ``Inclusion_*``/``inclusion_events`` are cleanups only."""
    cleanup_indices: set[int] = set()
    for idx, stmt in enumerate(statements):
        if idx in allowed_indices:
            continue
        cln = statement_cleanup_target(stmt, spec, databricks_session_id=databricks_session_id)
        if cln is not None and cln[1].lower() in forbidden_logicals:
            cleanup_indices.add(idx)
            continue
        for tok in code_tokens(stmt):
            if tok.kind not in ("word", "quoted_ident"):
                continue
            raw = unquoted_lower_parts(spec, tok.text)[-1]
            logical = circe_logical_name(
                raw, spec.name, databricks_session_id=databricks_session_id
            ).lower()
            if logical in forbidden_logicals:
                return None
    return cleanup_indices


def apply_progressive_inclusion(
    statements: Sequence[str],
    definition_json: str | None,
    spec: DialectSpec,
    *,
    work_schema: str | None = None,
    databricks_session_id: str | None = None,
) -> tuple[list[str], dict[int, RuleStepMeta], bool, str | None]:
    """Replace independent ``Inclusion_0..N`` + bitmask with sequential ``active_events`` narrowing.

    Returns ``(new_statements, rule_meta_map, applied, skip_reason)``.
    """
    parsed = parse_circe_dict(definition_json)
    if parsed is None:
        return list(statements), {}, False, "missing or invalid Circe JSON"
    rules = parsed.get("InclusionRules")
    if rules is None:
        rules = parsed.get("inclusionRules")
    if not isinstance(rules, list) or len(rules) < 2:
        return list(statements), {}, False, "fewer than 2 inclusion rules"
    if not all(isinstance(r, dict) for r in rules):
        return list(statements), {}, False, "malformed InclusionRules entries"
    n_rules = len(rules)

    if statements_touch_stats(statements, spec, databricks_session_id=databricks_session_id):
        return list(statements), {}, False, "cohort stats enabled or stats tables present"

    anchors = _locate_circe_pipeline_anchors(
        statements,
        n_rules,
        spec,
        work_schema=work_schema,
        databricks_session_id=databricks_session_id,
    )
    if anchors is None:
        return list(statements), {}, False, "unrecognized Circe inclusion statement sequence"
    qe_idx, qe_ref, incl_creates, ie_idx, inc_ev_idx = anchors
    del qe_idx

    raw_limit = parsed.get("ExpressionLimit")
    if raw_limit is None:
        raw_limit = parsed.get("expressionLimit")
    if raw_limit is None:
        limit_type = "all"
    elif isinstance(raw_limit, dict):
        limit_type = str(raw_limit.get("Type") or raw_limit.get("type") or "All").strip().lower()
    else:
        return list(statements), {}, False, "unrecognized ExpressionLimit structure"
    if limit_type not in ("first", "last", "all"):
        return list(statements), {}, False, f"unsupported ExpressionLimit type: {limit_type!r}"
    if not _verify_included_events_sql(statements[inc_ev_idx], limit_type, spec):
        return list(statements), {}, False, "included_events SQL did not match ExpressionLimit"

    forbidden_logicals = frozenset(
        {"inclusion_events", *(f"inclusion_{r}" for r in range(n_rules))}
    )
    allowed_indices = {*(pos for pos, _ in incl_creates.values()), ie_idx, inc_ev_idx}
    cleanup_indices = _statements_reference_only_cleanups(
        statements,
        allowed_indices,
        forbidden_logicals,
        spec,
        databricks_session_id=databricks_session_id,
    )
    if cleanup_indices is None:
        return (
            list(statements),
            {},
            False,
            "unexpected statement reference to Inclusion_r or inclusion_events",
        )

    qe_parts = unquoted_lower_parts(spec, qe_ref)
    ac_bodies: dict[int, str] = {}
    for r, (pos, _) in incl_creates.items():
        ac_sql = _extract_inclusion_rule_ac_body(statements[pos], qe_parts, spec)
        if ac_sql is None:
            return (
                list(statements),
                {},
                False,
                f"unrecognized outer wrapper SQL for Inclusion_{r}",
            )
        ac_bodies[r] = ac_sql

    ordered_rules = sorted(
        range(n_rules),
        key=lambda r: _score_inclusion_rule(rules[r], r),  # type: ignore[arg-type]
    )
    first_incl_pos = min(pos for pos, _ in incl_creates.values())
    skip_indices = allowed_indices | cleanup_indices

    out_stmts: list[str] = []
    rule_meta: dict[int, RuleStepMeta] = {}
    last_active_logical = ""
    last_active_ref = qe_ref

    for idx, stmt in enumerate(statements):
        if idx == first_incl_pos:
            prev_ref = qe_ref
            prev_logical: str | None = None
            for step_pos, orig_r in enumerate(ordered_rules, start=1):
                next_logical = f"active_events_{step_pos}"
                next_ref = circe_scratch_ref(
                    spec,
                    next_logical,
                    work_schema=work_schema,
                    databricks_session_id=databricks_session_id,
                )
                ac_rewritten = replace_table_ref_tokens(ac_bodies[orig_r], spec, qe_parts, prev_ref)
                select_sql = (
                    "SELECT pe.event_id, pe.person_id, pe.start_date, pe.end_date, "
                    "pe.op_start_date, pe.op_end_date, pe.visit_occurrence_id\n"
                    f"FROM {prev_ref} pe\n"
                    f"JOIN (\n{ac_rewritten}\n) AC "
                    "ON AC.person_id = pe.person_id AND AC.event_id = pe.event_id"
                )
                create_sql = circe_create_scratch_sql(
                    spec,
                    next_logical,
                    select_sql,
                    work_schema=work_schema,
                    databricks_session_id=databricks_session_id,
                )
                out_pos = len(out_stmts)
                out_stmts.append(create_sql)
                rule_meta[out_pos] = RuleStepMeta(
                    orig_rule_idx=orig_r,
                    prev_events_ref=prev_ref,
                    out_table_ref=next_ref,
                    is_progressive=True,
                )
                if prev_logical is not None:
                    out_stmts.append(
                        circe_drop_scratch_sql(
                            spec,
                            prev_logical,
                            work_schema=work_schema,
                            databricks_session_id=databricks_session_id,
                        )
                    )
                prev_ref = next_ref
                prev_logical = next_logical

            assert prev_logical is not None
            last_active_logical = prev_logical
            last_active_ref = prev_ref
            continue

        if idx == inc_ev_idx:
            if limit_type == "all":
                inc_select = (
                    "SELECT event_id, person_id, start_date, end_date, "
                    "op_start_date, op_end_date\n"
                    f"FROM {last_active_ref}"
                )
            else:
                order_dir = "DESC" if limit_type == "last" else "ASC"
                inc_select = (
                    "SELECT event_id, person_id, start_date, end_date, "
                    "op_start_date, op_end_date\n"
                    "FROM (\n"
                    "  SELECT event_id, person_id, start_date, end_date, "
                    "op_start_date, op_end_date,\n"
                    "         row_number() OVER (PARTITION BY person_id "
                    f"ORDER BY start_date {order_dir}) AS ordinal\n"
                    f"  FROM {last_active_ref}\n"
                    ") Results\n"
                    "WHERE Results.ordinal = 1"
                )
            out_stmts.append(
                circe_create_scratch_sql(
                    spec,
                    "included_events",
                    inc_select,
                    work_schema=work_schema,
                    databricks_session_id=databricks_session_id,
                )
            )
            out_stmts.append(
                circe_drop_scratch_sql(
                    spec,
                    last_active_logical,
                    work_schema=work_schema,
                    databricks_session_id=databricks_session_id,
                )
            )
            continue

        if idx in skip_indices:
            continue
        out_stmts.append(stmt)

    return out_stmts, rule_meta, True, None
