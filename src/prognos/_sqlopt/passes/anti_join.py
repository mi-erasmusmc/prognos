"""Pass 2C: Formal-JSON-proven anti-join (``NOT EXISTS``) and semi-join (``EXISTS``) rewrites."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from prognos._sqlopt.dialects import DialectSpec
from prognos._sqlopt.passes._circe_sql import (
    RuleStepMeta,
    UnwrappedStmt,
    code_tokens,
    match_keyword_seq,
    match_paren_span,
    parse_circe_dict,
    read_table_ref_at,
    replace_spans,
    rewrap_statement_body,
    split_top_level_union_all,
    unquoted_lower_parts,
    unwrap_statement_body,
)

__all__ = ["apply_anti_join_rewrite", "rewrite_criteria_group_ac"]


@dataclass(frozen=True, slots=True)
class _ParsedBranch:
    predicate_kind: str  # "not_exists", "exists", or "demo_exists"
    criteria_sql: str  # criteria SQL or person table ref for "demo_exists"
    on_clause: str  # ON clause (P.) or WHERE clause (E.) for "demo_exists"


def _rewrite_alias_in_sql(sql: str, old_alias_upper: str, new_alias: str) -> str | None:
    """Replace bare ``<old_alias>.<col>`` references in ``sql`` with ``<new_alias>.<col>``.

    Returns ``None`` if any bare ``<old_alias>`` appears without a following ``.``, ensuring
    strict alias scoping without shadowing inside nested subqueries.
    """
    code = code_tokens(sql)
    edits: list[tuple[int, int, str]] = []
    n = len(code)
    for idx, tok in enumerate(code):
        if tok.kind == "word" and tok.text.upper() == old_alias_upper:
            prev_tok = code[idx - 1] if idx > 0 else None
            nxt_tok = code[idx + 1] if idx + 1 < n else None
            if prev_tok is not None and prev_tok.text == ".":
                continue
            if nxt_tok is None or nxt_tok.text != ".":
                return None
            edits.append((tok.start, tok.end, new_alias))
    return replace_spans(sql, edits)


def _match_criteria_branch(
    branch_sql: str,
    branch_idx: int,
    cc_json: dict[str, object],
    prev_parts: tuple[str, ...],
    spec: DialectSpec,
) -> _ParsedBranch | None:
    """Verify both JSON occurrence semantics and SQL template before rewriting one branch."""
    occ = cc_json.get("Occurrence")
    if occ is None:
        occ = cc_json.get("occurrence")
    if occ is None:
        occ_type, occ_count, is_distinct = 2, 1, False
    elif isinstance(occ, dict):
        raw_type = occ.get("Type")
        if raw_type is None:
            raw_type = occ.get("type")
        raw_count = occ.get("Count")
        if raw_count is None:
            raw_count = occ.get("count")
        raw_dist = occ.get("IsDistinct")
        if raw_dist is None:
            raw_dist = occ.get("isDistinct")
        if isinstance(raw_type, bool) or not isinstance(raw_type, int):
            return None
        if isinstance(raw_count, bool) or not isinstance(raw_count, int):
            return None
        occ_type = int(raw_type)
        occ_count = int(raw_count)
        is_distinct = bool(raw_dist)
    else:
        return None

    # Critical safety invariant: never rewrite IsDistinct=True, Count>=2, or AT_LEAST 0.
    if is_distinct:
        return None
    if occ_type in (0, 1) and occ_count == 0:
        target_kind = "not_exists"
    elif occ_type == 2 and occ_count == 1:
        target_kind = "exists"
    else:
        return None

    code = code_tokens(branch_sql)
    n = len(code)
    cur = match_keyword_seq(code, 0, "SELECT")
    if cur is None or cur + 4 >= n:
        return None
    if code[cur].kind != "number" or code[cur].text != str(branch_idx):
        return None
    cur += 1
    after_idx_id = match_keyword_seq(code, cur, "AS", "INDEX_ID")
    if after_idx_id is None or after_idx_id >= n or code[after_idx_id].text != ",":
        return None
    cur = after_idx_id + 1

    if target_kind == "not_exists":
        # SELECT <idx> AS index_id, p.person_id, p.event_id FROM <ev> p LEFT JOIN (
        hdr = ("p", ".", "person_id", ",", "p", ".", "event_id", "from")
        if cur + len(hdr) > n:
            return None
        for off, exp in enumerate(hdr):
            if code[cur + off].text.lower() != exp:
                return None
        cur += len(hdr)
        ev1_read = read_table_ref_at(code, cur, branch_sql)
        if ev1_read is None:
            return None
        ev1_str, cur = ev1_read
        if unquoted_lower_parts(spec, ev1_str) != prev_parts:
            return None
        cur = match_keyword_seq(code, cur, "P", "LEFT", "JOIN")
        if cur is None or cur >= n or code[cur].text != "(":
            return None
        sub_open = cur
    else:
        # SELECT <idx> AS index_id, cc.person_id, cc.event_id FROM (
        hdr = ("cc", ".", "person_id", ",", "cc", ".", "event_id", "from", "(")
        if cur + len(hdr) > n:
            return None
        for off, exp in enumerate(hdr):
            if code[cur + off].text.lower() != exp:
                return None
        sub_open = cur + len(hdr) - 1

    sub_close = match_paren_span(code, sub_open)
    if sub_close is None:
        return None

    # Inside sub_open..sub_close match EXACTLY 2 columns (no extra domain_concept_id):
    # SELECT p.person_id, p.event_id FROM <prev_ref> P JOIN ( <CRITERIA_SQL> ) A ON <ON_CLAUSE>
    inner_hdr = ("select", "p", ".", "person_id", ",", "p", ".", "event_id", "from")
    s_cur = sub_open + 1
    if s_cur + len(inner_hdr) > sub_close:
        return None
    for off, exp in enumerate(inner_hdr):
        if code[s_cur + off].text.lower() != exp:
            return None
    s_cur += len(inner_hdr)
    ev2_read = read_table_ref_at(code, s_cur, branch_sql)
    if ev2_read is None:
        return None
    ev2_str, s_cur = ev2_read
    if unquoted_lower_parts(spec, ev2_str) != prev_parts:
        return None
    s_cur = match_keyword_seq(code, s_cur, "P", "JOIN")
    if s_cur is None or s_cur >= sub_close or code[s_cur].text != "(":
        return None
    crit_open = s_cur
    crit_close = match_paren_span(code, crit_open)
    if crit_close is None or crit_close >= sub_close:
        return None
    on_start_tok = match_keyword_seq(code, crit_close + 1, "A", "ON")
    if on_start_tok is None or on_start_tok >= sub_close:
        return None

    # Ensure <ON_CLAUSE> has no SELECT token before concluding soundness.
    if any(
        tok.kind == "word" and tok.text.upper() == "SELECT" for tok in code[on_start_tok:sub_close]
    ):
        return None

    # Verify outer tail after sub_close matches exact LEFT or INNER occurrence check.
    tail = [tok.text.lower() for tok in code[sub_close + 1 :]]
    if target_kind == "not_exists":
        base_left = [
            "cc",
            "on",
            "p",
            ".",
            "person_id",
            "=",
            "cc",
            ".",
            "person_id",
            "and",
            "p",
            ".",
            "event_id",
            "=",
            "cc",
            ".",
            "event_id",
            "group",
            "by",
            "p",
            ".",
            "person_id",
            ",",
            "p",
            ".",
            "event_id",
            "having",
            "count",
            "(",
            "cc",
            ".",
            "event_id",
            ")",
        ]
        op_tail = tail[len(base_left) :] if tail[: len(base_left)] == base_left else None
        if occ_type == 0 and op_tail != ["=", "0"]:
            return None
        if occ_type == 1 and op_tail != ["<", "=", "0"]:
            return None
    else:
        expected_inner = [
            "cc",
            "group",
            "by",
            "cc",
            ".",
            "person_id",
            ",",
            "cc",
            ".",
            "event_id",
            "having",
            "count",
            "(",
            "cc",
            ".",
            "event_id",
            ")",
            ">",
            "=",
            "1",
        ]
        if tail != expected_inner:
            return None

    criteria_sql = branch_sql[code[crit_open].end : code[crit_close].start].strip()
    on_clause = branch_sql[code[on_start_tok].start : code[sub_close].start].strip()
    return _ParsedBranch(predicate_kind=target_kind, criteria_sql=criteria_sql, on_clause=on_clause)


def _match_demographic_branch(
    branch_sql: str,
    branch_idx: int,
    demo_json: dict[str, object],
    prev_parts: tuple[str, ...],
    spec: DialectSpec,
) -> _ParsedBranch | None:
    """Verify Circe's ``DemographicCriteria`` SQL template before rewriting to ``EXISTS``."""
    del demo_json
    code = code_tokens(branch_sql)
    n = len(code)
    cur = match_keyword_seq(code, 0, "SELECT")
    if cur is None or cur + 4 >= n:
        return None
    if code[cur].kind != "number" or code[cur].text != str(branch_idx):
        return None
    cur += 1
    hdr = ("as", "index_id", ",", "e", ".", "person_id", ",", "e", ".", "event_id", "from")
    if cur + len(hdr) > n:
        return None
    for off, exp in enumerate(hdr):
        if code[cur + off].text.lower() != exp:
            return None
    cur += len(hdr)

    ev_read = read_table_ref_at(code, cur, branch_sql)
    if ev_read is None:
        return None
    ev_ref, cur = ev_read
    if unquoted_lower_parts(spec, ev_ref) != prev_parts:
        return None

    cur = match_keyword_seq(code, cur, "E", "JOIN")
    if cur is None:
        return None
    person_read = read_table_ref_at(code, cur, branch_sql)
    if person_read is None:
        return None
    person_ref, cur = person_read
    if unquoted_lower_parts(spec, person_ref)[-1] != "person":
        return None

    on_toks = ("p", "on", "p", ".", "person_id", "=", "e", ".", "person_id")
    if cur + len(on_toks) > n:
        return None
    for off, exp in enumerate(on_toks):
        if code[cur + off].text.lower() != exp:
            return None
    cur += len(on_toks)

    group_tail = ("group", "by", "e", ".", "person_id", ",", "e", ".", "event_id")
    if n - cur < len(group_tail):
        return None
    grp_idx = n - len(group_tail)
    if tuple(t.text.lower() for t in code[grp_idx:]) != group_tail:
        return None

    if cur == grp_idx:
        where_clause = ""
    else:
        if code[cur].kind != "word" or code[cur].text.upper() != "WHERE":
            return None
        depth = 0
        for tok in code[cur + 1 : grp_idx]:
            if tok.text == "(":
                depth += 1
            elif tok.text == ")":
                depth -= 1
                if depth < 0:
                    return None
        if depth != 0:
            return None
        where_clause = branch_sql[code[cur].end : code[grp_idx].start].strip()

    return _ParsedBranch(
        predicate_kind="demo_exists",
        criteria_sql=person_ref,
        on_clause=where_clause,
    )


def _render_branch_predicate(pb: _ParsedBranch, alias: str) -> str | None:
    """Render one parsed branch into a correlated ``EXISTS`` or ``NOT EXISTS`` predicate."""
    if pb.predicate_kind == "demo_exists":
        if not pb.on_clause:
            return (
                f"EXISTS (\n  SELECT 1 FROM {pb.criteria_sql} P\n"
                f"  WHERE P.PERSON_ID = {alias}.person_id\n)"
            )
        where_rewritten = _rewrite_alias_in_sql(pb.on_clause, "E", alias)
        if where_rewritten is None:
            return None
        return (
            f"EXISTS (\n  SELECT 1 FROM {pb.criteria_sql} P\n"
            f"  WHERE P.PERSON_ID = {alias}.person_id AND ({where_rewritten})\n)"
        )

    on_rewritten = _rewrite_alias_in_sql(pb.on_clause, "P", alias)
    if on_rewritten is None:
        return None
    kw = "NOT EXISTS" if pb.predicate_kind == "not_exists" else "EXISTS"
    return f"{kw} (\n  SELECT 1 FROM (\n{pb.criteria_sql}\n  ) A WHERE {on_rewritten}\n)"


def rewrite_criteria_group_ac(
    ac_sql: str,
    group_json: dict[str, object],
    prev_events_ref: str,
    spec: DialectSpec,
) -> tuple[str, str] | None:
    """Collapse an ``ALL`` group or rewrite eligible branches inside ``GROUP_QUERY_TEMPLATE``.

    Returns ``("collapsed_where", where_clause)`` when the entire ``CriteriaGroup`` reduces
    to correlated predicates over an outer alias ``_oe``, or ``("partial_ac", new_ac_sql)``
    when individual branches inside ``CQ`` are rewritten. Returns ``None`` otherwise.
    """
    if "(" in prev_events_ref or "select" in prev_events_ref.lower():
        return None

    raw_cl = group_json.get("CriteriaList")
    if raw_cl is None:
        raw_cl = group_json.get("criteriaList")
    criteria_list = raw_cl if isinstance(raw_cl, list) else []
    if not all(isinstance(c, dict) for c in criteria_list):
        return None

    raw_dl = group_json.get("DemographicCriteriaList")
    if raw_dl is None:
        raw_dl = group_json.get("demographicCriteriaList")
    demo_list = raw_dl if isinstance(raw_dl, list) else []
    if not all(isinstance(d, dict) for d in demo_list):
        return None

    raw_gl = group_json.get("Groups")
    if raw_gl is None:
        raw_gl = group_json.get("groups")
    subgroups = raw_gl if isinstance(raw_gl, list) else []

    expected_total = len(criteria_list) + len(demo_list) + len(subgroups)
    if expected_total == 0:
        return None

    group_type = str(group_json.get("Type") or group_json.get("type") or "ALL").strip().upper()
    prev_parts = unquoted_lower_parts(spec, prev_events_ref)

    code = code_tokens(ac_sql)
    g_hdr = (
        "select",
        "0",
        "as",
        "index_id",
        ",",
        "person_id",
        ",",
        "event_id",
        "from",
        "(",
    )
    if len(code) < len(g_hdr) + 1:
        return None
    if [t.text.lower() for t in code[: len(g_hdr)]] != list(g_hdr):
        return None
    g_open = len(g_hdr) - 1
    g_close = match_paren_span(code, g_open)
    if g_close is None or match_keyword_seq(code, g_close + 1, "G") != len(code):
        return None

    e_hdr = ("select", "e", ".", "person_id", ",", "e", ".", "event_id", "from")
    e_cur = g_open + 1
    if e_cur + len(e_hdr) > g_close:
        return None
    if [t.text.lower() for t in code[e_cur : e_cur + len(e_hdr)]] != list(e_hdr):
        return None
    e_cur += len(e_hdr)
    ev_read = read_table_ref_at(code, e_cur, ac_sql)
    if ev_read is None:
        return None
    ev_str, e_cur = ev_read
    if unquoted_lower_parts(spec, ev_str) != prev_parts:
        return None

    j_cur = match_keyword_seq(code, e_cur, "E", "INNER", "JOIN")
    if j_cur is None:
        j_cur = match_keyword_seq(code, e_cur, "E", "LEFT", "JOIN")
    if j_cur is None or j_cur >= g_close or code[j_cur].text != "(":
        return None

    cq_open = j_cur
    cq_close = match_paren_span(code, cq_open)
    if cq_close is None or cq_close >= g_close:
        return None

    g_tail = [tok.text.lower() for tok in code[cq_close + 1 : g_close]]
    expected_g_prefix = [
        "cq",
        "on",
        "e",
        ".",
        "person_id",
        "=",
        "cq",
        ".",
        "person_id",
        "and",
        "e",
        ".",
        "event_id",
        "=",
        "cq",
        ".",
        "event_id",
        "group",
        "by",
        "e",
        ".",
        "person_id",
        ",",
        "e",
        ".",
        "event_id",
        "having",
        "count",
        "(",
        "index_id",
        ")",
    ]
    if g_tail[: len(expected_g_prefix)] != expected_g_prefix:
        return None

    cq_span = (code[cq_open].end, code[cq_close].start)
    cq_sql = ac_sql[cq_span[0] : cq_span[1]]
    branches = split_top_level_union_all(cq_sql)
    if branches is None or len(branches) != expected_total:
        return None

    parsed_by_idx: dict[int, _ParsedBranch] = {}
    for idx, cc_item in enumerate(criteria_list):
        parsed_branch = _match_criteria_branch(
            branches[idx],
            idx,
            cc_item,  # type: ignore[arg-type]
            prev_parts,
            spec,
        )
        if parsed_branch is not None:
            parsed_by_idx[idx] = parsed_branch

    demo_offset = len(criteria_list)
    for d_off, demo_item in enumerate(demo_list):
        idx = demo_offset + d_off
        parsed_demo = _match_demographic_branch(
            branches[idx],
            idx,
            demo_item,  # type: ignore[arg-type]
            prev_parts,
            spec,
        )
        if parsed_demo is not None:
            parsed_by_idx[idx] = parsed_demo

    if not parsed_by_idx:
        return None

    can_collapse_all = (
        group_type == "ALL"
        and len(subgroups) == 0
        and len(parsed_by_idx) == len(criteria_list) + len(demo_list)
        and len(branches) == len(parsed_by_idx)
        and g_tail[len(expected_g_prefix) :] == ["=", str(expected_total)]
    )
    if can_collapse_all:
        predicates: list[str] = []
        for idx in range(len(branches)):
            pred = _render_branch_predicate(parsed_by_idx[idx], "_oe")
            if pred is None:
                can_collapse_all = False
                break
            predicates.append(pred)
        if can_collapse_all and predicates:
            return "collapsed_where", "\n  AND ".join(predicates)

    # Partial / non-ALL / mixed CriteriaGroup: rewrite only individually safe branches inside CQ.
    new_branches: list[str] = []
    rewritten_any = False
    for idx, orig_branch in enumerate(branches):
        pb = parsed_by_idx.get(idx)
        if pb is None:
            new_branches.append(orig_branch)
            continue
        alias = f"_ap{idx}"
        pred = _render_branch_predicate(pb, alias)
        if pred is None:
            new_branches.append(orig_branch)
            continue
        new_branches.append(
            f"SELECT {idx} AS index_id, {alias}.person_id, {alias}.event_id\n"
            f"FROM {prev_events_ref} {alias}\n"
            f"WHERE {pred}"
        )
        rewritten_any = True

    if not rewritten_any:
        return None
    new_cq = "\nUNION ALL\n".join(new_branches)
    new_ac_sql = ac_sql[: cq_span[0]] + f"\n{new_cq}\n" + ac_sql[cq_span[1] :]
    return "partial_ac", new_ac_sql


def _extract_rule_ac_span(
    body: str,
    prev_parts: tuple[str, ...],
    spec: DialectSpec,
    *,
    unwrapped_kind: str,
    is_progressive: bool,
) -> tuple[tuple[int, int], str] | None:
    """Locate outer ``<AC>`` span inside progressive or baseline ``Inclusion_r`` SQL."""
    code = code_tokens(body)
    n = len(code)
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
    if from_idx is None or from_idx + 1 >= n:
        return None

    scope_end = n
    if not is_progressive and unwrapped_kind == "ctas":
        if code[from_idx + 1].text != "(":
            return None
        res_open = from_idx + 1
        res_close = match_paren_span(code, res_open)
        if res_close is None or res_close + 1 >= n or code[res_close + 1].text.upper() != "RESULTS":
            return None
        pe_hdr = ("select", "pe", ".", "person_id", ",", "pe", ".", "event_id", "from")
        if res_open + 1 + len(pe_hdr) > res_close:
            return None
        if [t.text.lower() for t in code[res_open + 1 : res_open + 1 + len(pe_hdr)]] != list(
            pe_hdr
        ):
            return None
        outer_ref_start = res_open + 1 + len(pe_hdr)
        scope_end = res_close
    else:
        outer_ref_start = from_idx + 1

    outer_ref_read = read_table_ref_at(code, outer_ref_start, body)
    if outer_ref_read is None:
        return None
    outer_ref, cur = outer_ref_read
    if unquoted_lower_parts(spec, outer_ref) != prev_parts:
        return None
    cur = match_keyword_seq(code, cur, "PE", "JOIN")
    if cur is None or cur >= scope_end or code[cur].text != "(":
        return None
    ac_open = cur
    ac_close = match_paren_span(code, ac_open)
    if ac_close is None or ac_close >= scope_end:
        return None

    ac_tail = [tok.text.lower() for tok in code[ac_close + 1 : scope_end]]
    expected_ac_tail = [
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
    if ac_tail != expected_ac_tail:
        return None

    ac_span = (code[ac_open].end, code[ac_close].start)
    return ac_span, body[ac_span[0] : ac_span[1]]


def _rewrite_rule_statement(
    stmt: str,
    meta: RuleStepMeta,
    rule_obj: dict[str, object],
    spec: DialectSpec,
) -> tuple[str, bool]:
    """Attempt branch anti-/semi-join rewrite and optional ``ALL`` group collapse."""
    unwrapped: UnwrappedStmt | None = unwrap_statement_body(stmt, spec)
    if unwrapped is None:
        return stmt, False

    expr = rule_obj.get("expression") or rule_obj.get("Expression")
    if not isinstance(expr, dict):
        return stmt, False

    prev_parts = unquoted_lower_parts(spec, meta.prev_events_ref)
    matched_ac = _extract_rule_ac_span(
        unwrapped.body,
        prev_parts,
        spec,
        unwrapped_kind=unwrapped.kind,
        is_progressive=meta.is_progressive,
    )
    if matched_ac is None:
        return stmt, False
    ac_span, ac_sql = matched_ac

    result = rewrite_criteria_group_ac(ac_sql, expr, meta.prev_events_ref, spec)
    if result is None:
        return stmt, False
    mode, payload = result

    if mode == "collapsed_where":
        if meta.is_progressive:
            cols = (
                "_oe.event_id, _oe.person_id, _oe.start_date, _oe.end_date, "
                "_oe.op_start_date, _oe.op_end_date, _oe.visit_occurrence_id"
            )
        else:
            cols = f"{meta.orig_rule_idx} AS inclusion_rule_id, _oe.person_id, _oe.event_id"
        collapsed_body = f"SELECT {cols}\nFROM {meta.prev_events_ref} _oe\nWHERE {payload}"
        return rewrap_statement_body(unwrapped, collapsed_body, collapsed=True), True

    new_body = unwrapped.body[: ac_span[0]] + f"\n{payload}\n" + unwrapped.body[ac_span[1] :]
    return rewrap_statement_body(unwrapped, new_body, collapsed=False), True


def apply_anti_join_rewrite(
    statements: Sequence[str],
    rule_meta_map: dict[int, RuleStepMeta],
    definition_json: str | None,
    spec: DialectSpec,
) -> tuple[list[str], bool, str | None]:
    """Rewrite proven ``HAVING COUNT = 0`` / ``>= 1`` and ``DemographicCriteria`` rules.

    Returns ``(new_statements, applied, skip_reason)``.
    """
    parsed = parse_circe_dict(definition_json)
    if parsed is None:
        return list(statements), False, "missing or invalid Circe JSON"
    rules = parsed.get("InclusionRules")
    if rules is None:
        rules = parsed.get("inclusionRules")
    if not isinstance(rules, list) or not rules:
        return list(statements), False, "no InclusionRules in Circe JSON"
    if not rule_meta_map:
        return list(statements), False, "no eligible inclusion rule statements"

    out_stmts = list(statements)
    rewritten_count = 0
    for stmt_idx, meta in rule_meta_map.items():
        if not (0 <= meta.orig_rule_idx < len(rules)) or not (0 <= stmt_idx < len(out_stmts)):
            continue
        rule_obj = rules[meta.orig_rule_idx]
        if not isinstance(rule_obj, dict):
            continue
        new_stmt, changed = _rewrite_rule_statement(out_stmts[stmt_idx], meta, rule_obj, spec)
        if changed:
            out_stmts[stmt_idx] = new_stmt
            rewritten_count += 1

    if rewritten_count == 0:
        return out_stmts, False, "no anti-join/semi-join eligible rules matched"
    return out_stmts, True, None
