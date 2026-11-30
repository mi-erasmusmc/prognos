"""Pass 2E: Elide empty ``Codesets`` and trivial 0-rule / collapsed 1-rule boilerplate."""

from __future__ import annotations

from collections.abc import Sequence

from prognos._sqlopt.dialects import DialectSpec
from prognos._sqlopt.passes._circe_sql import (
    circe_create_scratch_sql,
    circe_logical_name,
    code_tokens,
    created_logical_target,
    match_keyword_seq,
    normalize_tokens,
    parse_circe_dict,
    read_table_ref_at,
    replace_table_ref_tokens,
    statement_cleanup_target,
    statements_touch_stats,
    unquoted_lower_parts,
    unwrap_statement_body,
)

__all__ = ["apply_trivial_pipeline_elision"]


def _maint_or_cleanup_target(
    stmt: str,
    spec: DialectSpec,
    *,
    databricks_session_id: str | None = None,
) -> tuple[str, str] | None:
    cln = statement_cleanup_target(stmt, spec, databricks_session_id=databricks_session_id)
    if cln is not None:
        return cln
    code = code_tokens(stmt)
    if match_keyword_seq(code, 0, "UPDATE", "STATISTICS") == 2 and len(code) > 2:
        read = read_table_ref_at(code, 2, stmt)
        if read is not None:
            raw_name = unquoted_lower_parts(spec, read[0])[-1]
            logical = circe_logical_name(
                raw_name, spec.name, databricks_session_id=databricks_session_id
            ).lower()
            return "analyze", logical
    return None


def _references_logical(
    stmt: str,
    target_logicals: frozenset[str],
    spec: DialectSpec,
    *,
    databricks_session_id: str | None = None,
) -> bool:
    for tok in code_tokens(stmt):
        if tok.kind not in ("word", "quoted_ident"):
            continue
        raw = unquoted_lower_parts(spec, tok.text)[-1]
        logical = circe_logical_name(
            raw, spec.name, databricks_session_id=databricks_session_id
        ).lower()
        if logical in target_logicals:
            return True
    return False


def _cleanup_indices_for(
    statements: Sequence[str],
    allowed_indices: set[int],
    forbidden_logicals: frozenset[str],
    spec: DialectSpec,
    *,
    databricks_session_id: str | None = None,
) -> set[int] | None:
    """Verify every non-create reference outside ``allowed_indices`` is a maintenance/cleanup op."""
    cleanup_indices: set[int] = set()
    for idx, stmt in enumerate(statements):
        if idx in allowed_indices:
            continue
        op = _maint_or_cleanup_target(stmt, spec, databricks_session_id=databricks_session_id)
        if op is not None and op[1].lower() in forbidden_logicals:
            cleanup_indices.add(idx)
            continue
        if _references_logical(
            stmt, forbidden_logicals, spec, databricks_session_id=databricks_session_id
        ):
            return None
    return cleanup_indices


def _limit_type(parsed: dict[str, object], key: str, alt_key: str) -> str | None:
    raw = parsed.get(key)
    if raw is None:
        raw = parsed.get(alt_key)
    if raw is None:
        return "all"
    if not isinstance(raw, dict):
        return None
    val = str(raw.get("Type") or raw.get("type") or "All").strip().lower()
    return val if val in ("first", "last", "all") else None


def _qe_has_ordinal_1(stmt: str) -> bool:
    norm = " ".join(normalize_tokens(code_tokens(stmt)))
    return "where qe . ordinal = 1" in norm


def _is_empty_inclusion_events_ddl(stmt: str) -> bool:
    norm = " ".join(normalize_tokens(code_tokens(stmt)))
    if "inclusion_rule_id" not in norm:
        return False
    if "select cast ( null as bigint ) as inclusion_rule_id" in norm:
        return True
    return "from " not in norm and "as select" not in norm


def _verify_included_events_shape(
    stmt: str,
    expr_limit: str,
    *,
    expect_one_rule_mask: bool,
) -> bool:
    norm = " ".join(normalize_tokens(code_tokens(stmt)))
    if "qualified_events" not in norm or "inclusion_events" not in norm:
        return False
    if "inclusion_rule_mask" not in norm or "power (" not in norm:
        return False
    has_filter = (
        "where ( mg . inclusion_rule_mask = power ( cast ( 2 as bigint ) , 1 ) - 1 )" in norm
    )
    if has_filter is not expect_one_rule_mask:
        return False
    has_ord = "where results . ordinal = 1" in norm
    if expr_limit == "first":
        return has_ord and "order by start_date asc" in norm
    if expr_limit == "last":
        return has_ord and "order by start_date desc" in norm
    return not has_ord


def _has_select_star_referencing(
    stmt: str,
    logical_name: str,
    spec: DialectSpec,
    *,
    databricks_session_id: str | None = None,
) -> bool:
    if not _references_logical(
        stmt, frozenset({logical_name}), spec, databricks_session_id=databricks_session_id
    ):
        return False
    code = code_tokens(stmt)
    for i in range(len(code) - 1):
        if code[i].kind == "word" and code[i].text.upper() == "SELECT" and code[i + 1].text == "*":
            return True
    return False


def _match_collapsed_rule0_where(
    stmt: str,
    qe_parts: tuple[str, ...],
    spec: DialectSpec,
) -> str | None:
    """Verify ``Inclusion_0`` was collapsed to ``FROM <qe> _oe WHERE <pred>``."""
    unwrapped = unwrap_statement_body(stmt, spec)
    if unwrapped is None:
        return None
    body = unwrapped.body
    code = code_tokens(body)
    hdr = (
        "select",
        "0",
        "as",
        "inclusion_rule_id",
        ",",
        "_oe",
        ".",
        "person_id",
        ",",
        "_oe",
        ".",
        "event_id",
        "from",
    )
    if len(code) <= len(hdr) + 3:
        return None
    if [t.text.lower() for t in code[: len(hdr)]] != list(hdr):
        return None
    ref_read = read_table_ref_at(code, len(hdr), body)
    if ref_read is None:
        return None
    ref_str, cur = ref_read
    if unquoted_lower_parts(spec, ref_str) != qe_parts:
        return None
    cur = match_keyword_seq(code, cur, "_OE", "WHERE")
    if cur is None or cur >= len(code):
        return None
    return body[code[cur - 1].end :].strip()


def _verify_identity_inclusion_events(
    stmt: str, inc0_parts: tuple[str, ...], spec: DialectSpec
) -> bool:
    unwrapped = unwrap_statement_body(stmt, spec)
    if unwrapped is None:
        return False
    body = unwrapped.body
    code = code_tokens(body)
    n = len(code)
    outer_prefix = ("select", "inclusion_rule_id", ",", "person_id", ",", "event_id", "from")
    if n < len(outer_prefix) + 1:
        return False
    if [t.text.lower() for t in code[: len(outer_prefix)]] != list(outer_prefix):
        return False
    pos = len(outer_prefix)
    if code[pos].text == "(":
        if pos + 1 + len(outer_prefix) >= n:
            return False
        if [t.text.lower() for t in code[pos + 1 : pos + 1 + len(outer_prefix)]] != list(
            outer_prefix
        ):
            return False
        pos += 1 + len(outer_prefix)
        ref_read = read_table_ref_at(code, pos, body)
        if ref_read is None:
            return False
        ref_str, end_ref = ref_read
        if unquoted_lower_parts(spec, ref_str) != inc0_parts:
            return False
        if end_ref + 1 >= n or code[end_ref].text != ")":
            return False
        return match_keyword_seq(code, end_ref + 1, "I") == n

    ref_read = read_table_ref_at(code, pos, body)
    if ref_read is None:
        return False
    ref_str, end_ref = ref_read
    return unquoted_lower_parts(spec, ref_str) == inc0_parts and end_ref == n


def apply_trivial_pipeline_elision(
    statements: Sequence[str],
    definition_json: str | None,
    spec: DialectSpec,
    *,
    work_schema: str | None = None,
    databricks_session_id: str | None = None,
) -> tuple[list[str], bool, str | None]:
    """Elide empty ``Codesets``, empty ``inclusion_events``, and collapsed 1-rule steps."""
    parsed = parse_circe_dict(definition_json)
    if parsed is None:
        return list(statements), False, "missing or invalid Circe JSON"

    working = list(statements)
    applied_any = False

    # 1. Empty Codesets elision when ConceptSets == [] and unreferenced elsewhere.
    raw_csets = parsed.get("ConceptSets")
    if raw_csets is None:
        raw_csets = parsed.get("conceptSets")
    if isinstance(raw_csets, list) and len(raw_csets) == 0:
        cs_creates: set[int] = set()
        for idx, stmt in enumerate(working):
            target = created_logical_target(
                stmt,
                spec,
                work_schema=work_schema,
                databricks_session_id=databricks_session_id,
            )
            if target is not None and target[1].lower() == "codesets":
                cs_creates.add(idx)
        if cs_creates:
            cs_cleanups = _cleanup_indices_for(
                working,
                cs_creates,
                frozenset({"codesets"}),
                spec,
                databricks_session_id=databricks_session_id,
            )
            if cs_cleanups is not None:
                drop_set = cs_creates | cs_cleanups
                working = [s for i, s in enumerate(working) if i not in drop_set]
                applied_any = True

    if statements_touch_stats(working, spec, databricks_session_id=databricks_session_id):
        if applied_any:
            return working, True, None
        return working, False, "cohort stats enabled or stats tables present"

    # Locate pipeline anchors for 0-rule and 1-rule inclusion simplifications.
    raw_rules = parsed.get("InclusionRules")
    if raw_rules is None:
        raw_rules = parsed.get("inclusionRules")
    rules = raw_rules if isinstance(raw_rules, list) else None
    expr_limit = _limit_type(parsed, "ExpressionLimit", "expressionLimit")
    qual_limit = _limit_type(parsed, "QualifiedLimit", "qualifiedLimit")

    if rules is not None and expr_limit is not None and qual_limit is not None:
        qe_info: tuple[int, str] | None = None
        inc0_info: tuple[int, str] | None = None
        ie_info: tuple[int, str] | None = None
        inc_ev_info: tuple[int, str] | None = None
        other_incl = False

        for idx, stmt in enumerate(working):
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
                qe_info = (idx, ref_str)
            elif low == "inclusion_0":
                inc0_info = (idx, ref_str)
            elif (
                low.startswith(("inclusion_", "active_events_", "fc_"))
                and low != "inclusion_events"
                and not low.startswith(("fc_base_pe_", "fc_op_pe_"))
            ):
                other_incl = True
            elif low == "inclusion_events":
                ie_info = (idx, ref_str)
            elif low == "included_events":
                inc_ev_info = (idx, ref_str)

        # 2. Zero-rule elision (InclusionRules == []).
        if (
            len(rules) == 0
            and not other_incl
            and inc0_info is None
            and qe_info is not None
            and ie_info is not None
            and inc_ev_info is not None
            and qe_info[0] < ie_info[0] < inc_ev_info[0]
            and _is_empty_inclusion_events_ddl(working[ie_info[0]])
            and _verify_included_events_shape(
                working[inc_ev_info[0]], expr_limit, expect_one_rule_mask=False
            )
        ):
            qe_idx, qe_ref = qe_info
            ie_idx, _ = ie_info
            inc_ev_idx, inc_ev_ref = inc_ev_info
            ie_cleanups = _cleanup_indices_for(
                working,
                {ie_idx, inc_ev_idx},
                frozenset({"inclusion_events"}),
                spec,
                databricks_session_id=databricks_session_id,
            )
            if ie_cleanups is not None:
                can_alias_qe = (expr_limit == "all") or (
                    expr_limit in ("first", "last")
                    and expr_limit == qual_limit
                    and _qe_has_ordinal_1(working[qe_idx])
                )
                has_star = any(
                    _has_select_star_referencing(
                        s, "included_events", spec, databricks_session_id=databricks_session_id
                    )
                    for i, s in enumerate(working)
                    if i != inc_ev_idx
                )
                inc_ev_cleanups: set[int] = set()
                for idx, stmt in enumerate(working):
                    if idx == inc_ev_idx:
                        continue
                    op = _maint_or_cleanup_target(
                        stmt, spec, databricks_session_id=databricks_session_id
                    )
                    if op is not None and op[1].lower() == "included_events":
                        inc_ev_cleanups.add(idx)

                if can_alias_qe and not has_star:
                    skip = {ie_idx, inc_ev_idx} | ie_cleanups | inc_ev_cleanups
                    inc_ev_parts = unquoted_lower_parts(spec, inc_ev_ref)
                    working = [
                        replace_table_ref_tokens(s, spec, inc_ev_parts, qe_ref)
                        if i > inc_ev_idx
                        else s
                        for i, s in enumerate(working)
                        if i not in skip
                    ]
                    applied_any = True
                else:
                    order_dir = "DESC" if expr_limit == "last" else "ASC"
                    direct_sel = (
                        "SELECT event_id, person_id, start_date, end_date, "
                        "op_start_date, op_end_date\n"
                        "FROM (\n"
                        "  SELECT event_id, person_id, start_date, end_date, "
                        "op_start_date, op_end_date,\n"
                        "         row_number() OVER (PARTITION BY person_id "
                        f"ORDER BY start_date {order_dir}) AS ordinal\n"
                        f"  FROM {qe_ref}\n"
                        ") Results\n"
                        "WHERE Results.ordinal = 1"
                    )
                    skip = {ie_idx} | ie_cleanups
                    new_working: list[str] = []
                    for i, s in enumerate(working):
                        if i in skip:
                            continue
                        if i == inc_ev_idx:
                            new_working.append(
                                circe_create_scratch_sql(
                                    spec,
                                    "included_events",
                                    direct_sel,
                                    work_schema=work_schema,
                                    databricks_session_id=databricks_session_id,
                                )
                            )
                        else:
                            new_working.append(s)
                    working = new_working
                    applied_any = True

        # 3. Single collapsed inclusion rule folding (len(InclusionRules) == 1).
        elif (
            len(rules) == 1
            and not other_incl
            and qe_info is not None
            and inc0_info is not None
            and ie_info is not None
            and inc_ev_info is not None
            and qe_info[0] < inc0_info[0] < ie_info[0] < inc_ev_info[0]
        ):
            qe_idx, qe_ref = qe_info
            inc0_idx, inc0_ref = inc0_info
            ie_idx, _ = ie_info
            inc_ev_idx, _ = inc_ev_info
            qe_parts = unquoted_lower_parts(spec, qe_ref)
            inc0_parts = unquoted_lower_parts(spec, inc0_ref)
            pred_sql = _match_collapsed_rule0_where(working[inc0_idx], qe_parts, spec)
            if (
                pred_sql is not None
                and _verify_identity_inclusion_events(working[ie_idx], inc0_parts, spec)
                and _verify_included_events_shape(
                    working[inc_ev_info[0]], expr_limit, expect_one_rule_mask=True
                )
            ):
                cln_inc0_ie = _cleanup_indices_for(
                    working,
                    {inc0_idx, ie_idx, inc_ev_idx},
                    frozenset({"inclusion_0", "inclusion_events"}),
                    spec,
                    databricks_session_id=databricks_session_id,
                )
                if cln_inc0_ie is not None:
                    preserve_1row = (expr_limit == "all") or (
                        expr_limit in ("first", "last")
                        and expr_limit == qual_limit
                        and _qe_has_ordinal_1(working[qe_idx])
                    )
                    if preserve_1row:
                        folded_sel = (
                            "SELECT _oe.event_id, _oe.person_id, _oe.start_date, "
                            "_oe.end_date, _oe.op_start_date, _oe.op_end_date\n"
                            f"FROM {qe_ref} _oe\n"
                            f"WHERE {pred_sql}"
                        )
                    else:
                        order_dir = "DESC" if expr_limit == "last" else "ASC"
                        folded_sel = (
                            "SELECT event_id, person_id, start_date, end_date, "
                            "op_start_date, op_end_date\n"
                            "FROM (\n"
                            "  SELECT _oe.event_id, _oe.person_id, _oe.start_date, "
                            "_oe.end_date, _oe.op_start_date, _oe.op_end_date,\n"
                            "         row_number() OVER (PARTITION BY _oe.person_id "
                            f"ORDER BY _oe.start_date {order_dir}) AS ordinal\n"
                            f"  FROM {qe_ref} _oe\n"
                            f"  WHERE {pred_sql}\n"
                            ") Results\n"
                            "WHERE Results.ordinal = 1"
                        )
                    skip = {inc0_idx, ie_idx} | cln_inc0_ie
                    new_working = []
                    for i, s in enumerate(working):
                        if i in skip:
                            continue
                        if i == inc_ev_idx:
                            new_working.append(
                                circe_create_scratch_sql(
                                    spec,
                                    "included_events",
                                    folded_sel,
                                    work_schema=work_schema,
                                    databricks_session_id=databricks_session_id,
                                )
                            )
                        else:
                            new_working.append(s)
                    working = new_working
                    applied_any = True

    if not applied_any:
        return (
            working,
            False,
            "no trivial empty Codesets, 0-rule, or collapsed 1-rule pipeline found",
        )
    return working, True, None
