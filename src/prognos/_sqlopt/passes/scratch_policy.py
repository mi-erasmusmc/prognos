"""Scratch storage, UNLOGGED promotion, primary keys, indexes, and VACUUM ANALYZE pass."""

from __future__ import annotations

import re
from collections.abc import Sequence

from prognos._sqlopt.config import OptimizeConfig
from prognos._sqlopt.dialects import DialectSpec
from prognos._sqlopt.ir import PlanStep
from prognos._sqlopt.lexer import (
    classify_statement,
    extract_created_tables,
    rewrite_table_refs,
    tokenize,
)
from prognos._sqlopt.passes._circe_sql import (
    circe_logical_name,
    code_tokens,
    created_logical_target,
    normalize_tokens,
    unquoted_lower_parts,
)
from prognos._sqlopt.profile import SessionProfile
from prognos._sqlopt.scratch import make_pg_comment, make_scratch_name

__all__ = ["apply_circe_scratch_policy"]

_CODESETS_NAMES = frozenset({"codesets"})
_SKIP_ANALYZE_NAMES = frozenset({"final_cohort"})
_NON_CODE_KINDS = frozenset({"space", "line_comment", "block_comment"})


def _has_select_as(sql: str) -> bool:
    code = [tok for tok in tokenize(sql) if tok.kind not in _NON_CODE_KINDS]
    for tok in code[:12]:
        if tok.kind == "word" and tok.text.upper() == "AS":
            return True
        if tok.text == "(":
            return False
    return False


def _stmt_references_logical(
    stmt: str,
    target_logical_lower: str,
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
        if logical == target_logical_lower:
            return True
    return False


def _compute_pe_index_logicals(
    statements: Sequence[str],
    spec: DialectSpec,
    *,
    work_schema: str | None,
    databricks_session_id: str | None,
) -> set[str]:
    """Select scratch tables that benefit from ``(person_id, event_id)`` indexing."""
    created_by_idx: list[tuple[int, str]] = []
    has_rule_or_factor = False
    inc_ev_uses_inclusion_events = False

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
        created_by_idx.append((idx, low))
        if low.startswith(("inclusion_", "active_events_", "fc_base_", "fc_op_")) and not (
            low.startswith(("fc_base_pe_", "fc_op_pe_"))
        ):
            has_rule_or_factor = True
        elif low == "included_events":
            norm = " ".join(normalize_tokens(code_tokens(stmt)))
            if "inclusion_events" in norm:
                inc_ev_uses_inclusion_events = True

    needed: set[str] = {"primary_events"}
    for _, low in created_by_idx:
        if low.startswith(("fc_base_", "fc_op_")):
            needed.add(low)
    if has_rule_or_factor or inc_ev_uses_inclusion_events:
        needed.add("qualified_events")

    later_consumers = [
        (idx, statements[idx])
        for idx, low in created_by_idx
        if low.startswith(("active_events_", "fc_base_", "fc_op_"))
    ]
    for idx, low in created_by_idx:
        if not low.startswith("active_events_"):
            continue
        for c_idx, c_stmt in later_consumers:
            if c_idx > idx and _stmt_references_logical(
                c_stmt, low, spec, databricks_session_id=databricks_session_id
            ):
                needed.add(low)
                break
    return needed


def _replace_create_temp_header(sql: str, new_ref: str, *, unlogged: bool) -> str:
    """Replace leading ``CREATE [OR REPLACE] TEMP[ORARY] TABLE <old>`` with ``new_ref``."""
    tokens = tokenize(sql)
    code_indices = [idx for idx, tok in enumerate(tokens) if tok.kind not in _NON_CODE_KINDS]
    if len(code_indices) < 4:
        return sql

    pos = 0
    if tokens[code_indices[pos]].text.upper() != "CREATE":
        return sql
    pos += 1
    if (
        pos + 1 < len(code_indices)
        and tokens[code_indices[pos]].text.upper() == "OR"
        and tokens[code_indices[pos + 1]].text.upper() == "REPLACE"
    ):
        pos += 2
    if pos >= len(code_indices) or tokens[code_indices[pos]].text.upper() not in (
        "TEMP",
        "TEMPORARY",
    ):
        return sql
    temp_tok = tokens[code_indices[pos]]
    pos += 1
    if pos >= len(code_indices) or tokens[code_indices[pos]].text.upper() != "TABLE":
        return sql
    pos += 1
    if (
        pos + 2 < len(code_indices)
        and tokens[code_indices[pos]].text.upper() == "IF"
        and tokens[code_indices[pos + 1]].text.upper() == "NOT"
        and tokens[code_indices[pos + 2]].text.upper() == "EXISTS"
    ):
        pos += 3
    if pos >= len(code_indices):
        return sql

    # Read potentially dotted target ref tokens cleanly.
    start_name = tokens[code_indices[pos]].start
    end_pos = pos + 1
    while (
        end_pos + 1 < len(code_indices)
        and tokens[code_indices[end_pos]].text == "."
        and tokens[code_indices[end_pos + 1]].kind in ("word", "quoted_ident")
    ):
        end_pos += 2
    end_name = tokens[code_indices[end_pos - 1]].end

    out = sql[: temp_tok.start]
    out += "UNLOGGED" if unlogged else temp_tok.text
    out += sql[temp_tok.end : start_name]
    out += new_ref
    out += sql[end_name:]
    return out


def _maintenance_steps_for(
    logical_name: str,
    phys_name: str,
    table_ref: str,
    spec: DialectSpec,
    profile: SessionProfile,
    config: OptimizeConfig,
    *,
    session_hex: str,
    is_unlogged: bool,
    include_comment: bool = True,
    needs_pe_index: bool = False,
) -> list[PlanStep]:
    steps: list[PlanStep] = []
    lower = logical_name.lower()

    if is_unlogged and include_comment:
        cmt = spec.comment_table_sql(table_ref, make_pg_comment(session_hex))
        if cmt is not None:
            steps.append(PlanStep("comment", cmt, label=f"comment:{lower}", table_ref=table_ref))

    if config.enabled and config.enable_indexes and spec.supports_indexes:
        if lower in _CODESETS_NAMES:
            pk = spec.add_primary_key_sql(table_ref, ("codeset_id", "concept_id"))
            if pk is not None:
                steps.append(
                    PlanStep(
                        "create_index",
                        pk,
                        label=f"pk:{lower}",
                        table_ref=table_ref,
                        best_effort=True,
                    )
                )
        elif needs_pe_index:
            slug = re.sub(r"[^a-z0-9_]+", "_", phys_name.lower())[:45]
            ix = spec.create_index_sql(f"ix_{slug}_pe", table_ref, ("person_id", "event_id"))
            if ix is not None:
                steps.append(
                    PlanStep(
                        "create_index",
                        ix,
                        label=f"ix:{lower}",
                        table_ref=table_ref,
                        best_effort=True,
                    )
                )

    if config.enabled and config.enable_trivial_pipeline_elision and lower in _SKIP_ANALYZE_NAMES:
        return steps

    did_vacuum = False
    if (
        spec.name == "postgresql"
        and spec.supports_vacuum_analyze
        and config.enabled
        and config.enable_vacuum_analyze
        and profile.autocommit
        and is_unlogged
    ):
        vac = spec.vacuum_analyze_sql(table_ref)
        if vac is not None:
            steps.append(
                PlanStep(
                    "vacuum_analyze",
                    vac,
                    label=f"vacuum_analyze:{lower}",
                    table_ref=table_ref,
                    best_effort=True,
                )
            )
            did_vacuum = True

    if not did_vacuum:
        an = spec.analyze_sql(table_ref)
        if an is not None:
            steps.append(PlanStep("analyze", an, label=f"analyze:{lower}", table_ref=table_ref))
    return steps


def apply_circe_scratch_policy(
    statements: Sequence[str],
    spec: DialectSpec,
    profile: SessionProfile,
    config: OptimizeConfig,
    *,
    session_hex: str,
    target_table: str | None = None,
    consolidated_codesets_used: bool = False,
    codesets_phys: str | None = None,
    codesets_ref: str | None = None,
    databricks_session_id: str | None = None,
    allow_unlogged: bool = True,
) -> tuple[list[PlanStep], list[PlanStep], dict[str, str], bool]:
    """Promote PG temp tables to UNLOGGED when enabled and inject PK/indexes/VACUUM ANALYZE.

    Returns ``(steps, cleanup_steps, table_map, uses_unlogged)``.
    """
    use_unlogged = (
        allow_unlogged
        and spec.name == "postgresql"
        and config.enabled
        and config.enable_unlogged
        and profile.can_use_unlogged
        and profile.work_schema is not None
        and not spec.is_temp_schema(profile.work_schema)
    )

    pe_index_logicals = _compute_pe_index_logicals(
        statements,
        spec,
        work_schema=profile.work_schema,
        databricks_session_id=databricks_session_id,
    )

    table_map: dict[str, str] = {}
    phys_map: dict[str, str] = {}
    if consolidated_codesets_used and codesets_phys is not None:
        cs_ref = (
            codesets_ref
            if codesets_ref is not None
            else spec.scratch_table_ref(
                codesets_phys, work_schema=profile.work_schema, unlogged=use_unlogged
            )
        )
        if cs_ref != "Codesets" and (use_unlogged or spec.unquote_ref(cs_ref)[-1] != "Codesets"):
            table_map["Codesets"] = cs_ref
            phys_map["Codesets"] = codesets_phys
        elif use_unlogged:
            table_map["Codesets"] = cs_ref
            phys_map["Codesets"] = codesets_phys

    steps: list[PlanStep] = []
    cleanup_refs: list[tuple[str, str, bool]] = []
    analyzed_logicals: set[str] = set()
    if config.enabled and config.enable_trivial_pipeline_elision:
        analyzed_logicals.update(_SKIP_ANALYZE_NAMES)
    codesets_populated = consolidated_codesets_used

    def _add_cleanup(logical: str, ref: str, *, is_view: bool = False) -> None:
        entry = (logical, ref, is_view)
        if entry not in cleanup_refs:
            cleanup_refs.append(entry)

    def _logical_for_ref(ref_str: str) -> str:
        tname = spec.unquote_ref(ref_str)[-1]
        base = circe_logical_name(tname, spec.name, databricks_session_id=databricks_session_id)
        mapped = next((k for k, v in phys_map.items() if v.lower() == tname.lower()), base)
        return mapped.lower()

    for idx, raw_stmt in enumerate(statements):
        stmt = raw_stmt
        info = classify_statement(stmt)

        # Avoid duplicate ANALYZE if already analyzed or skipped (`final_cohort`).
        if info.kind == "analyze" and info.target_ref is not None:
            if _logical_for_ref(info.target_ref) in analyzed_logicals:
                continue

        # Detect consolidated Codesets CTAS, view, or seed steps created in upstream pass
        if consolidated_codesets_used and info.kind in (
            "create_temp",
            "create_unlogged",
            "create_table",
            "create_temp_view",
        ):
            if info.target_ref is not None:
                raw_name = spec.unquote_ref(info.target_ref)[-1]
                is_cs_view = info.kind == "create_temp_view"
                if codesets_phys is not None and raw_name == codesets_phys:
                    steps.append(
                        PlanStep(
                            "create_scratch",
                            stmt,
                            label="codesets:create",
                            table_ref=info.target_ref,
                            logical_name="Codesets",
                        )
                    )
                    _add_cleanup("Codesets", info.target_ref, is_view=is_cs_view)
                    if is_cs_view:
                        continue
                    if use_unlogged:
                        cmt = spec.comment_table_sql(info.target_ref, make_pg_comment(session_hex))
                        if cmt is not None:
                            steps.append(
                                PlanStep(
                                    "comment",
                                    cmt,
                                    label="comment:codesets",
                                    table_ref=info.target_ref,
                                )
                            )
                    if config.enabled and config.enable_indexes and spec.supports_indexes:
                        pk = spec.add_primary_key_sql(info.target_ref, ("codeset_id", "concept_id"))
                        if pk is not None:
                            steps.append(
                                PlanStep(
                                    "create_index",
                                    pk,
                                    label="pk:codesets",
                                    table_ref=info.target_ref,
                                    best_effort=True,
                                )
                            )
                    if (
                        spec.name == "postgresql"
                        and spec.supports_vacuum_analyze
                        and config.enabled
                        and config.enable_vacuum_analyze
                        and profile.autocommit
                        and use_unlogged
                    ):
                        vac = spec.vacuum_analyze_sql(info.target_ref)
                        if vac is not None:
                            steps.append(
                                PlanStep(
                                    "vacuum_analyze",
                                    vac,
                                    label="vacuum_analyze:codesets",
                                    table_ref=info.target_ref,
                                    best_effort=True,
                                )
                            )
                            analyzed_logicals.add("codesets")
                    else:
                        an = spec.analyze_sql(info.target_ref)
                        if an is not None:
                            steps.append(
                                PlanStep(
                                    "analyze",
                                    an,
                                    label="analyze:codesets",
                                    table_ref=info.target_ref,
                                )
                            )
                            analyzed_logicals.add("codesets")
                    continue
                if (
                    raw_name.startswith(f"pso_{session_hex}_")
                    or raw_name.startswith("_cs_seed")
                    or "_cs_seed" in raw_name
                ):
                    steps.append(
                        PlanStep(
                            "create_scratch",
                            stmt,
                            label=f"codesets_seed:{raw_name}",
                            table_ref=info.target_ref,
                            logical_name=raw_name,
                        )
                    )
                    _add_cleanup(raw_name, info.target_ref, is_view=is_cs_view)
                    continue

        # Rewrite bare temp refs inside this statement using already-allocated table_map
        rewritten = rewrite_table_refs(stmt, table_map) if table_map else stmt

        # Handle session-scoped TEMPORARY VIEWs (Databricks single-consumer intermediates)
        if info.kind == "create_temp_view" and info.target_ref is not None:
            view_ref = info.target_ref
            logical = spec.unquote_ref(view_ref)[-1]
            _add_cleanup(logical, view_ref, is_view=True)
            steps.append(
                PlanStep(
                    "create_scratch",
                    rewritten,
                    label=f"create:{logical}",
                    table_ref=view_ref,
                    logical_name=logical,
                )
            )
            continue

        if use_unlogged and info.kind == "create_temp" and info.target_ref is not None:
            logical = spec.unquote_ref(info.target_ref)[-1]
            phys = make_scratch_name(session_hex, logical, dialect=spec.name, unlogged=True)
            assert profile.work_schema is not None
            new_ref = spec.qualify(profile.work_schema, phys)
            table_map[logical] = new_ref
            phys_map[logical] = phys
            promoted_sql = _replace_create_temp_header(rewritten, new_ref, unlogged=True)
            steps.append(
                PlanStep(
                    "create_scratch",
                    promoted_sql,
                    label=f"create:{logical}",
                    table_ref=new_ref,
                    logical_name=logical,
                )
            )
            _add_cleanup(logical, new_ref)
            cmt = spec.comment_table_sql(new_ref, make_pg_comment(session_hex))
            if cmt is not None:
                steps.append(
                    PlanStep("comment", cmt, label=f"comment:{logical}", table_ref=new_ref)
                )
            if _has_select_as(promoted_sql):
                m_steps = _maintenance_steps_for(
                    logical,
                    phys,
                    new_ref,
                    spec,
                    profile,
                    config,
                    session_hex=session_hex,
                    is_unlogged=True,
                    include_comment=False,
                    needs_pe_index=(logical.lower() in pe_index_logicals),
                )
                steps.extend(m_steps)
                if any(ms.kind in ("vacuum_analyze", "analyze") for ms in m_steps):
                    analyzed_logicals.add(logical.lower())
            continue

        # Handle non-UNLOGGED temp creation (pg_temp / DuckDB / SQL Server / Databricks)
        created = extract_created_tables(
            rewritten,
            dialect=spec.name,
            temp_emulation_schema=profile.work_schema if not spec.has_temporary_tables else None,
            session_id=(
                (databricks_session_id or f"pg{session_hex[:6]}")
                if spec.name == "databricks"
                else None
            ),
            target_table=target_table,
        )
        if created:
            tbl_ref = created[0]
            logical = spec.unquote_ref(tbl_ref)[-1]
            _add_cleanup(logical, tbl_ref)
            steps.append(
                PlanStep(
                    "create_scratch",
                    rewritten,
                    label=f"create:{logical}",
                    table_ref=tbl_ref,
                    logical_name=logical,
                )
            )
            if _has_select_as(rewritten):
                m_steps = _maintenance_steps_for(
                    logical,
                    logical,
                    tbl_ref,
                    spec,
                    profile,
                    config,
                    session_hex=session_hex,
                    is_unlogged=False,
                    include_comment=False,
                    needs_pe_index=(logical.lower() in pe_index_logicals),
                )
                for ms in m_steps:
                    if ms.kind == "create_index":
                        steps.append(ms)
                skip_an = (
                    config.enabled
                    and config.enable_trivial_pipeline_elision
                    and logical.lower() in _SKIP_ANALYZE_NAMES
                )
                if spec.name == "postgresql" and not skip_an:
                    next_is_an = (
                        idx + 1 < len(statements)
                        and classify_statement(statements[idx + 1]).kind == "analyze"
                    )
                    if not next_is_an:
                        an = spec.analyze_sql(tbl_ref)
                        if an is not None:
                            steps.append(
                                PlanStep(
                                    "analyze",
                                    an,
                                    label=f"analyze:{logical}",
                                    table_ref=tbl_ref,
                                )
                            )
                            analyzed_logicals.add(logical.lower())
            continue

        # Regular statement (INSERT, ANALYZE, DELETE, TRUNCATE, DROP, etc.)
        info_rw = classify_statement(rewritten)
        if info_rw.kind in ("insert", "delete") and info_rw.target_ref is not None:
            analyzed_logicals.discard(_logical_for_ref(info_rw.target_ref))
        if info_rw.kind == "analyze" and info_rw.target_ref is not None:
            tname = spec.unquote_ref(info_rw.target_ref)[-1]
            logical = next((k for k, v in phys_map.items() if v == tname), tname)
            low_logical = logical.lower()
            if low_logical in analyzed_logicals:
                continue
            if not codesets_populated and low_logical in _CODESETS_NAMES:
                codesets_populated = True
                if use_unlogged or spec.supports_indexes:
                    m_steps = _maintenance_steps_for(
                        logical,
                        tname,
                        info_rw.target_ref,
                        spec,
                        profile,
                        config,
                        session_hex=session_hex,
                        is_unlogged=use_unlogged,
                        include_comment=False,
                        needs_pe_index=False,
                    )
                    steps.extend(m_steps)
                    analyzed_logicals.add(low_logical)
                    continue
            if (
                use_unlogged
                and spec.supports_vacuum_analyze
                and config.enable_vacuum_analyze
                and profile.autocommit
            ):
                vac = spec.vacuum_analyze_sql(info_rw.target_ref)
                if vac is not None:
                    steps.append(
                        PlanStep(
                            "vacuum_analyze",
                            vac,
                            label=f"vacuum_analyze:{logical}",
                            table_ref=info_rw.target_ref,
                            best_effort=True,
                        )
                    )
                    analyzed_logicals.add(low_logical)
                    continue
            analyzed_logicals.add(low_logical)

        steps.append(PlanStep("execute_sql", rewritten, label=f"stmt:{idx}"))

    cleanup_steps = [
        PlanStep(
            "drop_scratch",
            spec.drop_view_ref_sql(ref) if is_view else spec.drop_table_ref_sql(ref),
            label=f"cleanup:{logical}",
            table_ref=ref,
            logical_name=logical,
            best_effort=True,
        )
        for logical, ref, is_view in reversed(cleanup_refs)
    ]
    return steps, cleanup_steps, table_map, use_unlogged
