"""Pure JSON-in / JSON-out planning pipeline for ``prognos._sqlopt``."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from prognos._sqlopt.config import OptimizeConfig
from prognos._sqlopt.dialects import dialect_spec
from prognos._sqlopt.errors import PlanError
from prognos._sqlopt.ir import ExecutionPlan, PlanStep
from prognos._sqlopt.lexer import (
    classify_statement,
    extract_created_tables,
    rewrite_table_refs,
)
from prognos._sqlopt.passes._circe_sql import parse_circe_dict
from prognos._sqlopt.passes.anti_join import apply_anti_join_rewrite
from prognos._sqlopt.passes.cleanup_fusion import fuse_truncate_drop
from prognos._sqlopt.passes.codesets import (
    build_consolidated_codesets_sql,
    parse_circe_concept_sets,
)
from prognos._sqlopt.passes.criteria_factoring import apply_criteria_factoring
from prognos._sqlopt.passes.databricks_views import apply_databricks_temp_views
from prognos._sqlopt.passes.date_fold import fold_constant_dates
from prognos._sqlopt.passes.person_scope import apply_person_scope
from prognos._sqlopt.passes.primary_events import apply_primary_events_materialization
from prognos._sqlopt.passes.progressive_inclusion import (
    RuleStepMeta,
    apply_progressive_inclusion,
    collect_baseline_rule_meta,
)
from prognos._sqlopt.passes.scratch_policy import apply_circe_scratch_policy
from prognos._sqlopt.passes.trivial_elision import apply_trivial_pipeline_elision
from prognos._sqlopt.profile import SessionProfile
from prognos._sqlopt.scratch import make_scratch_name

__all__ = ["compile_circe_plan"]


def _is_empty_concept_sets_json(definition_json: str | None) -> bool:
    parsed = parse_circe_dict(definition_json)
    if parsed is None:
        return False
    raw = parsed.get("ConceptSets")
    if raw is None:
        raw = parsed.get("conceptSets")
    return isinstance(raw, list) and len(raw) == 0


def _group_non_empty(group: object) -> bool:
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


def _is_trivial_circe_cohort(definition_json: str | None) -> bool:
    """Return ``True`` for empty ConceptSets/AdditionalCriteria with at most one rule."""
    parsed = parse_circe_dict(definition_json)
    if parsed is None:
        return False
    raw_cs = parsed.get("ConceptSets")
    if raw_cs is None:
        raw_cs = parsed.get("conceptSets")
    if not isinstance(raw_cs, list) or len(raw_cs) != 0:
        return False

    add_crit = parsed.get("AdditionalCriteria")
    if add_crit is None:
        add_crit = parsed.get("additionalCriteria")
    if _group_non_empty(add_crit):
        return False

    pc = parsed.get("PrimaryCriteria")
    if pc is None:
        pc = parsed.get("primaryCriteria")
    if isinstance(pc, dict):
        pc_list = pc.get("CriteriaList") or pc.get("criteriaList") or ()
        if isinstance(pc_list, list):
            for item in pc_list:
                if not isinstance(item, dict):
                    continue
                for val in item.values():
                    if isinstance(val, dict) and _group_non_empty(
                        val.get("CorrelatedCriteria") or val.get("correlatedCriteria")
                    ):
                        return False

    rules = parsed.get("InclusionRules")
    if rules is None:
        rules = parsed.get("inclusionRules")
    if rules is not None and (not isinstance(rules, list) or len(rules) > 1):
        return False
    return True


def _split_circe_codeset_preamble(
    statements: Sequence[str], spec_name: str, target_table: str | None
) -> tuple[int, int] | None:
    """Locate the leading ``Codesets`` setup statements in Circe's output, or ``None``.

    Returns ``(start_idx, end_idx_exclusive)`` covering optional leading
    ``DROP TABLE IF EXISTS Codesets`` (Databricks/Spark), ``CREATE [TEMP] TABLE Codesets``,
    ``INSERT INTO Codesets ...``, and optional ``ANALYZE Codesets``.
    """
    del spec_name, target_table
    if len(statements) < 2:
        return None
    create_idx = 0
    first_info = classify_statement(statements[0])
    if (
        first_info.kind == "drop"
        and first_info.target_ref is not None
        and first_info.target_ref.strip('"`[]').lower().endswith("codesets")
    ):
        create_idx = 1
    if len(statements) < create_idx + 2:
        return None
    s0 = classify_statement(statements[create_idx])
    s1 = classify_statement(statements[create_idx + 1])
    if s0.kind not in ("create_temp", "create_table") or s0.target_ref is None:
        return None
    ref0_clean = s0.target_ref.strip('"`[]').lower()
    if ref0_clean.split(".")[-1] != "codesets" and not ref0_clean.endswith("codesets"):
        return None
    if s1.kind != "insert" or s1.target_ref is None:
        return None
    if not s1.target_ref.strip('"`[]').lower().endswith("codesets"):
        return None

    end_idx = create_idx + 2
    if len(statements) > end_idx:
        s2 = classify_statement(statements[end_idx])
        if (
            s2.kind == "analyze"
            and s2.target_ref is not None
            and s2.target_ref.strip('"`[]').lower().endswith("codesets")
        ):
            end_idx += 1
    return 0, end_idx


def _baseline_plan(
    statements: Sequence[str],
    dialect: str,
    work_schema: str | None,
    session_id: str | None,
    target_table: str | None,
    skipped: dict[str, str],
) -> ExecutionPlan:
    spec = dialect_spec(dialect)
    steps: list[PlanStep] = []
    created_refs: list[str] = []
    for idx, stmt in enumerate(statements):
        refs = extract_created_tables(
            stmt,
            dialect=spec.name,
            temp_emulation_schema=work_schema if not spec.has_temporary_tables else None,
            session_id=session_id,
            target_table=target_table,
        )
        tref = refs[0] if refs else None
        for r in refs:
            if r not in created_refs:
                created_refs.append(r)
        steps.append(
            PlanStep(
                kind="create_scratch" if refs else "execute_sql",
                sql=stmt,
                label=f"raw:{idx}",
                table_ref=tref,
            )
        )
    cleanup = tuple(
        PlanStep(
            kind="drop_scratch",
            sql=spec.drop_table_ref_sql(ref),
            label=f"cleanup:{ref}",
            table_ref=ref,
            best_effort=True,
        )
        for ref in reversed(created_refs)
    )
    return ExecutionPlan(
        dialect=spec.name,
        steps=tuple(steps),
        cleanup_steps=cleanup,
        applied_passes=(),
        skipped_passes=skipped,
    )


def compile_circe_plan(
    statements: Sequence[str],
    *,
    dialect: str,
    cdm_schema: str,
    vocabulary_schema: str | None = None,
    target_schema: str | None = None,
    cohort_table: str = "prognos_cohort",
    definition_json: str | None = None,
    profile: SessionProfile | None = None,
    config: OptimizeConfig | None = None,
    session_hex: str | None = None,
    databricks_session_id: str | None = None,
    person_scope_table: str | None = None,
    person_scope_rows: int | None = None,
) -> ExecutionPlan:
    """Compile a Circe SQL statement batch into an optimized `ExecutionPlan`.

    This function performs zero database I/O and operates strictly on plain data inputs,
    forming the exact planning boundary intended for eventual compilation in Rust.
    """
    spec = dialect_spec(dialect)
    cfg = config or OptimizeConfig()
    prof = profile or SessionProfile(dialect=spec.name, work_schema=target_schema)
    target_ref = spec.qualify(target_schema, cohort_table) if target_schema is not None else None

    if not cfg.enabled:
        return _baseline_plan(
            statements,
            spec.name,
            prof.work_schema,
            databricks_session_id,
            target_ref,
            {"all": "optimization disabled"},
        )

    eff_hex = (session_hex or uuid.uuid4().hex)[:8]
    vocab = vocabulary_schema or cdm_schema
    applied: list[str] = []
    skipped: dict[str, str] = {}
    working = list(statements)

    trivial_cohort = (
        cfg.is_pass_enabled("trivial_pipeline_elision")
        and cfg.enable_trivial_pipeline_elision
        and _is_trivial_circe_cohort(definition_json)
    )
    want_unlogged = (
        spec.name == "postgresql"
        and cfg.is_pass_enabled("unlogged_scratch")
        and cfg.enable_unlogged
        and prof.can_use_unlogged
        and prof.work_schema is not None
        and not spec.is_temp_schema(prof.work_schema)
    )
    use_unlogged = want_unlogged and not trivial_cohort
    if spec.name == "postgresql" and not use_unlogged:
        if trivial_cohort and want_unlogged:
            skipped["unlogged_scratch"] = "trivial cohort (pg_temp faster)"
        else:
            skipped["unlogged_scratch"] = prof.unlogged_skip_reason or "pg_temp fallback"

    # Pass 1: Consolidated Codesets CTAS (preserving invalid_reason asymmetry).
    consolidated_used = False
    codesets_phys: str | None = None
    codesets_ref: str | None = None
    if cfg.is_pass_enabled("consolidated_codesets") and cfg.enable_consolidated_codesets:
        if definition_json is None:
            skipped["consolidated_codesets"] = "no Circe JSON provided"
        else:
            cs_specs = parse_circe_concept_sets(definition_json)
            span = _split_circe_codeset_preamble(working, spec.name, target_ref)
            if cs_specs is None:
                skipped["consolidated_codesets"] = (
                    "no ConceptSets in Circe JSON"
                    if _is_empty_concept_sets_json(definition_json)
                    else "malformed or duplicate ConceptSets in JSON"
                )
            elif span is None:
                skipped["consolidated_codesets"] = "unrecognized Codesets preamble shape"
            else:
                orig_info = classify_statement(working[span[0]])
                if orig_info.kind == "drop" and span[0] + 1 < span[1]:
                    orig_info = classify_statement(working[span[0] + 1])
                eff_cs_schema = prof.work_schema
                if (
                    eff_cs_schema is None
                    and not spec.has_temporary_tables
                    and orig_info.target_ref is not None
                ):
                    orig_parts = spec.unquote_ref(orig_info.target_ref)
                    if len(orig_parts) >= 2:
                        eff_cs_schema = ".".join(orig_parts[:-1])
                if use_unlogged:
                    codesets_phys = make_scratch_name(
                        eff_hex, "codesets", dialect=spec.name, unlogged=True
                    )
                    seed_phys = make_scratch_name(
                        eff_hex, "cs_seed", dialect=spec.name, unlogged=True
                    )
                elif orig_info.target_ref is not None:
                    raw_name = spec.unquote_ref(orig_info.target_ref)[-1]
                    codesets_phys = raw_name.lower() if spec.name == "postgresql" else raw_name
                    seed_phys = f"{codesets_phys[:42]}_seed"
                else:
                    codesets_phys = "codesets" if spec.name == "postgresql" else "Codesets"
                    seed_phys = "cs_seed"

                if spec.name == "sqlserver" and not codesets_phys.startswith("#"):
                    codesets_phys = f"#{codesets_phys}"
                if spec.name == "sqlserver" and not seed_phys.startswith("#"):
                    seed_phys = f"#{seed_phys}"

                if not spec.has_temporary_tables and eff_cs_schema is None:
                    skipped["consolidated_codesets"] = "no work_schema for Databricks Codesets"
                else:
                    new_cs_stmts, new_cs_ref = build_consolidated_codesets_sql(
                        cs_specs,
                        spec,
                        vocab_schema=vocab,
                        codesets_phys=codesets_phys,
                        work_schema=eff_cs_schema,
                        unlogged=use_unlogged,
                        seed_scratch_phys=seed_phys,
                        inline_threshold=2_000 if spec.name == "databricks" else 500,
                    )
                    codesets_ref = new_cs_ref
                    rest_stmts = working[span[1] :]
                    if not use_unlogged and orig_info.target_ref is not None:
                        orig_raw_name = spec.unquote_ref(orig_info.target_ref)[-1]
                        if spec.unquote_ref(new_cs_ref)[-1] != orig_raw_name:
                            rest_stmts = [
                                rewrite_table_refs(s, {orig_raw_name: new_cs_ref})
                                for s in rest_stmts
                            ]
                    working = [*new_cs_stmts, *rest_stmts]
                    consolidated_used = True
                    applied.append("consolidated_codesets")
    else:
        skipped["consolidated_codesets"] = "disabled by config"

    # Pass 2: Token-aware constant date folding & PG zero-day interval folding.
    if cfg.is_pass_enabled("constant_date_fold") and cfg.enable_date_folding:
        if not spec.supports_date_literal or spec.name == "sqlserver":
            skipped["constant_date_fold"] = f"skipped on {spec.name}"
        else:
            total_folds = 0
            folded: list[str] = []
            for s in working:
                new_s, n_f = fold_constant_dates(s, spec.name)
                total_folds += n_f
                folded.append(new_s)
            working = folded
            if total_folds > 0:
                applied.append("constant_date_fold")
            else:
                skipped["constant_date_fold"] = "no foldable date patterns found"
    else:
        skipped["constant_date_fold"] = "disabled by config"

    # Pass 3: Single primary_events materialization & AdditionalCriteria decomposition.
    if (
        cfg.is_pass_enabled("primary_events_materialization")
        and cfg.enable_primary_events_materialization
    ):
        working, pe_applied, pe_skip = apply_primary_events_materialization(
            working,
            definition_json,
            spec,
            work_schema=prof.work_schema,
            databricks_session_id=databricks_session_id,
            decompose_additional_criteria=(
                cfg.is_pass_enabled("anti_join_rewrite") and cfg.enable_anti_join_rewrite
            ),
        )
        if pe_applied:
            applied.append("primary_events_materialization")
        elif pe_skip is not None:
            skipped["primary_events_materialization"] = pe_skip
    else:
        skipped["primary_events_materialization"] = "disabled by config"

    # Pass 4: Progressive inclusion narrowing (active_events_1..N) + cheap-rule ordering.
    rule_meta_map: dict[int, RuleStepMeta] = {}
    if cfg.is_pass_enabled("progressive_inclusion") and cfg.enable_progressive_inclusion:
        working, rule_meta_map, prog_applied, prog_skip = apply_progressive_inclusion(
            working,
            definition_json,
            spec,
            work_schema=prof.work_schema,
            databricks_session_id=databricks_session_id,
        )
        if prog_applied:
            applied.append("progressive_inclusion")
        elif prog_skip is not None:
            skipped["progressive_inclusion"] = prog_skip
    else:
        skipped["progressive_inclusion"] = "disabled by config"

    if not rule_meta_map and definition_json is not None:
        rule_meta_map = collect_baseline_rule_meta(
            working,
            definition_json,
            spec,
            work_schema=prof.work_schema,
            databricks_session_id=databricks_session_id,
        )

    # Pass 5: Builder-level factoring of repeated nested CorrelatedCriteria (Primary & Inclusion).
    if cfg.is_pass_enabled("criteria_factoring") and cfg.enable_criteria_factoring:
        if definition_json is None:
            skipped["criteria_factoring"] = "no Circe JSON provided"
        else:
            working, rule_meta_map, fac_applied, fac_skip = apply_criteria_factoring(
                working,
                rule_meta_map,
                definition_json,
                spec,
                work_schema=prof.work_schema,
                databricks_session_id=databricks_session_id,
            )
            if fac_applied:
                applied.append("criteria_factoring")
            elif fac_skip is not None:
                skipped["criteria_factoring"] = fac_skip
    else:
        skipped["criteria_factoring"] = "disabled by config"

    # Pass 6: Formal-JSON-proven anti-join / semi-join / DemographicCriteria rewrite.
    if cfg.is_pass_enabled("anti_join_rewrite") and cfg.enable_anti_join_rewrite:
        if definition_json is None:
            skipped["anti_join_rewrite"] = "no Circe JSON provided"
        else:
            working, aj_applied, aj_skip = apply_anti_join_rewrite(
                working, rule_meta_map, definition_json, spec
            )
            if aj_applied:
                applied.append("anti_join_rewrite")
            elif aj_skip is not None:
                skipped["anti_join_rewrite"] = aj_skip
    else:
        skipped["anti_join_rewrite"] = "disabled by config"

    # Pass 7: Trivial pipeline elision (empty Codesets, 0-rule included_events, 1-rule fold).
    if cfg.is_pass_enabled("trivial_pipeline_elision") and cfg.enable_trivial_pipeline_elision:
        working, triv_applied, triv_skip = apply_trivial_pipeline_elision(
            working,
            definition_json,
            spec,
            work_schema=prof.work_schema,
            databricks_session_id=databricks_session_id,
        )
        if triv_applied:
            applied.append("trivial_pipeline_elision")
        elif triv_skip is not None:
            skipped["trivial_pipeline_elision"] = triv_skip
    else:
        skipped["trivial_pipeline_elision"] = "disabled by config"

    # Pass 8: Fuse TRUNCATE immediately before DROP (primarily Databricks Delta).
    if cfg.is_pass_enabled("cleanup_fusion") and cfg.enable_cleanup_fusion:
        working, n_elided = fuse_truncate_drop(working, spec.name)
        if n_elided > 0:
            applied.append("cleanup_fusion")
        else:
            skipped["cleanup_fusion"] = "no adjacent TRUNCATE+DROP pairs"
    else:
        skipped["cleanup_fusion"] = "disabled by config"

    # Pass 8.5: Restrict OMOP person-table scans to a caller-supplied distinct person_id table.
    if person_scope_table is not None:
        if cfg.is_pass_enabled("person_scope") and cfg.enable_person_scope:
            working, n_scoped, scope_skip = apply_person_scope(
                working,
                spec,
                cdm_schema=cdm_schema,
                person_scope_table=person_scope_table,
                person_scope_rows=person_scope_rows,
            )
            if n_scoped > 0:
                applied.append("person_scope")
            elif scope_skip is not None:
                skipped["person_scope"] = scope_skip
        else:
            skipped["person_scope"] = "disabled by config"

    # Pass 9: Databricks single-consumer TEMPORARY VIEWs and atomic CREATE OR REPLACE TABLE.
    if spec.name == "databricks":
        if cfg.is_pass_enabled("databricks_temp_views") and cfg.enable_databricks_temp_views:
            working, n_views, n_rep = apply_databricks_temp_views(
                working,
                spec,
                target_table=target_ref,
            )
            if n_views > 0 or n_rep > 0:
                applied.append("databricks_temp_views")
            else:
                skipped["databricks_temp_views"] = "no eligible intermediate Delta CTAS"
        else:
            skipped["databricks_temp_views"] = "disabled by config"

    # Pass 10: Scratch promotion (UNLOGGED / index / PK / VACUUM ANALYZE) + cleanup steps.
    try:
        steps, cleanup_steps, _table_map, actually_unlogged = apply_circe_scratch_policy(
            working,
            spec,
            prof,
            cfg,
            session_hex=eff_hex,
            target_table=target_ref,
            consolidated_codesets_used=consolidated_used,
            codesets_phys=codesets_phys,
            codesets_ref=codesets_ref,
            databricks_session_id=databricks_session_id,
            allow_unlogged=use_unlogged,
        )
    except Exception as error:
        raise PlanError(
            "Failed to apply scratch policy while compiling execution plan.",
            f"Planner error: {error}",
            "Run with optimize=False or PROGNOS_SQLOPT=off if this persists.",
        ) from error

    if actually_unlogged:
        applied.append("unlogged_scratch")
    if any(st.kind == "create_index" for st in steps):
        applied.append("scratch_indexes")
    if any(st.kind == "vacuum_analyze" for st in steps):
        applied.append("vacuum_analyze")
    elif any(st.kind == "analyze" for st in steps):
        applied.append("analyze")

    return ExecutionPlan(
        dialect=spec.name,
        steps=tuple(steps),
        cleanup_steps=tuple(cleanup_steps),
        applied_passes=tuple(applied),
        skipped_passes=skipped,
        session_tag=eff_hex,
        uses_unlogged=actually_unlogged,
    )
