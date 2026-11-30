"""Circe execution bridge for ``prognos._sqlopt`` (zero runtime ``circe`` import)."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable

from prognos._sqlopt.config import OptimizeConfig, resolve_config
from prognos._sqlopt.dialects import dialect_spec
from prognos._sqlopt.executor import SqlExecutor
from prognos._sqlopt.ir import ExecutionPlan
from prognos._sqlopt.profile import SessionProfile, probe_session_profile
from prognos._sqlopt.report import OptimizationReport, StepTiming
from prognos._sqlopt.scratch import (
    acquire_pg_session_lock,
    cleanup_orphans,
    pg_session_guardrails,
    release_pg_session_lock,
    session_lock_key,
)

__all__ = ["execute_plan"]

logger = logging.getLogger("prognos.sqlopt")


def execute_plan(
    executor: SqlExecutor,
    plan: ExecutionPlan,
    *,
    profile: SessionProfile | None = None,
    config: OptimizeConfig | None = None,
    on_step: Callable[[int, int, str, str, float | None], None] | None = None,
) -> OptimizationReport:
    """Execute a compiled `ExecutionPlan` with PG guardrails and guaranteed cleanup.

    Tracks created tables dynamically so failure cleanup drops only tables that actually
    succeeded (preserving any permanent table of the same name if ``CREATE TEMP`` failed).
    ``on_step``, when supplied, is called with ``(step_index, total_steps, label, phase,
    wall_s)`` before (``phase="start"``) and after (``phase="done"``) each step.
    """
    cfg = config or resolve_config(True)
    spec = dialect_spec(executor.dialect)
    prof = profile or probe_session_profile(executor, work_schema=None, config=cfg)
    session_hex = (plan.session_tag or uuid.uuid4().hex)[:8]
    lock_key = session_lock_key(session_hex)
    lock_held = False
    created_refs: list[str] = []
    timings: list[StepTiming] = []
    t_total0 = time.perf_counter()

    if plan.uses_unlogged and prof.probed and prof.work_schema is not None:
        cleanup_orphans(
            executor,
            prof.work_schema,
            min_age_seconds=cfg.orphan_min_age_seconds,
        )
        lock_held = acquire_pg_session_lock(executor, lock_key)

    failed = False
    total_steps = len(plan.steps)
    try:
        with pg_session_guardrails(executor, prof, cfg):
            for step_idx, step in enumerate(plan.steps):
                if on_step is not None:
                    on_step(step_idx, total_steps, step.label, "start", None)
                t0 = time.perf_counter()
                try:
                    executor.execute(step.sql)
                    ok = True
                except Exception:
                    if step.best_effort:
                        ok = False
                        dt = time.perf_counter() - t0
                        timings.append(StepTiming(step.label, step.kind, dt, ok=False))
                        if on_step is not None:
                            on_step(step_idx, total_steps, step.label, "done", dt)
                        continue
                    failed = True
                    raise
                dt = time.perf_counter() - t0
                timings.append(StepTiming(step.label, step.kind, dt, ok=ok))
                if on_step is not None:
                    on_step(step_idx, total_steps, step.label, "done", dt)
                if step.kind == "create_scratch" and step.table_ref is not None:
                    if step.table_ref not in created_refs:
                        created_refs.append(step.table_ref)
                elif step.kind == "execute_sql" and step.table_ref is not None:
                    if step.table_ref not in created_refs:
                        created_refs.append(step.table_ref)
    finally:
        try:
            if failed:
                cleanup_map = {
                    step.table_ref: step.sql
                    for step in plan.cleanup_steps
                    if step.table_ref is not None
                }
                for ref in reversed(created_refs):
                    drop_sql = cleanup_map.get(ref, spec.drop_table_ref_sql(ref))
                    try:
                        executor.execute(drop_sql)
                    except Exception as err:
                        logger.debug("Ignoring failed cleanup drop for %s: %s", ref, err)
            elif plan.uses_unlogged:
                # Best-effort sweep of any UNLOGGED table not already dropped by the plan.
                for step in plan.cleanup_steps:
                    if step.table_ref is not None and step.table_ref in created_refs:
                        try:
                            executor.execute(step.sql)
                        except Exception as err:
                            logger.debug("Ignoring post-run UNLOGGED cleanup error: %s", err)
        finally:
            if lock_held:
                release_pg_session_lock(executor, lock_key)

    total_s = time.perf_counter() - t_total0
    mode = (
        "unlogged"
        if plan.uses_unlogged
        else ("temp" if spec.has_temporary_tables else "work_schema")
    )
    report = OptimizationReport(
        dialect=spec.name,
        enabled=cfg.enabled,
        applied_passes=plan.applied_passes,
        skipped_passes=dict(plan.skipped_passes),
        step_timings=tuple(timings),
        total_wall_s=total_s,
        storage_mode=mode,
    )
    logger.debug(
        "sqlopt (%s, mode=%s): %.2fs across %d steps; passes=%s",
        spec.name,
        mode,
        total_s,
        len(plan.steps),
        list(plan.applied_passes),
    )
    logger.debug("sqlopt report: %s", report.to_dict())
    return report
