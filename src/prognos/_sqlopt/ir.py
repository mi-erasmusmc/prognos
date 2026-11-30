"""JSON-serializable intermediate representation for ``prognos._sqlopt`` execution plans."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

__all__ = [
    "ExecutionPlan",
    "PlanStep",
    "QueryBatch",
    "StepKind",
]

StepKind = Literal[
    "execute_sql",
    "create_scratch",
    "create_index",
    "analyze",
    "vacuum_analyze",
    "comment",
    "drop_scratch",
]


@dataclass(frozen=True, slots=True)
class PlanStep:
    """One atomic SQL execution step inside an `ExecutionPlan`."""

    kind: StepKind
    sql: str
    label: str = ""
    table_ref: str | None = None
    logical_name: str | None = None
    best_effort: bool = False

    def to_dict(self) -> dict[str, object]:
        """Serialize this step to a JSON-compatible dictionary."""
        return {
            "kind": self.kind,
            "sql": self.sql,
            "label": self.label,
            "table_ref": self.table_ref,
            "logical_name": self.logical_name,
            "best_effort": self.best_effort,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> PlanStep:
        """Reconstruct a `PlanStep` from `to_dict` output."""
        kind = str(data["kind"])
        if kind not in (
            "execute_sql",
            "create_scratch",
            "create_index",
            "analyze",
            "vacuum_analyze",
            "comment",
            "drop_scratch",
        ):
            kind = "execute_sql"
        raw_tref = data.get("table_ref")
        raw_lname = data.get("logical_name")
        return cls(
            kind=kind,  # type: ignore[arg-type]
            sql=str(data["sql"]),
            label=str(data.get("label", "")),
            table_ref=None if raw_tref is None else str(raw_tref),
            logical_name=None if raw_lname is None else str(raw_lname),
            best_effort=bool(data.get("best_effort", False)),
        )


@dataclass(frozen=True, slots=True)
class QueryBatch:
    """Unoptimized input SQL batch plus optional structured OMOP cohort metadata."""

    statements: tuple[str, ...]
    dialect: str
    cdm_schema: str
    vocabulary_schema: str | None = None
    work_schema: str | None = None
    target_table: str | None = None
    circe_json: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize this query batch to a JSON-compatible dictionary."""
        return {
            "statements": list(self.statements),
            "dialect": self.dialect,
            "cdm_schema": self.cdm_schema,
            "vocabulary_schema": self.vocabulary_schema,
            "work_schema": self.work_schema,
            "target_table": self.target_table,
            "circe_json": self.circe_json,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> QueryBatch:
        """Reconstruct a `QueryBatch` from `to_dict` output."""
        raw_stmts = data.get("statements", ())
        stmts = (
            tuple(str(s) for s in raw_stmts)
            if isinstance(raw_stmts, Sequence) and not isinstance(raw_stmts, str)
            else ()
        )
        return cls(
            statements=stmts,
            dialect=str(data["dialect"]),
            cdm_schema=str(data["cdm_schema"]),
            vocabulary_schema=(
                None if data.get("vocabulary_schema") is None else str(data["vocabulary_schema"])
            ),
            work_schema=None if data.get("work_schema") is None else str(data["work_schema"]),
            target_table=None if data.get("target_table") is None else str(data["target_table"]),
            circe_json=None if data.get("circe_json") is None else str(data["circe_json"]),
        )


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    """Compiled, self-contained SQL execution plan with explicit cleanup steps."""

    dialect: str
    steps: tuple[PlanStep, ...]
    cleanup_steps: tuple[PlanStep, ...] = ()
    applied_passes: tuple[str, ...] = ()
    skipped_passes: dict[str, str] = field(default_factory=dict)
    session_tag: str | None = None
    uses_unlogged: bool = False

    def to_dict(self) -> dict[str, object]:
        """Serialize this execution plan to a JSON-compatible dictionary."""
        return {
            "dialect": self.dialect,
            "steps": [step.to_dict() for step in self.steps],
            "cleanup_steps": [step.to_dict() for step in self.cleanup_steps],
            "applied_passes": list(self.applied_passes),
            "skipped_passes": dict(self.skipped_passes),
            "session_tag": self.session_tag,
            "uses_unlogged": self.uses_unlogged,
        }

    def to_json(self) -> str:
        """Encode this plan as JSON text (ready for offline execution or FFI callers)."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ExecutionPlan:
        """Reconstruct an `ExecutionPlan` from `to_dict` output."""
        raw_steps = data.get("steps", ())
        steps = tuple(
            PlanStep.from_dict(item)
            for item in (raw_steps if isinstance(raw_steps, list | tuple) else ())
            if isinstance(item, dict)
        )
        raw_clean = data.get("cleanup_steps", ())
        cleanup = tuple(
            PlanStep.from_dict(item)
            for item in (raw_clean if isinstance(raw_clean, list | tuple) else ())
            if isinstance(item, dict)
        )
        raw_applied = data.get("applied_passes", ())
        applied = (
            tuple(str(p) for p in raw_applied) if isinstance(raw_applied, list | tuple) else ()
        )
        raw_skipped = data.get("skipped_passes", {})
        skipped = (
            {str(k): str(v) for k, v in raw_skipped.items()}
            if isinstance(raw_skipped, dict)
            else {}
        )
        raw_tag = data.get("session_tag")
        return cls(
            dialect=str(data["dialect"]),
            steps=steps,
            cleanup_steps=cleanup,
            applied_passes=applied,
            skipped_passes=skipped,
            session_tag=None if raw_tag is None else str(raw_tag),
            uses_unlogged=bool(data.get("uses_unlogged", False)),
        )

    @classmethod
    def from_json(cls, text: str) -> ExecutionPlan:
        """Decode an `ExecutionPlan` from `to_json` output."""
        return cls.from_dict(json.loads(text))
