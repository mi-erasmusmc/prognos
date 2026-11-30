"""Pure-stdlib OMOP query and execution optimization layer (extractable as ``ohdsi-sqlopt``)."""

from __future__ import annotations

from prognos._sqlopt.circe import execute_plan
from prognos._sqlopt.config import ENV_DISABLE_SQLOPT, OptimizeConfig, resolve_config
from prognos._sqlopt.dialects import (
    dialect_spec,
    normalize_dialect,
    validate_ident,
    validate_schema,
)
from prognos._sqlopt.errors import (
    DialectError,
    PlanError,
    ScratchError,
    SqlOptError,
    VerificationError,
)
from prognos._sqlopt.executor import (
    BulkLoader,
    CallableExecutor,
    DbApiExecutor,
    ScratchTarget,
    SqlExecutor,
)
from prognos._sqlopt.ir import ExecutionPlan, PlanStep, QueryBatch, StepKind
from prognos._sqlopt.pipeline import compile_circe_plan
from prognos._sqlopt.profile import SessionProfile, probe_session_profile
from prognos._sqlopt.report import OptimizationReport, PassOutcome, StepTiming
from prognos._sqlopt.scratch import (
    PG_ADVISORY_LOCK_NS,
    ScratchManager,
    cleanup_orphans,
    make_scratch_name,
    pg_session_guardrails,
)
from prognos._sqlopt.verify import verify_row_equivalence

__all__ = [
    "ENV_DISABLE_SQLOPT",
    "PG_ADVISORY_LOCK_NS",
    "BulkLoader",
    "CallableExecutor",
    "DbApiExecutor",
    "DialectError",
    "ExecutionPlan",
    "OptimizationReport",
    "OptimizeConfig",
    "PassOutcome",
    "PlanError",
    "PlanStep",
    "QueryBatch",
    "ScratchError",
    "ScratchManager",
    "ScratchTarget",
    "SessionProfile",
    "SqlExecutor",
    "SqlOptError",
    "StepKind",
    "StepTiming",
    "VerificationError",
    "cleanup_orphans",
    "compile_circe_plan",
    "dialect_spec",
    "execute_plan",
    "make_scratch_name",
    "normalize_dialect",
    "pg_session_guardrails",
    "probe_session_profile",
    "resolve_config",
    "validate_ident",
    "validate_schema",
    "verify_row_equivalence",
]
