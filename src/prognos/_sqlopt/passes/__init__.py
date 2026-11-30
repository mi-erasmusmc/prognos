"""Composable query and execution optimization passes for ``prognos._sqlopt``."""

from __future__ import annotations

from prognos._sqlopt.passes.anti_join import apply_anti_join_rewrite
from prognos._sqlopt.passes.cleanup_fusion import fuse_truncate_drop
from prognos._sqlopt.passes.codesets import (
    ConceptSetItemSpec,
    ConceptSetSpec,
    build_consolidated_codesets_sql,
    parse_circe_concept_sets,
)
from prognos._sqlopt.passes.criteria_factoring import apply_criteria_factoring
from prognos._sqlopt.passes.date_fold import fold_constant_dates
from prognos._sqlopt.passes.primary_events import apply_primary_events_materialization
from prognos._sqlopt.passes.progressive_inclusion import (
    RuleStepMeta,
    apply_progressive_inclusion,
    collect_baseline_rule_meta,
)
from prognos._sqlopt.passes.scratch_policy import apply_circe_scratch_policy
from prognos._sqlopt.passes.trivial_elision import apply_trivial_pipeline_elision

__all__ = [
    "ConceptSetItemSpec",
    "ConceptSetSpec",
    "RuleStepMeta",
    "apply_anti_join_rewrite",
    "apply_circe_scratch_policy",
    "apply_criteria_factoring",
    "apply_primary_events_materialization",
    "apply_progressive_inclusion",
    "apply_trivial_pipeline_elision",
    "build_consolidated_codesets_sql",
    "collect_baseline_rule_meta",
    "fold_constant_dates",
    "fuse_truncate_drop",
    "parse_circe_concept_sets",
]
