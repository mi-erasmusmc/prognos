"""Configuration and environment overrides for ``prognos._sqlopt``."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

__all__ = ["ENV_DISABLE_SQLOPT", "OptimizeConfig", "resolve_config"]

ENV_DISABLE_SQLOPT = "PROGNOS_SQLOPT"
_FALSE_VALUES = frozenset({"0", "false", "off", "no", "disable", "disabled"})
_TRUE_VALUES = frozenset({"1", "true", "on", "yes", "enable", "enabled"})


@dataclass(frozen=True, slots=True)
class OptimizeConfig:
    """Configuration controlling which query and execution optimizations run.

    All fields are plain JSON-serializable values so plans can be compiled offline
    or across a Python/Rust FFI boundary.
    """

    enabled: bool = True
    disabled_passes: frozenset[str] = field(default_factory=frozenset)
    enable_unlogged: bool = True
    enable_indexes: bool = True
    enable_vacuum_analyze: bool = True
    enable_pg_guardrails: bool = True
    pg_disable_incremental_sort: bool = True
    pg_target_work_mem_mb: int = 64
    pg_target_temp_buffers_mb: int = 256
    enable_consolidated_codesets: bool = True
    enable_date_folding: bool = True
    enable_primary_events_materialization: bool = True
    enable_progressive_inclusion: bool = True
    enable_criteria_factoring: bool = True
    enable_anti_join_rewrite: bool = True
    enable_trivial_pipeline_elision: bool = True
    enable_cleanup_fusion: bool = True
    enable_person_scope: bool = True
    enable_databricks_temp_views: bool = True
    enable_duckdb_order_by: bool = True
    orphan_min_age_seconds: int = 60

    def is_pass_enabled(self, pass_name: str) -> bool:
        """Return whether ``pass_name`` is active under this configuration."""
        return self.enabled and pass_name not in self.disabled_passes

    def to_dict(self) -> dict[str, object]:
        """Serialize this configuration to a JSON-compatible dictionary."""
        return {
            "enabled": self.enabled,
            "disabled_passes": sorted(self.disabled_passes),
            "enable_unlogged": self.enable_unlogged,
            "enable_indexes": self.enable_indexes,
            "enable_vacuum_analyze": self.enable_vacuum_analyze,
            "enable_pg_guardrails": self.enable_pg_guardrails,
            "pg_disable_incremental_sort": self.pg_disable_incremental_sort,
            "pg_target_work_mem_mb": self.pg_target_work_mem_mb,
            "pg_target_temp_buffers_mb": self.pg_target_temp_buffers_mb,
            "enable_consolidated_codesets": self.enable_consolidated_codesets,
            "enable_date_folding": self.enable_date_folding,
            "enable_primary_events_materialization": self.enable_primary_events_materialization,
            "enable_progressive_inclusion": self.enable_progressive_inclusion,
            "enable_criteria_factoring": self.enable_criteria_factoring,
            "enable_anti_join_rewrite": self.enable_anti_join_rewrite,
            "enable_trivial_pipeline_elision": self.enable_trivial_pipeline_elision,
            "enable_cleanup_fusion": self.enable_cleanup_fusion,
            "enable_person_scope": self.enable_person_scope,
            "enable_databricks_temp_views": self.enable_databricks_temp_views,
            "enable_duckdb_order_by": self.enable_duckdb_order_by,
            "orphan_min_age_seconds": self.orphan_min_age_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> OptimizeConfig:
        """Reconstruct an `OptimizeConfig` from `to_dict` output."""
        raw_disabled = data.get("disabled_passes", ())
        disabled = (
            frozenset(str(item) for item in raw_disabled)
            if isinstance(raw_disabled, list | tuple | set | frozenset)
            else frozenset()
        )
        return cls(
            enabled=bool(data.get("enabled", True)),
            disabled_passes=disabled,
            enable_unlogged=bool(data.get("enable_unlogged", True)),
            enable_indexes=bool(data.get("enable_indexes", True)),
            enable_vacuum_analyze=bool(data.get("enable_vacuum_analyze", True)),
            enable_pg_guardrails=bool(data.get("enable_pg_guardrails", True)),
            pg_disable_incremental_sort=bool(data.get("pg_disable_incremental_sort", True)),
            pg_target_work_mem_mb=int(str(data.get("pg_target_work_mem_mb", 64))),
            pg_target_temp_buffers_mb=int(str(data.get("pg_target_temp_buffers_mb", 256))),
            enable_consolidated_codesets=bool(data.get("enable_consolidated_codesets", True)),
            enable_date_folding=bool(data.get("enable_date_folding", True)),
            enable_primary_events_materialization=bool(
                data.get("enable_primary_events_materialization", True)
            ),
            enable_progressive_inclusion=bool(data.get("enable_progressive_inclusion", True)),
            enable_criteria_factoring=bool(data.get("enable_criteria_factoring", True)),
            enable_anti_join_rewrite=bool(data.get("enable_anti_join_rewrite", True)),
            enable_trivial_pipeline_elision=bool(data.get("enable_trivial_pipeline_elision", True)),
            enable_cleanup_fusion=bool(data.get("enable_cleanup_fusion", True)),
            enable_person_scope=bool(data.get("enable_person_scope", True)),
            enable_databricks_temp_views=bool(data.get("enable_databricks_temp_views", True)),
            enable_duckdb_order_by=bool(data.get("enable_duckdb_order_by", True)),
            orphan_min_age_seconds=int(str(data.get("orphan_min_age_seconds", 60))),
        )


def _with_enabled(base: OptimizeConfig, *, enabled: bool) -> OptimizeConfig:
    if base.enabled == enabled:
        return base
    return OptimizeConfig(
        enabled=enabled,
        disabled_passes=base.disabled_passes,
        enable_unlogged=base.enable_unlogged,
        enable_indexes=base.enable_indexes,
        enable_vacuum_analyze=base.enable_vacuum_analyze,
        enable_pg_guardrails=base.enable_pg_guardrails,
        pg_disable_incremental_sort=base.pg_disable_incremental_sort,
        pg_target_work_mem_mb=base.pg_target_work_mem_mb,
        pg_target_temp_buffers_mb=base.pg_target_temp_buffers_mb,
        enable_consolidated_codesets=base.enable_consolidated_codesets,
        enable_date_folding=base.enable_date_folding,
        enable_primary_events_materialization=base.enable_primary_events_materialization,
        enable_progressive_inclusion=base.enable_progressive_inclusion,
        enable_criteria_factoring=base.enable_criteria_factoring,
        enable_anti_join_rewrite=base.enable_anti_join_rewrite,
        enable_trivial_pipeline_elision=base.enable_trivial_pipeline_elision,
        enable_cleanup_fusion=base.enable_cleanup_fusion,
        enable_person_scope=base.enable_person_scope,
        enable_databricks_temp_views=base.enable_databricks_temp_views,
        enable_duckdb_order_by=base.enable_duckdb_order_by,
        orphan_min_age_seconds=base.orphan_min_age_seconds,
    )


def resolve_config(optimize: bool = True, config: OptimizeConfig | None = None) -> OptimizeConfig:
    """Resolve effective `OptimizeConfig`, honoring ``PROGNOS_SQLOPT`` env overrides."""
    base = config if config is not None else OptimizeConfig(enabled=bool(optimize))
    if not optimize:
        return _with_enabled(base, enabled=False)
    raw_env = os.environ.get(ENV_DISABLE_SQLOPT, "").strip().lower()
    if raw_env in _FALSE_VALUES:
        return _with_enabled(base, enabled=False)
    if raw_env in _TRUE_VALUES and not base.enabled and config is None:
        return OptimizeConfig(enabled=True)
    return base
