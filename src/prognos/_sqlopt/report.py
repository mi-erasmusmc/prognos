"""Structured execution and pass diagnostics for ``prognos._sqlopt``."""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "OptimizationReport",
    "PassOutcome",
    "StepTiming",
]


@dataclass(frozen=True, slots=True)
class PassOutcome:
    """Outcome of evaluating one optimization pass."""

    name: str
    applied: bool
    reason: str = ""


@dataclass(frozen=True, slots=True)
class StepTiming:
    """Execution timing for one SQL step in a compiled plan."""

    label: str
    kind: str
    wall_s: float
    ok: bool = True


@dataclass(frozen=True, slots=True)
class OptimizationReport:
    """Summary of which optimization passes fired, skipped, and how fast steps ran."""

    dialect: str
    enabled: bool
    applied_passes: tuple[str, ...]
    skipped_passes: dict[str, str] = field(default_factory=dict)
    step_timings: tuple[StepTiming, ...] = ()
    total_wall_s: float = 0.0
    storage_mode: str = "temp"

    def to_dict(self) -> dict[str, object]:
        """Serialize this report to a JSON-compatible dictionary."""
        return {
            "dialect": self.dialect,
            "enabled": self.enabled,
            "storage_mode": self.storage_mode,
            "applied_passes": list(self.applied_passes),
            "skipped_passes": dict(self.skipped_passes),
            "step_timings": [
                {
                    "label": st.label,
                    "kind": st.kind,
                    "wall_s": round(st.wall_s, 4),
                    "ok": st.ok,
                }
                for st in self.step_timings
            ],
            "total_wall_s": round(self.total_wall_s, 4),
        }
