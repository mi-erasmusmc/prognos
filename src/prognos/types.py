"""Type aliases, secondary artifacts, and large-scale runtime helpers.

Primary specifications, pipeline functions, estimators, and result objects live directly
on `prognos`. This module gathers typing aliases (`CiMethod`, `MetricName`, `PlotKind`),
structured row types (`AttritionStep`, `MetricValue`, `PopulationSummary`), and
advanced benchmark/HPC runtime types (`PreparedSplit`, `PreparedTestSet`,
`LearningCurvePartitions`, `StudyLedger`, `LedgerStorage`, `Execution`).
"""

from __future__ import annotations

from prognos._analysis import Execution, LedgerStorage
from prognos._coefficients import CoefficientKey
from prognos._data import AttritionStep, PopulationSummary
from prognos._database import Connection, DialectName
from prognos._diagnostics import Check
from prognos._evaluation import (
    CiMethod,
    EvaluationDetail,
    MetricName,
    MetricValue,
    PlotKind,
    Subgroup,
)
from prognos._export import export_population_summaries
from prognos._ledger import StudyLedger
from prognos._model import DevelopmentSummary, Label
from prognos._persistence import Adjustment
from prognos._prepared import PreparedSplit, PreparedTestSet
from prognos._problem import Anchor, FollowUpRule, PriorOutcomeRule
from prognos._split import LearningCurvePartitions
from prognos._tuning import Search
from prognos.extend import OutcomeType
from prognos.models import Penalty

__all__ = [
    "Adjustment",
    "Anchor",
    "AttritionStep",
    "Check",
    "CiMethod",
    "CoefficientKey",
    "Connection",
    "DevelopmentSummary",
    "DialectName",
    "EvaluationDetail",
    "Execution",
    "FollowUpRule",
    "Label",
    "LearningCurvePartitions",
    "LedgerStorage",
    "MetricName",
    "MetricValue",
    "OutcomeType",
    "Penalty",
    "PlotKind",
    "PopulationSummary",
    "PreparedSplit",
    "PreparedTestSet",
    "PriorOutcomeRule",
    "Search",
    "StudyLedger",
    "Subgroup",
    "export_population_summaries",
]
