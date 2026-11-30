"""Developing models: one analysis, or a study of many."""

from __future__ import annotations

from prognos._analysis.development import Analysis, DevelopmentResult, develop
from prognos._analysis.runner import _merged_order as _merged_order
from prognos._analysis.runner import check, collect, run
from prognos._analysis.study import (
    Execution,
    LedgerStorage,
    ModelValidation,
    Study,
    StudyResult,
)
from prognos._analysis.study import (
    _Failure as _Failure,
)
from prognos._analysis.study import (
    _model_identity as _model_identity,
)
from prognos._analysis.study import (
    _study_identity as _study_identity,
)
from prognos._data import extract_with_cohorts as extract_with_cohorts
from prognos._model import fit as fit

__all__ = [
    "Analysis",
    "DevelopmentResult",
    "Execution",
    "LedgerStorage",
    "ModelValidation",
    "Study",
    "StudyResult",
    "check",
    "collect",
    "develop",
    "run",
]
