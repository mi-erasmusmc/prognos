"""Self-contained HTML reports for developments, validations and studies (ADR 0019)."""

from __future__ import annotations

from prognos._report.development import render_report, write_report
from prognos._report.evaluation import (
    render_evaluation_report,
    render_prediction_recalibration_report,
    write_evaluation_report,
    write_prediction_recalibration_report,
)
from prognos._report.html import (
    _LABEL_TEXT as _LABEL_TEXT,
)
from prognos._report.html import (
    _METRIC_TEXT as _METRIC_TEXT,
)
from prognos._report.html import (
    _THRESHOLDS_SHOWN as _THRESHOLDS_SHOWN,
)
from prognos._report.html import (
    TRIPOD_AI,
)
from prognos._report.html import (
    _drawable as _drawable,
)
from prognos._report.study import render_study_report, write_study_report
from prognos._report.validation import render_validation_report, write_validation_report

__all__ = [
    "TRIPOD_AI",
    "render_evaluation_report",
    "render_prediction_recalibration_report",
    "render_report",
    "render_study_report",
    "render_validation_report",
    "write_evaluation_report",
    "write_prediction_recalibration_report",
    "write_report",
    "write_study_report",
    "write_validation_report",
]
