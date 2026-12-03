"""External validation and recalibration."""

from __future__ import annotations

import dataclasses
import hashlib
import html
import logging
import math
import os
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from prognos._codec import spec_hash
from prognos._data import (
    Attrition,
    PredictionData,
    checked_cohort_mapping,
    covariate_cohorts,
    extract_with_cohorts,
)
from prognos._database import CdmDatabase
from prognos._diagnostics import Diagnostics, diagnose_for_outcome, validation_outcomes
from prognos._errors import (
    DataError,
    SpecError,
    expect,
    expect_count,
    expect_path,
    is_int,
    message,
)
from prognos._evaluation import Evaluation, Subgroup, _check_arguments, evaluate
from prognos._export import _suppressed_horizons, safe_count
from prognos._metrics import BinaryKernel, SurvivalKernel, adjusted_risk
from prognos._model import Label, Model, Predictions, _checked_horizons, predict
from prognos._problem import Cohort, Problem, check_survival_follow_up
from prognos._progress import progress_scope, safe_log_count, safe_outcome_count
from prognos._provenance import DataSource, Provenance, capture_provenance, same_source
from prognos._seeds import derive_seed, hash_ids
from prognos.extend import Metric, OutcomeType

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray

__all__ = [
    "PredictionRecalibration",
    "Recalibration",
    "ValidationResult",
    "recalibrate",
    "validate",
]

logger = logging.getLogger("prognos")

_SHIFT = 0.1
"""The standardised mean difference above which a covariate is ``"shifted"``."""
_FEW_OUTCOMES = 100
"""Below this many outcomes ``recalibrate`` warns against ``method="slope"``."""
_SHOWN = 5
"""How many absent or shifted covariates a printed summary names."""


class ValidationResult:
    """The performance of an existing model on new data."""

    __slots__ = (
        "_attrition",
        "_coverage",
        "_data",
        "_diagnostics",
        "_evaluation",
        "_exported_minimum",
        "_extra_metrics",
        "_model",
        "_name",
        "_predictions",
        "_problem",
        "_provenance",
        "_recalibration",
        "_recalibration_withheld",
        "_recalibration_withheld_horizon",
        "_same_source",
        "_source",
        "_subgroups",
    )

    _model: Model
    _problem: Problem
    _evaluation: Evaluation
    _coverage: pa.Table
    _diagnostics: Diagnostics
    _attrition: Attrition
    _source: DataSource | None
    _same_source: bool
    _predictions: Predictions | None
    _data: PredictionData | None
    _recalibration: Recalibration | None
    _name: str | None
    _provenance: Provenance
    _exported_minimum: int | None
    _recalibration_withheld: str | None
    _recalibration_withheld_horizon: int | None
    _extra_metrics: tuple[Metric, ...]
    _subgroups: tuple[Subgroup, ...] | None

    @classmethod
    def _create(
        cls,
        *,
        model: Model,
        problem: Problem,
        evaluation: Evaluation,
        coverage: pa.Table,
        diagnostics: Diagnostics,
        attrition: Attrition,
        source: DataSource | None,
        same_source_as_development: bool,
        predictions: Predictions | None,
        data: PredictionData | None,
        recalibration: Recalibration | None,
        name: str | None,
        provenance: Provenance,
        exported_minimum: int | None = None,
        recalibration_withheld: str | None = None,
        recalibration_withheld_horizon: int | None = None,
        extra_metrics: Sequence[Metric] = (),
        subgroups: Sequence[Subgroup] | None = None,
    ) -> ValidationResult:
        """Build a result from its parts. Used by `validate`, ``run`` and ``collect``.

        ``source`` is the database validated on. ``predictions`` and ``data`` are
        ``None`` on a result read back from an export, which holds no patient-level
        data. ``name`` is a label for reports, or ``None``.

        The last three are set only on a result read back from an export.
        ``exported_minimum`` is the minimum cell count the export was written with: its
        tables are already suppressed at that minimum and cannot be suppressed at a
        larger one, because the counts that would need are not in the export.
        ``recalibration_withheld`` is the method of a recalibration that the export left
        out because the outcome counts or reference-horizon counts were withheld, and
        ``recalibration_withheld_horizon`` records its survival reference horizon (if any)
        so the result can still say why it was withheld and re-export the same files.
        """
        self = object.__new__(cls)
        self._model = model
        self._problem = problem
        self._evaluation = evaluation
        self._coverage = coverage
        self._diagnostics = diagnostics
        self._attrition = attrition
        self._source = source
        self._same_source = bool(same_source_as_development)
        self._predictions = predictions
        self._data = data
        self._recalibration = recalibration
        self._name = name
        self._provenance = provenance
        self._exported_minimum = exported_minimum
        self._recalibration_withheld = recalibration_withheld
        self._recalibration_withheld_horizon = recalibration_withheld_horizon
        self._extra_metrics = tuple(extra_metrics)
        self._subgroups = None if subgroups is None else tuple(subgroups)
        return self

    def _with_recalibration(self, recalibration: Recalibration | None) -> ValidationResult:
        """Return a copy that carries ``recalibration``; this result is unchanged."""
        return ValidationResult._create(
            model=self._model,
            problem=self._problem,
            evaluation=self._evaluation,
            coverage=self._coverage,
            diagnostics=self._diagnostics,
            attrition=self._attrition,
            source=self._source,
            same_source_as_development=self._same_source,
            predictions=self._predictions,
            data=self._data,
            recalibration=recalibration,
            name=self._name,
            provenance=self._provenance,
            exported_minimum=self._exported_minimum,
            recalibration_withheld=self._recalibration_withheld,
            recalibration_withheld_horizon=self._recalibration_withheld_horizon,
            extra_metrics=self._extra_metrics,
            subgroups=self._subgroups,
        )

    @property
    def model(self) -> Model:
        """The model that was validated."""
        return self._model

    @property
    def problem(self) -> Problem:
        """The problem as applied here: the model's, with this site's cohorts.

        From `validate` on a database, the target and outcome are the cohorts
        read here: those given as ``target`` and ``outcome``, otherwise the model's
        own read through ``cohorts``. The rest is the model's problem. In a study
        (`run`), where the validation is made from data extracted for it, the
        problem keeps the study's cohort ids; the ``run.json`` beside a saved result
        records which cohort was read for which. Validated on data that was already
        extracted, it is the data's problem.
        """
        return self._problem

    @property
    def evaluation(self) -> Evaluation:
        """The model's performance on this data."""
        return self._evaluation

    @property
    def coverage(self) -> pa.Table:
        """How each covariate the model uses appears here, against development.

        Columns: ``covariate_id``, ``name``, ``analysis``, ``concept_id``,
        ``importance``, ``development_mean``, ``validation_mean`` and ``status``:
        ``"absent"`` if nobody here has it, ``"shifted"`` if its standardised mean
        difference from development is above 0.1, otherwise ``"present"``.

        An absent binary covariate is zero for everyone. An absent numeric covariate
        whose absence does not mean zero (such as a laboratory value) is imputed with
        the value learned in development. Either way it is listed, not hidden.

        There is one row per covariate the model uses: those with a non-zero
        coefficient or importance (``importance`` is that value, as in
        ``Model.importance``), or every covariate the model takes in when it has no
        such measure (``importance`` is then missing). Rows keep the order of
        ``Model.importance``.

        The means are as in ``PredictionData.covariate_summary``: over everyone for a
        covariate whose absence means zero, over the entries that have it otherwise.
        ``development_mean`` comes from the model's development summary and is missing
        when that summary does not have it (suppressed when the model was saved with a
        minimum cell count, or a model built from coefficients); the status is then
        ``"absent"`` or ``"present"``, since a shift cannot be judged.
        ``validation_mean`` is missing for an absent covariate whose absence does not
        mean zero, and for a covariate that the model's preprocessing derives (such as
        an indicator of a missing value), which is not in the data; such a covariate
        is ``"present"``.

        The standardised mean difference divides the difference of the means by
        ``sqrt((v_dev + v_val) / 2)``: ``v = m (1 - m)`` for a binary covariate, the
        squared standard deviation otherwise (from both covariate summaries; without a
        development standard deviation no shift is judged).

        This table is computed on local data and is not suppressed: a validation mean
        times the number of entries is a count of people.
        """
        return self._coverage

    @property
    def diagnostics(self) -> Diagnostics:
        """The design diagnostics for the problem on this data.

        The checks of `diagnose`, without the one about fitting a model, and with
        ``sample_size.validation_outcomes``: fewer than 100 entries with the outcome
        fails, fewer than 200 warns.
        """
        return self._diagnostics

    @property
    def recalibration(self) -> Recalibration | None:
        """The recalibration, when the study asked for one; otherwise ``None``."""
        return self._recalibration

    @property
    def same_source_as_development(self) -> bool:
        """True if this data comes from the database the model was developed on.

        Also true when the model is recalibrated and the data comes from the database
        it was recalibrated on: its calibration was then fitted on these people. A
        model recalibrated more than once records only the database of its last
        recalibration.

        Such a validation is not external. It is flagged in ``StudyResult.table`` and
        left out of ``StudyResult.compare`` by default.

        Two databases are taken to be the same when both record a CDM source name
        (``cdm_source.cdm_source_name``) and the names are equal, ignoring case and
        surrounding spaces, whatever the connection names, SQL dialects, versions or
        release dates: a copy on another platform, or a later release of the same
        database, holds the same people. Two different databases that both keep a
        generic name from their ETL (such as "Synthea") are taken to be the same too.

        When either has no CDM source name, they are the same when their connection
        names are equal, again ignoring case and surrounding spaces, and are not
        ``"database"``: that is the name ``connect`` gives every database opened
        without a name and without a CDM source name, so it never counts as a match.
        The answer by connection names is uncertain. ``validate`` warns when this
        database or the one the model was developed (or recalibrated) on has no CDM
        source name, and ``check`` when this one has none; give it a name with
        ``connect(name=...)`` or fill ``cdm_source``. A model without a recorded
        development database (one built from coefficients) is never the same, unless
        it was recalibrated on this database.
        """
        return self._same_source

    @property
    def attrition(self) -> Attrition:
        """How the population shrank from the target cohort."""
        return self._attrition

    @property
    def predictions(self) -> Predictions:
        """Patient-level predictions. Never exported.

        Raises:
            DataError: On a result read back from an export, which holds no
                patient-level data.
        """
        if self._predictions is None:
            raise DataError(
                message(
                    "This validation has no predictions.",
                    "It was exported or collected, and exports hold no patient-level data.",
                    "Use the result returned by validate, or run, at the site that ran the "
                    "validation.",
                    self._name or self._provenance.spec_hash[:12],
                )
            )
        return self._predictions

    @property
    def data(self) -> PredictionData:
        """The extracted validation data. Never exported.

        Raises:
            DataError: On a result read back from an export, which holds no
                patient-level data.
        """
        if self._data is None:
            raise DataError(
                message(
                    "This validation has no extracted data.",
                    "It was exported or collected, and exports hold no patient-level data.",
                    "Use the result returned by validate, or run, at the site that ran the "
                    "validation.",
                    self._name or self._provenance.spec_hash[:12],
                )
            )
        return self._data

    @property
    def source(self) -> DataSource | None:
        """The database the model was validated on, or ``None`` if unknown."""
        return self._source

    @property
    def name(self) -> str | None:
        """Optional label for this validation in study tables and reports."""
        return self._name

    @property
    def provenance(self) -> Provenance:
        """What produced this result."""
        return self._provenance

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write the whole validation result, including patient-level data, for local use.

        Args:
            path: The directory to write.

        Returns:
            The path written.
        """
        from prognos._results import save_validation

        target = expect_path(path, function="ValidationResult.save", argument="path")
        save_validation(self, target)
        return target

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> ValidationResult:
        """Load a validation result written by `save`.

        Args:
            path: The directory written by `save`.

        Returns:
            The validation result.

        Raises:
            DataError: If the directory is not a saved validation, or was written by an
                incompatible version.
        """
        from prognos._results import load_validation

        target = expect_path(path, function="ValidationResult.load", argument="path")
        return assembled(load_validation(target))

    def report(self, path: str | os.PathLike[str], *, min_cell_count: int | None = None) -> Path:
        """Write a self-contained HTML report of the validation.

        It includes the recalibration when the result carries one, as the validations of
        a study do. After `recalibrate`, use `Recalibration.report`.

        Args:
            path: The file to write. Missing parent folders are created automatically.
            min_cell_count: Counts below this are suppressed in the report. Defaults to
                the result's exported minimum, or ``5`` for a local result.

        Returns:
            The report file path written.
        """
        from prognos._report import write_validation_report

        target = expect_path(path, function="ValidationResult.report", argument="path")
        effective = (
            (self._exported_minimum if self._exported_minimum is not None else 5)
            if min_cell_count is None
            else min_cell_count
        )
        write_validation_report(self, target, min_cell_count=effective)
        return target

    def to_html(self, *, min_cell_count: int | None = None) -> str:
        """Return the self-contained HTML validation report as a string.

        Args:
            min_cell_count: Counts below this are suppressed in the report. Defaults to
                the result's exported minimum, or ``5`` for a local result.

        Returns:
            The complete HTML document.

        Raises:
            SpecError: If ``min_cell_count`` is negative or not a whole number.
        """
        from prognos._report import render_validation_report

        effective = (
            (self._exported_minimum if self._exported_minimum is not None else 5)
            if min_cell_count is None
            else min_cell_count
        )
        return render_validation_report(self, min_cell_count=effective)

    def export(self, path: str | os.PathLike[str], *, min_cell_count: int | None = None) -> Path:
        """Write suppressed aggregates that are safe to send back to the model's authors.

        Args:
            path: The directory or zip file to write.
            min_cell_count: The smallest count that may be written. Defaults to the
                result's exported minimum, or ``5`` for a local result.

        Returns:
            The path written.
        """
        from prognos._export import export_validation

        target = expect_path(path, function="ValidationResult.export", argument="path")
        effective = (
            (self._exported_minimum if self._exported_minimum is not None else 5)
            if min_cell_count is None
            else min_cell_count
        )
        export_validation(self, target, min_cell_count=effective)
        return target

    def _printed_coverage(self) -> pa.Table:
        """Return the coverage as an export at the printed summary's minimum shows it.

        The minimum is 5, or the smaller minimum of the export a result was read back
        from (as for `_printed_minimum`). A level the export blanks has no status.
        """
        from prognos._export import shareable_validation

        exported = self._exported_minimum
        minimum = 5 if exported is None else min(5, exported)
        return shareable_validation(self, min_cell_count=minimum).coverage

    def _lines(self) -> list[str]:
        where = self._source.name if self._source is not None else "(unknown)"
        what = self._model.problem.name or self._model._family()
        lines = [f"Validation of {what} on {where}"]
        if self._same_source:
            lines.append(
                "The model was developed on this database, so this is not an external validation."
            )
        lines.append(_evaluation_text(self._evaluation))
        lines.append(_coverage_text(self._printed_coverage()))
        if self._recalibration is not None:
            lines.append(self._recalibration._parameters_line())
            if self._recalibration._is_withheld_in_print():
                lines.append("Cross-fitted performance: suppressed")
            else:
                lines.append(_evaluation_text(self._recalibration.evaluation))
        elif self._recalibration_withheld is not None:
            if (
                self._recalibration_withheld_horizon is not None
                and self._evaluation._counts()[1] is not None
            ):
                lines.append(
                    f"Recalibrated (method {self._recalibration_withheld}): withheld by the "
                    f"export (counts at reference horizon day "
                    f"{self._recalibration_withheld_horizon} below the minimum)"
                )
            else:
                lines.append(
                    f"Recalibrated (method {self._recalibration_withheld}): withheld by the "
                    "export, which withheld the outcome counts"
                )
        return lines

    def __str__(self) -> str:
        """Return the main metrics and the covariate coverage as plain text.

        A printed summary is often pasted elsewhere, so it follows the rule of an
        export with a minimum cell count of 5: no count from 1 to 4, and no metric under
        a count it calls suppressed. The coverage is summarized by the number of
        covariates in each status, with the names of a few absent and shifted ones; no
        mean is printed. The statuses are those an export with that minimum shows: a
        covariate whose status it blanks is counted as not shown, and not named. A
        recalibration's parameters are printed only when the outcome counts are: its
        intercept is fitted so that the recalibrated risks add up to the outcome count,
        so it would give a withheld count back. A recalibration that an export withheld
        is said to exist and to have been withheld.
        """
        return "\n".join(self._lines())

    def __repr__(self) -> str:
        # No counts: a repr ends up in logs and pasted tracebacks.
        where = self._source.name if self._source is not None else None
        return (
            f"ValidationResult(source={where!r}, same_source_as_development={self._same_source!r})"
        )

    def _repr_html_(self) -> str:
        where = self._source.name if self._source is not None else "(unknown)"
        what = self._model.problem.name or self._model._family()
        parts = [
            f"<p><strong>Validation of {html.escape(what)} on {html.escape(where)}</strong></p>"
        ]
        if self._same_source:
            parts.append(
                "<p><em>The model was developed on this database, so this is not an external "
                "validation.</em></p>"
            )
        parts.append(_evaluation_html(self._evaluation))
        parts.append(f"<p>{html.escape(_coverage_text(self._printed_coverage()))}</p>")
        if self._recalibration is not None:
            parts.append(f"<p>{html.escape(self._recalibration._parameters_line())}</p>")
            if self._recalibration._is_withheld_in_print():
                parts.append("<p>Cross-fitted performance: suppressed</p>")
            else:
                parts.append(_evaluation_html(self._recalibration.evaluation))
        elif self._recalibration_withheld is not None:
            if (
                self._recalibration_withheld_horizon is not None
                and self._evaluation._counts()[1] is not None
            ):
                note = (
                    f"Recalibrated (method {self._recalibration_withheld}): withheld by the "
                    f"export (counts at reference horizon day "
                    f"{self._recalibration_withheld_horizon} below the minimum)"
                )
            else:
                note = (
                    f"Recalibrated (method {self._recalibration_withheld}): withheld by the "
                    "export, which withheld the outcome counts"
                )
            parts.append(f"<p>{html.escape(note)}</p>")
        return f"<div>{''.join(parts)}</div>"


class Recalibration:
    """A recalibrated model with an honest estimate of its performance.

    Recalibration works on predicted risks, not on the model's internals, so it applies
    to any model: risks are clipped away from 0 and 1, transformed to the logit scale
    (binary models) or the complementary log-log scale (survival models), adjusted, and
    transformed back.
    """

    __slots__ = (
        "_evaluation",
        "_method",
        "_model",
        "_parameters",
        "_provenance",
        "_reference_horizon",
        "_validation",
    )

    _validation: ValidationResult
    _model: Model
    _evaluation: Evaluation
    _method: Literal["intercept", "slope"]
    _parameters: Mapping[str, float]
    _provenance: Provenance
    _reference_horizon: int | None

    @classmethod
    def _create(
        cls,
        *,
        validation: ValidationResult,
        model: Model,
        evaluation: Evaluation,
        method: Literal["intercept", "slope"],
        parameters: Mapping[str, float],
        provenance: Provenance,
        reference_horizon: int | None = None,
    ) -> Recalibration:
        """Build a recalibration from its parts. Used by `recalibrate` and ``collect``."""
        self = object.__new__(cls)
        self._validation = validation
        self._model = model
        self._evaluation = evaluation
        self._method = method
        self._parameters = MappingProxyType({k: float(v) for k, v in parameters.items()})
        self._provenance = provenance
        self._reference_horizon = reference_horizon
        return self

    @property
    def validation(self) -> ValidationResult:
        """The validation the recalibration was fitted on."""
        return self._validation

    @property
    def model(self) -> Model:
        """The recalibrated model.

        It is the original model followed by the adjustment in `parameters`.
        """
        return self._model

    @property
    def evaluation(self) -> Evaluation:
        """Performance of the recalibrated model, estimated by cross-fitting.

        Each person's recalibrated risk comes from an adjustment fitted without them, so
        this is not the apparent performance.

        What may be shared of it leaves out its threshold table and calibration groups:
        ``export``, ``report`` and the printed summary of this evaluation show its
        metrics and smoothed curve only, because beside the validation's tables those
        rows count the people between two known risks. To share the recalibration, use
        `Recalibration.export`. Because the folds pool different
        adjustments, the AUROC here can differ slightly from the original model's.

        The recalibrated model itself (`model`), applied to new data, ranks people
        exactly as the original model does when the slope is positive, so its AUROC is
        the original's.

        People are divided into folds by person, stratified by whether they have the
        outcome, so all entries of one person are in one fold. The confidence intervals
        come from the same bootstrap as any evaluation: people are drawn with
        replacement and keep their cross-fitted risks. It has the subgroups of
        ``evaluate``'s default, the confidence level and the number of bootstrap samples
        of the validation's evaluation, and no extra metrics, and costs what
        ``evaluate`` costs.

        Read the intervals, not only the estimates, for calibration-in-the-large and
        the observed to expected ratio: each fold's intercept is fitted so that the
        other folds' residuals sum to zero, so the estimates are close to 0 and 1
        whatever the data. The intervals show how far the recalibrated model may still
        be off on new people.

        How often they contain the truth was measured in a simulation study: a model off by
        an intercept of -0.5 and a slope of 0.7 on the logit scale, recalibrated with
        ``method="slope"`` and five folds, on 1,000 and on 5,000 people (about 200 and
        1,000 outcomes). At a nominal 95%, the intervals of the calibration slope, the
        observed to expected ratio and the Brier score covered the performance of the
        recalibrated model on new people in 91% to 95% of replicates. Other scenarios,
        ``method="intercept"`` and fewer outcomes were not part of that measurement; with
        fewer outcomes expect less.
        """
        return self._evaluation

    @property
    def method(self) -> Literal["intercept", "slope"]:
        """The method that was used."""
        return self._method

    @property
    def parameters(self) -> Mapping[str, float]:
        """The fitted adjustment: ``"intercept"``, and ``"slope"`` for that method."""
        return self._parameters

    @property
    def provenance(self) -> Provenance:
        """What produced this recalibration."""
        return self._provenance

    @property
    def reference_horizon(self) -> int | None:
        """Days at risk used to anchor a survival recalibration, or ``None`` for binary."""
        return self._reference_horizon

    def _is_withheld_in_print(self) -> bool:
        if _outcomes_hidden(self._validation._evaluation, self._evaluation):
            return True
        if (
            self._reference_horizon is None
            or self._validation._evaluation._exported_minimum is not None
        ):
            return False
        min_cell = _printed_minimum(self._validation._evaluation)
        return self._reference_horizon in _suppressed_horizons(
            self._validation._evaluation, min_cell
        )

    def _parameters_line(self) -> str:
        exported_min = self._validation._exported_minimum
        minimum = exported_min if (exported_min is not None and exported_min > 0) else 5
        if _outcomes_hidden(self._validation._evaluation, self._evaluation):
            shown_min = minimum if self._validation._evaluation._n_outcomes is None else 5
            return (
                f"Recalibrated (method {self._method}): parameters suppressed "
                f"(fewer than {shown_min} with or without the outcome)"
            )
        if self._is_withheld_in_print():
            min_cell = _printed_minimum(self._validation._evaluation)
            return (
                f"Recalibrated (method {self._method}): parameters suppressed "
                f"(counts at day {self._reference_horizon} below {min_cell})"
            )
        fitted = ", ".join(f"{name} {value:.4g}" for name, value in self._parameters.items())
        return f"Recalibrated (method {self._method}): {fitted}"

    def __str__(self) -> str:
        """Return the method, the fitted parameters and the main metrics as plain text.

        The metrics and the parameters follow the rule of
        `ValidationResult.__str__`: the parameters and cross-fitted metrics are
        printed only when the outcome counts and the survival reference horizon are allowed.
        """
        if self._is_withheld_in_print():
            return "\n".join(
                [
                    self._parameters_line(),
                    "Cross-fitted performance: suppressed",
                ]
            )
        return "\n".join(
            [
                self._parameters_line(),
                "Cross-fitted performance:",
                _evaluation_text(self._evaluation),
            ]
        )

    def __repr__(self) -> str:
        return f"Recalibration(method={self._method!r})"

    def _repr_html_(self) -> str:
        parts = [f"<p><strong>{html.escape(self._parameters_line())}</strong></p>"]
        if self._is_withheld_in_print():
            parts.append("<p>Cross-fitted performance: suppressed</p>")
        else:
            parts.append("<p>Cross-fitted performance:</p>")
            parts.append(_evaluation_html(self._evaluation))
        return f"<div>{''.join(parts)}</div>"

    def report(self, path: str | os.PathLike[str], *, min_cell_count: int | None = None) -> Path:
        """Write a self-contained HTML report of the validation with this recalibration.

        The report of `ValidationResult.report`, with the section on the
        recalibration: the method, the fitted numbers and the cross-fitted performance
        beside the original.

        Args:
            path: The file to write. Missing parent folders are created automatically.
            min_cell_count: Counts below this are suppressed in the report. Defaults to
                the validation's exported minimum, or ``5`` for a local result.

        Returns:
            The report file path written.

        Example:
            >>> import prognos as pg
            >>> recalibration = pg.recalibrate(validation)  # doctest: +SKIP
            >>> recalibration.report("validation_site_a.html")  # doctest: +SKIP
        """
        from prognos._report import write_validation_report

        target = expect_path(path, function="Recalibration.report", argument="path")
        exported = self._validation._exported_minimum
        effective = (
            (exported if exported is not None else 5) if min_cell_count is None else min_cell_count
        )
        write_validation_report(
            self._validation._with_recalibration(self), target, min_cell_count=effective
        )
        return target

    def to_html(self, *, min_cell_count: int | None = None) -> str:
        """Return the self-contained HTML validation + recalibration report as a string.

        Args:
            min_cell_count: Counts below this are suppressed in the report. Defaults to
                the validation's exported minimum, or ``5`` for a local result.

        Returns:
            The complete HTML document.

        Raises:
            SpecError: If ``min_cell_count`` is negative or not a whole number.
        """
        from prognos._report import render_validation_report

        exported = self._validation._exported_minimum
        effective = (
            (exported if exported is not None else 5) if min_cell_count is None else min_cell_count
        )
        return render_validation_report(
            self._validation._with_recalibration(self), min_cell_count=effective
        )

    def export(self, path: str | os.PathLike[str], *, min_cell_count: int | None = None) -> Path:
        """Write the validation, the recalibrated performance and the recalibrated model.

        Coverage and attrition are included. Counts below ``min_cell_count`` are
        suppressed, and when the outcome counts are withheld so is the recalibration.
        The result is one validation's export; `prognos.collect` reads
        the zips of whole studies, written by `StudyResult.export`.

        Args:
            path: The directory or zip file to write.
            min_cell_count: The smallest count that may be written. Defaults to the
                validation's exported minimum, or ``5`` for a local result.

        Returns:
            The path written.
        """
        from prognos._export import export_validation

        target = expect_path(path, function="Recalibration.export", argument="path")
        exported = self._validation._exported_minimum
        effective = (
            (exported if exported is not None else 5) if min_cell_count is None else min_cell_count
        )
        export_validation(
            self._validation._with_recalibration(self), target, min_cell_count=effective
        )
        return target


class PredictionRecalibration:
    """Recalibration fitted directly to `Predictions` (without a `Model` or `ValidationResult`).

    Produced by ``pg.recalibrate(predictions, ...)`` for standalone or externally imported
    predictions (for example, from MEDS models or published risk calculators). Carries the
    fitted adjustment parameters (`parameters`), the cross-fitted recalibrated predictions
    (`predictions`), their honest cross-fitted performance (`evaluation`), the original
    performance (`original_evaluation`), and an `apply` method to recalibrate new
    predictions with the fitted adjustment.
    """

    __slots__ = (
        "_evaluation",
        "_method",
        "_original_evaluation",
        "_original_predictions",
        "_parameters",
        "_predictions",
        "_provenance",
        "_reference_horizon",
    )

    _original_predictions: Predictions
    _predictions: Predictions
    _original_evaluation: Evaluation
    _evaluation: Evaluation
    _method: Literal["intercept", "slope"]
    _parameters: Mapping[str, float]
    _provenance: Provenance
    _reference_horizon: int | None

    @classmethod
    def _create(
        cls,
        *,
        original_predictions: Predictions,
        predictions: Predictions,
        original_evaluation: Evaluation,
        evaluation: Evaluation,
        method: Literal["intercept", "slope"],
        parameters: Mapping[str, float],
        provenance: Provenance,
        reference_horizon: int | None = None,
    ) -> PredictionRecalibration:
        self = object.__new__(cls)
        self._original_predictions = original_predictions
        self._predictions = predictions
        self._original_evaluation = original_evaluation
        self._evaluation = evaluation
        self._method = method
        self._parameters = MappingProxyType({k: float(v) for k, v in parameters.items()})
        self._provenance = provenance
        self._reference_horizon = reference_horizon
        return self

    @property
    def predictions(self) -> Predictions:
        """Cross-fitted recalibrated predictions (labelled ``"recalibrated"``)."""
        return self._predictions

    @property
    def original_predictions(self) -> Predictions:
        """The original uncalibrated predictions passed to `recalibrate`."""
        return self._original_predictions

    @property
    def evaluation(self) -> Evaluation:
        """Cross-fitted performance of the recalibrated predictions."""
        return self._evaluation

    @property
    def original_evaluation(self) -> Evaluation:
        """Performance of the original predictions under the same evaluation settings."""
        return self._original_evaluation

    @property
    def method(self) -> Literal["intercept", "slope"]:
        """The recalibration method used (``"intercept"`` or ``"slope"``)."""
        return self._method

    @property
    def parameters(self) -> Mapping[str, float]:
        """The fitted adjustment: ``"intercept"``, and ``"slope"`` for that method."""
        return self._parameters

    @property
    def reference_horizon(self) -> int | None:
        """Days at risk anchoring a survival recalibration, or ``None`` for binary."""
        return self._reference_horizon

    @property
    def provenance(self) -> Provenance:
        """What produced this recalibration."""
        return self._provenance

    def apply(
        self,
        predictions: Predictions,
        *,
        label: Label | None = None,
    ) -> Predictions:
        """Apply the fitted recalibration adjustment to new predictions.

        Args:
            predictions: Predictions with the same ``outcome_type`` (and, for survival
                ``method="slope"``, containing ``reference_horizon`` in their horizons).
            label: Optional label for the returned predictions. Defaults to ``"new"`` if
                the input is labelled ``"new"``, otherwise ``"recalibrated"``.

        Returns:
            New `Predictions` with adjusted risk columns.

        Raises:
            SpecError: If ``predictions`` is not a `Predictions` instance.
            DataError: If ``predictions.outcome_type`` does not match or a required
                survival reference horizon is absent.
        """
        import pyarrow as pa

        expect(
            predictions,
            Predictions,
            function="PredictionRecalibration.apply",
            argument="predictions",
        )
        expected_type = self._original_predictions.outcome_type
        if predictions.outcome_type != expected_type:
            raise DataError(
                message(
                    f"Cannot apply a {expected_type} recalibration to "
                    f"{predictions.outcome_type} predictions.",
                    "Binary recalibration adjusts risks on the logit scale; survival "
                    "recalibration adjusts risks on the complementary log-log scale.",
                    f"Pass {expected_type} predictions.",
                    predictions.outcome_type,
                )
            )
        out_label: Label = (
            label
            if label is not None
            else ("new" if predictions.label == "new" else "recalibrated")
        )
        intercept = float(self._parameters["intercept"])
        slope = float(self._parameters.get("slope", 1.0))
        table = predictions.to_arrow()
        if expected_type == "binary":
            raw = np.asarray(table.column("risk").to_numpy(zero_copy_only=False), dtype=np.float64)
            adj = adjusted_risk(raw, intercept, slope)
            pos = table.schema.get_field_index("risk")
            return Predictions._create(
                table.set_column(pos, "risk", pa.array(adj, pa.float64())),
                outcome_type="binary",
                horizons=predictions.horizons,
                label=out_label,
            )
        horizons = tuple(int(h) for h in predictions.horizons)
        grid = tuple(int(g) for g in predictions._grid)
        ref_risk: NDArray[np.float64] | None = None
        if slope != 1.0:
            ref_h = self._reference_horizon
            if ref_h is None or ref_h not in horizons:
                raise DataError(
                    message(
                        f"Predictions do not include the survival reference horizon day {ref_h}.",
                        "Proportional-hazards slope recalibration rescales around the "
                        "reference horizon it was fitted at.",
                        f"Include horizon {ref_h} in the predictions, or recalibrate with "
                        "method='intercept'.",
                        list(horizons),
                    )
                )
            ref_risk = np.asarray(
                table.column(f"risk_{ref_h}").to_numpy(zero_copy_only=False), dtype=np.float64
            )
        for col_name in [*(f"risk_{h}" for h in horizons), *(f"risk_grid_{g}" for g in grid)]:
            raw = np.asarray(
                table.column(col_name).to_numpy(zero_copy_only=False), dtype=np.float64
            )
            if slope == 1.0:
                adj_col = adjusted_risk(raw, intercept, 1.0, scale="cloglog")
                out_col = np.where(raw <= 0.0, 0.0, adj_col)
            else:
                assert ref_risk is not None
                out_col = adjusted_risk(raw, intercept, slope, scale="cloglog", reference=ref_risk)
            table = table.set_column(
                table.schema.get_field_index(col_name), col_name, pa.array(out_col, pa.float64())
            )
        return Predictions._create(
            table,
            outcome_type="survival",
            horizons=horizons,
            label=out_label,
            grid=grid,
        )

    def _is_withheld_in_print(self) -> bool:
        if _outcomes_hidden(self._original_evaluation, self._evaluation):
            return True
        if self._reference_horizon is None:
            return False
        min_cell = _printed_minimum(self._original_evaluation)
        return self._reference_horizon in _suppressed_horizons(self._original_evaluation, min_cell)

    def _parameters_line(self) -> str:
        if _outcomes_hidden(self._original_evaluation, self._evaluation):
            return (
                f"Recalibrated (method {self._method}): parameters suppressed "
                "(fewer than 5 with or without the outcome)"
            )
        if self._is_withheld_in_print():
            min_cell = _printed_minimum(self._original_evaluation)
            return (
                f"Recalibrated (method {self._method}): parameters suppressed "
                f"(counts at day {self._reference_horizon} below {min_cell})"
            )
        fitted = ", ".join(f"{name} {value:.4g}" for name, value in self._parameters.items())
        return f"Recalibrated (method {self._method}): {fitted}"

    def __str__(self) -> str:
        """Return the method, fitted parameters, and cross-fitted metrics as plain text."""
        if self._is_withheld_in_print():
            return "\n".join(
                [
                    self._parameters_line(),
                    "Cross-fitted performance: suppressed",
                ]
            )
        return "\n".join(
            [
                self._parameters_line(),
                "Cross-fitted performance:",
                _evaluation_text(self._evaluation),
            ]
        )

    def __repr__(self) -> str:
        return f"PredictionRecalibration(method={self._method!r})"

    def _repr_html_(self) -> str:
        parts = [f"<p><strong>{html.escape(self._parameters_line())}</strong></p>"]
        if self._is_withheld_in_print():
            parts.append("<p>Cross-fitted performance: suppressed</p>")
        else:
            parts.append("<p>Cross-fitted performance:</p>")
            parts.append(_evaluation_html(self._evaluation))
        return f"<div>{''.join(parts)}</div>"

    def report(
        self,
        path: str | os.PathLike[str],
        *,
        title: str | None = None,
        min_cell_count: int = 5,
    ) -> Path:
        """Write a self-contained HTML report comparing original and recalibrated predictions.

        Args:
            path: The file to write. Missing parent folders are created automatically.
            title: Optional heading for the report.
            min_cell_count: Counts below this are suppressed in the report.

        Returns:
            The report file path written.
        """
        from prognos._report import write_prediction_recalibration_report

        target = expect_path(path, function="PredictionRecalibration.report", argument="path")
        write_prediction_recalibration_report(
            self, target, title=title, min_cell_count=min_cell_count
        )
        return target

    def to_html(
        self,
        *,
        title: str | None = None,
        min_cell_count: int = 5,
    ) -> str:
        """Return the self-contained HTML recalibration report as a string.

        Args:
            title: Optional heading for the report.
            min_cell_count: Counts below this are suppressed in the report.

        Returns:
            The complete HTML document.
        """
        from prognos._report import render_prediction_recalibration_report

        return render_prediction_recalibration_report(
            self, title=title, min_cell_count=min_cell_count
        )


def validate(
    model: Model,
    source: CdmDatabase | PredictionData,
    *,
    problem: Problem | None = None,
    target: Cohort | None = None,
    outcome: Cohort | None = None,
    cohorts: Mapping[int, Cohort] | None = None,
    horizons: Sequence[int] | None = None,
    extra_metrics: Sequence[Metric] = (),
    subgroups: Sequence[Subgroup] | None = None,
    confidence_level: float = 0.95,
    bootstrap_samples: int | None = None,
    seed: int = 0,
    cache: str | os.PathLike[str] | None = None,
) -> ValidationResult:
    """Validate an existing model on new data, without the development data.

    The model's own problem, covariates and preprocessing are replayed. A site supplies
    only its cohorts, or optionally a full `Problem` with matching
    ``time_at_risk``.

    From a database, the problem defaults to the model's, with its cohorts read where this
    site keeps them (``target``, ``outcome`` and ``cohorts``); everyone in the target
    cohort is extracted (no sample), with the model's covariates, and a covariate made
    from a cohort keeps the id it has in the model whatever ``cohorts`` maps it to.
    `ValidationResult.problem` shows the problem and cohorts that were read. Every
    row is then predicted (labelled ``"validation"``), evaluated, diagnosed, and its
    covariates compared with the development data (`ValidationResult.coverage`).
    Data that was already extracted must have the model's covariates and time-at-risk;
    its own problem is the one applied.

    Args:
        model: The model to validate.
        source: A database to extract from, or data that was already extracted.
        problem: Optional full `Problem` to apply on a database instead of
            ``target`` and ``outcome``. Its ``time_at_risk`` must match the model's.
            If its non-cohort eligibility rules differ from ``model.problem``, a warning
            is emitted and those rules are used for extraction. Mutually exclusive with
            ``target`` and ``outcome``.
        target: The target cohort here: a cohort of this database, never read
            through ``cohorts``. Defaults to the model's own target, read through
            ``cohorts``.
        outcome: The outcome cohort here: a cohort of this database, never read
            through ``cohorts``. Defaults to the model's own outcome, read through
            ``cohorts``.
        cohorts: Where the model's cohorts are in this database: for each cohort of
            the model, keyed by its id in the model, the cohort to read here. It
            covers the model's target and outcome and the cohorts it uses as
            covariates. A key must be the id of a cohort of the model.
        horizons: For survival models, the horizons at which to evaluate, in days at
            risk counted from the first day at risk. Defaults to the model's horizons.
        extra_metrics: Metrics of your own to compute alongside the standard ones.
        subgroups: Subgroups to report discrimination and calibration for, or ``None``
            for ``evaluate``'s default (``("sex", "age_group")``).
        confidence_level: Coverage of confidence intervals (for example ``0.95``).
        bootstrap_samples: Number of bootstrap samples, or ``None`` for ``evaluate``'s
            default (``1000``). ``0`` turns intervals off.
        seed: Seed for the bootstrap.
        cache: Directory for cached extractions.

    Returns:
        The validation result, including which of the model's covariates are missing here.

    Raises:
        CohortError: If a cohort is missing or empty.
        DataError: If there are too few outcomes to evaluate: nobody, or everybody
            (for binary models), has the outcome; or if ``problem.time_at_risk`` differs
            from ``model.problem.time_at_risk``.
        SpecError: If ``problem``, ``target``, ``outcome``, ``cohorts`` or ``cache`` is
            given with data that was already extracted (they only choose what to
            extract); if ``problem`` is passed alongside ``target`` or ``outcome``; if a
            survival model is given ``problem`` with ``incomplete_follow_up != "keep"``;
            if a key of ``cohorts`` names no cohort of the model, two cohorts the model
            uses as covariates are read from one cohort here, or ``cohorts`` maps the
            model's target or outcome to another cohort than the one given.

    Example:
        >>> import prognos as pg
        >>> model = pg.Model.load("gi_bleed_model")  # doctest: +SKIP
        >>> validation = pg.validate(  # doctest: +SKIP
        ...     model, cdm, target=pg.Cohort(101), outcome=pg.Cohort(202)
        ... )
    """
    expect(model, Model, function="validate", argument="model")
    expect(source, (CdmDatabase, PredictionData), function="validate", argument="source")
    expect_count(seed, function="validate", argument="seed", minimum=0)
    # Validate horizons and evaluation options before touching any database.
    _checked_horizons(model, horizons)
    eval_subgroups: Sequence[Subgroup] = ("sex", "age_group") if subgroups is None else subgroups
    _check_arguments(
        eval_subgroups,
        extra_metrics,
        confidence_level,
        1000 if bootstrap_samples is None else bootstrap_samples,
    )
    t_val0 = time.perf_counter()
    if isinstance(source, PredictionData):
        given = {
            "problem": problem,
            "target": target,
            "outcome": outcome,
            "cohorts": cohorts,
            "cache": cache,
        }
        wrong = [name for name, value in given.items() if value is not None]
        if wrong:
            raise SpecError(
                message(
                    f"validate got {', '.join(wrong)}, which do not apply to data.",
                    "The data was already extracted, with its own cohorts; these arguments "
                    "only choose what to extract from a database.",
                    "Leave them out, or extract again with the cohorts you want, or pass "
                    "the database instead of the data.",
                    wrong,
                )
            )
        data = source
        if model.outcome_type == "survival":
            check_survival_follow_up(data.problem)
        applied = data.problem
        mapping: dict[int, Cohort] = {}
    else:
        source._require_open()
        resolved, mapping = _site_problem(
            model, problem=problem, target=target, outcome=outcome, cohorts=cohorts
        )
        data = extract_with_cohorts(
            resolved,
            source,
            model.covariates,
            cohorts=mapping,
            max_persons=None,
            seed=seed,
            cache=cache,
            argument="validate(cohorts=...)",
        )
        applied = _applied_problem(resolved, mapping)
    population = data.population
    n = population.num_rows
    n_outcomes = int(np.asarray(population.column("outcome").to_numpy(), dtype=bool).sum())
    if n_outcomes == 0 or (model.outcome_type == "binary" and n_outcomes == n):
        raise DataError(
            message(
                "There are too few outcomes to evaluate the model.",
                "A validation needs entries with and without the outcome.",
                "Check the outcome cohort and the time-at-risk at this site.",
                "nobody has the outcome" if n_outcomes == 0 else "everybody has the outcome",
            )
        )
    predictions = predict(model, data, horizons=horizons, label="validation")
    eval_kwargs: dict[str, Any] = {
        "extra_metrics": extra_metrics,
        "confidence_level": confidence_level,
        "seed": seed,
    }
    if subgroups is not None:
        eval_kwargs["subgroups"] = tuple(subgroups)
    if bootstrap_samples is not None:
        eval_kwargs["bootstrap_samples"] = bootstrap_samples
    evaluation = evaluate(predictions, **eval_kwargs)
    here = data.source
    compared = [model.development.source]
    if model._adjustment is not None:
        compared.append(model._adjustment.source)
    unnamed = _without_cdm_source_name(here, compared)
    if unnamed:
        warnings.warn(
            f"{' and '.join(unnamed)} "
            f"{'has' if len(unnamed) == 1 else 'have'} no cdm_source_name, so whether this "
            "is the database the model was developed (or recalibrated) on is decided by "
            "connection names alone, which is uncertain (the name connect gives a database "
            f"by default, {_DEFAULT_NAME!r}, never counts as a match). Give the database a "
            "name with connect(name=...), or fill cdm_source.cdm_source_name.",
            stacklevel=2,
        )
    hashed = [model.provenance.spec_hash, spec_hash(applied)]
    if model.outcome_type == "survival":
        hashed.append(f"horizons={list(predictions.horizons)}")
    if mapping:
        # Which cohort was read for which cohort of the model, covariates included.
        hashed.append(",".join(f"{k}={spec_hash(v)}" for k, v in sorted(mapping.items())))
    result = ValidationResult._create(
        model=model,
        problem=applied,
        evaluation=evaluation,
        coverage=_coverage(model, data),
        diagnostics=_validation_diagnostics(data, n_outcomes, outcome_type=model.outcome_type),
        attrition=data.attrition,
        source=here,
        same_source_as_development=any(_same_source(other, here) for other in compared),
        predictions=predictions,
        data=data,
        recalibration=None,
        name=None,
        provenance=capture_provenance(
            spec_hash=_hash("validate", *hashed),
            source=here,
            seed=seed,
        ),
        extra_metrics=extra_metrics,
        subgroups=None if subgroups is None else tuple(subgroups),
    )
    where = here.name if here is not None else "extracted data"
    logger.info(
        "Validated %s on %s (%s entries, %s outcomes) in %.1fs",
        model._family(),
        where,
        safe_log_count(n),
        safe_outcome_count(n, n_outcomes),
        time.perf_counter() - t_val0,
    )
    return result


@overload
def recalibrate(
    validation: ValidationResult,
    *,
    method: Literal["intercept", "slope"] = "slope",
    folds: int = 5,
    seed: int = 0,
    horizon: int | None = None,
) -> Recalibration: ...


@overload
def recalibrate(
    validation: Predictions,
    *,
    method: Literal["intercept", "slope"] = "slope",
    folds: int = 5,
    seed: int = 0,
    horizon: int | None = None,
    subgroups: Sequence[Subgroup] | None = None,
    extra_metrics: Sequence[Metric] = (),
    confidence_level: float | None = None,
    bootstrap_samples: int | None = None,
) -> PredictionRecalibration: ...


def recalibrate(
    validation: ValidationResult | Predictions,
    *,
    method: Literal["intercept", "slope"] = "slope",
    folds: int = 5,
    seed: int = 0,
    horizon: int | None = None,
    subgroups: Sequence[Subgroup] | None = None,
    extra_metrics: Sequence[Metric] = (),
    confidence_level: float | None = None,
    bootstrap_samples: int | None = None,
) -> Recalibration | PredictionRecalibration:
    """Recalibrate a validated model or standalone `Predictions` to observed outcomes.

    For binary models/predictions, the adjustment is a logistic regression of the outcome on
    the logit of the predicted risks: ``"intercept"`` fits one constant with the slope fixed
    at 1 (the calibration intercept), ``"slope"`` fits an intercept and a slope.

    For survival models/predictions, the adjustment is fitted on the complementary log-log
    scale at a reference ``horizon`` (defaulting to the last horizon) with inverse
    probability of censoring weights: ``"intercept"`` shifts every horizon proportionally
    by one constant, and ``"slope"`` rescales the linear predictor around ``horizon`` so
    risks stay monotone and proportional across horizons.

    Its performance is estimated by cross-fitting: people are divided into ``folds``
    folds by person (all entries of a person together, stratified by outcome), and each
    person's recalibrated risk comes from the adjustment fitted on the other folds. Its
    confidence intervals come from the ordinary bootstrap over people (see
    `Recalibration.evaluation`).

    Args:
        validation: A `ValidationResult` (returning a `Recalibration` with a recalibrated
            `Model`) or bare `Predictions` with observed outcomes (returning a
            `PredictionRecalibration` with cross-fitted recalibrated predictions, an
            `apply` helper, and standalone HTML reporting).
        method: ``"intercept"`` shifts every risk by one constant on the logit (binary)
            or complementary log-log (survival) scale. ``"slope"`` also rescales, with
            an intercept and a slope. ``recalibrate`` warns below 100 outcomes and
            suggests ``"intercept"``.
        folds: Number of folds for the cross-fitted performance estimate.
        seed: Seed for the folds and bootstrap evaluation.
        horizon: Days at risk to anchor a survival recalibration at. Defaults to the last
            horizon in the predictions. Must be omitted for binary models/predictions.
        subgroups: When recalibrating bare `Predictions`, subgroups to evaluate (defaults to
            ``evaluate``'s default ``("sex", "age_group")``). Not allowed for
            `ValidationResult`, which inherits its evaluation settings from `validate`.
        extra_metrics: When recalibrating bare `Predictions`, custom metrics to evaluate.
            Not allowed for `ValidationResult`.
        confidence_level: When recalibrating bare `Predictions`, confidence interval
            coverage (defaults to ``0.95``). Not allowed for `ValidationResult`.
        bootstrap_samples: When recalibrating bare `Predictions`, number of bootstrap
            samples (defaults to ``1000``; ``0`` disables intervals). Not allowed for
            `ValidationResult`.

    Returns:
        A `Recalibration` (when given a `ValidationResult`) or a `PredictionRecalibration`
        (when given `Predictions`).

    Raises:
        DataError: If there are no outcomes to fit on: a collected validation without
            predictions, predictions labelled ``"new"``, no entries with (or without) the
            outcome, too few outcomes for every fold's adjustment to be fitted, or risks
            that separate the outcomes so that a slope has no finite value. For ``"slope"``
            also when every entry has the same risk, or when any risk is within ``1e-12``
            of 0 or 1: such a risk has no logit or cloglog, and the slope would depend on
            where it is clipped rather than on the data. ``"intercept"`` works then.
        SpecError: If ``method`` is unknown, ``folds`` is not a whole number of at
            least 2, ``horizon`` is given for a binary outcome or is not one of the
            predicted horizons for a survival outcome, or evaluation options are passed
            alongside a `ValidationResult`.

    Example:
        >>> import prognos as pg
        >>> recalibration = pg.recalibrate(validation)  # doctest: +SKIP
        >>> recalibration.model.save("gi_bleed_model_site_a")  # doctest: +SKIP
    """
    expect(
        validation, (ValidationResult, Predictions), function="recalibrate", argument="validation"
    )
    if method not in ("intercept", "slope"):
        raise SpecError(
            message(
                "Unknown recalibration method.",
                "A recalibration shifts the risks ('intercept') or shifts and rescales "
                "them ('slope') on the logit or complementary log-log scale.",
                "Pass method='intercept' or method='slope'.",
                method,
            )
        )
    expect_count(folds, function="recalibrate", argument="folds", minimum=2)
    expect_count(seed, function="recalibrate", argument="seed", minimum=0)
    t_rec0 = time.perf_counter()
    if isinstance(validation, Predictions):
        pred_result = _recalibrate_predictions(
            validation,
            method=method,
            folds=folds,
            seed=seed,
            horizon=horizon,
            subgroups=subgroups,
            extra_metrics=extra_metrics,
            confidence_level=0.95 if confidence_level is None else confidence_level,
            bootstrap_samples=bootstrap_samples,
        )
        logger.info(
            "Recalibrated %s predictions (method=%s, %d folds) in %.1fs",
            validation.outcome_type,
            method,
            folds,
            time.perf_counter() - t_rec0,
        )
        return pred_result
    extra_passed = [
        name
        for name, present in (
            ("subgroups", subgroups is not None),
            ("extra_metrics", bool(extra_metrics)),
            ("confidence_level", confidence_level is not None),
            ("bootstrap_samples", bootstrap_samples is not None),
        )
        if present
    ]
    if extra_passed:
        raise SpecError(
            message(
                f"recalibrate got {', '.join(extra_passed)} alongside a ValidationResult.",
                "A ValidationResult inherits its evaluation settings (subgroups, extra "
                "metrics, confidence level and bootstrap samples) from validate().",
                "Leave those arguments out when recalibrating a ValidationResult, or pass "
                "Predictions directly.",
                extra_passed,
            )
        )
    if validation.model.outcome_type == "binary":
        if horizon is not None:
            raise SpecError(
                message(
                    "recalibrate got horizon for a binary model.",
                    "A binary model predicts one risk for the whole time-at-risk and has "
                    "no horizon choice.",
                    "Leave horizon out when recalibrating a binary model.",
                    horizon,
                )
            )
        result = _recalibrate_binary(validation, method=method, folds=folds, seed=seed)
    else:
        result = _recalibrate_survival(
            validation, method=method, folds=folds, seed=seed, horizon=horizon
        )
    logger.info(
        "Recalibrated %s (method=%s, %d folds) in %.1fs",
        validation.model._family(),
        method,
        folds,
        time.perf_counter() - t_rec0,
    )
    return result


def _fit_fold_adjustments(
    fit_fn: Callable[[NDArray[np.float64] | None], tuple[float, float, str | None]],
    people: NDArray[Any],
    person_index: NDArray[np.intp],
    stratify_by: NDArray[np.bool_],
    *,
    n_cases_warning: int,
    method: Literal["intercept", "slope"],
    folds: int,
    seed: int,
) -> tuple[float, float, NDArray[np.intp], list[tuple[float, float]]]:
    """Fit overall and cross-fitted recalibration coefficients by person folds."""
    if method == "slope" and n_cases_warning < _FEW_OUTCOMES:
        warnings.warn(
            f"Recalibrating with method='slope' on {safe_count(n_cases_warning)} outcomes: a slope "
            f"fitted on fewer than {_FEW_OUTCOMES} outcomes is imprecise and can make the "
            "model worse. Consider method='intercept', which fits one number.",
            stacklevel=5,
        )
    intercept, slope, reason = fit_fn(None)
    if reason is not None:
        raise DataError(
            message(
                "The recalibration could not be fitted.",
                reason,
                "Use method='intercept', or validate on more data.",
                method,
            )
        )
    person_fold = _person_folds(people, person_index, stratify_by, folds, seed)
    row_fold = person_fold[person_index]
    fits: list[tuple[float, float]] = []
    with progress_scope(f"Recalibrating ({method}): 0/{folds} folds") as prog:
        for k in range(folds):
            prog.update(f"Recalibrating ({method}): {k + 1}/{folds} folds")
            left_in = (person_fold != k).astype(np.float64)
            a, b, why = fit_fn(left_in)
            if why is not None:
                raise DataError(
                    message(
                        "The recalibration could not be fitted without one of the folds.",
                        f"Each fold's adjustment is fitted on the other folds: {why}",
                        "Use fewer folds, method='intercept', or more data.",
                        {"fold": k, "folds": folds},
                    )
                )
            fits.append((a, b))
    return intercept, slope, row_fold, fits


def _finish_recalibration(
    validation: ValidationResult,
    recalibrated: Predictions,
    *,
    method: Literal["intercept", "slope"],
    intercept: float,
    slope: float,
    folds: int,
    seed: int,
    reference_horizon: int | None,
) -> Recalibration:
    """Evaluate cross-fitted predictions and return the final `Recalibration`."""
    original = validation.evaluation
    samples = original.bootstrap_samples
    # The cross-fitted risks are evaluated as any held-out risks are: the bootstrap draws
    # people and keeps their risks. Refitting the folds in every sample was measured in
    # simulation and gives intervals that under-cover the truth.
    eval_kwargs: dict[str, Any] = {
        "extra_metrics": validation._extra_metrics,
        "confidence_level": original.confidence_level,
        "bootstrap_samples": 1000 if samples is None else samples,
        "seed": seed,
    }
    if validation._subgroups is not None:
        eval_kwargs["subgroups"] = validation._subgroups
    evaluation = evaluate(recalibrated, **eval_kwargs)
    parameters = (
        {"intercept": intercept}
        if method == "intercept"
        else {"intercept": intercept, "slope": slope}
    )
    source = validation._source
    hash_parts = [validation.provenance.spec_hash, method, str(folds)]
    if reference_horizon is not None:
        hash_parts.append(str(reference_horizon))
    return Recalibration._create(
        validation=validation,
        model=validation.model._recalibrated(
            method=method,
            intercept=intercept,
            slope=slope,
            source=source,
            reference_horizon=reference_horizon,
        ),
        evaluation=evaluation,
        method=method,
        parameters=parameters,
        provenance=capture_provenance(
            spec_hash=_hash("recalibrate", *hash_parts),
            source=source,
            seed=seed,
        ),
        reference_horizon=reference_horizon,
    )


def _fit_binary_recalibration(
    predictions: Predictions,
    *,
    method: Literal["intercept", "slope"],
    folds: int,
    seed: int,
) -> tuple[Predictions, float, float]:
    """Fit binary logit recalibration; return ``(cross_fitted_predictions, intercept, slope)``."""
    import pyarrow as pa

    table = predictions.to_arrow()
    risk = np.asarray(table.column("risk").to_numpy(zero_copy_only=False), dtype=np.float64)
    outcome = np.asarray(table.column("outcome").to_numpy(zero_copy_only=False), dtype=bool)
    n_outcomes = int(outcome.sum())
    if n_outcomes == 0 or n_outcomes == risk.size:
        raise DataError(
            message(
                "The validation has no outcomes to fit a recalibration on.",
                "A recalibration needs entries with and without the outcome.",
                "Validate on data where some, but not all, entries have the outcome.",
                "nobody has the outcome" if n_outcomes == 0 else "everybody has the outcome",
            )
        )
    person_ids = np.asarray(table.column("person_id").to_numpy(zero_copy_only=False))
    people, person_index = np.unique(person_ids, return_inverse=True)
    person_index = person_index.reshape(-1).astype(np.intp)
    kernel = BinaryKernel(risk, outcome, person_index)
    if method == "slope" and kernel.extreme:
        raise DataError(
            message(
                "A recalibration with method='slope' cannot be fitted on these risks.",
                f"{kernel.extreme_reason()} The calibration slope has no value for the "
                "same reason.",
                "Use method='intercept', which shifts every risk by one constant and is "
                "not affected by such risks.",
                method,
            )
        )
    intercept, slope, row_fold, fits = _fit_fold_adjustments(
        lambda counts: kernel.recalibration(counts, method=method),
        people,
        person_index,
        outcome,
        n_cases_warning=n_outcomes,
        method=method,
        folds=folds,
        seed=seed,
    )
    out = np.empty(risk.size, dtype=np.float64)
    for k, (a, b) in enumerate(fits):
        rows = row_fold == k
        out[rows] = adjusted_risk(risk[rows], a, b)
    position = table.column_names.index("risk")
    recalibrated = Predictions._create(
        table.set_column(position, "risk", pa.array(out, pa.float64())),
        outcome_type=predictions.outcome_type,
        horizons=predictions.horizons,
        label="recalibrated",
    )
    return recalibrated, intercept, slope


def _recalibrate_binary(
    validation: ValidationResult,
    *,
    method: Literal["intercept", "slope"],
    folds: int,
    seed: int,
) -> Recalibration:
    """Recalibrate a binary validation result on the logit scale."""
    recalibrated, intercept, slope = _fit_binary_recalibration(
        validation.predictions, method=method, folds=folds, seed=seed
    )
    return _finish_recalibration(
        validation,
        recalibrated,
        method=method,
        intercept=intercept,
        slope=slope,
        folds=folds,
        seed=seed,
        reference_horizon=None,
    )


def _fit_survival_recalibration(
    predictions: Predictions,
    *,
    method: Literal["intercept", "slope"],
    folds: int,
    seed: int,
    horizon: int | None,
) -> tuple[Predictions, float, float, int]:
    """Fit survival cloglog recalibration and return ``(cross_fitted, intercept, slope, ref_h)``."""
    import pyarrow as pa

    horizons = tuple(int(h) for h in predictions.horizons)
    if horizon is None:
        ref_horizon = int(horizons[-1])
    else:
        if not is_int(horizon) or int(horizon) < 1:
            raise SpecError(
                message(
                    "The recalibration horizon is not a whole number of days at risk from 1.",
                    "Horizon h means by the end of the h-th day at risk.",
                    f"Pass one of {list(horizons)}, or leave horizon out.",
                    horizon,
                )
            )
        ref_horizon = int(horizon)
        if ref_horizon not in horizons:
            raise SpecError(
                message(
                    "The validation does not have predictions at this horizon.",
                    f"Recalibration fits at one of the validated horizons: {list(horizons)}.",
                    "Leave horizon out to use the last validated horizon, or pass one of them.",
                    ref_horizon,
                )
            )
    table = predictions.to_arrow()
    day = np.asarray(table.column("days_at_risk").to_numpy(zero_copy_only=False), dtype=np.int64)
    event = np.asarray(table.column("outcome").to_numpy(zero_copy_only=False), dtype=bool)
    if not event.any():
        raise DataError(
            message(
                "The validation has no outcomes to fit a recalibration on.",
                "A recalibration needs entries with and without the outcome.",
                "Validate on data with observed events.",
                "nobody has the outcome",
            )
        )
    k = horizons.index(ref_horizon)
    risks = np.column_stack(
        [
            np.asarray(table.column(f"risk_{h}").to_numpy(zero_copy_only=False), dtype=np.float64)
            for h in horizons
        ]
    )
    person_ids = np.asarray(table.column("person_id").to_numpy(zero_copy_only=False))
    people, person_index = np.unique(person_ids, return_inverse=True)
    person_index = person_index.reshape(-1).astype(np.intp)
    kernel = SurvivalKernel(day, event, risks, horizons, person_index=person_index)
    by_horizon = event & (day <= ref_horizon)
    intercept, slope, row_fold, fits = _fit_fold_adjustments(
        lambda counts: kernel.recalibration(k, counts, method=method),
        people,
        person_index,
        by_horizon,
        n_cases_warning=int(np.count_nonzero(by_horizon)),
        method=method,
        folds=folds,
        seed=seed,
    )
    grid = tuple(int(g) for g in predictions._grid)
    ref_risk = risks[:, k]
    for col_name in [*(f"risk_{h}" for h in horizons), *(f"risk_grid_{g}" for g in grid)]:
        raw = np.asarray(table.column(col_name).to_numpy(zero_copy_only=False), dtype=np.float64)
        out = np.empty(raw.size, dtype=np.float64)
        for fold_i, (a, b) in enumerate(fits):
            rows = row_fold == fold_i
            if b == 1.0:
                adj = adjusted_risk(raw[rows], a, 1.0, scale="cloglog")
                out[rows] = np.where(raw[rows] <= 0.0, 0.0, adj)
            else:
                out[rows] = adjusted_risk(
                    raw[rows], a, b, scale="cloglog", reference=ref_risk[rows]
                )
        table = table.set_column(
            table.schema.get_field_index(col_name), col_name, pa.array(out, pa.float64())
        )
    recalibrated = Predictions._create(
        table,
        outcome_type="survival",
        horizons=horizons,
        label="recalibrated",
        grid=grid,
    )
    return recalibrated, intercept, slope, ref_horizon


def _recalibrate_survival(
    validation: ValidationResult,
    *,
    method: Literal["intercept", "slope"],
    folds: int,
    seed: int,
    horizon: int | None,
) -> Recalibration:
    """Recalibrate a survival validation result on the cloglog scale around a horizon."""
    recalibrated, intercept, slope, ref_horizon = _fit_survival_recalibration(
        validation.predictions, method=method, folds=folds, seed=seed, horizon=horizon
    )
    return _finish_recalibration(
        validation,
        recalibrated,
        method=method,
        intercept=intercept,
        slope=slope,
        folds=folds,
        seed=seed,
        reference_horizon=ref_horizon,
    )


def _recalibrate_predictions(
    predictions: Predictions,
    *,
    method: Literal["intercept", "slope"],
    folds: int,
    seed: int,
    horizon: int | None,
    subgroups: Sequence[Subgroup] | None,
    extra_metrics: Sequence[Metric],
    confidence_level: float,
    bootstrap_samples: int | None,
) -> PredictionRecalibration:
    """Recalibrate bare `Predictions` directly and evaluate cross-fitted performance."""
    if not predictions.has_outcomes:
        raise DataError(
            message(
                "Cannot recalibrate predictions labelled 'new' without observed outcomes.",
                "Recalibration fits an adjustment against observed outcomes.",
                "Pass predictions with known outcomes (such as 'test' or 'validation'), or "
                "apply an existing PredictionRecalibration via recal.apply(new_predictions).",
                predictions.label,
            )
        )
    eval_subgroups: Sequence[Subgroup] = ("sex", "age_group") if subgroups is None else subgroups
    _check_arguments(
        eval_subgroups,
        extra_metrics,
        confidence_level,
        1000 if bootstrap_samples is None else bootstrap_samples,
    )
    if predictions.outcome_type == "binary":
        if horizon is not None:
            raise SpecError(
                message(
                    "recalibrate got horizon for binary predictions.",
                    "Binary predictions carry one risk for the whole time-at-risk and have "
                    "no horizon choice.",
                    "Leave horizon out when recalibrating binary predictions.",
                    horizon,
                )
            )
        recalibrated, intercept, slope = _fit_binary_recalibration(
            predictions, method=method, folds=folds, seed=seed
        )
        ref_horizon: int | None = None
    else:
        recalibrated, intercept, slope, ref_horizon = _fit_survival_recalibration(
            predictions, method=method, folds=folds, seed=seed, horizon=horizon
        )
    eval_kwargs: dict[str, Any] = {
        "extra_metrics": extra_metrics,
        "confidence_level": confidence_level,
        "seed": seed,
    }
    if subgroups is not None:
        eval_kwargs["subgroups"] = tuple(subgroups)
    if bootstrap_samples is not None:
        eval_kwargs["bootstrap_samples"] = bootstrap_samples
    original_evaluation = evaluate(predictions, **eval_kwargs)
    evaluation = evaluate(recalibrated, **eval_kwargs)
    parameters = (
        {"intercept": intercept}
        if method == "intercept"
        else {"intercept": intercept, "slope": slope}
    )
    hash_parts = [
        predictions.outcome_type,
        predictions.label,
        str(predictions.to_arrow().num_rows),
        method,
        str(folds),
    ]
    if ref_horizon is not None:
        hash_parts.append(str(ref_horizon))
    return PredictionRecalibration._create(
        original_predictions=predictions,
        predictions=recalibrated,
        original_evaluation=original_evaluation,
        evaluation=evaluation,
        method=method,
        parameters=parameters,
        provenance=capture_provenance(
            spec_hash=_hash("recalibrate_predictions", *hash_parts),
            source=None,
            seed=seed,
        ),
        reference_horizon=ref_horizon,
    )


def assembled(parts: Mapping[str, Any]) -> ValidationResult:
    """Build a validation from parts read from disk.

    ``parts["validation"]`` holds the arguments of ``ValidationResult._create`` except
    ``recalibration``; ``parts["recalibration"]`` holds those of ``Recalibration._create``
    except ``validation``, or is ``None``. The readers in ``prognos._results`` return
    this shape because they sit below this module and cannot build its classes.
    """
    validation = ValidationResult._create(**parts["validation"], recalibration=None)
    recalibration = parts.get("recalibration")
    if recalibration is None:
        return validation
    return validation._with_recalibration(
        Recalibration._create(validation=validation, **recalibration)
    )


# --- Helpers -----------------------------------------------------------------------------


def _site_problem(
    model: Model,
    *,
    problem: Problem | None = None,
    target: Cohort | None,
    outcome: Cohort | None,
    cohorts: Mapping[int, Cohort] | None,
) -> tuple[Problem, dict[int, Cohort]]:
    """Return the problem to extract and the cohort mapping, for ``validate`` on a database.

    A ``target`` or ``outcome`` the caller gives is a cohort of this site and is never
    read through ``cohorts``: it joins the mapping under the model's own id, and the
    problem extracted reproduces the model's clinical eligibility rules without inheriting
    the development database's historical calendar accrual bounds (``start_date`` /
    ``end_date``). When an explicit ``problem`` is passed, its ``target``, ``outcome``,
    ``start_date`` and ``end_date`` apply for this run and its ``time_at_risk`` must match
    the model's; differing clinical eligibility rules warn and replace the model's rules.
    """
    from prognos._problem import check_survival_follow_up

    own = model.problem
    if problem is not None:
        expect(problem, Problem, function="validate", argument="problem")
        if target is not None or outcome is not None:
            raise SpecError(
                message(
                    "validate got problem alongside target or outcome.",
                    "A Problem already specifies the target and outcome cohorts.",
                    "Pass either problem= or target=/outcome=, not both.",
                    {"problem": problem, "target": target, "outcome": outcome},
                )
            )
        if model.outcome_type == "survival":
            check_survival_follow_up(problem)
        if problem.time_at_risk != own.time_at_risk:
            raise DataError(
                message(
                    "The problem has a different time-at-risk from the model's.",
                    "The model gives the risk of the outcome within its own time-at-risk, so "
                    "outcomes labelled for another window cannot be compared with its risks.",
                    "Use time_at_risk=model.problem.time_at_risk on Problem, or pass target= "
                    "and outcome= directly.",
                    f"problem {problem.time_at_risk}, model {own.time_at_risk}",
                )
            )
        changed = [
            field
            for field in (
                "min_prior_observation",
                "first_entry_only",
                "prior_outcome",
                "prior_outcome_lookback",
                "incomplete_follow_up",
            )
            if getattr(problem, field) != getattr(own, field)
        ]
        if changed:
            warnings.warn(
                f"validate is applying modified Problem rules ({', '.join(changed)}) rather "
                "than reproducing the model's development problem.",
                UserWarning,
                stacklevel=3,
            )
        base_problem = dataclasses.replace(problem, target=own.target, outcome=own.outcome)
        target_given: Cohort | None = problem.target
        outcome_given: Cohort | None = problem.outcome
    else:
        for name, given in (("target", target), ("outcome", outcome)):
            if given is not None:
                expect(given, Cohort, function="validate", argument=name)
        base_problem = dataclasses.replace(own, start_date=None, end_date=None)
        target_given = target
        outcome_given = outcome

    mapping = checked_cohort_mapping(
        cohorts,
        known=[own.target, own.outcome, *covariate_cohorts(model.covariates)],
        covariate_groups=[covariate_cohorts(model.covariates)],
        what="the model",
    )
    resolved = base_problem
    for role, given in (("target", target_given), ("outcome", outcome_given)):
        if given is None:
            continue
        theirs: Cohort = getattr(resolved, role)
        if theirs.id is None:
            # The model's cohort is a definition, which cannot be a key: replace it.
            if given.id is not None and int(given.id) in mapping:
                raise SpecError(
                    message(
                        f"The {role} given has the id {given.id}, which cohorts maps.",
                        f"The model's {role} is a definition without an id, so the {role} "
                        "given replaces it, and its id would be read through cohorts.",
                        f"Leave {given.id} out of cohorts.",
                        given,
                    )
                )
            if role == "target":
                resolved = dataclasses.replace(resolved, target=given)
            else:
                resolved = dataclasses.replace(resolved, outcome=given)
            continue
        key = int(theirs.id)
        mapped = mapping.get(key)
        if mapped is not None and (mapped.id, mapped.definition) != (given.id, given.definition):
            raise SpecError(
                message(
                    f"validate got a {role} and a different cohort for the model's {role} "
                    f"(id {key}) in cohorts.",
                    f"Both say which cohort here is the model's {role}.",
                    f"Give the {role} once: as {role}=, or in cohorts.",
                    {role: given, "cohorts": {key: mapped}},
                )
            )
        mapping[key] = given
    return resolved, mapping


def _applied_problem(problem: Problem, mapping: Mapping[int, Cohort]) -> Problem:
    """Return the problem with its target and outcome replaced by the cohorts read here."""

    def here(cohort: Cohort) -> Cohort:
        return mapping.get(int(cohort.id), cohort) if cohort.id is not None else cohort

    return dataclasses.replace(problem, target=here(problem.target), outcome=here(problem.outcome))


def _validation_diagnostics(
    data: PredictionData, n_outcomes: int, *, outcome_type: OutcomeType = "binary"
) -> Diagnostics:
    """Return the design diagnostics that apply to a validation.

    The checks of `diagnose` on the data, without the one that asks whether there
    are enough outcomes to fit a model (nothing is fitted here), and with the one that
    asks whether there are enough to validate one.
    """
    checks = [
        check
        for check in diagnose_for_outcome(data, outcome_type=outcome_type).checks
        if check.id != "sample_size.events_per_parameter"
    ]
    return Diagnostics._create([*checks, validation_outcomes(n_outcomes)])


def _hash(*parts: str) -> str:
    return hashlib.sha256(":".join(parts).encode()).hexdigest()


def _same_source(developed_on: DataSource | None, here: DataSource | None) -> bool:
    """Return whether two databases are the same, by the rule of ``same_source_as_development``."""
    return same_source(developed_on, here)


_DEFAULT_NAME = "database"
"""The name `connect` gives a database without a name or CDM source name."""


def _without_cdm_source_name(
    here: DataSource | None, compared: Sequence[DataSource | None]
) -> list[str]:
    """Describe the databases whose sameness is decided without a CDM source name.

    Empty when there is nothing to compare (no database here, or a model without a
    recorded development or recalibration database) or every database records one.
    """
    known = [other for other in compared if other is not None]
    if here is None or not known:
        return []
    described = []
    if not (here.cdm_source_name or "").strip():
        described.append(f"This database ({here.name!r})")
    for other in known:
        if not (other.cdm_source_name or "").strip():
            what = "the database" if described else "The database"
            described.append(
                f"{what} the model was developed (or recalibrated) on ({other.name!r})"
            )
    return described


def _person_folds(
    people: NDArray[Any],
    person_index: NDArray[np.intp],
    outcome: NDArray[np.bool_],
    folds: int,
    seed: int,
) -> NDArray[np.intp]:
    """Return the fold of each person, in the order of ``people``.

    People with the outcome (in any of their entries) and people without are each
    ordered by the person hash of the step ``"recalibrate.folds"`` and dealt to the
    folds in turn, so every fold gets its share of both, and a person's fold depends
    only on the seed, the person ids and who has the outcome.
    """
    has_outcome = np.bincount(person_index, weights=outcome, minlength=people.size) > 0
    key = hash_ids(np.asarray(people, dtype=np.int64), derive_seed(seed, "recalibrate.folds"))
    fold = np.empty(people.size, dtype=np.intp)
    offset = 0
    for members in (np.flatnonzero(has_outcome), np.flatnonzero(~has_outcome)):
        order = members[np.argsort(key[members], kind="stable")]
        fold[order] = (np.arange(order.size) + offset) % folds
        offset += order.size
    return fold


def _outcomes_hidden(*evaluations: Evaluation) -> bool:
    """Whether a printed summary hides the outcome count of any of these evaluations.

    The rule of an export with a minimum of 5 (``shareable_evaluation``); the
    evaluations of a validation and of its recalibration describe the same entries, so
    when one hides its outcome count, everything fitted to it is hidden too.
    """
    from prognos._export import shareable_evaluation

    return any(
        shareable_evaluation(evaluation, min_cell_count=_printed_minimum(evaluation)).n_outcomes
        is None
        for evaluation in evaluations
    )


def _printed_minimum(evaluation: Evaluation) -> int:
    """Return the minimum cell count a printed summary of an evaluation follows.

    It is 5 (ADR 0011). An evaluation read back from an export written with a smaller
    minimum is printed as that export showed it: its tables cannot be suppressed at a
    larger minimum, and its site chose to share them at that one.
    """
    exported = evaluation._exported_minimum
    return 5 if exported is None else min(5, exported)


def _evaluation_suppression(evaluation: Evaluation) -> tuple[bool, bool]:
    """Return ``(hide_n, hide_outcomes)`` under the printed summary minimum."""
    from prognos._export import shareable_evaluation

    minimum = _printed_minimum(evaluation)
    shared = shareable_evaluation(evaluation, min_cell_count=minimum)
    last_h = evaluation._last_horizon()
    last_suppressed = (
        evaluation.outcome_type == "survival"
        and evaluation._exported_minimum is None
        and last_h is not None
        and last_h in _suppressed_horizons(evaluation, minimum)
    )
    return shared.n is None, shared.n_outcomes is None or last_suppressed


def _evaluation_text(evaluation: Evaluation) -> str:
    """Return an evaluation's printed summary under the export rule with a minimum of 5."""
    hide_n, hide_outcomes = _evaluation_suppression(evaluation)
    return evaluation._text(hide_n=hide_n, hide_outcomes=hide_outcomes)


def _evaluation_html(evaluation: Evaluation) -> str:
    """Return an evaluation's HTML summary under the export rule with a minimum of 5."""
    hide_n, hide_outcomes = _evaluation_suppression(evaluation)
    return evaluation._html_block(hide_n=hide_n, hide_outcomes=hide_outcomes)


def _coverage_text(coverage: pa.Table) -> str:
    """Return the coverage as the number of covariates in each status, with a few names.

    ``coverage`` is what an export shows: a covariate whose status it blanks is counted
    as not shown and never named.
    """
    status = coverage.column("status").to_pylist()
    names = coverage.column("name").to_pylist()
    counts = {s: status.count(s) for s in ("present", "shifted", "absent")}
    hidden = sum(s is None for s in status)
    line = (
        f"Coverage of the {len(status)} covariates the model uses: {counts['present']} present, "
        f"{counts['shifted']} shifted, {counts['absent']} absent"
    )
    if hidden:
        line += f", {hidden} not shown (too few entries with or without it)"
    lines = [line]
    for kind in ("absent", "shifted"):
        listed = [str(name) for name, s in zip(names, status, strict=True) if s == kind]
        if listed:
            more = f" and {len(listed) - _SHOWN} more" if len(listed) > _SHOWN else ""
            lines.append(f"  {kind.capitalize()}: {'; '.join(listed[:_SHOWN])}{more}")
    return "\n".join(lines)


def _summary_by_id(table: pa.Table | None, columns: Sequence[str]) -> dict[int, list[Any]]:
    """Return ``{covariate_id: [values of columns]}`` for the columns the table has."""
    if table is None or table.num_rows == 0 or "covariate_id" not in table.column_names:
        return {}
    ids = table.column("covariate_id").to_pylist()
    values = [
        table.column(c).to_pylist() if c in table.column_names else [None] * len(ids)
        for c in columns
    ]
    return {int(i): [v[r] for v in values] for r, i in enumerate(ids) if i is not None}


def _number(value: Any) -> float | None:  # noqa: ANN401
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _shifted(
    binary: bool,
    development: tuple[float | None, float | None],
    validation: tuple[float, float | None],
) -> bool:
    """Return whether the standardised mean difference is above ``_SHIFT``."""
    m_dev, sd_dev = development
    m_val, sd_val = validation
    if m_dev is None:
        return False
    if binary:
        variance = (m_dev * (1 - m_dev) + m_val * (1 - m_val)) / 2
    else:
        if sd_dev is None or sd_val is None:
            return False
        variance = (sd_dev**2 + sd_val**2) / 2
    difference = abs(m_val - m_dev)
    if variance <= 0:
        return difference > 0
    return difference / math.sqrt(variance) > _SHIFT


def _coverage(model: Model, data: PredictionData) -> pa.Table:
    """Return the coverage table of `ValidationResult.coverage`."""
    import pyarrow as pa

    keys = ["covariate_id", "name", "analysis", "concept_id"]
    importance = model.importance
    if importance is not None:
        rows = importance.select(keys)
        weights = pa.array(importance.column("value").to_pylist(), pa.float64())
    else:
        rows = model._input_reference.select(keys)
        weights = pa.nulls(rows.num_rows, pa.float64())
    inputs = _summary_by_id(model._input_reference, ["is_binary", "missing_means_zero"])
    development = _summary_by_id(model.development.covariate_summary, ["mean", "sd"])
    here = _summary_by_id(data.covariate_summary(), ["count", "mean", "sd"])

    dev_means: list[float | None] = []
    val_means: list[float | None] = []
    statuses: list[str] = []
    ids = np.asarray(rows.column("covariate_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    for covariate_id in ids.tolist():
        m_dev, sd_dev = (_number(v) for v in development.get(covariate_id, [None, None]))
        dev_means.append(m_dev)
        kind = inputs.get(covariate_id)
        if kind is None:
            # Derived by the preprocessing (an indicator of a missing value): not in the data.
            val_means.append(None)
            statuses.append("present")
            continue
        binary, zero = bool(kind[0]), bool(kind[1])
        count, mean, sd = here.get(covariate_id, [0, None, None])
        if not count:
            val_means.append(0.0 if zero else None)
            statuses.append("absent")
            continue
        m_val = _number(mean)
        val_means.append(m_val)
        shifted = m_val is not None and _shifted(binary, (m_dev, sd_dev), (m_val, _number(sd)))
        statuses.append("shifted" if shifted else "present")
    return pa.table(
        [
            rows.column("covariate_id").cast(pa.int64()),
            rows.column("name").cast(pa.string()),
            rows.column("analysis").cast(pa.string()),
            rows.column("concept_id").cast(pa.int64()),
            weights,
            pa.array(dev_means, pa.float64()),
            pa.array(val_means, pa.float64()),
            pa.array(statuses, pa.string()),
        ],
        names=[
            "covariate_id",
            "name",
            "analysis",
            "concept_id",
            "importance",
            "development_mean",
            "validation_mean",
            "status",
        ],
    )
