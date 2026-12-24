"""Single-analysis model development and result artifacts."""

from __future__ import annotations

import dataclasses
import html
import logging
import os
import time
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, overload

from prognos._codec import from_json, spec_hash, to_json
from prognos._data import Attrition, PredictionData, _check_windows, extract
from prognos._database import CdmDatabase
from prognos._diagnostics import Diagnostics, diagnose_for_outcome
from prognos._errors import (
    DataError,
    SpecError,
    check_optional_text,
    check_sequence,
    expect,
    expect_count,
    expect_path,
    message,
)
from prognos._evaluation import (
    CiMethod,
    Evaluation,
    EvaluationDetail,
    Subgroup,
    _check_arguments,
    _resolve_ci_options,
    evaluate,
    validate_extra_metrics,
)
from prognos._export import _horizon_totals, _suppressed_horizons
from prognos._model import (
    Label,
    Model,
    Predictions,
    _prepared_fit_options,
    _scorer,
    _validate_requested_horizons,
    predict,
)
from prognos._prepared import PreparedSplit, PreparedTestSet
from prognos._problem import Problem, check_survival_follow_up
from prognos._provenance import Provenance, capture_provenance
from prognos._split import Partition, Split
from prognos._split import split as make_partition
from prognos._tuning import Tuning
from prognos.covariates import Covariates
from prognos.extend import Estimator, Metric
from prognos.models import CoxRegression, LogisticRegression
from prognos.preprocessing import PreprocessingStep, ScreenedInteractions

if TYPE_CHECKING:
    pass


_T = TypeVar("_T")


logger = logging.getLogger("prognos")


@dataclass(frozen=True, slots=True, kw_only=True)
class Analysis:
    """The full specification of one model development. Recorded on every result.

    Args:
        problem: The prediction problem.
        covariates: What to extract. ``None`` means the default covariates.
        estimator: The model specification. ``None`` means lasso logistic regression.
        preprocessing: Steps before the model. ``None`` means the estimator's own
            defaults; a list replaces them.
        split: How to divide the population. ``None`` means ``Split()``.
        tuning: How to search hyperparameters. ``None`` means ``Tuning()``.
        horizons: For survival models, the horizons at which to evaluate, in days at
            risk counted from the first day at risk. ``None`` means the end of the
            time-at-risk; required when the time-at-risk ends on the cohort end.
        extra_metrics: Metrics of your own to compute alongside the standard ones.
        subgroups: Subgroups to stratify evaluation by, or ``None`` for ``evaluate``'s
            default (``("sex", "age_group")``).
        confidence_level: Coverage of confidence intervals (default ``0.95``).
        bootstrap_samples: Bootstrap samples for ``"cv"`` and ``"test"`` evaluations,
            or ``None`` for ``evaluate``'s default.
        ci: Confidence-interval method (``"bootstrap"``, ``"analytical"``, or
            ``"none"``), or ``None`` for ``evaluate``'s default.
        detail: Evaluation detail level: ``"full"`` (default) or ``"metrics_only"``.
        max_persons: Develop on a random sample of at most this many people from the
            target cohort. ``None`` uses everyone. Cannot be combined with ``max_outcomes``.
        max_outcomes: Develop on a prevalence-preserving outcome-aware subsample of at
            most this many outcome-positive entries, drawn by person before covariate
            extraction. ``None`` uses everyone. Cannot be combined with ``max_persons``.
        seed: The seed everything random derives from.
        name: A label for reports.

    Raises:
        SpecError: If any option has an invalid type or value, if both ``max_persons``
            and ``max_outcomes`` are given, if a survival estimator uses
            ``incomplete_follow_up != "keep"``, or if a covariate window overlaps the
            time-at-risk.
        DataError: If any requested horizon lies outside a fixed time-at-risk.
    """

    problem: Problem
    covariates: Covariates | None = None
    estimator: Estimator | None = None
    preprocessing: Sequence[PreprocessingStep] | None = None
    split: Split | None = None
    tuning: Tuning | None = None
    horizons: Sequence[int] | None = None
    extra_metrics: Sequence[Metric] = ()
    subgroups: Sequence[Subgroup] | None = None
    confidence_level: float = 0.95
    bootstrap_samples: int | None = None
    ci: CiMethod | None = field(default=None, metadata={"omit_if_default": True})
    detail: EvaluationDetail = field(default="full", metadata={"omit_if_default": True})
    max_persons: int | None = None
    max_outcomes: int | None = None
    seed: int = 0
    name: str | None = None

    def __post_init__(self) -> None:
        expect(self.problem, Problem, function="Analysis", argument="problem")
        if self.covariates is not None:
            expect(self.covariates, Covariates, function="Analysis", argument="covariates")
        if self.estimator is not None:
            expect(self.estimator, Estimator, function="Analysis", argument="estimator")
        if self.preprocessing is not None:
            steps = check_sequence("Analysis", "preprocessing", self.preprocessing, empty=True)
            for step in steps:
                expect(step, PreprocessingStep, function="Analysis", argument="preprocessing")
            if (
                isinstance(self.estimator, LogisticRegression | CoxRegression)
                and self.estimator.interactions
                and not any(isinstance(step, ScreenedInteractions) for step in steps)
            ):
                est_cls = type(self.estimator).__name__
                raise SpecError(
                    message(
                        f"{est_cls}(interactions=True) cannot be combined with a custom "
                        "preprocessing list that omits ScreenedInteractions.",
                        "Passing preprocessing replaces the estimator's default preprocessing, "
                        "which would silently ignore interactions=True.",
                        "Leave preprocessing=None, include ScreenedInteractions() in "
                        "preprocessing, or set interactions=False.",
                        steps,
                    )
                )
            object.__setattr__(self, "preprocessing", steps)
        if self.split is not None:
            expect(self.split, Split, function="Analysis", argument="split")
            if self.split.split_date is not None:
                split_iso = str(self.split.split_date)
                if self.problem.start_date is not None and split_iso <= str(
                    self.problem.start_date
                ):
                    raise SpecError(
                        message(
                            f"Split.split_date ({split_iso}) must be after "
                            f"Problem.start_date ({self.problem.start_date}).",
                            "A split_date on or before start_date leaves no entries for training.",
                            "Choose a split_date inside the problem's [start_date, end_date] "
                            "window.",
                            {
                                "start_date": self.problem.start_date,
                                "split_date": split_iso,
                            },
                        )
                    )
                if self.problem.end_date is not None and split_iso > str(self.problem.end_date):
                    raise SpecError(
                        message(
                            f"Split.split_date ({split_iso}) cannot be after "
                            f"Problem.end_date ({self.problem.end_date}).",
                            "A split_date after end_date leaves no entries in the test set.",
                            "Choose a split_date on or before Problem.end_date.",
                            {
                                "end_date": self.problem.end_date,
                                "split_date": split_iso,
                            },
                        )
                    )
        if self.tuning is not None:
            expect(self.tuning, Tuning, function="Analysis", argument="tuning")
        metrics = check_sequence("Analysis", "extra_metrics", self.extra_metrics, empty=True)
        object.__setattr__(self, "extra_metrics", validate_extra_metrics(metrics))
        eval_subgroups: Sequence[Subgroup] = (
            ("sex", "age_group") if self.subgroups is None else self.subgroups
        )
        _, resolved_boot = _resolve_ci_options(self.bootstrap_samples, self.ci, self.detail)
        _check_arguments(
            eval_subgroups,
            (),
            self.confidence_level,
            resolved_boot,
        )
        if self.subgroups is not None:
            object.__setattr__(self, "subgroups", tuple(self.subgroups))
        chosen = LogisticRegression() if self.estimator is None else self.estimator
        outcome_type = type(chosen).outcome_type
        if outcome_type == "survival":
            check_survival_follow_up(self.problem)
        if self.horizons is not None:
            seq = check_sequence("Analysis", "horizons", self.horizons, empty=True)
            validated = _validate_requested_horizons(outcome_type, self.problem, seq)
            object.__setattr__(self, "horizons", validated)
        elif outcome_type == "survival" and not _validate_requested_horizons(
            outcome_type, self.problem, None
        ):
            raise SpecError(
                message(
                    "Survival analyses with cohort_end time-at-risk need explicit horizons.",
                    "When the time-at-risk length varies between people, there is no fixed "
                    "horizon to default to.",
                    "Pass horizons on Analysis, such as horizons=[365, 730].",
                    self.problem.time_at_risk,
                )
            )
        if self.tuning is not None:
            _scorer(self.tuning.metric, outcome_type=outcome_type)
        if self.max_persons is not None:
            expect_count(self.max_persons, function="Analysis", argument="max_persons", minimum=1)
        if self.max_outcomes is not None:
            expect_count(self.max_outcomes, function="Analysis", argument="max_outcomes", minimum=1)
        if self.max_persons is not None and self.max_outcomes is not None:
            raise SpecError(
                message(
                    "max_persons and max_outcomes cannot both be set.",
                    "max_persons caps total people before labelling, whereas max_outcomes "
                    "performs prevalence-preserving outcome-aware subsampling after labelling.",
                    "Pass either max_persons or max_outcomes, not both.",
                    {"max_persons": self.max_persons, "max_outcomes": self.max_outcomes},
                )
            )
        expect_count(self.seed, function="Analysis", argument="seed", minimum=0)
        check_optional_text("Analysis", "name", self.name)
        # A covariate window that reaches into the time-at-risk is refused when the
        # analysis is built, before any database is touched (ADR 0014).
        _check_windows(self.problem, self.covariates or Covariates.default())

    def to_json(self) -> str:
        """Return the analysis as versioned JSON."""
        return to_json(self, kind="analysis")

    @classmethod
    def from_json(cls, text: str) -> Analysis:
        """Rebuild an analysis from `to_json` output.

        Args:
            text: JSON text, not a path.
        """
        return from_json(text, Analysis, kind="analysis")

    def _summary_items(self) -> list[tuple[str, str]]:
        chosen = LogisticRegression() if self.estimator is None else self.estimator
        covs = Covariates.default() if self.covariates is None else self.covariates
        problem_label = (
            self.problem.name
            or f"target {self.problem.target.id} -> outcome {self.problem.outcome.id}"
        )
        items: list[tuple[str, str]] = [
            ("Analysis", self.name or "(unnamed)"),
            ("Problem", problem_label),
            ("Estimator", f"{type(chosen).__name__} ({type(chosen).outcome_type})"),
            (
                "Covariates",
                f"{len(covs.analyses)} {'analysis' if len(covs.analyses) == 1 else 'analyses'}"
                + (" (default)" if self.covariates is None else ""),
            ),
            ("Seed", str(self.seed)),
        ]
        if self.horizons is not None:
            items.append(("Horizons", ", ".join(f"{h}d" for h in self.horizons)))
        if self.max_persons is not None:
            items.append(("Max persons", f"{self.max_persons:,}"))
        if self.max_outcomes is not None:
            items.append(("Max outcomes", f"{self.max_outcomes:,}"))
        return items

    def __str__(self) -> str:
        """Return a concise plain-text summary of the analysis specification."""
        return "\n".join(f"{key}: {value}" for key, value in self._summary_items())

    def _repr_html_(self) -> str:
        rows = "".join(
            f"<tr><th style='text-align:left'>{html.escape(key)}</th>"
            f"<td>{html.escape(value)}</td></tr>"
            for key, value in self._summary_items()
        )
        return f"<table>{rows}</table>"


class _ByLabel(Mapping[Label, _T]):
    """A read-only mapping by label whose missing key says which labels there are."""

    __slots__ = ("_items", "_what")

    def __init__(self, items: Mapping[Label, _T], what: str) -> None:
        self._items: dict[Label, _T] = dict(items)
        self._what = what

    def __getitem__(self, label: Label) -> _T:
        try:
            return self._items[label]
        except KeyError:
            labels = ", ".join(repr(k) for k in self._items) or "none"
            raise KeyError(
                message(
                    f"This result has no {self._what} for the label {label!r}.",
                    f"It has {self._what} for these labels: {labels}. Labels are lower "
                    "case, and a development without a test set has no 'test' label.",
                    "Use one of the labels it has.",
                    label,
                )
            ) from None

    def __iter__(self) -> Iterator[Label]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"{{{', '.join(f'{k!r}: {v!r}' for k, v in self._items.items())}}}"


class DevelopmentResult:
    """Everything one model development produced.

    The patient-level parts (``data``, ``partition``, ``predictions``) stay in memory and
    in the local cache. ``save`` writes them locally; ``export`` leaves them out, so on
    a result read back by `collect` they raise ``DataError``.
    """

    __slots__ = (
        "_analysis",
        "_data",
        "_diagnostics",
        "_evaluation",
        "_exported_minimum",
        "_model",
        "_partition",
        "_predictions",
        "_provenance",
    )

    _analysis: Analysis
    _model: Model
    _evaluation: Mapping[Label, Evaluation]
    _data: PredictionData | None
    _diagnostics: Diagnostics
    _partition: Partition | None
    _predictions: Mapping[Label, Predictions] | None
    _provenance: Provenance
    _exported_minimum: int | None

    @classmethod
    def _create(
        cls,
        *,
        analysis: Analysis,
        model: Model,
        evaluation: Mapping[Label, Evaluation],
        diagnostics: Diagnostics,
        data: PredictionData | None,
        partition: Partition | None,
        predictions: Mapping[Label, Predictions] | None,
        provenance: Provenance,
        exported_minimum: int | None = None,
    ) -> DevelopmentResult:
        """Build a result from its parts. Used by `develop`.

        ``data``, ``partition`` and ``predictions`` are ``None`` on a result read back
        from an export, which holds no patient-level data. ``exported_minimum`` is set
        only on such a result: the minimum cell count the export was written with. Its
        tables are already suppressed at that minimum and cannot be suppressed at a
        larger one, because the counts that would need are not in the export.
        """
        self = object.__new__(cls)
        self._analysis = analysis
        self._model = model
        self._evaluation = _ByLabel(evaluation, "evaluation")
        self._data = data
        self._diagnostics = diagnostics
        self._partition = partition
        self._predictions = None if predictions is None else _ByLabel(predictions, "predictions")
        self._provenance = provenance
        self._exported_minimum = exported_minimum
        return self

    def _local(self, value: _T | None, what: str) -> _T:
        """Return a patient-level part, or explain that this result has none."""
        if value is None:
            raise DataError(
                message(
                    f"This result has no {what}.",
                    "It was exported or collected, and exports hold no patient-level data.",
                    "Use the result returned by develop, or one written by save, at the site "
                    "that ran the analysis.",
                    self._analysis.name or self._provenance.spec_hash[:12],
                )
            )
        return value

    @property
    def analysis(self) -> Analysis:
        """The specification that was run, with every ``None`` default filled in."""
        return self._analysis

    @property
    def model(self) -> Model:
        """The fitted model."""
        return self._model

    @property
    def evaluation(self) -> Mapping[Label, Evaluation]:
        """Performance on ``"train"``, ``"cv"`` and ``"test"`` rows.

        ``"train"`` is apparent performance. ``"cv"`` is optimistic after tuning,
        because the same folds chose the hyperparameters. ``"test"`` is the honest
        estimate.
        """
        return self._evaluation

    @property
    def attrition(self) -> Attrition:
        """How the population shrank from the target cohort."""
        return self._model.development.attrition

    @property
    def diagnostics(self) -> Diagnostics:
        """The design diagnostics for the problem on this database.

        They hold aggregates only, with no count below 5, so they are part of an
        exported result too.
        """
        return self._diagnostics

    @property
    def data(self) -> PredictionData:
        """The labelled population and covariates.

        Raises:
            DataError: On an exported or collected result, which has no patient-level
                data.
        """
        return self._local(self._data, "extracted data")

    @property
    def partition(self) -> Partition:
        """The test set and folds.

        Raises:
            DataError: On an exported or collected result.
        """
        return self._local(self._partition, "partition")

    @property
    def predictions(self) -> Mapping[Label, Predictions]:
        """Predictions for ``"train"``, ``"cv"`` and ``"test"`` rows.

        Raises:
            DataError: On an exported or collected result.
        """
        return self._local(self._predictions, "predictions")

    @property
    def provenance(self) -> Provenance:
        """What produced this result."""
        return self._provenance

    def report(self, path: str | os.PathLike[str], *, min_cell_count: int | None = None) -> Path:
        """Write a self-contained HTML report that follows the TRIPOD+AI items.

        Items that are facts of the run are filled in; items that only the authors can
        supply are listed as open. The report shows the same numbers as `export`,
        and no count below ``min_cell_count``, directly or by arithmetic. Without a test
        set, cross-validation is reported as the internal validation.

        Args:
            path: The file to write. Missing parent folders are created automatically.
            min_cell_count: The smallest count the report may show. Defaults to the
                result's exported minimum, or ``5`` for a local result.

        Returns:
            The report file path written.

        Raises:
            SpecError: If ``min_cell_count`` is negative.
            DataError: If ``path`` cannot be written.

        Example:
            >>> result.report("gi_bleed_report.html")  # doctest: +SKIP
        """
        from prognos._report import write_report

        target = expect_path(path, function="DevelopmentResult.report", argument="path")
        effective = (
            (self._exported_minimum if self._exported_minimum is not None else 5)
            if min_cell_count is None
            else min_cell_count
        )
        write_report(self, target, min_cell_count=effective)
        return target

    def to_html(self, *, min_cell_count: int | None = None) -> str:
        """Return the self-contained HTML report as a string without writing a file.

        Args:
            min_cell_count: The smallest count the report may show. Defaults to the
                result's exported minimum, or ``5`` for a local result.

        Returns:
            The complete HTML document.

        Raises:
            SpecError: If ``min_cell_count`` is negative or not a whole number.
        """
        from prognos._report import render_report

        effective = (
            (self._exported_minimum if self._exported_minimum is not None else 5)
            if min_cell_count is None
            else min_cell_count
        )
        return render_report(self, min_cell_count=effective)

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write the whole result, including patient-level predictions, for local use.

        Args:
            path: The directory to write.

        Returns:
            The directory written.
        """
        from prognos._results import save_development

        target = expect_path(path, function="DevelopmentResult.save", argument="path")
        save_development(self, target)
        return target

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> DevelopmentResult:
        """Load a development result written by `save`.

        Args:
            path: The directory written by `save`.

        Returns:
            The result.

        Raises:
            DataError: If the directory is not a saved result, or was written by an
                incompatible version.
        """
        from prognos._results import load_development

        target = expect_path(path, function="DevelopmentResult.load", argument="path")
        return cls._create(**load_development(target))

    def export(self, path: str | os.PathLike[str], *, min_cell_count: int | None = None) -> Path:
        """Write what is safe to share: the model, the specification and aggregates.

        Counts below ``min_cell_count``, and every number that would give one back, are
        suppressed. When the population, the training set, the folds or the test set has
        that few entries with or without the outcome, everything that depends on
        outcomes is withheld together, because the split makes each of those counts
        follow from the others. No patient-level data is written.

        Args:
            path: The directory to write, or a zip file when the path ends in ``.zip``.
            min_cell_count: The smallest count that may be written. Defaults to the
                result's exported minimum, or ``5`` for a local result.

        Returns:
            The path written.

        Raises:
            SpecError: If ``min_cell_count`` is negative.

        Example:
            >>> result.export("site_a.zip", min_cell_count=5)  # doctest: +SKIP
        """
        from prognos._export import export_development

        target = expect_path(path, function="DevelopmentResult.export", argument="path")
        effective = (
            (self._exported_minimum if self._exported_minimum is not None else 5)
            if min_cell_count is None
            else min_cell_count
        )
        export_development(self, target, min_cell_count=effective)
        return target

    def __repr__(self) -> str:
        # No counts: a repr ends up in logs and pasted tracebacks.
        name = self._analysis.name or self._analysis.problem.name
        labels = list(self._evaluation)
        return (
            f"DevelopmentResult(name={name!r}, estimator={self._model._family()!r}, "
            f"outcome_type={self._model.outcome_type!r}, labels={labels!r})"
        )

    def _summary_state(
        self,
    ) -> tuple[str, str, str, Label, Evaluation | None, bool, bool]:
        from prognos._export import development_withheld

        development = self._model.development
        label: Label = "test" if "test" in self._evaluation else "cv"
        n, outcomes = development.n, development.n_outcomes
        hidden, withheld = development_withheld(self, min_cell_count=5)
        exported_min = (
            self._exported_minimum
            if self._exported_minimum is not None
            else development._exported_minimum
        )
        shown_min = exported_min if (outcomes is None and exported_min and exported_min > 0) else 5
        if withheld or outcomes is None:
            shown = f"suppressed (fewer than {shown_min} with or without the outcome)"
        else:
            shown = str(outcomes)
        entries_str = str(n) if not 0 < n < 5 else "fewer than 5"
        title = self._analysis.name or self._analysis.problem.name or "Development"
        evaluation = self._evaluation.get(label)
        hide_n = label in hidden
        hide_outcomes = withheld
        if evaluation is not None:
            last_h = evaluation._last_horizon()
            eval_suppressed = (
                evaluation.outcome_type == "survival"
                and evaluation._exported_minimum is None
                and last_h is not None
                and last_h in _suppressed_horizons(evaluation, 5)
            )
            hide_outcomes = withheld or eval_suppressed
        return title, entries_str, shown, label, evaluation, hide_n, hide_outcomes

    def __str__(self) -> str:
        """Return the analysis name, the population size and the test metrics.

        A printed summary is often pasted elsewhere, so it follows the rules of an export
        with a minimum cell count of 5 (or the export's minimum when stricter): no count
        from 1 to 4, and when the outcome counts are withheld, neither the population's
        outcome count nor any metric is shown.
        """
        title, entries_str, shown, label, evaluation, hide_n, hide_outcomes = self._summary_state()
        lines = [
            title,
            f"Entries: {entries_str}, outcomes: {shown}",
        ]
        if evaluation is not None:
            text = evaluation._text(hide_n=hide_n, hide_outcomes=hide_outcomes)
            lines += [f"Performance on the {label} rows:", text]
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        title, entries_str, shown, label, evaluation, hide_n, hide_outcomes = self._summary_state()
        parts = [
            f"<p><strong>{html.escape(title)}</strong></p>",
            f"<p>Entries: {html.escape(entries_str)}, outcomes: {html.escape(shown)}</p>",
        ]
        if evaluation is not None:
            parts.append(f"<p>Performance on the {html.escape(label)} rows:</p>")
            parts.append(evaluation._html_block(hide_n=hide_n, hide_outcomes=hide_outcomes))
        return f"<div>{''.join(parts)}</div>"


@overload
def develop(
    spec: Problem,
    source: CdmDatabase | PredictionData,
    *,
    covariates: Covariates | None = ...,
    estimator: Estimator | None = ...,
    preprocessing: Sequence[PreprocessingStep] | None = ...,
    split: Split | None = ...,
    tuning: Tuning | None = ...,
    horizons: Sequence[int] | None = ...,
    extra_metrics: Sequence[Metric] = ...,
    subgroups: Sequence[Subgroup] | None = ...,
    confidence_level: float | None = ...,
    bootstrap_samples: int | None = ...,
    ci: CiMethod | None = ...,
    detail: EvaluationDetail | None = ...,
    max_persons: int | None = ...,
    max_outcomes: int | None = ...,
    seed: int | None = ...,
    name: str | None = ...,
    threads: int = ...,
    cache: str | os.PathLike[str] | None = ...,
) -> DevelopmentResult: ...
@overload
def develop(
    spec: Analysis,
    source: CdmDatabase | PredictionData,
    *,
    threads: int = ...,
    cache: str | os.PathLike[str] | None = ...,
) -> DevelopmentResult: ...
def develop(
    spec: Problem | Analysis,
    source: CdmDatabase | PredictionData,
    *,
    covariates: Covariates | None = None,
    estimator: Estimator | None = None,
    preprocessing: Sequence[PreprocessingStep] | None = None,
    split: Split | None = None,
    tuning: Tuning | None = None,
    horizons: Sequence[int] | None = None,
    extra_metrics: Sequence[Metric] = (),
    subgroups: Sequence[Subgroup] | None = None,
    confidence_level: float | None = None,
    bootstrap_samples: int | None = None,
    ci: CiMethod | None = None,
    detail: EvaluationDetail | None = None,
    max_persons: int | None = None,
    max_outcomes: int | None = None,
    seed: int | None = None,
    name: str | None = None,
    threads: int = 1,
    cache: str | os.PathLike[str] | None = None,
) -> DevelopmentResult:
    """Develop and internally validate a model for one problem.

    This is ``extract``, ``split``, ``diagnose`` (with the partition), ``fit``,
    ``predict`` and ``evaluate`` called in order with the same options. Every option has
    a default, so a problem and a database (or pre-extracted `PredictionData`) are
    enough. Give either a problem with options, or a complete `Analysis` (for
    example one read from a file).

    It warns for each failed diagnostic check, and when more than 5% of the population
    has incomplete follow-up under the ``"keep"`` rule.

    Args:
        spec: The prediction problem, or a complete analysis.
        source: The database to extract from, or pre-extracted `PredictionData`
            (such as from `extract`, `PredictionData.from_csr`, or
            `PredictionData.load`).
        covariates: What to extract (database only). Defaults to `Covariates.default`.
        estimator: The model specification. Defaults to ``LogisticRegression()``, a
            lasso.
        preprocessing: Steps before the model. Defaults to the estimator's own; a list
            given here replaces them.
        split: How to divide the population. Defaults to ``Split()``.
        tuning: How to search hyperparameters. Defaults to ``Tuning()``.
        horizons: For survival models, the horizons at which to evaluate, in days at
            risk counted from the first day at risk.
        extra_metrics: Metrics of your own to compute alongside the standard ones.
        subgroups: Subgroups to report discrimination and calibration for, or ``None``
            for ``evaluate``'s default (``("sex", "age_group")``).
        confidence_level: Coverage of confidence intervals (for example ``0.95``).
        bootstrap_samples: Number of bootstrap samples for ``"cv"`` and ``"test"``
            evaluations, or ``None`` for ``evaluate``'s default (``1000``). ``0`` turns
            intervals off.
        ci: Confidence-interval method for ``"cv"`` and ``"test"`` evaluations
            (``"bootstrap"``, ``"analytical"``, or ``"none"``), or ``None`` for
            ``evaluate``'s default.
        detail: Level of evaluation output: ``"full"`` (default) computes calibration
            curves and threshold tables; ``"metrics_only"`` skips them for fast
            large-scale benchmarks.
        max_persons: Develop on a random sample of at most this many people from the
            target cohort (database only). Cannot be combined with ``max_outcomes``.
        max_outcomes: Develop on a prevalence-preserving outcome-aware subsample of at
            most this many outcome-positive entries, drawn by person before covariate
            extraction (database only). Cannot be combined with ``max_persons``.
        seed: The seed everything random derives from. Defaults to ``0`` when ``spec`` is
            a `Problem` (must be omitted when ``spec`` is an `Analysis`).
        name: Optional label for the analysis in reports (must be omitted when ``spec``
            is an `Analysis`).
        threads: Number of threads to use.
        cache: Directory for cached extractions (database only), usually a folder inside
            the study's folder. It holds patient-level data. ``None`` caches nothing.

    Returns:
        The model, its performance, and every intermediate artifact.

    Raises:
        SpecError: If a covariate window overlaps the time-at-risk, or if extraction-only
            options are given with `PredictionData`.
        CohortError: If a cohort is missing or empty.
        DataError: If nobody in the population has the outcome.

    Example:
        >>> import prognos as pg
        >>> cdm = pg.eunomia()  # doctest: +SKIP
        >>> problem = pg.Problem(
        ...     target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
        ... )
        >>> result = pg.develop(problem, cdm)  # doctest: +SKIP
        >>> result.evaluation["test"].metric("auroc")  # doctest: +SKIP
    """
    expect(spec, (Problem, Analysis), function="develop", argument="spec")
    expect(source, (CdmDatabase, PredictionData), function="develop", argument="source")
    expect_count(threads, function="develop", argument="threads")
    t_dev0 = time.perf_counter()
    if isinstance(spec, Analysis):
        given = {
            "covariates": covariates,
            "estimator": estimator,
            "preprocessing": preprocessing,
            "split": split,
            "tuning": tuning,
            "horizons": horizons,
            "subgroups": subgroups,
            "confidence_level": confidence_level,
            "bootstrap_samples": bootstrap_samples,
            "ci": ci,
            "detail": detail,
            "max_persons": max_persons,
            "max_outcomes": max_outcomes,
            "name": name,
        }
        extra = sorted(key for key, value in given.items() if value is not None)
        if extra or extra_metrics or seed is not None:
            raise SpecError(
                message(
                    "Options were given together with a complete analysis.",
                    "An Analysis already holds every option, so it is unclear which should win.",
                    "Set the options on the Analysis, or pass a Problem with options.",
                    extra or ("seed" if seed is not None else "extra_metrics"),
                )
            )
        analysis = spec
    else:
        analysis = Analysis(
            problem=spec,
            covariates=covariates,
            estimator=estimator,
            preprocessing=preprocessing,
            split=split,
            tuning=tuning,
            horizons=horizons,
            extra_metrics=extra_metrics,
            subgroups=subgroups,
            confidence_level=0.95 if confidence_level is None else confidence_level,
            bootstrap_samples=bootstrap_samples,
            ci=ci,
            detail="full" if detail is None else detail,
            max_persons=max_persons,
            max_outcomes=max_outcomes,
            seed=0 if seed is None else seed,
            name=name,
        )

    if isinstance(source, PredictionData):
        db_only = sorted(
            name
            for name, val in (
                ("covariates", covariates),
                ("max_persons", max_persons),
                ("max_outcomes", max_outcomes),
                ("cache", cache),
            )
            if val is not None
        )
        if isinstance(spec, Analysis):
            if analysis.max_persons is not None:
                db_only.append("analysis.max_persons")
            if analysis.max_outcomes is not None:
                db_only.append("analysis.max_outcomes")
        if db_only:
            raise SpecError(
                message(
                    f"Extraction options {db_only} do not apply to pre-extracted PredictionData.",
                    "The population and covariates are already extracted in source.",
                    "Leave those options out, or pass a CdmDatabase instead of PredictionData.",
                    db_only,
                )
            )
        if analysis.problem != source.problem:
            raise DataError(
                message(
                    "The Problem does not match source.problem.",
                    "Pre-extracted PredictionData was labelled for its own Problem.",
                    "Pass data.problem (or an Analysis with problem=data.problem), or extract "
                    "fresh data from a database.",
                    {"spec": analysis.problem, "source": source.problem},
                )
            )
        filled = _filled(analysis)
        if analysis.covariates is None:
            filled = dataclasses.replace(filled, covariates=source.covariates)
        elif source.covariates.analyses and spec_hash(analysis.covariates) != spec_hash(
            source.covariates
        ):
            raise DataError(
                message(
                    "The Analysis covariates do not match source.covariates.",
                    "Pre-extracted PredictionData already holds its own covariates.",
                    "Leave covariates=None on Analysis, or extract with matching covariates.",
                    analysis.covariates,
                )
            )
        data = source
    else:
        source._require_open()
        filled = _filled(analysis)
        data = extract(
            filled.problem,
            source,
            covariates=filled.covariates,
            max_persons=filled.max_persons,
            max_outcomes=filled.max_outcomes,
            seed=filled.seed,
            cache=cache,
        )
    _warn_about_follow_up(data, filled)
    result = _develop_on(filled, data, threads=threads, stage=["split"], stacklevel=3)
    label = filled.name or filled.problem.name or "analysis"
    logger.info(
        "Developed %s (%s) in %.1fs",
        label,
        result.model._family(),
        time.perf_counter() - t_dev0,
    )
    return result


def _filled(analysis: Analysis) -> Analysis:
    """Return the analysis with every ``None`` default filled in, as a result records it."""
    chosen = LogisticRegression() if analysis.estimator is None else analysis.estimator
    return dataclasses.replace(
        analysis,
        covariates=Covariates.default() if analysis.covariates is None else analysis.covariates,
        estimator=chosen,
        preprocessing=tuple(chosen.default_preprocessing())
        if analysis.preprocessing is None
        else analysis.preprocessing,
        split=Split() if analysis.split is None else analysis.split,
        tuning=Tuning() if analysis.tuning is None else analysis.tuning,
    )


def _develop_on(
    filled: Analysis,
    data: PredictionData,
    *,
    threads: int,
    stage: list[str],
    stacklevel: int,
    prepared: PreparedSplit | None = None,
    test_set: PreparedTestSet | None = None,
    precomputed_diagnostics: Diagnostics | None = None,
    partition: Partition | None = None,
    compute_covariate_summary: bool = True,
    evaluate_labels: Sequence[str] | None = None,
) -> DevelopmentResult:
    """Develop a filled-in analysis on extracted data: everything after ``extract``.

    ``stage[0]`` names the step that is running, so that `run` can say where an
    analysis failed. ``stacklevel`` makes warnings point at the user's call.
    """
    assert filled.estimator is not None and filled.split is not None
    assert filled.preprocessing is not None and filled.tuning is not None
    stage[0] = "split"
    if prepared is not None:
        used_partition = prepared.partition
    elif partition is not None:
        used_partition = partition
    else:
        used_partition = make_partition(data, filled.split, seed=filled.seed)
    stage[0] = "diagnose"
    if precomputed_diagnostics is not None:
        diagnostics = precomputed_diagnostics
    else:
        diagnostics = diagnose_for_outcome(
            data,
            used_partition,
            preprocessing=filled.preprocessing,
            outcome_type=filled.estimator.outcome_type,
            n_post_preprocessing=(
                None if prepared is None else prepared.n_covariates_after_preprocessing
            ),
        )
    for check in diagnostics.checks:
        if check.status == "fail":
            warnings.warn(f"Design check {check.id} failed: {check.message}", stacklevel=stacklevel)
    stage[0] = "fit"
    import prognos._analysis as _pkg

    if prepared is not None:
        with _prepared_fit_options(
            skip_mismatch_check=True,
            compute_covariate_summary=compute_covariate_summary,
        ):
            model = _pkg.fit(
                filled.estimator,
                prepared,
                tuning=filled.tuning,
                horizons=filled.horizons,
                seed=filled.seed,
                threads=threads,
            )
    else:
        model = _pkg.fit(
            filled.estimator,
            data,
            used_partition,
            preprocessing=filled.preprocessing,
            tuning=filled.tuning,
            horizons=filled.horizons,
            seed=filled.seed,
            threads=threads,
        )

    stage[0] = "predict"
    wanted_labels = None if evaluate_labels is None else frozenset(evaluate_labels)
    predictions: dict[Label, Predictions] = {}
    if wanted_labels is None or "train" in wanted_labels:
        if prepared is not None:
            predictions["train"] = prepared._predict_train(model, horizons=filled.horizons)
        else:
            predictions["train"] = predict(model, data, rows=used_partition.train, label="train")
    if model.cv_predictions is not None and (wanted_labels is None or "cv" in wanted_labels):
        predictions["cv"] = model.cv_predictions
    if len(used_partition.test) and (wanted_labels is None or "test" in wanted_labels):
        active_test = (
            test_set if test_set is not None else (None if prepared is None else prepared.test_set)
        )
        if active_test is not None:
            predictions["test"] = active_test.predict(model, horizons=filled.horizons, label="test")
        else:
            predictions["test"] = predict(model, data, rows=used_partition.test, label="test")
    stage[0] = "evaluate"
    common_eval: dict[str, Any] = {
        "extra_metrics": filled.extra_metrics,
        "confidence_level": filled.confidence_level,
        "detail": filled.detail,
        "seed": filled.seed,
    }
    if filled.subgroups is not None:
        common_eval["subgroups"] = filled.subgroups
    evaluation: dict[Label, Evaluation] = {}
    for label, rows in predictions.items():
        if label == "train":
            evaluation[label] = evaluate(rows, bootstrap_samples=0, ci="none", **common_eval)
        else:
            eval_kwargs = dict(common_eval)
            if filled.bootstrap_samples is not None:
                eval_kwargs["bootstrap_samples"] = filled.bootstrap_samples
            if filled.ci is not None:
                eval_kwargs["ci"] = filled.ci
            evaluation[label] = evaluate(rows, **eval_kwargs)
    if "test" in evaluation:
        # The test set's counts travel with its performance: Model.save writes the
        # performance only when they are known and allowed (ADR 0011).
        test = evaluation["test"]
        model = model._replace(
            development=dataclasses.replace(
                model.development,
                performance=test.metrics,
                test_n=test.n,
                test_n_outcomes=test.n_outcomes,
                _test_horizon_counts=_horizon_totals(test)
                if test.outcome_type == "survival"
                else None,
            )
        )
    return DevelopmentResult._create(
        analysis=filled,
        model=model,
        evaluation=evaluation,
        diagnostics=diagnostics,
        data=data,
        partition=used_partition,
        predictions=predictions,
        provenance=capture_provenance(
            spec_hash=spec_hash(filled), source=data.source, seed=filled.seed
        ),
    )


def _warn_about_follow_up(data: PredictionData, filled: Analysis, *, stacklevel: int = 3) -> None:
    """Warn when a binary model keeps many people with incomplete follow-up."""
    import pyarrow.compute as pc

    if filled.estimator is not None and type(filled.estimator).outcome_type == "survival":
        return
    if data.problem.incomplete_follow_up != "keep" or data.population.num_rows == 0:
        return
    total = data.population.num_rows
    n_complete = int(pc.sum(data.population.column("follow_up_complete")).as_py() or 0)
    incomplete = total - n_complete
    share = incomplete / total
    if share > 0.05:
        if 0 < incomplete < 5 or 0 < n_complete < 5:
            lead = (
                "More than 5% of the population (exact count suppressed) is not observed "
                "for the whole time-at-risk. "
            )
        else:
            lead = (
                f"{share:.1%} of the population ({incomplete} of {total} entries) is not "
                "observed for the whole time-at-risk. "
            )
        warnings.warn(
            lead + "Under the follow-up rule 'keep', an outcome that was not observed counts as no "
            "outcome, so a binary model under-estimates risk for people who left alive. "
            "Consider a time-to-event model such as CoxRegression, or a shorter time-at-risk.",
            stacklevel=stacklevel,
        )
