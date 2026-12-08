"""Study specifications, study persistence and combined study results."""

from __future__ import annotations

import dataclasses
import datetime as _dt
import html
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

from prognos._analysis.development import Analysis, DevelopmentResult, logger
from prognos._codec import decode, encode, spec_hash
from prognos._errors import (
    DataError,
    SpecError,
    check_format,
    check_int,
    check_optional_date,
    check_sequence,
    expect_count,
    expect_path,
    fail_field,
    is_int,
    message,
)
from prognos._evaluation import (
    CiMethod,
    Evaluation,
    EvaluationDetail,
    MetricName,
    Subgroup,
    _check_arguments,
    validate_extra_metrics,
)
from prognos._model import Label, Model, _validate_requested_horizons
from prognos._problem import Cohort, Problem
from prognos._seeds import derive_seed
from prognos._split import Split
from prognos._tuning import Tuning
from prognos._validation import ValidationResult
from prognos.covariates import Covariates
from prognos.extend import Estimator, Metric
from prognos.models import LogisticRegression
from prognos.preprocessing import PreprocessingStep

if TYPE_CHECKING:
    import pyarrow as pa
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from prognos._ledger import StudyLedger


@dataclass(frozen=True, slots=True, kw_only=True)
class LedgerStorage:
    """Storage configuration for lock-free Parquet ledger runs in `prognos.run`.

    Instead of creating one subdirectory per analysis, `prognos.run` with
    ``storage=LedgerStorage()`` streams results into atomic Parquet shards under
    ``<output>/ledger/shards/`` queried via DuckDB, deduplicating covariate references
    across compact saved models.

    Attributes:
        models: Model persistence policy: ``"compact"`` (deduplicated covariate references
            and empty covariate summary), ``"full"`` (standard `Model.save` directories),
            or ``"none"`` (skip saving models).
        predictions: Whether to keep patient-level prediction tables (currently unused by
            compact ledger runs; reserved for opt-in local debugging).
        keep_in_memory: When ``False`` (default), returns a lazy ledger-backed `StudyResult`
            with O(1) RAM overhead. Set ``True`` only for small studies where you want eager
            ``DevelopmentResult`` objects in ``StudyResult.developments``.
        on_changed: Behavior when an existing ``run_id`` in the ledger has a different input
            fingerprint: ``"stop"`` (raise `DataError`), ``"archive"`` or ``"rerun"``
            (re-run and supersede with a newer timestamp).
        evaluate_labels: Subset of evaluation labels to compute (e.g. ``("test",)`` to skip
            ``"train"`` and ``"cv"`` evaluations on large sweeps), or ``None`` for all labels.
        flush_every: Number of completed runs buffered per shard before an atomic Parquet flush.
    """

    models: Literal["full", "compact", "none"] = "compact"
    predictions: bool = False
    keep_in_memory: bool = False
    on_changed: Literal["stop", "archive", "rerun"] = "stop"
    evaluate_labels: tuple[Literal["train", "cv", "test"], ...] | None = None
    flush_every: int = 25

    def __post_init__(self) -> None:
        if self.models not in ("full", "compact", "none"):
            fail_field(
                "LedgerStorage",
                "models",
                "must be 'full', 'compact', or 'none'",
                "Controls whether and how fitted models are stored on disk.",
                "Pass 'compact', 'full', or 'none'.",
                self.models,
            )
        if not isinstance(self.predictions, bool):
            fail_field(
                "LedgerStorage",
                "predictions",
                "must be True or False",
                "Controls whether patient-level predictions are stored.",
                "Pass a bool.",
                self.predictions,
            )
        if not isinstance(self.keep_in_memory, bool):
            fail_field(
                "LedgerStorage",
                "keep_in_memory",
                "must be True or False",
                "Controls whether StudyResult retains DevelopmentResult objects in memory.",
                "Pass False for large studies, or True for small interactive runs.",
                self.keep_in_memory,
            )
        if self.on_changed not in ("stop", "archive", "rerun"):
            fail_field(
                "LedgerStorage",
                "on_changed",
                "must be 'stop', 'archive', or 'rerun'",
                "Controls how resume handles changed cohort fingerprints.",
                "Pass 'stop', 'archive', or 'rerun'.",
                self.on_changed,
            )
        if self.evaluate_labels is not None:
            valid = {"train", "cv", "test"}
            if isinstance(self.evaluate_labels, (str, bytes)) or not isinstance(
                self.evaluate_labels, Sequence
            ):
                fail_field(
                    "LedgerStorage",
                    "evaluate_labels",
                    "must be a sequence of 'train', 'cv', 'test', or None",
                    "Specifies which evaluation splits to compute.",
                    "Pass e.g. ('test',) or None.",
                    self.evaluate_labels,
                )
            labels = tuple(self.evaluate_labels)
            if not labels or any(lbl not in valid for lbl in labels):
                fail_field(
                    "LedgerStorage",
                    "evaluate_labels",
                    "must be a non-empty subset of ('train', 'cv', 'test')",
                    "Specifies which evaluation splits to compute.",
                    "Pass e.g. ('test',) or ('cv', 'test').",
                    labels,
                )
            object.__setattr__(self, "evaluate_labels", labels)
        check_int("LedgerStorage", "flush_every", self.flush_every, minimum=1)


@dataclass(frozen=True, slots=True, kw_only=True)
class Execution:
    """Execution configuration for parallel `spawn` workers and two-phase HPC sharding.

    Attributes:
        mode: ``"full"`` (default: extract and fit), ``"extract_only"`` (populate
            ``output/cache`` from the database and stop), or ``"cache_only"`` (fit purely
            from ``output/cache`` with no database connection).
        workers: Number of ``spawn`` worker processes for parallel fitting (default ``1``).
        threads_per_worker: Thread cap applied to BLAS, Rayon, Arrow, and Torch inside each
            worker process (default ``1``).
        shard: Optional ``(shard_index, total_shards)`` with ``1 <= shard_index <= total_shards``
            to deterministically partition work across independent HPC jobs.
        gpu_workers: Maximum concurrent GPU workers when running Torch estimators (default ``1``).
    """

    mode: Literal["full", "extract_only", "cache_only"] = "full"
    workers: int = 1
    threads_per_worker: int = 1
    shard: tuple[int, int] | None = None
    gpu_workers: int = 1

    def __post_init__(self) -> None:
        if self.mode not in ("full", "extract_only", "cache_only"):
            fail_field(
                "Execution",
                "mode",
                "must be 'full', 'extract_only', or 'cache_only'",
                "Controls whether run extracts from the database, fits from cache, or both.",
                "Pass 'full', 'extract_only', or 'cache_only'.",
                self.mode,
            )
        check_int("Execution", "workers", self.workers, minimum=1)
        check_int("Execution", "threads_per_worker", self.threads_per_worker, minimum=1)
        check_int("Execution", "gpu_workers", self.gpu_workers, minimum=1)
        if self.shard is not None:
            if (
                not isinstance(self.shard, tuple)
                or len(self.shard) != 2
                or not is_int(self.shard[0])
                or not is_int(self.shard[1])
                or self.shard[1] < 1
                or self.shard[0] < 1
                or self.shard[0] > self.shard[1]
            ):
                fail_field(
                    "Execution",
                    "shard",
                    "must be a (k, n) tuple with 1 <= k <= n",
                    "Shards are 1-indexed out of n total shards (e.g. (1, 8)).",
                    "Pass (shard_index, total_shards) with 1 <= shard_index <= total_shards.",
                    self.shard,
                )


_MAX_DISPLAY_ROWS = 25


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelValidation:
    """A request, inside a study, to validate an existing model at each site.

    Args:
        model: The model, or the path of a saved model. `Study.save` copies it
            into the study directory.
        target: The target cohort at the site. ``None`` uses the model's own.
        outcome: The outcome cohort at the site. ``None`` uses the model's own.
        horizons: For survival models, the horizons at which to evaluate, in days at
            risk counted from the first day at risk. ``None`` uses the model's. A
            binary model has no other horizons: giving them is refused when the
            validation is built from a loaded model, and by `check` and
            `run` when the model is a path.
        recalibrate: Also recalibrate, and report the recalibrated performance in
            ``ValidationResult.recalibration``. ``"intercept"`` or ``"slope"`` is the
            method (see `recalibrate`); ``True`` means ``"slope"``. A
            recalibration that cannot be fitted (with ``"slope"``, when everyone has
            the same risk) does not lose the validation: `run` keeps the
            validation and records the recalibration in ``StudyResult.failures``
            with the stage ``"recalibrate"``.
        start_date: Optional inclusive ISO date (``"YYYY-MM-DD"``) or ``datetime.date``
            restricting the earliest index date at validation sites. ``None`` imposes no
            lower calendar bound (does not inherit the development model's accrual dates).
        end_date: Optional inclusive ISO date or ``datetime.date`` restricting the latest
            index date at validation sites. ``None`` imposes no upper calendar bound.
        extra_metrics: Optional extra metrics passed to `validate`.
        subgroups: Optional subgroups passed to `validate` (for example
            ``("sex", "age_group", "index_year")``).
        confidence_level: Optional confidence level passed to `validate`.
        bootstrap_samples: Optional bootstrap resample count passed to `validate`.
        seed: Optional random seed passed to `validate`.
        name: A label for reports.

    Raises:
        SpecError: If ``recalibrate`` is not ``True``, ``False``, ``"intercept"`` or
            ``"slope"``, or ``horizons`` are given for a loaded binary model.
    """

    model: Model | str | os.PathLike[str]
    target: Cohort | None = None
    outcome: Cohort | None = None
    horizons: Sequence[int] | None = None
    recalibrate: bool | Literal["intercept", "slope"] = False
    start_date: str | _dt.date | None = None
    end_date: str | _dt.date | None = None
    extra_metrics: Sequence[Metric] | None = None
    subgroups: Sequence[Subgroup] | None = None
    confidence_level: float | None = None
    bootstrap_samples: int | None = None
    seed: int | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, (Model, str, os.PathLike)):
            fail_field(
                "ModelValidation",
                "model",
                "must be a Model or a path to a saved model directory",
                "A validation runs an existing model at each site.",
                "Pass a fitted Model or the path written by Model.save().",
                type(self.model).__name__,
            )
        if self.target is not None and not isinstance(self.target, Cohort):
            fail_field(
                "ModelValidation",
                "target",
                "must be a Cohort or None",
                "The target cohort identifies the people to predict for.",
                "Wrap the cohort id in Cohort(id), or omit target to use the model's.",
                self.target,
            )
        if self.outcome is not None and not isinstance(self.outcome, Cohort):
            fail_field(
                "ModelValidation",
                "outcome",
                "must be a Cohort or None",
                "The outcome cohort identifies the event to evaluate against.",
                "Wrap the cohort id in Cohort(id), or omit outcome to use the model's.",
                self.outcome,
            )
        if self.name is not None and (not isinstance(self.name, str) or not self.name.strip()):
            fail_field(
                "ModelValidation",
                "name",
                "must be a non-empty string or None",
                "It labels this validation in reports and study tables.",
                "Pass a short non-empty name, or leave name as None.",
                self.name,
            )
        if not (isinstance(self.recalibrate, bool) or self.recalibrate in ("intercept", "slope")):
            fail_field(
                "ModelValidation",
                "recalibrate",
                "must be True, False, 'intercept' or 'slope'",
                "It says whether to recalibrate the model at each site, and with which "
                "method; True means 'slope'.",
                "Pass recalibrate='intercept' for a points score, or True.",
                self.recalibrate,
            )
        if self.horizons is not None:
            if (
                isinstance(self.horizons, (str, bytes))
                or not isinstance(self.horizons, Sequence)
                or not self.horizons
            ):
                fail_field(
                    "ModelValidation",
                    "horizons",
                    "must be a non-empty sequence of positive whole numbers",
                    "Horizons are increasing days at risk counted from day 1.",
                    "Pass horizons such as [365, 730], or leave horizons out.",
                    self.horizons,
                )
            bad = [h for h in self.horizons if not is_int(h) or int(h) < 1]
            if bad:
                fail_field(
                    "ModelValidation",
                    "horizons",
                    "must hold whole numbers of days at risk from 1",
                    "Horizon h means by the end of the h-th day at risk, the first day at risk "
                    "being day 1.",
                    "Pass positive whole numbers of days.",
                    bad,
                )
            object.__setattr__(
                self,
                "horizons",
                tuple(sorted({int(h) for h in self.horizons if isinstance(h, int)})),
            )
        resolved_start = check_optional_date("ModelValidation", "start_date", self.start_date)
        resolved_end = check_optional_date("ModelValidation", "end_date", self.end_date)
        if (
            resolved_start is not None
            and resolved_end is not None
            and resolved_end < resolved_start
        ):
            raise SpecError(
                message(
                    f"ModelValidation.end_date ({resolved_end}) is before start_date "
                    f"({resolved_start}).",
                    "The study period must include at least one calendar day.",
                    "Set end_date on or after start_date, or leave one unset.",
                    {"start_date": resolved_start, "end_date": resolved_end},
                )
            )
        object.__setattr__(self, "start_date", resolved_start)
        object.__setattr__(self, "end_date", resolved_end)
        if self.extra_metrics is not None:
            metrics = check_sequence(
                "ModelValidation", "extra_metrics", self.extra_metrics, empty=True
            )
            object.__setattr__(self, "extra_metrics", validate_extra_metrics(metrics))
        if (
            self.subgroups is not None
            or self.confidence_level is not None
            or self.bootstrap_samples is not None
        ):
            eval_subgroups: Sequence[Subgroup] = (
                ("sex", "age_group") if self.subgroups is None else self.subgroups
            )
            eval_conf = 0.95 if self.confidence_level is None else self.confidence_level
            eval_boot = 1000 if self.bootstrap_samples is None else self.bootstrap_samples
            _check_arguments(eval_subgroups, (), eval_conf, eval_boot)
            if self.subgroups is not None:
                object.__setattr__(self, "subgroups", tuple(self.subgroups))
        if self.seed is not None:
            expect_count(self.seed, function="ModelValidation", argument="seed", minimum=0)
        if isinstance(self.model, Model):
            _check_request_horizons(self, self.model)


def _check_request_horizons(request: ModelValidation, model: Model) -> None:
    """Check validation horizons against the model and its follow-up.

    ``validate`` refuses invalid horizons too, but only at the site after extracting; a
    study checks them when the model is known: when the request is built from a loaded
    model, in `Study.save`, and in `check` and `run`.

    Raises:
        SpecError: If ``request.horizons`` differ from a binary model's or hold invalid values.
        DataError: If a survival horizon lies outside the time-at-risk or baseline hazard.
    """
    if request.horizons is None:
        if model.outcome_type == "survival" and not model.horizons:
            fail_field(
                "ModelValidation",
                "horizons",
                "must be given for a survival model whose time-at-risk ends on the cohort end",
                "When the time-at-risk ends on cohort exit, the model has no default horizons.",
                "Pass horizons on ModelValidation, such as horizons=[365].",
                request.horizons,
            )
        if model.outcome_type == "survival" and model.horizons:
            baseline = getattr(model.fitted_estimator, "baseline", None)
            if baseline is not None:
                baseline.at(model.horizons)
            else:
                max_day = getattr(model.fitted_estimator, "max_day", None)
                if isinstance(max_day, int) and not isinstance(max_day, bool):
                    beyond = [h for h in model.horizons if h > max_day]
                    if beyond:
                        raise DataError(
                            message(
                                f"Horizon(s) {beyond} exceed the fitted follow-up range "
                                f"[1, {max_day}].",
                                f"The model was fitted on follow-up up to day {max_day}.",
                                f"Request horizons up to {max_day} days at risk.",
                                beyond,
                            )
                        )
        return
    if model.outcome_type == "binary":
        if isinstance(request.horizons, (str, bytes)) or tuple(request.horizons) != tuple(
            model.horizons
        ):
            fail_field(
                "ModelValidation",
                "horizons",
                "must be left out for a binary model",
                "A binary model gives one risk, for the whole time-at-risk; it has no risk at "
                "other days.",
                "Leave horizons out, or validate a survival model.",
                request.horizons,
            )
        return
    used = _validate_requested_horizons("survival", model.problem, request.horizons)
    baseline = getattr(model.fitted_estimator, "baseline", None)
    if baseline is not None:
        baseline.at(used)
    else:
        max_day = getattr(model.fitted_estimator, "max_day", None)
        if isinstance(max_day, int) and not isinstance(max_day, bool):
            beyond = [h for h in used if h > max_day]
            if beyond:
                raise DataError(
                    message(
                        f"Horizon(s) {beyond} exceed the fitted follow-up range [1, {max_day}].",
                        f"The model was fitted on follow-up up to day {max_day}.",
                        f"Request horizons up to {max_day} days at risk.",
                        beyond,
                    )
                )


def _recalibration_method(request: ModelValidation) -> Literal["intercept", "slope"] | None:
    """Return the method a validation request recalibrates with, or ``None`` for none."""
    if request.recalibrate is False:
        return None
    if request.recalibrate is True:
        return "slope"
    return request.recalibrate


def _recalibrate_identity(request: ModelValidation) -> bool | str:
    """Return ``recalibrate`` as the study identity and the validation key record it.

    ``True`` and ``"slope"`` ask for the same thing and are recorded alike, as ``True``,
    so the identity of a study written before the method could be chosen is unchanged.
    """
    method = _recalibration_method(request)
    return False if method is None else True if method == "slope" else method


def _not_fittable(analysis: Analysis) -> str | None:
    """Return why this version of prognos cannot fit an analysis, or ``None``.

    Catches unimplemented stub estimators or estimators that do not implement ``fit``.
    Nothing is fitted to find out.
    """
    from prognos.extend import _not_built

    estimator = analysis.estimator or LogisticRegression()
    kind = type(estimator)
    if kind.fit is Estimator.fit:
        return _not_built(estimator, "fitted", "fit")
    return None


class _FactorizedAnalyses(Sequence[Analysis]):
    """Lazy Cartesian product of study factors holding O(sum) memory for O(product) analyses.

    Validates all unique factor combinations up front while materializing individual
    `Analysis` objects on demand so 50k-model learning-curve studies take milliseconds and
    a few kilobytes of RAM.
    """

    __slots__ = (
        "_bootstrap_samples",
        "_ci",
        "_confidence_level",
        "_covariates",
        "_detail",
        "_estimators",
        "_extra_metrics",
        "_horizons",
        "_include_cov_label",
        "_max_outcomes",
        "_max_persons",
        "_preprocessing",
        "_problems",
        "_seeds",
        "_splits",
        "_subgroups",
        "_tuning",
    )

    def __init__(
        self,
        *,
        problems: tuple[Problem, ...],
        estimators: tuple[tuple[str, Estimator], ...],
        covariates: tuple[tuple[str, Covariates | None], ...],
        include_cov_label: bool,
        splits: tuple[tuple[str, Split | None], ...],
        preprocessing: tuple[PreprocessingStep, ...] | None,
        tuning: Tuning | None,
        horizons: tuple[int, ...] | None,
        extra_metrics: tuple[Metric, ...],
        subgroups: tuple[Subgroup, ...] | None,
        confidence_level: float,
        bootstrap_samples: int | None,
        ci: CiMethod | None = None,
        detail: EvaluationDetail = "full",
        max_persons: int | None,
        max_outcomes: int | None,
        seed: int = 0,
        seeds: tuple[int, ...] | None = None,
    ) -> None:
        self._problems = problems
        self._estimators = estimators
        self._covariates = covariates
        self._include_cov_label = include_cov_label
        self._splits = splits
        self._preprocessing = preprocessing
        self._tuning = tuning
        self._horizons = horizons
        self._extra_metrics = extra_metrics
        self._subgroups = subgroups
        self._confidence_level = confidence_level
        self._bootstrap_samples = bootstrap_samples
        self._ci = ci
        self._detail = detail
        self._max_persons = max_persons
        self._max_outcomes = max_outcomes
        self._seeds = (seed,) if seeds is None else seeds
        # Validate every unique (problem, estimator, covariate_set), split, and seed once upfront
        first_split = splits[0][1]
        first_seed = self._seeds[0]
        for p, problem in enumerate(problems, start=1):
            for est_label, estimator in estimators:
                for cov_label, covariate_set in covariates:
                    self._build(
                        p,
                        problem,
                        "",
                        first_split,
                        first_seed,
                        est_label,
                        estimator,
                        cov_label,
                        covariate_set,
                    )
        if len(splits) > 1 and problems and estimators and covariates:
            p0 = problems[0]
            el0, e0 = estimators[0]
            cl0, c0 = covariates[0]
            for s_label, sp in splits[1:]:
                self._build(1, p0, s_label, sp, first_seed, el0, e0, cl0, c0)
        if len(self._seeds) > 1 and problems and estimators and covariates:
            p0 = problems[0]
            el0, e0 = estimators[0]
            cl0, c0 = covariates[0]
            for extra_seed in self._seeds[1:]:
                self._build(1, p0, "", first_split, extra_seed, el0, e0, cl0, c0)

    def _build(
        self,
        p_idx: int,
        problem: Problem,
        split_label: str,
        split: Split | None,
        seed: int,
        est_label: str,
        estimator: Estimator,
        cov_label: str,
        covariate_set: Covariates | None,
    ) -> Analysis:
        parts = [problem.name or str(p_idx)]
        if split_label:
            parts.append(split_label)
        if len(self._seeds) > 1:
            parts.append(f"seed{seed}")
        parts.append(est_label)
        if self._include_cov_label:
            parts.append(cov_label)
        return Analysis(
            problem=problem,
            covariates=covariate_set,
            estimator=estimator,
            preprocessing=self._preprocessing,
            split=split,
            tuning=self._tuning,
            horizons=self._horizons,
            extra_metrics=self._extra_metrics,
            subgroups=self._subgroups,
            confidence_level=self._confidence_level,
            bootstrap_samples=self._bootstrap_samples,
            ci=self._ci,
            detail=self._detail,
            max_persons=self._max_persons,
            max_outcomes=self._max_outcomes,
            seed=seed,
            name="/".join(parts),
        )

    def __len__(self) -> int:
        return (
            len(self._problems)
            * len(self._splits)
            * len(self._seeds)
            * len(self._estimators)
            * len(self._covariates)
        )

    @overload
    def __getitem__(self, index: int) -> Analysis: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[Analysis, ...]: ...

    def __getitem__(self, index: int | slice) -> Analysis | tuple[Analysis, ...]:
        total = len(self)
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(total)))
        if index < 0:
            index += total
        if not 0 <= index < total:
            raise IndexError("Factorized analyses index out of range")
        n_cov = len(self._covariates)
        n_est = len(self._estimators)
        n_seed = len(self._seeds)
        n_sp = len(self._splits)
        c_i = index % n_cov
        rem = index // n_cov
        e_i = rem % n_est
        rem //= n_est
        sd_i = rem % n_seed
        rem //= n_seed
        s_i = rem % n_sp
        p_i = rem // n_sp
        problem = self._problems[p_i]
        s_label, sp = self._splits[s_i]
        seed = self._seeds[sd_i]
        e_label, est = self._estimators[e_i]
        c_label, cov = self._covariates[c_i]
        return self._build(p_i + 1, problem, s_label, sp, seed, e_label, est, c_label, cov)

    def __iter__(self) -> Iterator[Analysis]:
        for p_idx, problem in enumerate(self._problems, start=1):
            for s_label, sp in self._splits:
                for seed in self._seeds:
                    for e_label, est in self._estimators:
                        for c_label, cov in self._covariates:
                            yield self._build(
                                p_idx, problem, s_label, sp, seed, e_label, est, c_label, cov
                            )

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _FactorizedAnalyses):
            return (
                self._problems == other._problems
                and self._splits == other._splits
                and self._seeds == other._seeds
                and self._estimators == other._estimators
                and self._covariates == other._covariates
                and self._include_cov_label == other._include_cov_label
                and self._preprocessing == other._preprocessing
                and self._tuning == other._tuning
                and self._horizons == other._horizons
                and self._extra_metrics == other._extra_metrics
                and self._subgroups == other._subgroups
                and self._confidence_level == other._confidence_level
                and self._bootstrap_samples == other._bootstrap_samples
                and self._ci == other._ci
                and self._detail == other._detail
                and self._max_persons == other._max_persons
                and self._max_outcomes == other._max_outcomes
            )
        if isinstance(other, Sequence) and not isinstance(other, (str, bytes)):
            return len(self) == len(other) and all(a == b for a, b in zip(self, other, strict=True))
        return NotImplemented

    def __repr__(self) -> str:
        return (
            f"_FactorizedAnalyses(total={len(self)}, problems={len(self._problems)}, "
            f"splits={len(self._splits)}, seeds={len(self._seeds)}, "
            f"estimators={len(self._estimators)}, covariates={len(self._covariates)})"
        )


def _normalize_seeds(caller: str, seed: int | None, seeds: Sequence[int] | None) -> tuple[int, ...]:
    if seed is not None and seeds is not None:
        raise SpecError(
            message(
                f"{caller} accepts either seed= or seeds=, not both.",
                "Use seed= for one split seed, or seeds=[0, 1, 2] for multiple repeated splits.",
                "Pass only one of seed= or seeds=.",
                {"seed": seed, "seeds": seeds},
            )
        )
    if seeds is None:
        resolved = 0 if seed is None else seed
        expect_count(resolved, function=caller, argument="seed", minimum=0)
        return (int(resolved),)
    if isinstance(seeds, (str, bytes)) or not isinstance(seeds, Sequence) or not seeds:
        fail_field(
            caller,
            "seeds",
            "must be a non-empty sequence of non-negative integers",
            "Each seed generates an independent repeat split.",
            "Pass e.g. seeds=[0, 1, 2].",
            seeds,
        )
    bad = [s for s in seeds if isinstance(s, bool) or not isinstance(s, int) or s < 0]
    if bad:
        fail_field(
            caller,
            "seeds",
            "must contain only non-negative integers",
            "Found invalid seed value(s).",
            "Pass non-negative whole numbers such as seeds=[0, 1, 2].",
            bad,
        )
    result = tuple(int(s) for s in seeds)
    if len(set(result)) != len(result):
        fail_field(
            caller,
            "seeds",
            "must not contain duplicate seeds",
            "Duplicate seeds would create colliding analysis names in the study.",
            "Pass unique seeds such as seeds=[0, 1, 2].",
            list(result),
        )
    return result


def _normalize_grid_inputs(
    caller: str,
    problems: Sequence[Problem],
    estimators: Sequence[Estimator] | Mapping[str, Estimator],
    covariates: Sequence[Covariates | None] | Mapping[str, Covariates | None],
) -> tuple[
    tuple[Problem, ...],
    tuple[tuple[str, Estimator], ...],
    tuple[tuple[str, Covariates | None], ...],
    bool,
]:
    if isinstance(problems, (str, bytes)) or not isinstance(problems, Sequence):
        fail_field(
            caller,
            "problems",
            "must be a non-empty sequence of Problem",
            "Every combination of problem, estimator and covariates is one analysis.",
            "Pass a list of Problem objects such as [problem].",
            type(problems).__name__,
        )
    if isinstance(estimators, (str, bytes)) or not isinstance(estimators, (Sequence, Mapping)):
        fail_field(
            caller,
            "estimators",
            "must be a non-empty sequence or mapping of Estimator",
            "Every combination of problem, estimator and covariates is one analysis.",
            "Pass a list such as [LogisticRegression()] or a dict {'lasso': ...}.",
            type(estimators).__name__,
        )
    if isinstance(covariates, (str, bytes)) or not isinstance(covariates, (Sequence, Mapping)):
        fail_field(
            caller,
            "covariates",
            "must be a non-empty sequence or mapping of Covariates or None",
            "Every combination of problem, estimator and covariates is one analysis.",
            "Pass a list such as [None] or a dict {'default': None, 'minimal': cov}.",
            type(covariates).__name__,
        )
    prob_tuple = tuple(problems)
    if isinstance(estimators, Mapping):
        bad_keys = [k for k in estimators if not isinstance(k, str) or not k.strip()]
        if bad_keys:
            fail_field(
                caller,
                "estimators",
                "mapping keys must be non-empty strings",
                "Estimator mapping keys are used to name analyses in the study.",
                "Use short string labels such as {'lasso': LogisticRegression()}.",
                bad_keys[0],
            )
        named = tuple(estimators.items())
    else:
        named = tuple((type(e).__name__, e) for e in estimators)
    covariates_is_mapping = isinstance(covariates, Mapping)
    if covariates_is_mapping:
        bad_cov_keys = [k for k in covariates if not isinstance(k, str) or not k.strip()]
        if bad_cov_keys:
            fail_field(
                caller,
                "covariates",
                "mapping keys must be non-empty strings",
                "Covariate mapping keys are used to name analyses in the study.",
                "Use short string labels such as {'minimal': cov, 'default': None}.",
                bad_cov_keys[0],
            )
        named_sets: tuple[tuple[str, Covariates | None], ...] = tuple(covariates.items())
    else:
        named_sets = tuple((str(i), cov) for i, cov in enumerate(covariates, start=1))
    sets = tuple(cov for _, cov in named_sets)
    for field_name, values, kind in (
        ("problems", prob_tuple, Problem),
        ("estimators", tuple(e for _, e in named), Estimator),
        ("covariates", sets, Covariates),
    ):
        wrong = [
            value
            for value in values
            if not (isinstance(value, kind) or (kind is Covariates and value is None))
        ]
        if wrong or not values:
            fail_field(
                caller,
                field_name,
                f"must be a non-empty list of {kind.__name__}",
                "Every combination of problem, estimator and covariates is one analysis.",
                f"Pass at least one {kind.__name__}"
                + (", or None for the default covariates." if kind is Covariates else "."),
                type(wrong[0]).__name__ if wrong else values,
            )
    if not isinstance(estimators, Mapping):
        classes = [label for label, _ in named]
        named = tuple(
            (f"{label}_{k}" if classes.count(label) > 1 else label, estimator)
            for k, (label, estimator) in enumerate(named, start=1)
        )
    include_cov_label = covariates_is_mapping or len(named_sets) > 1
    return prob_tuple, named, named_sets, include_cov_label


@dataclass(frozen=True, slots=True, kw_only=True)
class Study:
    """A set of analyses and validations to run on one or many databases.

    A study is what a coordinator sends to sites. Saved, it is a directory with one JSON
    file, the cohort definitions, and any models to validate. Its identity is a hash of
    its specification, stored in every export, so `collect` can tell whether
    results belong together. A study can also be run locally without saving it.

    Args:
        name: A short name; it becomes part of result file names.
        analyses: Models to develop.
        validations: Existing models to validate.
        description: What the study is for.
        min_cell_count: The smallest count a site may share.

    Example:
        A network study in two rounds: develop at every site, then validate the chosen
        model at every site.

        >>> import prognos as pg
        >>> study = pg.Study.grid(  # doctest: +SKIP
        ...     name="gi_bleed", problems=[problem], estimators=[pg.LogisticRegression()]
        ... )
        >>> study.save("gi_bleed_study")  # doctest: +SKIP
        >>> results = pg.collect(["site_a.zip", "site_b.zip"])  # doctest: +SKIP
        >>> model = results.developments[0].model  # doctest: +SKIP
        >>> round_two = pg.Study(  # doctest: +SKIP
        ...     name="gi_bleed_validation", validations=[pg.ModelValidation(model=model)]
        ... )
        >>> round_two.save("gi_bleed_validation")  # doctest: +SKIP
    """

    name: str
    analyses: Sequence[Analysis] = ()
    validations: Sequence[ModelValidation] = ()
    description: str = ""
    min_cell_count: int = 5

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name.strip()
            or any(character in self.name for character in "/\\:")
        ):
            fail_field(
                "Study",
                "name",
                "must be a non-empty name without '/', '\\' or ':'",
                "It becomes part of the names of result files.",
                "Pass a short name such as 'gi_bleed'.",
                self.name,
            )
        for field_name, kind in (("analyses", Analysis), ("validations", ModelValidation)):
            value = getattr(self, field_name)
            if field_name == "analyses" and isinstance(value, _FactorizedAnalyses):
                continue
            if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
                fail_field(
                    "Study",
                    field_name,
                    f"must be a sequence of {kind.__name__}",
                    "A study holds a list of them.",
                    f"Pass a list of {kind.__name__}.",
                    value,
                )
            items = tuple(value)
            wrong = [item for item in items if not isinstance(item, kind)]
            if wrong:
                fail_field(
                    "Study",
                    field_name,
                    f"must hold only {kind.__name__} objects",
                    "Each entry is run as one item of the study.",
                    f"Wrap each entry in {kind.__name__}(...).",
                    type(wrong[0]).__name__,
                )
            object.__setattr__(self, field_name, items)
        if not isinstance(self.description, str):
            fail_field(
                "Study",
                "description",
                "must be text",
                "It says what the study is for.",
                "Pass a str.",
                self.description,
            )
        check_int("Study", "min_cell_count", self.min_cell_count, minimum=0)

    @classmethod
    def grid(
        cls,
        *,
        name: str,
        problems: Sequence[Problem],
        estimators: Sequence[Estimator] | Mapping[str, Estimator],
        covariates: Sequence[Covariates | None] | Mapping[str, Covariates | None] = (None,),
        preprocessing: Sequence[PreprocessingStep] | None = None,
        split: Split | None = None,
        tuning: Tuning | None = None,
        horizons: Sequence[int] | None = None,
        extra_metrics: Sequence[Metric] = (),
        subgroups: Sequence[Subgroup] | None = None,
        confidence_level: float = 0.95,
        bootstrap_samples: int | None = None,
        ci: CiMethod | None = None,
        detail: EvaluationDetail = "full",
        max_persons: int | None = None,
        max_outcomes: int | None = None,
        validations: Sequence[ModelValidation] = (),
        description: str = "",
        min_cell_count: int = 5,
        seed: int | None = None,
        seeds: Sequence[int] | None = None,
    ) -> Study:
        """Build a study across every combination of problem, estimator, covariates, and seed.

        Analyses are ordered by problem, seed, estimator, and covariates. Each is named
        ``"<problem>/<estimator>/<covariates>"`` (with ``"seed<k>"`` inserted when
        multiple ``seeds`` are given). Passing ``seeds=[0, 1, 2]`` runs repeated splits in
        one call while extracting the database once and sharing one `PreparedSplit` across
        all estimators at each seed. Optionally attach existing models to validate via
        ``validations``.
        """
        seed_tuple = _normalize_seeds("Study.grid", seed, seeds)
        prob_tuple, named, named_sets, include_cov_label = _normalize_grid_inputs(
            "Study.grid", problems, estimators, covariates
        )
        factorized = _FactorizedAnalyses(
            problems=prob_tuple,
            estimators=named,
            covariates=named_sets,
            include_cov_label=include_cov_label,
            splits=(("", split),),
            preprocessing=None if preprocessing is None else tuple(preprocessing),
            tuning=tuning,
            horizons=None if horizons is None else tuple(horizons),
            extra_metrics=tuple(extra_metrics),
            subgroups=None if subgroups is None else tuple(subgroups),
            confidence_level=confidence_level,
            bootstrap_samples=bootstrap_samples,
            ci=ci,
            detail=detail,
            max_persons=max_persons,
            max_outcomes=max_outcomes,
            seeds=seed_tuple,
        )
        resolved_validations: list[Any] = []
        grid_extra = tuple(extra_metrics) if extra_metrics else None
        grid_subgroups = None if subgroups is None else tuple(subgroups)
        grid_conf = confidence_level if confidence_level != 0.95 else None
        grid_boot = (
            bootstrap_samples if bootstrap_samples is not None else (0 if ci == "none" else None)
        )
        grid_seed = seed_tuple[0] if (seed is not None or seeds is not None) else None
        for val in validations:
            if isinstance(val, ModelValidation):
                updates: dict[str, Any] = {}
                if val.extra_metrics is None and grid_extra is not None:
                    updates["extra_metrics"] = grid_extra
                if val.subgroups is None and grid_subgroups is not None:
                    updates["subgroups"] = grid_subgroups
                if val.confidence_level is None and grid_conf is not None:
                    updates["confidence_level"] = grid_conf
                if val.bootstrap_samples is None and grid_boot is not None:
                    updates["bootstrap_samples"] = grid_boot
                if val.seed is None and grid_seed is not None:
                    updates["seed"] = grid_seed
                if updates:
                    val = dataclasses.replace(val, **updates)
            resolved_validations.append(val)
        return cls(
            name=name,
            analyses=factorized,
            validations=resolved_validations,
            description=description,
            min_cell_count=min_cell_count,
        )

    @classmethod
    def nested_cv(
        cls,
        *,
        name: str,
        problems: Sequence[Problem],
        estimators: Sequence[Estimator] | Mapping[str, Estimator],
        covariates: Sequence[Covariates | None] | Mapping[str, Covariates | None] = (None,),
        outer_folds: int = 5,
        inner_folds: int = 3,
        stratify: bool = True,
        preprocessing: Sequence[PreprocessingStep] | None = None,
        tuning: Tuning | None = None,
        horizons: Sequence[int] | None = None,
        extra_metrics: Sequence[Metric] = (),
        subgroups: Sequence[Subgroup] | None = None,
        confidence_level: float = 0.95,
        bootstrap_samples: int | None = None,
        ci: CiMethod | None = None,
        detail: EvaluationDetail = "full",
        max_persons: int | None = None,
        max_outcomes: int | None = None,
        description: str = "",
        min_cell_count: int = 5,
        seed: int | None = None,
        seeds: Sequence[int] | None = None,
    ) -> Study:
        """Build a factorized nested CV study across ``outer_folds`` disjoint held-out folds.

        Each combination of ``(problem, outer_fold, seed, estimator, covariates)`` becomes
        one analysis with ``Split(outer_folds=..., outer_fold=k, folds=inner_folds)``.
        `prognos.run` extracts each database once and shares each outer fold's
        `PreparedSplit` across all estimators. Pass ``seeds=[0, 1, 2]`` for repeated nested
        cross-validation.
        """
        expect_count(outer_folds, function="Study.nested_cv", argument="outer_folds", minimum=2)
        expect_count(inner_folds, function="Study.nested_cv", argument="inner_folds", minimum=2)
        if not isinstance(stratify, bool):
            fail_field(
                "Study.nested_cv",
                "stratify",
                "must be True or False",
                "Controls whether outer and inner folds are stratified by outcome.",
                "Pass a bool.",
                stratify,
            )
        seed_tuple = _normalize_seeds("Study.nested_cv", seed, seeds)
        split_entries: tuple[tuple[str, Split | None], ...] = tuple(
            (
                f"fold{k}",
                Split(
                    outer_folds=outer_folds,
                    outer_fold=k,
                    folds=inner_folds,
                    stratify=stratify,
                ),
            )
            for k in range(outer_folds)
        )
        prob_tuple, named, named_sets, include_cov_label = _normalize_grid_inputs(
            "Study.nested_cv", problems, estimators, covariates
        )
        factorized = _FactorizedAnalyses(
            problems=prob_tuple,
            estimators=named,
            covariates=named_sets,
            include_cov_label=include_cov_label,
            splits=split_entries,
            preprocessing=None if preprocessing is None else tuple(preprocessing),
            tuning=tuning,
            horizons=None if horizons is None else tuple(horizons),
            extra_metrics=tuple(extra_metrics),
            subgroups=None if subgroups is None else tuple(subgroups),
            confidence_level=confidence_level,
            bootstrap_samples=bootstrap_samples,
            ci=ci,
            detail=detail,
            max_persons=max_persons,
            max_outcomes=max_outcomes,
            seeds=seed_tuple,
        )
        return cls(
            name=name,
            analyses=factorized,
            description=description,
            min_cell_count=min_cell_count,
        )

    @classmethod
    def learning_curve(
        cls,
        *,
        name: str,
        problems: Sequence[Problem],
        estimators: Sequence[Estimator] | Mapping[str, Estimator],
        covariates: Sequence[Covariates | None] | Mapping[str, Covariates | None] = (None,),
        outcome_budgets: Sequence[int] | None = None,
        person_budgets: Sequence[int] | None = None,
        orderings: int = 5,
        stratify: bool = True,
        preprocessing: Sequence[PreprocessingStep] | None = None,
        split: Split | None = None,
        tuning: Tuning | None = None,
        horizons: Sequence[int] | None = None,
        extra_metrics: Sequence[Metric] = (),
        subgroups: Sequence[Subgroup] | None = None,
        confidence_level: float = 0.95,
        bootstrap_samples: int | None = None,
        ci: CiMethod | None = None,
        detail: EvaluationDetail = "full",
        max_persons: int | None = None,
        max_outcomes: int | None = None,
        description: str = "",
        min_cell_count: int = 5,
        seed: int = 0,
    ) -> Study:
        """Build a factorized learning-curve study sharing one fixed held-out test set per task.

        Each combination of ``(problem, budget, ordering, estimator, covariates)`` becomes one
        analysis with ``Split(..., fixed_test=True, training_ordering_seed=...)`` so
        `prognos.run` automatically shares the extracted data, the held-out
        `PreparedTestSet` across every budget and ordering, and one `PreparedSplit`
        across all comparators at each ``(budget, ordering)`` slice.
        """
        import dataclasses

        if (outcome_budgets is None) == (person_budgets is None):
            raise SpecError(
                message(
                    "Study.learning_curve requires exactly one of outcome_budgets or "
                    "person_budgets.",
                    "Specify either outcome budgets or person budgets for the learning curve.",
                    "Pass outcome_budgets=[50, 100, 250] or person_budgets=[...].",
                    {"outcome_budgets": outcome_budgets, "person_budgets": person_budgets},
                )
            )
        expect_count(orderings, function="Study.learning_curve", argument="orderings", minimum=1)
        expect_count(seed, function="Study.learning_curve", argument="seed", minimum=0)
        if not isinstance(stratify, bool):
            fail_field(
                "Study.learning_curve",
                "stratify",
                "must be True or False",
                "Controls whether training prefixes are outcome-stratified.",
                "Pass a bool.",
                stratify,
            )
        raw_budgets = outcome_budgets if outcome_budgets is not None else person_budgets
        assert raw_budgets is not None
        if (
            isinstance(raw_budgets, (str, bytes))
            or not isinstance(raw_budgets, Sequence)
            or not raw_budgets
        ):
            fail_field(
                "Study.learning_curve",
                "outcome_budgets" if outcome_budgets is not None else "person_budgets",
                "must be a non-empty sequence of positive integers",
                "Each budget defines one point on the learning curve.",
                "Pass e.g. outcome_budgets=[50, 100, 250].",
                raw_budgets,
            )
        bad = [b for b in raw_budgets if isinstance(b, bool) or not isinstance(b, int) or b < 1]
        if bad:
            fail_field(
                "Study.learning_curve",
                "outcome_budgets" if outcome_budgets is not None else "person_budgets",
                "must contain only positive integers",
                "Found invalid budget value(s).",
                "Pass positive whole numbers.",
                bad,
            )
        budgets = tuple(sorted({int(b) for b in raw_budgets}))
        base_split = Split() if split is None else split
        if not isinstance(base_split, Split):
            fail_field(
                "Study.learning_curve",
                "split",
                "must be a Split or None",
                "Defines the outer held-out test split and CV fold count.",
                "Pass Split(test_fraction=0.25, folds=3) or None.",
                type(base_split).__name__,
            )
        is_outcome = outcome_budgets is not None
        prefix = "o" if is_outcome else "n"
        split_entries: list[tuple[str, Split | None]] = []
        for ordering in range(orderings):
            ord_seed = derive_seed(seed, f"learning_curve.ordering_{ordering}")
            for budget in budgets:
                sp = dataclasses.replace(
                    base_split,
                    fixed_test=True,
                    max_training_outcomes=budget if is_outcome else None,
                    max_training_persons=None if is_outcome else budget,
                    training_ordering_seed=ord_seed,
                    training_stratify=stratify,
                )
                split_entries.append((f"{prefix}{budget}/ord{ordering}", sp))

        prob_tuple, named, named_sets, include_cov_label = _normalize_grid_inputs(
            "Study.learning_curve", problems, estimators, covariates
        )
        factorized = _FactorizedAnalyses(
            problems=prob_tuple,
            estimators=named,
            covariates=named_sets,
            include_cov_label=include_cov_label,
            splits=tuple(split_entries),
            preprocessing=None if preprocessing is None else tuple(preprocessing),
            tuning=tuning,
            horizons=None if horizons is None else tuple(horizons),
            extra_metrics=tuple(extra_metrics),
            subgroups=None if subgroups is None else tuple(subgroups),
            confidence_level=confidence_level,
            bootstrap_samples=bootstrap_samples,
            ci=ci,
            detail=detail,
            max_persons=max_persons,
            max_outcomes=max_outcomes,
            seed=seed,
        )
        return cls(
            name=name,
            analyses=factorized,
            description=description,
            min_cell_count=min_cell_count,
        )

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write the study to a directory that can be sent to sites.

        Models given to `ModelValidation` are copied into the directory.
        The directory holds ``study.json`` (the analyses and validations, with the
        cohort definitions inside them) and ``models/``, one saved model per
        `ModelValidation`, written with the study's ``min_cell_count``. It holds
        no connection details and no patient-level data. An existing study at ``path``
        is replaced; any other non-empty path is refused. Nothing is written when the
        study cannot be saved.

        Args:
            path: The directory to write.

        Returns:
            The directory written.

        Raises:
            SpecError: If an analysis uses an extension that has no registered name, or
                an estimator that cannot travel, such as ``SklearnClassifier``.
            DataError: If ``path`` exists and is not a saved study.

        Example:
            >>> study.save("gi_bleed_study")  # doctest: +SKIP
        """
        target = expect_path(path, function="Study.save", argument="path")
        _save_study(self, target)
        return target

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Study:
        """Read a study written by `save`.

        Args:
            path: The directory written by `save`.

        Returns:
            The study.

        Raises:
            SpecError: If the directory is not a study.
            MissingDependencyError: If the study names an extension package that is not
                installed here.

        Example:
            >>> study = pg.Study.load("gi_bleed_study")  # doctest: +SKIP
        """
        target = expect_path(path, function="Study.load", argument="path")
        return _load_study(target)

    def _summary_items(self) -> list[tuple[str, str]]:
        n_a = len(self.analyses)
        n_v = len(self.validations)
        items: list[tuple[str, str]] = [
            ("Study", self.name),
            ("Analyses", f"{n_a} {'analysis' if n_a == 1 else 'analyses'}"),
            ("Validations", f"{n_v} {'validation' if n_v == 1 else 'validations'}"),
            ("Minimum cell count", str(self.min_cell_count)),
        ]
        if self.description:
            items.insert(1, ("Description", self.description))
        return items

    def __str__(self) -> str:
        """Return a concise plain-text summary of the study specification."""
        return "\n".join(f"{key}: {value}" for key, value in self._summary_items())

    def _repr_html_(self) -> str:
        rows = "".join(
            f"<tr><th style='text-align:left'>{html.escape(key)}</th>"
            f"<td>{html.escape(value)}</td></tr>"
            for key, value in self._summary_items()
        )
        return f"<table>{rows}</table>"


_FOREST_METRICS: dict[str, tuple[str, float | None]] = {
    "auroc": ("AUROC", 0.5),
    "auprc": ("AUPRC (average precision)", None),
    "brier": ("Brier score", None),
    "brier_scaled": ("Scaled Brier score", 0.0),
    "log_loss": ("Log-loss", None),
    "calibration_in_the_large": ("Calibration-in-the-large", 0.0),
    "calibration_slope": ("Calibration slope", 1.0),
    "observed_expected_ratio": ("Observed / expected ratio", 1.0),
    "observed_minus_expected": ("Observed minus expected", 0.0),
    "ici": ("Integrated calibration index", 0.0),
    "e50": ("E50", 0.0),
    "e90": ("E90", 0.0),
    "c_index": ("Harrell's C-index", 0.5),
    "c_index_uno": ("Uno's C-index", 0.5),
    "auc_at_horizon": ("AUC at horizon", 0.5),
    "integrated_brier": ("Integrated Brier score", None),
}


class StudyResult:
    """The results of a study on one database, or collected from many.

    Example:
        >>> import prognos as pg
        >>> results = pg.run(study, cdm)  # doctest: +SKIP
        >>> results.compare("auroc")  # doctest: +SKIP
        >>> first = results.developments[0]  # doctest: +SKIP
    """

    __slots__ = (
        "_developments",
        "_failures",
        "_failures_cache",
        "_identity",
        "_keep_in_memory",
        "_ledger",
        "_min_cell_count",
        "_name",
        "_parquet_tables",
        "_validations",
    )

    _name: str
    _developments: tuple[DevelopmentResult, ...]
    _validations: tuple[ValidationResult, ...]
    _failures: tuple[_Failure, ...]
    _failures_cache: pa.Table | None
    _identity: str
    _min_cell_count: int
    _ledger: StudyLedger | None
    _parquet_tables: dict[str, pa.Table] | None
    _keep_in_memory: bool

    @classmethod
    def _create(
        cls,
        *,
        name: str,
        developments: Sequence[DevelopmentResult],
        failures: Sequence[_Failure],
        validations: Sequence[ValidationResult] = (),
        identity: str = "",
        min_cell_count: int = 5,
        ledger: StudyLedger | None = None,
        keep_in_memory: bool = True,
    ) -> StudyResult:
        """Build a study result. Used by `run`, `collect` and `select`."""
        self = object.__new__(cls)
        self._name = name
        self._developments = tuple(developments)
        self._validations = tuple(validations)
        self._failures = tuple(failures)
        self._failures_cache = None
        self._identity = identity
        self._min_cell_count = min_cell_count
        self._ledger = ledger
        self._parquet_tables = None
        self._keep_in_memory = keep_in_memory
        return self

    @classmethod
    def _from_ledger(
        cls,
        ledger: StudyLedger,
        *,
        name: str | None = None,
        identity: str | None = None,
        min_cell_count: int | None = None,
        developments: Sequence[DevelopmentResult] = (),
        validations: Sequence[ValidationResult] = (),
        keep_in_memory: bool = False,
    ) -> StudyResult:
        """Build a lazy `StudyResult` backed by a lock-free `StudyLedger`."""
        self = object.__new__(cls)
        self._name = ledger.study_name if name is None else name
        self._developments = tuple(developments)
        self._validations = tuple(validations)
        self._failures = ()
        self._failures_cache = None
        self._identity = ledger.study_identity if identity is None else identity
        self._min_cell_count = ledger.min_cell_count if min_cell_count is None else min_cell_count
        self._ledger = ledger
        self._parquet_tables = None
        self._keep_in_memory = keep_in_memory
        return self

    @classmethod
    def _from_parquet_tables(
        cls,
        *,
        name: str,
        tables: Mapping[str, pa.Table],
        identity: str = "",
        min_cell_count: int = 5,
    ) -> StudyResult:
        """Build a lazy `StudyResult` backed by compact Parquet export tables."""
        self = object.__new__(cls)
        self._name = name
        self._developments = ()
        self._validations = ()
        self._failures = ()
        self._failures_cache = None
        self._identity = identity
        self._min_cell_count = min_cell_count
        self._ledger = None
        self._parquet_tables = dict(tables)
        self._keep_in_memory = False
        return self

    @property
    def _is_lazy(self) -> bool:
        return not self._keep_in_memory and (
            self._ledger is not None or self._parquet_tables is not None
        )

    @property
    def ledger(self) -> StudyLedger | None:
        """The backing `StudyLedger`, or ``None`` for in-memory / collected results."""
        return self._ledger

    @property
    def name(self) -> str:
        """The study's name."""
        return self._name

    @property
    def min_cell_count(self) -> int:
        """The minimum cell count governing exports and reports of this study result."""
        return self._min_cell_count

    @property
    def n_developments(self) -> int:
        """Count of completed developments without materializing all result objects."""
        if not self._is_lazy:
            return len(self._developments)
        if self._ledger is not None:
            n_dev, _, _ = self._ledger.counts()
            return n_dev
        assert self._parquet_tables is not None
        runs = self._parquet_tables["runs"]
        if runs.num_rows == 0:
            return 0
        return sum(1 for k in runs["kind"].to_pylist() if k != "validation")

    @property
    def n_validations(self) -> int:
        """Count of completed validations without materializing all result objects."""
        if not self._is_lazy:
            return len(self._validations)
        if self._ledger is not None:
            _, n_val, _ = self._ledger.counts()
            return n_val
        assert self._parquet_tables is not None
        runs = self._parquet_tables["runs"]
        if runs.num_rows == 0:
            return 0
        return sum(1 for k in runs["kind"].to_pylist() if k == "validation")

    @property
    def developments(self) -> Sequence[DevelopmentResult]:
        """The developments that finished, in study order, then by database.

        Failed analyses are only in `failures`.
        """
        if self._is_lazy:
            raise DataError(
                message(
                    "This StudyResult is backed by a lazy Parquet ledger or archive "
                    f"({self.n_developments} developments) and does not hold "
                    "DevelopmentResult objects in memory.",
                    "Materializing thousands of patient-level DevelopmentResult objects would "
                    "exhaust memory.",
                    "Use .table(), .compare(), .failures, .export(), or "
                    "result.ledger.load_model(run_id) instead, or pass "
                    "LedgerStorage(keep_in_memory=True) for small studies.",
                    self.n_developments,
                )
            )
        return self._developments

    @property
    def validations(self) -> Sequence[ValidationResult]:
        """The validations that finished, in study order, then by database."""
        return self._validations

    @property
    def failures(self) -> pa.Table:
        """One row per analysis or validation that did not finish.

        Columns: ``analysis``, ``database``, ``kind`` (``"development"`` or
        ``"validation"``), ``stage`` (where it failed, such as ``"extract"`` or
        ``"fit"``), ``error`` (the exception class) and ``message``. A result read by
        `collect` keeps the ``message`` column, but every message in it is
        empty: the messages stay at the site, because an export leaves them out (a
        message can hold schema names or values from the database).
        """
        if self._is_lazy:
            import pyarrow as pa

            if self._ledger is not None:
                raw = self._ledger.failures()
            else:
                assert self._parquet_tables is not None
                raw = self._parquet_tables["failures"]
            if raw.num_rows == 0:
                return pa.table({col: pa.array([], pa.string()) for col in _FAILURE_COLUMNS})
            return raw.select(list(_FAILURE_COLUMNS))
        if self._failures_cache is not None:
            return self._failures_cache
        import pyarrow as pa

        table = pa.table(
            {
                column: pa.array([getattr(f, column) for f in self._failures], pa.string())
                for column in _FAILURE_COLUMNS
            }
        )
        self._failures_cache = table
        return table

    def _items(self, label: Label | str | None) -> Iterator[_Item]:
        """Yield each finished development and validation with the evaluation asked for."""
        _valid_labels = ("train", "cv", "test", "validation", "recalibrated")
        if label is not None and label not in _valid_labels:
            raise SpecError(
                message(
                    f"Unknown evaluation label {label!r}.",
                    "StudyResult methods accept None (each item's primary evaluation) or one of "
                    f"{', '.join(repr(x) for x in _valid_labels)}.",
                    "Pass label=None or one of those labels.",
                    label,
                )
            )
        for result in self._developments:
            chosen = _primary(result) if label is None else label
            yield _Item(
                name=_label(result),
                database=_database(result),
                kind="development",
                label=chosen,
                same_source=True,
                evaluation=result.evaluation.get(chosen),  # type: ignore[call-overload]
                missing=f"This analysis has no {chosen} evaluation.",
                result=result,
            )
        for validation in self._validations:
            chosen = "validation" if label is None else label
            evaluation = None
            missing = f"A validation has no {chosen} evaluation; ask for 'validation'."
            if chosen == "validation":
                evaluation = validation.evaluation
            elif chosen == "recalibrated":
                if validation._recalibration_withheld is not None:
                    missing = (
                        "The recalibration was withheld by the export: too few entries "
                        "with or without the outcome."
                    )
                elif validation.recalibration is None:
                    missing = self._recalibration_failed(validation) or (
                        "This validation was not recalibrated."
                    )
                else:
                    evaluation = validation.recalibration.evaluation
            yield _Item(
                name=_validation_label(validation),
                database=_validation_database(validation),
                kind="validation",
                label=chosen,
                same_source=validation.same_source_as_development,
                evaluation=evaluation,
                missing=missing,
                result=validation,
            )

    def _recalibration_failed(self, validation: ValidationResult) -> str | None:
        """Return why a finished validation has no recalibration, when it failed."""
        name, database = _validation_label(validation), _validation_database(validation)
        for failure in self._failures:
            if failure.stage == "recalibrate" and (failure.analysis, failure.database) == (
                name,
                database,
            ):
                return f"The recalibration failed: {failure.error}."
        return None

    def _finished(self, failure: _Failure) -> bool:
        """Return whether a failure is the recalibration of a validation that finished."""
        return failure.stage == "recalibrate" and any(
            (_validation_label(v), _validation_database(v)) == (failure.analysis, failure.database)
            for v in self._validations
        )

    def _lazy_source_tables(self) -> tuple[pa.Table, pa.Table, pa.Table, pa.Table]:
        """Return ``(runs, evaluations, metrics, failures)`` for a lazy ledger/archive result."""
        if self._ledger is not None:
            return (
                self._ledger.runs(unpack_metadata=False),
                self._ledger.evaluations(),
                self._ledger.metrics(),
                self._ledger.failures(),
            )
        assert self._parquet_tables is not None
        return (
            self._parquet_tables["runs"],
            self._parquet_tables["evaluations"],
            self._parquet_tables["metrics"],
            self._parquet_tables["failures"],
        )

    def _lazy_primary_label(
        self, kind: str, available_labels: set[str], requested: Label | str | None
    ) -> str:
        if requested is not None:
            return str(requested)
        if kind == "validation":
            return "validation"
        if "test" in available_labels:
            return "test"
        if "cv" in available_labels:
            return "cv"
        return "train"

    def table(self, *, label: Label | None = None) -> pa.Table:
        """Return one row per analysis or validation, database, metric and horizon.

        Columns: ``analysis``, ``database``, ``kind`` (``"development"`` or
        ``"validation"``), ``label``, ``same_source_as_development``, ``metric``,
        ``horizon``, ``value``, ``lower``, ``upper`` and ``reason``.

        Args:
            label: Which rows' performance to show. ``None`` shows each item's primary
                evaluation: ``"test"`` for developments (``"cv"`` when a development
                has no test set), ``"validation"`` for validations.
                ``"recalibrated"`` shows the cross-fitted performance of the
                validations that were recalibrated.

        Returns:
            The table. Failed analyses, and analyses without the label asked for, have
            no rows; `compare` lists them with the reason.
        """
        if self._is_lazy:
            _valid_labels = ("train", "cv", "test", "validation", "recalibrated")
            if label is not None and label not in _valid_labels:
                raise SpecError(
                    message(
                        f"Unknown evaluation label {label!r}.",
                        "StudyResult methods accept None or one of "
                        f"{', '.join(repr(x) for x in _valid_labels)}.",
                        "Pass label=None or one of those labels.",
                        label,
                    )
                )
            from collections import defaultdict

            runs_tbl, evals_tbl, metrics_tbl, _ = self._lazy_source_tables()
            labels_by_run: dict[str, set[str]] = defaultdict(set)
            for er in evals_tbl.to_pylist():
                labels_by_run[str(er["run_id"])].add(str(er["label"]))
            metrics_by_rl: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            for mr in metrics_tbl.to_pylist():
                if mr["subgroup"] is None:
                    metrics_by_rl[(str(mr["run_id"]), str(mr["label"]))].append(mr)
            rows: list[dict[str, object]] = []
            for run in runs_tbl.to_pylist():
                rid = str(run["run_id"])
                kind = str(run["kind"] or "development")
                chosen = self._lazy_primary_label(kind, labels_by_run.get(rid, set()), label)
                for mr in metrics_by_rl.get((rid, chosen), ()):
                    rows.append(
                        {
                            "analysis": str(run["analysis_name"] or rid),
                            "database": str(run["database"] or ""),
                            "kind": kind,
                            "label": chosen,
                            "same_source_as_development": bool(
                                run.get("same_source_as_development", True)
                            ),
                            "metric": mr["metric"],
                            "horizon": mr["horizon"],
                            "value": mr["value"],
                            "lower": mr["lower"],
                            "upper": mr["upper"],
                            "reason": mr["reason"],
                        }
                    )
            return _metric_table(rows, with_metric=True)
        rows = []
        for item in self._items(label):
            if item.evaluation is None:
                continue
            for row in item.evaluation.metrics.to_pylist():
                if row["subgroup"] is not None:
                    continue
                rows.append(
                    {
                        "analysis": item.name,
                        "database": item.database,
                        "kind": item.kind,
                        "label": item.label,
                        "same_source_as_development": item.same_source,
                        "metric": row["metric"],
                        "horizon": row["horizon"],
                        "value": row["value"],
                        "lower": row["lower"],
                        "upper": row["upper"],
                        "reason": row["reason"],
                    }
                )
        return _metric_table(rows, with_metric=True)

    def _default_metric(self, label: Label | None = None) -> MetricName:
        """Choose ``"c_index_uno"`` for survival-only studies and ``"auroc"`` otherwise."""
        if self._is_lazy:
            _, evals_tbl, _, _ = self._lazy_source_tables()
            otypes = {
                str(r["outcome_type"])
                for r in evals_tbl.to_pylist()
                if label is None or r["label"] == label
            }
            return "c_index_uno" if otypes == {"survival"} else "auroc"
        types = {
            item.evaluation.outcome_type
            for item in self._items(label)
            if item.evaluation is not None
        }
        if types == {"survival"}:
            return "c_index_uno"
        return "auroc"

    def compare(
        self,
        metric: MetricName | str | None = None,
        *,
        label: Label | None = None,
        horizon: int | None = None,
        include_development_site: bool = False,
    ) -> pa.Table:
        """Compare analyses on one metric, with confidence intervals, per database.

        Every analysis has a row. Where the metric does not apply (for example
        ``c_index`` for a binary model), the value is missing with a reason. Columns:
        ``analysis``, ``database``, ``kind``, ``label``, ``horizon``, ``value``,
        ``lower``, ``upper`` and ``reason``.

        Args:
            metric: The metric. Defaults to ``"c_index_uno"`` when every finished result
                is a survival model, and ``"auroc"`` otherwise.
            label: Which rows' performance to compare. ``None`` uses each item's
                primary evaluation.
            horizon: For survival metrics, the horizon. Defaults to each analysis's last.
            include_development_site: Include validations on the database the model was
                developed on, which are not external.

        Returns:
            The table.
        """
        chosen_metric = self._default_metric(label) if metric is None else metric
        if self._is_lazy:
            from collections import defaultdict

            runs_tbl, evals_tbl, metrics_tbl, fails_tbl = self._lazy_source_tables()
            eval_by_rl: dict[tuple[str, str], dict[str, Any]] = {}
            labels_by_run: dict[str, set[str]] = defaultdict(set)
            for er in evals_tbl.to_pylist():
                rid = str(er["run_id"])
                lbl = str(er["label"])
                eval_by_rl[(rid, lbl)] = er
                labels_by_run[rid].add(lbl)
            metrics_by_rl: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            for mr in metrics_tbl.to_pylist():
                if mr["subgroup"] is None and mr["metric"] == chosen_metric:
                    if horizon is None or mr["horizon"] == horizon:
                        metrics_by_rl[(str(mr["run_id"]), str(mr["label"]))].append(mr)
            rows: list[dict[str, object]] = []
            for run in runs_tbl.to_pylist():
                rid = str(run["run_id"])
                kind = str(run["kind"] or "development")
                same_source = bool(run.get("same_source_as_development", True))
                if kind == "validation" and same_source and not include_development_site:
                    continue
                chosen = self._lazy_primary_label(kind, labels_by_run.get(rid, set()), label)
                row: dict[str, object] = {
                    "analysis": str(run["analysis_name"] or rid),
                    "database": str(run["database"] or ""),
                    "kind": kind,
                    "label": chosen,
                    "horizon": None,
                    "value": None,
                    "lower": None,
                    "upper": None,
                    "reason": None,
                }
                ev_meta = eval_by_rl.get((rid, chosen))
                if ev_meta is None:
                    row["reason"] = f"This analysis has no {chosen} evaluation."
                    rows.append(row)
                    continue
                found = metrics_by_rl.get((rid, chosen), [])
                dated = [r for r in found if r["horizon"] is not None]
                if horizon is None and dated:
                    found = [max(dated, key=lambda r: int(r["horizon"]))]
                if not found:
                    at = "" if horizon is None else f" at horizon {horizon}"
                    row["reason"] = (
                        f"{chosen_metric} is not computed{at} for a "
                        f"{ev_meta['outcome_type']} evaluation."
                    )
                else:
                    best = found[0]
                    row.update({k: best[k] for k in ("horizon", "value", "lower", "upper")})
                    row["reason"] = best["reason"]
                rows.append(row)
            for fr in fails_tbl.to_pylist():
                is_val = fr.get("kind") == "validation"
                rows.append(
                    {
                        "analysis": str(fr["analysis"]),
                        "database": str(fr["database"] or ""),
                        "kind": "validation" if is_val else "development",
                        "label": label or ("validation" if is_val else "test"),
                        "horizon": horizon,
                        "value": None,
                        "lower": None,
                        "upper": None,
                        "reason": (
                            f"The {'validation' if is_val else 'analysis'} failed in "
                            f"{fr['stage']}: {fr['error']}."
                        ),
                    }
                )
            return _metric_table(rows, with_metric=False)
        rows = []
        for item in self._items(label):
            if item.kind == "validation" and item.same_source and not include_development_site:
                continue
            row: dict[str, object] = {
                "analysis": item.name,
                "database": item.database,
                "kind": item.kind,
                "label": item.label,
                "horizon": None,
                "value": None,
                "lower": None,
                "upper": None,
                "reason": None,
            }
            evaluation = item.evaluation
            if evaluation is None:
                row["reason"] = item.missing
                rows.append(row)
                continue
            found = [
                r
                for r in evaluation.metrics.to_pylist()
                if r["metric"] == chosen_metric
                and r["subgroup"] is None
                and (horizon is None or r["horizon"] == horizon)
            ]
            dated = [r for r in found if r["horizon"] is not None]
            if horizon is None and dated:
                found = [max(dated, key=lambda r: int(r["horizon"]))]
            if not found:
                at = "" if horizon is None else f" at horizon {horizon}"
                row["reason"] = (
                    f"{chosen_metric} is not computed{at} for a {evaluation.outcome_type} "
                    "evaluation."
                )
            else:
                best = found[0]
                row.update({key: best[key] for key in ("horizon", "value", "lower", "upper")})
                row["reason"] = best["reason"]
            rows.append(row)
        for failure in self._failures:
            if self._finished(failure):
                # Its validation has a row; with label "recalibrated" the reason says it.
                continue
            validation = failure.kind == "validation"
            rows.append(
                {
                    "analysis": failure.analysis,
                    "database": failure.database,
                    "kind": failure.kind,
                    "label": label or ("validation" if validation else "test"),
                    "horizon": horizon,
                    "value": None,
                    "lower": None,
                    "upper": None,
                    "reason": f"The {'validation' if validation else 'analysis'} failed in "
                    f"{failure.stage}: {failure.error}.",
                }
            )
        return _metric_table(rows, with_metric=False)

    def plot(
        self,
        metric: MetricName | str | None = None,
        *,
        label: Label | None = None,
        horizon: int | None = None,
        include_development_site: bool = False,
        ax: Axes | None = None,
        figsize: tuple[float, float] | None = None,
    ) -> Figure:
        """Draw a forest plot comparing analyses and databases on one metric.

        Needs the ``prognos[plots]`` extra. Uses the same rows, metric default, and
        filtering as `compare`.

        Args:
            metric: The metric to plot. Defaults to ``"c_index_uno"`` for survival-only
                studies and ``"auroc"`` otherwise.
            label: Which rows' performance to plot. ``None`` uses each item's primary
                evaluation.
            horizon: For survival metrics, the horizon. Defaults to each analysis's last.
            include_development_site: Include validations on the development database
                (drawn with hollow squares).
            ax: Optional Matplotlib ``Axes`` to draw into instead of creating a new figure.
            figsize: Optional ``(width, height)`` in inches for a new figure.

        Returns:
            A Matplotlib figure; save it with ``figure.savefig(...)``.

        Raises:
            MissingDependencyError: If Matplotlib is not installed.
            SpecError: If ``ax`` or ``figsize`` is invalid.
        """
        from prognos._plots import ForestRow, plot_forest

        chosen = self._default_metric(label) if metric is None else metric
        compared = self.compare(
            chosen,
            label=label,
            horizon=horizon,
            include_development_site=include_development_site,
        )
        if self._is_lazy:
            runs_tbl = self._lazy_source_tables()[0]
            same_source_keys = {
                (str(r["analysis_name"] or r["run_id"]), str(r["database"] or ""))
                for r in runs_tbl.to_pylist()
                if r.get("kind") == "validation" and bool(r.get("same_source_as_development", True))
            }
        else:
            same_source_keys = {
                (item.name, item.database)
                for item in self._items(label)
                if item.kind == "validation" and item.same_source
            }
        forest_rows: list[ForestRow] = []
        any_hollow = False
        for row in compared.to_pylist():
            analysis = str(row["analysis"])
            database = str(row["database"])
            is_hollow = row["kind"] == "validation" and (analysis, database) in same_source_keys
            if is_hollow:
                any_hollow = True
            suffix = ", not external" if is_hollow else ""
            row_label = f"{analysis}, {database}{suffix}" if database else f"{analysis}{suffix}"
            forest_rows.append(
                ForestRow(
                    label=row_label,
                    value=row["value"],
                    lower=row["lower"],
                    upper=row["upper"],
                    hollow=is_hollow,
                    reason=row["reason"],
                )
            )
        heading, reference = _FOREST_METRICS.get(chosen, (chosen, None))
        at_day = f" (day {horizon})" if horizon is not None else ""
        return plot_forest(
            forest_rows,
            title=f"{heading}{at_day} by analysis and database",
            axis=heading,
            reference=reference,
            note="Open squares: validations on the development database (not external)."
            if any_hollow
            else None,
            ax=ax,
            figsize=figsize,
        )

    def select(self, *, analysis: str | None = None, database: str | None = None) -> StudyResult:
        """Return the results for one analysis, one database, or both.

        Args:
            analysis: An analysis or validation name.
            database: A database name, as given to `connect`.

        Returns:
            A study result with only the matching items.
        """

        def wanted(name: str, source: str) -> bool:
            return (analysis is None or name == analysis) and (
                database is None or source == database
            )

        if self._is_lazy:
            import pyarrow as pa
            import pyarrow.compute as pc

            runs_tbl, evals_tbl, metrics_tbl, fails_tbl = self._lazy_source_tables()
            keep_run_ids = {
                str(r["run_id"])
                for r in runs_tbl.to_pylist()
                if wanted(str(r["analysis_name"] or r["run_id"]), str(r["database"] or ""))
            }
            id_set = pa.array(sorted(keep_run_ids), pa.string())

            def _filter_by_run(tbl: pa.Table) -> pa.Table:
                if tbl.num_rows == 0 or not keep_run_ids:
                    return tbl.slice(0, 0)
                return tbl.filter(pc.is_in(tbl["run_id"], value_set=id_set))

            if fails_tbl.num_rows:
                fail_mask = pa.array(
                    [
                        wanted(str(r["analysis"]), str(r["database"] or ""))
                        for r in fails_tbl.to_pylist()
                    ],
                    pa.bool_(),
                )
                sub_fails = fails_tbl.filter(fail_mask)
            else:
                sub_fails = fails_tbl

            filtered_tables: dict[str, pa.Table] = {
                "runs": _filter_by_run(runs_tbl),
                "evaluations": _filter_by_run(evals_tbl),
                "metrics": _filter_by_run(metrics_tbl),
                "failures": sub_fails,
            }
            if self._parquet_tables is not None:
                for extra in ("subgroups", "attrition", "diagnostics"):
                    if extra in self._parquet_tables:
                        filtered_tables[extra] = _filter_by_run(self._parquet_tables[extra])
            return StudyResult._from_parquet_tables(
                name=self._name,
                tables=filtered_tables,
                identity=self._identity,
                min_cell_count=self._min_cell_count,
            )

        return StudyResult._create(
            name=self._name,
            developments=[r for r in self._developments if wanted(_label(r), _database(r))],
            validations=[
                v
                for v in self._validations
                if wanted(_validation_label(v), _validation_database(v))
            ],
            failures=[f for f in self._failures if wanted(f.analysis, f.database)],
            identity=self._identity,
            min_cell_count=self._min_cell_count,
        )

    def report(self, path: str | os.PathLike[str], *, min_cell_count: int | None = None) -> Path:
        """Write a self-contained HTML report of every result in the study.

        A result of `collect` is reported as its sites exported it, at the
        minimum each item was exported with or below; a larger minimum is refused,
        because the counts it would need are not in the files.

        Args:
            path: The file to write. Missing parent folders are created automatically.
            min_cell_count: Counts below this are suppressed in the report. Defaults to
                the study's own minimum cell count.

        Returns:
            The report file path written.

        Raises:
            SpecError: If ``min_cell_count`` is not a whole number or is negative.
            DataError: If ``path`` cannot be written, or if ``min_cell_count`` is larger
                than the minimum an item of a collected result was exported with.
        """
        from prognos._report import write_study_report

        target = expect_path(path, function="StudyResult.report", argument="path")
        effective = self._min_cell_count if min_cell_count is None else min_cell_count
        write_study_report(self, target, min_cell_count=effective)
        return target

    def to_html(self, *, min_cell_count: int | None = None) -> str:
        """Return the self-contained HTML study report as a string without writing a file.

        Args:
            min_cell_count: Counts below this are suppressed in the report. Defaults to
                the study's own minimum cell count.

        Returns:
            The complete HTML document.

        Raises:
            SpecError: If ``min_cell_count`` is not a whole number or is negative.
            DataError: If ``min_cell_count`` is larger than the minimum an item of a
                collected result was exported with.
        """
        from prognos._report import render_study_report

        effective = self._min_cell_count if min_cell_count is None else min_cell_count
        return render_study_report(self, min_cell_count=effective)

    def export(self, path: str | os.PathLike[str], *, min_cell_count: int | None = None) -> Path:
        """Write a zip of suppressed aggregates and models for the coordinator.

        The study's ``min_cell_count`` applies to what ``run`` produced here; callers may
        pass a larger ``min_cell_count`` to strengthen suppression, but never lower it
        below the study's minimum. A result of `collect` is written item by item at
        the minimum each item was exported with at its site, which is never below the
        study's: the counts a larger minimum would need are not in the files, and a smaller
        one would show what the site withheld. The manifest records the result's own
        minimum, the smallest of the files collected; each item's manifest records its
        own. No patient-level data is written.

        Args:
            path: The zip file to write.
            min_cell_count: Optional stricter minimum cell count (>= study minimum).

        Returns:
            The archive path written.

        Raises:
            SpecError: If ``min_cell_count`` is invalid or lower than the study's minimum.
        """
        from prognos._export import check_minimum, export_study

        target = expect_path(path, function="StudyResult.export", argument="path")
        if min_cell_count is None:
            effective = self._min_cell_count
        else:
            check_minimum(min_cell_count)
            if min_cell_count < self._min_cell_count:
                raise SpecError(
                    message(
                        "Cannot lower min_cell_count below the study's minimum.",
                        f"This study requires a minimum cell count of at least "
                        f"{self._min_cell_count}.",
                        f"Pass min_cell_count >= {self._min_cell_count} or omit it.",
                        min_cell_count,
                    )
                )
            effective = int(min_cell_count)
        if self._ledger is not None:
            return self._ledger.export(target, min_cell_count=effective)
        if self._parquet_tables is not None:
            if effective > self._min_cell_count:
                raise DataError(
                    message(
                        "Cannot raise min_cell_count on an already-exported Parquet study result.",
                        f"The collected export was written at min_cell_count={self._min_cell_count}"
                        ", so the underlying suppressed counts are not available.",
                        f"Pass min_cell_count={self._min_cell_count} or omit it.",
                        effective,
                    )
                )
            import shutil
            import tempfile
            import zipfile
            from datetime import UTC, datetime

            from prognos._engine.parquet import write_parquet
            from prognos._provenance import prognos_version

            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_dir = Path(tempfile.mkdtemp(prefix=".reexport-pq-", dir=target.parent))
            tmp_zip = target.with_name(f".{target.name}.partial-{os.getpid()}")
            try:
                for tname, tbl in self._parquet_tables.items():
                    write_parquet(tbl, tmp_dir / f"{tname}.parquet")
                runs_tbl = self._parquet_tables["runs"]
                fails_tbl = self._parquet_tables["failures"]
                dbs = sorted(
                    {str(r["database"]) for r in runs_tbl.to_pylist() if r.get("database")}
                    | {str(f["database"]) for f in fails_tbl.to_pylist() if f.get("database")}
                )
                manifest = {
                    "schema": "prognos.results/1.1",
                    "format": "parquet",
                    "study": self._name,
                    "identity": self._identity,
                    "min_cell_count": self._min_cell_count,
                    "prognos_version": prognos_version(),
                    "exported_at": datetime.now(UTC).isoformat(),
                    "databases": dbs,
                    "n_runs": runs_tbl.num_rows,
                    "n_failures": fails_tbl.num_rows,
                    "tables": [f"{t}.parquet" for t in self._parquet_tables],
                    "include_models": False,
                }
                (tmp_dir / "manifest.json").write_text(
                    json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
                with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for fp in sorted(tmp_dir.rglob("*")):
                        if fp.is_file():
                            zf.write(fp, fp.relative_to(tmp_dir).as_posix())
                os.replace(tmp_zip, target)
            except BaseException:
                tmp_zip.unlink(missing_ok=True)
                raise
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            return target
        export_study(
            target,
            name=self._name,
            identity=self._identity,
            min_cell_count=effective,
            developments=self._developments,
            validations=self._validations,
            failures=self.failures,
        )
        return target

    def _summary(
        self,
    ) -> tuple[
        str, str, str | None, list[tuple[str, str, str, str]], list[tuple[str, str, str, str]]
    ]:
        """Return the heading, discrimination header, CI header, finished rows, and failures.

        Counts of people never appear: the summary may be pasted into a message. It
        follows the rule of the other printed summaries (an export with a minimum cell
        count of 5): a metric is printed as suppressed when the outcome counts under it
        are withheld.
        """
        developments, validations = self.n_developments, self.n_validations
        n_failed = self.failures.num_rows if self._is_lazy else len(self._failures)
        heading = (
            f"Study {self._name}: {developments} {'analysis' if developments == 1 else 'analyses'}"
        )
        if validations:
            heading += f" and {validations} validation{'' if validations == 1 else 's'}"
        heading += f" finished, {n_failed} failed"
        if self._is_lazy:
            from collections import defaultdict

            runs_tbl, evals_tbl, metrics_tbl, fails_tbl = self._lazy_source_tables()
            labels_by_run: dict[str, set[str]] = defaultdict(set)
            eval_by_rl: dict[tuple[str, str], dict[str, Any]] = {}
            for er in evals_tbl.to_pylist():
                rid = str(er["run_id"])
                lbl = str(er["label"])
                labels_by_run[rid].add(lbl)
                eval_by_rl[(rid, lbl)] = er
            metrics_by_rl: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            for mr in metrics_tbl.to_pylist():
                if mr["subgroup"] is None:
                    metrics_by_rl[(str(mr["run_id"]), str(mr["label"]))].append(mr)
            outcomes: set[str] = set()
            ci_levels: set[float] = set()
            raw_rows: list[tuple[str, str, str, str, str, str]] = []
            for run in runs_tbl.to_pylist():
                rid = str(run["run_id"])
                kind = str(run["kind"] or "development")
                chosen = self._lazy_primary_label(kind, labels_by_run.get(rid, set()), None)
                ev_meta = eval_by_rl.get((rid, chosen))
                value = "missing"
                interval = ""
                metric_name = "auroc"
                if ev_meta is not None:
                    otype = str(ev_meta["outcome_type"])
                    metric_name = "c_index_uno" if otype == "survival" else "auroc"
                    outcomes.add(metric_name)
                    found = [
                        r
                        for r in metrics_by_rl.get((rid, chosen), ())
                        if r["metric"] == metric_name
                    ]
                    dated = [r for r in found if r["horizon"] is not None]
                    if dated:
                        found = [max(dated, key=lambda r: int(r["horizon"]))]
                    if found:
                        best = found[0]
                        if best["value"] is not None:
                            value = f"{float(best['value']):.3f}"
                            if best["lower"] is not None and best["upper"] is not None:
                                interval = (
                                    f"{float(best['lower']):.3f} to {float(best['upper']):.3f}"
                                )
                        elif best["reason"] == "suppressed":
                            value = "suppressed"
                    # Local ledger print guard (ADR 0011): suppress small counts in console output.
                    if self._ledger is not None and value != "missing":
                        n_v = ev_meta["n"]
                        e_v = ev_meta["n_outcomes"]
                        if (
                            n_v is None
                            or e_v is None
                            or int(n_v) < 5
                            or 0 < int(e_v) < 5
                            or 0 < (int(n_v) - int(e_v)) < 5
                        ):
                            value, interval = "suppressed", ""
                    if interval and ev_meta.get("confidence_level") is not None:
                        ci_levels.add(float(ev_meta["confidence_level"]))
                what = chosen
                if kind == "validation" and bool(run.get("same_source_as_development", True)):
                    what += ", not external"
                raw_rows.append(
                    (
                        str(run["analysis_name"] or rid),
                        str(run["database"] or ""),
                        metric_name,
                        value,
                        what,
                        interval,
                    )
                )
            ci_label: str | None = (
                None
                if not ci_levels
                else (f"{next(iter(ci_levels)):.0%} CI" if len(ci_levels) == 1 else "CI")
            )
            if outcomes == {"c_index_uno"}:
                metric_label = "c_index_uno"
                finished = [
                    (name, db, f"{val} ({what})", ci) for name, db, _, val, what, ci in raw_rows
                ]
            elif len(outcomes) > 1:
                metric_label = "discrimination"
                finished = [
                    (name, db, f"{m}={val} ({what})", ci) for name, db, m, val, what, ci in raw_rows
                ]
            else:
                metric_label = "auroc"
                finished = [
                    (name, db, f"{val} ({what})", ci) for name, db, _, val, what, ci in raw_rows
                ]
            failed = [
                (str(r["analysis"]), str(r["database"] or ""), str(r["stage"]), str(r["error"]))
                for r in fails_tbl.to_pylist()
            ]
            return heading, metric_label, ci_label, finished, failed
        outcomes = set()
        ci_levels = set()
        raw_rows = []
        for item in self._items(None):
            value = "missing"
            interval = ""
            metric_name = "auroc"
            evaluation = item.evaluation
            if evaluation is not None:
                metric_name = "c_index_uno" if evaluation.outcome_type == "survival" else "auroc"
                outcomes.add(metric_name)
                try:
                    headline = evaluation.metric(metric_name)
                except SpecError:
                    headline = None
                if headline is not None and headline.value is not None:
                    value = f"{headline.value:.3f}"
                    if headline.lower is not None and headline.upper is not None:
                        interval = f"{headline.lower:.3f} to {headline.upper:.3f}"
                elif headline is not None and headline.reason == "suppressed":
                    value = "suppressed"
            if value != "missing" and self._withheld_in_print(item):
                value, interval = "suppressed", ""
            if interval and evaluation is not None:
                ci_levels.add(evaluation.confidence_level)
            what = item.label
            if item.kind == "validation" and item.same_source:
                what += ", not external"
            raw_rows.append((item.name, item.database, metric_name, value, what, interval))
        if not ci_levels:
            ci_label: str | None = None
        elif len(ci_levels) == 1:
            only_level = next(iter(ci_levels))
            ci_label = f"{only_level:.0%} CI"
        else:
            ci_label = "CI"
        if outcomes == {"c_index_uno"}:
            metric_label = "c_index_uno"
            finished = [
                (name, db, f"{val} ({what})", ci) for name, db, _, val, what, ci in raw_rows
            ]
        elif len(outcomes) > 1:
            metric_label = "discrimination"
            finished = [
                (name, db, f"{m}={val} ({what})", ci) for name, db, m, val, what, ci in raw_rows
            ]
        else:
            metric_label = "auroc"
            finished = [
                (name, db, f"{val} ({what})", ci) for name, db, _, val, what, ci in raw_rows
            ]
        failed = [(f.analysis, f.database, f.stage, f.error) for f in self._failures]
        return heading, metric_label, ci_label, finished, failed

    @staticmethod
    def _withheld_in_print(item: _Item) -> bool:
        """Return whether a printed summary must hide the metrics of an item.

        A collected result holds what its export showed, where the export's rule has
        already blanked what it withheld; a local result is checked here.
        """
        from prognos._export import _suppressed_horizons, development_withheld, shareable_evaluation

        result = item.result
        evaluation = item.evaluation
        eval_suppressed = (
            evaluation is not None
            and evaluation.outcome_type == "survival"
            and evaluation._exported_minimum is None
            and (last_h := evaluation._last_horizon()) is not None
            and last_h in _suppressed_horizons(evaluation, 5)
        )
        if isinstance(result, ValidationResult):
            if result._predictions is None or evaluation is None:
                return False
            return (
                shareable_evaluation(evaluation, min_cell_count=5).n_outcomes is None
                or eval_suppressed
            )
        if result._predictions is None:
            return False
        return development_withheld(result, min_cell_count=5)[1] or eval_suppressed

    def __str__(self) -> str:
        """Return a plain-text summary: what finished, what failed, the main metric."""
        heading, metric_label, ci_label, finished, failed = self._summary()
        lines = [heading]
        if finished:
            shown = finished[:_MAX_DISPLAY_ROWS]
            extra_finished = len(finished) - len(shown)
            if ci_label is not None:
                header: tuple[str, ...] = ("analysis", "database", metric_label, ci_label)
                table_rows: list[tuple[str, ...]] = [header, *shown]
            else:
                header = ("analysis", "database", metric_label)
                table_rows = [header, *(r[:3] for r in shown)]
            n_cols = len(header)
            widths = [max(len(r[i]) for r in table_rows) for i in range(n_cols)]
            for row in table_rows:
                lines.append(
                    "  " + "  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip()
                )
            if extra_finished > 0:
                lines.append(f"  ... and {extra_finished} more rows")
        if failed:
            has_msg = (
                any(bool(m) for m in self.failures["message"].to_pylist())
                if self._is_lazy
                else any(f.message for f in self._failures)
            )
            if has_msg:
                lines.append("Failed (see .failures for the messages):")
            else:
                lines.append("Failed (the messages stay at the site):")
            shown_failed = failed[:_MAX_DISPLAY_ROWS]
            lines += [f"  {a}  {d}  in {stage}: {error}" for a, d, stage, error in shown_failed]
            if len(failed) > len(shown_failed):
                lines.append(f"  ... and {len(failed) - len(shown_failed)} more failures")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        heading, metric_label, ci_label, finished, failed = self._summary()
        out = f"<p>{html.escape(heading)}</p>"
        if finished:
            shown = finished[:_MAX_DISPLAY_ROWS]
            extra_finished = len(finished) - len(shown)
            if ci_label is not None:
                head = (
                    f"<tr><th>analysis</th><th>database</th>"
                    f"<th>{html.escape(metric_label)}</th><th>{html.escape(ci_label)}</th></tr>"
                )
                cells = "".join(
                    "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>"
                    for row in shown
                )
            else:
                head = (
                    f"<tr><th>analysis</th><th>database</th>"
                    f"<th>{html.escape(metric_label)}</th></tr>"
                )
                cells = "".join(
                    "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row[:3]) + "</tr>"
                    for row in shown
                )
            out += f"<table><thead>{head}</thead><tbody>{cells}</tbody></table>"
            if extra_finished > 0:
                out += f"<p>… and {extra_finished} more rows</p>"
        if failed:
            shown_failed = failed[:_MAX_DISPLAY_ROWS]
            items = "".join(
                f"<li>{html.escape(a)} ({html.escape(d)}) failed in {html.escape(stage)}: "
                f"{html.escape(error)}</li>"
                for a, d, stage, error in shown_failed
            )
            out += f"<ul>{items}</ul>"
            if len(failed) > len(shown_failed):
                out += f"<p>… and {len(failed) - len(shown_failed)} more failures</p>"
        return out

    def __repr__(self) -> str:
        n_fail = self.failures.num_rows if self._is_lazy else len(self._failures)
        return (
            f"StudyResult(name={self._name!r}, developments={self.n_developments}, "
            f"validations={self.n_validations}, failures={n_fail})"
        )


_FAILURE_COLUMNS = ("analysis", "database", "kind", "stage", "error", "message")


@dataclass(frozen=True, slots=True)
class _Failure:
    """One analysis or validation that did not finish.

    ``kind`` is ``"development"`` or ``"validation"``.
    """

    analysis: str
    database: str
    stage: str
    error: str
    message: str
    kind: str = "development"


@dataclass(frozen=True, slots=True)
class _Item:
    """One finished development or validation, as the tables of a study result list it."""

    name: str
    database: str
    kind: str
    label: str
    same_source: bool
    evaluation: Evaluation | None
    missing: str
    result: DevelopmentResult | ValidationResult


def _primary(result: DevelopmentResult) -> Label:
    """Return the label of a development's honest evaluation: test, or cv without one."""
    return "test" if "test" in result.evaluation else "cv"


def _label(result: DevelopmentResult) -> str:
    """Return the name a development is listed under."""
    return result.analysis.name or result.provenance.spec_hash[:12]


def _database(result: DevelopmentResult) -> str:
    """Return the name of the database a development ran on."""
    source = result.provenance.source
    return "" if source is None else source.name


def _validation_label(result: ValidationResult) -> str:
    """Return the name a validation is listed under."""
    return result._name or result.provenance.spec_hash[:12]


def _validation_database(result: ValidationResult) -> str:
    """Return the name of the database a validation ran on."""
    source = result.provenance.source
    return "" if source is None else source.name


def _metric_table(rows: Sequence[Mapping[str, object]], *, with_metric: bool) -> pa.Table:
    """Return the rows of `StudyResult.table` or `StudyResult.compare`."""
    import pyarrow as pa

    fields: list[pa.Field[Any]] = [
        pa.field("analysis", pa.string()),
        pa.field("database", pa.string()),
        pa.field("kind", pa.string()),
        pa.field("label", pa.string()),
    ]
    if with_metric:
        fields += [
            pa.field("same_source_as_development", pa.bool_()),
            pa.field("metric", pa.string()),
        ]
    fields += [
        pa.field("horizon", pa.int64()),
        pa.field("value", pa.float64()),
        pa.field("lower", pa.float64()),
        pa.field("upper", pa.float64()),
        pa.field("reason", pa.string()),
    ]
    schema = pa.schema(fields)
    return pa.Table.from_pylist([dict(row) for row in rows], schema=schema)


_STUDY_FILE = "study.json"
"""The file that declares a saved study; written last."""


_STUDY_KIND = "study"


_STUDY_FORMAT = (1, 0)
"""The format of the study directory this version writes: ``prognos.study/1.0``."""


_MODELS = "models"


_VALIDATION_FIELDS = (
    "model",
    "target",
    "outcome",
    "horizons",
    "recalibrate",
    "start_date",
    "end_date",
    "extra_metrics",
    "subgroups",
    "confidence_level",
    "bootstrap_samples",
    "seed",
    "name",
)


_STUDY_FIELDS = (
    "schema",
    "name",
    "description",
    "min_cell_count",
    "analyses",
    "validations",
    "components",
    "grids",
)


def _travel_error(what: str, why: str, got: object) -> SpecError:
    return SpecError(
        message(
            what,
            why,
            "Use built-in specifications or extensions registered with "
            "@prognos.extend.register, or run this analysis locally with develop.",
            got,
        )
    )


def _encoded_analysis(analysis: Analysis, position: int) -> dict[str, Any]:
    """Return an analysis as it is written into ``study.json``, or say why it cannot travel."""
    from prognos.models import SklearnClassifier

    label = analysis.name or f"analysis {position}"
    if isinstance(analysis.estimator, SklearnClassifier):
        raise _travel_error(
            f"The analysis {label} uses SklearnClassifier, which cannot be part of a study.",
            "A scikit-learn classifier is a Python object, not data, and a study is sent "
            "to other sites as data only.",
            label,
        )
    return encode(analysis)


def _model_of(validation: ModelValidation) -> Model:
    """Return the model of a validation, reading it when it is given as a path."""
    if isinstance(validation.model, Model):
        return validation.model
    return Model.load(validation.model)


def _check_model_path_travels(path: Path, label: str) -> None:
    """Inspect a saved model directory's JSON headers before ``Model.load`` runs.

    Refuses ``shareable: false`` / ``SklearnClassifier`` models with ``SpecError`` before
    ever touching ``skops`` deserialization.
    """
    try:
        header = json.loads((path / "model.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        header = None
    if isinstance(header, Mapping):
        est = header.get("estimator")
        if header.get("shareable") is False or (
            isinstance(est, Mapping)
            and (est.get("type") == "SklearnClassifier" or est.get("shareable") is False)
        ):
            raise _travel_error(
                f"The model of the validation {label} was fitted with SklearnClassifier, which "
                "cannot be part of a study.",
                "Its fitted state is a Python object, not data.",
                label,
            )
    try:
        est_header = json.loads((path / "estimator" / "estimator.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        est_header = None
    if isinstance(est_header, Mapping):
        fmt = est_header.get("format")
        if est_header.get("shareable") is False or (
            isinstance(fmt, str) and fmt.startswith("prognos.skops/")
        ):
            raise _travel_error(
                f"The model of the validation {label} was fitted with SklearnClassifier, which "
                "cannot be part of a study.",
                "Its fitted state is a Python object, not data.",
                label,
            )


def _check_model_travels(model: Model, label: str) -> None:
    """Raise ``SpecError`` if the model's specifications cannot be written as data."""
    from prognos.models import SklearnClassifier

    if isinstance(model.estimator, SklearnClassifier):
        raise _travel_error(
            f"The model of the validation {label} was fitted with SklearnClassifier, which "
            "cannot be part of a study.",
            "Its fitted state is a Python object, not data.",
            label,
        )
    for part in (model.problem, model.covariates, model.estimator, *model.preprocessing):
        encode(part)


def _encoded_validation(validation: ModelValidation, folder: str) -> dict[str, Any]:
    """Return a validation as written into ``study.json``, its model in ``folder``."""
    doc: dict[str, Any] = {
        "model": folder,
        "target": None if validation.target is None else encode(validation.target),
        "outcome": None if validation.outcome is None else encode(validation.outcome),
        "horizons": None if validation.horizons is None else list(validation.horizons),
        "recalibrate": validation.recalibrate,
        "name": validation.name,
    }
    if validation.start_date is not None:
        doc["start_date"] = str(validation.start_date)
    if validation.end_date is not None:
        doc["end_date"] = str(validation.end_date)
    if validation.extra_metrics is not None:
        doc["extra_metrics"] = [encode(m) for m in validation.extra_metrics]
    if validation.subgroups is not None:
        doc["subgroups"] = list(validation.subgroups)
    if validation.confidence_level is not None:
        doc["confidence_level"] = validation.confidence_level
    if validation.bootstrap_samples is not None:
        doc["bootstrap_samples"] = validation.bootstrap_samples
    if validation.seed is not None:
        doc["seed"] = validation.seed
    return doc


def _is_study(directory: Path) -> bool:
    """Return whether a directory holds a study written by prognos.

    A file named ``study.json`` is not enough: another tool's folder can hold one, and
    replacing it would delete that folder's content.
    """
    try:
        document = json.loads((directory / _STUDY_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    schema = document.get("schema") if isinstance(document, dict) else None
    return isinstance(schema, str) and schema.startswith(f"prognos.{_STUDY_KIND}/")


def _encode_factorized_study(
    fac: _FactorizedAnalyses,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Encode a `_FactorizedAnalyses` compactly as deduplicated ``components`` + ``grids``."""
    from prognos.models import SklearnClassifier

    for label, est in fac._estimators:
        if isinstance(est, SklearnClassifier):
            raise _travel_error(
                f"The estimator {label} uses SklearnClassifier, which cannot be part of a study.",
                "A scikit-learn classifier is a Python object, not data, and a study is sent "
                "to other sites as data only.",
                label,
            )
    components: dict[str, Any] = {
        "problems": [encode(p) for p in fac._problems],
        "estimators": [[label, encode(est)] for label, est in fac._estimators],
        "covariates": [
            [label, None if cov is None else encode(cov)] for label, cov in fac._covariates
        ],
        "splits": [[label, None if sp is None else encode(sp)] for label, sp in fac._splits],
        "preprocessing": (
            None if fac._preprocessing is None else [encode(s) for s in fac._preprocessing]
        ),
        "tuning": None if fac._tuning is None else encode(fac._tuning),
        "extra_metrics": [encode(m) for m in fac._extra_metrics],
    }
    grid_entry: dict[str, Any] = {
        "include_cov_label": fac._include_cov_label,
        "horizons": None if fac._horizons is None else list(fac._horizons),
        "subgroups": None if fac._subgroups is None else list(fac._subgroups),
        "confidence_level": fac._confidence_level,
        "bootstrap_samples": fac._bootstrap_samples,
        "ci": fac._ci,
        "detail": fac._detail,
        "max_persons": fac._max_persons,
        "max_outcomes": fac._max_outcomes,
        "seed": fac._seeds[0],
    }
    if len(fac._seeds) > 1:
        grid_entry["seeds"] = list(fac._seeds)
    grids: list[dict[str, Any]] = [grid_entry]
    return components, grids


def _decode_factorized_study(
    components: Mapping[str, Any], grids: Sequence[Mapping[str, Any]], root: Path
) -> _FactorizedAnalyses:
    """Reconstruct `_FactorizedAnalyses` lazily from compact ``components`` + ``grids``."""
    if not isinstance(components, Mapping) or not isinstance(grids, Sequence) or len(grids) != 1:
        raise _not_a_study(
            f"{_STUDY_FILE} has malformed components/grids.",
            "Study.save writes one grid over deduplicated components.",
            root,
        )
    grid = grids[0]
    problems = tuple(decode(p, Problem) for p in components.get("problems", []))
    estimators = tuple(
        (str(label), decode(est, Estimator)) for label, est in components.get("estimators", [])
    )
    covariates = tuple(
        (str(label), None if cov is None else decode(cov, Covariates))
        for label, cov in components.get("covariates", [])
    )
    splits = tuple(
        (str(label), None if sp is None else decode(sp, Split))
        for label, sp in components.get("splits", [])
    )
    raw_prep = components.get("preprocessing")
    preprocessing = (
        None if raw_prep is None else tuple(decode(s, PreprocessingStep) for s in raw_prep)
    )
    raw_tuning = components.get("tuning")
    tuning = None if raw_tuning is None else decode(raw_tuning, Tuning)
    extra_metrics = tuple(decode(m, Metric) for m in components.get("extra_metrics", []))
    raw_horizons = grid.get("horizons")
    raw_subgroups = grid.get("subgroups")
    raw_seeds = grid.get("seeds")
    decoded_seeds = (
        tuple(int(s) for s in raw_seeds) if raw_seeds is not None else (int(grid.get("seed", 0)),)
    )
    return _FactorizedAnalyses(
        problems=problems,
        estimators=estimators,
        covariates=covariates,
        include_cov_label=bool(grid.get("include_cov_label", False)),
        splits=splits,
        preprocessing=preprocessing,
        tuning=tuning,
        horizons=None if raw_horizons is None else tuple(int(h) for h in raw_horizons),
        extra_metrics=extra_metrics,
        subgroups=None if raw_subgroups is None else tuple(raw_subgroups),
        confidence_level=float(grid.get("confidence_level", 0.95)),
        bootstrap_samples=grid.get("bootstrap_samples"),
        ci=grid.get("ci"),
        detail=grid.get("detail", "full"),
        max_persons=grid.get("max_persons"),
        max_outcomes=grid.get("max_outcomes"),
        seeds=decoded_seeds,
    )


def _save_study(study: Study, target: Path) -> None:
    """Write a study directory; see `Study.save`.

    Everything that can be refused is checked before anything is written, and the
    directory is assembled in a staging folder that replaces ``target`` at the end, so a
    failure leaves ``target`` as it was.
    """
    import shutil
    import tempfile

    use_compact = isinstance(study.analyses, _FactorizedAnalyses) and (
        len(study.analyses) > 100
        or len(study.analyses._splits) > 1
        or len(study.analyses._seeds) > 1
    )
    components: dict[str, Any] | None = None
    grids: list[dict[str, Any]] | None = None
    if use_compact:
        assert isinstance(study.analyses, _FactorizedAnalyses)
        components, grids = _encode_factorized_study(study.analyses)
        analyses: list[dict[str, Any]] = []
    else:
        analyses = [_encoded_analysis(a, k) for k, a in enumerate(study.analyses, start=1)]
    models: list[tuple[str, Model]] = []
    validations = []
    for k, validation in enumerate(study.validations, start=1):
        label = validation.name or f"validation {k}"
        if isinstance(validation.model, Model):
            model = validation.model
        else:
            model_path = Path(validation.model)
            _check_model_path_travels(model_path, label)
            model = Model._load_shareable(model_path)
        _check_model_travels(model, label)
        _check_request_horizons(validation, model)
        folder = f"{_MODELS}/validation_{k}"
        models.append((folder, model))
        validations.append(_encoded_validation(validation, folder))
    major, minor = _STUDY_FORMAT
    document: dict[str, Any] = {
        "schema": f"prognos.{_STUDY_KIND}/{major}.{minor}",
        "name": study.name,
        "description": study.description,
        "min_cell_count": study.min_cell_count,
        "analyses": analyses,
        "validations": validations,
    }
    if components is not None and grids is not None:
        document["components"] = components
        document["grids"] = grids
    text = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if target.exists() and (not target.is_dir() or any(target.iterdir())) and not _is_study(target):
        raise DataError(
            message(
                "The path exists and is not a saved study.",
                "Saving would replace what is already there.",
                "Give a new path, an empty directory, or the directory of a study to replace.",
                str(target),
            )
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=f".{target.name}.partial-", dir=target.parent))
    try:
        for folder, model in models:
            try:
                model.save(partial / folder, min_cell_count=study.min_cell_count)
            except NotImplementedError as error:
                raise _travel_error(
                    f"The model in {folder} cannot be saved into the study.",
                    f"Its fitted estimator cannot be written as data: {error}",
                    type(model.estimator).__name__,
                ) from error
        (partial / _STUDY_FILE).write_text(text, encoding="utf-8")
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    if target.exists():
        shutil.rmtree(target)
    os.replace(partial, target)
    logger.info(
        "Study %s saved to %s: %d analyses, %d validations",
        study.name,
        target,
        len(study.analyses),
        len(validations),
    )


def _not_a_study(what: str, why: str, path: Path) -> SpecError:
    return SpecError(message(what, why, "Pass a directory written by Study.save.", str(path)))


def _load_study(root: Path) -> Study:
    """Read a study directory; see `Study.load`."""
    file = root / _STUDY_FILE
    if not file.is_file():
        raise _not_a_study("The directory is not a saved study.", f"It has no {_STUDY_FILE}.", root)
    try:
        document = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise _not_a_study(
            f"{_STUDY_FILE} cannot be read as JSON.", f"Reading it said: {error}", root
        ) from error
    try:
        check_format(document, kind=_STUDY_KIND, version=_STUDY_FORMAT, path=root)
    except DataError as error:
        raise SpecError(str(error)) from error
    unknown = sorted(set(document) - set(_STUDY_FIELDS))
    if unknown:
        raise _not_a_study(
            f"{_STUDY_FILE} has fields this version does not know: {', '.join(unknown)}.",
            "A study file holds only the fields that Study.save writes.",
            root,
        )
    raw_analyses = document.get("analyses", [])
    validations = document.get("validations", [])
    if not isinstance(raw_analyses, list) or not isinstance(validations, list):
        raise _not_a_study(
            f"{_STUDY_FILE} does not hold lists of analyses and validations.",
            "Study.save writes both as lists.",
            root,
        )
    if "components" in document and "grids" in document and not raw_analyses:
        loaded_analyses: Sequence[Analysis] = _decode_factorized_study(
            document["components"], document["grids"], root
        )
    else:
        loaded_analyses = [decode(a, Analysis) for a in raw_analyses]
    return Study(
        name=document.get("name"),
        analyses=loaded_analyses,
        validations=[_decoded_validation(v, root) for v in validations],
        description=document.get("description", ""),
        min_cell_count=document.get("min_cell_count", 5),
    )


def _decoded_validation(data: object, root: Path) -> ModelValidation:
    """Rebuild a validation of ``study.json``, with its model read from the study."""
    if not isinstance(data, dict) or set(data) - set(_VALIDATION_FIELDS) or "model" not in data:
        raise _not_a_study(
            f"A validation in {_STUDY_FILE} is not in the format Study.save writes.",
            f"Each is an object with the fields {', '.join(_VALIDATION_FIELDS)}.",
            root,
        )
    folder = data["model"]
    parts = Path(folder).parts if isinstance(folder, str) else ()
    if not parts or parts[0] != _MODELS or ".." in parts or Path(folder).is_absolute():
        raise _not_a_study(
            f"A validation in {_STUDY_FILE} names a model outside the study's models folder.",
            f"Study.save writes each model into {_MODELS}/ inside the study.",
            root,
        )
    try:
        model = Model._load_shareable(root / folder)
    except DataError as error:
        raise SpecError(
            message(
                f"The study's model in {folder} cannot be read.",
                str(error),
                "Copy the study directory again from the coordinator.",
                str(root / folder),
            )
        ) from error
    target, outcome = data.get("target"), data.get("outcome")
    horizons = data.get("horizons")
    raw_extra = data.get("extra_metrics")
    raw_subgroups = data.get("subgroups")
    return ModelValidation(
        model=model,
        target=None if target is None else decode(target, Cohort),
        outcome=None if outcome is None else decode(outcome, Cohort),
        horizons=None if horizons is None else tuple(horizons),
        recalibrate=data.get("recalibrate", False),
        start_date=data.get("start_date"),
        end_date=data.get("end_date"),
        extra_metrics=None if raw_extra is None else tuple(decode(m, Metric) for m in raw_extra),
        subgroups=None if raw_subgroups is None else tuple(raw_subgroups),
        confidence_level=data.get("confidence_level"),
        bootstrap_samples=data.get("bootstrap_samples"),
        seed=data.get("seed"),
        name=data.get("name"),
    )


def _canonical_hash(content: object) -> str:
    """Return the SHA-256 of ``content`` as canonical JSON."""
    import hashlib

    text = json.dumps(
        content, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_MODEL_SPECIFICATION = (
    "outcome_type",
    "problem",
    "covariates",
    "estimator",
    "preprocessing",
    "horizons",
)
"""The parts of ``model.json`` that say what a model computes."""


_MODEL_SUMMARY_FILES = frozenset({"model.json", "development.json", "covariate_summary.parquet"})
"""Files of a model directory that describe its development, not its risks."""


def _model_identity(model: Model | str | os.PathLike[str]) -> str:
    """Return a hash of what a model computes, the same wherever and however it is stored.

    The model is written to a temporary directory and the files that decide its risks
    are hashed by their content (tables by their rows, JSON by its value, other files by
    their bytes), so that the hash does not depend on the minimum cell count, the
    development summary, or the version of the Parquet writer. A model and the same model
    saved and loaded again have the same identity.
    """
    import hashlib
    import tempfile

    from prognos._engine.parquet import read_parquet

    if not isinstance(model, Model):
        model = Model.load(model)
    with tempfile.TemporaryDirectory(prefix="prognos-identity-") as folder:
        directory = Path(folder) / "model"
        model.save(directory)
        header = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        content: dict[str, object] = {key: header.get(key) for key in _MODEL_SPECIFICATION}
        is_local_sklearn = header.get("shareable") is False
        for file in sorted(directory.rglob("*")):
            name = file.relative_to(directory).as_posix()
            if not file.is_file() or name in _MODEL_SUMMARY_FILES:
                continue
            if is_local_sklearn and name == "estimator/classifier.skops":
                from prognos._backends.sklearn import sklearn_state_digest

                clf = getattr(model.fitted_estimator, "classifier", None)
                content[name] = (
                    sklearn_state_digest(clf)
                    if clf is not None
                    else hashlib.sha256(file.read_bytes()).hexdigest()
                )
            elif file.suffix == ".parquet":
                content[name] = read_parquet(file).to_pylist()
            elif file.suffix == ".json":
                content[name] = json.loads(file.read_text(encoding="utf-8"))
            else:
                content[name] = hashlib.sha256(file.read_bytes()).hexdigest()
    return _canonical_hash(content)


def _analysis_hash_entries(analyses: Sequence[Analysis]) -> list[dict[str, object]]:
    """Compute ``[{"name": a.name, "spec": spec_hash(a)}]`` with sub-spec memoization."""
    import hashlib

    from prognos._codec import _encode_object

    if not isinstance(analyses, _FactorizedAnalyses) or len(analyses) == 0:
        return [{"name": a.name, "spec": spec_hash(a)} for a in analyses]

    # Memoize sub-spec canonical encodings once per unique factor -> exact parity with spec_hash!
    fac = analyses
    sample = fac[0]
    base_encoded = _encode_object(sample, for_hash=True)
    enc_problems = [_encode_object(p, for_hash=True) for p in fac._problems]
    enc_splits = [
        None if sp is None else _encode_object(sp, for_hash=True) for _, sp in fac._splits
    ]
    enc_estimators = [_encode_object(est, for_hash=True) for _, est in fac._estimators]
    enc_covs = [None if c is None else _encode_object(c, for_hash=True) for _, c in fac._covariates]

    entries: list[dict[str, object]] = []
    for p_idx, (problem, ep) in enumerate(zip(fac._problems, enc_problems, strict=True), start=1):
        p_label = problem.name or str(p_idx)
        for (s_label, _), es in zip(fac._splits, enc_splits, strict=True):
            for seed in fac._seeds:
                for (e_label, _), ee in zip(fac._estimators, enc_estimators, strict=True):
                    for (c_label, _), ec in zip(fac._covariates, enc_covs, strict=True):
                        parts = [p_label]
                        if s_label:
                            parts.append(s_label)
                        if len(fac._seeds) > 1:
                            parts.append(f"seed{seed}")
                        parts.append(e_label)
                        if fac._include_cov_label:
                            parts.append(c_label)
                        doc = dict(base_encoded)
                        doc["problem"] = ep
                        doc["covariates"] = ec
                        doc["estimator"] = ee
                        doc["split"] = es
                        doc["seed"] = seed
                        canonical = json.dumps(
                            doc,
                            sort_keys=True,
                            separators=(",", ":"),
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                        entries.append(
                            {
                                "name": "/".join(parts),
                                "spec": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
                            }
                        )
    return entries


def _validation_identity_entry(v: ModelValidation) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": v.name,
        "model": _model_identity(v.model),
        "target": None if v.target is None else spec_hash(v.target),
        "outcome": None if v.outcome is None else spec_hash(v.outcome),
        "horizons": None if v.horizons is None else list(v.horizons),
        "recalibrate": _recalibrate_identity(v),
    }
    if v.start_date is not None:
        entry["start_date"] = str(v.start_date)
    if v.end_date is not None:
        entry["end_date"] = str(v.end_date)
    if v.extra_metrics is not None:
        entry["extra_metrics"] = [spec_hash(m) for m in v.extra_metrics]
    if v.subgroups is not None:
        entry["subgroups"] = list(v.subgroups)
    if v.confidence_level is not None:
        entry["confidence_level"] = v.confidence_level
    if v.bootstrap_samples is not None:
        entry["bootstrap_samples"] = v.bootstrap_samples
    if v.seed is not None:
        entry["seed"] = v.seed
    return entry


def _study_identity(study: Study) -> str:
    """Return the identity of a study: one hash of what it asks for.

    It covers the study's name, each analysis (by its specification hash, and its name,
    under which results are listed) and each validation (its model by content, its
    cohorts, horizons, recalibration and name). It leaves out the description and the
    minimum cell count, which do not change what is computed. Every export stores it, so
    that `collect` can tell whether results belong together.
    """
    return _canonical_hash(
        {
            "name": study.name,
            "analyses": _analysis_hash_entries(study.analyses),
            "validations": [_validation_identity_entry(v) for v in study.validations],
        }
    )
