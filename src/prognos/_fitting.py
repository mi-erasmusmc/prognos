"""The machinery behind ``fit``: candidates, preprocessing inside folds, cross-validation.

One mechanism serves every estimator. A hyperparameter given as a
``Search`` is expanded into candidates; each candidate is fitted on the training rows of
every fold with preprocessing fitted on those rows only, and scored on the pooled
out-of-fold risks.
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from prognos._backends.boosting import _xgboost_requests_gpu, boosting_fold_cache
from prognos._backends.cyclops import (
    ParquetPreloadResult,
    can_stream_steps_to_cyclops,
    compute_multifold_parquet_stats,
    cyclops_fold_cache,
    null_model_variance,
    preload_cyclops_fold,
    preload_cyclops_from_parquet,
    prior_scale_start,
    release_allocator_memory,
    stream_linear_predictor_from_parquet,
)
from prognos._backends.lightgbm import lightgbm_fold_cache
from prognos._engine.native import canonical_csr, native_module
from prognos._errors import DataError, SpecError, message
from prognos._progress import progress_scope
from prognos._seeds import derive_seed
from prognos._tuning import Choice, LogUniform, Search, Tuning, Uniform
from prognos.extend import Estimator, Features, FittedEstimator, FittedStep, TrainingData
from prognos.preprocessing import PreprocessingStep

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "Candidate",
    "CrossValidation",
    "ParquetPreloadResult",
    "apply_steps",
    "auto_search_variance",
    "can_stream_steps_to_cyclops",
    "candidates",
    "cloglog",
    "compute_multifold_parquet_stats",
    "cross_validate",
    "fit_preloaded",
    "fit_steps",
    "log_likelihood",
    "preload_cyclops_from_parquet",
    "preload_cyclops_training",
    "release_allocator_memory",
    "stream_linear_predictor_from_parquet",
    "survival_log_likelihood",
    "take_rows",
]

logger = logging.getLogger("prognos")

Scorer = Callable[["NDArray[np.float64]", "NDArray[np.bool_]"], float]
"""Scores the out-of-fold risks of a binary model against the outcomes; higher is better."""

SurvivalScorer = Callable[
    ["NDArray[np.float64]", "NDArray[np.bool_]", "NDArray[np.int64]", "NDArray[np.int64]"], float
]
"""Scores the out-of-fold risks of a survival model; higher is better.

It is called with the risks of the scored rows (one column per horizon asked), their
outcomes, their days at risk and the fold each row was held out of.
"""


@dataclass(frozen=True, slots=True)
class Candidate:
    """One combination of hyperparameter values.

    Attributes:
        estimator: The estimator with every search replaced by a single value.
        values: The value chosen for each searched hyperparameter, by name.
    """

    estimator: Estimator
    values: Mapping[str, Any]


def _points(search: Search[Any], count: int) -> list[Any]:
    """Return the grid points of one search."""
    if isinstance(search, Choice):
        return list(search.values)
    if isinstance(search, LogUniform):
        low, high = math.log(search.low), math.log(search.high)
        return [math.exp(v) for v in np.linspace(low, high, count).tolist()]
    if isinstance(search, Uniform):
        return [float(v) for v in np.linspace(search.low, search.high, count).tolist()]
    raise SpecError(
        message(
            "The hyperparameter search is of an unknown kind.",
            "Candidates can only be generated from Choice, Uniform and LogUniform.",
            "Use one of those three.",
            search,
        )
    )


def candidates(estimator: Estimator, tuning: Tuning, seed: int) -> list[Candidate]:
    """Expand an estimator's searches into candidates.

    Args:
        estimator: The specification. Fields that hold a ``Search`` are searched.
        tuning: How candidates are generated.
        seed: The run's seed. Random draws use the step ``"tuning"``.

    Returns:
        One candidate per combination, in a fixed order. An estimator without searches
        gives one candidate, itself.
    """
    searched = estimator.search_space()
    if not searched:
        return [Candidate(estimator, {})]

    ranges = [s for s in searched.values() if not isinstance(s, Choice)]
    strategy = tuning.strategy
    if strategy == "auto":
        strategy = "grid" if len(ranges) <= 1 else "random"

    names = list(searched)
    grid = [_points(searched[name], tuning.candidates) for name in names]
    combinations = list(itertools.product(*grid))
    if strategy == "random" and len(combinations) > tuning.candidates:
        rng = np.random.default_rng(derive_seed(seed, "tuning"))
        if ranges:
            # Ranges are drawn afresh, not from the grid, so that more draws cover more values.
            combinations = []
            seen: set[tuple[Any, ...]] = set()
            while len(combinations) < tuning.candidates:
                draw = tuple(_draw(searched[name], rng) for name in names)
                if draw not in seen:
                    seen.add(draw)
                    combinations.append(draw)
        else:
            chosen = rng.choice(len(combinations), size=tuning.candidates, replace=False)
            combinations = [combinations[i] for i in sorted(chosen.tolist())]

    return [
        Candidate(
            estimator.apply_params(dict(zip(names, values, strict=True))),
            dict(zip(names, values, strict=True)),
        )
        for values in combinations
    ]


def _draw(search: Search[Any], rng: np.random.Generator) -> object:
    if isinstance(search, Choice):
        return search.values[int(rng.integers(len(search.values)))]
    if isinstance(search, LogUniform):
        return math.exp(float(rng.uniform(math.log(search.low), math.log(search.high))))
    if isinstance(search, Uniform):
        return float(rng.uniform(search.low, search.high))
    return _points(search, 1)[0]


def take_rows(features: Features, positions: NDArray[np.int64]) -> Features:
    """Return the features of some rows, by position, in the order given."""
    events = getattr(features, "_events", None)
    matrix = features.to_csr()
    native = native_module()
    if native is not None and bool(np.all((positions >= 0) & (positions < matrix.shape[0]))):
        indptr, indices, data = native.take_csr_rows(
            matrix.indptr,
            matrix.indices,
            matrix.data,
            np.ascontiguousarray(positions, dtype=np.int64),
        )
        sliced = canonical_csr(indptr, indices, data, (int(positions.size), matrix.shape[1]))
    else:
        sliced = matrix[positions]
    return Features._from_canonical_csr(
        sliced,
        features.reference,
        row_ids=features.row_ids[positions],
        events=None if events is None else events.take_rows(positions),
    )


def _cyclops_model_kind(estimator: Estimator) -> Literal["lr", "cox"] | None:
    """Return ``"lr"`` or ``"cox"`` for built-in Cyclops estimators, else ``None``."""
    if type(estimator).__module__ != "prognos.models":
        return None
    name = type(estimator).__name__
    if name == "LogisticRegression":
        return "lr"
    if name == "CoxRegression":
        return "cox"
    return None


def preload_cyclops_training(
    estimator: Estimator,
    training: TrainingData,
) -> tuple[dict[Any, Any], TrainingData]:
    """Preload a Cyclops model matrix into a fold cache and replace CSR with a 0-nnz placeholder.

    When ``estimator`` is a built-in Cyclops regression and preloading succeeds, callers that
    drop their previous reference to ``training`` immediately release the Python CSR matrix
    before ``CyclopsModel.fit()`` runs, cutting peak RAM significantly on multi-billion-nnz
    datasets. Returns ``({}, training)`` unchanged when preloading is not applicable.
    """
    model_kind = _cyclops_model_kind(estimator)
    if model_kind is None or training.validation is not None:
        return {}, training
    cache: dict[Any, Any] = {}
    f_mat = training.features.to_csr()
    try:
        loaded = preload_cyclops_fold(
            cache,
            f_mat,
            training.outcome,
            model=model_kind,
            days_at_risk=training.days_at_risk,
        )
    except Exception as error:
        if type(error).__name__ == "CyclopsError":
            return {}, training
        raise
    del f_mat
    if not loaded:
        return {}, training
    placeholder = Features._empty(
        training.features.reference,
        row_ids=training.features.row_ids,
    )
    return cache, dataclasses.replace(training, features=placeholder)


def fit_preloaded(
    estimator: Estimator,
    training: TrainingData,
    cache: dict[Any, Any],
) -> FittedEstimator:
    """Fit ``estimator`` using a ``cache`` prepared by `preload_cyclops_training`."""
    if not cache:
        return estimator.fit(training)
    with cyclops_fold_cache(cache, single_fold=True):
        return estimator.fit(training)


def fit_steps(
    steps: Sequence[PreprocessingStep], training: TrainingData
) -> tuple[list[FittedStep], Features]:
    """Fit preprocessing steps in order, each on the output of the one before.

    Args:
        steps: The step specifications.
        training: The rows to learn from. Only these rows are seen.

    Returns:
        The fitted steps and the transformed training features.
    """
    fitted: list[FittedStep] = []
    current = training.features
    # Drop the initial features reference from the template so transforming step i can
    # release step i-1's CSR immediately when the caller passed its sole reference.
    empty = Features._empty(current.reference.slice(0, 0))
    template = dataclasses.replace(training, features=empty)
    del training
    for step in steps:
        step_td = dataclasses.replace(template, features=current)
        fitted_step = step.fit(step_td)
        del step_td
        current = fitted_step.transform(current)
        fitted.append(fitted_step)
    return fitted, current


def apply_steps(fitted: Sequence[FittedStep], features: Features) -> Features:
    """Apply fitted preprocessing steps in order."""
    current = features
    for step in fitted:
        current = step.transform(current)
    return current


def log_likelihood(risk: NDArray[np.float64], outcome: NDArray[np.bool_]) -> float:
    """Return the mean log-likelihood of binary outcomes under predicted risks.

    Risks are clipped away from 0 and 1 so that one confident mistake does not make the
    score infinite.
    """
    clipped = np.clip(risk, 1e-15, 1 - 1e-15)
    return float(np.mean(np.where(outcome, np.log(clipped), np.log1p(-clipped))))


def cloglog(risk: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``log(-log(1 - risk))``, with risks of 0 and 1 kept finite.

    For a Cox model the complementary log-log of the risk by a horizon is the linear
    predictor plus the log of the baseline hazard by that horizon.
    """
    clipped = np.clip(np.asarray(risk, dtype=np.float64), 1e-300, 1.0 - 1e-16)
    result: NDArray[np.float64] = np.log(-np.log1p(-clipped))
    return result


def survival_log_likelihood(
    risk: NDArray[np.float64],
    outcome: NDArray[np.bool_],
    days_at_risk: NDArray[np.int64],
    group: NDArray[np.int64],
    *,
    linear_predictor: NDArray[np.float64] | None = None,
) -> float:
    """Return the cross-validated partial log-likelihood of out-of-fold survival risks.

    For each fold, the Cox partial log-likelihood (Breslow ties) of its held-out rows,
    among themselves, under ``linear_predictor`` when given and finite, or otherwise
    under the complementary log-log of their risk by the last horizon (the last column of
    ``risk``); the folds' sum is divided by the number of rows. For a Cox model that is
    the linear predictor plus a constant per fold, which the partial likelihood ignores,
    so the score is the one Cyclops maximises to choose the variance (its predictive
    log-likelihood, times the number of folds over the number of rows). Any survival
    model's risks can be scored this way.
    """
    from prognos._backends.survival import partial_log_likelihood

    if linear_predictor is not None:
        lp = np.asarray(linear_predictor, dtype=np.float64)
        if lp.shape == (len(outcome),) and bool(np.all(np.isfinite(lp))):
            score = lp
        else:
            score = cloglog(np.asarray(risk, dtype=np.float64).reshape(len(outcome), -1)[:, -1])
    else:
        score = cloglog(np.asarray(risk, dtype=np.float64).reshape(len(outcome), -1)[:, -1])
    total = 0.0
    for k in np.unique(group).tolist():
        rows = group == k
        total += partial_log_likelihood(score[rows], outcome[rows], days_at_risk[rows])
    return total / max(len(outcome), 1)


@dataclass(frozen=True, slots=True)
class CrossValidation:
    """What cross-validation found.

    Attributes:
        scores: The score of each candidate on the pooled out-of-fold risks; higher is
            better. A candidate that could not be fitted has minus infinity.
        selected: The index of the best candidate. Ties go to the earlier candidate.
        risk: The out-of-fold risk of the selected candidate for every training row, in
            the order of the features given.
        selected_rounds: Median best number of rounds or epochs across the folds of the
            selected candidate, when early stopping ran; otherwise ``None``.
    """

    scores: Sequence[float]
    selected: int
    risk: NDArray[np.float64]
    selected_rounds: int | None = None


def _set_aside(
    person_ids: NDArray[np.int64],
    fraction: float,
    seed: int,
    *,
    outcome: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Split positions into fitting and validation rows, by person, stratified when possible."""
    people = np.unique(person_ids)
    everyone = np.arange(len(person_ids), dtype=np.int64)
    empty = np.empty(0, dtype=np.int64)
    if len(people) < 2:
        return everyone, empty
    rng = np.random.default_rng(seed)
    if outcome is not None:
        pos_people = np.unique(person_ids[outcome])
        neg_people = np.setdiff1d(people, pos_people, assume_unique=True)
        if len(pos_people) < 2 or len(neg_people) < 2:
            # Too few positive or negative people to guarantee both classes in both parts.
            return everyone, empty
        n_pos = min(len(pos_people) - 1, max(1, round(len(pos_people) * fraction)))
        n_neg = min(len(neg_people) - 1, max(1, round(len(neg_people) * fraction)))
        held = np.concatenate(
            [rng.permutation(pos_people)[:n_pos], rng.permutation(neg_people)[:n_neg]]
        )
    else:
        n_held = min(len(people) - 1, max(1, round(len(people) * fraction)))
        held = rng.permutation(people)[:n_held]
    is_validation = np.isin(person_ids, held)
    return np.flatnonzero(~is_validation), np.flatnonzero(is_validation)


@dataclass(slots=True)
class _FoldResult:
    """Outputs collected inside a single CV fold."""

    failed: dict[int, DataError]
    rounds: dict[int, int]
    risks: dict[int, NDArray[np.float64]]
    linear: dict[int, NDArray[np.float64]]
    baselines: dict[int, Any]


@dataclass(slots=True)
class _PreparedFold:
    """Preprocessed fold training rows, held-out features, and persistent fold cache."""

    k: int
    held: NDArray[np.int64]
    training: TrainingData
    held_features: Features
    cache: dict[Any, Any]
    start_variance: float = 1.0
    null_variance: float | None = None


def _validate_fold_splits(
    n_rows: int,
    outcome: NDArray[np.bool_],
    folds: Sequence[NDArray[np.int64]],
) -> tuple[NDArray[np.int64], list[tuple[int, NDArray[np.int64], NDArray[np.int64]]]]:
    """Build per-row fold labels and ``(fold_idx, held, fitting)`` splits."""
    group = np.full(n_rows, -1, dtype=np.int64)
    everyone = np.arange(n_rows, dtype=np.int64)
    fold_splits_idx: list[tuple[int, NDArray[np.int64], NDArray[np.int64]]] = []
    for k, held in enumerate(folds):
        group[held] = k
        fitting = np.setdiff1d(everyone, held, assume_unique=True)
        if not outcome[fitting].any():
            raise DataError(
                message(
                    "The training rows of a fold have no outcomes.",
                    "A model cannot be fitted on them.",
                    "Use fewer folds or more data.",
                    f"fold {k}: {len(fitting)} rows, 0 outcomes",
                )
            )
        fold_splits_idx.append((k, held, fitting))
    return group, fold_splits_idx


def _split_validation_rows(
    base_training: TrainingData,
    fit_features: Features,
    fitting_outcome: NDArray[np.bool_],
    fitting_days: NDArray[np.int64],
    fitting_persons: NDArray[np.int64],
    fraction: float,
    validation_seed: int,
    fold_threads: int,
) -> TrainingData:
    """Set aside person-level validation rows for early stopping when requested."""
    if fraction <= 0:
        return (
            base_training
            if base_training.person_ids is not None
            else dataclasses.replace(base_training, person_ids=fitting_persons)
        )
    keep, aside = _set_aside(
        fitting_persons,
        fraction,
        validation_seed,
        outcome=fitting_outcome,
    )
    if aside.size == 0:
        return (
            base_training
            if base_training.person_ids is not None
            else dataclasses.replace(base_training, person_ids=fitting_persons)
        )
    return dataclasses.replace(
        base_training,
        features=take_rows(fit_features, keep),
        outcome=fitting_outcome[keep],
        days_at_risk=fitting_days[keep],
        person_ids=fitting_persons[keep],
        validation=TrainingData(
            features=take_rows(fit_features, aside),
            outcome=fitting_outcome[aside],
            days_at_risk=fitting_days[aside],
            validation=None,
            seed=base_training.seed,
            threads=fold_threads,
            outcome_type=base_training.outcome_type,
            person_ids=fitting_persons[aside],
        ),
    )


def _store_fitted_fold(
    fitted: Any,  # noqa: ANN401
    candidate_index: int,
    held_features: Features,
    *,
    can_defer_horizons: bool,
    horizons: Sequence[int] | None,
    fold_result: _FoldResult,
) -> None:
    """Record fitted rounds and held-out predictions into ``fold_result``."""
    best_rounds = getattr(fitted, "best_rounds", None)
    if isinstance(best_rounds, int) and not isinstance(best_rounds, bool) and best_rounds >= 1:
        fold_result.rounds[candidate_index] = best_rounds
    if horizons is None:
        fold_result.risks[candidate_index] = np.asarray(
            fitted.predict_risk(held_features), dtype=np.float64
        )
        return
    predict_lp = getattr(fitted, "linear_predictor", None)
    baseline = getattr(fitted, "baseline", None)
    baseline_risk = getattr(baseline, "risk", None)
    baseline_at = getattr(baseline, "at", None)
    if (
        can_defer_horizons
        and callable(predict_lp)
        and callable(baseline_risk)
        and callable(baseline_at)
    ):
        baseline_at(horizons)
        lp = np.asarray(predict_lp(held_features), dtype=np.float64)
        if lp.shape == (held_features.n_rows,) and bool(np.all(np.isfinite(lp))):
            fold_result.linear[candidate_index] = lp
            fold_result.baselines[candidate_index] = baseline
            return
    fold_result.risks[candidate_index] = np.asarray(
        fitted.predict_risk(held_features, horizons=horizons), dtype=np.float64
    )
    if callable(predict_lp):
        fold_result.linear[candidate_index] = np.asarray(
            predict_lp(held_features), dtype=np.float64
        )


def _fit_and_predict_fold(
    estimator: Estimator,
    candidate_index: int,
    training: TrainingData,
    held_features: Features,
    *,
    can_defer_horizons: bool,
    horizons: Sequence[int] | None,
    fold_result: _FoldResult,
) -> None:
    """Fit ``estimator`` on one fold and store its held-out predictions into ``fold_result``."""
    try:
        fitted = estimator.fit(training)
    except DataError as error:
        fold_result.failed[candidate_index] = error
        return
    _store_fitted_fold(
        fitted,
        candidate_index,
        held_features,
        can_defer_horizons=can_defer_horizons,
        horizons=horizons,
        fold_result=fold_result,
    )


def _assemble_selected_risk(
    selected: int,
    *,
    fold_splits: Sequence[tuple[int, NDArray[np.int64], NDArray[np.int64]]],
    fold_results: Sequence[_FoldResult],
    n_rows: int,
    horizons: Sequence[int] | None,
) -> NDArray[np.float64]:
    """Assemble full out-of-fold risk array for the chosen candidate index."""
    if horizons is None:
        selected_risk = np.full(n_rows, np.nan, dtype=np.float64)
        for (_, held, _), fr in zip(fold_splits, fold_results, strict=True):
            selected_risk[held] = fr.risks[selected]
        return selected_risk
    return _materialize_survival_risk(
        selected,
        fold_splits=fold_splits,
        fold_results=fold_results,
        n_rows=n_rows,
        horizons=horizons,
    )


def _materialize_survival_risk(
    c: int,
    *,
    fold_splits: Sequence[tuple[int, NDArray[np.int64], NDArray[np.int64]]],
    fold_results: Sequence[_FoldResult],
    n_rows: int,
    horizons: Sequence[int],
) -> NDArray[np.float64]:
    """Assemble ``(n_rows, len(horizons))`` out-of-fold survival risks for one candidate."""
    risk = np.full((n_rows, len(horizons)), np.nan, dtype=np.float64)
    for (_, held, _), fr in zip(fold_splits, fold_results, strict=True):
        if c in fr.baselines and c in fr.linear:
            risk[held] = fr.baselines[c].risk(fr.linear[c], horizons)
        else:
            risk[held] = fr.risks[c]
    return risk


def _score_candidate(
    c: int,
    *,
    fold_splits: Sequence[tuple[int, NDArray[np.int64], NDArray[np.int64]]],
    fold_results: Sequence[_FoldResult],
    n_rows: int,
    scored: NDArray[np.int64],
    outcome: NDArray[np.bool_],
    days_at_risk: NDArray[np.int64],
    group: NDArray[np.int64],
    horizons: Sequence[int] | None,
    scorer: Scorer | SurvivalScorer,
) -> float:
    """Score candidate ``c`` from fold outputs without retaining unused risk tensors."""
    if horizons is None:
        cand_risk = np.full(n_rows, np.nan, dtype=np.float64)
        for (_, held, _), fr in zip(fold_splits, fold_results, strict=True):
            cand_risk[held] = fr.risks[c]
        return cast("Scorer", scorer)(cand_risk[scored], outcome[scored])

    has_all_lp = all(c in fr.linear for fr in fold_results)
    if scorer is survival_log_likelihood and has_all_lp:
        cand_lp = np.full(n_rows, np.nan, dtype=np.float64)
        for (_, held, _), fr in zip(fold_splits, fold_results, strict=True):
            cand_lp[held] = fr.linear[c]
        if bool(np.all(np.isfinite(cand_lp[scored]))):
            return survival_log_likelihood(
                np.empty((scored.size, 0), dtype=np.float64),
                outcome[scored],
                days_at_risk[scored],
                group[scored],
                linear_predictor=cand_lp[scored],
            )

    all_deferred = all(c in fr.baselines and c in fr.linear for fr in fold_results)
    if all_deferred and bool(getattr(scorer, "_last_horizon_only", False)):
        last_risk = np.full((n_rows, 1), np.nan, dtype=np.float64)
        last_horizon = (horizons[-1],)
        for (_, held, _), fr in zip(fold_splits, fold_results, strict=True):
            last_risk[held, 0] = fr.baselines[c].risk(fr.linear[c], last_horizon)[:, 0]
        return cast("SurvivalScorer", scorer)(
            last_risk[scored], outcome[scored], days_at_risk[scored], group[scored]
        )

    cand_risk = _materialize_survival_risk(
        c,
        fold_splits=fold_splits,
        fold_results=fold_results,
        n_rows=n_rows,
        horizons=horizons,
    )
    if scorer is survival_log_likelihood and has_all_lp:
        cand_lp = np.full(n_rows, np.nan, dtype=np.float64)
        for (_, held, _), fr in zip(fold_splits, fold_results, strict=True):
            cand_lp[held] = fr.linear[c]
        return survival_log_likelihood(
            cand_risk[scored],
            outcome[scored],
            days_at_risk[scored],
            group[scored],
            linear_predictor=cand_lp[scored],
        )
    return cast("SurvivalScorer", scorer)(
        cand_risk[scored], outcome[scored], days_at_risk[scored], group[scored]
    )


def _available_memory_bytes() -> int | None:
    """Return available system RAM in bytes from ``/proc/meminfo`` on Linux, or ``None``."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except (OSError, ValueError):
        return None
    return None


def _effective_fold_workers(
    threads: int,
    n_folds: int,
    *,
    nnz: int,
    bytes_per_nnz: int,
) -> int:
    """Cap parallel CV fold workers so concurrent folds fit comfortably in available RAM."""
    desired = min(threads, n_folds)
    env_cap = os.environ.get("PROGNOS_MAX_FOLD_WORKERS")
    if env_cap:
        try:
            cap = int(env_cap)
            if cap >= 1:
                desired = min(desired, cap)
        except ValueError:
            pass
    if desired <= 1 or nnz <= 0 or n_folds <= 1:
        return desired
    avail = _available_memory_bytes()
    if avail is None:
        return desired
    fold_bytes = max(1, int(nnz * (1.0 - 1.0 / n_folds) * bytes_per_nnz))
    budget_workers = int(0.55 * avail) // fold_bytes
    return max(1, min(desired, budget_workers))


def _store_streamed_linear_fold(
    fitted: Any,  # noqa: ANN401
    candidate_index: int,
    lp: NDArray[np.float64],
    *,
    can_defer_horizons: bool,
    horizons: Sequence[int] | None,
    fold_result: _FoldResult,
) -> bool:
    """Store held-out predictions directly from a streamed linear predictor, if finite."""
    if not bool(np.all(np.isfinite(lp))):
        return False
    best_rounds = getattr(fitted, "best_rounds", None)
    if isinstance(best_rounds, int) and not isinstance(best_rounds, bool) and best_rounds >= 1:
        fold_result.rounds[candidate_index] = best_rounds
    if horizons is None:
        fold_result.risks[candidate_index] = np.asarray(1.0 / (1.0 + np.exp(-lp)), dtype=np.float64)
        return True
    baseline = getattr(fitted, "baseline", None)
    baseline_risk = getattr(baseline, "risk", None)
    baseline_at = getattr(baseline, "at", None)
    if not (callable(baseline_risk) and callable(baseline_at)):
        return False
    if can_defer_horizons:
        baseline_at(horizons)
        fold_result.linear[candidate_index] = lp
        fold_result.baselines[candidate_index] = baseline
        return True
    fold_result.risks[candidate_index] = np.asarray(baseline_risk(lp, horizons), dtype=np.float64)
    fold_result.linear[candidate_index] = lp
    return True


def cross_validate(
    options: Sequence[Candidate],
    steps: Sequence[PreprocessingStep],
    features: Features,
    outcome: NDArray[np.bool_],
    days_at_risk: NDArray[np.int64],
    person_ids: NDArray[np.int64],
    folds: Sequence[NDArray[np.int64]],
    *,
    scorer: Scorer | SurvivalScorer,
    seed: int,
    threads: int,
    horizons: Sequence[int] | None = None,
    row_loader: Callable[[NDArray[np.int64]], Features] | None = None,
    total_nnz: int | None = None,
    parquet_preloader: Callable[..., ParquetPreloadResult | None] | None = None,
    parquet_predictor: Callable[..., NDArray[np.float64] | None] | None = None,
) -> CrossValidation:
    """Fit every candidate on every fold's training rows and score the held-out risks.

    Args:
        options: The candidates.
        steps: Preprocessing, fitted afresh inside every fold.
        features: The raw covariates of the training rows.
        outcome: The outcome of each row of ``features``.
        days_at_risk: The days at risk of each row.
        person_ids: The person of each row, for setting validation rows aside.
        folds: For each fold, the positions (in ``features``) of its held-out rows.
        scorer: Turns risks and outcomes into a score where higher is better. With
            ``horizons`` it is a `SurvivalScorer`, also given the days at risk and
            the fold of each row.
        seed: The run's seed. In fold ``k`` the preprocessing gets the seed of the step
            ``"fit.fold_<k>.preprocessing"``, every candidate's estimator that of
            ``"fit.fold_<k>.estimator"``, and the rows set aside for early stopping are
            drawn with ``"fit.fold_<k>.validation_rows"``.
        threads: Threads an estimator may use.
        horizons: For a survival model, the days at risk to predict the risk by; the
            risks then have one column per horizon. ``None`` for a binary model.
        row_loader: Optional callback loading raw fold features by positions in
            ``features``, avoiding holding a full-train CSR alongside fold CSRs.
        total_nnz: Optional estimated total non-zeros of ``features`` for RAM budgeting.
        parquet_preloader: Optional callback streaming Parquet covariates directly into a
            preloaded ``CyclopsData`` cache without building a fold CSR matrix.
        parquet_predictor: Optional callback streaming held-out linear predictors directly
            from Parquet for fitted sparse linear models without building a held-out CSR.

    Returns:
        The scores, the selected candidate and its out-of-fold risks.

    Raises:
        DataError: If the training rows of a fold have no outcomes.
    """
    n_rows = features.n_rows
    group, fold_splits_idx = _validate_fold_splits(n_rows, outcome, folds)

    can_defer_horizons = horizons is not None and (
        scorer is survival_log_likelihood or bool(getattr(scorer, "_last_horizon_only", False))
    )
    is_tree = any(
        type(option.estimator).__name__
        in ("XGBoost", "LightGBM", "SurvivalXGBoost", "SurvivalLightGBM")
        for option in options
    )
    uses_gpu = any(
        type(option.estimator).__name__ in ("XGBoost", "SurvivalXGBoost")
        and _xgboost_requests_gpu(option.estimator)
        for option in options
    )
    lgb_mcs_vals = [
        int(mcs)
        for option in options
        if type(option.estimator).__name__ in ("LightGBM", "SurvivalLightGBM")
        and isinstance(mcs := getattr(option.estimator, "min_child_samples", None), int)
        and not isinstance(mcs, bool)
    ]
    lgb_min_mcs = min(lgb_mcs_vals) if lgb_mcs_vals else None
    run_parallel = (
        threads > 1
        and len(folds) > 1
        and len(options) > 0
        and not uses_gpu
        and all(
            type(option.estimator).parallel_folds or type(option.estimator)._parallel_folds
            for option in options
        )
        and all(type(step).__module__ == "prognos.preprocessing" for step in steps)
        and ((not is_tree) or threads >= 2 * len(folds))
    )

    can_stream_cv = (
        parquet_preloader is not None
        and len(options) > 0
        and len({_cyclops_model_kind(opt.estimator) for opt in options}) == 1
        and _cyclops_model_kind(options[0].estimator) is not None
        and all(type(opt.estimator).validation_fraction == 0.0 for opt in options)
    )
    effective_nnz = int(total_nnz) if total_nnz is not None else int(features.to_csr().nnz)
    est_name = type(options[0].estimator).__name__ if options else "model"
    verb = "Tuning" if len(options) > 1 else "Cross-validating"
    total_fits = len(folds) * len(options)
    done_fits = 0
    done_lock = threading.Lock()
    t_cv0 = time.perf_counter()

    def _run_fold(
        k: int,
        held: NDArray[np.int64],
        fitting: NDArray[np.int64],
        *,
        fold_threads: int,
        skip_failed: set[int],
        on_fit_done: Callable[[], None],
    ) -> _FoldResult:
        step = f"fit.fold_{k}"
        estimator_seed = derive_seed(seed, f"{step}.estimator")
        fold_result = _FoldResult(failed={}, rounds={}, risks={}, linear={}, baselines={})
        validation_seed = derive_seed(seed, f"{step}.validation_rows")

        streamed: ParquetPreloadResult | None = None
        if can_stream_cv and parquet_preloader is not None:
            streamed = parquet_preloader(
                fitting,
                outcome[fitting],
                days_at_risk[fitting],
                options[0].estimator,
                steps,
                compute_search_stats=False,
                fold_index=k,
                max_threads=fold_threads,
            )

        cv_outcome_type = (
            type(options[0].estimator).outcome_type
            if options
            else ("survival" if horizons is not None else "binary")
        )
        if streamed is not None:
            fitted_steps = streamed.fitted_steps
            placeholder = Features._empty(
                streamed.kept_reference,
                row_ids=features.row_ids[fitting],
            )
            stream_td = TrainingData(
                features=placeholder,
                outcome=outcome[fitting],
                days_at_risk=days_at_risk[fitting],
                validation=None,
                seed=estimator_seed,
                threads=fold_threads,
                outcome_type=cv_outcome_type,
                person_ids=person_ids[fitting],
            )
            fold_cache = streamed.cache
            del streamed
            if len(options) == 1:
                if 0 in skip_failed:
                    on_fit_done()
                    return fold_result
                fitted_obj: Any = None
                with cyclops_fold_cache(fold_cache, single_fold=True):
                    try:
                        fitted_obj = options[0].estimator.fit(stream_td)
                    except DataError as error:
                        fold_result.failed[0] = error
                on_fit_done()
                del stream_td, fold_cache
                if effective_nnz >= 10_000_000:
                    release_allocator_memory()
                if 0 in fold_result.failed:
                    return fold_result
                if parquet_predictor is not None:
                    streamed_lp = parquet_predictor(
                        held, fitted_obj, fitted_steps, max_threads=fold_threads
                    )
                    if streamed_lp is not None and _store_streamed_linear_fold(
                        fitted_obj,
                        0,
                        streamed_lp,
                        can_defer_horizons=can_defer_horizons,
                        horizons=horizons,
                        fold_result=fold_result,
                    ):
                        return fold_result
                held_raw = row_loader(held) if row_loader is not None else take_rows(features, held)
                held_features = apply_steps(fitted_steps, held_raw)
                del held_raw
                _store_fitted_fold(
                    fitted_obj,
                    0,
                    held_features,
                    can_defer_horizons=can_defer_horizons,
                    horizons=horizons,
                    fold_result=fold_result,
                )
                return fold_result

            fitted_objs: list[tuple[int, Any]] = []
            with cyclops_fold_cache(fold_cache, single_fold=True):
                for c, option in enumerate(options):
                    if c in skip_failed:
                        on_fit_done()
                        continue
                    try:
                        fitted_objs.append((c, option.estimator.fit(stream_td)))
                    except DataError as error:
                        fold_result.failed[c] = error
                    on_fit_done()
            del stream_td, fold_cache
            if effective_nnz >= 10_000_000:
                release_allocator_memory()
            if fitted_objs:
                remaining_objs: list[tuple[int, Any]] = []
                if parquet_predictor is not None:
                    for c, fitted_c in fitted_objs:
                        streamed_lp = parquet_predictor(
                            held, fitted_c, fitted_steps, max_threads=fold_threads
                        )
                        if not (
                            streamed_lp is not None
                            and _store_streamed_linear_fold(
                                fitted_c,
                                c,
                                streamed_lp,
                                can_defer_horizons=can_defer_horizons,
                                horizons=horizons,
                                fold_result=fold_result,
                            )
                        ):
                            remaining_objs.append((c, fitted_c))
                else:
                    remaining_objs = fitted_objs
                if remaining_objs:
                    held_raw = (
                        row_loader(held) if row_loader is not None else take_rows(features, held)
                    )
                    held_features = apply_steps(fitted_steps, held_raw)
                    del held_raw
                    for c, fitted_c in remaining_objs:
                        _store_fitted_fold(
                            fitted_c,
                            c,
                            held_features,
                            can_defer_horizons=can_defer_horizons,
                            horizons=horizons,
                            fold_result=fold_result,
                        )
            return fold_result

        fold_raw = row_loader(fitting) if row_loader is not None else take_rows(features, fitting)
        fold_raw_box = [fold_raw]
        del fold_raw
        fitted_steps, fit_features = fit_steps(
            steps,
            TrainingData(
                features=fold_raw_box.pop(),
                outcome=outcome[fitting],
                days_at_risk=days_at_risk[fitting],
                validation=None,
                seed=derive_seed(seed, f"{step}.preprocessing"),
                threads=fold_threads,
                outcome_type=cv_outcome_type,
                person_ids=person_ids[fitting],
            ),
        )
        base_training = TrainingData(
            features=fit_features,
            outcome=outcome[fitting],
            days_at_risk=days_at_risk[fitting],
            validation=None,
            seed=estimator_seed,
            threads=fold_threads,
            outcome_type=cv_outcome_type,
            person_ids=person_ids[fitting],
        )

        if len(options) == 1:
            if 0 in skip_failed:
                on_fit_done()
                return fold_result
            fraction = type(options[0].estimator).validation_fraction
            split_td = _split_validation_rows(
                base_training,
                fit_features,
                outcome[fitting],
                days_at_risk[fitting],
                person_ids[fitting],
                fraction,
                validation_seed,
                fold_threads,
            )
            del base_training, fit_features
            fitted_obj: Any = None
            fold_cache, split_td = preload_cyclops_training(options[0].estimator, split_td)
            with (
                boosting_fold_cache(),
                lightgbm_fold_cache(min_child_samples=lgb_min_mcs),
                cyclops_fold_cache(fold_cache, single_fold=bool(fold_cache)),
            ):
                try:
                    fitted_obj = options[0].estimator.fit(split_td)
                except DataError as error:
                    fold_result.failed[0] = error
            on_fit_done()
            del split_td, fold_cache
            if 0 in fold_result.failed:
                return fold_result
            held_raw = row_loader(held) if row_loader is not None else take_rows(features, held)
            held_features = apply_steps(fitted_steps, held_raw)
            del held_raw
            _store_fitted_fold(
                fitted_obj,
                0,
                held_features,
                can_defer_horizons=can_defer_horizons,
                horizons=horizons,
                fold_result=fold_result,
            )
            return fold_result

        fold_splits: dict[float, TrainingData] = {}
        unique_fractions = {type(option.estimator).validation_fraction for option in options}
        if len(unique_fractions) == 1:
            only_frac = next(iter(unique_fractions))
            fold_splits[only_frac] = _split_validation_rows(
                base_training,
                fit_features,
                outcome[fitting],
                days_at_risk[fitting],
                person_ids[fitting],
                only_frac,
                validation_seed,
                fold_threads,
            )
            del base_training, fit_features
        held_raw = row_loader(held) if row_loader is not None else take_rows(features, held)
        held_features = apply_steps(fitted_steps, held_raw)
        del held_raw
        with (
            boosting_fold_cache(),
            lightgbm_fold_cache(min_child_samples=lgb_min_mcs),
            cyclops_fold_cache(),
        ):
            for c, option in enumerate(options):
                if c in skip_failed:
                    on_fit_done()
                    continue
                fraction = type(option.estimator).validation_fraction
                if fraction not in fold_splits:
                    fold_splits[fraction] = _split_validation_rows(
                        base_training,
                        fit_features,
                        outcome[fitting],
                        days_at_risk[fitting],
                        person_ids[fitting],
                        fraction,
                        validation_seed,
                        fold_threads,
                    )
                _fit_and_predict_fold(
                    option.estimator,
                    c,
                    fold_splits[fraction],
                    held_features,
                    can_defer_horizons=can_defer_horizons,
                    horizons=horizons,
                    fold_result=fold_result,
                )
                on_fit_done()
        return fold_result

    is_cox = horizons is not None and not is_tree
    fold_bytes_per_nnz = 64 if is_tree else (36 if is_cox else (16 if can_stream_cv else 28))
    max_workers = (
        _effective_fold_workers(
            threads,
            len(folds),
            nnz=effective_nnz,
            bytes_per_nnz=fold_bytes_per_nnz,
        )
        if run_parallel
        else 1
    )
    run_parallel = run_parallel and max_workers > 1
    fold_results: list[_FoldResult] = []
    with progress_scope(f"{verb} {est_name}: 0/{total_fits} fits ({len(folds)} folds)") as prog:

        def _mark_fit_done() -> None:
            nonlocal done_fits
            with done_lock:
                done_fits += 1
                current_done = done_fits
            prog.update(f"{verb} {est_name}: {current_done}/{total_fits} fits ({len(folds)} folds)")

        if run_parallel:
            fold_threads = max(1, threads // max_workers)
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [
                    pool.submit(
                        _run_fold,
                        k,
                        held,
                        fitting,
                        fold_threads=fold_threads,
                        skip_failed=set(),
                        on_fit_done=_mark_fit_done,
                    )
                    for k, held, fitting in fold_splits_idx
                ]
                fold_results = [future.result() for future in futures]
        else:
            seen_failed: set[int] = set()
            for k, held, fitting in fold_splits_idx:
                fr = _run_fold(
                    k,
                    held,
                    fitting,
                    fold_threads=threads,
                    skip_failed=seen_failed,
                    on_fit_done=_mark_fit_done,
                )
                seen_failed.update(fr.failed)
                fold_results.append(fr)
    logger.info(
        "%s %s finished (%d folds, %d %s) in %.1fs",
        verb,
        est_name,
        len(folds),
        len(options),
        "candidate" if len(options) == 1 else "candidates",
        time.perf_counter() - t_cv0,
    )
    if effective_nnz >= 10_000_000:
        release_allocator_memory()

    failed: dict[int, DataError] = {}
    rounds_by_candidate: list[list[int]] = [[] for _ in options]
    for k, fr in enumerate(fold_results):
        for c, option in enumerate(options):
            if c in fr.failed and c not in failed:
                # One candidate that cannot be fitted (a variance at which the solver
                # gives up, say) must not stop the search: it is scored as the worst.
                failed[c] = fr.failed[c]
                logger.warning(
                    "Candidate %d (%s) could not be fitted in fold %d and is left out of "
                    "the search.",
                    c,
                    dict(option.values),
                    k,
                )
            elif c in fr.rounds and c not in failed:
                rounds_by_candidate[c].append(fr.rounds[c])

    scored = np.concatenate(folds) if folds else np.empty(0, dtype=np.int64)
    if len(failed) == len(options):
        raise next(iter(failed.values()))

    scores = [
        -math.inf
        if c in failed
        else _score_candidate(
            c,
            fold_splits=fold_splits_idx,
            fold_results=fold_results,
            n_rows=n_rows,
            scored=scored,
            outcome=outcome,
            days_at_risk=days_at_risk,
            group=group,
            horizons=horizons,
            scorer=scorer,
        )
        for c in range(len(options))
    ]
    finite_scores = [s if math.isfinite(s) else -math.inf for s in scores]
    selected = int(np.argmax(finite_scores))
    chosen_rounds = rounds_by_candidate[selected]
    selected_rounds = max(1, round(float(np.median(chosen_rounds)))) if chosen_rounds else None
    selected_risk = _assemble_selected_risk(
        selected,
        fold_splits=fold_splits_idx,
        fold_results=fold_results,
        n_rows=n_rows,
        horizons=horizons,
    )
    return CrossValidation(
        scores=finite_scores,
        selected=selected,
        risk=selected_risk,
        selected_rounds=selected_rounds,
    )


_TIE = 1e-12
_STD_STEP = 10.0
_UP_STEP = math.sqrt(10.0)
_STOP_BY_Y = 0.01
_STOP_BY_X = math.log(1.5)
_REFINE_STOP_BY_X = math.log(1.15)
_SAME_LOG_TOL = 1e-9


def _above(a: float, b: float) -> bool:
    """Return whether ``a`` exceeds ``b`` beyond floating-point rounding."""
    return a > b + _TIE * max(abs(a), abs(b))


def _first_best(m: NDArray[np.float64]) -> int:
    """Return the first index achieving within ``_TIE`` of the maximum score."""
    peak = float(np.max(m))
    threshold = peak - _TIE * abs(peak)
    matches = np.flatnonzero(m >= threshold)
    return int(matches[0]) if matches.size else int(np.argmax(m))


def _same_variance(a: float, b: float) -> bool:
    """Return whether two positive variances agree within ``_SAME_LOG_TOL`` in log space."""
    return a > 0.0 and b > 0.0 and abs(math.log(a) - math.log(b)) < _SAME_LOG_TOL


def _has_tried(tried: Sequence[float], target: float) -> bool:
    """Return whether ``target`` matches any already-evaluated variance."""
    return any(_same_variance(target, existing) for existing in tried)


def _quadratic_log_fit(
    x: NDArray[np.float64],
    m: NDArray[np.float64],
    s: NDArray[np.float64],
) -> tuple[float, float, float]:
    """Fit ``m ~ c0 + c1 * log(x) + c2 * log(x)^2`` weighted by inverse fold SD."""
    nan = float("nan")
    positive = np.isfinite(s) & (s > 0.0)
    zero_adjust = 100.0 / float(np.min(s[positive])) if np.any(positive) else 1.0
    weights = np.where(positive, 1.0 / np.where(positive, s, 1.0), zero_adjust)
    log_x = np.log(x)
    design = np.column_stack([np.ones_like(log_x), log_x, log_x * log_x])
    weighted = design * weights[:, np.newaxis]
    try:
        coefficients = np.linalg.solve(weighted.T @ design, weighted.T @ m)
    except np.linalg.LinAlgError:
        return (nan, nan, nan)
    c0, c1, c2 = float(coefficients[0]), float(coefficients[1]), float(coefficients[2])
    if not (math.isfinite(c0) and math.isfinite(c1) and math.isfinite(c2)):
        return (nan, nan, nan)
    return (c0, c1, c2)


def _uni_modal_step(
    x: NDArray[np.float64],
    m: NDArray[np.float64],
    s: NDArray[np.float64],
    *,
    low: float,
    high: float,
    std_step: float = _STD_STEP,
    up_step: float = _UP_STEP,
    stop_by_y: float = _STOP_BY_Y,
    stop_by_x: float = _STOP_BY_X,
    local_fit: bool = True,
) -> tuple[bool, float, float]:
    """Advance one step of unimodal bracketing / quadratic log-variance interpolation."""
    best_idx = _first_best(m)
    best = float(x[best_idx])
    best_m = float(m[best_idx])
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ms = m[order]
    ss = s[order]
    count = int(xs.size)
    if count == 1:
        next_v = (
            float(xs[0]) * up_step if _same_variance(float(xs[0]), low) else float(xs[0]) / std_step
        )
        return (True, next_v, best_m)
    if count == 2:
        if _above(float(ms[0]), float(ms[1])):
            return (True, float(xs[0]) / std_step, best_m)
        return (True, float(xs[1]) * up_step, best_m)
    if float(xs[0]) == best:
        return (best > 0.0, best / std_step, best_m)
    if float(xs[-1]) == best:
        return (math.isfinite(best) and best < high * _STD_STEP, best * up_step, best_m)

    b = int(np.flatnonzero(xs == best)[0])
    if local_fit:
        c0, c1, c2 = _quadratic_log_fit(xs[b - 1 : b + 2], ms[b - 1 : b + 2], ss[b - 1 : b + 2])
    else:
        c0, c1, c2 = _quadratic_log_fit(xs, ms, ss)
    if not (math.isfinite(c2) and c2 < -1e-12 * max(1.0, abs(best_m))):
        return (False, best, best_m)
    log_argmax = -c1 / (2.0 * c2)
    expected_max = -c1 * c1 / (4.0 * c2) + c0
    clamped_log = min(max(log_argmax, math.log(float(xs[b - 1]))), math.log(float(xs[b + 1])))
    next_v = math.exp(clamped_log)
    more = True
    if (
        best_m == 0.0
        or (expected_max - best_m) / abs(best_m) < stop_by_y
        or abs(clamped_log - math.log(best)) < stop_by_x
    ):
        more = False
    return (more, next_v, expected_max)


def _fold_mean_and_sd(
    fold_score_history: Sequence[NDArray[np.float64]],
    valid_indices: Sequence[int],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return fold means and population SDs across valid evaluated variances."""
    mat = np.vstack([fold_score_history[i] for i in valid_indices])
    means = np.mean(mat, axis=1)
    sds = np.sqrt(np.maximum(np.mean(mat * mat, axis=1) - means * means, 0.0))
    return mat, means, sds


def _per_fold_search_scores(
    *,
    fold_splits: Sequence[tuple[int, NDArray[np.int64], NDArray[np.int64]]],
    fold_results: Sequence[_FoldResult],
    outcome: NDArray[np.bool_],
    days_at_risk: NDArray[np.int64],
    horizons: Sequence[int] | None,
    scorer: Scorer | SurvivalScorer,
    pooled_score: float,
) -> NDArray[np.float64]:
    """Compute per-fold search scores (totals for log-likelihoods) matching ``autoSearch``."""
    n_folds = len(fold_splits)
    if not math.isfinite(pooled_score):
        return np.full(n_folds, math.nan, dtype=np.float64)
    if horizons is None and scorer is log_likelihood:
        scores = np.empty(n_folds, dtype=np.float64)
        for idx, (_, held, _) in enumerate(fold_splits):
            clipped = np.clip(fold_results[idx].risks[0], 1e-15, 1.0 - 1e-15)
            y_h = outcome[held]
            scores[idx] = float(np.sum(np.where(y_h, np.log(clipped), np.log1p(-clipped))))
        return scores
    if horizons is not None and scorer is survival_log_likelihood:
        from prognos._backends.survival import partial_log_likelihood

        scores = np.empty(n_folds, dtype=np.float64)
        for idx, (_, held, _) in enumerate(fold_splits):
            fr = fold_results[idx]
            if 0 in fr.linear and bool(np.all(np.isfinite(fr.linear[0]))):
                lp = fr.linear[0]
            elif 0 in fr.baselines and 0 in fr.linear:
                r_last = fr.baselines[0].risk(fr.linear[0], (horizons[-1],))[:, 0]
                lp = cloglog(r_last)
            else:
                lp = cloglog(fr.risks[0][:, -1])
            scores[idx] = partial_log_likelihood(lp, outcome[held], days_at_risk[held])
        return scores

    scores = np.empty(n_folds, dtype=np.float64)
    for idx, (_, held, _) in enumerate(fold_splits):
        fr = fold_results[idx]
        try:
            if horizons is None:
                val = cast("Scorer", scorer)(fr.risks[0], outcome[held])
            else:
                if 0 in fr.baselines and 0 in fr.linear:
                    r_last = fr.baselines[0].risk(fr.linear[0], (horizons[-1],))
                else:
                    r_last = fr.risks[0][:, -1:]
                val = cast("SurvivalScorer", scorer)(
                    r_last,
                    outcome[held],
                    days_at_risk[held],
                    np.zeros(held.size, dtype=np.int64),
                )
        except (ValueError, ZeroDivisionError):
            val = math.nan
        if not math.isfinite(val):
            return np.full(n_folds, pooled_score, dtype=np.float64)
        scores[idx] = float(val)
    return scores


def auto_search_variance(
    estimator: Estimator,
    bounds: LogUniform,
    steps: Sequence[PreprocessingStep],
    features: Features,
    outcome: NDArray[np.bool_],
    days_at_risk: NDArray[np.int64],
    person_ids: NDArray[np.int64],
    folds: Sequence[NDArray[np.int64]],
    *,
    scorer: Scorer | SurvivalScorer,
    seed: int,
    threads: int,
    horizons: Sequence[int] | None = None,
    max_steps: int = 50,
    refine_steps: int = 3,
    row_loader: Callable[[NDArray[np.int64]], Features] | None = None,
    total_nnz: int | None = None,
    parquet_preloader: Callable[..., ParquetPreloadResult | None] | None = None,
    preprepared_folds: Sequence[_PreparedFold] | None = None,
) -> tuple[list[Candidate], CrossValidation]:
    """Tune 1D ``LogUniform`` prior variance by SignalAdaptiveStudy's modified ``autoSearch``.

    Preprocesses every fold once, keeps fold-specific ``CyclopsData`` and warm-start caches
    alive across search evaluations, starts from ``prior_scale_start`` clamped by the exact
    Laplace ``null_model_variance`` when applicable, steps up by ``sqrt(10)`` when bracketing,
    and refines with local 3-point quadratic interpolation in log-variance.
    """
    n_rows = features.n_rows
    group, fold_splits_idx = _validate_fold_splits(n_rows, outcome, folds)
    can_defer_horizons = horizons is not None and (
        scorer is survival_log_likelihood or bool(getattr(scorer, "_last_horizon_only", False))
    )
    run_parallel = (
        threads > 1
        and len(folds) > 1
        and (type(estimator).parallel_folds or type(estimator)._parallel_folds)
        and all(type(step).__module__ == "prognos.preprocessing" for step in steps)
    )
    fraction = type(estimator).validation_fraction
    penalty = cast("Literal['lasso', 'ridge']", getattr(estimator, "penalty", "lasso"))
    model_kind: Literal["lr", "cox"] = "cox" if type(estimator).outcome_type == "survival" else "lr"
    effective_nnz = int(total_nnz) if total_nnz is not None else int(features.to_csr().nnz)
    search_bytes_per_nnz = 36 if model_kind == "cox" else 28
    max_workers = (
        _effective_fold_workers(
            threads,
            len(folds),
            nnz=effective_nnz,
            bytes_per_nnz=search_bytes_per_nnz,
        )
        if run_parallel
        else 1
    )
    run_parallel = run_parallel and max_workers > 1
    fold_threads = max(1, threads // max_workers) if run_parallel else threads

    def _prepare_one_fold(
        k: int, held: NDArray[np.int64], fitting: NDArray[np.int64]
    ) -> _PreparedFold:
        step = f"fit.fold_{k}"
        streamed: ParquetPreloadResult | None = None
        if parquet_preloader is not None and fraction == 0.0:
            streamed = parquet_preloader(
                fitting,
                outcome[fitting],
                days_at_risk[fitting],
                estimator,
                steps,
                compute_search_stats=True,
                fold_index=k,
                max_threads=fold_threads,
            )
        if streamed is not None:
            fitted_steps = streamed.fitted_steps
            placeholder = Features._empty(
                streamed.kept_reference,
                row_ids=features.row_ids[fitting],
            )
            training = TrainingData(
                features=placeholder,
                outcome=outcome[fitting],
                days_at_risk=days_at_risk[fitting],
                validation=None,
                seed=derive_seed(seed, f"{step}.estimator"),
                threads=fold_threads,
                outcome_type=type(estimator).outcome_type,
                person_ids=person_ids[fitting],
            )
            cache = streamed.cache
            fold_start = streamed.start_variance
            fold_null = streamed.null_variance
            del streamed
            held_raw = row_loader(held) if row_loader is not None else take_rows(features, held)
            held_features = apply_steps(fitted_steps, held_raw)
            del held_raw
            return _PreparedFold(
                k=k,
                held=held,
                training=training,
                held_features=held_features,
                cache=cache,
                start_variance=fold_start,
                null_variance=fold_null,
            )

        raw_fit = row_loader(fitting) if row_loader is not None else take_rows(features, fitting)
        raw_fit_box = [raw_fit]
        del raw_fit
        est_outcome_type = type(estimator).outcome_type
        fitted_steps, fit_features = fit_steps(
            steps,
            TrainingData(
                features=raw_fit_box.pop(),
                outcome=outcome[fitting],
                days_at_risk=days_at_risk[fitting],
                validation=None,
                seed=derive_seed(seed, f"{step}.preprocessing"),
                threads=fold_threads,
                outcome_type=est_outcome_type,
                person_ids=person_ids[fitting],
            ),
        )
        base_training = TrainingData(
            features=fit_features,
            outcome=outcome[fitting],
            days_at_risk=days_at_risk[fitting],
            validation=None,
            seed=derive_seed(seed, f"{step}.estimator"),
            threads=fold_threads,
            outcome_type=est_outcome_type,
            person_ids=person_ids[fitting],
        )
        training = _split_validation_rows(
            base_training,
            fit_features,
            outcome[fitting],
            days_at_risk[fitting],
            person_ids[fitting],
            fraction,
            derive_seed(seed, f"{step}.validation_rows"),
            fold_threads,
        )
        del base_training, fit_features

        f_mat = training.features.to_csr()
        fold_start = prior_scale_start(f_mat, penalty)
        fold_null = (
            null_model_variance(
                f_mat,
                training.outcome,
                model=model_kind,
                days_at_risk=training.days_at_risk,
            )
            if penalty == "lasso"
            else None
        )
        cache: dict[Any, Any] = {}
        if preload_cyclops_fold(
            cache,
            f_mat,
            training.outcome,
            model=model_kind,
            days_at_risk=training.days_at_risk,
        ):
            placeholder = Features._empty(
                training.features.reference,
                row_ids=training.features.row_ids,
            )
            training = dataclasses.replace(training, features=placeholder)
        del f_mat

        held_raw = row_loader(held) if row_loader is not None else take_rows(features, held)
        held_features = apply_steps(fitted_steps, held_raw)
        del held_raw
        return _PreparedFold(
            k=k,
            held=held,
            training=training,
            held_features=held_features,
            cache=cache,
            start_variance=fold_start,
            null_variance=fold_null,
        )

    scored = np.concatenate(folds) if folds else np.empty(0, dtype=np.int64)
    tried_values: list[float] = []
    tried_candidates: list[Candidate] = []
    pooled_scores: list[float] = []
    fold_score_history: list[NDArray[np.float64]] = []
    candidate_fold_results: list[list[_FoldResult]] = []
    first_error: DataError | None = None
    prepared: list[_PreparedFold] = []
    est_name = type(estimator).__name__
    t_search0 = time.perf_counter()

    with (
        progress_scope(f"Preparing {len(folds)} folds for {est_name}") as prog,
        contextlib.ExitStack() as stack,
    ):
        pool = (
            stack.enter_context(ThreadPoolExecutor(max_workers=max_workers))
            if run_parallel
            else None
        )
        if preprepared_folds is not None:
            prepared = list(preprepared_folds)
        elif pool is not None:
            prep_futures = [
                pool.submit(_prepare_one_fold, k, held, fitting)
                for k, held, fitting in fold_splits_idx
            ]
            prepared = [future.result() for future in prep_futures]
        else:
            prepared = [_prepare_one_fold(k, held, fitting) for k, held, fitting in fold_splits_idx]

        def _clear_caches() -> None:
            if preprepared_folds is None:
                for pf in prepared:
                    pf.cache.clear()
                prepared.clear()
                if effective_nnz >= 10_000_000:
                    release_allocator_memory()
            else:
                prepared.clear()

        stack.callback(_clear_caches)

        fold_starts = [pf.start_variance for pf in prepared]
        start_variance = math.exp(sum(math.log(s) for s in fold_starts) / len(fold_starts))

        null_variance: float | None = None
        if penalty == "lasso":
            finite_nulls = [
                pf.null_variance
                for pf in prepared
                if (
                    pf.null_variance is not None
                    and math.isfinite(pf.null_variance)
                    and pf.null_variance > 0.0
                )
            ]
            if finite_nulls:
                null_variance = min(finite_nulls)

        bounded_by_null = null_variance is not None and null_variance > bounds.low
        floor = (
            min(null_variance, bounds.high)
            if bounded_by_null and null_variance is not None
            else bounds.low
        )
        start = min(max(start_variance, floor), bounds.high)

        def _evaluate(variance: float) -> NDArray[np.float64]:
            nonlocal first_error
            for prev_idx, prev in enumerate(tried_values):
                if _same_variance(variance, prev):
                    return fold_score_history[prev_idx]

            cand_index = len(tried_values)
            v_float = float(variance)
            prog.update(
                f"Tuning {est_name}: step {cand_index + 1} (variance={v_float:.4g}, "
                f"{len(folds)} folds)"
            )
            cand_estimator = estimator.apply_params({"variance": v_float})
            candidate = Candidate(cand_estimator, {"variance": v_float})

            def _eval_fold(pf: _PreparedFold) -> _FoldResult:
                fr = _FoldResult(failed={}, rounds={}, risks={}, linear={}, baselines={})
                use_single = preprepared_folds is None and bool(pf.cache)
                with cyclops_fold_cache(pf.cache, single_fold=use_single):
                    _fit_and_predict_fold(
                        cand_estimator,
                        0,
                        pf.training,
                        pf.held_features,
                        can_defer_horizons=can_defer_horizons,
                        horizons=horizons,
                        fold_result=fr,
                    )
                return fr

            if pool is not None:
                eval_futures = [pool.submit(_eval_fold, pf) for pf in prepared]
                this_fold_results = [future.result() for future in eval_futures]
            else:
                this_fold_results = [_eval_fold(pf) for pf in prepared]

            tried_values.append(v_float)
            tried_candidates.append(candidate)
            candidate_fold_results.append(this_fold_results)

            for k_idx, fr in enumerate(this_fold_results):
                if 0 in fr.failed:
                    if first_error is None:
                        first_error = fr.failed[0]
                    logger.warning(
                        "Candidate %d (%s) could not be fitted in fold %d and is left out of "
                        "the search.",
                        cand_index,
                        {"variance": v_float},
                        k_idx,
                    )
                    pooled_scores.append(-math.inf)
                    nan_scores = np.full(len(prepared), math.nan, dtype=np.float64)
                    fold_score_history.append(nan_scores)
                    return nan_scores

            pooled = _score_candidate(
                0,
                fold_splits=fold_splits_idx,
                fold_results=this_fold_results,
                n_rows=n_rows,
                scored=scored,
                outcome=outcome,
                days_at_risk=days_at_risk,
                group=group,
                horizons=horizons,
                scorer=scorer,
            )
            finite_pooled = float(pooled) if math.isfinite(pooled) else -math.inf
            pooled_scores.append(finite_pooled)
            fold_scores = _per_fold_search_scores(
                fold_splits=fold_splits_idx,
                fold_results=this_fold_results,
                outcome=outcome,
                days_at_risk=days_at_risk,
                horizons=horizons,
                scorer=scorer,
                pooled_score=finite_pooled,
            )
            fold_score_history.append(fold_scores)
            return fold_scores

        current = start
        failed = False
        retried_initial_down = False
        while len(tried_values) < max_steps:
            scores = _evaluate(current)
            valid_indices = [
                i for i, arr in enumerate(fold_score_history) if bool(np.all(np.isfinite(arr)))
            ]
            if not np.all(np.isfinite(scores)):
                if not valid_indices:
                    if (
                        not retried_initial_down
                        and current > floor
                        and len(tried_values) < max_steps
                    ):
                        retried_initial_down = True
                        current = max(floor, current / _STD_STEP)
                        continue
                    failed = True
                    break
                valid_x = np.array([tried_values[i] for i in valid_indices], dtype=np.float64)
                _, valid_m, _ = _fold_mean_and_sd(fold_score_history, valid_indices)
                current = float(valid_x[_first_best(valid_m)])
                failed = True
                break

            if len(tried_values) >= max_steps:
                break

            valid_x = np.array([tried_values[i] for i in valid_indices], dtype=np.float64)
            _, valid_m, valid_s = _fold_mean_and_sd(fold_score_history, valid_indices)
            nxt_more, nxt_v, _ = _uni_modal_step(
                valid_x,
                valid_m,
                valid_s,
                low=floor,
                high=bounds.high,
                local_fit=True,
            )
            best_v = float(valid_x[_first_best(valid_m)])

            if math.isfinite(nxt_v) and nxt_v < floor:
                if not _has_tried(tried_values, floor):
                    nxt_more, nxt_v = True, floor
                elif (
                    bounded_by_null
                    and _same_variance(best_v, floor)
                    and float(np.max(valid_x)) < min(bounds.high, 100.0 * floor)
                ):
                    candidate_up = min(bounds.high, _STD_STEP * float(np.max(valid_x)))
                    if not _has_tried(tried_values, candidate_up):
                        nxt_more, nxt_v = True, candidate_up
                    else:
                        nxt_more, nxt_v = False, best_v
                else:
                    nxt_more, nxt_v = False, best_v
            elif math.isfinite(nxt_v) and nxt_v > bounds.high:
                if not _has_tried(tried_values, bounds.high):
                    nxt_more, nxt_v = True, bounds.high
                else:
                    nxt_more, nxt_v = False, best_v

            if not (math.isfinite(nxt_v) and nxt_v > 0.0):
                current = best_v
                break

            current = min(max(nxt_v, floor), bounds.high)
            if not nxt_more:
                break
            if _has_tried(tried_values, current):
                current = best_v
                break

        if not failed and refine_steps > 0 and max_steps > 1:
            for _ in range(refine_steps):
                if _has_tried(tried_values, current) or len(tried_values) >= max_steps:
                    break
                scores = _evaluate(current)
                if not np.all(np.isfinite(scores)):
                    failed = True
                    break
                valid_indices = [
                    i for i, arr in enumerate(fold_score_history) if bool(np.all(np.isfinite(arr)))
                ]
                valid_x = np.array([tried_values[i] for i in valid_indices], dtype=np.float64)
                _, valid_m, valid_s = _fold_mean_and_sd(fold_score_history, valid_indices)
                order = np.argsort(valid_x, kind="mergesort")
                xs = valid_x[order]
                ms = valid_m[order]
                ss = valid_s[order]
                b = _first_best(ms)
                if b == 0 or b == int(xs.size) - 1:
                    current = float(xs[b])
                    break
                _, c1, c2 = _quadratic_log_fit(
                    xs[b - 1 : b + 2], ms[b - 1 : b + 2], ss[b - 1 : b + 2]
                )
                if not (math.isfinite(c2) and c2 < -1e-12 * max(1.0, abs(float(ms[b])))):
                    current = float(xs[b])
                    break
                log_next = min(
                    max(-c1 / (2.0 * c2), math.log(float(xs[b - 1]))),
                    math.log(float(xs[b + 1])),
                )
                next_v = min(max(math.exp(log_next), floor), bounds.high)
                done = abs(math.log(next_v) - math.log(float(xs[b]))) < _REFINE_STOP_BY_X
                current = next_v
                if done:
                    break

            if (
                not failed
                and math.isfinite(current)
                and floor <= current <= bounds.high
                and len(tried_values) < max_steps
                and not _has_tried(tried_values, current)
            ):
                _evaluate(current)

    if not any(math.isfinite(s) for s in pooled_scores) and first_error is not None:
        raise first_error

    logger.info(
        "Adaptive variance search for %s finished (%d steps, %d folds) in %.1fs",
        est_name,
        len(tried_values),
        len(folds),
        time.perf_counter() - t_search0,
    )

    finite_scores = [s if math.isfinite(s) else -math.inf for s in pooled_scores]
    selected = int(np.argmax(finite_scores))
    selected_risk = _assemble_selected_risk(
        0,
        fold_splits=fold_splits_idx,
        fold_results=candidate_fold_results[selected],
        n_rows=n_rows,
        horizons=horizons,
    )
    return (
        tried_candidates,
        CrossValidation(
            scores=finite_scores,
            selected=selected,
            risk=selected_risk,
            selected_rounds=None,
        ),
    )
