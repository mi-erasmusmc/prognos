"""Reusable prepared splits and test sets for multi-comparator and large-scale studies.

`prepare` materializes and preprocesses cross-validation folds and the full training set
once per ``(data, partition, preprocessing)``, and `PreparedTestSet` materializes held-out
test features once per task so many built-in and custom estimators can be fitted and scored
without redundant CSR construction, preprocessing, or Parquet reads.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import os
import sys
from collections.abc import Callable, Hashable, Sequence
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, Self, TypeVar, cast

import numpy as np

from prognos._backends.boosting import boosting_fold_cache
from prognos._backends.cyclops import (
    _CachedFold,
    cyclops_fold_cache,
    get_or_load_cyclops_data,
    null_model_variance,
    prior_scale_start,
    release_allocator_memory,
    reset_cyclops_warm_starts,
)
from prognos._backends.lightgbm import lightgbm_fold_cache
from prognos._backends.steps import (
    FittedImputation,
    FittedRemoval,
    FittedRobustScaling,
    FittedScaling,
)
from prognos._data import PredictionData
from prognos._engine.native import csr_matvec
from prognos._errors import DataError, SpecError, expect, expect_count, message
from prognos._fitting import (
    Candidate,
    CrossValidation,
    Scorer,
    SurvivalScorer,
    _PreparedFold,
    _split_validation_rows,
    apply_steps,
    auto_search_variance,
    candidates,
    fit_steps,
    survival_log_likelihood,
    take_rows,
)
from prognos._seeds import derive_seed
from prognos._split import Partition
from prognos._tuning import LogUniform, Tuning
from prognos.extend import (
    Estimator,
    Features,
    FittedEstimator,
    FittedStep,
    LinearWeights,
    OutcomeType,
    PreparedFit,
    PreparedFold,
    PreparedTraining,
    TrainingData,
)
from prognos.preprocessing import PreprocessingStep

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray

    from prognos._model import Label, Model, Predictions

__all__ = [
    "PreparedSplit",
    "PreparedTestSet",
    "effective_available_memory_bytes",
    "prepare",
]

logger = logging.getLogger("prognos")
_T = TypeVar("_T")

_TIER_MEMORY_NNZ_CAP = 40_000_000
_TIER_STAGED_NNZ_CAP = 250_000_000


def _read_cgroup_available_bytes() -> int | None:
    """Return available memory inside a Linux cgroup v2 or v1 limit, or ``None``."""
    if sys.platform != "linux":
        return None
    try:
        cg_text = Path("/proc/self/cgroup").read_text(encoding="utf-8")
    except OSError:
        return None

    # cgroup v2 unified hierarchy: "0::/path"
    for line in cg_text.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
            rel = parts[2].lstrip("/")
            base = Path("/sys/fs/cgroup") / rel if rel else Path("/sys/fs/cgroup")
            for candidate in (base, Path("/sys/fs/cgroup")):
                max_p = candidate / "memory.max"
                cur_p = candidate / "memory.current"
                if max_p.is_file() and cur_p.is_file():
                    try:
                        raw_max = max_p.read_text(encoding="utf-8").strip()
                        if raw_max == "max":
                            break
                        limit = int(raw_max)
                        current = int(cur_p.read_text(encoding="utf-8").strip())
                        inactive = 0
                        stat_p = candidate / "memory.stat"
                        if stat_p.is_file():
                            for sline in stat_p.read_text(encoding="utf-8").splitlines():
                                if sline.startswith("inactive_file "):
                                    inactive = int(sline.split()[1])
                                    break
                        return max(0, limit - max(0, current - inactive))
                    except (OSError, ValueError):
                        break

    # cgroup v1 fallback
    for line in cg_text.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and "memory" in parts[1].split(","):
            rel = parts[2].lstrip("/")
            base = Path("/sys/fs/cgroup/memory") / rel if rel else Path("/sys/fs/cgroup/memory")
            lim_p = base / "memory.limit_in_bytes"
            use_p = base / "memory.usage_in_bytes"
            if lim_p.is_file() and use_p.is_file():
                try:
                    limit = int(lim_p.read_text(encoding="utf-8").strip())
                    if limit >= (1 << 60):
                        return None
                    usage = int(use_p.read_text(encoding="utf-8").strip())
                    return max(0, limit - usage)
                except (OSError, ValueError):
                    return None
    return None


def _read_host_available_bytes() -> int | None:
    """Return host available RAM via /proc/meminfo (Linux) or stdlib fallbacks."""
    if sys.platform == "linux":
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
        except OSError:
            return None
    elif sys.platform == "win32":
        try:
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MemStatus()
            st.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                return int(st.ullAvailPhys)
        except Exception:
            return None
    elif sys.platform == "darwin":
        try:
            pages = os.sysconf("SC_AVPHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return int(pages * page_size)
        except (OSError, ValueError, AttributeError):
            return None
    return None


def _read_slurm_limit_bytes() -> int | None:
    """Return Slurm allocation memory cap from environment variables if present."""
    mem_node = os.environ.get("SLURM_MEM_PER_NODE")
    if mem_node:
        try:
            return int(mem_node) * 1024 * 1024
        except ValueError:
            pass
    mem_cpu = os.environ.get("SLURM_MEM_PER_CPU")
    cpus = os.environ.get("SLURM_CPUS_ON_NODE") or os.environ.get("SLURM_CPUS_PER_TASK")
    if mem_cpu and cpus:
        try:
            return int(mem_cpu) * int(cpus) * 1024 * 1024
        except ValueError:
            pass
    return None


def effective_available_memory_bytes(explicit_limit_gb: float | None = None) -> int | None:
    """Return effective available RAM respecting explicit caps, Linux cgroups, and Slurm."""
    limits: list[int] = []
    if explicit_limit_gb is not None:
        limits.append(int(explicit_limit_gb * 1e9))
    cg = _read_cgroup_available_bytes()
    if cg is not None:
        limits.append(cg)
    slurm = _read_slurm_limit_bytes()
    if slurm is not None:
        limits.append(slurm)
    host = _read_host_available_bytes()
    if host is not None:
        limits.append(host)
    if not limits:
        return None
    return int(min(limits) * 0.85)


def _column(table: pa.Table, name: str, fill: int | float | bool | None) -> NDArray[Any]:
    col: Any = table.column(name)
    if fill is not None and col.null_count:
        col = col.fill_null(fill)
    return np.asarray(col.to_numpy(zero_copy_only=False))


def _row_positions(population: pa.Table, rows: NDArray[np.int64]) -> NDArray[np.int64]:
    pop_ids = np.asarray(_column(population, "row_id", None), dtype=np.int64)
    if pop_ids.size == 0 and rows.size == 0:
        return np.empty(0, dtype=np.int64)
    if pop_ids.size > 1 and not bool(np.all(pop_ids[:-1] < pop_ids[1:])):
        order = np.argsort(pop_ids, kind="mergesort")
        sorted_ids = pop_ids[order]
        idx = np.clip(np.searchsorted(sorted_ids, rows), 0, max(sorted_ids.size - 1, 0))
        if rows.size and (sorted_ids.size == 0 or not bool(np.all(sorted_ids[idx] == rows))):
            missing = rows if sorted_ids.size == 0 else rows[sorted_ids[idx] != rows]
            raise DataError(
                message(
                    "Some rows are not in the data.",
                    "Every row_id must be one of the population's.",
                    "Pass row ids from data.population or from the partition made on this data.",
                    missing[:5].tolist(),
                )
            )
        return np.asarray(order[idx], dtype=np.int64)
    idx = np.clip(np.searchsorted(pop_ids, rows), 0, max(pop_ids.size - 1, 0))
    if rows.size and (pop_ids.size == 0 or not bool(np.all(pop_ids[idx] == rows))):
        missing = rows if pop_ids.size == 0 else rows[pop_ids[idx] != rows]
        raise DataError(
            message(
                "Some rows are not in the data.",
                "Every row_id must be one of the population's.",
                "Pass row ids from data.population or from the partition made on this data.",
                missing[:5].tolist(),
            )
        )
    return np.asarray(idx, dtype=np.int64)


def _fold_linear_predictor_raw(
    raw_features: Features,
    fitted_steps: Sequence[FittedStep],
    weights: LinearWeights,
) -> NDArray[np.float64] | None:
    """Compute exact linear predictor on raw CSR features without copying the feature matrix.

    Supports any sequence of `FittedRemoval`, `FittedScaling` (`Normalize(method='max')`),
    and `FittedImputation` (including `add_indicator=True` and explicit recorded `0.0`
    entries) in any order. Returns ``None`` if an unsupported or non-linear step (such as
    `FittedRobustScaling` or a custom `FittedStep`) is present, so the caller falls back
    to `apply_steps`.
    """
    for step in fitted_steps:
        if isinstance(step, (FittedRemoval, FittedScaling, FittedImputation)):
            continue
        if isinstance(step, FittedRobustScaling):
            return None
        return None

    raw_ids = np.asarray(
        raw_features.reference.column("covariate_id").to_numpy(zero_copy_only=False),
        dtype=np.int64,
    )
    n_rows = raw_features.n_rows
    n_raw = int(raw_ids.size)
    raw_pos: dict[int, int] = {int(cid): j for j, cid in enumerate(raw_ids.tolist())}

    removed = np.zeros(n_raw, dtype=np.bool_)
    present_slope = np.ones(n_raw, dtype=np.float64)
    missing_val = np.zeros(n_raw, dtype=np.float64)
    is_imputed = np.zeros(n_raw, dtype=np.bool_)

    # Indicator columns appended by FittedImputation: ind_id -> [source_raw_col, scale, removed]
    ind_source: dict[int, int] = {}
    ind_scale: dict[int, float] = {}
    ind_removed: set[int] = set()

    for step in fitted_steps:
        if isinstance(step, FittedRemoval):
            for cid_raw in step._removed.tolist():
                cid = int(cid_raw)
                j = raw_pos.get(cid)
                if j is not None:
                    removed[j] = True
                elif cid in ind_source:
                    ind_removed.add(cid)
        elif isinstance(step, FittedScaling):
            for cid_raw, factor_raw in zip(step._ids.tolist(), step._factors.tolist(), strict=True):
                cid = int(cid_raw)
                factor = float(factor_raw)
                j = raw_pos.get(cid)
                if j is not None and not removed[j]:
                    present_slope[j] /= factor
                    if is_imputed[j]:
                        missing_val[j] /= factor
                elif cid in ind_source and cid not in ind_removed:
                    ind_scale[cid] /= factor
        elif isinstance(step, FittedImputation):
            if not step._ids.size:
                continue
            imputed_this_step: set[int] = set()
            for cid_raw, fill_raw in zip(step._ids.tolist(), step._values.tolist(), strict=True):
                cid = int(cid_raw)
                j = raw_pos.get(cid)
                if j is None or removed[j]:
                    continue
                if is_imputed[j]:
                    # Chained multiple imputations on one column: fall back safely.
                    return None
                is_imputed[j] = True
                missing_val[j] = float(fill_raw)
                imputed_this_step.add(cid)
            for row in step._indicators:
                src_cid = int(row["source_covariate_id"])
                ind_cid = int(row["covariate_id"])
                if (
                    src_cid in imputed_this_step
                    and ind_cid not in raw_pos
                    and ind_cid not in ind_source
                ):
                    ind_source[ind_cid] = raw_pos[src_cid]
                    ind_scale[ind_cid] = 1.0

    active_ids = np.asarray(weights.covariate_ids, dtype=np.int64)
    active_coefs = np.asarray(weights.coefficients, dtype=np.float64)
    b_eff = float(weights.intercept or 0.0)
    if n_rows == 0 or active_ids.size == 0:
        return np.full(n_rows, b_eff, dtype=np.float64)

    w_eff = np.zeros(n_raw, dtype=np.float64)
    present_offset = np.zeros(n_raw, dtype=np.float64)
    has_offset = False

    for cid_raw, coef_raw in zip(active_ids.tolist(), active_coefs.tolist(), strict=True):
        cid = int(cid_raw)
        w = float(coef_raw)
        if w == 0.0:
            continue
        j = raw_pos.get(cid)
        if j is not None:
            if removed[j]:
                # Model expects a removed covariate; fall back to raise exact DataError.
                return None
            w_eff[j] += w * present_slope[j]
            if is_imputed[j]:
                c = w * missing_val[j]
                b_eff += c
                present_offset[j] -= c
                has_offset = True
        elif cid in ind_source and cid not in ind_removed:
            src_j = ind_source[cid]
            c = w * ind_scale[cid]
            b_eff += c
            present_offset[src_j] -= c
            has_offset = True
        else:
            # Missing active covariate -> fall back so standard path raises exact DataError.
            return None

    X_raw = raw_features.to_csr()
    return csr_matvec(
        X_raw,
        w_eff,
        intercept=b_eff,
        present_offset=present_offset if has_offset else None,
    )


class PreparedTestSet:
    """Materialized held-out test rows reused across many models on the same task.

    Create with `PreparedTestSet.from_data`, use as a context manager, and pass directly
    to `prognos.predict(model, test_set)` or `prognos.prepare(..., test_set=test_set)`.
    Preserves dated `Events` alongside sparse CSR features so linear, tree, and neural
    models can all score the same held-out test set without re-reading Parquet.
    """

    __slots__ = (
        "_closed",
        "_covariates",
        "_features",
        "_label",
        "_population",
        "_positions",
        "_problem",
        "_row_ids",
        "_source",
    )

    def __init__(
        self,
        *,
        data: PredictionData,
        row_ids: NDArray[np.int64],
        positions: NDArray[np.int64],
        features: Features,
        label: Label,
    ) -> None:
        self._problem = data.problem
        self._covariates = data.covariates
        self._source = data.source
        self._population = data.population
        self._row_ids = row_ids
        self._positions = positions
        self._features: Features | None = features
        self._label: Label = label
        self._closed = False

    @classmethod
    def from_data(
        cls,
        data: PredictionData,
        rows: Sequence[int] | NDArray[np.integer[Any]],
        *,
        label: Label = "test",
    ) -> PreparedTestSet:
        """Materialize ``rows`` of ``data`` once for repeated in-memory scoring."""
        expect(data, PredictionData, function="PreparedTestSet.from_data", argument="data")
        row_arr = np.asarray(rows, dtype=np.int64)
        if row_arr.ndim != 1:
            raise SpecError(
                message(
                    "rows must be a 1D sequence of integer row_ids.",
                    "Each entry selects one row of data.population.",
                    "Pass partition.test or a 1D integer array of row_ids.",
                    row_arr.shape,
                )
            )
        if np.unique(row_arr).size != row_arr.size:
            raise DataError(
                message(
                    "The row ids contain duplicates.",
                    "Each test entry can appear at most once.",
                    "Pass unique row_ids, such as partition.test.",
                    int(row_arr.size - np.unique(row_arr).size),
                )
            )
        positions = _row_positions(data.population, row_arr)
        cov_data = data.covariate_data
        ref = cov_data.reference
        cov_ids = np.asarray(ref.column("covariate_id").to_numpy(zero_copy_only=False), np.int64)
        csr = cov_data._to_csr(row_ids=row_arr, covariate_ids=cov_ids, dtype="float64")
        events = cov_data._to_events(
            row_ids=row_arr, covariate_ids=cov_ids, selected_rows_only=True
        )
        features = Features._from_canonical_csr(csr, ref, row_ids=row_arr, events=events)
        return cls(
            data=data,
            row_ids=row_arr,
            positions=positions,
            features=features,
            label=label,
        )

    def _require_open(self) -> Features:
        if self._closed or self._features is None:
            raise DataError(
                message(
                    "This PreparedTestSet has been closed.",
                    "Its materialized feature matrix was released when close() or __exit__ ran.",
                    "Score models inside the `with PreparedTestSet.from_data(...)` block.",
                    "closed",
                )
            )
        return self._features

    @property
    def n_rows(self) -> int:
        """Number of test rows."""
        return int(self._row_ids.size)

    @property
    def row_ids(self) -> NDArray[np.int64]:
        """Row ids materialized in this test set."""
        return self._row_ids

    @property
    def features(self) -> Features:
        """Materialized raw test `Features` (before model-specific preprocessing)."""
        return self._require_open()

    @property
    def label(self) -> Label:
        """Evaluation label for predictions made on this test set."""
        return self._label

    def predict(
        self,
        model: Model,
        *,
        horizons: Sequence[int] | None = None,
        label: Label | None = None,
    ) -> Predictions:
        """Predict risks for ``model`` on this test set, using zero-copy linear folding."""
        from prognos._codec import spec_hash as codec_hash
        from prognos._model import (
            _checked_horizons,
            _prediction_table,
            _predictions,
            _risk_days,
            survival_grid,
        )
        from prognos._problem import check_survival_follow_up

        raw = self._require_open()
        if self._covariates.analyses and codec_hash(self._covariates) != codec_hash(
            model.covariates
        ):
            raise DataError(
                message(
                    "The PreparedTestSet was built with different covariates from the model's.",
                    "The model can only be applied to the covariates it was developed on.",
                    "Build PreparedTestSet from data extracted with model.covariates.",
                    self._covariates,
                )
            )
        if self._problem.time_at_risk != model.problem.time_at_risk:
            raise DataError(
                message(
                    "The PreparedTestSet has a different time-at-risk from the model's.",
                    "The model predicts risk within its own time-at-risk.",
                    "Score on a PreparedTestSet with matching time_at_risk.",
                    {"test_set": self._problem.time_at_risk, "model": model.problem.time_at_risk},
                )
            )
        if model.outcome_type == "survival":
            check_survival_follow_up(self._problem)
        used_horizons = _checked_horizons(model, horizons)
        used_label = self._label if label is None else label

        # Fast path: zero-copy exact linear folding (supports active Impute & custom LinearWeights).
        # Custom survival models without a Breslow baseline fall back cleanly to predict_risk().
        lw = model._fitted_estimator.linear_weights()
        can_fast_linear = lw is not None and (
            model.outcome_type == "binary"
            or getattr(model._fitted_estimator, "baseline", None) is not None
        )
        if can_fast_linear and lw is not None:
            # Align raw columns to model._input_reference order if needed
            eta = _fold_linear_predictor_raw(raw, model._fitted_steps, lw)
            if eta is not None:
                if model.outcome_type == "survival":
                    grid = survival_grid(used_horizons[-1])
                    days = _risk_days(used_horizons, grid)
                    risk = model._risk_from_linear(eta, days)
                else:
                    grid, days = (), None
                    risk = model._risk_from_linear(eta, used_horizons)
                from prognos._model import Predictions

                return Predictions._create(
                    _prediction_table(
                        self._population,
                        self._positions,
                        risk,
                        days=days,
                        horizons=used_horizons,
                        grid=grid,
                    ),
                    outcome_type=model.outcome_type,
                    horizons=used_horizons,
                    label=used_label,
                    grid=grid,
                )

        # Fallback: align raw features to model._input_reference and replay fitted preprocessing
        aligned = _align_features_to_reference(raw, model._input_reference)
        transformed = apply_steps(model._fitted_steps, aligned)
        return _predictions(
            model,
            self._population,
            self._positions,
            transformed,
            used_horizons,
            used_label,
        )

    def close(self) -> None:
        """Release materialized test features and return unused allocator memory."""
        if not self._closed:
            self._features = None
            self._closed = True
            release_allocator_memory()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        status = "closed" if self._closed else "open"
        return f"PreparedTestSet(rows={self._row_ids.size}, status={status!r})"


def _align_features_to_reference(raw: Features, target_reference: pa.Table) -> Features:
    """Align ``raw`` columns to ``target_reference`` order (adding zero columns for missing ids)."""
    raw_ids = np.asarray(
        raw.reference.column("covariate_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    target_ids = np.asarray(
        target_reference.column("covariate_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    if np.array_equal(raw_ids, target_ids):
        return raw
    from scipy.sparse import csc_array, csr_array

    raw_csc = raw.to_csr().tocsc()
    n_rows = raw.n_rows
    raw_map = {int(c): j for j, c in enumerate(raw_ids.tolist())}
    cols = []
    empty_col = csc_array((n_rows, 1), dtype=raw_csc.dtype)
    for cid in target_ids.tolist():
        src = raw_map.get(int(cid))
        cols.append(raw_csc[:, [src]] if src is not None else empty_col)
    if cols:
        from scipy.sparse import hstack

        aligned_csr = csr_array(hstack(cols, format="csr"))
    else:
        aligned_csr = csr_array((n_rows, 0), dtype=np.float64)
    return Features.from_csr(aligned_csr, target_reference, row_ids=raw.row_ids)


def _with_fit_context(
    training: TrainingData,
    *,
    seed: int,
    threads: int,
    outcome_type: OutcomeType,
) -> TrainingData:
    """Return ``training`` with updated fit seed, threads, and estimator ``outcome_type``."""
    val = training.validation
    if val is not None and val.outcome_type != outcome_type:
        val = dataclasses.replace(val, outcome_type=outcome_type)
    return dataclasses.replace(
        training,
        validation=val,
        seed=seed,
        threads=threads,
        outcome_type=outcome_type,
    )


def _lgb_min_child_samples(estimators: Sequence[Estimator]) -> int | None:
    """Return the minimum concrete ``min_child_samples`` across LightGBM estimators."""
    vals = [
        int(mcs)
        for est in estimators
        if type(est).__name__ in ("LightGBM", "SurvivalLightGBM")
        and isinstance(mcs := getattr(est, "min_child_samples", None), int)
        and not isinstance(mcs, bool)
    ]
    return min(vals) if vals else None


class PreparedSplit:
    """Pre-sliced, preprocessed folds and full training set reused across multiple estimators.

    Create with `prognos.prepare` and use as a context manager so cached CSR matrices and
    native backend handles (``CyclopsData``, ``DMatrix``, ``lgb.Dataset``) are released
    deterministically on exit.
    """

    __slots__ = (
        "_boosting_entries",
        "_boosting_prepared",
        "_cache_backends",
        "_closed",
        "_cyclops_fold_caches",
        "_cyclops_full_cache",
        "_data",
        "_full_fitted_steps",
        "_full_train",
        "_input_reference",
        "_lightgbm_entries",
        "_lightgbm_prepared",
        "_outcome_type",
        "_owns_test_set",
        "_partition",
        "_preprocessing",
        "_seed",
        "_test_set",
        "_threads",
        "_tier",
        "_train_days",
        "_train_outcome",
        "_train_persons",
        "_train_positions",
        "_train_rows",
        "_training",
    )

    def __init__(
        self,
        *,
        data: PredictionData,
        partition: Partition,
        preprocessing: tuple[PreprocessingStep, ...],
        seed: int,
        threads: int,
        tier: Literal["memory", "phase_staged", "disk_stream"],
        train_rows: NDArray[np.int64],
        train_positions: NDArray[np.int64],
        train_outcome: NDArray[np.bool_],
        train_days: NDArray[np.int64],
        train_persons: NDArray[np.int64],
        input_reference: pa.Table,
        folds: tuple[PreparedFold, ...],
        full_train: TrainingData,
        full_fitted_steps: tuple[FittedStep, ...],
        test_set: PreparedTestSet | None,
        owns_test_set: bool,
        cache_backends: bool,
        outcome_type: OutcomeType = "binary",
    ) -> None:
        self._data = data
        self._partition = partition
        self._preprocessing = preprocessing
        self._outcome_type: OutcomeType = outcome_type
        self._seed = seed
        self._threads = threads
        self._tier = tier
        self._train_rows = train_rows
        self._train_positions = train_positions
        self._train_outcome = train_outcome
        self._train_days = train_days
        self._train_persons = train_persons
        self._input_reference = input_reference
        self._full_train: TrainingData | None = full_train
        self._full_fitted_steps = full_fitted_steps
        self._test_set = test_set
        self._owns_test_set = owns_test_set
        self._cache_backends = cache_backends
        self._closed = False

        # Backend caches (Cyclops immutable CyclopsData per fold; warm starts ALWAYS reset per fit!)
        self._cyclops_fold_caches: dict[int, dict[Any, _CachedFold]] = {
            f.fold_index: {} for f in folds
        }
        self._cyclops_full_cache: dict[Any, _CachedFold] = {}
        self._boosting_entries: dict[Any, Any] = {}
        self._boosting_prepared: dict[Any, Any] = {}
        self._lightgbm_entries: dict[Any, Any] = {}
        self._lightgbm_prepared: dict[Any, Any] = {}

        self._training: PreparedTraining | None = PreparedTraining(
            folds=folds,
            full_train=full_train,
            full_fitted_steps=full_fitted_steps,
            preprocessing=preprocessing,
            seed=seed,
            _cyclops_loader=self._load_cyclops_data if cache_backends else None,
        )

    def _require_open(self) -> PreparedTraining:
        if self._closed or self._training is None or self._full_train is None:
            raise DataError(
                message(
                    "This PreparedSplit has been closed.",
                    "Its cached folds and backend handles were released when close() ran.",
                    "Fit and predict inside the `with pg.prepare(...)` block.",
                    "closed",
                )
            )
        return self._training

    def _load_cyclops_data(self, fold_index: int | None, model: Literal["lr", "cox"]) -> object:
        training = self._require_open()
        if fold_index is None:
            td = training.full_train
            return get_or_load_cyclops_data(
                self._cyclops_full_cache,
                td.features.to_csr(),
                td.outcome,
                model=model,
                days_at_risk=td.days_at_risk if model == "cox" else None,
            )
        if not 0 <= fold_index < len(training.folds):
            raise SpecError(
                message(
                    f"fold_index {fold_index} is out of range for {len(training.folds)} folds.",
                    "Pass fold_index in 0..n_folds-1 or None for full training.",
                    "Check len(prepared.training.folds).",
                    fold_index,
                )
            )
        td = training.folds[fold_index].train
        return get_or_load_cyclops_data(
            self._cyclops_fold_caches[fold_index],
            td.features.to_csr(),
            td.outcome,
            model=model,
            days_at_risk=td.days_at_risk if model == "cox" else None,
        )

    @property
    def data(self) -> PredictionData:
        """The underlying `PredictionData`."""
        return self._data

    @property
    def partition(self) -> Partition:
        """The underlying `Partition`."""
        return self._partition

    @property
    def preprocessing(self) -> tuple[PreprocessingStep, ...]:
        """The preprocessing pipeline materialized by this prepared split."""
        return self._preprocessing

    @property
    def outcome_type(self) -> OutcomeType:
        """The outcome type used when fitting preprocessing for this prepared split."""
        return self._outcome_type

    @property
    def seed(self) -> int:
        """The preprocessing seed used to prepare this split."""
        return self._seed

    @property
    def tier(self) -> Literal["memory", "phase_staged", "disk_stream"]:
        """Memory strategy selected for this prepared split."""
        return self._tier

    @property
    def training(self) -> PreparedTraining:
        """Training-only folds and full training set (no test data)."""
        return self._require_open()

    @property
    def n_covariates_after_preprocessing(self) -> int:
        """Number of covariates remaining after fitting preprocessing on all training rows."""
        return int(self._require_open().full_train.features.shape[1])

    @property
    def test_set(self) -> PreparedTestSet | None:
        """Materialized held-out test set, built lazily on first access if test is non-empty."""
        self._require_open()
        if self._test_set is None and self._partition.test.size > 0:
            self._test_set = PreparedTestSet.from_data(self._data, self._partition.test)
            self._owns_test_set = True
        return self._test_set

    def cached(self, key: Hashable, factory: Callable[[PreparedTraining], _T]) -> _T:
        """Compute once per prepared split and memoize until close (order-independent)."""
        return self._require_open().cached(key, factory)

    def _predict_train(
        self,
        model: Model,
        *,
        horizons: Sequence[int] | None = None,
    ) -> Predictions:
        """Score ``model`` on the pre-materialized full training set without re-reading data."""
        from prognos._model import _checked_horizons, _predictions

        training = self._require_open()
        used_horizons = _checked_horizons(model, horizons)
        return _predictions(
            model,
            self._data.population,
            self._train_positions,
            training.full_train.features,
            used_horizons,
            "train",
        )

    def _fit_estimator(
        self,
        estimator: Estimator,
        *,
        tuning: Tuning,
        horizons: Sequence[int] | None,
        seed: int,
        threads: int,
        compute_covariate_summary: bool = True,
    ) -> Model:
        """Fit ``estimator`` reusing this split's preprocessed folds and backend caches."""
        from prognos._model import (
            Predictions,
            _binary_horizons,
            _cv_horizons,
            _prediction_table,
            _risk_days,
            _scorer,
            _tuning_table,
            _validate_requested_horizons,
            survival_grid,
        )
        from prognos._problem import check_survival_follow_up

        training = self._require_open()
        outcome_type = type(estimator).outcome_type
        if outcome_type == "survival":
            check_survival_follow_up(self._data.problem)
        model_horizons = _validate_requested_horizons(outcome_type, self._data.problem, horizons)

        # 1. Check optional custom Estimator.fit_prepared hook (training-only PreparedTraining!)
        custom = estimator.fit_prepared(
            training,
            tuning=tuning,
            horizons=horizons,
            seed=seed,
            threads=threads,
        )
        if custom is not None:
            if not isinstance(custom, PreparedFit):
                raise SpecError(
                    message(
                        f"{type(estimator).__name__}.fit_prepared returned "
                        f"{type(custom).__name__}, expected PreparedFit or None.",
                        "fit_prepared must wrap its fitted estimator and optional CV outputs "
                        "in prognos.extend.PreparedFit.",
                        "Return PreparedFit(fitted_estimator=...) or None.",
                        type(custom).__name__,
                    )
                )
            fitted_estimator = custom.fitted_estimator
            final_estimator = custom.selected_estimator or estimator
            cv_predictions: Predictions | None = None
            if custom.oof_risk is not None:
                survival = outcome_type == "survival"
                cv_base = model_horizons or _binary_horizons(self._data.problem)
                fold_idx = [f.held_out_indices for f in training.folds]
                cv_horizons = (
                    _cv_horizons(cv_base, self._train_days, fold_idx) if survival else cv_base
                )
                grid = survival_grid(cv_horizons[-1]) if survival else ()
                days = _risk_days(cv_horizons, grid) if survival else None
                cv_predictions = Predictions._create(
                    _prediction_table(
                        self._data.population,
                        self._train_positions,
                        custom.oof_risk,
                        days=days,
                        horizons=cv_horizons,
                        grid=grid,
                    ),
                    outcome_type=outcome_type,
                    horizons=cv_horizons,
                    label="cv",
                    grid=grid,
                )
            tuning_tbl = (
                _tuning_table(
                    [Candidate(final_estimator, vals) for vals in custom.tuning_candidates],
                    tuple(float(s) for s in custom.tuning_scores),
                    custom.selected_index,
                )
                if custom.tuning_candidates
                else None
            )
            return self._assemble_model(
                final_estimator=final_estimator,
                fitted_estimator=fitted_estimator,
                model_horizons=model_horizons,
                horizons_passed=horizons,
                tuning_table=tuning_tbl,
                cv_predictions=cv_predictions,
                seed=seed,
                compute_covariate_summary=compute_covariate_summary,
            )

        # 2. Standard path reusing pre-sliced & preprocessed folds + safe backend caches!
        searched = estimator.search_space()
        use_adaptive = (
            tuning.strategy == "auto"
            and type(estimator)._adaptive_variance_search
            and list(searched) == ["variance"]
            and isinstance(searched["variance"], LogUniform)
        )
        options: list[Candidate] = [] if use_adaptive else candidates(estimator, tuning, seed)
        cv_predictions = None
        tuning_table: pa.Table | None = None
        selected_rounds: int | None = None
        survival = outcome_type == "survival"
        n_folds = len(training.folds)

        if n_folds >= 2:
            cv_base = model_horizons or _binary_horizons(self._data.problem)
            fold_idx = [f.held_out_indices for f in training.folds]
            cv_horizons = _cv_horizons(cv_base, self._train_days, fold_idx) if survival else cv_base
            grid = survival_grid(cv_horizons[-1]) if survival else ()
            days = _risk_days(cv_horizons, grid) if survival else None
            scorer = _scorer(
                tuning.metric,
                outcome_type,
                cv_horizons[-1] if survival else None,
                days=days,
                grid=grid,
            )

            if use_adaptive:
                variance_range = searched["variance"]
                assert isinstance(variance_range, LogUniform)
                options, found = self._run_prepared_adaptive_cv(
                    estimator,
                    variance_range,
                    scorer=scorer,
                    horizons=days,
                    seed=seed,
                    threads=threads,
                )
            else:
                found = self._run_prepared_cv(
                    options,
                    scorer=scorer,
                    horizons=days,
                    seed=seed,
                    threads=threads,
                )
            final_estimator = options[found.selected].estimator
            selected_rounds = found.selected_rounds
            if len(options) > 1:
                tuning_table = _tuning_table(options, found.scores, found.selected)
            cv_predictions = Predictions._create(
                _prediction_table(
                    self._data.population,
                    self._train_positions,
                    found.risk,
                    days=days,
                    horizons=cv_horizons,
                    grid=grid,
                ),
                outcome_type=outcome_type,
                horizons=cv_horizons,
                label="cv",
                grid=grid,
            )
        elif use_adaptive or len(options) > 1:
            detail = (
                f"{self._partition.n_folds} folds, adaptive variance search"
                if use_adaptive
                else f"{self._partition.n_folds} folds, {len(options)} candidates"
            )
            raise DataError(
                message(
                    "Hyperparameters cannot be chosen without cross-validation folds.",
                    "The estimator has searches, and the partition has fewer than two folds.",
                    "Use a partition with at least two folds, or give single values.",
                    detail,
                )
            )
        else:
            final_estimator = options[0].estimator if options else estimator

        if selected_rounds is not None:
            est_cls = type(final_estimator)
            if est_cls.with_rounds is not Estimator.with_rounds:
                final_estimator = final_estimator.with_rounds(selected_rounds)
            else:
                final_estimator = final_estimator._with_rounds(selected_rounds)

        # Final fit on pre-computed full_train (NEVER warm-started across fits — ADR 0018!)
        final_td = _with_fit_context(
            training.full_train,
            seed=derive_seed(seed, "fit.final.estimator"),
            threads=threads,
            outcome_type=type(final_estimator).outcome_type,
        )
        fitted_estimator = self._fit_on_full(final_estimator, final_td)
        if outcome_type == "survival" and model_horizons:
            baseline = getattr(fitted_estimator, "baseline", None)
            if baseline is not None:
                if horizons is None and baseline.last_day < model_horizons[-1]:
                    model_horizons = (baseline.last_day,)
                else:
                    baseline.at(model_horizons)
            else:
                max_day = getattr(fitted_estimator, "max_day", None)
                if isinstance(max_day, int) and not isinstance(max_day, bool):
                    if horizons is None and max_day < model_horizons[-1]:
                        model_horizons = (max_day,)
                    else:
                        beyond = [h for h in model_horizons if h > max_day]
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
        return self._assemble_model(
            final_estimator=final_estimator,
            fitted_estimator=fitted_estimator,
            model_horizons=model_horizons,
            horizons_passed=horizons,
            tuning_table=tuning_table,
            cv_predictions=cv_predictions,
            seed=seed,
            compute_covariate_summary=compute_covariate_summary,
        )

    def _fit_on_full(self, estimator: Estimator, training: TrainingData) -> FittedEstimator:
        """Fit final estimator on ``full_train``, sharing read-only backend data safely."""
        if not self._cache_backends:
            return estimator.fit(training)
        lgb_mcs = _lgb_min_child_samples((estimator,))
        with (
            cyclops_fold_cache(self._cyclops_full_cache, reset_warm_starts=True),
            boosting_fold_cache(self._boosting_entries, self._boosting_prepared, max_entries=4),
            lightgbm_fold_cache(
                self._lightgbm_entries,
                self._lightgbm_prepared,
                max_entries=4,
                min_child_samples=lgb_mcs,
            ),
        ):
            return estimator.fit(training)

    def _run_prepared_adaptive_cv(
        self,
        estimator: Estimator,
        variance_range: LogUniform,
        *,
        scorer: Scorer | SurvivalScorer,
        horizons: Sequence[int] | None,
        seed: int,
        threads: int,
    ) -> tuple[list[Candidate], CrossValidation]:
        """Run adaptive log-variance search reusing pre-preprocessed folds & CyclopsData."""
        training = self._require_open()
        folds_idx = [f.held_out_indices for f in training.folds]
        penalty_attr = getattr(estimator, "penalty", "lasso")
        penalty: Literal["lasso", "ridge"] = "ridge" if penalty_attr == "ridge" else "lasso"
        model_kind: Literal["lr", "cox"] = (
            "cox" if type(estimator).outcome_type == "survival" else "lr"
        )
        fraction = float(type(estimator).validation_fraction)

        for fcache in self._cyclops_fold_caches.values():
            reset_cyclops_warm_starts(fcache)

        try:
            preprepared: list[_PreparedFold] = []
            est_outcome_type = type(estimator).outcome_type
            for fold in training.folds:
                k = fold.fold_index
                fit_seed = derive_seed(seed, f"fit.fold_{k}.estimator")
                if fraction > 0:
                    val_seed = derive_seed(seed, f"fit.fold_{k}.validation_rows")
                    base_td = fold.validation_split(fraction, val_seed)
                else:
                    base_td = fold.train
                td = _with_fit_context(
                    base_td,
                    seed=fit_seed,
                    threads=threads,
                    outcome_type=est_outcome_type,
                )
                f_mat = td.features.to_csr()
                f_start = prior_scale_start(f_mat, penalty)
                f_null = (
                    null_model_variance(
                        f_mat,
                        td.outcome,
                        model=model_kind,
                        days_at_risk=td.days_at_risk,
                    )
                    if penalty == "lasso"
                    else None
                )
                fcache: dict[Any, Any] = (
                    self._cyclops_fold_caches[k] if self._cache_backends else {}
                )
                preprepared.append(
                    _PreparedFold(
                        k=k,
                        held=fold.held_out_indices,
                        training=td,
                        held_features=fold.held_out,
                        cache=fcache,
                        start_variance=f_start,
                        null_variance=f_null,
                    )
                )
            return auto_search_variance(
                estimator,
                variance_range,
                self._preprocessing,
                training.full_train.features,
                self._train_outcome,
                self._train_days,
                self._train_persons,
                folds_idx,
                scorer=scorer,
                seed=seed,
                threads=threads,
                horizons=horizons,
                preprepared_folds=preprepared,
            )
        finally:
            for fcache in self._cyclops_fold_caches.values():
                reset_cyclops_warm_starts(fcache)

    def _run_prepared_cv(
        self,
        options: Sequence[Candidate],
        *,
        scorer: Scorer | SurvivalScorer,
        horizons: Sequence[int] | None,
        seed: int,
        threads: int,
    ) -> CrossValidation:
        """Score ``options`` over pre-sliced, pre-preprocessed folds without refitting steps."""
        training = self._require_open()
        n_rows = training.full_train.features.n_rows
        n_opts = len(options)
        n_cols = None if horizons is None else len(horizons)
        fold_rounds: list[list[int]] = [[] for _ in range(n_opts)]
        failed: dict[int, DataError] = {}
        group = np.full(n_rows, -1, dtype=np.int64)
        for fold in training.folds:
            group[fold.held_out_indices] = fold.fold_index
        lgb_min_mcs = _lgb_min_child_samples([cand.estimator for cand in options])

        def _score_survival(
            risk_arr: NDArray[np.float64], lp_arr: NDArray[np.float64] | None
        ) -> float:
            if scorer is survival_log_likelihood and lp_arr is not None:
                return float(
                    survival_log_likelihood(
                        risk_arr,
                        self._train_outcome,
                        self._train_days,
                        group,
                        linear_predictor=lp_arr,
                    )
                )
            return float(
                cast("SurvivalScorer", scorer)(
                    risk_arr, self._train_outcome, self._train_days, group
                )
            )

        # For large multi-horizon survival grids with multiple candidates, loop candidate-outer
        # so at most two (n_rows, n_cols) OOF buffers live in RAM at once instead of n_opts.
        if (
            n_cols is not None
            and n_opts > 1
            and n_rows * n_cols * n_opts > _PREPARED_OOF_STREAM_CELLS
        ):
            scores: list[float] = []
            best_idx: int | None = None
            best_score = float("-inf")
            best_oof: NDArray[np.float64] | None = None
            for c_idx, cand in enumerate(options):
                cand_oof = np.empty((n_rows, n_cols), dtype=np.float64)
                cand_lp = np.full(n_rows, np.nan, dtype=np.float64)
                cand_failed = False
                est = cand.estimator
                val_frac = float(type(est).validation_fraction)
                for fold in training.folds:
                    k = fold.fold_index
                    fcache = self._cyclops_fold_caches[k] if self._cache_backends else None
                    if fcache is not None:
                        reset_cyclops_warm_starts(fcache)
                    cm_cyclops = (
                        cyclops_fold_cache(fcache, reset_warm_starts=True)
                        if fcache is not None
                        else contextlib.nullcontext()
                    )
                    cm_boost = (
                        boosting_fold_cache(
                            self._boosting_entries, self._boosting_prepared, max_entries=8
                        )
                        if self._cache_backends
                        else contextlib.nullcontext()
                    )
                    cm_lgb = (
                        lightgbm_fold_cache(
                            self._lightgbm_entries,
                            self._lightgbm_prepared,
                            max_entries=8,
                            min_child_samples=lgb_min_mcs,
                        )
                        if self._cache_backends
                        else contextlib.nullcontext()
                    )
                    fit_seed = derive_seed(seed, f"fit.fold_{k}.estimator")
                    val_seed = derive_seed(seed, f"fit.fold_{k}.validation_rows")
                    with cm_cyclops, cm_boost, cm_lgb:
                        base_td = (
                            fold.validation_split(val_frac, val_seed)
                            if val_frac > 0
                            else fold.train
                        )
                        td = _with_fit_context(
                            base_td,
                            seed=fit_seed,
                            threads=threads,
                            outcome_type=type(est).outcome_type,
                        )
                        try:
                            fitted = est.fit(td)
                        except DataError as error:
                            failed[c_idx] = error
                            cand_failed = True
                            break
                        br = getattr(fitted, "best_rounds", None)
                        if isinstance(br, int) and not isinstance(br, bool) and br >= 1:
                            fold_rounds[c_idx].append(br)
                        cand_oof[fold.held_out_indices] = np.asarray(
                            fitted.predict_risk(fold.held_out, horizons=horizons),
                            dtype=np.float64,
                        )
                        lp_fn = getattr(fitted, "linear_predictor", None)
                        if callable(lp_fn):
                            cand_lp[fold.held_out_indices] = np.asarray(
                                lp_fn(fold.held_out), dtype=np.float64
                            )
                if cand_failed:
                    scores.append(float("-inf"))
                    continue
                s = _score_survival(cand_oof, cand_lp)
                scores.append(s)
                eff = s if np.isfinite(s) else float("-inf")
                if best_oof is None or eff > best_score:
                    best_score = eff
                    best_idx = c_idx
                    best_oof = cand_oof
            if len(failed) == n_opts and n_opts > 0:
                raise failed[0]
            assert best_idx is not None and best_oof is not None
            rounds = fold_rounds[best_idx]
            med_rounds = round(float(np.median(rounds))) if rounds else None
            return CrossValidation(
                selected=best_idx,
                scores=tuple(scores),
                risk=best_oof,
                selected_rounds=med_rounds,
            )

        oof: list[NDArray[np.float64]] = [
            np.empty(n_rows, dtype=np.float64)
            if n_cols is None
            else np.empty((n_rows, n_cols), dtype=np.float64)
            for _ in range(n_opts)
        ]
        oof_lp: list[NDArray[np.float64] | None] = [
            np.full(n_rows, np.nan, dtype=np.float64) if horizons is not None else None
            for _ in range(n_opts)
        ]

        for fold in training.folds:
            k = fold.fold_index
            fcache = self._cyclops_fold_caches[k] if self._cache_backends else None
            if fcache is not None:
                reset_cyclops_warm_starts(fcache)
            cm_cyclops = (
                cyclops_fold_cache(fcache, reset_warm_starts=True)
                if fcache is not None
                else contextlib.nullcontext()
            )
            cm_boost = (
                boosting_fold_cache(self._boosting_entries, self._boosting_prepared, max_entries=8)
                if self._cache_backends
                else contextlib.nullcontext()
            )
            cm_lgb = (
                lightgbm_fold_cache(
                    self._lightgbm_entries,
                    self._lightgbm_prepared,
                    max_entries=8,
                    min_child_samples=lgb_min_mcs,
                )
                if self._cache_backends
                else contextlib.nullcontext()
            )
            fit_seed = derive_seed(seed, f"fit.fold_{k}.estimator")
            val_seed = derive_seed(seed, f"fit.fold_{k}.validation_rows")
            with cm_cyclops, cm_boost, cm_lgb:
                for c_idx, cand in enumerate(options):
                    if c_idx in failed:
                        continue
                    est = cand.estimator
                    val_frac = float(type(est).validation_fraction)
                    base_td = (
                        fold.validation_split(val_frac, val_seed) if val_frac > 0 else fold.train
                    )
                    td = _with_fit_context(
                        base_td,
                        seed=fit_seed,
                        threads=threads,
                        outcome_type=type(est).outcome_type,
                    )
                    try:
                        fitted = est.fit(td)
                    except DataError as error:
                        failed[c_idx] = error
                        continue
                    br = getattr(fitted, "best_rounds", None)
                    if isinstance(br, int) and not isinstance(br, bool) and br >= 1:
                        fold_rounds[c_idx].append(br)
                    if horizons is None:
                        oof[c_idx][fold.held_out_indices] = np.asarray(
                            fitted.predict_risk(fold.held_out), dtype=np.float64
                        )
                    else:
                        oof[c_idx][fold.held_out_indices] = np.asarray(
                            fitted.predict_risk(fold.held_out, horizons=horizons),
                            dtype=np.float64,
                        )
                        lp_fn = getattr(fitted, "linear_predictor", None)
                        if callable(lp_fn) and oof_lp[c_idx] is not None:
                            lp_arr = oof_lp[c_idx]
                            assert lp_arr is not None
                            lp_arr[fold.held_out_indices] = np.asarray(
                                lp_fn(fold.held_out), dtype=np.float64
                            )

        if len(failed) == n_opts and n_opts > 0:
            raise failed[0]

        scores = []
        for c_idx in range(n_opts):
            if c_idx in failed:
                scores.append(float("-inf"))
                continue
            if horizons is None:
                scores.append(float(cast("Scorer", scorer)(oof[c_idx], self._train_outcome)))
            else:
                scores.append(_score_survival(oof[c_idx], oof_lp[c_idx]))

        best_idx = max(
            range(n_opts),
            key=lambda i: (scores[i] if np.isfinite(scores[i]) else float("-inf"), -i),
        )
        rounds = fold_rounds[best_idx]
        med_rounds = round(float(np.median(rounds))) if rounds else None
        return CrossValidation(
            selected=best_idx,
            scores=tuple(scores),
            risk=oof[best_idx],
            selected_rounds=med_rounds,
        )

    def _assemble_model(
        self,
        *,
        final_estimator: Estimator,
        fitted_estimator: FittedEstimator,
        model_horizons: tuple[int, ...],
        horizons_passed: Sequence[int] | None,
        tuning_table: pa.Table | None,
        cv_predictions: Predictions | None,
        seed: int,
        compute_covariate_summary: bool,
    ) -> Model:
        from prognos._engine.cache import spec_hash as key_hash
        from prognos._model import DevelopmentSummary, Model
        from prognos._provenance import capture_provenance

        hashed_spec: dict[str, Any] = {
            "problem": self._data.problem,
            "covariates": self._data.covariates,
            "estimator": final_estimator,
            "preprocessing": self._preprocessing,
        }
        if horizons_passed is not None and type(final_estimator).outcome_type == "survival":
            hashed_spec["horizons"] = list(model_horizons)
        pop = self._data.population
        cov_summary = (
            self._data.covariate_summary()
            if compute_covariate_summary
            else _empty_covariate_summary()
        )
        model: Model = Model._create(
            problem=self._data.problem,
            covariates=self._data.covariates,
            estimator=final_estimator,
            preprocessing=self._preprocessing,
            fitted_steps=self._full_fitted_steps,
            fitted_estimator=fitted_estimator,
            input_reference=self._input_reference,
            horizons=model_horizons,
            tuning=tuning_table,
            cv_predictions=cv_predictions,
            development=DevelopmentSummary(
                source=self._data.source,
                attrition=self._data.attrition,
                n=pop.num_rows,
                n_outcomes=int(_column(pop, "outcome", None).astype(np.bool_).sum()),
                performance=None,
                covariate_summary=cov_summary,
            ),
            provenance=capture_provenance(
                spec_hash=key_hash(hashed_spec),
                source=self._data.source,
                seed=seed,
            ),
        )
        return model

    def close(self) -> None:
        """Release all fold matrices, backend handles, and caches."""
        if self._closed:
            return
        if self._training is not None:
            for fold in self._training.folds:
                fold._cache.clear()
            self._training._cache.clear()
        for fcache in self._cyclops_fold_caches.values():
            fcache.clear()
        self._cyclops_fold_caches.clear()
        self._cyclops_full_cache.clear()
        self._boosting_entries.clear()
        self._boosting_prepared.clear()
        self._lightgbm_entries.clear()
        self._lightgbm_prepared.clear()
        self._training = None
        self._full_train = None
        if self._owns_test_set and self._test_set is not None:
            self._test_set.close()
        self._test_set = None
        self._closed = True
        release_allocator_memory()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        status = "closed" if self._closed else "open"
        n_folds = 0 if self._training is None else len(self._training.folds)
        return (
            f"PreparedSplit(train_rows={self._train_rows.size}, folds={n_folds}, "
            f"tier={self._tier!r}, status={status!r})"
        )


_PREPARED_OOF_STREAM_CELLS = 10_000_000


def _empty_covariate_summary() -> pa.Table:
    import pyarrow as pa

    columns: dict[str, pa.DataType] = {
        "covariate_id": pa.int64(),
        "name": pa.string(),
        "analysis": pa.string(),
    }
    for suffix in ("", "_outcome", "_no_outcome"):
        columns[f"count{suffix}"] = pa.int64()
        columns[f"mean{suffix}"] = pa.float64()
        columns[f"sd{suffix}"] = pa.float64()
    return pa.schema(columns).empty_table()


def prepare(
    data: PredictionData,
    partition: Partition,
    *,
    preprocessing: Sequence[PreprocessingStep] | None = None,
    for_estimator: Estimator | None = None,
    outcome_type: OutcomeType | None = None,
    test_set: PreparedTestSet | None = None,
    seed: int = 0,
    threads: int = 1,
    memory_budget_gb: float | None = None,
    cache_backends: bool = True,
) -> PreparedSplit:
    """Materialize and preprocess CV folds and full training rows once for multiple estimators.

    Provide either an explicit ``preprocessing`` pipeline (pass ``preprocessing=()`` for no
    preprocessing) or ``for_estimator=...`` to use that estimator's default preprocessing.
    Use as a context manager so CSR matrices and native backend handles are released cleanly
    when finished.

    Args:
        data: Extracted `PredictionData`.
        partition: Train/test/fold split created on ``data``.
        preprocessing: Explicit preprocessing steps to fit per fold and on full training.
            Mutually exclusive with ``for_estimator``.
        for_estimator: Estimator whose ``default_preprocessing()`` should be materialized.
            Mutually exclusive with ``preprocessing``.
        outcome_type: Outcome type (``"binary"`` or ``"survival"``) passed to outcome-aware
            preprocessing steps such as `ScreenedInteractions`. Defaults to
            ``type(for_estimator).outcome_type`` when ``for_estimator`` is given, or
            ``"binary"`` when ``preprocessing`` is given.
        test_set: Optional task-level `PreparedTestSet` shared across multiple learning-curve
            budgets or orderings (not closed when this `PreparedSplit` closes).
        seed: Base seed for deterministic preprocessing steps.
        threads: Number of threads for preprocessing and fold loading.
        memory_budget_gb: Optional RAM ceiling (in GB) used to choose between in-memory,
            phase-staged, and disk-streamed caching tiers.
        cache_backends: Reuse immutable backend handles (such as ``CyclopsData``,
            ``DMatrix``, and ``lgb.Dataset``) across estimators on this prepared split.
            Warm-start solutions are always reset between ``fit()`` calls so results stay
            identical regardless of estimator execution order.

    Returns:
        A `PreparedSplit` context manager ready for `fit` and `predict`.

    Raises:
        SpecError: If neither or both of ``preprocessing`` and ``for_estimator`` are given,
            if ``outcome_type`` is invalid or conflicts with ``for_estimator``, or if any
            step is invalid.
        DataError: If ``partition`` does not belong to ``data`` or training has no outcomes.
    """
    from prognos._model import _check_partition

    expect(data, PredictionData, function="prepare", argument="data")
    expect(partition, Partition, function="prepare", argument="partition")
    expect_count(seed, function="prepare", argument="seed", minimum=0)
    expect_count(threads, function="prepare", argument="threads", minimum=1)
    if test_set is not None:
        expect(test_set, PreparedTestSet, function="prepare", argument="test_set")
        test_set._require_open()
    if outcome_type is not None and outcome_type not in ("binary", "survival"):
        raise SpecError(
            message(
                f"Unknown outcome_type: {outcome_type!r}.",
                "prepare() supports 'binary' or 'survival' outcome_type.",
                "Pass outcome_type='binary', outcome_type='survival', or omit it.",
                outcome_type,
            )
        )

    if (preprocessing is None) == (for_estimator is None):
        raise SpecError(
            message(
                "prepare() requires exactly one of preprocessing or for_estimator.",
                "Different model families use different default preprocessing (for example "
                "LogisticRegression uses prognos.preprocessing.linear(), whereas XGBoost does "
                "not), so leaving preprocessing unspecified would be ambiguous.",
                "Pass preprocessing=[...] (or preprocessing=() for none), or pass "
                "for_estimator=pg.LogisticRegression().",
                {"preprocessing": preprocessing, "for_estimator": for_estimator},
            )
        )
    prep_outcome_type: OutcomeType
    if for_estimator is not None:
        expect(for_estimator, Estimator, function="prepare", argument="for_estimator")
        est_outcome_type: OutcomeType = type(for_estimator).outcome_type
        if outcome_type is not None and est_outcome_type != outcome_type:
            raise SpecError(
                message(
                    f"outcome_type={outcome_type!r} conflicts with "
                    f"{type(for_estimator).__name__} (outcome_type={est_outcome_type!r}).",
                    "prepare() uses the estimator's outcome type when for_estimator is given.",
                    f"Omit outcome_type or pass outcome_type={est_outcome_type!r}.",
                    {
                        "for_estimator": type(for_estimator).__name__,
                        "outcome_type": outcome_type,
                    },
                )
            )
        prep_outcome_type = est_outcome_type
        steps = tuple(for_estimator.default_preprocessing())
    else:
        assert preprocessing is not None
        if isinstance(preprocessing, (str, bytes)) or not isinstance(preprocessing, Sequence):
            raise SpecError(
                message(
                    "preprocessing must be a sequence of PreprocessingStep instances.",
                    "Steps are fitted in order inside each fold.",
                    "Pass a list/tuple of steps, or () for no preprocessing.",
                    type(preprocessing).__name__,
                )
            )
        for step in preprocessing:
            expect(step, PreprocessingStep, function="prepare", argument="preprocessing")
        prep_outcome_type = outcome_type if outcome_type is not None else "binary"
        steps = tuple(preprocessing)

    population = data.population
    _check_partition(partition, population)

    rows = np.sort(np.asarray(partition.train, dtype=np.int64))
    if rows.size == 0:
        raise DataError(
            message(
                "The training set is empty.",
                "A model needs training rows to fit on.",
                "Pass a partition with training rows.",
                0,
            )
        )
    positions = _row_positions(population, rows)
    outcome = _column(population, "outcome", None)[positions].astype(np.bool_)
    if not bool(outcome.any()):
        raise DataError(
            message(
                "Nobody in the training set has the outcome.",
                "A prediction model needs at least one outcome in the training set.",
                "Use more data, a smaller test_fraction, or a larger outcome budget.",
                int(rows.size),
            )
        )
    days_at_risk = _column(population, "days_at_risk", 1)[positions].astype(np.int64)
    persons = _column(population, "person_id", None)[positions].astype(np.int64)

    # Determine memory tier cleanly from cgroup/OS budget and estimated nnz
    cov_data = data.covariate_data
    ref = cov_data.reference
    cov_ids = np.asarray(ref.column("covariate_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    raw_csr = cov_data._to_csr(row_ids=rows, covariate_ids=cov_ids, dtype="float64")
    events = cov_data._to_events(row_ids=rows, covariate_ids=cov_ids, selected_rows_only=True)
    raw_features = Features._from_canonical_csr(raw_csr, ref, row_ids=rows, events=events)

    budget = effective_available_memory_bytes(memory_budget_gb)
    nnz = int(raw_csr.nnz)
    if nnz > _TIER_STAGED_NNZ_CAP or (budget is not None and nnz * 60 > budget):
        tier: Literal["memory", "phase_staged", "disk_stream"] = "disk_stream"
    elif nnz > _TIER_MEMORY_NNZ_CAP or (budget is not None and nnz * 24 > budget):
        tier = "phase_staged"
    else:
        tier = "memory"

    # Build fold indices in training-row positional space
    row_to_pos = {int(r): i for i, r in enumerate(rows.tolist())}
    fold_positions: list[NDArray[np.int64]] = []
    for k in range(partition.n_folds):
        f_rows = np.asarray(partition.fold(k), dtype=np.int64)
        f_pos = np.array([row_to_pos[int(r)] for r in f_rows.tolist()], dtype=np.int64)
        f_pos.sort()
        if f_pos.size > 0:
            fold_positions.append(f_pos)

    all_pos = np.arange(rows.size, dtype=np.int64)
    prepared_folds: list[PreparedFold] = []
    if len(fold_positions) >= 2:
        for k, held_pos in enumerate(fold_positions):
            mask = np.ones(rows.size, dtype=np.bool_)
            mask[held_pos] = False
            fit_pos = all_pos[mask]
            fit_outcome = outcome[fit_pos]
            fit_days = days_at_risk[fit_pos]
            fit_persons = persons[fit_pos]
            if not bool(fit_outcome.any()):
                raise DataError(
                    message(
                        "The training rows of a fold have no outcomes.",
                        "A model cannot be fitted on them.",
                        "Use fewer folds or more data.",
                        f"fold {k}: {fit_pos.size} rows, 0 outcomes",
                    )
                )
            fit_raw = take_rows(raw_features, fit_pos)
            held_raw = take_rows(raw_features, held_pos)
            prep_td = TrainingData(
                features=fit_raw,
                outcome=fit_outcome,
                days_at_risk=fit_days,
                validation=None,
                seed=derive_seed(seed, f"fit.fold_{k}.preprocessing"),
                threads=threads,
                outcome_type=prep_outcome_type,
                person_ids=fit_persons,
            )
            f_steps, f_train_feat = fit_steps(steps, prep_td)
            f_held_feat = apply_steps(f_steps, held_raw)
            fold_train_td = TrainingData(
                features=f_train_feat,
                outcome=fit_outcome,
                days_at_risk=fit_days,
                validation=None,
                seed=derive_seed(seed, f"fit.fold_{k}"),
                threads=threads,
                outcome_type=prep_outcome_type,
                person_ids=fit_persons,
            )

            def _make_splitter(
                base_td: TrainingData = fold_train_td,
                feats: Features = f_train_feat,
                y: NDArray[np.bool_] = fit_outcome,
                d: NDArray[np.int64] = fit_days,
                p: NDArray[np.int64] = fit_persons,
                th: int = threads,
            ) -> Callable[[float, int], TrainingData]:
                def _split(fraction: float, val_seed: int) -> TrainingData:
                    return _split_validation_rows(base_td, feats, y, d, p, fraction, val_seed, th)

                return _split

            prepared_folds.append(
                PreparedFold(
                    fold_index=k,
                    train=fold_train_td,
                    train_person_ids=fit_persons,
                    held_out=f_held_feat,
                    held_out_outcome=outcome[held_pos],
                    held_out_days_at_risk=days_at_risk[held_pos],
                    held_out_indices=held_pos,
                    fitted_steps=tuple(f_steps),
                    _val_splitter=_make_splitter(),
                )
            )

    # Fit preprocessing once on all training rows
    full_prep_td = TrainingData(
        features=raw_features,
        outcome=outcome,
        days_at_risk=days_at_risk,
        validation=None,
        seed=derive_seed(seed, "fit.final.preprocessing"),
        threads=threads,
        outcome_type=prep_outcome_type,
        person_ids=persons,
    )
    full_steps, full_feat = fit_steps(steps, full_prep_td)
    full_train_td = TrainingData(
        features=full_feat,
        outcome=outcome,
        days_at_risk=days_at_risk,
        validation=None,
        seed=derive_seed(seed, "fit.final"),
        threads=threads,
        outcome_type=prep_outcome_type,
        person_ids=persons,
    )

    return PreparedSplit(
        data=data,
        partition=partition,
        preprocessing=steps,
        seed=seed,
        threads=threads,
        tier=tier,
        train_rows=rows,
        train_positions=positions,
        train_outcome=outcome,
        train_days=days_at_risk,
        train_persons=persons,
        input_reference=ref,
        folds=tuple(prepared_folds),
        full_train=full_train_td,
        full_fitted_steps=tuple(full_steps),
        test_set=test_set,
        owns_test_set=False,
        cache_backends=cache_backends,
        outcome_type=prep_outcome_type,
    )
