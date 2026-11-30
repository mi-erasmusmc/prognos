"""Regularised regression through the upstream Cyclops Python package.

Cyclops does the fitting. Prediction, the choice of the prior variance and saving are done
here, so that a saved model needs only NumPy to predict.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import json
import math
import os
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from prognos._engine.native import native_module
from prognos._engine.parquet import read_parquet, write_parquet
from prognos._errors import DataError, MissingDependencyError, check_format, message
from prognos.extend import Features, FittedEstimator, FittedStep, LinearWeights, TrainingData

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray
    from scipy.sparse import csr_matrix

    from prognos._backends.survival import CoxFitted
    from prognos.models import CoxRegression, LogisticRegression
    from prognos.preprocessing import PreprocessingStep

__all__ = [
    "STREAM_BAND_NNZ",
    "LinearFit",
    "LogisticFitted",
    "ParquetPreloadResult",
    "Pass1Stats",
    "can_stream_steps_to_cyclops",
    "compute_multifold_parquet_stats",
    "cyclops_fold_cache",
    "fit_cox",
    "fit_linear",
    "fit_logistic",
    "get_or_load_cyclops_data",
    "load_logistic",
    "null_model_variance",
    "preload_cyclops_fold",
    "preload_cyclops_from_parquet",
    "prior_scale_start",
    "release_allocator_memory",
    "reset_cyclops_warm_starts",
    "set_profile_sink",
    "stream_linear_predictor_from_parquet",
]

_PRIOR = {"lasso": "laplace", "ridge": "normal"}
_FORMAT_VERSION = (1, 0)
_FORMAT = "prognos.logistic/{}.{}".format(*_FORMAT_VERSION)
_CYCLOPS_CACHE = threading.local()
_PROFILE_SINK: Callable[[dict[str, Any]], None] | None = None


def _load_malloc_trim() -> Any:
    if sys.platform != "linux":
        return None
    try:
        libc = ctypes.CDLL("libc.so.6")
        trim = libc.malloc_trim
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        return trim
    except (OSError, AttributeError):
        return None


_LIBC_MALLOC_TRIM = _load_malloc_trim()


def release_allocator_memory() -> None:
    """Return freed Arrow and glibc heap pages to the OS after large fold/model releases."""
    gc.collect()
    try:
        import pyarrow as pa

        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    if _LIBC_MALLOC_TRIM is not None:
        try:
            _LIBC_MALLOC_TRIM(0)
        except Exception:
            pass


def set_profile_sink(sink: Callable[[dict[str, Any]], None] | None) -> None:
    """Register (or clear) an optional callback receiving sub-phase timing/RAM dicts."""
    global _PROFILE_SINK
    _PROFILE_SINK = sink


def _proc_mem_gb() -> tuple[float, float]:
    """Return ``(rss_gb, vmhwm_gb)`` on Linux, or ``(0.0, 0.0)`` elsewhere."""
    try:
        rss_kb = 0
        hwm_kb = 0
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
                elif line.startswith("VmHWM:"):
                    hwm_kb = int(line.split()[1])
        return round(rss_kb / (1024.0 * 1024.0), 3), round(hwm_kb / (1024.0 * 1024.0), 3)
    except OSError:
        return 0.0, 0.0


def _emit_profile(event: str, **fields: Any) -> None:
    sink = _PROFILE_SINK
    if sink is None:
        return
    rss_gb, hwm_gb = _proc_mem_gb()
    sink({"event": event, "rss_gb": rss_gb, "hwm_gb": hwm_gb, **fields})


_ArrayId = tuple[int, tuple[int, ...], int]
_FoldKey = (
    tuple[tuple[int, int], _ArrayId, _ArrayId, _ArrayId, _ArrayId, _ArrayId | None, str]
    | tuple[tuple[int, int], str]
)


def _buffer_owner(arr: NDArray[Any]) -> object:
    """Return the root object owning ``arr``'s memory buffer so views stay anchored."""
    owner: object = arr
    while isinstance(owner, np.ndarray) and owner.base is not None:
        owner = owner.base
    return owner


def _array_identity(arr: NDArray[Any]) -> _ArrayId:
    """Return ``(data_ptr, shape, dtype_num)`` distinguishing array contents by buffer."""
    return (int(arr.__array_interface__["data"][0]), arr.shape, arr.dtype.num)


@dataclass(slots=True)
class _CachedFold:
    """Loaded ``CyclopsData``, reusable model handle, and per-penalty warm-start history."""

    data: Any
    covariate_ids: NDArray[np.int64]
    fitter: Any | None
    solutions: dict[str, list[tuple[float, NDArray[np.float64]]]]
    refs: tuple[object, ...]
    cox_inv_order: NDArray[np.int32] | None = None


def reset_cyclops_warm_starts(entries: Mapping[Any, _CachedFold]) -> None:
    """Clear per-penalty warm-start solutions and reset fitter start values (ADR 0018).

    Allows immutable ``CyclopsData`` handles to be shared safely across distinct ``fit()``
    calls without order-dependent warm-start contamination.
    """
    for entry in entries.values():
        entry.solutions.clear()
        if entry.fitter is not None:
            set_start = getattr(entry.fitter, "set_start_values", None)
            if callable(set_start):
                try:
                    n_beta = entry.covariate_ids.size + (1 if entry.cox_inv_order is None else 0)
                    set_start(np.zeros(n_beta, dtype=np.float64))
                except Exception:
                    entry.fitter = None
            else:
                entry.fitter = None


@contextlib.contextmanager
def cyclops_fold_cache(
    entries: dict[Any, _CachedFold] | None = None,
    *,
    single_fold: bool = False,
    reset_warm_starts: bool = False,
) -> Generator[dict[Any, _CachedFold], None, None]:
    """Cache loaded ``CyclopsData`` and warm-start solutions within one CV fold on this thread."""
    previous = getattr(_CYCLOPS_CACHE, "entries", None)
    previous_single = getattr(_CYCLOPS_CACHE, "single_fold", False)
    owned = entries is None
    cache: dict[Any, _CachedFold] = {} if entries is None else entries
    if reset_warm_starts and cache:
        reset_cyclops_warm_starts(cache)
    _CYCLOPS_CACHE.entries = cache
    _CYCLOPS_CACHE.single_fold = single_fold
    try:
        yield cache
    finally:
        if owned:
            cache.clear()
        elif reset_warm_starts and cache:
            reset_cyclops_warm_starts(cache)
        _CYCLOPS_CACHE.entries = previous
        _CYCLOPS_CACHE.single_fold = previous_single


def _fold_key(
    matrix: csr_matrix,
    outcome: NDArray[np.bool_],
    days_raw: NDArray[Any] | None,
    model: Literal["lr", "cox"],
) -> _FoldKey:
    """Return the buffer-identity cache key for ``(matrix, outcome, days_raw, model)``."""
    return (
        matrix.shape,
        _array_identity(matrix.data),
        _array_identity(matrix.indices),
        _array_identity(matrix.indptr),
        _array_identity(outcome),
        _array_identity(days_raw) if days_raw is not None else None,
        model,
    )


def get_or_load_cyclops_data(
    entries: dict[Any, _CachedFold],
    matrix: csr_matrix,
    outcome: NDArray[np.bool_],
    *,
    model: Literal["lr", "cox"] = "lr",
    days_at_risk: NDArray[np.int64] | None = None,
) -> Any:
    """Return a cached immutable ``CyclopsData`` handle for ``matrix``, loading on miss."""
    days_raw: NDArray[Any] | None = (
        np.asarray(days_at_risk) if model == "cox" and days_at_risk is not None else None
    )
    key = _fold_key(matrix, outcome, days_raw, model)
    cached = entries.get(key)
    if cached is not None:
        return cached.data
    short_key = (matrix.shape, model)
    cached = entries.get(short_key)
    if cached is not None:
        return cached.data
    loaded = preload_cyclops_fold(
        entries,
        matrix,
        outcome,
        model=model,
        days_at_risk=days_at_risk,
    )
    if not loaded:
        raise DataError("Could not load CyclopsData for this training matrix.")
    entry = entries.pop(short_key)
    refs = tuple(
        _buffer_owner(a)
        for a in (matrix.data, matrix.indices, matrix.indptr, outcome, days_raw)
        if a is not None
    )
    entries[key] = _CachedFold(
        data=entry.data,
        covariate_ids=entry.covariate_ids,
        fitter=entry.fitter,
        solutions=entry.solutions,
        refs=refs,
        cox_inv_order=entry.cox_inv_order,
    )
    return entry.data


def prior_scale_start(matrix: csr_matrix, penalty: Literal["lasso", "ridge"]) -> float:
    """Return the prior-scale starting variance ``c * n / sum(X_ij^2)``."""
    n_rows = matrix.shape[0]
    if n_rows == 0 or matrix.nnz == 0:
        return 1.0
    data = matrix.data
    if data.dtype == np.float64:
        sq_sum = float(np.dot(data, data))
    else:
        sq_sum = 0.0
        chunk = 4_000_000
        for start in range(0, data.size, chunk):
            part = data[start : start + chunk].astype(np.float64, copy=False)
            sq_sum += float(np.dot(part, part))
    if not math.isfinite(sq_sum) or sq_sum <= 0.0:
        return 1.0
    scale = 3.0 if penalty == "lasso" else 1.0
    return scale * n_rows / sq_sum


def _null_model_residual(
    outcome: NDArray[np.bool_],
    *,
    model: Literal["lr", "cox"],
    days_at_risk: NDArray[np.int64] | None = None,
) -> NDArray[np.float64]:
    """Return the null-model score residual vector ``y - mu_0`` for logistic or Cox."""
    if model == "lr":
        return np.asarray(outcome.astype(np.float64) - float(np.mean(outcome)), dtype=np.float64)
    if model == "cox":
        if days_at_risk is None:
            raise ValueError("Cox null-model variance requires days_at_risk.")
        days = np.asarray(days_at_risk, dtype=np.int64)
        if days.size > 0 and int(np.min(days)) >= 0 and int(np.max(days)) <= 100_000:
            max_day = int(np.max(days))
            at_risk = np.cumsum(np.bincount(days, minlength=max_day + 1)[::-1])[::-1]
            events = np.bincount(days[outcome], minlength=max_day + 1)
            h0 = np.cumsum(np.where(at_risk > 0, events / np.maximum(at_risk, 1), 0.0))
            return np.asarray(outcome.astype(np.float64) - h0[days], dtype=np.float64)
        unique_days, inverse, counts = np.unique(days, return_inverse=True, return_counts=True)
        at_risk = np.cumsum(counts[::-1])[::-1]
        event_counts = np.bincount(inverse[outcome], minlength=unique_days.size)
        h0 = np.cumsum(np.where(at_risk > 0, event_counts / np.maximum(at_risk, 1), 0.0))
        return np.asarray(outcome.astype(np.float64) - h0[inverse], dtype=np.float64)
    raise ValueError(f"Unknown model {model!r}.")


def null_model_variance(
    matrix: csr_matrix,
    outcome: NDArray[np.bool_],
    *,
    model: Literal["lr", "cox"] = "lr",
    days_at_risk: NDArray[np.int64] | None = None,
) -> float | None:
    """Return the exact Laplace prior variance at and below which every coefficient is zero."""
    if matrix.shape[1] == 0 or matrix.nnz == 0 or not outcome.any():
        return None
    residuals = _null_model_residual(outcome, model=model, days_at_risk=days_at_risk)
    gradient = np.asarray(matrix.T @ residuals, dtype=np.float64)
    if gradient.size == 0:
        return None
    max_g2 = float(np.max(gradient * gradient))
    if not math.isfinite(max_g2) or max_g2 <= 0.0:
        return None
    return 2.0 / max_g2


def _cyclops() -> Any:
    try:
        import cyclops
    except ImportError as error:
        raise MissingDependencyError(
            message(
                "The Cyclops package is not installed.",
                "LogisticRegression and CoxRegression are fitted by Cyclops "
                "(currently Linux/macOS only; ohdsi-cyclops is not published on PyPI yet).",
                "On Linux/macOS (requires CMake, a C++17 compiler, and `brew install libomp` "
                "on macOS) install with "
                'pip install "ohdsi-cyclops @ '
                'git+https://github.com/OHDSI/Cyclops.git@develop#subdirectory=python"; '
                "on Windows use XGBoost, LightGBM, PyTorch, or SklearnClassifier.",
                "import cyclops",
            )
        ) from error
    return cyclops


@dataclass(frozen=True, slots=True, kw_only=True)
class LinearFit:
    """The result of one Cyclops fit.

    Attributes:
        intercept: The intercept, or ``None`` for a model without one.
        coefficients: One coefficient per column of the matrix that was fitted.
        log_likelihood: The log likelihood at the solution, without the prior.
        iterations: The number of iterations Cyclops used.
    """

    intercept: float | None
    coefficients: NDArray[np.float64]
    log_likelihood: float
    iterations: int
    linear_predictor: NDArray[np.float64] | None = field(default=None, compare=False, repr=False)


CHUNK_NON_ZEROS = 8_000_000
"""About how many non-zeros `load_by_column_chunks` hands Cyclops at a time."""


def column_chunks(matrix: csr_matrix, non_zeros: int = CHUNK_NON_ZEROS) -> list[tuple[int, int]]:
    """Cut the columns into consecutive ranges of about ``non_zeros`` stored entries each.

    A column with more entries than that is a range of its own.
    """
    n_columns = matrix.shape[1]
    if n_columns == 0:
        return []
    per_column = np.bincount(matrix.indices, minlength=n_columns)
    total = np.cumsum(per_column)
    chunks: list[tuple[int, int]] = []
    first = 0
    while first < n_columns:
        done = int(total[first - 1]) if first else 0
        last = int(np.searchsorted(total, done + max(non_zeros, 1), side="right"))
        last = min(max(last, first + 1), n_columns)
        chunks.append((first, last))
        first = last
    return chunks


def _supports_fast_csr(data: Any) -> bool:
    """Return whether ``data`` supports direct CSR loading via ``add_covariates_csr``."""
    return hasattr(data, "add_covariates_csr")


def _load_csr_fast(
    data: Any,
    matrix: csr_matrix,
    outcome: NDArray[np.bool_],
    *,
    model: Literal["lr", "cox"],
    days_at_risk: NDArray[np.int64] | None,
    is_indicator: NDArray[np.bool_] | None,
    all_ones: bool,
) -> tuple[Any, NDArray[np.int32] | None]:
    """Load CSR data directly into Cyclops without CSR-to-CSC transposition or copying."""
    n_rows, n_columns = matrix.shape
    outcome_arr = np.ascontiguousarray(outcome)
    row_order: NDArray[np.intp] | None = None
    inv_order: NDArray[np.int32] | None = None
    if model == "cox":
        if days_at_risk is None:
            raise ValueError("Cox regression requires days_at_risk.")
        days_raw = np.asarray(days_at_risk)
        days = np.ascontiguousarray(
            days_raw,
            dtype=np.int64 if np.issubdtype(days_raw.dtype, np.integer) else np.float64,
        )
        order = np.lexsort((outcome_arr, -days))
        strata = np.zeros(n_rows, dtype=np.int32)
        if n_rows <= 1 or bool(np.array_equal(order, np.arange(n_rows, dtype=order.dtype))):
            data.set_outcome(outcome_arr, time=days, strata=strata)
        else:
            data.set_outcome(outcome_arr[order], time=days[order], strata=strata)
            row_order = order
            inv_order = np.empty(n_rows, dtype=np.int32)
            inv_order[order] = np.arange(n_rows, dtype=np.int32)
    else:
        data.set_outcome(outcome_arr)

    if n_columns > 0:
        if all_ones or (is_indicator is not None and bool(np.all(is_indicator))):
            values = None
            indicator_mask = None
        elif is_indicator is not None and bool(np.any(is_indicator)):
            values = matrix.data
            indicator_mask = np.ascontiguousarray(is_indicator, dtype=np.bool_)
        else:
            values = matrix.data
            indicator_mask = None
        data.add_covariates_csr(
            matrix.indptr,
            matrix.indices,
            values,
            covariate_ids=np.arange(1, n_columns + 1, dtype=np.int64),
            row_order=row_order,
            is_indicator=indicator_mask,
        )

    if model == "lr":
        data.add_intercept()
    data.finalize()
    return data, inv_order


def _load_cyclops_data(
    cyclops: Any,
    matrix: csr_matrix,
    outcome: NDArray[np.bool_],
    *,
    model: Literal["lr", "cox"] = "lr",
    days_at_risk: NDArray[np.int64] | None = None,
    non_zeros: int = CHUNK_NON_ZEROS,
    is_indicator: NDArray[np.bool_] | None = None,
    all_ones: bool = False,
) -> tuple[Any, NDArray[np.int32] | None]:
    """Internal helper returning ``(CyclopsData, cox_inv_order)``."""
    from scipy.sparse import csc_matrix

    data = cyclops.CyclopsData.create(model)
    if _supports_fast_csr(data):
        return _load_csr_fast(
            data,
            matrix,
            outcome,
            model=model,
            days_at_risk=days_at_risk,
            is_indicator=is_indicator,
            all_ones=all_ones,
        )
    y = outcome.astype(np.float64)
    n_rows, _ = matrix.shape
    order: NDArray[np.intp] | None = None
    inv_order: NDArray[np.int32] | None = None
    if model == "cox":
        if days_at_risk is None:
            raise ValueError("Cox regression requires days_at_risk.")
        time = np.asarray(days_at_risk, dtype=np.float64)
        order = np.lexsort((y, -time))
        strata = np.zeros(len(y), dtype=np.int64)
        data.set_outcome(y[order], time=time[order], strata=strata)
        inv_order = np.empty(n_rows, dtype=np.int32)
        inv_order[order] = np.arange(n_rows, dtype=np.int32)
    else:
        data.set_outcome(y)
    chunks = column_chunks(matrix, non_zeros)
    native = native_module()
    if native is not None:
        for first, last in chunks:
            csc_indptr, csc_indices, csc_data = native.csr_to_csc_chunk(
                matrix.indptr,
                matrix.indices,
                matrix.data,
                first,
                last,
                inv_order,
            )
            chunk = csc_matrix(
                (csc_data, csc_indices, csc_indptr),
                shape=(n_rows, last - first),
                copy=False,
            )
            chunk.has_sorted_indices = True
            data.add_covariates(chunk, covariate_ids=np.arange(first + 1, last + 1, dtype=np.int64))
            del chunk
    elif len(chunks) == 1:
        first, last = chunks[0]
        chunk = (matrix if order is None else matrix[order]).tocsc(copy=False)
        data.add_covariates(chunk, covariate_ids=np.arange(first + 1, last + 1, dtype=np.int64))
        del chunk
    else:
        for first, last in chunks:
            kept_pos = np.flatnonzero((matrix.indices >= first) & (matrix.indices < last))
            if kept_pos.size == 0:
                chunk = csc_matrix((n_rows, last - first), dtype=np.float64)
            else:
                old_rows = (np.searchsorted(matrix.indptr, kept_pos, side="right") - 1).astype(
                    np.int32, copy=False
                )
                chunk_rows = old_rows if inv_order is None else inv_order[old_rows]
                local_cols = (matrix.indices[kept_pos] - first).astype(np.int32, copy=False)
                chunk = csc_matrix(
                    (matrix.data[kept_pos], (chunk_rows, local_cols)),
                    shape=(n_rows, last - first),
                )
                del old_rows, chunk_rows, local_cols
            data.add_covariates(chunk, covariate_ids=np.arange(first + 1, last + 1, dtype=np.int64))
            del kept_pos, chunk
    if model == "lr":
        data.add_intercept()
    data.finalize()
    return data, inv_order


def load_by_column_chunks(
    cyclops: Any,
    matrix: csr_matrix,
    outcome: NDArray[np.bool_],
    *,
    model: Literal["lr", "cox"] = "lr",
    days_at_risk: NDArray[np.int64] | None = None,
    non_zeros: int = CHUNK_NON_ZEROS,
    is_indicator: NDArray[np.bool_] | None = None,
    all_ones: bool = False,
) -> Any:
    """Load a regression into Cyclops, directly from CSR when supported or by column chunks.

    When Cyclops exposes ``add_covariates_csr``, columns, binary indicator flags, and
    survival ``row_order`` permutations are streamed straight from the CSR buffers in C++
    with no CSR-to-CSC transpose or row-reordered matrix copy. Otherwise falls back to
    loading consecutive CSC column chunks so peak memory stays bounded. Columns get ids 1
    to ``n_columns`` in order (with intercept id 0 for logistic regression).

    For Cox regression, rows are ordered by decreasing follow-up time (breaking ties by
    ascending outcome, matching Cyclops' ``_row_order``) and passed with a zero stratum
    vector as required by Cyclops' survival kernels.
    """
    _CYCLOPS_CACHE.last_inv_order = None
    data, inv_order = _load_cyclops_data(
        cyclops,
        matrix,
        outcome,
        model=model,
        days_at_risk=days_at_risk,
        non_zeros=non_zeros,
        is_indicator=is_indicator,
        all_ones=all_ones,
    )
    _CYCLOPS_CACHE.last_inv_order = (data, inv_order)
    return data


def _load_with_inv_order(
    cyclops: Any,
    matrix: csr_matrix,
    outcome: NDArray[np.bool_],
    *,
    model: Literal["lr", "cox"] = "lr",
    days_at_risk: NDArray[np.int64] | None = None,
    non_zeros: int = CHUNK_NON_ZEROS,
    is_indicator: NDArray[np.bool_] | None = None,
    all_ones: bool = False,
) -> tuple[Any, NDArray[np.int32] | None]:
    """Call ``load_by_column_chunks`` while recovering ``cox_inv_order``."""
    _CYCLOPS_CACHE.last_inv_order = None
    try:
        data = load_by_column_chunks(
            cyclops,
            matrix,
            outcome,
            model=model,
            days_at_risk=days_at_risk,
            non_zeros=non_zeros,
            is_indicator=is_indicator,
            all_ones=all_ones,
        )
        last = getattr(_CYCLOPS_CACHE, "last_inv_order", None)
    finally:
        _CYCLOPS_CACHE.last_inv_order = None
    inv_order = last[1] if isinstance(last, tuple) and len(last) == 2 and last[0] is data else None
    return data, inv_order


def _scan_csr_for_cyclops(
    matrix: csr_matrix, n_columns: int, is_indicator: NDArray[np.bool_] | None
) -> tuple[bool, bool, NDArray[np.bool_] | None]:
    if not matrix.nnz:
        return True, is_indicator is None, is_indicator
    native = native_module()
    if (
        is_indicator is None
        and native is not None
        and matrix.data.dtype in (np.float32, np.float64)
    ):
        all_finite, detected_all_ones, detected_indicator = native.csr_finite_and_indicators(
            matrix.indices, matrix.data, n_columns
        )
        return all_finite, detected_all_ones, detected_indicator
    all_finite = bool(np.all(np.isfinite(matrix.data)))
    return all_finite, False, is_indicator


def preload_cyclops_fold(
    entries: dict[Any, _CachedFold],
    matrix: csr_matrix,
    outcome: NDArray[np.bool_],
    *,
    model: Literal["lr", "cox"] = "lr",
    days_at_risk: NDArray[np.int64] | None = None,
    is_indicator: NDArray[np.bool_] | None = None,
) -> bool:
    """Preload ``CyclopsData`` for one CV fold so the caller can drop its Python CSR."""
    n_rows, n_columns = matrix.shape
    if n_rows == 0 or n_columns == 0 or len(outcome) != n_rows or not outcome.any():
        return False
    if model == "cox":
        if days_at_risk is None:
            return False
        days = np.asarray(days_at_risk)
        if (
            days.ndim != 1
            or len(days) != n_rows
            or not np.issubdtype(days.dtype, np.integer)
            or bool((days < 1).any())
        ):
            return False
    try:
        cyclops = _cyclops()
    except MissingDependencyError:
        return False
    if model == "cox" and not callable(getattr(cyclops.CyclopsModel, "predict", None)):
        return False
    all_finite, effective_all_ones, effective_indicator = _scan_csr_for_cyclops(
        matrix, n_columns, is_indicator
    )
    if not all_finite:
        return False
    data, inv_order = _load_with_inv_order(
        cyclops,
        matrix,
        outcome,
        model=model,
        days_at_risk=days_at_risk,
        non_zeros=CHUNK_NON_ZEROS,
        is_indicator=effective_indicator,
        all_ones=effective_all_ones,
    )
    entries[(matrix.shape, model)] = _CachedFold(
        data=data,
        covariate_ids=np.asarray(data.covariate_ids, dtype=np.int64),
        fitter=None,
        solutions={},
        refs=(),
        cox_inv_order=inv_order,
    )
    return True


STREAM_BAND_NNZ = 125_000_000
"""Target maximum non-zeros per CSC column band when streaming Parquet directly into Cyclops."""

_MAX_STREAM_BANDS = 64


@dataclass(slots=True)
class ParquetPreloadResult:
    """Result of streaming Parquet covariates directly into a cached ``CyclopsData``."""

    cache: dict[Any, _CachedFold]
    fitted_steps: list[FittedStep]
    kept_reference: pa.Table
    start_variance: float
    null_variance: float | None


def can_stream_steps_to_cyclops(steps: Sequence[PreprocessingStep]) -> bool:
    """Return whether ``steps`` can be fused into the direct Parquet-to-Cyclops streamer."""
    from prognos.preprocessing import Impute, Normalize, RemoveRareCovariates

    seen_normalize = False
    for step in steps:
        if type(step) is RemoveRareCovariates:
            if seen_normalize:
                return False
            continue
        if type(step) is Normalize and step.method == "max":
            seen_normalize = True
            continue
        if type(step) is Impute:
            continue
        return False
    return True


def _partition_column_bands(col_nnz: NDArray[np.int64], max_band_nnz: int) -> NDArray[np.int64]:
    """Partition ``0..len(col_nnz)`` into contiguous bands of at most ``max_band_nnz`` entries."""
    n_cols = int(col_nnz.size)
    if n_cols == 0:
        return np.array([0], dtype=np.int64)
    total = int(np.sum(col_nnz))
    limit = max(1, int(max_band_nnz), math.ceil(total / _MAX_STREAM_BANDS))
    starts = [0]
    acc = 0
    for j in range(n_cols):
        c = int(col_nnz[j])
        if acc > 0 and acc + c > limit:
            starts.append(j)
            acc = c
        else:
            acc += c
    starts.append(n_cols)
    return np.asarray(starts, dtype=np.int64)


Pass1Stats = tuple[
    "NDArray[np.int64]",
    "NDArray[np.int64]",
    "NDArray[np.float64]",
    "NDArray[np.bool_]",
    "NDArray[np.float64]",
    "NDArray[np.float64] | None",
]


def compute_multifold_parquet_stats(
    parquet_path: str | os.PathLike[str],
    *,
    row_ids: NDArray[np.int64],
    folds: Sequence[NDArray[np.int64]],
    reference: pa.Table,
    outcome: NDArray[np.bool_],
    model: Literal["lr", "cox"],
    penalty: Literal["lasso", "ridge"] = "lasso",
    days_at_risk: NDArray[np.int64] | None = None,
    compute_search_stats: bool = False,
    max_threads: int = 16,
) -> dict[int, Pass1Stats] | None:
    """Compute Pass 1 column statistics for all CV folds and full train in one parallel scan.

    Returns a mapping ``{0: fold_0, ..., n_folds - 1: fold_k, -1: full_train}`` or ``None``
    when the parallel Rust Parquet reader cannot handle the file (caller falls back per fold).
    """
    native = native_module()
    if native is None:
        return None
    n_rows = int(row_ids.size)
    n_cols = int(reference.num_rows)
    if n_rows == 0 or n_cols == 0 or len(outcome) != n_rows or not outcome.any():
        return None
    unique_rows = np.ascontiguousarray(row_ids, dtype=np.int64)
    if np.unique(unique_rows).size != n_rows:
        return None
    n_folds = len(folds)
    fold_of_row = np.full(n_rows, -1, dtype=np.int16)
    for k, held in enumerate(folds):
        fold_of_row[held] = k

    days_arr: NDArray[np.int64] | None = None
    if model == "cox":
        if days_at_risk is None:
            return None
        days_raw = np.asarray(days_at_risk)
        if (
            days_raw.ndim != 1
            or len(days_raw) != n_rows
            or not np.issubdtype(days_raw.dtype, np.integer)
            or bool((days_raw < 1).any())
        ):
            return None
        days_arr = np.ascontiguousarray(days_raw, dtype=np.int64)

    import pyarrow as pa

    cov_ids = np.ascontiguousarray(
        reference.column("covariate_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    bin_col = reference.column("is_binary")
    if bin_col.null_count:
        bin_col = bin_col.fill_null(pa.scalar(False, type=pa.bool_()))
    is_binary = np.ascontiguousarray(bin_col.to_numpy(zero_copy_only=False), dtype=np.bool_)
    zero_col = reference.column("missing_means_zero")
    if zero_col.null_count:
        zero_col = zero_col.fill_null(pa.scalar(True, type=pa.bool_()))
    absence_is_unknown = np.ascontiguousarray(
        ~np.asarray(zero_col.to_numpy(zero_copy_only=False), dtype=np.bool_), dtype=np.bool_
    )

    fold_residuals: list[NDArray[np.float64]] | None = None
    if compute_search_stats and penalty == "lasso":
        fold_residuals = []
        for k in range(n_folds):
            mask = fold_of_row != k
            if not bool(outcome[mask].any()):
                return None
            res_k = np.zeros(n_rows, dtype=np.float64)
            res_k[mask] = _null_model_residual(
                outcome[mask],
                model=model,
                days_at_risk=None if days_arr is None else days_arr[mask],
            )
            fold_residuals.append(res_k)
        fold_residuals.append(
            np.ascontiguousarray(
                _null_model_residual(outcome, model=model, days_at_risk=days_arr),
                dtype=np.float64,
            )
        )

    t0 = time.perf_counter()
    splits = native.parquet_multi_fold_stats(
        os.fspath(parquet_path),
        unique_rows,
        fold_of_row,
        n_folds,
        cov_ids,
        is_binary,
        absence_is_unknown,
        fold_residuals=fold_residuals,
        max_threads=max(1, min(int(max_threads), 16)),
    )
    if splits is None:
        return None
    if _PROFILE_SINK is not None:
        _emit_profile(
            "parquet_multifold_stats",
            model=model,
            n_rows=n_rows,
            n_cols=n_cols,
            n_folds=n_folds,
            wall_s=round(time.perf_counter() - t0, 3),
        )
    out: dict[int, Pass1Stats] = {k: splits[k] for k in range(n_folds)}
    out[-1] = splits[n_folds]
    return out


def preload_cyclops_from_parquet(
    parquet_path: str | os.PathLike[str],
    *,
    row_ids: NDArray[np.int64],
    reference: pa.Table,
    outcome: NDArray[np.bool_],
    model: Literal["lr", "cox"],
    penalty: Literal["lasso", "ridge"] = "lasso",
    days_at_risk: NDArray[np.int64] | None = None,
    steps: Sequence[PreprocessingStep] = (),
    target_band_nnz: int = STREAM_BAND_NNZ,
    batch_rows: int = 2_000_000,
    compute_search_stats: bool = False,
    precomputed_stats: Pass1Stats | None = None,
    max_threads: int = 16,
) -> ParquetPreloadResult | None:
    """Stream sorted Parquet covariates straight into ``CyclopsData`` without a SciPy CSR.

    Pass 1 computes per-column presence, non-zero counts, max-abs scaling factors, indicator
    flags, and optional search statistics in ~O(n_cols) RAM. Pass 2 loads columns into Cyclops
    in bounded CSC bands (in-memory when ``n_bands == 1``, or via compact binary band spills in
    ``TMPDIR`` when ``n_bands > 1``). Returns ``None`` to fall back to the CSR path whenever
    the Parquet file is unsorted, contains nulls/non-finite values, or requires dense imputation.
    """
    if not can_stream_steps_to_cyclops(steps):
        return None
    native = native_module()
    if native is None:
        return None
    n_rows = int(row_ids.size)
    n_cols = int(reference.num_rows)
    if n_rows == 0 or n_cols == 0 or len(outcome) != n_rows or not outcome.any():
        return None
    unique_rows = np.ascontiguousarray(row_ids, dtype=np.int64)
    if np.unique(unique_rows).size != n_rows:
        return None
    days_arr: NDArray[np.int64] | None = None
    if model == "cox":
        if days_at_risk is None:
            return None
        days_raw = np.asarray(days_at_risk)
        if (
            days_raw.ndim != 1
            or len(days_raw) != n_rows
            or not np.issubdtype(days_raw.dtype, np.integer)
            or bool((days_raw < 1).any())
        ):
            return None
        days_arr = np.ascontiguousarray(days_raw, dtype=np.int64)
    try:
        cyclops = _cyclops()
    except MissingDependencyError:
        return None
    if not hasattr(cyclops.CyclopsData, "add_covariates_csc"):
        return None
    if model == "cox" and not callable(getattr(cyclops.CyclopsModel, "predict", None)):
        return None

    import pyarrow as pa
    import pyarrow.parquet as pq

    from prognos._backends.steps import FittedImputation, FittedRemoval, FittedScaling
    from prognos.preprocessing import Impute, Normalize, RemoveRareCovariates

    cov_ids = np.ascontiguousarray(
        reference.column("covariate_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    bin_col = reference.column("is_binary")
    if bin_col.null_count:
        bin_col = bin_col.fill_null(pa.scalar(False, type=pa.bool_()))
    is_binary = np.ascontiguousarray(bin_col.to_numpy(zero_copy_only=False), dtype=np.bool_)
    zero_col = reference.column("missing_means_zero")
    if zero_col.null_count:
        zero_col = zero_col.fill_null(pa.scalar(True, type=pa.bool_()))
    absence_is_unknown = np.ascontiguousarray(
        ~np.asarray(zero_col.to_numpy(zero_copy_only=False), dtype=np.bool_), dtype=np.bool_
    )

    residual: NDArray[np.float64] | None = None
    if compute_search_stats and penalty == "lasso":
        residual = np.ascontiguousarray(
            _null_model_residual(outcome, model=model, days_at_risk=days_arr),
            dtype=np.float64,
        )

    source = Path(parquet_path)
    t_preload0 = time.perf_counter()
    t_p1_arrow = 0.0
    t_p1_rust = 0.0
    prof = _PROFILE_SINK is not None

    # Pass 1: reuse fused multi-fold stats when provided, else run parallel Rust Parquet
    # reader directly (zero PyArrow), falling back to PyArrow iter_batches only if needed.
    finished_stats: Pass1Stats | None = precomputed_stats
    if finished_stats is None:
        t_rs1 = time.perf_counter() if prof else 0.0
        fast_splits = native.parquet_multi_fold_stats(
            os.fspath(source),
            unique_rows,
            np.full(n_rows, -1, dtype=np.int16),
            0,
            cov_ids,
            is_binary,
            absence_is_unknown,
            fold_residuals=None if residual is None else [residual],
            max_threads=max(1, min(int(max_threads), 16)),
        )
        if fast_splits is not None:
            finished_stats = fast_splits[0]
            if prof:
                t_p1_rust = time.perf_counter() - t_rs1

    if finished_stats is None:
        with pq.ParquetFile(source) as pf:
            schema = pf.schema_arrow
            names = set(schema.names)
            if not {"row_id", "covariate_id", "value"} <= names:
                return None
            r_field, c_field, v_field = (
                schema.field("row_id"),
                schema.field("covariate_id"),
                schema.field("value"),
            )
            if (
                not pa.types.is_integer(r_field.type)
                or not pa.types.is_integer(c_field.type)
                or not (pa.types.is_floating(v_field.type) or pa.types.is_integer(v_field.type))
            ):
                return None

            acc = native.ParquetColumnStatsAccumulator(
                unique_rows, cov_ids, is_binary, absence_is_unknown, residual=residual
            )
            p1_iter = pf.iter_batches(
                batch_size=batch_rows, columns=["row_id", "covariate_id", "value"]
            )
            while True:
                ta = time.perf_counter() if prof else 0.0
                try:
                    batch = next(p1_iter)
                except StopIteration:
                    break
                if batch.num_rows == 0:
                    continue
                r_col, c_col, v_col = batch.column(0), batch.column(1), batch.column(2)
                if r_col.null_count or c_col.null_count or v_col.null_count:
                    return None
                r = r_col.to_numpy(zero_copy_only=False)
                if r.dtype not in (np.int32, np.int64):
                    r = r.astype(np.int64, copy=False)
                c = c_col.to_numpy(zero_copy_only=False)
                if c.dtype not in (np.int32, np.int64):
                    c = c.astype(np.int64, copy=False)
                v = v_col.to_numpy(zero_copy_only=False)
                if v.dtype not in (np.float32, np.float64):
                    v = v.astype(np.float64, copy=False)
                if prof:
                    tb = time.perf_counter()
                    t_p1_arrow += tb - ta
                if not acc.update_batch(r, c, v):
                    return None
                if prof:
                    t_p1_rust += time.perf_counter() - tb
            finished_stats = acc.finish()
            del acc
            if finished_stats is None:
                return None

    present_counts, nonzero_counts, max_abs, all_ones, sum_sq, col_grad = finished_stats

    # Synthesize exact FittedStep objects in step order from Pass 1 statistics.
    active_mask = np.ones(n_cols, dtype=np.bool_)
    effective_scale = np.ones(n_cols, dtype=np.float64)
    fitted_steps: list[FittedStep] = []
    for step in steps:
        if type(step) is RemoveRareCovariates:
            rare = active_mask & (present_counts < float(step.min_fraction) * n_rows)
            fitted_steps.append(FittedRemoval(cov_ids[rare].tolist()))
            active_mask &= ~rare
        elif type(step) is Normalize:
            cur_max = max_abs / effective_scale
            used = active_mask & (cur_max > 0.0)
            fitted_steps.append(FittedScaling(cov_ids[used].tolist(), cur_max[used].tolist()))
            effective_scale[used] *= cur_max[used]
        elif type(step) is Impute:
            if bool(np.any(absence_is_unknown[active_mask])):
                return None
            fitted_steps.append(FittedImputation(step.method, (), (), ()))
        else:
            return None

    kept_idx = np.flatnonzero(active_mask)
    if kept_idx.size == 0:
        return None
    kept_cov_ids = np.ascontiguousarray(cov_ids[kept_idx], dtype=np.int64)
    kept_binary = np.ascontiguousarray(is_binary[kept_idx], dtype=np.bool_)
    kept_scale = np.ascontiguousarray(effective_scale[kept_idx], dtype=np.float64)
    kept_nnz = np.ascontiguousarray(nonzero_counts[kept_idx], dtype=np.int64)
    kept_is_ind = np.ascontiguousarray(all_ones[kept_idx] & (kept_scale == 1.0), dtype=np.bool_)
    kept_reference = reference.take(kept_idx)

    total_nnz = int(np.sum(kept_nnz))
    start_variance = 1.0
    null_variance: float | None = None
    if compute_search_stats:
        if total_nnz > 0:
            scaled_sq = float(np.sum(sum_sq[kept_idx] / (kept_scale * kept_scale)))
            if math.isfinite(scaled_sq) and scaled_sq > 0.0:
                start_variance = (3.0 if penalty == "lasso" else 1.0) * n_rows / scaled_sq
        if penalty == "lasso" and col_grad is not None and total_nnz > 0:
            scaled_grad = col_grad[kept_idx] / kept_scale
            max_g2 = float(np.max(scaled_grad * scaled_grad))
            if math.isfinite(max_g2) and max_g2 > 0.0:
                null_variance = 2.0 / max_g2

    band_starts = _partition_column_bands(kept_nnz, target_band_nnz)
    n_bands = int(band_starts.size) - 1

    # Prepare CyclopsData outcomes and Cox row permutation.
    data = cyclops.CyclopsData.create(model)
    outcome_arr = np.ascontiguousarray(outcome)
    inv_order: NDArray[np.int32] | None = None
    if model == "cox":
        assert days_arr is not None
        order = np.lexsort((outcome_arr, -days_arr))
        strata = np.zeros(n_rows, dtype=np.int32)
        if n_rows <= 1 or bool(np.array_equal(order, np.arange(n_rows, dtype=order.dtype))):
            data.set_outcome(outcome_arr, time=days_arr, strata=strata)
        else:
            data.set_outcome(outcome_arr[order], time=days_arr[order], strata=strata)
            inv_order = np.empty(n_rows, dtype=np.int32)
            inv_order[order] = np.arange(n_rows, dtype=np.int32)
    else:
        data.set_outcome(outcome_arr)

    # Pass 2: stream Parquet directly into banded CSC buffers -> CyclopsData.add_covariates_csc.
    t_p2_arrow = 0.0
    t_p2_rust = 0.0
    t_take_band = 0.0
    t_add_csc = 0.0
    with contextlib.ExitStack() as stack:
        spill_dir = (
            stack.enter_context(tempfile.TemporaryDirectory(prefix="prognos_csc_bands_"))
            if n_bands > 1
            else None
        )
        t_rs2 = time.perf_counter() if prof else 0.0
        streamer = native.parquet_stream_csc_bands(
            os.fspath(source),
            unique_rows,
            kept_cov_ids,
            kept_binary,
            kept_scale,
            kept_nnz,
            kept_is_ind,
            band_starts,
            inv_order=inv_order,
            spill_dir=spill_dir,
            max_threads=max(1, min(int(max_threads), 8)),
        )
        if streamer is not None:
            if prof:
                t_p2_rust = time.perf_counter() - t_rs2
        else:
            streamer = native.CscBandStreamer(
                unique_rows,
                kept_cov_ids,
                kept_binary,
                kept_scale,
                kept_nnz,
                kept_is_ind,
                band_starts,
                inv_order=inv_order,
                spill_dir=spill_dir,
            )
            if total_nnz > 0:
                with pq.ParquetFile(source) as pf:
                    p2_iter = pf.iter_batches(
                        batch_size=batch_rows, columns=["row_id", "covariate_id", "value"]
                    )
                    while True:
                        ta = time.perf_counter() if prof else 0.0
                        try:
                            batch = next(p2_iter)
                        except StopIteration:
                            break
                        if batch.num_rows == 0:
                            continue
                        r_col, c_col, v_col = batch.column(0), batch.column(1), batch.column(2)
                        if r_col.null_count or c_col.null_count or v_col.null_count:
                            del streamer
                            return None
                        r = r_col.to_numpy(zero_copy_only=False)
                        if r.dtype not in (np.int32, np.int64):
                            r = r.astype(np.int64, copy=False)
                        c = c_col.to_numpy(zero_copy_only=False)
                        if c.dtype not in (np.int32, np.int64):
                            c = c.astype(np.int64, copy=False)
                        v = v_col.to_numpy(zero_copy_only=False)
                        if v.dtype not in (np.float32, np.float64):
                            v = v.astype(np.float64, copy=False)
                        if prof:
                            tb = time.perf_counter()
                            t_p2_arrow += tb - ta
                        if not streamer.push_batch(r, c, v):
                            del streamer
                            return None
                        if prof:
                            t_p2_rust += time.perf_counter() - tb
            if prof:
                tfp = time.perf_counter()
            if not streamer.finish_push():
                del streamer
                return None
            if prof:
                t_p2_rust += time.perf_counter() - tfp

        for b in range(n_bands):
            c0, c1 = int(band_starts[b]), int(band_starts[b + 1])
            tk0 = time.perf_counter() if prof else 0.0
            ind_indptr, ind_rows, val_indptr, val_rows, val_vals = streamer.take_band(b)
            if prof:
                tk1 = time.perf_counter()
                t_take_band += tk1 - tk0
            band_ind = kept_is_ind[c0:c1]
            # Feed contiguous same-kind runs in original column order so Cyclops CCD
            # sweeps match CSR order bit-for-bit while indicator columns allocate zero
            # value buffers.
            cuts = np.flatnonzero(band_ind[1:] != band_ind[:-1]) + 1
            bounds = [0, *cuts.tolist(), int(band_ind.size)]
            ind_pos = 0
            val_pos = 0
            for idx in range(len(bounds) - 1):
                r0, r1 = bounds[idx], bounds[idx + 1]
                k = r1 - r0
                run_ids = np.arange(c0 + r0 + 1, c0 + r1 + 1, dtype=np.int64)
                if bool(band_ind[r0]):
                    off0 = int(ind_indptr[ind_pos])
                    off1 = int(ind_indptr[ind_pos + k])
                    sub_indptr = np.asarray(
                        ind_indptr[ind_pos : ind_pos + k + 1] - off0,
                        dtype=ind_indptr.dtype,
                    )
                    data.add_covariates_csc(
                        sub_indptr,
                        ind_rows[off0:off1],
                        None,
                        covariate_ids=run_ids,
                    )
                    ind_pos += k
                else:
                    off0 = int(val_indptr[val_pos])
                    off1 = int(val_indptr[val_pos + k])
                    sub_indptr = np.asarray(
                        val_indptr[val_pos : val_pos + k + 1] - off0,
                        dtype=val_indptr.dtype,
                    )
                    data.add_covariates_csc(
                        sub_indptr,
                        val_rows[off0:off1],
                        val_vals[off0:off1],
                        covariate_ids=run_ids,
                        is_indicator=np.zeros(k, dtype=np.bool_),
                    )
                    val_pos += k
            if prof:
                t_add_csc += time.perf_counter() - tk1
            del ind_indptr, ind_rows, val_indptr, val_rows, val_vals
        del streamer

    t_fin0 = time.perf_counter() if prof else 0.0
    if model == "lr":
        data.add_intercept()
    data.finalize()
    if prof:
        t_fin = time.perf_counter() - t_fin0
        _emit_profile(
            "preload_cyclops_from_parquet",
            model=model,
            n_rows=n_rows,
            n_cols=int(kept_idx.size),
            n_bands=n_bands,
            total_nnz=total_nnz,
            wall_s=round(time.perf_counter() - t_preload0, 3),
            pass1_arrow_s=round(t_p1_arrow, 3),
            pass1_rust_s=round(t_p1_rust, 3),
            pass2_arrow_s=round(t_p2_arrow, 3),
            pass2_rust_s=round(t_p2_rust, 3),
            take_band_s=round(t_take_band, 3),
            add_csc_s=round(t_add_csc, 3),
            finalize_s=round(t_fin, 3),
        )

    cache: dict[Any, _CachedFold] = {
        ((n_rows, int(kept_idx.size)), model): _CachedFold(
            data=data,
            covariate_ids=np.asarray(data.covariate_ids, dtype=np.int64),
            fitter=None,
            solutions={},
            refs=(),
            cox_inv_order=inv_order,
        )
    }
    return ParquetPreloadResult(
        cache=cache,
        fitted_steps=fitted_steps,
        kept_reference=kept_reference,
        start_variance=start_variance,
        null_variance=null_variance,
    )


def stream_linear_predictor_from_parquet(
    parquet_path: str | os.PathLike[str],
    *,
    row_ids: NDArray[np.int64],
    data_reference: pa.Table,
    fitted_estimator: object,
    fitted_steps: Sequence[FittedStep],
    batch_rows: int = 2_000_000,
    max_threads: int = 16,
) -> NDArray[np.float64] | None:
    """Compute a linear predictor directly from sorted Parquet without building a SciPy CSR.

    Only evaluates the non-zero active covariates of ``LogisticFitted`` or ``CoxFitted`` in
    a single streaming pass (``O(n_rows)`` RAM). Returns ``None`` to fall back to the CSR
    path when the estimator/preprocessing is unsupported or the Parquet file is unsorted or
    contains nulls/non-finite active values.
    """
    lw_fn = getattr(fitted_estimator, "linear_weights", None)
    lw = lw_fn() if callable(lw_fn) else None
    if lw is None and type(fitted_estimator).__name__ not in ("LogisticFitted", "CoxFitted"):
        return None
    from prognos._backends.steps import FittedImputation, FittedRemoval, FittedScaling

    for step in fitted_steps:
        if type(step) is FittedRemoval or type(step) is FittedScaling:
            continue
        if type(step) is FittedImputation and step._ids.size == 0:
            continue
        return None

    if lw is not None:
        active_ids = np.asarray(lw.covariate_ids, dtype=np.int64)
        active_weights = np.asarray(lw.coefficients, dtype=np.float64)
        intercept = float(lw.intercept or 0.0)
    else:
        raw_ids = getattr(fitted_estimator, "_covariate_ids", None)
        raw_coefs = getattr(fitted_estimator, "_coefficients", None)
        if raw_ids is None or raw_coefs is None:
            return None
        active_ids = np.asarray(raw_ids, dtype=np.int64)
        active_weights = np.asarray(raw_coefs, dtype=np.float64)
        intercept = float(getattr(fitted_estimator, "intercept", 0.0) or 0.0)
    rows_arr = np.asarray(row_ids, dtype=np.int64)
    n_rows = int(rows_arr.size)
    if n_rows == 0 or active_ids.size == 0:
        return np.full(n_rows, intercept, dtype=np.float64)

    for step in fitted_steps:
        if type(step) is FittedRemoval and step._removed.size:
            if bool(np.any(np.isin(active_ids, step._removed))):
                return None

    native = native_module()
    if native is None:
        return None

    import pyarrow as pa
    import pyarrow.parquet as pq

    ref_ids = np.asarray(
        data_reference.column("covariate_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    if ref_ids.size == 0:
        return np.full(n_rows, intercept, dtype=np.float64)
    ref_order = np.argsort(ref_ids, kind="stable")
    ref_ids_sorted = ref_ids[ref_order]
    pos = np.clip(np.searchsorted(ref_ids_sorted, active_ids), 0, ref_ids_sorted.size - 1)
    present = ref_ids_sorted[pos] == active_ids
    if not bool(np.any(present)):
        return np.full(n_rows, intercept, dtype=np.float64)

    kept_ids = np.ascontiguousarray(active_ids[present], dtype=np.int64)
    kept_weights = np.ascontiguousarray(active_weights[present], dtype=np.float64)
    # Ensure active ids are strictly ascending so Parquet monotonicity checks stay exact.
    if kept_ids.size > 1 and not bool(np.all(kept_ids[1:] > kept_ids[:-1])):
        c_ord = np.argsort(kept_ids, kind="stable")
        kept_ids = np.ascontiguousarray(kept_ids[c_ord], dtype=np.int64)
        kept_weights = np.ascontiguousarray(kept_weights[c_ord], dtype=np.float64)
        pos = np.clip(np.searchsorted(ref_ids_sorted, kept_ids), 0, ref_ids_sorted.size - 1)
        ref_pos = ref_order[pos]
    else:
        ref_pos = ref_order[pos[present]]

    bin_col = data_reference.column("is_binary")
    if bin_col.null_count:
        bin_col = bin_col.fill_null(pa.scalar(False, type=pa.bool_()))
    ref_bin = np.asarray(bin_col.to_numpy(zero_copy_only=False), dtype=np.bool_)
    kept_binary = np.ascontiguousarray(ref_bin[ref_pos], dtype=np.bool_)

    kept_scale = np.ones(kept_ids.size, dtype=np.float64)
    for step in fitted_steps:
        if type(step) is FittedScaling and step._ids.size:
            where = np.minimum(np.searchsorted(step._ids, kept_ids), step._ids.size - 1)
            hit = step._ids[where] == kept_ids
            kept_scale[hit] *= step._factors[where[hit]]

    # Deduplicate / sort row_ids when not strictly ascending.
    need_remap = n_rows > 1 and not bool(np.all(rows_arr[1:] > rows_arr[:-1]))
    if need_remap:
        unique_rows, inv_idx = np.unique(rows_arr, return_inverse=True)
        unique_rows = np.ascontiguousarray(unique_rows, dtype=np.int64)
    else:
        unique_rows = np.ascontiguousarray(rows_arr, dtype=np.int64)
        inv_idx = None

    t0 = time.perf_counter()
    source = Path(parquet_path)
    eta = native.parquet_linear_dot(
        os.fspath(source),
        unique_rows,
        kept_ids,
        kept_binary,
        kept_scale,
        kept_weights,
        max_threads=max(1, min(int(max_threads), 16)),
    )
    if eta is None:
        with pq.ParquetFile(source) as pf:
            schema = pf.schema_arrow
            if not {"row_id", "covariate_id", "value"} <= set(schema.names):
                return None
            r_field, c_field, v_field = (
                schema.field("row_id"),
                schema.field("covariate_id"),
                schema.field("value"),
            )
            if (
                not pa.types.is_integer(r_field.type)
                or not pa.types.is_integer(c_field.type)
                or not (pa.types.is_floating(v_field.type) or pa.types.is_integer(v_field.type))
            ):
                return None

            acc = native.ParquetLinearDotAccumulator(
                unique_rows, kept_ids, kept_binary, kept_scale, kept_weights
            )
            for batch in pf.iter_batches(
                batch_size=batch_rows, columns=["row_id", "covariate_id", "value"]
            ):
                if batch.num_rows == 0:
                    continue
                r_col, c_col, v_col = batch.column(0), batch.column(1), batch.column(2)
                if r_col.null_count or c_col.null_count or v_col.null_count:
                    return None
                r = r_col.to_numpy(zero_copy_only=False)
                if r.dtype not in (np.int32, np.int64):
                    r = r.astype(np.int64, copy=False)
                c = c_col.to_numpy(zero_copy_only=False)
                if c.dtype not in (np.int32, np.int64):
                    c = c.astype(np.int64, copy=False)
                v = v_col.to_numpy(zero_copy_only=False)
                if v.dtype not in (np.float32, np.float64):
                    v = v.astype(np.float64, copy=False)
                if not acc.update_batch(r, c, v):
                    return None
            eta = acc.finish()
            if eta is None:
                return None

    out = np.asarray(eta, dtype=np.float64)
    if intercept != 0.0:
        out = out + intercept
    if inv_idx is not None:
        out = np.ascontiguousarray(out[inv_idx], dtype=np.float64)
    if _PROFILE_SINK is not None:
        _emit_profile(
            "stream_linear_predictor",
            n_rows=n_rows,
            n_active=int(kept_ids.size),
            wall_s=round(time.perf_counter() - t0, 3),
        )
    return out


def fit_linear(
    matrix: csr_matrix,
    outcome: NDArray[np.bool_],
    *,
    model: Literal["lr", "cox"] = "lr",
    days_at_risk: NDArray[np.int64] | None = None,
    penalty: Literal["lasso", "ridge"] = "lasso",
    variance: float,
    tolerance: float,
    max_iterations: int,
    threads: int = 1,
    start: LinearFit | None = None,
    convergence: Literal["gap", "gradient"] = "gap",
    is_indicator: NDArray[np.bool_] | None = None,
) -> LinearFit:
    """Fit one regularised regression at a fixed prior variance.

    Args:
        matrix: One row per cohort entry, one column per covariate.
        outcome: True where the outcome occurred.
        model: ``"lr"`` for logistic regression, ``"cox"`` for Cox regression.
        days_at_risk: Follow-up time, for ``"cox"``.
        penalty: ``"lasso"`` or ``"ridge"``.
        variance: The prior variance. The intercept is not penalised.
        tolerance: Convergence tolerance on the duality gap (or gradient when
            ``convergence="gradient"``).
        max_iterations: Upper limit on iterations.
        threads: Threads Cyclops may use.
        start: A previous fit on the same columns to start from. It saves iterations
            in a search. With correlated covariates it can end at slightly different
            coefficients with the same likelihood, so a final model is fitted without
            it.
        convergence: Cyclops convergence criterion: ``"gap"`` (default, enabling
            Cyclops 4's ``algorithm="auto"`` Newton/CCD hybrid while honouring
            ``tolerance``) or ``"gradient"`` (Cyclops 3.7 CCD parity).
        is_indicator: Optional 1-D boolean mask of columns whose stored entries are
            guaranteed to be only ``1`` (with no explicit zeros).

    Returns:
        The fit.

    Raises:
        MissingDependencyError: If Cyclops is not installed.
        DataError: If the input has values Cyclops cannot use, or the fit did not
            converge.
    """
    cyclops = _cyclops()
    n_rows, n_columns = matrix.shape
    if not np.isfinite(variance) or variance <= 0:
        raise DataError(
            message(
                "The prior variance is not a positive number.",
                "Cyclops accepts such a value silently and returns a meaningless fit.",
                "Give a variance above zero.",
                variance,
            )
        )
    if len(outcome) != n_rows:
        raise DataError(
            message(
                "The outcome and the covariates have different numbers of rows.",
                "Each row of the matrix needs one outcome.",
                "Pass the outcome of the same rows as the matrix.",
                (len(outcome), n_rows),
            )
        )

    cache: dict[Any, _CachedFold] | None = getattr(_CYCLOPS_CACHE, "entries", None)
    single_fold = bool(getattr(_CYCLOPS_CACHE, "single_fold", False))
    days_raw: NDArray[Any] | None = (
        np.asarray(days_at_risk) if model == "cox" and days_at_risk is not None else None
    )
    entry: _CachedFold | None = None
    cache_key: _FoldKey | None = None
    if cache is not None:
        cache_key = (
            (matrix.shape, model)
            if single_fold
            else (
                matrix.shape,
                _array_identity(matrix.data),
                _array_identity(matrix.indices),
                _array_identity(matrix.indptr),
                _array_identity(outcome),
                _array_identity(days_raw) if days_raw is not None else None,
                model,
            )
        )
        entry = cache.get(cache_key)

    effective_all_ones = False
    effective_indicator = is_indicator
    if entry is None or matrix.data.flags.writeable:
        all_finite, detected_all_ones, detected_indicator = _scan_csr_for_cyclops(
            matrix, n_columns, is_indicator
        )
        if not all_finite:
            raise DataError(
                message(
                    "A covariate value is missing or infinite.",
                    "Cyclops accepts such values silently and returns a meaningless fit.",
                    "Impute or remove the covariate before fitting.",
                    "a non-finite value in the covariate matrix",
                )
            )
        effective_indicator = is_indicator if is_indicator is not None else detected_indicator
        effective_all_ones = is_indicator is None and detected_all_ones

    if not outcome.any():
        raise DataError(
            message(
                "No row has the outcome.",
                "A model cannot be fitted without outcomes.",
                "Check the outcome cohort and the time-at-risk, or use more data.",
                f"{n_rows} rows, 0 outcomes",
            )
        )
    days: NDArray[np.integer[Any]] | None = None
    if model == "cox":
        if days_raw is None:
            raise DataError(
                message(
                    "A Cox model needs days at risk for each row.",
                    "days_at_risk was not given.",
                    "Pass one positive whole number of days at risk per row.",
                    None,
                )
            )
        days = days_raw
        if days.ndim != 1 or len(days) != n_rows:
            raise DataError(
                message(
                    "The days at risk and the covariates have different numbers of rows.",
                    "Each row of the matrix needs its days at risk.",
                    "Pass one day count per row.",
                    (days.shape, n_rows),
                )
            )
        if not np.issubdtype(days.dtype, np.integer) or bool((days < 1).any()):
            raise DataError(
                message(
                    "Days at risk must be whole numbers of days from 1.",
                    "Found non-integer or non-positive values in days_at_risk.",
                    "Pass positive integers of days at risk.",
                    "invalid days_at_risk",
                )
            )
        if n_columns == 0:
            from prognos._backends.survival import partial_log_likelihood

            return LinearFit(
                intercept=None,
                coefficients=np.zeros(0, dtype=np.float64),
                log_likelihood=partial_log_likelihood(
                    np.zeros(n_rows, dtype=np.float64), outcome, days.astype(np.int64)
                ),
                iterations=0,
            )

    # Covariate id 0 is Cyclops' intercept, so columns are numbered from 1.
    ids = list(range(1, n_columns + 1))
    logistic = model == "lr"
    cox_inv_order: NDArray[np.int32] | None = None
    try:
        prior = cyclops.Prior(_PRIOR[penalty], float(variance), exclude=[0] if logistic else None)
        control = cyclops.Control(
            tolerance=tolerance,
            max_iterations=max_iterations,
            threads=threads,
            convergence=convergence,
        )
        if cache is not None and cache_key is not None:
            if entry is None:
                data, cox_inv_order = _load_with_inv_order(
                    cyclops,
                    matrix,
                    outcome,
                    model=model,
                    days_at_risk=days_at_risk,
                    non_zeros=CHUNK_NON_ZEROS,
                    is_indicator=effective_indicator,
                    all_ones=effective_all_ones,
                )
                entry = _CachedFold(
                    data=data,
                    covariate_ids=np.asarray(data.covariate_ids, dtype=np.int64),
                    fitter=None,
                    solutions={},
                    refs=()
                    if single_fold
                    else (
                        _buffer_owner(matrix.data),
                        _buffer_owner(matrix.indices),
                        _buffer_owner(matrix.indptr),
                        _buffer_owner(outcome),
                        None if days is None else _buffer_owner(days),
                    ),
                    cox_inv_order=cox_inv_order,
                )
                cache[cache_key] = entry
            else:
                cox_inv_order = entry.cox_inv_order
            start_beta = _cached_start_beta(
                entry,
                penalty=penalty,
                variance=float(variance),
                logistic=logistic,
                start=start,
            )
            if entry.fitter is None:
                cyclops_model = cyclops.CyclopsModel(entry.data, prior=prior, control=control)
                entry.fitter = cyclops_model
                if start_beta is not None:
                    cyclops_model.set_start_values(start_beta)
            else:
                cyclops_model = entry.fitter
                cyclops_model.set_prior(prior)
                cyclops_model.set_control(control)
                cyclops_model.set_start_values(
                    start_beta
                    if start_beta is not None
                    else np.zeros(entry.covariate_ids.size, dtype=np.float64)
                )
        else:
            data, cox_inv_order = _load_with_inv_order(
                cyclops,
                matrix,
                outcome,
                model=model,
                days_at_risk=days_at_risk,
                non_zeros=CHUNK_NON_ZEROS,
                is_indicator=effective_indicator,
                all_ones=effective_all_ones,
            )
            cyclops_model = cyclops.CyclopsModel(data, prior=prior, control=control)
            if start is not None:
                beta = start.coefficients
                if logistic:
                    beta = np.concatenate([[start.intercept or 0.0], beta])
                cyclops_model.set_start_values(beta)
        t_fit0 = time.perf_counter() if _PROFILE_SINK is not None else 0.0
        result = cyclops_model.fit()
        if _PROFILE_SINK is not None:
            _emit_profile(
                "cyclops_fit",
                model=model,
                n_rows=n_rows,
                n_cols=n_columns,
                threads=threads,
                variance=float(variance),
                iterations=int(result.iterations),
                wall_s=round(time.perf_counter() - t_fit0, 3),
            )
    except cyclops.CyclopsError as error:
        if entry is not None:
            entry.fitter = None
        raise DataError(
            message(
                "Cyclops could not fit the model.",
                f"It reported: {error}.",
                "Check the covariates for constant or duplicated columns, or raise the variance.",
                f"variance={variance}",
            )
        ) from error
    by_id = dict(zip(result.covariate_ids.tolist(), result.coefficients.tolist(), strict=True))
    flag = str(result.return_flag)
    # With the gradient criterion Cyclops reports POOR_BLR_STEP when the answer is the
    # model in which every penalised coefficient is zero (a strong penalty on a small
    # sample). The coefficients it returns are that model's, the same as with its
    # default criterion, which reports SUCCESS; so this is a converged fit.
    only_intercept = flag.endswith("POOR_BLR_STEP") and not any(
        value != 0.0 for covariate, value in by_id.items() if covariate != 0
    )
    if not flag.endswith("SUCCESS") and not only_intercept:
        if entry is not None:
            entry.fitter = None
        raise DataError(
            message(
                "The regression did not converge.",
                f"Cyclops stopped with the flag {result.return_flag} after "
                f"{result.iterations} iterations.",
                "Raise max_iterations or loosen the tolerance. If the flag is "
                "POOR_BLR_STEP, the solver gave up at this variance: try another one.",
                f"variance={variance}, max_iterations={max_iterations}",
            )
        )

    if entry is not None:
        fitted_beta = np.array(
            [by_id.get(int(cid), 0.0) for cid in entry.covariate_ids], dtype=np.float64
        )
        entry.solutions.setdefault(penalty, []).append((math.log(float(variance)), fitted_beta))
    linear_pred: NDArray[np.float64] | None = None
    if not logistic:
        predict_fn = getattr(cyclops_model, "predict", None)
        if callable(predict_fn):
            pred_raw = np.asarray(predict_fn(), dtype=np.float64)
            if pred_raw.shape == (n_rows,) and bool(np.all(np.isfinite(pred_raw))):
                linear_pred = (
                    pred_raw
                    if cox_inv_order is None
                    else np.ascontiguousarray(pred_raw[cox_inv_order])
                )
    coefficients = np.array([by_id.get(i, 0.0) for i in ids], dtype=np.float64)
    return LinearFit(
        intercept=float(by_id[0]) if logistic else None,
        coefficients=coefficients,
        log_likelihood=float(result.log_likelihood),
        iterations=int(result.iterations),
        linear_predictor=linear_pred,
    )


def _cached_start_beta(
    entry: _CachedFold,
    *,
    penalty: str,
    variance: float,
    logistic: bool,
    start: LinearFit | None,
) -> NDArray[np.float64] | None:
    """Return initial coefficients for a cached fold from explicit ``start`` or nearest variance."""
    if start is not None:
        by_id = {i: float(v) for i, v in enumerate(start.coefficients, 1)}
        if logistic:
            by_id[0] = float(start.intercept or 0.0)
        return np.array([by_id.get(int(cid), 0.0) for cid in entry.covariate_ids], dtype=np.float64)
    history = entry.solutions.get(penalty)
    if not history:
        return None
    target = math.log(variance)
    _, best_beta = min(history, key=lambda item: abs(item[0] - target))
    return best_beta


class LogisticFitted(FittedEstimator):
    """A fitted logistic regression: an intercept and one coefficient per covariate."""

    def __init__(
        self,
        *,
        intercept: float,
        covariate_ids: NDArray[np.int64],
        coefficients: NDArray[np.float64],
    ) -> None:
        keep = coefficients != 0
        order = np.argsort(covariate_ids[keep], kind="stable")
        self._intercept = float(intercept)
        self._covariate_ids = covariate_ids[keep][order].astype(np.int64)
        self._coefficients = coefficients[keep][order].astype(np.float64)
        self._covariate_ids.flags.writeable = False
        self._coefficients.flags.writeable = False

    @property
    def intercept(self) -> float:
        """The intercept, on the logit scale."""
        return self._intercept

    def linear_predictor(self, features: Features) -> NDArray[np.float64]:
        """Return the intercept plus the weighted sum of covariates, for each row."""
        ids = np.asarray(features.reference.column("covariate_id").to_numpy(), dtype=np.int64)
        weights = np.zeros(len(ids), dtype=np.float64)
        if len(self._covariate_ids):
            order = np.argsort(ids, kind="stable")
            position = np.searchsorted(ids[order], self._covariate_ids)
            found = position < len(ids)
            found[found] = ids[order][position[found]] == self._covariate_ids[found]
            if not found.all():
                raise DataError(
                    message(
                        "The features lack covariates that the model uses.",
                        "The model's preprocessing should have produced them, so the features "
                        "were not made by this model's preprocessing.",
                        "Predict with prognos.predict, which replays the model's preprocessing.",
                        self._covariate_ids[~found][:5].tolist(),
                    )
                )
            weights[order[position]] = self._coefficients
        linear: NDArray[np.float64] = self._intercept + features.to_csr() @ weights
        return linear

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        """Return the probability of the outcome in the time-at-risk for each row."""
        linear = self.linear_predictor(features)
        risk: NDArray[np.float64] = 1.0 / (1.0 + np.exp(-linear))
        return risk

    def importance(self) -> Mapping[int, float]:
        """Return the non-zero coefficients by ``covariate_id``."""
        return dict(zip(self._covariate_ids.tolist(), self._coefficients.tolist(), strict=True))

    def linear_weights(self) -> LinearWeights:
        """Return the intercept and active coefficients for zero-copy fast scoring."""
        return LinearWeights(
            intercept=self._intercept,
            covariate_ids=self._covariate_ids,
            coefficients=self._coefficients,
        )

    def save(self, directory: str | os.PathLike[str]) -> None:
        """Write the intercept and the non-zero coefficients as JSON and Parquet."""
        import pyarrow as pa

        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        (target / "estimator.json").write_text(
            json.dumps({"format": _FORMAT, "intercept": self._intercept}, indent=2)
        )
        table = pa.table(
            {
                "covariate_id": pa.array(self._covariate_ids, type=pa.int64()),
                "coefficient": pa.array(self._coefficients, type=pa.float64()),
            }
        )
        write_parquet(table, target / "coefficients.parquet")


def fit_logistic(estimator: LogisticRegression, training: TrainingData) -> LogisticFitted:
    """Fit a logistic regression specification on training rows.

    Args:
        estimator: The specification. Its ``variance`` is a single value by now.
        training: The rows to fit on.

    Returns:
        The fitted state.

    Raises:
        DataError: If the variance is still a search, or the fit fails.
    """
    variance = estimator.variance
    if not isinstance(variance, int | float):
        raise DataError(
            message(
                "The prior variance is still a search.",
                "An estimator is fitted with single values; searches are resolved by "
                "prognos.fit before it calls the estimator.",
                "Call prognos.fit, or give a single variance.",
                variance,
            )
        )
    penalty = estimator.penalty
    if penalty not in ("lasso", "ridge"):
        raise DataError(
            message(
                "The penalty is still a search.",
                "An estimator is fitted with single values; searches are resolved by "
                "prognos.fit before it calls the estimator.",
                "Call prognos.fit, or give a single penalty ('lasso' or 'ridge').",
                penalty,
            )
        )
    features = training.features
    fitted = fit_linear(
        features.to_csr(),
        training.outcome,
        penalty=penalty,
        variance=float(variance),
        tolerance=estimator.tolerance,
        max_iterations=estimator.max_iterations,
        threads=training.threads,
    )
    ids = np.asarray(features.reference.column("covariate_id").to_numpy(), dtype=np.int64)
    return LogisticFitted(
        intercept=fitted.intercept or 0.0, covariate_ids=ids, coefficients=fitted.coefficients
    )


def fit_cox(estimator: CoxRegression, training: TrainingData) -> CoxFitted:
    """Fit a Cox regression specification on training rows.

    Cyclops fits the coefficients by maximising the penalised partial likelihood, with
    tied days handled the Breslow way. The cumulative baseline hazard is then the
    Breslow estimate on the same rows (`prognos._backends.survival.breslow`).

    Args:
        estimator: The specification. Its ``variance`` is a single value by now.
        training: The rows to fit on, with their days at risk.

    Returns:
        The fitted state.

    Raises:
        DataError: If the variance is still a search, or the fit fails.
    """
    from prognos._backends.survival import CoxFitted, breslow

    variance = estimator.variance
    if not isinstance(variance, int | float):
        raise DataError(
            message(
                "The prior variance is still a search.",
                "An estimator is fitted with single values; searches are resolved by "
                "prognos.fit before it calls the estimator.",
                "Call prognos.fit, or give a single variance.",
                variance,
            )
        )
    penalty = estimator.penalty
    if penalty not in ("lasso", "ridge"):
        raise DataError(
            message(
                "The penalty is still a search.",
                "An estimator is fitted with single values; searches are resolved by "
                "prognos.fit before it calls the estimator.",
                "Call prognos.fit, or give a single penalty ('lasso' or 'ridge').",
                penalty,
            )
        )
    features = training.features
    matrix = features.to_csr()
    days = np.asarray(training.days_at_risk, dtype=np.int64)
    fitted = fit_linear(
        matrix,
        training.outcome,
        model="cox",
        days_at_risk=days,
        penalty=penalty,
        variance=float(variance),
        tolerance=estimator.tolerance,
        max_iterations=estimator.max_iterations,
        # Cyclops PR #129 fixes Cox multi-threaded scaling and CSR contention.
        threads=training.threads,
    )
    if fitted.linear_predictor is not None:
        linear = fitted.linear_predictor
    else:
        if matrix.nnz == 0 and bool(np.any(fitted.coefficients != 0.0)):
            raise DataError(
                message(
                    "Cyclops did not return finite linear predictors for the Cox baseline.",
                    "A preloaded Cox fit has no in-memory CSR fallback when Cyclops predictions "
                    "are non-finite.",
                    "Check for extreme covariate values or try a smaller prior variance.",
                    float(variance),
                )
            )
        linear = np.asarray(matrix @ fitted.coefficients, dtype=np.float64)
    ids = np.asarray(features.reference.column("covariate_id").to_numpy(), dtype=np.int64)
    return CoxFitted(
        covariate_ids=ids,
        coefficients=fitted.coefficients,
        baseline=breslow(days, training.outcome, linear),
    )


def load_logistic(directory: str | os.PathLike[str]) -> LogisticFitted:
    """Read a logistic regression written by `LogisticFitted.save`.

    Raises:
        DataError: If the directory does not hold a saved logistic regression.
    """
    import pyarrow as pa

    source = Path(directory)
    try:
        header = json.loads((source / "estimator.json").read_text())
    except (OSError, ValueError) as error:
        raise DataError(
            message(
                "The directory does not hold a saved logistic regression.",
                f"Reading it failed: {error}.",
                "Pass the estimator directory of a model written by Model.save.",
                str(source),
            )
        ) from error
    check_format(header, kind="logistic", version=_FORMAT_VERSION, path=source, field="format")
    try:
        table = read_parquet(source / "coefficients.parquet")
        intercept = float(header["intercept"])
        if not np.isfinite(intercept):
            raise ValueError("intercept must be finite")
        id_col = table.column("covariate_id")
        coef_col = table.column("coefficient")
        if id_col.null_count or coef_col.null_count:
            raise ValueError("coefficients table contains missing values")
        if not pa.types.is_integer(id_col.type):
            raise TypeError("covariate_id column must contain integers")
        if not (pa.types.is_floating(coef_col.type) or pa.types.is_integer(coef_col.type)):
            raise TypeError("coefficient column must contain numbers")
        covariate_ids = np.asarray(id_col.to_numpy(), dtype=np.int64)
        coefficients = np.asarray(coef_col.to_numpy(), dtype=np.float64)
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("coefficients must be finite")
        return LogisticFitted(
            intercept=intercept,
            covariate_ids=covariate_ids,
            coefficients=coefficients,
        )
    except (OSError, KeyError, TypeError, ValueError, DataError, pa.ArrowInvalid) as error:
        raise DataError(
            message(
                "The directory does not hold a saved logistic regression.",
                f"Reading it failed: {error}.",
                "Pass the estimator directory of a model written by Model.save.",
                str(source),
            )
        ) from error
