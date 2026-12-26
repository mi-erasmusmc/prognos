"""Gradient-boosted trees through the optional XGBoost backend."""

from __future__ import annotations

import contextlib
import ctypes
import json
import logging
import math
import os
import re
import sys
import threading
import warnings
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from prognos._backends.steps import _absence_is_unknown
from prognos._engine.native import canonical_csr, native_module
from prognos._engine.parquet import read_parquet, write_parquet
from prognos._errors import (
    DataError,
    MissingDependencyError,
    SpecError,
    check_format,
    is_int,
    message,
)
from prognos._tuning import Search
from prognos.extend import Features, FittedEstimator, TrainingData

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from scipy.sparse import csr_array

    from prognos.models import XGBoost

__all__ = [
    "BoostingFitted",
    "_covariate_ids",
    "_load_tree_header",
    "_prepare_csr_filled",
    "_save_tree_covariates",
    "_validate_tree_predict",
    "_validate_tree_training",
    "boosting_fold_cache",
    "fit_boosting",
    "load_boosting",
]

_FORMAT_VERSION = (1, 0)
_FORMAT = "prognos.xgboost/{}.{}".format(*_FORMAT_VERSION)
_FEATURE_NAME = re.compile(r"^f(\d+)$")
_MAX_DENSE_ZERO_COLUMNS = 50_000
_MAX_DENSE_ZERO_ELEMENTS = 50_000_000
_XGB_WIDE_COL_THRESHOLD = 5_000
_XGB_DEFAULT_MAX_WIDE_THREADS = 12
_ELLPACK_AUTO_VRAM_RATIO = 0.65
_ELLPACK_CUDA_VRAM_RATIO = 0.85
_BOOSTING_CACHE = threading.local()
_OMP_THROTTLE_LOCK = threading.Lock()
_OMP_THROTTLE_WARNED = False
_LGB_OMP_THROTTLE_WARNED = False
_OTHER_OMP_THROTTLE_WARNED: set[str] = set()
logger = logging.getLogger("prognos")


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


def _effective_xgb_threads(requested: int, n_cols: int, *, device: str = "cpu") -> int:
    """Cap CPU threads on wide sparse matrices to avoid thread-local histogram L3 thrashing.

    Override via ``PROGNOS_XGB_MAX_WIDE_THREADS`` (set ``0`` to disable capping for
    benchmarking, or a positive integer to customize the cap).
    """
    n_req = max(1, int(requested))
    if device != "cpu" or n_cols < _XGB_WIDE_COL_THRESHOLD:
        return n_req
    raw = os.environ.get("PROGNOS_XGB_MAX_WIDE_THREADS")
    cap = _XGB_DEFAULT_MAX_WIDE_THREADS
    if raw is not None and raw.strip():
        try:
            cap = int(raw.strip())
        except ValueError:
            cap = _XGB_DEFAULT_MAX_WIDE_THREADS
    if cap <= 0:
        return n_req
    return min(n_req, cap)


def _xgb_has_cuda_support(xgb: Any) -> bool:
    """Return whether the installed XGBoost library was compiled with CUDA support."""
    build_info = getattr(xgb, "build_info", None)
    if not callable(build_info):
        return False
    try:
        info = build_info()
    except Exception:
        return False
    return bool(isinstance(info, Mapping) and info.get("USE_CUDA"))


def _cuda_free_vram_bytes(gpu_index: int) -> int | None:
    """Return free CUDA VRAM in bytes for logical ``gpu_index``, or ``None`` if unavailable."""
    if gpu_index < 0:
        return None
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    vis_tokens: list[str] | None = None
    if vis is not None:
        stripped = vis.strip()
        if not stripped or stripped in ("-1", "NoDevFiles"):
            return None
        vis_tokens = [tok.strip() for tok in stripped.split(",") if tok.strip()]
        if gpu_index >= len(vis_tokens):
            return None

    # 1. NVML queries free VRAM without creating a CUDA context on the GPU.
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
        if int(nvml.nvmlInit_v2()) == 0:
            try:
                handle = ctypes.c_void_p()
                ret = -1
                if vis_tokens is None:
                    ret = int(
                        nvml.nvmlDeviceGetHandleByIndex_v2(
                            ctypes.c_uint(gpu_index), ctypes.byref(handle)
                        )
                    )
                else:
                    token = vis_tokens[gpu_index]
                    if token.isascii() and token.isdigit():
                        ret = int(
                            nvml.nvmlDeviceGetHandleByIndex_v2(
                                ctypes.c_uint(int(token)), ctypes.byref(handle)
                            )
                        )
                    elif token.startswith("GPU-"):
                        ret = int(
                            nvml.nvmlDeviceGetHandleByUUID(
                                ctypes.c_char_p(token.encode("utf-8")),
                                ctypes.byref(handle),
                            )
                        )
                if ret == 0:
                    mem = _NvmlMemory()
                    if int(nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem))) == 0:
                        return int(mem.free)
            finally:
                nvml.nvmlShutdown()
    except (OSError, AttributeError, ValueError):
        pass

    # 2. Fallback to already-imported PyTorch (avoids a cold torch import).
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is not None and callable(getattr(cuda_mod, "is_available", None)):
            try:
                if cuda_mod.is_available() and gpu_index < int(cuda_mod.device_count()):
                    free_b, _ = cuda_mod.mem_get_info(gpu_index)
                    return int(free_b)
            except Exception:
                pass

    # 3. Fallback to libcudart runtime API.
    for lib_name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0"):
        try:
            cudart = ctypes.CDLL(lib_name)
        except OSError:
            continue
        try:
            if int(cudart.cudaSetDevice(ctypes.c_int(gpu_index))) != 0:
                return None
            free_c = ctypes.c_size_t(0)
            total_c = ctypes.c_size_t(0)
            if int(cudart.cudaMemGetInfo(ctypes.byref(free_c), ctypes.byref(total_c))) == 0:
                return int(free_c.value)
        except (AttributeError, ValueError):
            continue
    return None


def _estimate_ellpack_bytes(
    *,
    n_rows: int,
    max_row_nnz: int,
    n_cols: int,
    n_cont_cols: int,
    max_bin: int,
) -> int:
    """Estimate XGBoost GPU ``EllpackPage`` bit-packed buffer size in bytes."""
    if n_rows <= 0 or max_row_nnz <= 0 or n_cols <= 0:
        return 0
    n_cont = min(max(0, int(n_cont_cols)), int(n_cols))
    n_bin = int(n_cols) - n_cont
    est_total_bins = max(2, n_bin + int(max_bin) * n_cont)
    bits_per_entry = max(1, math.ceil(math.log2(est_total_bins + 1)))
    return (int(n_rows) * int(max_row_nnz) * bits_per_entry + 7) // 8


def _feature_ellpack_stats(features: Features) -> tuple[int, int]:
    """Return ``(max_row_nnz_upper, n_cont_cols)`` for ELLPACK VRAM estimation."""
    mat = features.to_csr()
    fill_mask, _ = _xgboost_fill_masks(features)
    n_fill = int(np.count_nonzero(fill_mask))
    max_raw_nnz = int(np.max(np.diff(mat.indptr))) if mat.shape[0] > 0 else 0
    n_cont_cols = int(np.count_nonzero(~_is_binary_columns(features)))
    return max_raw_nnz + n_fill, n_cont_cols


def _resolve_xgb_device(
    xgb: Any,
    requested: str,
    *,
    n_rows: int,
    max_row_nnz: int,
    n_cols: int,
    n_cont_cols: int,
    max_bin: int,
) -> str:
    """Resolve ``device`` to ``'cpu'`` or ``'cuda:<idx>'`` with an ELLPACK VRAM safety guard."""
    if requested == "cpu":
        return "cpu"
    gpu_index = 0 if requested in ("auto", "cuda") else int(requested.split(":", 1)[1])
    target = f"cuda:{gpu_index}"

    def _fallback(reason: str) -> str:
        if requested == "auto":
            logger.info("XGBoost device='auto' falling back to CPU: %s", reason)
        else:
            warnings.warn(
                f"XGBoost device={requested!r} falling back to CPU: {reason}",
                UserWarning,
                stacklevel=3,
            )
        return "cpu"

    if not _xgb_has_cuda_support(xgb):
        return _fallback("installed xgboost build does not include CUDA support")
    free_vram = _cuda_free_vram_bytes(gpu_index)
    if free_vram is None:
        return _fallback(f"CUDA device {target} is not available")
    est_bytes = _estimate_ellpack_bytes(
        n_rows=n_rows,
        max_row_nnz=max_row_nnz,
        n_cols=n_cols,
        n_cont_cols=n_cont_cols,
        max_bin=max_bin,
    )
    ratio = _ELLPACK_AUTO_VRAM_RATIO if requested == "auto" else _ELLPACK_CUDA_VRAM_RATIO
    budget_bytes = int(free_vram * ratio)
    if est_bytes > budget_bytes:
        est_gib = est_bytes / (1024.0**3)
        free_gib = free_vram / (1024.0**3)
        return _fallback(
            f"estimated EllpackPage size ({est_gib:.2f} GiB for {n_rows:,} rows x "
            f"max_row_nnz={max_row_nnz:,}) exceeds {int(ratio * 100)}% of free VRAM "
            f"({free_gib:.2f} GiB on {target})"
        )
    return target


def _xgboost_requests_gpu(estimator: object) -> bool:
    """Return whether an XGBoost estimator is expected to train on CUDA (disables fold threads)."""
    device = getattr(estimator, "device", "cpu")
    if not isinstance(device, str) or device == "cpu":
        return False
    if device != "auto":
        return True
    try:
        xgb = _xgboost()
    except MissingDependencyError:
        return False
    return _xgb_has_cuda_support(xgb) and _cuda_free_vram_bytes(0) is not None


def _parse_omp_limit(var_name: str) -> tuple[str, int] | None:
    """Return ``(raw_value, positive_limit)`` parsed from the first comma-separated entry."""
    raw = os.environ.get(var_name)
    if not raw:
        return None
    try:
        limit = int(raw.split(",")[0].strip())
    except ValueError:
        return None
    if limit <= 0:
        return None
    return raw, limit


def _warn_if_omp_throttled(
    nthread: int,
    *,
    check_omp_num_threads: bool = True,
    backend: str = "XGBoost",
) -> None:
    """Warn once per backend if OpenMP env vars restrict threads below ``nthread``."""
    global _LGB_OMP_THROTTLE_WARNED, _OMP_THROTTLE_WARNED
    if nthread <= 1:
        return
    var_names = (
        ("OMP_THREAD_LIMIT", "OMP_NUM_THREADS") if check_omp_num_threads else ("OMP_THREAD_LIMIT",)
    )
    candidates: list[tuple[str, str, int]] = []
    for var_name in var_names:
        parsed = _parse_omp_limit(var_name)
        if parsed is not None:
            raw, limit = parsed
            candidates.append((var_name, raw, limit))
    if not candidates:
        return
    var_name, raw, omp = min(candidates, key=lambda item: item[2])
    if omp >= nthread:
        return
    with _OMP_THROTTLE_LOCK:
        if backend == "XGBoost":
            if _OMP_THROTTLE_WARNED:
                return
            _OMP_THROTTLE_WARNED = True
        elif backend == "LightGBM":
            if _LGB_OMP_THROTTLE_WARNED:
                return
            _LGB_OMP_THROTTLE_WARNED = True
        else:
            if backend in _OTHER_OMP_THROTTLE_WARNED:
                return
            _OTHER_OMP_THROTTLE_WARNED.add(backend)
    logger.warning(
        "%s=%s is set in the environment and restricts %s OpenMP training to %d "
        "thread(s) despite threads=%d. Unset %s (keep OPENBLAS_NUM_THREADS=1 / "
        "MKL_NUM_THREADS=1 if limiting BLAS) for multi-threaded %s.",
        var_name,
        raw,
        backend,
        omp,
        nthread,
        var_name,
        backend,
    )


@contextlib.contextmanager
def boosting_fold_cache(
    entries: dict[Any, Any] | None = None,
    prepared: dict[Any, Any] | None = None,
    *,
    max_entries: int = 8,
) -> Generator[None, None, None]:
    """Cache prepared CSRs, ``QuantileDMatrix``, and validation ``DMatrix`` objects in a fold."""
    previous = getattr(_BOOSTING_CACHE, "entries", None)
    previous_prepared = getattr(_BOOSTING_CACHE, "prepared", None)
    previous_max = getattr(_BOOSTING_CACHE, "max_entries", 8)
    owned_entries = entries is None
    owned_prepared = prepared is None
    cache: dict[Any, Any] = {} if entries is None else entries
    prep: dict[Any, Any] = {} if prepared is None else prepared
    _BOOSTING_CACHE.entries = cache
    _BOOSTING_CACHE.prepared = prep
    _BOOSTING_CACHE.max_entries = max(1, int(max_entries))
    try:
        yield
    finally:
        if owned_entries:
            cache.clear()
        if owned_prepared:
            prep.clear()
        _BOOSTING_CACHE.entries = previous
        _BOOSTING_CACHE.prepared = previous_prepared
        _BOOSTING_CACHE.max_entries = previous_max


def _prepare_csr_cached(features: Features) -> csr_array:
    """Return ``_prepare_csr(features)``, cached per thread during one CV fold."""
    prepared_cache: dict[tuple[int, int, int], tuple[csr_array, Features]] | None = getattr(
        _BOOSTING_CACHE, "prepared", None
    )
    if prepared_cache is None:
        return _prepare_csr(features)
    key = (id(features), features.n_rows, features.shape[1])
    cached = prepared_cache.get(key)
    if cached is not None and cached[1] is features:
        return cached[0]
    matrix = _prepare_csr(features)
    prepared_cache[key] = (matrix, features)
    return matrix


def _xgboost() -> Any:
    try:
        import xgboost as xgb
    except ImportError as error:
        raise MissingDependencyError(
            message(
                "The XGBoost package is not installed.",
                "XGBoost is fitted by the xgboost library.",
                'Install it with: pip install "prognos[xgboost]".',
                "import xgboost",
            )
        ) from error
    return xgb


def _covariate_ids(features: Features) -> NDArray[np.int64]:
    return np.asarray(
        features.reference.column("covariate_id").to_numpy(zero_copy_only=False),
        dtype=np.int64,
    )


def _is_binary_columns(features: Features) -> NDArray[np.bool_]:
    """Return, per column, whether the covariate is binary (values in {0, 1})."""
    reference = features.reference
    if "is_binary" not in reference.column_names:
        return np.ones(features.shape[1], dtype=np.bool_)
    return np.array(
        [bool(flag) for flag in reference.column("is_binary").to_pylist()],
        dtype=np.bool_,
    )


def _prepare_csr_filled(
    features: Features,
    *,
    fill_mask: NDArray[np.bool_],
    drop_zero: NDArray[np.bool_],
    fill_value: float,
    estimator_label: str,
    limit_subject: str,
    limit_fix: str,
    dtype: Literal["float32", "float64"] = "float64",
) -> csr_array:
    """Materialize explicit ``fill_value`` for ``fill_mask`` columns and drop explicit zeros."""
    from scipy.sparse import csr_array

    matrix = features.to_csr()
    if matrix.data.size and not np.all(np.isfinite(matrix.data)):
        raise DataError(
            message(
                "The covariates contain an infinite or NaN value.",
                f"{estimator_label} requires finite stored covariate values; missing values are "
                "represented by absence on missing_means_zero=False columns.",
                "Clean, clip, or remove non-finite covariate values before fitting or predicting.",
                "non-finite",
            )
        )
    out_dtype = np.float32 if dtype == "float32" else np.float64
    as_f32 = dtype == "float32"
    n_rows, n_cols = matrix.shape
    fill_cols = np.flatnonzero(fill_mask)

    dense_elements = int(n_rows) * int(fill_cols.size)
    if fill_cols.size > _MAX_DENSE_ZERO_COLUMNS or dense_elements > _MAX_DENSE_ZERO_ELEMENTS:
        raise DataError(
            message(
                f"Too many {limit_subject} covariate entries "
                f"({fill_cols.size} columns, {dense_elements} cells).",
                f"Materializing explicit cells for {limit_subject} columns is capped at "
                f"{_MAX_DENSE_ZERO_COLUMNS} columns and {_MAX_DENSE_ZERO_ELEMENTS} cells.",
                limit_fix,
                {"columns": int(fill_cols.size), "elements": dense_elements},
            )
        )

    if fill_cols.size > 0 and n_rows > 0:
        native = native_module()
        if native is not None:
            indptr, indices, data = native.prepare_csr_dense_zeros(
                matrix.indptr,
                matrix.indices,
                matrix.data,
                np.ascontiguousarray(fill_cols, dtype=np.int64),
                np.ascontiguousarray(drop_zero, dtype=np.bool_),
                n_cols,
                fill_value,
                as_float32=as_f32,
            )
            return canonical_csr(indptr, indices, data, (n_rows, n_cols))

        from prognos._backends.steps import _row_chunks_by_nnz

        k = int(fill_cols.size)
        dense_rank = np.full(n_cols, -1, dtype=np.int32)
        dense_rank[fill_cols] = np.arange(k, dtype=np.int32)
        sub = np.full((n_rows, k), fill_value, dtype=out_dtype)
        d_pos = np.flatnonzero(dense_rank[matrix.indices] >= 0)
        if d_pos.size:
            d_rows_src = np.searchsorted(matrix.indptr, d_pos, side="right") - 1
            sub[d_rows_src, dense_rank[matrix.indices[d_pos]]] = matrix.data[d_pos].astype(
                out_dtype, copy=False
            )

        has_zero = matrix.data.size > 0 and bool(np.any(matrix.data == 0.0))
        has_drop = has_zero and bool(np.any(drop_zero))
        chunks = _row_chunks_by_nnz(matrix.indptr)
        kept_counts = np.zeros(n_rows, dtype=np.int64)
        for r0, r1 in chunks:
            p0, p1 = int(matrix.indptr[r0]), int(matrix.indptr[r1])
            if p1 == p0:
                continue
            c_idx = matrix.indices[p0:p1]
            m = ~fill_mask[c_idx]
            if has_drop:
                m &= ~((matrix.data[p0:p1] == 0.0) & drop_zero[c_idx])
            cs = np.empty(p1 - p0 + 1, dtype=np.int64)
            cs[0] = 0
            np.cumsum(m, out=cs[1:])
            local_ptr = matrix.indptr[r0 : r1 + 1] - p0
            kept_counts[r0:r1] = cs[local_ptr[1:]] - cs[local_ptr[:-1]]

        new_counts = kept_counts + k
        total_nnz = int(new_counts.sum())
        index_dtype = np.int32 if max(total_nnz, n_cols) <= np.iinfo(np.int32).max else np.int64
        new_indptr = np.zeros(n_rows + 1, dtype=index_dtype)
        np.cumsum(new_counts, out=new_indptr[1:])
        new_indices = np.empty(total_nnz, dtype=index_dtype)
        new_data = np.empty(total_nnz, dtype=out_dtype)

        base = new_indptr[:-1].astype(np.int64, copy=False)
        for j_idx, col_id in enumerate(fill_cols.tolist()):
            slots = base + j_idx
            new_indices[slots] = col_id
            new_data[slots] = sub[:, j_idx]

        for r0, r1 in chunks:
            chunk_counts = kept_counts[r0:r1]
            chunk_kept = int(chunk_counts.sum())
            if chunk_kept == 0:
                continue
            p0, p1 = int(matrix.indptr[r0]), int(matrix.indptr[r1])
            c_idx = matrix.indices[p0:p1]
            c_dat = matrix.data[p0:p1]
            m = ~fill_mask[c_idx]
            if has_drop:
                m &= ~((c_dat == 0.0) & drop_zero[c_idx])
            local_row_offsets = np.repeat(
                np.arange(1, r1 - r0 + 1, dtype=np.int64) * k, chunk_counts
            )
            dst = int(new_indptr[r0]) + np.arange(chunk_kept, dtype=np.int64) + local_row_offsets
            new_indices[dst] = c_idx[m]
            new_data[dst] = c_dat[m].astype(out_dtype, copy=False)

        prepared = csr_array(
            (new_data, new_indices, new_indptr), shape=(n_rows, n_cols), copy=False
        )
        prepared.sort_indices()
        return prepared

    if matrix.data.size and bool(np.any(matrix.data == 0.0)):
        drop_mask = (matrix.data == 0.0) & drop_zero[matrix.indices]
        if bool(np.any(drop_mask)):
            keep = ~drop_mask
            rows = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(matrix.indptr))
            row_counts = np.bincount(rows[keep], minlength=n_rows)
            indptr = np.empty(n_rows + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(row_counts, out=indptr[1:])
            filtered = csr_array(
                (matrix.data[keep].astype(out_dtype, copy=False), matrix.indices[keep], indptr),
                shape=matrix.shape,
                copy=False,
            )
            filtered.has_sorted_indices = matrix.has_sorted_indices
            return filtered
    if matrix.data.dtype != out_dtype:
        casted = csr_array(
            (matrix.data.astype(out_dtype, copy=False), matrix.indices, matrix.indptr),
            shape=matrix.shape,
            copy=False,
        )
        casted.has_sorted_indices = matrix.has_sorted_indices
        casted.has_canonical_format = matrix.has_canonical_format
        return casted
    return matrix


def _is_sparse_count_columns(features: Features) -> NDArray[np.bool_]:
    """Return, per column, whether the covariate is a sparse per-concept count."""
    reference = features.reference
    n_cols = features.shape[1]
    if "analysis" not in reference.column_names:
        return np.zeros(n_cols, dtype=np.bool_)
    analyses = reference.column("analysis").to_pylist()
    out = np.zeros(n_cols, dtype=np.bool_)
    for j, ident in enumerate(analyses):
        if isinstance(ident, str) and (
            (
                ident.startswith("Concepts{")
                and ('"value":"count"' in ident or '"value":"recency"' in ident)
            )
            or (ident.startswith("MeasurementValues{") and '"aggregate":"count"' in ident)
        ):
            out[j] = True
    return out


def _xgboost_fill_masks(features: Features) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return ``(fill_mask, drop_zero)`` for XGBoost ``missing=np.nan`` CSR preparation.

    Binary indicators and sparse per-concept count columns stay implicit (sparse) under
    ``missing=np.nan`` so wide MEDS-Tab count matrices remain O(nnz) at multi-million scale;
    small dense ``missing_means_zero=True`` scalar columns (age, comorbidity scores, domain
    counts) materialize explicit ``0.0``.
    """
    unknown = _absence_is_unknown(features)
    is_binary = _is_binary_columns(features)
    is_sparse_count = _is_sparse_count_columns(features)
    fill_mask = (~is_binary) & (~unknown) & (~is_sparse_count)
    drop_zero = (is_binary | is_sparse_count) & (~unknown)
    return fill_mask, drop_zero


def _prepare_csr_slice(
    matrix: csr_array,
    *,
    fill_mask: NDArray[np.bool_],
    drop_zero: NDArray[np.bool_],
    fill_value: float,
    estimator_label: str,
    dtype: Literal["float32", "float64"] = "float32",
) -> csr_array:
    """Prepare one CSR row slice with explicit ``fill_value`` on ``fill_mask`` columns."""
    from scipy.sparse import csr_array as csr_cls

    if matrix.data.size and not np.all(np.isfinite(matrix.data)):
        raise DataError(
            message(
                "The covariates contain an infinite or NaN value.",
                f"{estimator_label} requires finite stored covariate values; missing values are "
                "represented by absence on missing_means_zero=False columns.",
                "Clean, clip, or remove non-finite covariate values before fitting or predicting.",
                "non-finite",
            )
        )
    out_dtype = np.float32 if dtype == "float32" else np.float64
    as_f32 = dtype == "float32"
    n_rows, n_cols = matrix.shape
    fill_cols = np.flatnonzero(fill_mask)
    if fill_cols.size > 0 and n_rows > 0:
        native = native_module()
        if native is not None:
            indptr, indices, data = native.prepare_csr_dense_zeros(
                matrix.indptr,
                matrix.indices,
                matrix.data,
                np.ascontiguousarray(fill_cols, dtype=np.int64),
                np.ascontiguousarray(drop_zero, dtype=np.bool_),
                n_cols,
                fill_value,
                as_float32=as_f32,
            )
            return canonical_csr(indptr, indices, data, (n_rows, n_cols))
        k = int(fill_cols.size)
        dense_rank = np.full(n_cols, -1, dtype=np.int32)
        dense_rank[fill_cols] = np.arange(k, dtype=np.int32)
        sub = np.full((n_rows, k), fill_value, dtype=out_dtype)
        row_nnz = np.diff(matrix.indptr)
        rows = np.repeat(np.arange(n_rows, dtype=np.int64), row_nnz)
        ranks = dense_rank[matrix.indices]
        in_fill = ranks >= 0
        if bool(np.any(in_fill)):
            sub[rows[in_fill], ranks[in_fill]] = matrix.data[in_fill].astype(out_dtype, copy=False)
        keep_sparse = (~in_fill) & ~((matrix.data == 0.0) & drop_zero[matrix.indices])
        sparse_rows = rows[keep_sparse]
        sparse_cols = matrix.indices[keep_sparse]
        sparse_vals = matrix.data[keep_sparse].astype(out_dtype, copy=False)
        dense_rows = np.repeat(np.arange(n_rows, dtype=np.int64), k)
        dense_cols = np.tile(fill_cols.astype(np.int32, copy=False), n_rows)
        all_rows = np.concatenate([sparse_rows, dense_rows])
        all_cols = np.concatenate([sparse_cols.astype(np.int32, copy=False), dense_cols])
        all_vals = np.concatenate([sparse_vals, sub.reshape(-1)])
        order = np.lexsort((all_cols, all_rows))
        all_rows = all_rows[order]
        all_cols = all_cols[order]
        all_vals = all_vals[order]
        counts = np.bincount(all_rows, minlength=n_rows)
        indptr = np.empty(n_rows + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(counts, out=indptr[1:])
        return canonical_csr(indptr, all_cols, all_vals, (n_rows, n_cols))
    if matrix.data.size and bool(np.any(matrix.data == 0.0)):
        drop_mask = (matrix.data == 0.0) & drop_zero[matrix.indices]
        if bool(np.any(drop_mask)):
            keep = ~drop_mask
            rows = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(matrix.indptr))
            row_counts = np.bincount(rows[keep], minlength=n_rows)
            indptr = np.empty(n_rows + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(row_counts, out=indptr[1:])
            filtered = csr_cls(
                (matrix.data[keep].astype(out_dtype, copy=False), matrix.indices[keep], indptr),
                shape=matrix.shape,
                copy=False,
            )
            filtered.has_sorted_indices = matrix.has_sorted_indices
            return filtered
    if matrix.data.dtype != out_dtype:
        casted = csr_cls(
            (matrix.data.astype(out_dtype, copy=False), matrix.indices, matrix.indptr),
            shape=matrix.shape,
            copy=False,
        )
        casted.has_sorted_indices = matrix.has_sorted_indices
        casted.has_canonical_format = matrix.has_canonical_format
        return casted
    return matrix


def _prepare_csr(features: Features) -> csr_array:
    """Return a sparse CSR matrix suitable for ``xgb.DMatrix(..., missing=np.nan)``."""
    fill_mask, drop_zero = _xgboost_fill_masks(features)
    return _prepare_csr_filled(
        features,
        fill_mask=fill_mask,
        drop_zero=drop_zero,
        fill_value=0.0,
        estimator_label="XGBoost",
        limit_subject="non-binary missing_means_zero=True",
        limit_fix="Reduce the number of non-binary count covariates or filter rare covariates.",
        dtype="float32",
    )


def _build_xgboost_matrices(
    xgb: Any,
    train_features: Features,
    train_label: NDArray[np.float32],
    val_features: Features | None,
    val_label: NDArray[np.float32] | None,
    *,
    nthread: int,
    max_bin: int = 256,
    train_weight: NDArray[np.float32] | None = None,
    train_margin: NDArray[np.float32] | None = None,
    val_weight: NDArray[np.float32] | None = None,
    val_margin: NDArray[np.float32] | None = None,
) -> tuple[Any, Any | None]:
    """Build XGBoost train/val ``QuantileDMatrix`` objects, streaming if dense fills > 50M."""
    fill_mask, drop_zero = _xgboost_fill_masks(train_features)
    fill_cols = np.flatnonzero(fill_mask)
    if fill_cols.size > _MAX_DENSE_ZERO_COLUMNS:
        raise DataError(
            message(
                f"Too many non-binary missing_means_zero=True covariate columns "
                f"({fill_cols.size}).",
                f"Materializing explicit zeros is capped at {_MAX_DENSE_ZERO_COLUMNS} columns.",
                "Reduce the number of dense numeric covariates or use Concepts(value='count').",
                {"columns": int(fill_cols.size)},
            )
        )
    train_dense = int(train_features.n_rows) * int(fill_cols.size)
    val_dense = int(val_features.n_rows) * int(fill_cols.size) if val_features is not None else 0
    if train_dense <= _MAX_DENSE_ZERO_ELEMENTS and val_dense <= _MAX_DENSE_ZERO_ELEMENTS:
        dtrain = xgb.QuantileDMatrix(
            _prepare_csr(train_features),
            label=train_label,
            weight=train_weight,
            base_margin=train_margin,
            missing=np.nan,
            nthread=nthread,
            max_bin=max_bin,
        )
        dval = (
            xgb.QuantileDMatrix(
                _prepare_csr(val_features),
                label=val_label,
                weight=val_weight,
                base_margin=val_margin,
                ref=dtrain,
                missing=np.nan,
                nthread=nthread,
                max_bin=max_bin,
            )
            if val_features is not None
            else None
        )
        return dtrain, dval

    chunk_rows = max(1, min(65_536, _MAX_DENSE_ZERO_ELEMENTS // max(1, int(fill_cols.size))))

    class _ChunkedCsrIter(xgb.DataIter):  # type: ignore[misc]
        def __init__(
            self,
            mat: csr_array,
            lbl: NDArray[np.float32],
            wt: NDArray[np.float32] | None,
            mgn: NDArray[np.float32] | None,
        ) -> None:
            super().__init__()
            self._mat = mat
            self._lbl = lbl
            self._wt = wt
            self._mgn = mgn
            self._pos = 0

        def reset(self) -> None:
            self._pos = 0

        def next(self, input_data: Any) -> int:
            if self._pos >= self._mat.shape[0]:
                return 0
            end = min(self._pos + chunk_rows, self._mat.shape[0])
            chunk = _prepare_csr_slice(
                self._mat[self._pos : end],
                fill_mask=fill_mask,
                drop_zero=drop_zero,
                fill_value=0.0,
                estimator_label="XGBoost",
                dtype="float32",
            )
            kw: dict[str, Any] = {"data": chunk, "label": self._lbl[self._pos : end]}
            if self._wt is not None:
                kw["weight"] = self._wt[self._pos : end]
            if self._mgn is not None:
                kw["base_margin"] = self._mgn[self._pos : end]
            input_data(**kw)
            self._pos = end
            return 1

    dtrain = xgb.QuantileDMatrix(
        _ChunkedCsrIter(train_features.to_csr(), train_label, train_weight, train_margin),
        missing=np.nan,
        nthread=nthread,
        max_bin=max_bin,
    )
    dval = None
    if val_features is not None and val_label is not None:
        dval = xgb.QuantileDMatrix(
            _ChunkedCsrIter(val_features.to_csr(), val_label, val_weight, val_margin),
            ref=dtrain,
            missing=np.nan,
            nthread=nthread,
            max_bin=max_bin,
        )
    return dtrain, dval


def _xgboost_predict_rows(
    booster: Any,
    features: Features,
    *,
    n_trees: int,
    output_margin: bool = False,
) -> NDArray[np.float64]:
    """Run ``inplace_predict``, chunking rows automatically when dense fills exceed 50M cells."""
    fill_mask, drop_zero = _xgboost_fill_masks(features)
    fill_cols = np.flatnonzero(fill_mask)
    if fill_cols.size > _MAX_DENSE_ZERO_COLUMNS:
        raise DataError(
            message(
                f"Too many non-binary missing_means_zero=True covariate columns "
                f"({fill_cols.size}).",
                f"Materializing explicit zeros is capped at {_MAX_DENSE_ZERO_COLUMNS} columns.",
                "Reduce the number of dense numeric covariates or use Concepts(value='count').",
                {"columns": int(fill_cols.size)},
            )
        )
    predict_type = "margin" if output_margin else "value"
    if int(features.n_rows) * int(fill_cols.size) <= _MAX_DENSE_ZERO_ELEMENTS:
        prepared = _prepare_csr_cached(features)
        return np.asarray(
            booster.inplace_predict(
                prepared,
                iteration_range=(0, n_trees),
                predict_type=predict_type,
                missing=np.nan,
            ),
            dtype=np.float64,
        )
    chunk_rows = max(1, min(65_536, _MAX_DENSE_ZERO_ELEMENTS // max(1, int(fill_cols.size))))
    mat = features.to_csr()
    out: NDArray[np.float64] | None = None
    for start in range(0, features.n_rows, chunk_rows):
        end = min(start + chunk_rows, features.n_rows)
        chunk = _prepare_csr_slice(
            mat[start:end],
            fill_mask=fill_mask,
            drop_zero=drop_zero,
            fill_value=0.0,
            estimator_label="XGBoost",
            dtype="float32",
        )
        chunk_pred = np.asarray(
            booster.inplace_predict(
                chunk,
                iteration_range=(0, n_trees),
                predict_type=predict_type,
                missing=np.nan,
            ),
            dtype=np.float64,
        )
        if out is None:
            out = np.empty((features.n_rows, *chunk_pred.shape[1:]), dtype=np.float64)
        out[start:end] = chunk_pred
    assert out is not None
    return out


def _validate_tree_predict(
    features: Features,
    expected_ids: NDArray[np.int64],
    *,
    estimator_name: str,
) -> None:
    expected = expected_ids.size
    got = features.shape[1]
    if got != expected:
        raise DataError(
            message(
                f"{estimator_name} expected {expected} covariates and got {got}.",
                "The prediction features must have the same columns, in order, as training.",
                "Pass preprocessed features, or call predict(model, data).",
                got,
            )
        )
    got_ids = _covariate_ids(features)
    if not np.array_equal(got_ids, expected_ids):
        raise DataError(
            message(
                f"{estimator_name} received covariates that do not match training order or ids.",
                "Each feature column must correspond to the same covariate_id as at fit time.",
                "Pass preprocessed features, or call predict(model, data).",
                {
                    "expected": expected,
                    "matched": int(np.count_nonzero(got_ids == expected_ids)),
                },
            )
        )


def _check_predicted_risks(
    raw: Any, n_rows: int, *, backend_name: str, estimator_name: str
) -> NDArray[np.float64]:
    out = np.asarray(raw, dtype=np.float64)
    if out.shape != (n_rows,):
        raise DataError(
            message(
                f"{backend_name} returned predictions of an unexpected shape.",
                f"Expected shape ({n_rows},) for binary risks.",
                f"Load an unmodified binary {estimator_name} model written by Model.save.",
                out.shape,
            )
        )
    if not np.all(np.isfinite(out)):
        raise DataError(
            message(
                f"{backend_name} returned non-finite risk predictions.",
                "Predicted risks must be finite probabilities in [0, 1].",
                "Check the saved model and input features for corruption or extreme values.",
                "non-finite predictions",
            )
        )
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0))


def _save_tree_covariates(target: Path, covariate_ids: NDArray[np.int64]) -> None:
    import pyarrow as pa

    target.mkdir(parents=True, exist_ok=True)
    write_parquet(
        pa.table({"covariate_id": pa.array(covariate_ids, type=pa.int64())}),
        target / "covariates.parquet",
    )


def _validate_tree_training(
    spec: Any,
    training: TrainingData,
    *,
    estimator_name: str,
    param_names: Sequence[str],
) -> NDArray[np.int64]:
    for name in param_names:
        if isinstance(getattr(spec, name), Search):
            raise SpecError(
                message(
                    f"{estimator_name}.{name} is still a Search at fit time.",
                    "An estimator must have concrete hyperparameter values when fit() runs.",
                    "Tune via fit() / develop() / cross_validate(), or pass a single value.",
                    getattr(spec, name),
                )
            )
    if training.outcome.shape != (training.features.n_rows,):
        raise DataError(
            message(
                "The outcome and the covariates have different numbers of rows.",
                "Each row of the feature matrix needs one outcome.",
                "Pass outcomes matching the rows of training.features.",
                (training.outcome.shape, training.features.n_rows),
            )
        )
    if not training.outcome.any() or bool(training.outcome.all()):
        raise DataError(
            message(
                f"{estimator_name} needs both outcomes and non-outcomes in training.",
                "A binary model cannot distinguish classes when every row has the same outcome.",
                "Check the target cohort, outcome cohort, time-at-risk, or fold size.",
                {"n": int(training.outcome.size), "outcomes": int(training.outcome.sum())},
            )
        )
    covariate_ids = _covariate_ids(training.features)
    if training.validation is not None:
        val = training.validation
        if val.outcome.shape != (val.features.n_rows,):
            raise DataError(
                message(
                    "The validation outcome and covariates have different numbers of rows.",
                    "Each validation row needs one outcome.",
                    "Pass validation outcomes matching training.validation.features.",
                    (val.outcome.shape, val.features.n_rows),
                )
            )
        if val.features.shape[1] != training.features.shape[1] or not np.array_equal(
            _covariate_ids(val.features), covariate_ids
        ):
            raise DataError(
                message(
                    "The validation covariates do not match the training covariates.",
                    "Early-stopping validation features must have the same columns and order.",
                    "Apply the same fitted preprocessing to training and validation rows.",
                    (val.features.shape[1], training.features.shape[1]),
                )
            )
    return covariate_ids


def _load_tree_header(
    directory: str | os.PathLike[str],
    *,
    kind: str,
    version: tuple[int, int],
) -> tuple[Path, int, int, float | None, NDArray[np.int64]]:
    import pyarrow as pa

    source = Path(directory)
    try:
        header = json.loads((source / "estimator.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DataError(
            message(
                "The boosting estimator directory could not be read.",
                f"estimator.json could not be parsed: {error}.",
                "Load a model directory written by Model.save.",
                str(source),
            )
        ) from error
    if not isinstance(header, dict):
        raise DataError(
            message(
                "The saved boosting header is not a JSON object.",
                "estimator.json must hold a JSON object written by Model.save.",
                "Load an unmodified model directory written by Model.save.",
                type(header).__name__,
            )
        )
    check_format(header, kind=kind, version=version, path=source, field="format")
    n_features = header.get("n_features")
    n_trees = header.get("n_trees")
    constant_risk = header.get("constant_risk")
    if not is_int(n_features) or int(n_features) < 0 or not is_int(n_trees) or int(n_trees) < 0:
        raise DataError(
            message(
                "The saved boosting header has invalid counts.",
                "n_features must be >= 0 and n_trees must be >= 0.",
                "Load an unmodified model directory written by Model.save.",
                {"n_features": n_features, "n_trees": n_trees},
            )
        )
    n_feat = int(n_features)
    n_tr = int(n_trees)
    try:
        covariates = read_parquet(source / "covariates.parquet")
        if "covariate_id" not in covariates.column_names or covariates.num_rows != n_feat:
            raise ValueError(
                f"covariates.parquet has {covariates.num_rows} rows; expected {n_feat}"
            )
        id_col = covariates.column("covariate_id")
        if id_col.null_count:
            raise ValueError("covariate_id column contains missing values")
        if not pa.types.is_integer(id_col.type):
            raise TypeError("covariate_id column must contain integers")
        ids = np.asarray(id_col.to_numpy(zero_copy_only=False), dtype=np.int64)
        if np.unique(ids).size != ids.size:
            raise ValueError("covariate_id column contains duplicate ids")
    except (OSError, KeyError, TypeError, ValueError, DataError, pa.ArrowInvalid) as error:
        raise DataError(
            message(
                "The saved boosting covariates do not match estimator.json.",
                f"Reading covariates.parquet failed: {error}.",
                "Copy the whole saved model directory together.",
                str(source),
            )
        ) from error
    if n_feat == 0:
        if (
            not isinstance(constant_risk, (int, float))
            or isinstance(constant_risk, bool)
            or not math.isfinite(float(constant_risk))
            or not (0.0 <= float(constant_risk) <= 1.0)
        ):
            raise DataError(
                message(
                    "The saved constant boosting model has an invalid risk.",
                    "A zero-covariate model must record a finite probability in [0, 1].",
                    "Save the model again with Model.save.",
                    constant_risk,
                )
            )
        return source, n_feat, n_tr, float(constant_risk), ids
    if constant_risk is not None:
        raise DataError(
            message(
                "The saved boosting model sets constant_risk despite having covariates.",
                "Only zero-covariate models have a constant_risk.",
                "Load an unmodified model directory written by Model.save.",
                constant_risk,
            )
        )
    return source, n_feat, n_tr, None, ids


class BoostingFitted(FittedEstimator):
    """Fitted state of a `XGBoost` model."""

    __slots__ = ("_best_rounds", "_booster", "_constant_risk", "_covariate_ids", "_n_trees")

    def __init__(
        self,
        booster: Any | None,
        *,
        covariate_ids: Sequence[int] | NDArray[np.int64],
        n_trees: int,
        best_rounds: int | None = None,
        constant_risk: float | None = None,
    ) -> None:
        self._booster = booster
        self._covariate_ids = np.asarray(covariate_ids, dtype=np.int64)
        self._covariate_ids.flags.writeable = False
        self._n_trees = int(n_trees)
        self._best_rounds = best_rounds
        self._constant_risk = constant_risk

    @property
    def best_rounds(self) -> int | None:
        """Best number of trees chosen by early stopping on the validation set, if any."""
        return self._best_rounds

    @property
    def n_trees(self) -> int:
        """Number of trees used when predicting."""
        return self._n_trees

    def predict_margin(self, features: Features) -> NDArray[np.float64]:
        """Return raw log-odds margin predictions for each row, in order."""
        _validate_tree_predict(features, self._covariate_ids, estimator_name="XGBoost")
        if features.n_rows == 0:
            return np.empty(0, dtype=np.float64)
        if self._constant_risk is not None:
            p = min(max(self._constant_risk, 1e-12), 1.0 - 1e-12)
            return np.full(features.n_rows, math.log(p / (1.0 - p)), dtype=np.float64)
        if self._n_trees == 0:
            return np.zeros(features.n_rows, dtype=np.float64)
        assert self._booster is not None
        return _xgboost_predict_rows(
            self._booster, features, n_trees=self._n_trees, output_margin=True
        )

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        """Return the predicted risk for each row, in order."""
        _validate_tree_predict(features, self._covariate_ids, estimator_name="XGBoost")
        if features.n_rows == 0:
            return np.empty(0, dtype=np.float64)
        if self._constant_risk is not None:
            return np.full(features.n_rows, self._constant_risk, dtype=np.float64)
        if self._n_trees == 0:
            return np.full(features.n_rows, 0.5, dtype=np.float64)
        assert self._booster is not None
        predicted = _xgboost_predict_rows(self._booster, features, n_trees=self._n_trees)
        return _check_predicted_risks(
            predicted,
            features.n_rows,
            backend_name="XGBoost",
            estimator_name="XGBoost",
        )

    def importance(self) -> Mapping[int, float]:
        """Return ``covariate_id -> total_gain`` for covariates used in any split."""
        if self._booster is None or self._n_trees == 0:
            return {}
        raw = self._booster.get_score(importance_type="total_gain")
        out: dict[int, float] = {}
        n_features = self._covariate_ids.size
        for name, score in raw.items():
            match = _FEATURE_NAME.match(str(name))
            if match is None:
                continue
            index = int(match.group(1))
            value = float(score)
            if 0 <= index < n_features and value != 0.0 and math.isfinite(value):
                out[int(self._covariate_ids[index])] = value
        return out

    def save(self, directory: str | os.PathLike[str]) -> None:
        """Write the fitted XGBoost model and covariate ids without pickle."""
        target = Path(directory)
        _save_tree_covariates(target, self._covariate_ids)
        version: str | None = None
        if self._booster is not None and self._n_trees > 0:
            xgb = _xgboost()
            version = str(xgb.__version__)
            self._booster.save_model(str(target / "model.json"))
        payload = {
            "format": _FORMAT,
            "n_features": int(self._covariate_ids.size),
            "n_trees": self._n_trees,
            "constant_risk": self._constant_risk,
            "xgboost_version": version,
        }
        (target / "estimator.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def _binary_logloss_from_margin(margin: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    clipped = np.clip(margin, -50.0, 50.0)
    return float(np.mean(np.logaddexp(0.0, clipped) - y * clipped))


def fit_boosting(
    spec: XGBoost,
    training: TrainingData,
    *,
    train_margin: NDArray[np.float64] | None = None,
    val_margin: NDArray[np.float64] | None = None,
    allow_zero_trees: bool = False,
) -> BoostingFitted:
    """Fit a binary XGBoost model on sparse covariates.

    When ``training.validation`` is provided (during hyperparameter search / CV),
    early stopping runs on the validation rows and ``best_rounds`` is recorded.
    When ``train_margin`` is provided (residual / offset boosting), ``base_score`` is
    fixed to ``0.5`` (logit ``0.0``) so XGBoost never double-counts the intercept during
    ``inplace_predict(..., predict_type='margin')``.
    """
    covariate_ids = _validate_tree_training(
        spec,
        training,
        estimator_name="XGBoost",
        param_names=(
            "n_trees",
            "max_depth",
            "learning_rate",
            "min_child_weight",
            "reg_lambda",
            "subsample",
            "colsample_bytree",
            "colsample_bynode",
        ),
    )
    assert not isinstance(spec.n_trees, Search)
    assert not isinstance(spec.max_depth, Search)
    assert not isinstance(spec.learning_rate, Search)
    assert not isinstance(spec.min_child_weight, Search)
    assert not isinstance(spec.reg_lambda, Search)
    assert not isinstance(spec.subsample, Search)
    assert not isinstance(spec.colsample_bytree, Search)
    assert not isinstance(spec.colsample_bynode, Search)
    n_features = covariate_ids.size
    if n_features == 0:
        has_val = training.validation is not None and training.validation.features.n_rows > 0
        return BoostingFitted(
            None,
            covariate_ids=covariate_ids,
            n_trees=0 if allow_zero_trees else 1,
            best_rounds=(0 if allow_zero_trees else 1) if has_val else None,
            constant_risk=None if allow_zero_trees else float(np.mean(training.outcome)),
        )

    xgb = _xgboost()
    max_bin = int(spec.max_bin)
    if spec.device == "cpu":
        resolved_device = "cpu"
    else:
        max_row_nnz, n_cont_cols = _feature_ellpack_stats(training.features)
        resolved_device = _resolve_xgb_device(
            xgb,
            spec.device,
            n_rows=training.features.n_rows,
            max_row_nnz=max_row_nnz,
            n_cols=n_features,
            n_cont_cols=n_cont_cols,
            max_bin=max_bin,
        )
    nthread = _effective_xgb_threads(int(training.threads), n_features, device=resolved_device)
    _warn_if_omp_throttled(nthread)
    has_val = training.validation is not None and training.validation.features.n_rows > 0
    val = training.validation if has_val else None
    use_cache = train_margin is None and val_margin is None
    cache: dict[Any, Any] | None = getattr(_BOOSTING_CACHE, "entries", None) if use_cache else None
    max_entries = int(getattr(_BOOSTING_CACHE, "max_entries", 8))
    cache_key = (
        id(training.features),
        id(val.features) if val is not None else None,
        nthread,
        max_bin,
        resolved_device,
    )
    cached = None if cache is None else cache.get(cache_key)
    if (
        cached is not None
        and cached[2] is training.features
        and cached[3] is (val.features if val is not None else None)
    ):
        dtrain, dval = cached[0], cached[1]
    else:
        dtrain, dval = _build_xgboost_matrices(
            xgb,
            training.features,
            training.outcome.astype(np.float32),
            val.features if val is not None else None,
            val.outcome.astype(np.float32) if val is not None else None,
            nthread=nthread,
            max_bin=max_bin,
            train_margin=(
                None if train_margin is None else np.asarray(train_margin, dtype=np.float32)
            ),
            val_margin=None if val_margin is None else np.asarray(val_margin, dtype=np.float32),
        )
        if cache is not None:
            while len(cache) >= max_entries:
                cache.pop(next(iter(cache)))
            cache[cache_key] = (
                dtrain,
                dval,
                training.features,
                val.features if val is not None else None,
            )
    params: dict[str, Any] = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "device": resolved_device,
        "max_bin": max_bin,
        "max_depth": int(spec.max_depth),
        "eta": float(spec.learning_rate),
        "min_child_weight": float(spec.min_child_weight),
        "reg_lambda": float(spec.reg_lambda),
        "subsample": float(spec.subsample),
        "colsample_bytree": float(spec.colsample_bytree),
        "colsample_bynode": float(spec.colsample_bynode),
        "seed": int(training.seed % (2**31 - 1)),
        "nthread": nthread,
        "verbosity": 0,
    }
    if train_margin is not None:
        # logit(0.5) == 0.0 prevents double-counting intercept in inplace_predict(margin).
        params["base_score"] = 0.5
    num_rounds = int(spec.n_trees)
    if num_rounds == 0 and allow_zero_trees:
        return BoostingFitted(
            None,
            covariate_ids=covariate_ids,
            n_trees=0,
            best_rounds=0 if dval is not None else None,
        )
    if dval is not None:
        evals_result: dict[str, dict[str, list[float]]] = {}
        booster = xgb.train(
            params,
            dtrain,
            num_boost_round=num_rounds,
            evals=[(dval, "val")],
            evals_result=evals_result,
            early_stopping_rounds=int(spec.early_stopping_rounds),
            verbose_eval=False,
        )
        best_rounds = max(1, int(booster.best_iteration) + 1)
        if allow_zero_trees and val is not None and val_margin is not None:
            zero_loss = _binary_logloss_from_margin(
                np.asarray(val_margin, dtype=np.float64),
                val.outcome.astype(np.float64),
            )
            val_losses = evals_result.get("val", {}).get("logloss", [])
            best_tree_loss = (
                float(val_losses[best_rounds - 1])
                if best_rounds - 1 < len(val_losses)
                else float("inf")
            )
            if zero_loss <= best_tree_loss:
                return BoostingFitted(
                    None,
                    covariate_ids=covariate_ids,
                    n_trees=0,
                    best_rounds=0,
                )
        booster = booster[:best_rounds]
        if resolved_device != "cpu":
            booster.set_param({"device": "cpu"})
        return BoostingFitted(
            booster,
            covariate_ids=covariate_ids,
            n_trees=best_rounds,
            best_rounds=best_rounds,
        )

    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=num_rounds,
        verbose_eval=False,
    )
    if resolved_device != "cpu":
        booster.set_param({"device": "cpu"})
    return BoostingFitted(
        booster,
        covariate_ids=covariate_ids,
        n_trees=num_rounds,
        best_rounds=None,
    )


def load_boosting(directory: str | os.PathLike[str]) -> BoostingFitted:
    """Rebuild a `BoostingFitted` saved by `BoostingFitted.save`."""
    source, n_feat, n_tr, constant_risk, ids = _load_tree_header(
        directory, kind="xgboost", version=_FORMAT_VERSION
    )
    if n_feat == 0 or n_tr == 0:
        return BoostingFitted(
            None,
            covariate_ids=ids,
            n_trees=n_tr,
            best_rounds=None,
            constant_risk=constant_risk,
        )
    model_file = source / "model.json"
    if not model_file.is_file():
        raise DataError(
            message(
                "The saved boosting directory has no model.json.",
                "The fitted XGBoost trees are stored in model.json.",
                "Copy the whole saved model directory together.",
                str(model_file),
            )
        )
    xgb = _xgboost()
    xgb_error = getattr(getattr(xgb, "core", None), "XGBoostError", RuntimeError)
    booster = xgb.Booster()
    try:
        booster.load_model(str(model_file))
    except (OSError, ValueError, TypeError, RuntimeError, xgb_error) as error:
        raise DataError(
            message(
                "The saved XGBoost model.json could not be loaded.",
                f"XGBoost raised {type(error).__name__}: {error}",
                "Save the model again with Model.save and copy the whole directory.",
                str(model_file),
            )
        ) from error
    if int(booster.num_features()) != n_feat:
        raise DataError(
            message(
                "The saved XGBoost model feature count disagrees with covariates.parquet.",
                f"model.json expects {booster.num_features()} features "
                f"and covariates.parquet lists {n_feat}.",
                "Copy the whole saved model directory together.",
                (int(booster.num_features()), n_feat),
            )
        )
    boosted_rounds = int(booster.num_boosted_rounds())
    if boosted_rounds < n_tr:
        raise DataError(
            message(
                "The saved XGBoost model has fewer trees than estimator.json declares.",
                f"model.json holds {boosted_rounds} trees and estimator.json asks for {n_tr}.",
                "Load an unmodified model directory written by Model.save.",
                {"model_trees": boosted_rounds, "declared_trees": n_tr},
            )
        )
    return BoostingFitted(
        booster,
        covariate_ids=ids,
        n_trees=n_tr,
        best_rounds=None,
    )
