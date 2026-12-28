"""Gradient-boosted trees through the optional LightGBM backend."""

from __future__ import annotations

import contextlib
import ctypes
import json
import math
import os
import threading
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from prognos._backends.boosting import (
    _MAX_DENSE_ZERO_COLUMNS,
    _MAX_DENSE_ZERO_ELEMENTS,
    _check_predicted_risks,
    _fit_platt_2param,
    _load_tree_header,
    _parse_tree_ensemble_metadata,
    _person_stratified_bag_folds,
    _person_stratified_es_split,
    _prepare_csr_filled,
    _prepare_csr_slice,
    _resolve_min_child_weight,
    _save_tree_covariates,
    _sigmoid_margin,
    _take_feature_rows,
    _validate_residual_margins,
    _validate_tree_predict,
    _validate_tree_training,
    _warn_if_omp_throttled,
)
from prognos._backends.steps import _absence_is_unknown
from prognos._engine.native import canonical_csr
from prognos._errors import DataError, MissingDependencyError, message
from prognos._seeds import derive_seed
from prognos._tuning import Search
from prognos.extend import Features, FittedEstimator, TrainingData

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from scipy.sparse import csr_array

    from prognos.models import LightGBM

__all__ = ["LightGBMFitted", "fit_lightgbm", "lightgbm_fold_cache", "load_lightgbm"]

_FORMAT_VERSION = (1, 0)
_FORMAT = "prognos.lightgbm/{}.{}".format(*_FORMAT_VERSION)
_SPARSE_CELL_THRESHOLD = 50_000_000
_C_API_DTYPE_FLOAT32 = 0
_C_API_DTYPE_FLOAT64 = 1
_C_API_DTYPE_INT64 = 3
_C_API_PREDICT_NORMAL = 0
_C_API_PREDICT_RAW_SCORE = 1
_SAMPLE_MAX_CELLS = 150_000_000
# LightGBM C++ kZeroThreshold is 1e-35 (both f32 and f64); shift explicitly observed
# near-zero measurement values to 1e-30 under per-feature zero_as_missing=True so they
# remain distinct from absent (implicit-zero) measurements without materializing NaNs.
_LGB_ZERO_THRESHOLD = 1e-35
_LGB_ZERO_SHIFT = 1e-30
_LIGHTGBM_CACHE = threading.local()


@contextlib.contextmanager
def lightgbm_fold_cache(
    entries: dict[Any, Any] | None = None,
    prepared: dict[Any, Any] | None = None,
    *,
    max_entries: int = 8,
    max_prepared: int | None = None,
    min_child_samples: int | None = None,
) -> Generator[None, None, None]:
    """Cache prepared CSRs and binned ``lgb.Dataset`` objects in a CV fold.

    Pass ``min_child_samples`` (the minimum across all candidates that will share this
    fold cache) to safely enable LightGBM ``feature_pre_filter=True`` without breaking
    candidates that decrease ``min_child_samples`` later in the grid.
    """
    previous = getattr(_LIGHTGBM_CACHE, "entries", None)
    previous_prepared = getattr(_LIGHTGBM_CACHE, "prepared", None)
    previous_max = getattr(_LIGHTGBM_CACHE, "max_entries", 8)
    previous_max_prepared = getattr(_LIGHTGBM_CACHE, "max_prepared", 16)
    previous_min_mcs = getattr(_LIGHTGBM_CACHE, "min_child_samples", None)
    owned_entries = entries is None
    owned_prepared = prepared is None
    cache: dict[Any, Any] = {} if entries is None else entries
    prep: dict[Any, Any] = {} if prepared is None else prepared
    eff_max_entries = max(1, int(max_entries))
    eff_max_prepared = (
        max(16, 2 * eff_max_entries) if max_prepared is None else max(1, int(max_prepared))
    )
    _LIGHTGBM_CACHE.entries = cache
    _LIGHTGBM_CACHE.prepared = prep
    _LIGHTGBM_CACHE.max_entries = eff_max_entries
    _LIGHTGBM_CACHE.max_prepared = eff_max_prepared
    _LIGHTGBM_CACHE.min_child_samples = (
        None if min_child_samples is None else max(1, int(min_child_samples))
    )
    try:
        yield
    finally:
        if owned_entries:
            cache.clear()
        if owned_prepared:
            prep.clear()
        _LIGHTGBM_CACHE.entries = previous
        _LIGHTGBM_CACHE.prepared = previous_prepared
        _LIGHTGBM_CACHE.max_entries = previous_max
        _LIGHTGBM_CACHE.max_prepared = previous_max_prepared
        _LIGHTGBM_CACHE.min_child_samples = previous_min_mcs


def _resolve_lgb_pre_filter(spec_min_child_samples: int) -> tuple[bool, int | None]:
    """Return ``(feature_pre_filter, min_data_in_leaf)`` safe for the active fold cache."""
    if getattr(_LIGHTGBM_CACHE, "entries", None) is None:
        return True, int(spec_min_child_samples)
    cache_mcs = getattr(_LIGHTGBM_CACHE, "min_child_samples", None)
    if cache_mcs is not None and int(spec_min_child_samples) >= int(cache_mcs):
        return True, int(cache_mcs)
    return False, None


def _lgb_csr_data_buffer(data: NDArray[Any]) -> tuple[NDArray[Any], int]:
    """Return contiguous ``(buffer, c_api_dtype)`` preserving ``float32`` without upcast."""
    if data.dtype == np.float32:
        return np.ascontiguousarray(data, dtype=np.float32), _C_API_DTYPE_FLOAT32
    return np.ascontiguousarray(data, dtype=np.float64), _C_API_DTYPE_FLOAT64


def _shift_near_zero_labs(values: NDArray[Any], out_dtype: type[np.floating[Any]]) -> NDArray[Any]:
    """Shift explicitly observed ``|v| <= 1e-35`` readings to ``±1e-30`` preserving sign."""
    near_zero = np.abs(values) <= _LGB_ZERO_THRESHOLD
    if bool(np.any(near_zero)):
        shift = out_dtype(_LGB_ZERO_SHIFT)
        nz_vals = values[near_zero]
        values[near_zero] = np.where(nz_vals < 0.0, -shift, shift)
    return values


def _split_csr_cnt_lab(
    csr: csr_array,
    unknown: NDArray[np.bool_],
    *,
    dtype: Literal["float32", "float64"] | None = None,
) -> tuple[csr_array | None, csr_array | None]:
    """Partition a CSR matrix in O(nnz) into ``(cnt_csr, lab_csr)`` with zero NaNs.

    - Rejects non-finite (``NaN``, ``+inf``, ``-inf``) stored values with ``DataError``.
    - ``cnt_csr`` (``missing_means_zero=True``): strips explicit 0.0 entries.
    - ``lab_csr`` (``missing_means_zero=False``): keeps absent entries implicit (0 bytes)
      and shifts explicitly stored ``|v| <= 1e-35`` readings to ``±1e-30`` (preserving
      sign on negative values) so LightGBM ``zero_as_missing=True`` distinguishes
      near-zero readings from absent measurements.
    """
    if csr.data.size and not np.all(np.isfinite(csr.data)):
        raise DataError(
            message(
                "The covariates contain an infinite or NaN value.",
                "LightGBM requires finite stored covariate values; missing values are "
                "represented by absence on missing_means_zero=False columns.",
                "Clean, clip, or remove non-finite covariate values before fitting or predicting.",
                "non-finite",
            )
        )
    n_rows, n_cols = csr.shape
    out_dtype: type[np.floating[Any]] = (
        (np.float32 if csr.data.dtype == np.float32 else np.float64)
        if dtype is None
        else (np.float32 if dtype == "float32" else np.float64)
    )
    cnt_cols = np.flatnonzero(~unknown)
    lab_cols = np.flatnonzero(unknown)
    n_cnt = int(cnt_cols.size)
    n_lab = int(lab_cols.size)
    idx_dtype = np.int32 if n_cols <= np.iinfo(np.int32).max else np.int64

    if csr.nnz == 0 or n_rows == 0:
        empty_ptr = np.zeros(n_rows + 1, dtype=np.int64)
        empty_idx = np.empty(0, dtype=idx_dtype)
        empty_dat = np.empty(0, dtype=out_dtype)
        cnt_csr = (
            canonical_csr(empty_ptr.copy(), empty_idx.copy(), empty_dat.copy(), (n_rows, n_cnt))
            if n_cnt > 0
            else None
        )
        lab_csr = (
            canonical_csr(empty_ptr.copy(), empty_idx.copy(), empty_dat.copy(), (n_rows, n_lab))
            if n_lab > 0
            else None
        )
        return cnt_csr, lab_csr

    indptr = np.asarray(csr.indptr, dtype=np.int64)
    indices = np.asarray(csr.indices, dtype=np.int64)
    data = csr.data
    row_nnz = np.diff(indptr)
    row_ids = np.repeat(np.arange(n_rows, dtype=np.int64), row_nnz)

    if n_lab == 0:
        keep = data != 0.0
        if bool(np.all(keep)) and data.dtype == out_dtype:
            return csr, None
        counts = np.bincount(row_ids[keep], minlength=n_rows)
        new_ptr = np.empty(n_rows + 1, dtype=np.int64)
        new_ptr[0] = 0
        np.cumsum(counts, out=new_ptr[1:])
        return (
            canonical_csr(
                new_ptr,
                indices[keep].astype(idx_dtype, copy=False),
                np.ascontiguousarray(data[keep], dtype=out_dtype),
                (n_rows, n_cnt),
            ),
            None,
        )

    if n_cnt == 0:
        lab_data = _shift_near_zero_labs(np.array(data, dtype=out_dtype, copy=True), out_dtype)
        return (
            None,
            canonical_csr(
                indptr.copy(),
                indices.astype(idx_dtype, copy=False),
                lab_data,
                (n_rows, n_lab),
            ),
        )

    col_map = np.empty(n_cols, dtype=idx_dtype)
    col_map[cnt_cols] = np.arange(n_cnt, dtype=idx_dtype)
    col_map[lab_cols] = np.arange(n_lab, dtype=idx_dtype)
    is_lab_entry = unknown[indices]

    cnt_keep = (~is_lab_entry) & (data != 0.0)
    cnt_counts = np.bincount(row_ids[cnt_keep], minlength=n_rows)
    cnt_ptr = np.empty(n_rows + 1, dtype=np.int64)
    cnt_ptr[0] = 0
    np.cumsum(cnt_counts, out=cnt_ptr[1:])
    cnt_csr = canonical_csr(
        cnt_ptr,
        col_map[indices[cnt_keep]],
        np.ascontiguousarray(data[cnt_keep], dtype=out_dtype),
        (n_rows, n_cnt),
    )

    lab_keep = is_lab_entry
    lab_counts = np.bincount(row_ids[lab_keep], minlength=n_rows)
    lab_ptr = np.empty(n_rows + 1, dtype=np.int64)
    lab_ptr[0] = 0
    np.cumsum(lab_counts, out=lab_ptr[1:])
    lab_data = _shift_near_zero_labs(
        np.array(data[lab_keep], dtype=out_dtype, copy=True), out_dtype
    )
    lab_csr = canonical_csr(
        lab_ptr,
        col_map[indices[lab_keep]],
        lab_data,
        (n_rows, n_lab),
    )
    return cnt_csr, lab_csr


def _prepare_csr_lightgbm_zero_missing_slice(
    csr: csr_array,
    unknown: NDArray[np.bool_],
    *,
    dtype: Literal["float32", "float64"] | None = None,
) -> csr_array:
    """Return a single O(nnz) permuted CSR ``[cnt_cols..., lab_cols...]`` with zero NaNs."""
    from scipy.sparse import hstack

    cnt_csr, lab_csr = _split_csr_cnt_lab(csr, unknown, dtype=dtype)
    if lab_csr is None:
        assert cnt_csr is not None
        return cnt_csr
    if cnt_csr is None:
        return lab_csr
    merged: csr_array = hstack([cnt_csr, lab_csr], format="csr")
    return merged


def _prepare_csr_lightgbm_zero_missing(features: Features) -> csr_array:
    """Return an O(nnz) permuted CSR ``[cnt_cols..., lab_cols...]`` with zero NaNs."""
    unknown = _absence_is_unknown(features)
    return _prepare_csr_lightgbm_zero_missing_slice(features.to_csr(), unknown)


def _prepare_csr_cached_zero_missing(features: Features, *, use_cache: bool = True) -> csr_array:
    """Return ``_prepare_csr_lightgbm_zero_missing(features)``, cached per thread in a CV fold."""
    if not use_cache:
        return _prepare_csr_lightgbm_zero_missing(features)
    prepared_cache: dict[tuple[int, int, int, str], tuple[csr_array, Features]] | None = getattr(
        _LIGHTGBM_CACHE, "prepared", None
    )
    if prepared_cache is None:
        return _prepare_csr_lightgbm_zero_missing(features)
    key = (id(features), features.n_rows, features.shape[1], "zm")
    cached = prepared_cache.get(key)
    if cached is not None and cached[1] is features:
        return cached[0]
    matrix = _prepare_csr_lightgbm_zero_missing(features)
    max_prepared = max(1, int(getattr(_LIGHTGBM_CACHE, "max_prepared", 16)))
    if key not in prepared_cache:
        while len(prepared_cache) >= max_prepared:
            prepared_cache.pop(next(iter(prepared_cache)))
    prepared_cache[key] = (matrix, features)
    return matrix


def _prepare_csr_lightgbm(features: Features) -> csr_array:
    """Return a sparse CSR array for LightGBM ``zero_as_missing=False``.

    - ``missing_means_zero=True`` columns keep implicit 0.0 sparse and strip explicit 0.0.
    - ``missing_means_zero=False`` columns materialize explicit ``NaN`` where absent.
    """
    unknown = _absence_is_unknown(features)
    dtype = "float32" if features.to_csr().data.dtype == np.float32 else "float64"
    return _prepare_csr_filled(
        features,
        fill_mask=unknown,
        drop_zero=~unknown,
        fill_value=math.nan,
        estimator_label="LightGBM",
        limit_subject="missing_means_zero=False",
        limit_fix="Reduce the number of measurement covariates or filter rare covariates.",
        dtype=dtype,
    )


def _prepare_csr_cached(features: Features, *, use_cache: bool = True) -> csr_array:
    """Return ``_prepare_csr_lightgbm(features)``, cached per thread in a CV fold."""
    if not use_cache:
        return _prepare_csr_lightgbm(features)
    prepared_cache: dict[tuple[int, int, int], tuple[csr_array, Features]] | None = getattr(
        _LIGHTGBM_CACHE, "prepared", None
    )
    if prepared_cache is None:
        return _prepare_csr_lightgbm(features)
    key = (id(features), features.n_rows, features.shape[1])
    cached = prepared_cache.get(key)
    if cached is not None and cached[1] is features:
        return cached[0]
    matrix = _prepare_csr_lightgbm(features)
    max_prepared = max(1, int(getattr(_LIGHTGBM_CACHE, "max_prepared", 16)))
    if key not in prepared_cache:
        while len(prepared_cache) >= max_prepared:
            prepared_cache.pop(next(iter(prepared_cache)))
    prepared_cache[key] = (matrix, features)
    return matrix


def _lgb_params_bytes(params: Mapping[str, Any]) -> bytes:
    """Format LightGBM parameter mapping as a UTF-8 C string."""
    parts: list[str] = []
    for key, val in params.items():
        if val is None:
            continue
        if isinstance(val, bool):
            parts.append(f"{key}={'true' if val else 'false'}")
        else:
            parts.append(f"{key}={val}")
    return " ".join(parts).encode("utf-8")


def _lgb_check_call(lib: Any, lgb_error: type[BaseException], ret: int) -> None:
    """Raise ``lgb_error`` with LightGBM's last error message when a C API call fails."""
    if ret != 0:
        raw_msg = lib.LGBM_GetLastError()
        text = (
            raw_msg.decode("utf-8", errors="replace")
            if isinstance(raw_msg, bytes)
            else str(raw_msg)
        )
        raise lgb_error(text)


def _lgb_create_handle_from_csr(
    lib: Any,
    lgb_error: type[BaseException],
    csr: csr_array,
    *,
    dataset_params: Mapping[str, Any],
    reference: Any | None = None,
) -> ctypes.c_void_p:
    """Create a raw LightGBM C-API Dataset handle directly from CSR array buffers."""
    indptr_arr = np.ascontiguousarray(csr.indptr, dtype=np.int64)
    indices_arr = np.ascontiguousarray(csr.indices, dtype=np.int32)
    data_arr, data_dtype = _lgb_csr_data_buffer(csr.data)
    params_bytes = _lgb_params_bytes(dataset_params)
    handle = ctypes.c_void_p()
    _lgb_check_call(
        lib,
        lgb_error,
        int(
            lib.LGBM_DatasetCreateFromCSR(
                indptr_arr.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_int(_C_API_DTYPE_INT64),
                indices_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                data_arr.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_int(data_dtype),
                ctypes.c_int64(indptr_arr.size),
                ctypes.c_int64(data_arr.size),
                ctypes.c_int64(csr.shape[1]),
                ctypes.c_char_p(params_bytes),
                None if reference is None else reference._handle,
                ctypes.byref(handle),
            )
        ),
    )
    return handle


def _lgb_dataset_from_csr(
    lgb: Any,
    csr: csr_array,
    *,
    label: NDArray[np.float32] | None,
    weight: NDArray[np.float32] | None = None,
    init_score: NDArray[np.float64] | None = None,
    reference: Any | None = None,
    dataset_params: Mapping[str, Any],
) -> Any:
    """Construct a LightGBM ``Dataset`` directly from CSR buffers without ``csr_matrix``."""
    lib = lgb.basic._LIB
    lgb_error = getattr(lgb.basic, "LightGBMError", RuntimeError)
    ds = lgb.Dataset(
        data=None,
        label=label,
        weight=weight,
        init_score=init_score,
        reference=reference,
        params=dict(dataset_params),
        free_raw_data=True,
    )
    handle = _lgb_create_handle_from_csr(
        lib, lgb_error, csr, dataset_params=dataset_params, reference=reference
    )
    # Attach handle immediately so Dataset.__del__ always frees C resources on error.
    ds._handle = handle
    if label is not None:
        ds.set_label(label)
    if weight is not None and not bool(np.all(weight == 1.0)):
        ds.set_weight(weight)
    elif reference is not None and reference.get_weight() is not None:
        # LGBM_DatasetCreateByReference pre-allocates an all-zero C++ weight buffer when
        # ``reference`` is weighted, and LightGBM's ``set_weight(ones)`` silently no-ops.
        ds.set_field("weight", None)
        ds.weight = None
    if init_score is not None:
        ds.set_init_score(init_score)
    ds.set_feature_name("auto")
    return ds


def _lgb_predict_csr(
    booster: Any,
    csr: csr_array,
    *,
    num_iteration: int,
    raw_score: bool = False,
) -> NDArray[np.float64]:
    """Run ``LGBM_BoosterPredictForCSR`` directly on CSR array buffers without ``csr_matrix``."""
    n_rows = int(csr.shape[0])
    if n_rows == 0:
        return np.empty(0, dtype=np.float64)
    models_per_iter = int(booster.num_model_per_iteration())
    if models_per_iter != 1:
        raise DataError(
            message(
                "LightGBM booster is not a single-output model.",
                f"Booster has {models_per_iter} models per iteration; expected 1.",
                "Load an unmodified binary or survival LightGBM model written by Model.save.",
                {"num_model_per_iteration": models_per_iter},
            )
        )
    lgb = _lightgbm()
    lib = lgb.basic._LIB
    lgb_error = getattr(lgb.basic, "LightGBMError", RuntimeError)
    predict_type = _C_API_PREDICT_RAW_SCORE if raw_score else _C_API_PREDICT_NORMAL
    expected_preds = ctypes.c_int64(0)
    probe_rows = n_rows if n_rows <= np.iinfo(np.int32).max else 1
    _lgb_check_call(
        lib,
        lgb_error,
        int(
            lib.LGBM_BoosterCalcNumPredict(
                booster._handle,
                ctypes.c_int(probe_rows),
                ctypes.c_int(predict_type),
                ctypes.c_int(0),
                ctypes.c_int(num_iteration),
                ctypes.byref(expected_preds),
            )
        ),
    )
    if int(expected_preds.value) != probe_rows:
        raise DataError(
            message(
                "LightGBM booster output size does not match single-output prediction.",
                f"Expected {probe_rows} predictions for {probe_rows} row(s), but booster "
                f"requires {int(expected_preds.value)}.",
                "Load an unmodified binary or survival LightGBM model written by Model.save.",
                {"expected": probe_rows, "actual": int(expected_preds.value)},
            )
        )
    indptr_arr = np.ascontiguousarray(csr.indptr, dtype=np.int64)
    indices_arr = np.ascontiguousarray(csr.indices, dtype=np.int32)
    data_arr, data_dtype = _lgb_csr_data_buffer(csr.data)
    out_num_preds = ctypes.c_int64(0)
    preds = np.empty(n_rows, dtype=np.float64)
    _lgb_check_call(
        lib,
        lgb_error,
        int(
            lib.LGBM_BoosterPredictForCSR(
                booster._handle,
                indptr_arr.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_int(_C_API_DTYPE_INT64),
                indices_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                data_arr.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_int(data_dtype),
                ctypes.c_int64(indptr_arr.size),
                ctypes.c_int64(data_arr.size),
                ctypes.c_int64(csr.shape[1]),
                ctypes.c_int(predict_type),
                ctypes.c_int(0),
                ctypes.c_int(num_iteration),
                ctypes.c_char_p(b""),
                ctypes.byref(out_num_preds),
                preds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        ),
    )
    if int(out_num_preds.value) != n_rows:
        raise DataError(
            message(
                "LightGBM returned an unexpected number of predictions.",
                f"Expected {n_rows} predictions for {n_rows} rows, got {int(out_num_preds.value)}.",
                "Load an unmodified LightGBM model written by Model.save.",
                {"expected": n_rows, "actual": int(out_num_preds.value)},
            )
        )
    return preds


def _build_streamed_lgb_dataset(
    lgb: Any,
    *,
    n_rows: int,
    n_cols: int,
    chunk_fn: Callable[[int, int], csr_array],
    sample_fn: Callable[[NDArray[np.int64]], csr_array],
    label: NDArray[np.float32],
    weight: NDArray[np.float32] | None = None,
    init_score: NDArray[np.float64] | None = None,
    dataset_params: Mapping[str, Any],
    reference: Any | None = None,
    chunk_rows: int = 16_384,
    n_dense_sample_cols: int = 0,
) -> Any:
    """Build a single unified ``lgb.Dataset`` by streaming prepared CSR chunks.

    Unlike horizontal ``add_features_from`` merging (which can misalign feature groups /
    bin mappers between train and validation datasets), this constructs one unified
    training dataset via ``LGBM_DatasetCreateFromSampledColumn`` and derives the
    validation dataset directly via ``LGBM_DatasetCreateByReference``, then pushes CSR
    row chunks via ``LGBM_DatasetPushRowsByCSR``. Original column order is preserved
    without ever materializing the full ``n_rows * n_lab_cols`` dense matrix.
    """
    lib = lgb.basic._LIB
    lgb_error = getattr(lgb.basic, "LightGBMError", RuntimeError)

    def _check(ret: int) -> None:
        _lgb_check_call(lib, lgb_error, ret)

    ds = lgb.Dataset(
        data=None,
        label=label,
        weight=weight,
        init_score=init_score,
        reference=reference,
        params=dict(dataset_params),
        free_raw_data=True,
    )
    params_bytes = _lgb_params_bytes(dataset_params)
    handle = ctypes.c_void_p()

    if reference is not None:
        _check(
            int(
                lib.LGBM_DatasetCreateByReference(
                    reference._handle,
                    ctypes.c_int64(n_rows),
                    ctypes.byref(handle),
                )
            )
        )
    else:
        default_sample = int(dataset_params.get("bin_construct_sample_cnt", 200_000))
        sample_cnt = min(n_rows, max(1, default_sample))
        if n_dense_sample_cols > 0:
            cap = max(50_000, _SAMPLE_MAX_CELLS // n_dense_sample_cols)
            sample_cnt = min(sample_cnt, cap)
        if sample_cnt >= n_rows:
            sample_rows = np.arange(n_rows, dtype=np.int64)
        else:
            seed = int(dataset_params.get("data_random_seed", 1))
            rng = np.random.default_rng(seed)
            sample_rows = np.sort(rng.choice(n_rows, size=sample_cnt, replace=False)).astype(
                np.int64
            )
        n_samp = int(sample_rows.size)
        col_vals: list[list[NDArray[np.float64]]] = [[] for _ in range(n_cols)]
        col_idxs: list[list[NDArray[np.int32]]] = [[] for _ in range(n_cols)]
        for s0 in range(0, n_samp, chunk_rows):
            s1 = min(s0 + chunk_rows, n_samp)
            csc = sample_fn(sample_rows[s0:s1]).tocsc()
            indptr = csc.indptr
            active = np.flatnonzero(np.diff(indptr))
            c_data = csc.data
            c_indices = csc.indices
            for j in active.tolist():
                p0 = int(indptr[j])
                p1 = int(indptr[j + 1])
                vals = c_data[p0:p1].astype(np.float64, copy=False)
                ridx = c_indices[p0:p1].astype(np.int32, copy=False) + np.int32(s0)
                keep = (np.abs(vals) > 1e-35) | np.isnan(vals)
                if not bool(np.all(keep)):
                    vals = vals[keep]
                    ridx = ridx[keep]
                if vals.size:
                    col_vals[j].append(vals)
                    col_idxs[j].append(ridx)

        empty_f64 = np.empty(0, dtype=np.float64)
        empty_i32 = np.empty(0, dtype=np.int32)
        sample_col_ptr = (ctypes.POINTER(ctypes.c_double) * n_cols)()
        indices_col_ptr = (ctypes.POINTER(ctypes.c_int32) * n_cols)()
        num_per_col = np.empty(n_cols, dtype=np.int32)
        holders: list[tuple[NDArray[np.float64], NDArray[np.int32]]] = []
        for j in range(n_cols):
            v_list = col_vals[j]
            if v_list:
                i_list = col_idxs[j]
                d_arr = np.ascontiguousarray(
                    np.concatenate(v_list) if len(v_list) > 1 else v_list[0],
                    dtype=np.float64,
                )
                i_arr = np.ascontiguousarray(
                    np.concatenate(i_list) if len(i_list) > 1 else i_list[0],
                    dtype=np.int32,
                )
                num_per_col[j] = i_arr.size
                holders.append((d_arr, i_arr))
                sample_col_ptr[j] = d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                indices_col_ptr[j] = i_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            else:
                num_per_col[j] = 0
                sample_col_ptr[j] = empty_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                indices_col_ptr[j] = empty_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        col_vals.clear()
        col_idxs.clear()
        _check(
            int(
                lib.LGBM_DatasetCreateFromSampledColumn(
                    sample_col_ptr,
                    indices_col_ptr,
                    ctypes.c_int32(n_cols),
                    num_per_col.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.c_int32(n_samp),
                    ctypes.c_int32(n_rows),
                    ctypes.c_int64(n_rows),
                    ctypes.c_char_p(params_bytes),
                    ctypes.byref(handle),
                )
            )
        )
        del holders

    # Attach handle immediately so Dataset.__del__ always frees C resources if pushing fails.
    ds._handle = handle
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        csr = chunk_fn(r0, r1)
        indptr_arr = np.ascontiguousarray(csr.indptr, dtype=np.int64)
        indices_arr = np.ascontiguousarray(csr.indices, dtype=np.int32)
        data_arr, data_dtype = _lgb_csr_data_buffer(csr.data)
        _check(
            int(
                lib.LGBM_DatasetPushRowsByCSR(
                    ds._handle,
                    indptr_arr.ctypes.data_as(ctypes.c_void_p),
                    ctypes.c_int(_C_API_DTYPE_INT64),
                    indices_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    data_arr.ctypes.data_as(ctypes.c_void_p),
                    ctypes.c_int(data_dtype),
                    ctypes.c_int64(indptr_arr.size),
                    ctypes.c_int64(data_arr.size),
                    ctypes.c_int64(n_cols),
                    ctypes.c_int64(r0),
                )
            )
        )
    if label is not None:
        ds.set_label(label)
    if weight is not None and not bool(np.all(weight == 1.0)):
        ds.set_weight(weight)
    elif reference is not None and reference.get_weight() is not None:
        # LGBM_DatasetCreateByReference pre-allocates an all-zero C++ weight buffer when
        # ``reference`` is weighted, and LightGBM's ``set_weight(ones)`` silently no-ops.
        ds.set_field("weight", None)
        ds.weight = None
    if init_score is not None:
        ds.set_init_score(init_score)
    ds.set_feature_name("auto")
    return ds


def _build_lightgbm_datasets(
    lgb: Any,
    train_features: Features,
    train_label: NDArray[np.float32],
    val_features: Features | None,
    val_label: NDArray[np.float32] | None,
    *,
    dataset_params: Mapping[str, Any],
    train_weight: NDArray[np.float32] | None = None,
    train_init_score: NDArray[np.float64] | None = None,
    val_weight: NDArray[np.float32] | None = None,
    val_init_score: NDArray[np.float64] | None = None,
) -> tuple[Any, Any | None, NDArray[np.int64] | None]:
    """Build O(nnz) LightGBM train/val datasets with zero NaN materialization.

    Uses per-feature ``missing_type`` via ``LGBM_DatasetAddFeaturesFrom``:
    - ``cnt_cols`` (``missing_means_zero=True``): ``zero_as_missing=False``
    - ``lab_cols`` (``missing_means_zero=False``): ``zero_as_missing=True`` with
      explicitly observed ``|v| <= 1e-35`` readings shifted to ``1e-30``.
    Validation is then constructed in a single call with ``reference=dtrain`` so
    post-merge EFB feature groups and per-feature missing types align identically.
    """
    unknown = _absence_is_unknown(train_features)
    if val_features is not None and not np.array_equal(_absence_is_unknown(val_features), unknown):
        raise DataError(
            message(
                "The validation missing_means_zero flags do not match training.",
                "LightGBM requires identical missing_means_zero semantics on training and "
                "validation features.",
                "Apply the same covariate reference and preprocessing to training and validation.",
                int(np.count_nonzero(_absence_is_unknown(val_features) != unknown)),
            )
        )
    cnt_cols = np.flatnonzero(~unknown)
    lab_cols = np.flatnonzero(unknown)
    train_cnt, train_lab = _split_csr_cnt_lab(train_features.to_csr(), unknown)

    if lab_cols.size == 0:
        assert train_cnt is not None
        cnt_params = {**dataset_params, "zero_as_missing": False}
        dtrain = _lgb_dataset_from_csr(
            lgb,
            train_cnt,
            label=train_label,
            weight=train_weight,
            init_score=train_init_score,
            dataset_params=cnt_params,
        )
        dval = (
            _lgb_dataset_from_csr(
                lgb,
                _prepare_csr_lightgbm_zero_missing(val_features),
                label=val_label,
                weight=val_weight,
                init_score=val_init_score,
                reference=dtrain,
                dataset_params=cnt_params,
            )
            if val_features is not None
            else None
        )
        return dtrain, dval, None

    if cnt_cols.size == 0:
        assert train_lab is not None
        lab_params = {**dataset_params, "zero_as_missing": True}
        dtrain = _lgb_dataset_from_csr(
            lgb,
            train_lab,
            label=train_label,
            weight=train_weight,
            init_score=train_init_score,
            dataset_params=lab_params,
        )
        dval = (
            _lgb_dataset_from_csr(
                lgb,
                _prepare_csr_lightgbm_zero_missing(val_features),
                label=val_label,
                weight=val_weight,
                init_score=val_init_score,
                reference=dtrain,
                dataset_params=lab_params,
            )
            if val_features is not None
            else None
        )
        return dtrain, dval, None

    assert train_cnt is not None and train_lab is not None
    lib = lgb.basic._LIB
    lgb_error = getattr(lgb.basic, "LightGBMError", RuntimeError)
    cnt_params = {**dataset_params, "zero_as_missing": False}
    lab_params = {**dataset_params, "zero_as_missing": True}

    dtrain = _lgb_dataset_from_csr(
        lgb,
        train_cnt,
        label=None,
        weight=None,
        init_score=None,
        dataset_params=cnt_params,
    )
    lab_handle = _lgb_create_handle_from_csr(lib, lgb_error, train_lab, dataset_params=lab_params)
    try:
        _lgb_check_call(
            lib,
            lgb_error,
            int(lib.LGBM_DatasetAddFeaturesFrom(dtrain._handle, lab_handle)),
        )
    finally:
        lib.LGBM_DatasetFree(lab_handle)

    if train_label is not None:
        dtrain.set_label(train_label)
    if train_weight is not None:
        dtrain.set_weight(train_weight)
    if train_init_score is not None:
        dtrain.set_init_score(train_init_score)
    dtrain.set_feature_name("auto")

    dval = None
    if val_features is not None:
        dval = _lgb_dataset_from_csr(
            lgb,
            _prepare_csr_lightgbm_zero_missing(val_features),
            label=val_label,
            weight=val_weight,
            init_score=val_init_score,
            reference=dtrain,
            dataset_params=cnt_params,
        )
    feature_perm = np.concatenate([cnt_cols, lab_cols]).astype(np.int64, copy=False)
    return dtrain, dval, feature_perm


def _validate_zero_missing_layout(
    features: Features,
    *,
    feature_perm: NDArray[np.int64] | None,
    n_count_features: int | None,
) -> None:
    """Ensure incoming ``missing_means_zero`` flags match the fitted zero-as-missing layout."""
    got_unknown = _absence_is_unknown(features)
    n_cols = features.shape[1]
    if feature_perm is None:
        if not bool(np.all(got_unknown)):
            raise DataError(
                message(
                    "LightGBM prediction features have mismatched missing_means_zero flags.",
                    "This model was fitted with all covariates treated as missing_means_zero=False "
                    "(zero_as_missing_labs=True), but incoming features mark some columns as "
                    "missing_means_zero=True.",
                    "Pass features built with the same covariate reference as training, or call "
                    "predict(model, data).",
                    int(np.count_nonzero(~got_unknown)),
                )
            )
        return
    if feature_perm.shape != (n_cols,):
        raise DataError(
            message(
                "LightGBM feature permutation length disagrees with the input covariates.",
                f"Expected {feature_perm.size} covariates, got {n_cols}.",
                "Load an unmodified LightGBM model written by Model.save.",
                (int(feature_perm.size), n_cols),
            )
        )
    if n_count_features is not None:
        expected_unknown = np.zeros(n_cols, dtype=np.bool_)
        expected_unknown[feature_perm[n_count_features:]] = True
        if not np.array_equal(got_unknown, expected_unknown):
            raise DataError(
                message(
                    "LightGBM prediction features have mismatched missing_means_zero flags.",
                    "Each column's missing_means_zero flag must match training so count and "
                    "measurement columns route to the exact fitted tree splits.",
                    "Pass features built with the same covariate reference as training, or call "
                    "predict(model, data).",
                    int(np.count_nonzero(got_unknown != expected_unknown)),
                )
            )
        return
    got_cnt = np.flatnonzero(~got_unknown)
    got_lab = np.flatnonzero(got_unknown)
    got_perm = np.concatenate([got_cnt, got_lab]).astype(np.int64, copy=False)
    if got_lab.size == 0 or not np.array_equal(got_perm, feature_perm):
        raise DataError(
            message(
                "LightGBM prediction features have mismatched missing_means_zero flags.",
                "The incoming missing_means_zero layout disagrees with the fitted zero-as-missing "
                "column permutation.",
                "Pass features built with the same covariate reference as training, or call "
                "predict(model, data).",
                int(np.count_nonzero(got_perm != feature_perm)),
            )
        )


def _lightgbm_predict_rows(
    booster: Any,
    features: Features,
    *,
    n_trees: int,
    feature_perm: NDArray[np.int64] | None = None,
    raw_score: bool = False,
    zero_as_missing_labs: bool = False,
    n_count_features: int | None = None,
    use_cache: bool = True,
) -> NDArray[np.float64]:
    """Run LightGBM prediction in O(nnz) under zero-as-missing labs (or legacy NaN fallback)."""
    if n_trees == 0:
        if raw_score:
            return np.zeros(features.n_rows, dtype=np.float64)
        return np.full(features.n_rows, 0.5, dtype=np.float64)
    if zero_as_missing_labs:
        _validate_zero_missing_layout(
            features,
            feature_perm=feature_perm,
            n_count_features=n_count_features,
        )
        prepared = _prepare_csr_cached_zero_missing(features, use_cache=use_cache)
        return _lgb_predict_csr(
            booster,
            prepared,
            num_iteration=n_trees,
            raw_score=raw_score,
        )
    unknown = _absence_is_unknown(features)
    fill_cols = np.flatnonzero(unknown)
    if fill_cols.size > _MAX_DENSE_ZERO_COLUMNS:
        raise DataError(
            message(
                f"Too many missing_means_zero=False covariate columns ({fill_cols.size}).",
                f"LightGBM numeric missingness handling is capped at "
                f"{_MAX_DENSE_ZERO_COLUMNS} columns.",
                "Reduce the number of measurement summary covariates or filter rare covariates.",
                {"columns": int(fill_cols.size)},
            )
        )
    if (
        feature_perm is None
        and int(features.n_rows) * int(fill_cols.size) <= _MAX_DENSE_ZERO_ELEMENTS
    ):
        prepared = _prepare_csr_cached(features, use_cache=use_cache)
        return _lgb_predict_csr(
            booster,
            prepared,
            num_iteration=n_trees,
            raw_score=raw_score,
        )
    chunk_rows = max(1, min(65_536, _MAX_DENSE_ZERO_ELEMENTS // max(1, int(fill_cols.size))))
    mat = features.to_csr()
    chunk_dtype: Literal["float32", "float64"] = (
        "float32" if mat.data.dtype == np.float32 else "float64"
    )
    out = np.empty(features.n_rows, dtype=np.float64)
    for start in range(0, features.n_rows, chunk_rows):
        end = min(start + chunk_rows, features.n_rows)
        chunk = _prepare_csr_slice(
            mat[start:end],
            fill_mask=unknown,
            drop_zero=~unknown,
            fill_value=math.nan,
            estimator_label="LightGBM",
            dtype=chunk_dtype,
        )
        if feature_perm is not None:
            chunk = chunk[:, feature_perm]
        out[start:end] = _lgb_predict_csr(
            booster,
            chunk,
            num_iteration=n_trees,
            raw_score=raw_score,
        )
    return out


def _lightgbm() -> Any:
    try:
        import lightgbm as lgb
    except ImportError as error:
        raise MissingDependencyError(
            message(
                "The LightGBM package is not installed.",
                "LightGBM is fitted by lightgbm.",
                'Install it with: pip install "prognos[lightgbm]".',
                "import lightgbm",
            )
        ) from error
    return lgb


class LightGBMFitted(FittedEstimator):
    """Fitted state of a `LightGBM` model (single booster or bagged + Platt ensemble)."""

    __slots__ = (
        "_best_rounds",
        "_booster",
        "_boosters",
        "_constant_risk",
        "_covariate_ids",
        "_feature_perm",
        "_fold_n_trees",
        "_n_cnt_features",
        "_n_trees",
        "_platt",
        "_zero_as_missing_labs",
    )

    def __init__(
        self,
        booster: Any | None,
        *,
        covariate_ids: Sequence[int] | NDArray[np.int64],
        n_trees: int,
        best_rounds: int | None = None,
        constant_risk: float | None = None,
        feature_perm: NDArray[np.int64] | None = None,
        zero_as_missing_labs: bool = False,
        n_count_features: int | None = None,
        boosters: Sequence[Any] | None = None,
        fold_n_trees: Sequence[int] | None = None,
        platt: tuple[float, float] | None = None,
    ) -> None:
        if boosters is not None:
            self._boosters: tuple[Any, ...] = tuple(boosters)
            self._booster = self._boosters[0] if self._boosters else None
        else:
            self._booster = booster
            self._boosters = (booster,) if booster is not None else ()
        if fold_n_trees is not None:
            self._fold_n_trees: tuple[int, ...] = tuple(int(t) for t in fold_n_trees)
        elif self._boosters:
            self._fold_n_trees = (int(n_trees),) * len(self._boosters)
        else:
            self._fold_n_trees = ()
        self._covariate_ids = np.asarray(covariate_ids, dtype=np.int64)
        self._covariate_ids.flags.writeable = False
        self._n_trees = int(n_trees)
        self._best_rounds = best_rounds
        self._constant_risk = constant_risk
        if feature_perm is not None:
            perm = np.asarray(feature_perm, dtype=np.int64).copy()
            perm.flags.writeable = False
            self._feature_perm: NDArray[np.int64] | None = perm
        else:
            self._feature_perm = None
        self._zero_as_missing_labs = bool(zero_as_missing_labs)
        if n_count_features is not None:
            self._n_cnt_features: int | None = int(n_count_features)
        elif self._zero_as_missing_labs and self._feature_perm is None:
            self._n_cnt_features = 0
        else:
            self._n_cnt_features = None
        self._platt = None if platt is None else (float(platt[0]), float(platt[1]))

    @property
    def best_rounds(self) -> int | None:
        """Best number of trees chosen by early stopping on the validation set, if any."""
        return self._best_rounds

    @property
    def n_trees(self) -> int:
        """Number of trees used when predicting (median across folds when bagged)."""
        return self._n_trees

    @property
    def n_bags(self) -> int:
        """Number of bagged boosters in this fitted ensemble."""
        return len(self._boosters)

    @property
    def platt_calibration(self) -> tuple[float, float] | None:
        """Fitted Platt ``(intercept, slope)`` on averaged margins, or ``None``."""
        return self._platt

    def predict_margin(self, features: Features, *, use_cache: bool = True) -> NDArray[np.float64]:
        """Return log-odds margin predictions (Platt-calibrated when enabled)."""
        _validate_tree_predict(features, self._covariate_ids, estimator_name="LightGBM")
        if features.n_rows == 0:
            return np.empty(0, dtype=np.float64)
        if self._constant_risk is not None:
            p = min(max(self._constant_risk, 1e-12), 1.0 - 1e-12)
            return np.full(features.n_rows, math.log(p / (1.0 - p)), dtype=np.float64)
        if not self._boosters or self._n_trees == 0:
            return np.zeros(features.n_rows, dtype=np.float64)
        if len(self._boosters) == 1:
            margin = _lightgbm_predict_rows(
                self._boosters[0],
                features,
                n_trees=self._fold_n_trees[0],
                feature_perm=self._feature_perm,
                raw_score=True,
                zero_as_missing_labs=self._zero_as_missing_labs,
                n_count_features=self._n_cnt_features,
                use_cache=use_cache,
            )
        else:
            margin = np.zeros(features.n_rows, dtype=np.float64)
            scale = 1.0 / len(self._boosters)
            for booster, nt in zip(self._boosters, self._fold_n_trees, strict=True):
                if nt > 0:
                    margin += (
                        _lightgbm_predict_rows(
                            booster,
                            features,
                            n_trees=nt,
                            feature_perm=self._feature_perm,
                            raw_score=True,
                            zero_as_missing_labs=self._zero_as_missing_labs,
                            n_count_features=self._n_cnt_features,
                            use_cache=use_cache,
                        )
                        * scale
                    )
        if self._platt is not None:
            a, b = self._platt
            margin = a + b * margin
        return margin

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        """Return the predicted risk for each row, in order."""
        _validate_tree_predict(features, self._covariate_ids, estimator_name="LightGBM")
        if features.n_rows == 0:
            return np.empty(0, dtype=np.float64)
        if self._constant_risk is not None:
            return np.full(features.n_rows, self._constant_risk, dtype=np.float64)
        if not self._boosters or self._n_trees == 0:
            return np.full(features.n_rows, 0.5, dtype=np.float64)
        if len(self._boosters) == 1 and self._platt is None:
            predicted = _lightgbm_predict_rows(
                self._boosters[0],
                features,
                n_trees=self._fold_n_trees[0],
                feature_perm=self._feature_perm,
                zero_as_missing_labs=self._zero_as_missing_labs,
                n_count_features=self._n_cnt_features,
            )
        else:
            predicted = _sigmoid_margin(self.predict_margin(features))
        return _check_predicted_risks(
            predicted,
            features.n_rows,
            backend_name="LightGBM",
            estimator_name="LightGBM",
        )

    def importance(self) -> Mapping[int, float]:
        """Return ``covariate_id -> total_gain`` (averaged across bags when bagged)."""
        if not self._boosters or self._n_trees == 0:
            return {}
        ordered_ids = (
            self._covariate_ids[self._feature_perm]
            if self._feature_perm is not None
            else self._covariate_ids
        )
        out: dict[int, float] = {}
        inv_bags = 1.0 / len(self._boosters)
        for booster, nt in zip(self._boosters, self._fold_n_trees, strict=True):
            if nt <= 0:
                continue
            gains = booster.feature_importance(importance_type="gain", iteration=nt)
            for cid, raw in zip(ordered_ids.tolist(), gains.tolist(), strict=True):
                value = float(raw)
                if value != 0.0 and math.isfinite(value):
                    key = int(cid)
                    out[key] = out.get(key, 0.0) + value * inv_bags
        return out

    def save(self, directory: str | os.PathLike[str]) -> None:
        """Write the fitted LightGBM model(s) and covariate ids without pickle."""
        target = Path(directory)
        _save_tree_covariates(target, self._covariate_ids)
        version: str | None = None
        if self._boosters and self._n_trees > 0:
            lgb = _lightgbm()
            version = str(lgb.__version__)
            if len(self._boosters) == 1:
                self._boosters[0].save_model(
                    str(target / "model.txt"), num_iteration=self._fold_n_trees[0]
                )
            else:
                for idx, (booster, nt) in enumerate(
                    zip(self._boosters, self._fold_n_trees, strict=True)
                ):
                    booster.save_model(str(target / f"model_{idx}.txt"), num_iteration=nt)
        payload: dict[str, Any] = {
            "format": _FORMAT,
            "n_features": int(self._covariate_ids.size),
            "n_trees": self._n_trees,
            "constant_risk": self._constant_risk,
            "lightgbm_version": version,
        }
        if len(self._boosters) > 1:
            payload["n_bags"] = len(self._boosters)
            payload["fold_n_trees"] = list(self._fold_n_trees)
        if self._platt is not None:
            payload["platt"] = [float(self._platt[0]), float(self._platt[1])]
        if self._feature_perm is not None:
            payload["feature_permutation"] = [int(i) for i in self._feature_perm.tolist()]
        if self._zero_as_missing_labs:
            payload["zero_as_missing_labs"] = True
            if self._feature_perm is not None and self._n_cnt_features is not None:
                payload["n_count_features"] = int(self._n_cnt_features)
        (target / "estimator.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def _binary_logloss_from_margin(margin: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    clipped = np.clip(margin, -50.0, 50.0)
    return float(np.mean(np.logaddexp(0.0, clipped) - y * clipped))


def _fit_single_lightgbm(
    spec: LightGBM,
    training: TrainingData,
    *,
    covariate_ids: NDArray[np.int64],
    min_child_weight: float,
    train_init_score: NDArray[np.float64] | None = None,
    val_init_score: NDArray[np.float64] | None = None,
    allow_zero_trees: bool = False,
    use_cache: bool = True,
) -> LightGBMFitted:
    """Fit a single binary LightGBM booster (used inside CV folds, bags, and unbagged fits)."""
    assert not isinstance(spec.n_trees, Search)
    assert not isinstance(spec.num_leaves, Search)
    assert not isinstance(spec.max_depth, Search)
    assert not isinstance(spec.learning_rate, Search)
    assert not isinstance(spec.min_child_samples, Search)
    assert not isinstance(spec.reg_lambda, Search)
    assert not isinstance(spec.subsample, Search)
    assert not isinstance(spec.colsample_bytree, Search)

    lgb = _lightgbm()
    nthread = int(training.threads)
    _warn_if_omp_throttled(nthread, check_omp_num_threads=False, backend="LightGBM")
    has_val = training.validation is not None and training.validation.features.n_rows > 0
    val = training.validation if has_val else None
    seed32 = int(training.seed % (2**31 - 1))
    max_bin = int(spec.max_bin)
    pre_filter, pre_filter_mcs = (
        _resolve_lgb_pre_filter(int(spec.min_child_samples))
        if use_cache
        else (True, int(spec.min_child_samples))
    )
    use_sparse = (training.features.n_rows * training.features.shape[1]) > _SPARSE_CELL_THRESHOLD
    dataset_params: dict[str, Any] = {
        "zero_as_missing": False,
        "feature_pre_filter": pre_filter,
        "max_bin": max_bin,
        "is_enable_sparse": use_sparse,
        "force_row_wise": True,
        "deterministic": True,
        "data_random_seed": seed32,
        "num_threads": nthread,
        "verbose": -1,
    }
    if pre_filter and pre_filter_mcs is not None:
        dataset_params["min_data_in_leaf"] = pre_filter_mcs
    allow_cache = use_cache and train_init_score is None and val_init_score is None
    cache: dict[Any, Any] | None = (
        getattr(_LIGHTGBM_CACHE, "entries", None) if allow_cache else None
    )
    max_entries = int(getattr(_LIGHTGBM_CACHE, "max_entries", 8))
    cache_key = (
        id(training.features),
        id(val.features) if val is not None else None,
        nthread,
        seed32,
        max_bin,
        pre_filter,
        pre_filter_mcs,
    )
    cached = None if cache is None else cache.get(cache_key)
    if (
        cached is not None
        and cached[2] is training.features
        and cached[3] is (val.features if val is not None else None)
    ):
        dtrain, dval, feature_perm = cached[0], cached[1], cached[4]
    else:
        dtrain, dval, feature_perm = _build_lightgbm_datasets(
            lgb,
            training.features,
            training.outcome.astype(np.float32),
            val.features if val is not None else None,
            val.outcome.astype(np.float32) if val is not None else None,
            dataset_params=dataset_params,
            train_init_score=train_init_score,
            val_init_score=None if val is None else val_init_score,
        )
        if cache is not None:
            while len(cache) >= max_entries:
                cache.pop(next(iter(cache)))
            cache[cache_key] = (
                dtrain,
                dval,
                training.features,
                val.features if val is not None else None,
                feature_perm,
            )

    unknown = _absence_is_unknown(training.features)
    zero_as_missing_labs = bool(np.any(unknown))
    n_count_features: int | None = int(np.count_nonzero(~unknown)) if zero_as_missing_labs else None
    train_zero_as_missing = bool(dtrain.params.get("zero_as_missing", False))
    subsample = float(spec.subsample)
    train_dataset_params = {k: v for k, v in dataset_params.items() if k != "min_data_in_leaf"}
    train_dataset_params["zero_as_missing"] = train_zero_as_missing
    params = {
        **train_dataset_params,
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "num_leaves": int(spec.num_leaves),
        "max_depth": -1 if spec.max_depth is None else int(spec.max_depth),
        "learning_rate": float(spec.learning_rate),
        "min_child_samples": int(spec.min_child_samples),
        "min_sum_hessian_in_leaf": float(min_child_weight),
        "lambda_l2": float(spec.reg_lambda),
        "bagging_fraction": subsample,
        "bagging_freq": 1 if subsample < 1.0 else 0,
        "feature_fraction": float(spec.colsample_bytree),
        "seed": seed32,
        "feature_fraction_seed": seed32,
        "bagging_seed": seed32,
    }
    num_rounds = int(spec.n_trees)
    if num_rounds == 0 and allow_zero_trees:
        return LightGBMFitted(
            None,
            covariate_ids=covariate_ids,
            n_trees=0,
            best_rounds=0 if dval is not None else None,
            feature_perm=feature_perm,
            zero_as_missing_labs=zero_as_missing_labs,
            n_count_features=n_count_features,
        )
    if dval is not None:
        evals_result: dict[str, dict[str, list[float]]] = {}
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=num_rounds,
            valid_sets=[dval],
            valid_names=["val"],
            callbacks=[
                lgb.early_stopping(int(spec.early_stopping_rounds), verbose=False),
                lgb.record_evaluation(evals_result),
            ],
        )
        best_rounds = int(booster.best_iteration)
        if best_rounds <= 0:
            best_rounds = num_rounds
        best_rounds = max(1, best_rounds)
        if allow_zero_trees and val is not None and val_init_score is not None:
            zero_loss = _binary_logloss_from_margin(
                np.asarray(val_init_score, dtype=np.float64),
                val.outcome.astype(np.float64),
            )
            val_losses = evals_result.get("val", {}).get("binary_logloss", [])
            best_tree_loss = (
                float(val_losses[best_rounds - 1])
                if best_rounds - 1 < len(val_losses)
                else float("inf")
            )
            if zero_loss <= best_tree_loss:
                return LightGBMFitted(
                    None,
                    covariate_ids=covariate_ids,
                    n_trees=0,
                    best_rounds=0,
                    feature_perm=feature_perm,
                    zero_as_missing_labs=zero_as_missing_labs,
                    n_count_features=n_count_features,
                )
        return LightGBMFitted(
            booster,
            covariate_ids=covariate_ids,
            n_trees=best_rounds,
            best_rounds=best_rounds,
            feature_perm=feature_perm,
            zero_as_missing_labs=zero_as_missing_labs,
            n_count_features=n_count_features,
        )

    booster = lgb.train(params, dtrain, num_boost_round=num_rounds)
    return LightGBMFitted(
        booster,
        covariate_ids=covariate_ids,
        n_trees=num_rounds,
        best_rounds=None,
        feature_perm=feature_perm,
        zero_as_missing_labs=zero_as_missing_labs,
        n_count_features=n_count_features,
    )


def fit_lightgbm(
    spec: LightGBM,
    training: TrainingData,
    *,
    train_init_score: NDArray[np.float64] | None = None,
    val_init_score: NDArray[np.float64] | None = None,
    allow_zero_trees: bool = False,
) -> LightGBMFitted:
    """Fit a binary LightGBM model on sparse covariates.

    When ``training.validation`` is provided (during hyperparameter search / CV) or when
    ``train_init_score`` is supplied (residual boosting) or ``spec.bagging_folds == 1``,
    fits a single booster. Otherwise fits a person-grouped stratified
    ``spec.bagging_folds`` bagged ensemble with nested early stopping per bag and optional
    2-parameter out-of-fold Platt recalibration (``spec.calibrate == "platt"``).
    """
    covariate_ids = _validate_tree_training(
        spec,
        training,
        estimator_name="LightGBM",
        param_names=(
            "n_trees",
            "num_leaves",
            "max_depth",
            "learning_rate",
            "min_child_samples",
            "min_child_weight",
            "reg_lambda",
            "subsample",
            "colsample_bytree",
        ),
    )
    train_init_arr, val_init_arr = _validate_residual_margins(
        training,
        train_init_score,
        val_init_score,
        train_name="train_init_score",
        val_name="val_init_score",
        estimator_name="LightGBM",
    )
    assert not isinstance(spec.min_child_weight, Search)
    if covariate_ids.size == 0:
        has_val = training.validation is not None and training.validation.features.n_rows > 0
        return LightGBMFitted(
            None,
            covariate_ids=covariate_ids,
            n_trees=0 if allow_zero_trees else 1,
            best_rounds=(0 if allow_zero_trees else 1) if has_val else None,
            constant_risk=None if allow_zero_trees else float(np.mean(training.outcome)),
        )

    has_val = training.validation is not None and training.validation.features.n_rows > 0
    if has_val or train_init_arr is not None or spec.bagging_folds < 2:
        mcw = _resolve_min_child_weight(spec.min_child_weight, training.outcome)
        return _fit_single_lightgbm(
            spec,
            training,
            covariate_ids=covariate_ids,
            min_child_weight=mcw,
            train_init_score=train_init_arr,
            val_init_score=val_init_arr,
            allow_zero_trees=allow_zero_trees,
            use_cache=True,
        )

    folds = _person_stratified_bag_folds(
        training.outcome,
        training.person_ids,
        spec.bagging_folds,
        derive_seed(training.seed, "lightgbm.bag.folds"),
    )
    if not folds:
        mcw = _resolve_min_child_weight(spec.min_child_weight, training.outcome)
        return _fit_single_lightgbm(
            spec,
            training,
            covariate_ids=covariate_ids,
            min_child_weight=mcw,
            use_cache=False,
        )

    oof_margin = np.empty(training.features.n_rows, dtype=np.float64)
    boosters: list[Any] = []
    fold_trees: list[int] = []
    feature_perm: NDArray[np.int64] | None = None
    zero_as_missing_labs = False
    n_count_features: int | None = None
    for k, (tr_idx, val_idx) in enumerate(folds):
        y_bag = training.outcome[tr_idx]
        d_bag = training.days_at_risk[tr_idx]
        p_bag = None if training.person_ids is None else training.person_ids[tr_idx]
        es_tr, es_va = _person_stratified_es_split(
            y_bag,
            p_bag,
            0.1,
            derive_seed(training.seed, f"lightgbm.bag.{k}.es"),
        )
        bag_seed = derive_seed(training.seed, f"lightgbm.bag.{k}.fit")
        if es_va.size > 0:
            tr_rows = tr_idx[es_tr]
            va_rows = tr_idx[es_va]
            val_td = TrainingData(
                features=_take_feature_rows(training.features, va_rows),
                outcome=training.outcome[va_rows],
                days_at_risk=training.days_at_risk[va_rows],
                validation=None,
                seed=bag_seed,
                threads=training.threads,
                outcome_type=training.outcome_type,
            )
            bag_td = TrainingData(
                features=_take_feature_rows(training.features, tr_rows),
                outcome=training.outcome[tr_rows],
                days_at_risk=training.days_at_risk[tr_rows],
                validation=val_td,
                seed=bag_seed,
                threads=training.threads,
                outcome_type=training.outcome_type,
            )
        else:
            bag_td = TrainingData(
                features=_take_feature_rows(training.features, tr_idx),
                outcome=y_bag,
                days_at_risk=d_bag,
                validation=None,
                seed=bag_seed,
                threads=training.threads,
                outcome_type=training.outcome_type,
            )
        mcw_k = _resolve_min_child_weight(spec.min_child_weight, bag_td.outcome)
        fitted_bag = _fit_single_lightgbm(
            spec,
            bag_td,
            covariate_ids=covariate_ids,
            min_child_weight=mcw_k,
            use_cache=False,
        )
        del bag_td
        oof_features = _take_feature_rows(training.features, val_idx)
        oof_margin[val_idx] = fitted_bag.predict_margin(oof_features, use_cache=False)
        del oof_features
        if k == 0:
            feature_perm = fitted_bag._feature_perm
            zero_as_missing_labs = fitted_bag._zero_as_missing_labs
            n_count_features = fitted_bag._n_cnt_features
        assert fitted_bag._booster is not None
        boosters.append(fitted_bag._booster)
        fold_trees.append(fitted_bag.n_trees)

    platt = _fit_platt_2param(oof_margin, training.outcome) if spec.calibrate == "platt" else None
    median_trees = max(1, round(float(np.median(fold_trees))))
    return LightGBMFitted(
        boosters[0],
        boosters=tuple(boosters),
        fold_n_trees=tuple(fold_trees),
        covariate_ids=covariate_ids,
        n_trees=median_trees,
        best_rounds=None,
        feature_perm=feature_perm,
        zero_as_missing_labs=zero_as_missing_labs,
        n_count_features=n_count_features,
        platt=platt,
    )


def _load_one_lgb_booster(
    lgb: Any,
    lgb_error: type[BaseException],
    model_file: Path,
    *,
    n_feat: int,
    declared_trees: int,
) -> Any:
    if not model_file.is_file():
        raise DataError(
            message(
                f"The saved LightGBM directory has no {model_file.name}.",
                f"The fitted LightGBM trees are stored in {model_file.name}.",
                "Copy the whole saved model directory together.",
                str(model_file),
            )
        )
    try:
        booster = lgb.Booster(model_file=str(model_file))
    except (OSError, ValueError, TypeError, RuntimeError, lgb_error) as error:
        raise DataError(
            message(
                f"The saved LightGBM {model_file.name} could not be loaded.",
                f"LightGBM raised {type(error).__name__}: {error}",
                "Save the model again with Model.save and copy the whole directory.",
                str(model_file),
            )
        ) from error
    models_per_iter = int(booster.num_model_per_iteration())
    if models_per_iter != 1:
        raise DataError(
            message(
                "The saved LightGBM model is not a single-output binary booster.",
                f"{model_file.name} has {models_per_iter} models per iteration; expected 1.",
                "Load an unmodified binary LightGBM model written by Model.save.",
                {"num_model_per_iteration": models_per_iter},
            )
        )
    if int(booster.num_feature()) != n_feat:
        raise DataError(
            message(
                "The saved LightGBM model feature count disagrees with covariates.parquet.",
                f"{model_file.name} expects {booster.num_feature()} features "
                f"and covariates.parquet lists {n_feat}.",
                "Copy the whole saved model directory together.",
                (int(booster.num_feature()), n_feat),
            )
        )
    boosted_rounds = int(booster.num_trees())
    if boosted_rounds < declared_trees:
        raise DataError(
            message(
                "The saved LightGBM model has fewer trees than estimator.json declares.",
                f"{model_file.name} holds {boosted_rounds} trees and estimator.json asks "
                f"for {declared_trees}.",
                "Load an unmodified model directory written by Model.save.",
                {"model_trees": boosted_rounds, "declared_trees": declared_trees},
            )
        )
    return booster


def load_lightgbm(directory: str | os.PathLike[str]) -> LightGBMFitted:
    """Rebuild a `LightGBMFitted` saved by `LightGBMFitted.save`."""
    source, n_feat, n_tr, constant_risk, ids = _load_tree_header(
        directory, kind="lightgbm", version=_FORMAT_VERSION
    )
    header = json.loads((source / "estimator.json").read_text(encoding="utf-8"))
    n_bags, fold_trees, platt = _parse_tree_ensemble_metadata(
        header, n_tr=n_tr, estimator_name="LightGBM"
    )
    raw_zaml = header.get("zero_as_missing_labs", False)
    if not isinstance(raw_zaml, bool):
        raise DataError(
            message(
                "The saved LightGBM zero_as_missing_labs flag is invalid.",
                "zero_as_missing_labs must be a JSON boolean.",
                "Load an unmodified model directory written by Model.save.",
                raw_zaml,
            )
        )
    zero_as_missing_labs = raw_zaml
    raw_perm = header.get("feature_permutation")
    feature_perm: NDArray[np.int64] | None = None
    if raw_perm is not None:
        if (
            not isinstance(raw_perm, list)
            or len(raw_perm) != n_feat
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in raw_perm)
            or sorted(raw_perm) != list(range(n_feat))
        ):
            raise DataError(
                message(
                    "The saved LightGBM feature_permutation is invalid.",
                    f"feature_permutation must be a permutation of 0..{n_feat - 1}.",
                    "Load an unmodified model directory written by Model.save.",
                    raw_perm,
                )
            )
        feature_perm = np.asarray(raw_perm, dtype=np.int64)
    raw_n_cnt = header.get("n_count_features")
    n_count_features: int | None = None
    if raw_n_cnt is not None:
        if (
            not isinstance(raw_n_cnt, int)
            or isinstance(raw_n_cnt, bool)
            or raw_n_cnt < 0
            or raw_n_cnt > n_feat
        ):
            raise DataError(
                message(
                    "The saved LightGBM n_count_features value is invalid.",
                    f"n_count_features must be an integer in 0..{n_feat}.",
                    "Load an unmodified model directory written by Model.save.",
                    raw_n_cnt,
                )
            )
        n_count_features = raw_n_cnt
    if zero_as_missing_labs:
        if feature_perm is None:
            if n_count_features is not None and n_count_features != 0:
                raise DataError(
                    message(
                        "The saved LightGBM n_count_features disagrees with feature_permutation.",
                        "An all-lab zero_as_missing_labs model must have n_count_features == 0.",
                        "Load an unmodified model directory written by Model.save.",
                        n_count_features,
                    )
                )
            n_count_features = 0
        elif n_count_features is not None:
            if (
                not (0 < n_count_features < n_feat)
                or not bool(np.all(np.diff(feature_perm[:n_count_features]) > 0))
                or not bool(np.all(np.diff(feature_perm[n_count_features:]) > 0))
            ):
                raise DataError(
                    message(
                        "The saved LightGBM n_count_features disagrees with feature_permutation.",
                        "Count and measurement index blocks in feature_permutation must each be "
                        "non-empty and strictly increasing.",
                        "Load an unmodified model directory written by Model.save.",
                        {"n_count_features": n_count_features, "n_features": n_feat},
                    )
                )
        else:
            drops = np.flatnonzero(np.diff(feature_perm) < 0)
            if drops.size > 1:
                raise DataError(
                    message(
                        "The saved LightGBM feature_permutation is invalid.",
                        "A zero_as_missing_labs feature_permutation must consist of sorted count "
                        "indices followed by sorted measurement indices.",
                        "Load an unmodified model directory written by Model.save.",
                        raw_perm,
                    )
                )
            if drops.size == 1:
                n_count_features = int(drops[0]) + 1
    if n_feat == 0 or n_tr == 0:
        return LightGBMFitted(
            None,
            covariate_ids=ids,
            n_trees=n_tr,
            best_rounds=None,
            constant_risk=constant_risk,
            feature_perm=feature_perm,
            zero_as_missing_labs=zero_as_missing_labs,
            n_count_features=n_count_features,
            platt=platt,
        )
    lgb = _lightgbm()
    lgb_error = getattr(getattr(lgb, "basic", None), "LightGBMError", RuntimeError)
    if n_bags == 1:
        booster = _load_one_lgb_booster(
            lgb,
            lgb_error,
            source / "model.txt",
            n_feat=n_feat,
            declared_trees=fold_trees[0],
        )
        return LightGBMFitted(
            booster,
            covariate_ids=ids,
            n_trees=n_tr,
            best_rounds=None,
            feature_perm=feature_perm,
            zero_as_missing_labs=zero_as_missing_labs,
            n_count_features=n_count_features,
            platt=platt,
        )
    boosters = tuple(
        _load_one_lgb_booster(
            lgb,
            lgb_error,
            source / f"model_{idx}.txt",
            n_feat=n_feat,
            declared_trees=fold_trees[idx],
        )
        for idx in range(n_bags)
    )
    return LightGBMFitted(
        boosters[0],
        boosters=boosters,
        fold_n_trees=fold_trees,
        covariate_ids=ids,
        n_trees=n_tr,
        best_rounds=None,
        feature_perm=feature_perm,
        zero_as_missing_labs=zero_as_missing_labs,
        n_count_features=n_count_features,
        platt=platt,
    )
