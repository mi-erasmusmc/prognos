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
    _load_tree_header,
    _prepare_csr_filled,
    _prepare_csr_slice,
    _save_tree_covariates,
    _validate_tree_predict,
    _validate_tree_training,
    _warn_if_omp_throttled,
)
from prognos._backends.steps import _absence_is_unknown
from prognos._errors import DataError, MissingDependencyError, message
from prognos._tuning import Search
from prognos.extend import Features, FittedEstimator, TrainingData

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from scipy.sparse import csr_array

    from prognos.models import LightGBM

__all__ = ["LightGBMFitted", "fit_lightgbm", "lightgbm_fold_cache", "load_lightgbm"]

_FORMAT_VERSION = (1, 0)
_FORMAT = "prognos.lightgbm/{}.{}".format(*_FORMAT_VERSION)
_SPARSE_CELL_THRESHOLD = 5_000_000_000
_C_API_DTYPE_FLOAT32 = 0
_C_API_DTYPE_FLOAT64 = 1
_C_API_DTYPE_INT64 = 3
_C_API_PREDICT_NORMAL = 0
_C_API_PREDICT_RAW_SCORE = 1
_SAMPLE_MAX_CELLS = 150_000_000
_LIGHTGBM_CACHE = threading.local()


@contextlib.contextmanager
def lightgbm_fold_cache(
    entries: dict[Any, Any] | None = None,
    prepared: dict[Any, Any] | None = None,
    *,
    max_entries: int = 8,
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
    previous_min_mcs = getattr(_LIGHTGBM_CACHE, "min_child_samples", None)
    owned_entries = entries is None
    owned_prepared = prepared is None
    cache: dict[Any, Any] = {} if entries is None else entries
    prep: dict[Any, Any] = {} if prepared is None else prepared
    _LIGHTGBM_CACHE.entries = cache
    _LIGHTGBM_CACHE.prepared = prep
    _LIGHTGBM_CACHE.max_entries = max(1, int(max_entries))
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


def _prepare_csr_cached(features: Features) -> csr_array:
    """Return ``_prepare_csr_lightgbm(features)``, cached per thread in a CV fold."""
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
    # Attach handle immediately so Dataset.__del__ always frees C resources on error.
    ds._handle = handle
    if label is not None:
        ds.set_label(label)
    if weight is not None:
        ds.set_weight(weight)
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
    lgb = _lightgbm()
    lib = lgb.basic._LIB
    lgb_error = getattr(lgb.basic, "LightGBMError", RuntimeError)
    indptr_arr = np.ascontiguousarray(csr.indptr, dtype=np.int64)
    indices_arr = np.ascontiguousarray(csr.indices, dtype=np.int32)
    data_arr, data_dtype = _lgb_csr_data_buffer(csr.data)
    predict_type = _C_API_PREDICT_RAW_SCORE if raw_score else _C_API_PREDICT_NORMAL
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
        raise ValueError(
            f"LightGBM returned {int(out_num_preds.value)} predictions for {n_rows} rows."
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
    if weight is not None:
        ds.set_weight(weight)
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
    """Build LightGBM train/val datasets, streaming CSR chunks when lab cells exceed 50M."""
    unknown = _absence_is_unknown(train_features)
    lab_cols = np.flatnonzero(unknown)
    if lab_cols.size > _MAX_DENSE_ZERO_COLUMNS:
        raise DataError(
            message(
                f"Too many missing_means_zero=False covariate columns ({lab_cols.size}).",
                f"LightGBM numeric missingness binning is capped at "
                f"{_MAX_DENSE_ZERO_COLUMNS} columns.",
                "Reduce the number of measurement summary covariates or filter rare covariates.",
                {"columns": int(lab_cols.size)},
            )
        )
    train_dense = int(train_features.n_rows) * int(lab_cols.size)
    val_dense = int(val_features.n_rows) * int(lab_cols.size) if val_features is not None else 0
    if train_dense <= _MAX_DENSE_ZERO_ELEMENTS and val_dense <= _MAX_DENSE_ZERO_ELEMENTS:
        dtrain = _lgb_dataset_from_csr(
            lgb,
            _prepare_csr_lightgbm(train_features),
            label=train_label,
            weight=train_weight,
            init_score=train_init_score,
            dataset_params=dataset_params,
        )
        dval = (
            _lgb_dataset_from_csr(
                lgb,
                _prepare_csr_lightgbm(val_features),
                label=val_label,
                weight=val_weight,
                init_score=val_init_score,
                reference=dtrain,
                dataset_params=dataset_params,
            )
            if val_features is not None
            else None
        )
        return dtrain, dval, None

    # Streamed CSR construction: keep missing_means_zero=True columns sparse (exact 0.0)
    # and fill NaN on missing_means_zero=False columns per chunk without add_features_from.
    n_cols = train_features.shape[1]
    drop_zero = ~unknown
    chunk_rows = max(1, min(32_768, _MAX_DENSE_ZERO_ELEMENTS // max(1, int(lab_cols.size))))
    train_mat = train_features.to_csr()
    chunk_dtype: Literal["float32", "float64"] = (
        "float32" if train_mat.data.dtype == np.float32 else "float64"
    )

    def _prep_slice(mat: csr_array, sel: slice | NDArray[np.int64]) -> csr_array:
        return _prepare_csr_slice(
            mat[sel],
            fill_mask=unknown,
            drop_zero=drop_zero,
            fill_value=math.nan,
            estimator_label="LightGBM",
            dtype=chunk_dtype,
        )

    dtrain = _build_streamed_lgb_dataset(
        lgb,
        n_rows=train_features.n_rows,
        n_cols=n_cols,
        chunk_fn=lambda a, b: _prep_slice(train_mat, slice(a, b)),
        sample_fn=lambda idx: _prep_slice(train_mat, idx),
        label=train_label,
        weight=train_weight,
        init_score=train_init_score,
        dataset_params=dataset_params,
        chunk_rows=chunk_rows,
        n_dense_sample_cols=int(lab_cols.size),
    )
    dval = None
    if val_features is not None and val_label is not None:
        val_mat = val_features.to_csr()
        dval = _build_streamed_lgb_dataset(
            lgb,
            n_rows=val_features.n_rows,
            n_cols=n_cols,
            chunk_fn=lambda a, b: _prep_slice(val_mat, slice(a, b)),
            sample_fn=lambda idx: _prep_slice(val_mat, idx),
            label=val_label,
            weight=val_weight,
            init_score=val_init_score,
            dataset_params=dataset_params,
            reference=dtrain,
            chunk_rows=chunk_rows,
            n_dense_sample_cols=int(lab_cols.size),
        )
    return dtrain, dval, None


def _lightgbm_predict_rows(
    booster: Any,
    features: Features,
    *,
    n_trees: int,
    feature_perm: NDArray[np.int64] | None = None,
    raw_score: bool = False,
) -> NDArray[np.float64]:
    """Run LightGBM prediction, chunking rows if dense NaN fills exceed 50M or permuted."""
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
        prepared = _prepare_csr_cached(features)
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
    """Fitted state of a `LightGBM` model."""

    __slots__ = (
        "_best_rounds",
        "_booster",
        "_constant_risk",
        "_covariate_ids",
        "_feature_perm",
        "_n_trees",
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
    ) -> None:
        self._booster = booster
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

    @property
    def best_rounds(self) -> int | None:
        """Best number of trees chosen by early stopping on the validation set, if any."""
        return self._best_rounds

    @property
    def n_trees(self) -> int:
        """Number of trees used when predicting."""
        return self._n_trees

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        """Return the predicted risk for each row, in order."""
        _validate_tree_predict(features, self._covariate_ids, estimator_name="LightGBM")
        if features.n_rows == 0:
            return np.empty(0, dtype=np.float64)
        if self._constant_risk is not None:
            return np.full(features.n_rows, self._constant_risk, dtype=np.float64)
        assert self._booster is not None
        predicted = _lightgbm_predict_rows(
            self._booster,
            features,
            n_trees=self._n_trees,
            feature_perm=self._feature_perm,
        )
        return _check_predicted_risks(
            predicted,
            features.n_rows,
            backend_name="LightGBM",
            estimator_name="LightGBM",
        )

    def importance(self) -> Mapping[int, float]:
        """Return ``covariate_id -> total_gain`` for covariates used in any split."""
        if self._booster is None:
            return {}
        gains = self._booster.feature_importance(importance_type="gain", iteration=self._n_trees)
        ordered_ids = (
            self._covariate_ids[self._feature_perm]
            if self._feature_perm is not None
            else self._covariate_ids
        )
        out: dict[int, float] = {}
        for cid, raw in zip(ordered_ids.tolist(), gains.tolist(), strict=True):
            value = float(raw)
            if value != 0.0 and math.isfinite(value):
                out[int(cid)] = value
        return out

    def save(self, directory: str | os.PathLike[str]) -> None:
        """Write the fitted LightGBM model and covariate ids without pickle."""
        target = Path(directory)
        _save_tree_covariates(target, self._covariate_ids)
        version: str | None = None
        if self._booster is not None:
            lgb = _lightgbm()
            version = str(lgb.__version__)
            self._booster.save_model(str(target / "model.txt"), num_iteration=self._n_trees)
        payload: dict[str, Any] = {
            "format": _FORMAT,
            "n_features": int(self._covariate_ids.size),
            "n_trees": self._n_trees,
            "constant_risk": self._constant_risk,
            "lightgbm_version": version,
        }
        if self._feature_perm is not None:
            payload["feature_permutation"] = [int(i) for i in self._feature_perm.tolist()]
        (target / "estimator.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def fit_lightgbm(spec: LightGBM, training: TrainingData) -> LightGBMFitted:
    """Fit a binary LightGBM model on sparse covariates."""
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
    assert not isinstance(spec.n_trees, Search)
    assert not isinstance(spec.num_leaves, Search)
    assert not isinstance(spec.max_depth, Search)
    assert not isinstance(spec.learning_rate, Search)
    assert not isinstance(spec.min_child_samples, Search)
    assert not isinstance(spec.min_child_weight, Search)
    assert not isinstance(spec.reg_lambda, Search)
    assert not isinstance(spec.subsample, Search)
    assert not isinstance(spec.colsample_bytree, Search)
    if covariate_ids.size == 0:
        has_val = training.validation is not None and training.validation.features.n_rows > 0
        return LightGBMFitted(
            None,
            covariate_ids=covariate_ids,
            n_trees=1,
            best_rounds=1 if has_val else None,
            constant_risk=float(np.mean(training.outcome)),
        )

    lgb = _lightgbm()
    nthread = int(training.threads)
    _warn_if_omp_throttled(nthread, check_omp_num_threads=False, backend="LightGBM")
    has_val = training.validation is not None and training.validation.features.n_rows > 0
    val = training.validation if has_val else None
    seed32 = int(training.seed % (2**31 - 1))
    max_bin = int(spec.max_bin)
    pre_filter, pre_filter_mcs = _resolve_lgb_pre_filter(int(spec.min_child_samples))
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
    cache: dict[Any, Any] | None = getattr(_LIGHTGBM_CACHE, "entries", None)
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

    subsample = float(spec.subsample)
    train_dataset_params = {k: v for k, v in dataset_params.items() if k != "min_data_in_leaf"}
    params = {
        **train_dataset_params,
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "num_leaves": int(spec.num_leaves),
        "max_depth": -1 if spec.max_depth is None else int(spec.max_depth),
        "learning_rate": float(spec.learning_rate),
        "min_child_samples": int(spec.min_child_samples),
        "min_sum_hessian_in_leaf": float(spec.min_child_weight),
        "lambda_l2": float(spec.reg_lambda),
        "bagging_fraction": subsample,
        "bagging_freq": 1 if subsample < 1.0 else 0,
        "feature_fraction": float(spec.colsample_bytree),
        "seed": seed32,
        "feature_fraction_seed": seed32,
        "bagging_seed": seed32,
    }
    num_rounds = int(spec.n_trees)
    if dval is not None:
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=num_rounds,
            valid_sets=[dval],
            valid_names=["val"],
            callbacks=[lgb.early_stopping(int(spec.early_stopping_rounds), verbose=False)],
        )
        best_rounds = int(booster.best_iteration)
        if best_rounds <= 0:
            best_rounds = num_rounds
        best_rounds = max(1, best_rounds)
        return LightGBMFitted(
            booster,
            covariate_ids=covariate_ids,
            n_trees=best_rounds,
            best_rounds=best_rounds,
            feature_perm=feature_perm,
        )

    booster = lgb.train(params, dtrain, num_boost_round=num_rounds)
    return LightGBMFitted(
        booster,
        covariate_ids=covariate_ids,
        n_trees=num_rounds,
        best_rounds=None,
        feature_perm=feature_perm,
    )


def load_lightgbm(directory: str | os.PathLike[str]) -> LightGBMFitted:
    """Rebuild a `LightGBMFitted` saved by `LightGBMFitted.save`."""
    source, n_feat, n_tr, constant_risk, ids = _load_tree_header(
        directory, kind="lightgbm", version=_FORMAT_VERSION
    )
    if n_feat == 0:
        return LightGBMFitted(
            None,
            covariate_ids=ids,
            n_trees=n_tr,
            best_rounds=None,
            constant_risk=constant_risk,
        )
    model_file = source / "model.txt"
    if not model_file.is_file():
        raise DataError(
            message(
                "The saved LightGBM directory has no model.txt.",
                "The fitted LightGBM trees are stored in model.txt.",
                "Copy the whole saved model directory together.",
                str(model_file),
            )
        )
    lgb = _lightgbm()
    lgb_error = getattr(getattr(lgb, "basic", None), "LightGBMError", RuntimeError)
    try:
        booster = lgb.Booster(model_file=str(model_file))
    except (OSError, ValueError, TypeError, RuntimeError, lgb_error) as error:
        raise DataError(
            message(
                "The saved LightGBM model.txt could not be loaded.",
                f"LightGBM raised {type(error).__name__}: {error}",
                "Save the model again with Model.save and copy the whole directory.",
                str(model_file),
            )
        ) from error
    if int(booster.num_feature()) != n_feat:
        raise DataError(
            message(
                "The saved LightGBM model feature count disagrees with covariates.parquet.",
                f"model.txt expects {booster.num_feature()} features "
                f"and covariates.parquet lists {n_feat}.",
                "Copy the whole saved model directory together.",
                (int(booster.num_feature()), n_feat),
            )
        )
    boosted_rounds = int(booster.num_trees())
    if boosted_rounds < n_tr:
        raise DataError(
            message(
                "The saved LightGBM model has fewer trees than estimator.json declares.",
                f"model.txt holds {boosted_rounds} trees and estimator.json asks for {n_tr}.",
                "Load an unmodified model directory written by Model.save.",
                {"model_trees": boosted_rounds, "declared_trees": n_tr},
            )
        )
    header = json.loads((source / "estimator.json").read_text(encoding="utf-8"))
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
    return LightGBMFitted(
        booster,
        covariate_ids=ids,
        n_trees=n_tr,
        best_rounds=None,
        feature_perm=feature_perm,
    )
