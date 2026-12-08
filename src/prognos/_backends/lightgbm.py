"""Gradient-boosted trees through the optional LightGBM backend."""

from __future__ import annotations

import contextlib
import json
import math
import os
import threading
import warnings
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
)
from prognos._backends.steps import _absence_is_unknown
from prognos._errors import DataError, MissingDependencyError, message
from prognos._tuning import Search
from prognos.extend import Features, FittedEstimator, TrainingData

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from scipy.sparse import csr_matrix

    from prognos.models import LightGBM

__all__ = ["LightGBMFitted", "fit_lightgbm", "lightgbm_fold_cache", "load_lightgbm"]

_FORMAT_VERSION = (1, 0)
_FORMAT = "prognos.lightgbm/{}.{}".format(*_FORMAT_VERSION)
_SPARSE_CELL_THRESHOLD = 5_000_000_000
_LIGHTGBM_CACHE = threading.local()


@contextlib.contextmanager
def lightgbm_fold_cache(
    entries: dict[Any, Any] | None = None,
    prepared: dict[Any, Any] | None = None,
    *,
    max_entries: int = 8,
) -> Generator[None, None, None]:
    """Cache prepared CSRs and binned ``lgb.Dataset`` objects in a CV fold."""
    previous = getattr(_LIGHTGBM_CACHE, "entries", None)
    previous_prepared = getattr(_LIGHTGBM_CACHE, "prepared", None)
    previous_max = getattr(_LIGHTGBM_CACHE, "max_entries", 8)
    owned_entries = entries is None
    owned_prepared = prepared is None
    cache: dict[Any, Any] = {} if entries is None else entries
    prep: dict[Any, Any] = {} if prepared is None else prepared
    _LIGHTGBM_CACHE.entries = cache
    _LIGHTGBM_CACHE.prepared = prep
    _LIGHTGBM_CACHE.max_entries = max(1, int(max_entries))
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


def _prepare_csr_lightgbm(features: Features) -> csr_matrix:
    """Return a sparse CSR matrix for LightGBM ``zero_as_missing=False``.

    - ``missing_means_zero=True`` columns keep implicit 0.0 sparse and strip explicit 0.0.
    - ``missing_means_zero=False`` columns materialize explicit ``NaN`` where absent.
    """
    unknown = _absence_is_unknown(features)
    return _prepare_csr_filled(
        features,
        fill_mask=unknown,
        drop_zero=~unknown,
        fill_value=math.nan,
        estimator_label="LightGBM",
        limit_subject="missing_means_zero=False",
        limit_fix="Reduce the number of measurement covariates or filter rare covariates.",
    )


def _prepare_csr_cached(features: Features) -> csr_matrix:
    """Return ``_prepare_csr_lightgbm(features)``, cached per thread in a CV fold."""
    prepared_cache: dict[tuple[int, int, int], tuple[csr_matrix, Features]] | None = getattr(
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


def _strip_explicit_zeros_f64(matrix: csr_matrix) -> csr_matrix:
    """Drop explicit 0.0 entries from a CSR matrix and cast values to float64."""
    return _prepare_csr_slice(
        matrix,
        fill_mask=np.zeros(matrix.shape[1], dtype=np.bool_),
        drop_zero=np.ones(matrix.shape[1], dtype=np.bool_),
        fill_value=0.0,
        estimator_label="LightGBM",
        dtype="float64",
    )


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
    """Build LightGBM train/val datasets, using hybrid sparse+Sequence binning above 50M cells."""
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
        dtrain = lgb.Dataset(
            _prepare_csr_lightgbm(train_features),
            label=train_label,
            weight=train_weight,
            init_score=train_init_score,
            params=dict(dataset_params),
            free_raw_data=True,
        ).construct()
        dval = (
            lgb.Dataset(
                _prepare_csr_lightgbm(val_features),
                label=val_label,
                weight=val_weight,
                init_score=val_init_score,
                reference=dtrain,
                params=dict(dataset_params),
                free_raw_data=True,
            ).construct()
            if val_features is not None
            else None
        )
        return dtrain, dval, None

    # Hybrid construction: keep missing_means_zero=True columns in sparse CSR (exact 0.0)
    # and stream missing_means_zero=False columns as chunked float64 dense NaN blocks.
    sparse_cols = np.flatnonzero(~unknown)
    n_cols = train_features.shape[1]
    lab_rank = np.full(n_cols, -1, dtype=np.int32)
    lab_rank[lab_cols] = np.arange(lab_cols.size, dtype=np.int32)
    chunk_rows = max(1, min(32_768, _MAX_DENSE_ZERO_ELEMENTS // max(1, int(lab_cols.size))))

    class _LabDenseSequence(lgb.Sequence):  # type: ignore[misc]
        def __init__(self, mat: csr_matrix) -> None:
            self._mat = mat
            self.batch_size = chunk_rows

        def __len__(self) -> int:
            return int(self._mat.shape[0])

        def __getitem__(self, idx: int | slice | list[int] | NDArray[Any]) -> NDArray[np.float64]:
            is_scalar = isinstance(idx, (int, np.integer))
            sub = self._mat[idx : idx + 1] if is_scalar else self._mat[idx]
            n_sub = int(sub.shape[0])
            if sub.data.size and not np.all(np.isfinite(sub.data)):
                raise DataError(
                    message(
                        "The covariates contain an infinite or NaN value.",
                        "LightGBM requires finite stored covariate values; missing values are "
                        "represented by absence on missing_means_zero=False columns.",
                        "Clean, clip, or remove non-finite covariate values before fitting.",
                        "non-finite",
                    )
                )
            out = np.full((n_sub, int(lab_cols.size)), np.nan, dtype=np.float64)
            if sub.nnz:
                ranks = lab_rank[sub.indices]
                in_lab = ranks >= 0
                if bool(np.any(in_lab)):
                    rows = np.repeat(np.arange(n_sub, dtype=np.int64), np.diff(sub.indptr))
                    out[rows[in_lab], ranks[in_lab]] = sub.data[in_lab].astype(
                        np.float64, copy=False
                    )
            return out[0] if is_scalar else out

    train_mat = train_features.to_csr()
    val_mat = val_features.to_csr() if val_features is not None else None
    if sparse_cols.size == 0:
        dtrain = lgb.Dataset(
            _LabDenseSequence(train_mat),
            label=train_label,
            weight=train_weight,
            init_score=train_init_score,
            params=dict(dataset_params),
            free_raw_data=True,
        ).construct()
        dval = (
            lgb.Dataset(
                _LabDenseSequence(val_mat),
                label=val_label,
                weight=val_weight,
                init_score=val_init_score,
                reference=dtrain,
                params=dict(dataset_params),
                free_raw_data=True,
            ).construct()
            if val_mat is not None
            else None
        )
        return dtrain, dval, None

    perm = np.concatenate([sparse_cols, lab_cols]).astype(np.int64, copy=False)
    is_identity = bool(np.array_equal(perm, np.arange(n_cols, dtype=np.int64)))
    feature_perm: NDArray[np.int64] | None = None if is_identity else perm

    d_sparse = lgb.Dataset(
        _strip_explicit_zeros_f64(train_mat[:, sparse_cols]),
        label=train_label,
        weight=train_weight,
        init_score=train_init_score,
        params=dict(dataset_params),
        free_raw_data=True,
    ).construct()
    d_labs = lgb.Dataset(
        _LabDenseSequence(train_mat),
        label=train_label,
        weight=train_weight,
        init_score=train_init_score,
        params=dict(dataset_params),
        free_raw_data=True,
    ).construct()
    dval = None
    if val_mat is not None:
        v_sparse = lgb.Dataset(
            _strip_explicit_zeros_f64(val_mat[:, sparse_cols]),
            label=val_label,
            weight=val_weight,
            init_score=val_init_score,
            reference=d_sparse,
            params=dict(dataset_params),
            free_raw_data=True,
        ).construct()
        v_labs = lgb.Dataset(
            _LabDenseSequence(val_mat),
            label=val_label,
            weight=val_weight,
            init_score=val_init_score,
            reference=d_labs,
            params=dict(dataset_params),
            free_raw_data=True,
        ).construct()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            v_sparse.add_features_from(v_labs)
        dval = v_sparse
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        d_sparse.add_features_from(d_labs)
    return d_sparse, dval, feature_perm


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
        return np.asarray(
            booster.predict(prepared, num_iteration=n_trees, raw_score=raw_score),
            dtype=np.float64,
        )
    chunk_rows = max(1, min(65_536, _MAX_DENSE_ZERO_ELEMENTS // max(1, int(fill_cols.size))))
    mat = features.to_csr()
    out = np.empty(features.n_rows, dtype=np.float64)
    for start in range(0, features.n_rows, chunk_rows):
        end = min(start + chunk_rows, features.n_rows)
        chunk = _prepare_csr_slice(
            mat[start:end],
            fill_mask=unknown,
            drop_zero=~unknown,
            fill_value=math.nan,
            estimator_label="LightGBM",
            dtype="float64",
        )
        if feature_perm is not None:
            chunk = chunk[:, feature_perm]
        out[start:end] = booster.predict(chunk, num_iteration=n_trees, raw_score=raw_score)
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
    has_val = training.validation is not None and training.validation.features.n_rows > 0
    val = training.validation if has_val else None
    seed32 = int(training.seed % (2**31 - 1))
    use_sparse = (training.features.n_rows * training.features.shape[1]) > _SPARSE_CELL_THRESHOLD
    dataset_params = {
        "zero_as_missing": False,
        "feature_pre_filter": False,
        "is_enable_sparse": use_sparse,
        "force_row_wise": True,
        "deterministic": True,
        "data_random_seed": seed32,
        "num_threads": nthread,
        "verbose": -1,
    }
    cache: dict[Any, Any] | None = getattr(_LIGHTGBM_CACHE, "entries", None)
    max_entries = int(getattr(_LIGHTGBM_CACHE, "max_entries", 8))
    cache_key = (
        id(training.features),
        id(val.features) if val is not None else None,
        nthread,
        seed32,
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
    params = {
        **dataset_params,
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
