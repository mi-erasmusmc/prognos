"""Gradient-boosted trees through the optional LightGBM backend."""

from __future__ import annotations

import contextlib
import json
import math
import os
import threading
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from prognos._backends.boosting import (
    _check_predicted_risks,
    _load_tree_header,
    _prepare_csr_filled,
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
        prepared = _prepare_csr_cached(features)
        predicted = self._booster.predict(prepared, num_iteration=self._n_trees, raw_score=False)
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
        out: dict[int, float] = {}
        for cid, raw in zip(self._covariate_ids.tolist(), gains.tolist(), strict=True):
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
        payload = {
            "format": _FORMAT,
            "n_features": int(self._covariate_ids.size),
            "n_trees": self._n_trees,
            "constant_risk": self._constant_risk,
            "lightgbm_version": version,
        }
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
        dtrain, dval = cached[0], cached[1]
    else:
        dtrain = lgb.Dataset(
            _prepare_csr_lightgbm(training.features),
            label=training.outcome.astype(np.float32),
            params=dataset_params,
            free_raw_data=True,
        ).construct()
        dval = (
            lgb.Dataset(
                _prepare_csr_lightgbm(val.features),
                label=val.outcome.astype(np.float32),
                reference=dtrain,
                params=dataset_params,
                free_raw_data=True,
            ).construct()
            if val is not None
            else None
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
        )

    booster = lgb.train(params, dtrain, num_boost_round=num_rounds)
    return LightGBMFitted(
        booster,
        covariate_ids=covariate_ids,
        n_trees=num_rounds,
        best_rounds=None,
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
    return LightGBMFitted(
        booster,
        covariate_ids=ids,
        n_trees=n_tr,
        best_rounds=None,
    )
