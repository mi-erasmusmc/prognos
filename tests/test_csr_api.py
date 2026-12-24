"""Tests for the public SciPy CSR matrix fitting and prediction API (ADR 0024)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import coo_array, csc_array, csr_array

import prognos as pg
from prognos._errors import DataError, SpecError


def _synthetic_csr(
    seed: int = 42, n: int = 300, p: int = 40
) -> tuple[csr_array, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dense = rng.binomial(1, 0.15, size=(n, p)).astype(np.float32)
    # Add continuous columns to exercise Normalize("max") on mixed binary + numeric CSR.
    dense[:, 0] = rng.uniform(20.0, 80.0, size=n).astype(np.float32)
    dense[:, 1] = rng.uniform(0.0, 5.0, size=n).astype(np.float32)
    beta = np.zeros(p, dtype=np.float64)
    beta[0] = 0.04
    beta[1] = -0.6
    beta[2] = 1.4
    beta[3] = -1.2
    beta[4] = 1.1
    logits = -2.0 + dense @ beta
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = rng.random(n) < probs
    days = rng.integers(30, 366, size=n, dtype=np.int64)
    return csr_array(dense), y, days


def test_from_csr_validation_and_mutation_isolation() -> None:
    X, y, _ = _synthetic_csr(n=40, p=8)

    with pytest.raises(DataError, match="SciPy sparse array"):
        pg.PredictionData.from_csr(X.toarray(), outcome=y)
    with pytest.raises(DataError, match="outcome"):
        pg.PredictionData.from_csr(X, outcome=y[:-1])
    with pytest.raises(DataError, match="0/1"):
        pg.PredictionData.from_csr(X, outcome=np.full(40, 2))
    with pytest.raises(DataError, match="duplicates"):
        pg.PredictionData.from_csr(X, outcome=y, covariate_ids=[1, 1, 2, 3, 4, 5, 6, 7])
    with pytest.raises(DataError, match="covariate_names"):
        pg.PredictionData.from_csr(X, outcome=y, covariate_names=["only_one"])
    with pytest.raises(DataError, match="days_at_risk"):
        pg.PredictionData.from_csr(X, outcome=y, days_at_risk=np.zeros(40, dtype=np.int64))

    bad = X.copy()
    bad.data[0] = np.nan
    with pytest.raises(DataError, match="NaN"):
        pg.PredictionData.from_csr(bad, outcome=y)

    # Caller mutating a writeable CSR after from_csr must not alter stored data.
    mutable = X.copy()
    orig_first = float(mutable.data[0])
    data = pg.PredictionData.from_csr(mutable, outcome=y)
    mutable.data[0] = 9999.0
    assert float(data.covariate_data.to_csr().data[0]) == pytest.approx(orig_first)

    # Read-only canonical float64 CSR is shared zero-copy by to_csr(); float32 shares in _csr.
    ro = X.astype(np.float64)
    ro.sort_indices()
    ro.sum_duplicates()
    for arr in (ro.data, ro.indices, ro.indptr):
        arr.flags.writeable = False
    ro_data = pg.PredictionData.from_csr(ro, outcome=y)
    out_csr = ro_data.covariate_data.to_csr()
    assert isinstance(out_csr, csr_array)
    assert np.shares_memory(out_csr.data, ro.data)

    # Features.from_csr also shares read-only canonical csr_array buffers zero-copy.
    from prognos.extend import Features

    feats_ro = Features.from_csr(ro, ro_data.covariate_data.reference)
    feats_csr = feats_ro.to_csr()
    assert isinstance(feats_csr, csr_array)
    assert np.shares_memory(feats_csr.data, ro.data)

    # _align_features_to_reference preserves 2D columns when aligning csr_array / csc_array.
    import pyarrow as pa

    from prognos._prepared import _align_features_to_reference

    target_ref = pa.table(
        {
            "covariate_id": pa.array([2, 999, 0], type=pa.int64()),
            "name": ["c2", "missing", "c0"],
            "is_binary": [False, False, False],
            "missing_means_zero": [True, True, True],
        }
    )
    aligned = _align_features_to_reference(feats_ro, target_ref)
    aligned_dense = aligned.to_csr().toarray()
    ro_dense = ro.toarray()
    np.testing.assert_array_equal(aligned_dense[:, 0], ro_dense[:, 2])
    np.testing.assert_array_equal(aligned_dense[:, 1], np.zeros(ro.shape[0]))
    np.testing.assert_array_equal(aligned_dense[:, 2], ro_dense[:, 0])

    # Non-CSR formats (CSC, COO) and integer dtypes are accepted cleanly.
    csc_data = pg.PredictionData.from_csr(csc_array(X), outcome=y.astype(int))
    coo_data = pg.PredictionData.from_csr(coo_array(X), outcome=y)
    assert np.allclose(
        csc_data.covariate_data.to_csr().toarray(),
        coo_data.covariate_data.to_csr().toarray(),
    )


def test_csr_logistic_cv_fit_predict_and_arrow_parity(tmp_path: Path) -> None:
    pytest.importorskip("cyclops")
    X, y, _ = _synthetic_csr(seed=7, n=400, p=30)
    X_train, y_train = X[:300], y[:300]
    X_test, y_test = X[300:], y[300:]
    cov_ids = np.arange(1000, 1030, dtype=np.int64)
    cov_names = [f"omop_{cid}" for cid in cov_ids]

    data_csr = pg.PredictionData.from_csr(
        X_train,
        outcome=y_train,
        covariate_ids=cov_ids,
        covariate_names=cov_names,
    )
    assert data_csr.covariate_data.shape == (300, 30)

    # Parity with PredictionData.from_arrow built from the exact same tables.
    data_arrow = pg.PredictionData.from_arrow(
        data_csr.problem,
        population=data_csr.population,
        covariates=data_csr.covariate_data.to_arrow(),
        covariate_reference=data_csr.covariate_data.reference,
    )
    assert data_csr.covariate_summary().equals(data_arrow.covariate_summary())

    part = pg.split(data_csr, pg.Split(test_fraction=0.0, folds=3), seed=42)
    est = pg.LogisticRegression(penalty="lasso")
    model_csr = pg.fit(est, data_csr, part, seed=42, threads=2)
    model_arrow = pg.fit(est, data_arrow, part, seed=42, threads=2)

    # Direct CSR prediction (positional order) + .risk property.
    preds_pos = pg.predict(model_csr, X_test)
    assert preds_pos.label == "new"
    assert not preds_pos.has_outcomes
    assert preds_pos.risk.shape == (100,)
    assert not preds_pos.risk.flags.writeable
    assert bool(np.all((preds_pos.risk >= 0.0) & (preds_pos.risk <= 1.0)))

    # Exact parity against Arrow-backed model and PredictionData.from_csr test set.
    test_data = pg.PredictionData.from_csr(
        X_test, outcome=y_test, covariate_ids=cov_ids, covariate_names=cov_names
    )
    preds_data = pg.predict(model_arrow, test_data, label="test")
    np.testing.assert_allclose(preds_pos.risk, preds_data.risk, rtol=1e-6, atol=1e-6)
    ev = pg.evaluate(preds_data, bootstrap_samples=0)
    assert (ev.metric("auroc").value or 0.0) > 0.70

    # Column-aligned prediction with permuted columns + extra column + missing zero column.
    perm = np.arange(29, -1, -1)
    X_perm = csr_array(X_test.toarray()[:, perm])
    preds_perm = pg.predict(model_csr, X_perm, covariate_ids=cov_ids[perm])
    np.testing.assert_allclose(preds_perm.risk, preds_pos.risk, rtol=1e-12, atol=1e-12)

    # Save & load round-trip on both CSR-backed PredictionData and fitted Model.
    data_dir = tmp_path / "data"
    model_dir = tmp_path / "model"
    data_csr.save(data_dir)
    model_csr.save(model_dir)
    reloaded_data = pg.PredictionData.load(data_dir)
    reloaded_model = pg.Model.load(model_dir)
    assert reloaded_data.population.num_rows == 300
    np.testing.assert_allclose(
        pg.predict(reloaded_model, X_test).risk, preds_pos.risk, rtol=1e-12, atol=1e-12
    )

    # Error handling for wrong column count and non-applicable kwargs.
    with pytest.raises(DataError, match="columns"):
        pg.predict(model_csr, X_test[:, :5])
    with pytest.raises(SpecError, match="do not apply"):
        pg.predict(model_csr, X_test, rows=np.arange(10, dtype=np.int64))
    with pytest.raises(SpecError, match="do not apply"):
        pg.predict(model_csr, test_data, covariate_ids=cov_ids)


def test_csr_cox_and_lightgbm_end_to_end() -> None:
    X, y, days = _synthetic_csr(seed=19, n=240, p=16)
    data = pg.PredictionData.from_csr(X[:180], outcome=y[:180], days_at_risk=days[:180])
    part = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=3)

    if pytest.importorskip("lightgbm"):
        gbm = pg.fit(pg.LightGBM(n_trees=20, num_leaves=7), data, part, seed=3, threads=2)
        p_gbm = pg.predict(gbm, X[180:])
        assert p_gbm.risk.shape == (60,)
        assert bool(np.all((p_gbm.risk >= 0.0) & (p_gbm.risk <= 1.0)))

    pytest.importorskip("cyclops")
    cox = pg.fit(
        pg.CoxRegression(penalty="lasso", variance=0.1),
        data,
        part,
        horizons=[180, 300],
        seed=3,
        threads=1,
    )
    p_cox = pg.predict(cox, X[180:])
    assert p_cox.risk.shape == (60, 2)
    assert not p_cox.risk.flags.writeable
    assert bool(np.all(p_cox.risk[:, 1] >= p_cox.risk[:, 0] - 1e-12))
