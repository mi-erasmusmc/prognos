"""Tests for LightGBM fitting, missing-value handling, fold caching, and sharing."""

from __future__ import annotations

import builtins
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from scipy.sparse import csr_array

import prognos as pg
from prognos._data import PredictionData
from prognos._db.covariates import reference_schema
from prognos._errors import DataError, MissingDependencyError, SpecError
from prognos.extend import Features, TrainingData
from tests.sharing_audit import audit_counts, check_risk_tables, development_truth

pytestmark = pytest.mark.lightgbm

PROBLEM = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
SITE = pg.DataSource(
    name="synthetic",
    cdm_source_name="Synthetic",
    cdm_version="v5.4",
    vocabulary_version=None,
    source_release_date=None,
    dialect="duckdb",
)


def _synthetic_prediction_data(
    *,
    n: int = 300,
    seed: int = 0,
    with_measurement: bool = False,
) -> PredictionData:
    rng = np.random.default_rng(seed)
    row_ids = np.arange(n, dtype=np.int64)
    person_ids = np.arange(n, dtype=np.int64)
    x1 = (rng.random(n) < 0.4).astype(np.float64)
    x2 = (rng.random(n) < 0.3).astype(np.float64)
    if with_measurement:
        state = np.arange(n) % 3
        meas_rows = np.flatnonzero(state != 2)
        meas_vals = np.where(state[meas_rows] == 0, 0.0, 10.0)
        logit = np.where(state == 2, 2.2, -2.2) + 0.5 * x1
    else:
        meas_rows = np.empty(0, dtype=np.int64)
        meas_vals = np.empty(0, dtype=np.float64)
        logit = -1.2 + 2.4 * x1 - 1.6 * x2
    prob = 1.0 / (1.0 + np.exp(-logit))
    outcome = rng.random(n) < prob

    rows: list[dict[str, Any]] = []
    for i in range(n):
        if x1[i] > 0:
            rows.append({"row_id": i, "covariate_id": 101, "value": 1.0, "day_offset": None})
        if x2[i] > 0:
            rows.append({"row_id": i, "covariate_id": 102, "value": 1.0, "day_offset": None})
    if with_measurement:
        for r, val in zip(meas_rows.tolist(), meas_vals.tolist(), strict=True):
            rows.append(
                {"row_id": int(r), "covariate_id": 103, "value": float(val), "day_offset": None}
            )

    schema = pa.schema(
        [
            pa.field("row_id", pa.int32()),
            pa.field("covariate_id", pa.int64()),
            pa.field("value", pa.float32()),
            pa.field("day_offset", pa.int32()),
        ]
    )
    cov_table = pa.Table.from_pylist(rows, schema=schema)
    ref_rows = [
        {
            "covariate_id": 101,
            "name": "signal positive",
            "analysis": "Concepts",
            "concept_id": 101,
            "unit_concept_id": None,
            "value_concept_id": None,
            "window_start": -365,
            "window_end": -1,
            "is_binary": True,
            "missing_means_zero": True,
        },
        {
            "covariate_id": 102,
            "name": "signal negative",
            "analysis": "Concepts",
            "concept_id": 102,
            "unit_concept_id": None,
            "value_concept_id": None,
            "window_start": -365,
            "window_end": -1,
            "is_binary": True,
            "missing_means_zero": True,
        },
    ]
    if with_measurement:
        ref_rows.append(
            {
                "covariate_id": 103,
                "name": "measurement",
                "analysis": "MeasurementValues",
                "concept_id": 103,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -365,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": False,
            }
        )
    reference = pa.Table.from_pylist(ref_rows, schema=reference_schema())
    population = pa.table(
        {
            "row_id": pa.array(row_ids, type=pa.int32()),
            "person_id": pa.array(person_ids, type=pa.int64()),
            "index_date": pa.array(np.zeros(n, dtype=np.int32)).cast(pa.date32()),
            "outcome": pa.array(outcome, type=pa.bool_()),
            "days_to_outcome": pa.array(
                [100 if y else None for y in outcome.tolist()], type=pa.int32()
            ),
            "days_at_risk": pa.array(np.full(n, 365, dtype=np.int32)),
            "follow_up_complete": pa.array([True] * n, type=pa.bool_()),
            "days_of_prior_observation": pa.array(np.full(n, 400, dtype=np.int32)),
            "age": pa.array(np.full(n, 50, dtype=np.int16())),
            "sex": pa.array(["female"] * n),
            "race": pa.array(["unknown"] * n),
            "ethnicity": pa.array(["unknown"] * n),
        }
    )
    return PredictionData.from_arrow(
        PROBLEM,
        population=population,
        covariates=cov_table,
        covariate_reference=reference,
        source=SITE,
    )


def test_lightgbm_fit_predict_determinism_and_importance() -> None:
    pytest.importorskip("lightgbm")
    data = _synthetic_prediction_data(n=300, seed=7)
    partition = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=7)
    estimator = pg.LightGBM(n_trees=40, num_leaves=15, max_depth=3, learning_rate=0.1)

    m1 = pg.fit(estimator, data, partition, seed=11)
    m2 = pg.fit(estimator, data, partition, seed=11)
    assert isinstance(m1.estimator, pg.LightGBM)
    assert m1.estimator.n_trees <= 40
    assert m1.intercept is None

    p1 = pg.predict(m1, data, rows=partition.test)
    p2 = pg.predict(m2, data, rows=partition.test)
    r1 = np.asarray(p1.to_arrow().column("risk").to_numpy())
    r2 = np.asarray(p2.to_arrow().column("risk").to_numpy())
    assert np.array_equal(r1, r2)
    assert np.all((r1 > 0.0) & (r1 < 1.0))

    ev = pg.evaluate(p1, bootstrap_samples=0)
    auroc = ev.metric("auroc")
    assert auroc.value is not None and auroc.value > 0.75

    imp = m1.importance
    assert imp is not None and imp.num_rows > 0
    assert imp.column_names == ["covariate_id", "name", "analysis", "concept_id", "value"]
    gains = imp.column("value").to_pylist()
    assert gains == sorted(gains, reverse=True)
    assert all(g > 0.0 for g in gains)


def test_lightgbm_early_stopping_and_hyperparameter_search() -> None:
    pytest.importorskip("lightgbm")
    data = _synthetic_prediction_data(n=360, seed=13)
    partition = pg.split(data, pg.Split(test_fraction=0.2, folds=3), seed=13)
    estimator = pg.LightGBM(
        n_trees=150,
        num_leaves=pg.Choice([7, 15]),
        max_depth=pg.Choice([None, 4]),
        learning_rate=pg.Choice([0.1, 0.3]),
        min_child_samples=pg.Choice([5, 20]),
        reg_lambda=1.0,
        bagging_folds=1,
        calibrate="none",
        early_stopping_rounds=5,
    )
    model = pg.fit(estimator, data, partition, seed=5)
    assert model.tuning is not None
    assert model.tuning.num_rows == 16
    selected_rows = [r for r in model.tuning.to_pylist() if r["selected"]]
    assert len(selected_rows) == 1
    assert isinstance(model.estimator, pg.LightGBM)
    assert 1 <= model.estimator.n_trees < 150
    assert model.cv_predictions is not None


def test_lightgbm_missing_values_preserve_explicit_zero_vs_missing_and_dense_zero() -> None:
    pytest.importorskip("lightgbm")
    # 1. Measurement missing_means_zero=False: stored 0.0 differs from absent (NaN).
    data = _synthetic_prediction_data(n=300, seed=21, with_measurement=True)
    partition = pg.split(data, pg.Split(test_fraction=0.2, folds=2), seed=21)
    estimator = pg.LightGBM(
        n_trees=30, num_leaves=15, max_depth=3, learning_rate=0.2, min_child_samples=10
    )
    model = pg.fit(estimator, data, partition, preprocessing=[], seed=21)
    ref = model._input_reference
    cols = ref.column("covariate_id").to_pylist()
    meas_col = cols.index(103)
    matrix = csr_array(
        (
            np.array([0.0, 10.0], dtype=np.float64),
            np.array([meas_col, meas_col], dtype=np.int32),
            np.array([0, 1, 1, 2], dtype=np.int32),
        ),
        shape=(3, len(cols)),
    )
    probe = Features.from_csr(matrix, ref, row_ids=np.array([0, 1, 2], dtype=np.int64))
    risks = model.fitted_estimator.predict_risk(probe)
    assert risks[1] > risks[0] + 0.3
    assert risks[1] > risks[2] + 0.3
    assert abs(risks[0] - risks[2]) < 0.15

    # Explicit 0.0 on missing_means_zero=True binary column matches unstored (0.0).
    bin_col = cols.index(101)
    m_bin = csr_array(
        (
            np.array([0.0], dtype=np.float64),
            np.array([bin_col], dtype=np.int32),
            np.array([0, 1, 1], dtype=np.int32),
        ),
        shape=(2, len(cols)),
    )
    probe_bin = Features.from_csr(m_bin, ref, row_ids=np.array([0, 1], dtype=np.int64))
    risks_bin = model.fitted_estimator.predict_risk(probe_bin)
    assert risks_bin[0] == pytest.approx(risks_bin[1], abs=1e-12)

    # 2. Non-binary missing_means_zero=True (e.g. ConceptCounts):
    # Training only sees {1.0, 5.0}. Unstored 0 at prediction routes cleanly to low-value leaf.
    cnt_ref = pa.Table.from_pylist(
        [
            {
                "covariate_id": 201,
                "name": "visit count",
                "analysis": "ConceptCounts",
                "concept_id": 201,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -365,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": True,
            }
        ],
        schema=reference_schema(),
    )
    n = 120
    vals = np.where(np.arange(n) < 60, 1.0, 5.0)
    y = np.arange(n) >= 60
    train_feat = Features.from_csr(
        csr_array((vals, (np.arange(n), np.zeros(n, dtype=np.int32))), shape=(n, 1)),
        cnt_ref,
        row_ids=np.arange(n, dtype=np.int64),
    )
    fitted = pg.LightGBM(
        n_trees=20,
        num_leaves=7,
        max_depth=2,
        learning_rate=0.2,
        min_child_samples=5,
        reg_lambda=1.0,
        bagging_folds=1,
        calibrate="none",
    ).fit(
        TrainingData(
            features=train_feat,
            outcome=y,
            days_at_risk=np.full(n, 365, dtype=np.int64),
            validation=None,
            seed=0,
            threads=1,
        )
    )
    probe_csr = csr_array(
        (
            np.array([0.0, 1.0, 5.0], dtype=np.float64),
            np.array([0, 0, 0], dtype=np.int32),
            np.array([0, 0, 1, 2, 3], dtype=np.int32),
        ),
        shape=(4, 1),
    )
    cnt_probe = Features.from_csr(probe_csr, cnt_ref, row_ids=np.arange(4, dtype=np.int64))
    cnt_risks = fitted.predict_risk(cnt_probe)
    assert cnt_risks[0] == pytest.approx(cnt_risks[1], abs=1e-12)
    assert cnt_risks[0] < 0.2
    assert cnt_risks[2] < 0.2
    assert cnt_risks[3] > 0.8


def test_lightgbm_edge_cases_and_persistence(tmp_path: Path) -> None:
    lgb = pytest.importorskip("lightgbm")
    from prognos._backends.lightgbm import LightGBMFitted, load_lightgbm
    from prognos._engine.parquet import write_parquet
    from prognos.preprocessing import RemoveRareCovariates

    data = _synthetic_prediction_data(n=120, seed=3)
    # Zero-feature fallback when RemoveRareCovariates drops every column.
    model_empty = pg.fit(
        pg.LightGBM(n_trees=10),
        data,
        preprocessing=[RemoveRareCovariates(min_fraction=0.99)],
        seed=3,
    )
    model_empty.save(tmp_path / "empty_model", min_cell_count=0)
    reloaded_empty = pg.Model.load(tmp_path / "empty_model")
    p_orig = np.asarray(
        pg.predict(model_empty, data, label="train").to_arrow().column("risk").to_numpy()
    )
    p_re = np.asarray(
        pg.predict(reloaded_empty, data, label="train").to_arrow().column("risk").to_numpy()
    )
    assert np.allclose(p_orig, p_re)
    assert reloaded_empty.importance is not None and reloaded_empty.importance.num_rows == 0

    # Unbagged persistence: estimator.json + model.txt + covariates.parquet, exact round-trip.
    model = pg.fit(
        pg.LightGBM(
            n_trees=20,
            num_leaves=15,
            max_depth=3,
            min_child_samples=5,
            reg_lambda=1.0,
            bagging_folds=1,
            calibrate="none",
        ),
        data,
        seed=3,
    )
    model.save(tmp_path / "lgb_model", min_cell_count=0)
    est_dir = tmp_path / "lgb_model" / "estimator"
    assert {p.name for p in est_dir.iterdir()} == {
        "estimator.json",
        "model.txt",
        "covariates.parquet",
    }
    loaded = pg.Model.load(tmp_path / "lgb_model")
    r_before = np.asarray(
        pg.predict(model, data, label="train").to_arrow().column("risk").to_numpy()
    )
    r_after = np.asarray(
        pg.predict(loaded, data, label="train").to_arrow().column("risk").to_numpy()
    )
    assert np.allclose(r_before, r_after, atol=1e-12)
    assert loaded.importance is not None and model.importance is not None
    assert loaded.importance.equals(model.importance)

    # Zero-row and wrong-width prediction + non-finite + covariate mismatch guards.
    ref = model._input_reference
    empty_feat = Features.from_csr(
        csr_array((0, ref.num_rows)), ref, row_ids=np.empty(0, dtype=np.int64)
    )
    assert model.fitted_estimator.predict_risk(empty_feat).shape == (0,)

    wrong_feat = Features.from_csr(
        csr_array((2, 1)), ref.take([0]), row_ids=np.array([0, 1], dtype=np.int64)
    )
    with pytest.raises(DataError, match=r"expected .* covariates"):
        model.fitted_estimator.predict_risk(wrong_feat)

    wrong_id_ref = ref.set_column(
        0, "covariate_id", pa.array(list(range(900, 900 + ref.num_rows)), type=pa.int64())
    )
    wrong_id_feat = Features.from_csr(
        csr_array((2, ref.num_rows)), wrong_id_ref, row_ids=np.array([0, 1], dtype=np.int64)
    )
    with pytest.raises(DataError, match="covariate"):
        model.fitted_estimator.predict_risk(wrong_id_feat)

    for bad_val in (np.inf, -np.inf, np.nan):
        bad_csr = csr_array(([bad_val], ([0], [0])), shape=(2, ref.num_rows))
        bad_feat = Features.from_csr(bad_csr, ref, row_ids=np.array([0, 1], dtype=np.int64))
        with pytest.raises(DataError, match="infinite or NaN"):
            model.fitted_estimator.predict_risk(bad_feat)

    # Corruption checks on saved estimator artifacts.
    with pytest.raises(DataError, match="not a saved model"):
        model.save(tmp_path / "lgb_model" / "estimator", min_cell_count=0)

    hdr_path = est_dir / "estimator.json"
    bad_hdr = json.loads(hdr_path.read_text())
    bad_hdr["format"] = "prognos.lightgbm/99.0"
    bad_path = tmp_path / "bad_format"
    model.fitted_estimator.save(bad_path)
    (bad_path / "estimator.json").write_text(json.dumps(bad_hdr))
    with pytest.raises(DataError):
        load_lightgbm(bad_path)

    missing_txt = tmp_path / "missing_txt"
    model.fitted_estimator.save(missing_txt)
    (missing_txt / "model.txt").unlink()
    with pytest.raises(DataError, match=r"no model\.txt"):
        load_lightgbm(missing_txt)

    corrupt_txt = tmp_path / "corrupt_txt"
    model.fitted_estimator.save(corrupt_txt)
    (corrupt_txt / "model.txt").write_text("not a valid lightgbm model")
    with pytest.raises(DataError, match="could not be loaded"):
        load_lightgbm(corrupt_txt)

    tampered_trees = tmp_path / "tampered_trees"
    model.fitted_estimator.save(tampered_trees)
    t_hdr = json.loads((tampered_trees / "estimator.json").read_text())
    t_hdr["n_trees"] = 999
    (tampered_trees / "estimator.json").write_text(json.dumps(t_hdr))
    with pytest.raises(DataError, match="fewer trees"):
        load_lightgbm(tampered_trees)

    null_cov = tmp_path / "null_cov"
    model.fitted_estimator.save(null_cov)
    write_parquet(
        pa.table({"covariate_id": pa.array([None], type=pa.int64())}),
        null_cov / "covariates.parquet",
    )
    with pytest.raises(DataError, match="covariates do not match"):
        load_lightgbm(null_cov)

    # Early stopping truncates saved trees cleanly; 0-row validation -> best_rounds=None.
    n = 60
    rng = np.random.default_rng(1)
    vals = np.where(np.arange(n) < 30, 0.0, 5.0)
    y = np.arange(n) >= 30
    one_ref = ref.take([0])
    train_feat = Features.from_csr(
        csr_array((vals, (np.arange(n), np.zeros(n, dtype=np.int32))), shape=(n, 1)),
        one_ref,
        row_ids=np.arange(n, dtype=np.int64),
    )
    val_feat = Features.from_csr(
        csr_array((vals[20:40], (np.arange(20), np.zeros(20, dtype=np.int32))), shape=(20, 1)),
        one_ref,
        row_ids=np.arange(20, dtype=np.int64),
    )
    es_fitted = pg.LightGBM(
        n_trees=80,
        num_leaves=7,
        max_depth=2,
        learning_rate=0.3,
        min_child_samples=5,
        reg_lambda=1.0,
        early_stopping_rounds=2,
    ).fit(
        TrainingData(
            features=train_feat,
            outcome=y,
            days_at_risk=np.full(n, 365, dtype=np.int64),
            validation=TrainingData(
                features=val_feat,
                outcome=y[20:40],
                days_at_risk=np.full(20, 365, dtype=np.int64),
                validation=None,
                seed=0,
                threads=1,
            ),
            seed=0,
            threads=1,
        )
    )
    assert isinstance(es_fitted, LightGBMFitted)
    assert es_fitted.best_rounds is not None
    assert es_fitted.n_trees == es_fitted.best_rounds
    es_dir = tmp_path / "es_saved"
    es_fitted.save(es_dir)
    reloaded_es = load_lightgbm(es_dir)
    assert reloaded_es._booster is not None
    assert int(reloaded_es._booster.num_trees()) == es_fitted.best_rounds
    assert np.allclose(
        es_fitted.predict_risk(val_feat), reloaded_es.predict_risk(val_feat), atol=1e-12
    )

    empty_ref = one_ref.slice(0, 0)
    zero_fit = pg.LightGBM(n_trees=5, num_leaves=7, learning_rate=0.1, reg_lambda=1.0).fit(
        TrainingData(
            features=Features.from_csr(
                csr_array((n, 0), dtype=np.float32),
                empty_ref,
                row_ids=np.arange(n, dtype=np.int64),
            ),
            outcome=y,
            days_at_risk=np.full(n, 365, dtype=np.int64),
            validation=TrainingData(
                features=Features.from_csr(
                    csr_array((0, 0), dtype=np.float32),
                    empty_ref,
                    row_ids=np.arange(0, dtype=np.int64),
                ),
                outcome=np.zeros(0, dtype=bool),
                days_at_risk=np.zeros(0, dtype=np.int64),
                validation=None,
                seed=0,
                threads=1,
            ),
            seed=0,
            threads=1,
        )
    )
    assert zero_fit.best_rounds is None

    # Validation / spec / single-class checks.
    with pytest.raises(DataError, match="both outcomes and non-outcomes"):
        pg.LightGBM(
            n_trees=5,
            num_leaves=7,
            learning_rate=0.1,
            min_child_samples=1,
            reg_lambda=1.0,
            bagging_folds=1,
            calibrate="none",
        ).fit(
            TrainingData(
                features=train_feat,
                outcome=np.ones(n, dtype=bool),
                days_at_risk=np.full(n, 365, dtype=np.int64),
                validation=None,
                seed=0,
                threads=1,
            )
        )
    with pytest.raises(DataError, match="different numbers of rows"):
        pg.LightGBM(
            n_trees=5,
            num_leaves=7,
            learning_rate=0.1,
            reg_lambda=1.0,
            bagging_folds=1,
            calibrate="none",
        ).fit(
            TrainingData(
                features=train_feat,
                outcome=y[:10],
                days_at_risk=np.full(n, 365, dtype=np.int64),
                validation=None,
                seed=0,
                threads=1,
            )
        )
    with pytest.raises(SpecError):
        pg.LightGBM(early_stopping_rounds=pg.Choice([5, 10]))  # type: ignore[arg-type]
    for bad_depth in (0, -1, -2, True):
        with pytest.raises(SpecError):
            pg.LightGBM(max_depth=bad_depth)  # type: ignore[arg-type]
    with pytest.raises(SpecError):
        pg.LightGBM(min_child_weight=-0.1)
    with pytest.raises(SpecError):
        pg.LightGBM(reg_lambda=-1.0)

    # Multi-threaded subsample determinism across CV search, including Choice regularization.
    data2 = _synthetic_prediction_data(n=240, seed=17)
    part2 = pg.split(data2, pg.Split(test_fraction=0.25, folds=2), seed=17)
    spec_cv = pg.LightGBM(
        n_trees=pg.Choice([20, 40]),
        num_leaves=7,
        max_depth=3,
        learning_rate=0.2,
        min_child_samples=5,
        min_child_weight=pg.Choice([0.5, 2.0]),
        reg_lambda=pg.Choice([0.5, 1.5]),
        subsample=0.8,
        early_stopping_rounds=5,
    )
    m_a = pg.fit(spec_cv, data2, part2, seed=17, threads=2)
    m_b = pg.fit(spec_cv, data2, part2, seed=17, threads=2)
    assert m_a.provenance.spec_hash == m_b.provenance.spec_hash
    r_a = np.asarray(pg.predict(m_a, data2, rows=part2.test).to_arrow().column("risk").to_numpy())
    r_b = np.asarray(pg.predict(m_b, data2, rows=part2.test).to_arrow().column("risk").to_numpy())
    assert np.array_equal(r_a, r_b)
    del rng
    assert lgb.__version__


def test_missing_lightgbm_dependency_gives_install_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("lightgbm")
    data = _synthetic_prediction_data(n=40, seed=9)
    model = pg.fit(pg.LightGBM(n_trees=5, max_depth=2, min_child_samples=2), data, seed=9)
    model_dir = tmp_path / "saved"
    model.save(model_dir, min_cell_count=0)

    ref = data.covariate_data.reference.take([0])
    feats = Features.from_csr(
        csr_array((np.ones(4), (np.arange(4), np.zeros(4, dtype=np.int32))), shape=(4, 1)),
        ref,
    )
    training = TrainingData(
        features=feats,
        outcome=np.array([True, False, True, False]),
        days_at_risk=np.full(4, 365, dtype=np.int64),
        validation=None,
        seed=0,
        threads=1,
    )

    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "lightgbm":
            raise ImportError("no lightgbm")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.delitem(sys.modules, "lightgbm", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(MissingDependencyError, match=r"prognos\[lightgbm\]"):
        pg.LightGBM(
            n_trees=5,
            num_leaves=7,
            max_depth=2,
            learning_rate=0.1,
            min_child_samples=1,
            reg_lambda=1.0,
            bagging_folds=1,
            calibrate="none",
        ).fit(training)
    with pytest.raises(MissingDependencyError, match=r"prognos\[lightgbm\]"):
        pg.LightGBM().load_fitted(model_dir / "estimator")


def test_lightgbm_fold_cache_and_nan_candidate_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    lgb = pytest.importorskip("lightgbm")
    import prognos._backends.lightgbm as lgb_mod
    from prognos._backends.lightgbm import (
        _prepare_csr_lightgbm,
        _prepare_csr_lightgbm_zero_missing,
        lightgbm_fold_cache,
    )
    from prognos._fitting import Candidate, cross_validate

    data = _synthetic_prediction_data(n=200, seed=21, with_measurement=True)
    row_ids = np.asarray(data.population.column("row_id").to_numpy(), dtype=np.int64)
    outcome = np.asarray(data.population.column("outcome").to_numpy(), dtype=bool)
    days = np.asarray(data.population.column("days_at_risk").to_numpy(), dtype=np.int64)
    features = Features.from_csr(
        data.covariate_data.to_csr(), data.covariate_data.reference, row_ids=row_ids
    )

    ds_calls = 0
    prep_calls = 0
    legacy_nan_calls = 0
    orig_ds = lgb.Dataset
    orig_prep = _prepare_csr_lightgbm_zero_missing
    orig_legacy = _prepare_csr_lightgbm

    def counting_ds(*args: object, **kwargs: object) -> object:
        nonlocal ds_calls
        ds_calls += 1
        return orig_ds(*args, **kwargs)

    def counting_prep(f: Features) -> csr_array:
        nonlocal prep_calls
        prep_calls += 1
        return orig_prep(f)

    def counting_legacy(f: Features) -> csr_array:
        nonlocal legacy_nan_calls
        legacy_nan_calls += 1
        return orig_legacy(f)

    monkeypatch.setattr(lgb, "Dataset", counting_ds)
    monkeypatch.setattr(lgb_mod, "_prepare_csr_lightgbm_zero_missing", counting_prep)
    monkeypatch.setattr(lgb_mod, "_prepare_csr_lightgbm", counting_legacy)

    # Decreasing min_child_samples explicitly tests feature_pre_filter=False on reused Datasets.
    opts = [
        Candidate(
            pg.LightGBM(
                n_trees=6, num_leaves=7, learning_rate=0.2, min_child_samples=m, reg_lambda=1.0
            ),
            {"min_child_samples": m},
        )
        for m in (25, 10, 5)
    ]
    folds = [np.arange(0, 100, dtype=np.int64), np.arange(100, 200, dtype=np.int64)]
    cv = cross_validate(
        opts,
        (),
        features,
        outcome,
        days,
        np.arange(200, dtype=np.int64),
        folds,
        scorer=lambda risk, y: -float(np.mean((risk - y) ** 2)),
        seed=0,
        threads=1,
    )
    assert len(cv.scores) == 3
    # 2 folds * (dtrain, dval) Datasets; zero legacy explicit-NaN CSR preparations;
    # 2 folds * (dval, held) zero-missing CSR preparations (dtrain uses _split_csr_cnt_lab).
    assert ds_calls == 4
    assert legacy_nan_calls == 0
    assert prep_calls == 4
    assert getattr(lgb_mod._LIGHTGBM_CACHE, "entries", None) is None

    # predict_risk inside lightgbm_fold_cache reuses prepared CSR; NaN candidate is skipped.
    fitted = pg.LightGBM(
        n_trees=8,
        num_leaves=7,
        learning_rate=0.2,
        min_child_samples=5,
        reg_lambda=1.0,
        bagging_folds=1,
        calibrate="none",
    ).fit(
        TrainingData(
            features=features,
            outcome=outcome,
            days_at_risk=days,
            validation=None,
            seed=0,
            threads=1,
        )
    )
    pred_prep_calls = 0

    def count_pred_prep(f: Features) -> csr_array:
        nonlocal pred_prep_calls
        pred_prep_calls += 1
        return orig_prep(f)

    monkeypatch.setattr(lgb_mod, "_prepare_csr_lightgbm_zero_missing", count_pred_prep)
    with lightgbm_fold_cache():
        p1 = fitted.predict_risk(features)
        p2 = fitted.predict_risk(features)
    assert pred_prep_calls == 1
    assert np.array_equal(p1, p2)

    calls = 0

    def nan_first(_risk: np.ndarray, _y: np.ndarray) -> float:
        nonlocal calls
        calls += 1
        return float("nan") if calls == 1 else -0.5

    cv_nan = cross_validate(
        opts[:2],
        (),
        features,
        outcome,
        days,
        np.arange(200, dtype=np.int64),
        folds,
        scorer=nan_first,
        seed=0,
        threads=1,
    )
    assert cv_nan.selected == 1


@pytest.mark.slow
def test_lightgbm_eunomia_end_to_end_validate_recalibrate_export_and_report(
    cdm: pg.CdmDatabase, eunomia_cache: Path, tmp_path: Path
) -> None:
    from .conftest import no_bootstrap_context

    pytest.importorskip("lightgbm")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = pg.develop(
            PROBLEM,
            cdm,
            estimator=pg.LightGBM(
                n_trees=40, num_leaves=15, max_depth=3, learning_rate=0.1, min_child_samples=10
            ),
            split=pg.Split(test_fraction=0.25, folds=2),
            cache=eunomia_cache,
            seed=0,
        )
        val = pg.validate(result.model, cdm, cache=eunomia_cache, seed=0)
        recal = pg.recalibrate(val, seed=0)

    assert result.evaluation["test"].metric("auroc").value is not None
    assert recal.model.adjustment is not None

    export_dir = tmp_path / "export"
    result.export(export_dir, min_cell_count=5)
    truth = development_truth(result)
    audit_counts(export_dir, truth, 5, kind="development")
    for label in ("train", "cv", "test"):
        check_risk_tables(export_dir, 5, [label])

    report_path = tmp_path / "report.html"
    result.report(report_path, min_cell_count=5)
    html_text = report_path.read_text(encoding="utf-8")
    assert "gradient-boosted decision trees" in html_text
    assert "handled natively by the trees" in html_text
    assert "Covariates enter the model linearly" not in html_text

    study = pg.Study(
        name="lgb-study",
        analyses=[
            pg.Analysis(
                problem=PROBLEM,
                estimator=pg.LightGBM(
                    n_trees=30, num_leaves=15, max_depth=3, learning_rate=0.1, min_child_samples=10
                ),
            )
        ],
    )
    study.save(tmp_path / "study")
    loaded = pg.Study.load(tmp_path / "study")
    assert loaded == study
    with warnings.catch_warnings(), no_bootstrap_context():
        warnings.simplefilter("ignore")
        run_res = pg.run(loaded, cdm, output=tmp_path / "run_out")
    assert run_res.failures.num_rows == 0
    zip_path = tmp_path / "site.zip"
    run_res.export(zip_path)
    collected = pg.collect([zip_path])
    assert len(collected.developments) == 1


def test_lightgbm_tier1_serial_folds_max_bin_float32_and_pre_filter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("lightgbm")
    from concurrent.futures import ThreadPoolExecutor

    import prognos._backends.lightgbm as lgb_mod
    import prognos._fitting as fitting

    # 1. LightGBM keeps CV folds serial (no concurrent C++ threads) even at threads=6
    monkeypatch.setattr(fitting, "_available_memory_bytes", lambda: 64 * 1024**3)
    pool_workers: list[int | None] = []
    orig_pool = fitting.ThreadPoolExecutor

    def spy_pool(max_workers: int | None = None) -> ThreadPoolExecutor:
        pool_workers.append(max_workers)
        return orig_pool(max_workers=max_workers)

    monkeypatch.setattr(fitting, "ThreadPoolExecutor", spy_pool)
    data = _synthetic_prediction_data(n=240, seed=11, with_measurement=True)
    partition = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=11)
    spec = pg.LightGBM(
        n_trees=15,
        num_leaves=15,
        learning_rate=pg.Choice((0.05, 0.1)),
        min_child_samples=10,
        max_bin=63,
        early_stopping_rounds=5,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_seq = pg.fit(spec, data, partition, seed=11, threads=1)
        assert pool_workers == []
        m_multi = pg.fit(spec, data, partition, seed=11, threads=6)
        assert pool_workers == []

    p_seq = np.asarray(
        pg.predict(m_seq, data, rows=partition.test).to_arrow().column("risk").to_numpy(),
        dtype=np.float64,
    )
    p_multi = np.asarray(
        pg.predict(m_multi, data, rows=partition.test).to_arrow().column("risk").to_numpy(),
        dtype=np.float64,
    )
    assert np.allclose(p_seq, p_multi, rtol=1e-12, atol=1e-12)

    save_dir = tmp_path / "lgb_tier1"
    m_seq.save(save_dir)
    loaded = pg.Model.load(save_dir)
    assert loaded.estimator == m_seq.estimator
    assert isinstance(loaded.estimator, pg.LightGBM) and loaded.estimator.max_bin == 63

    # 2. float32 CSR passes _C_API_DTYPE_FLOAT32 cleanly through LightGBM C-API without upcast
    import lightgbm as lgb

    f32_mat = data.covariate_data.to_csr().astype(np.float32)
    buf, c_dtype = lgb_mod._lgb_csr_data_buffer(f32_mat.data)
    assert buf.dtype == np.float32
    assert c_dtype == lgb_mod._C_API_DTYPE_FLOAT32
    outcome = np.asarray(data.population.column("outcome").to_numpy(), dtype=np.float32)
    ds_params = {
        "zero_as_missing": False,
        "feature_pre_filter": True,
        "min_data_in_leaf": 5,
        "max_bin": 63,
        "is_enable_sparse": False,
        "force_row_wise": True,
        "deterministic": True,
        "num_threads": 1,
        "verbose": -1,
    }
    ds_f32 = lgb_mod._lgb_dataset_from_csr(lgb, f32_mat, label=outcome, dataset_params=ds_params)
    bst_f32 = lgb.train(
        {
            **{k: v for k, v in ds_params.items() if k != "min_data_in_leaf"},
            "objective": "binary",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "min_child_samples": 5,
            "seed": 0,
        },
        ds_f32,
        num_boost_round=10,
    )
    risks_f32 = lgb_mod._lgb_predict_csr(bst_f32, f32_mat, num_iteration=10)
    assert risks_f32.shape == (f32_mat.shape[0],)
    assert np.all(np.isfinite(risks_f32))
    assert np.all((risks_f32 >= 0.0) & (risks_f32 <= 1.0))

    # 3. _resolve_lgb_pre_filter behavior: standalone vs scoped cache vs bare cache
    assert lgb_mod._resolve_lgb_pre_filter(20) == (True, 20)
    with lgb_mod.lightgbm_fold_cache():
        assert lgb_mod._resolve_lgb_pre_filter(20) == (False, None)
    with lgb_mod.lightgbm_fold_cache(min_child_samples=5):
        assert lgb_mod._resolve_lgb_pre_filter(25) == (True, 5)
        assert lgb_mod._resolve_lgb_pre_filter(5) == (True, 5)
        assert lgb_mod._resolve_lgb_pre_filter(3) == (False, None)


def test_lightgbm_tier2_zero_nan_labs_parity_all_lab_and_residual_offset(tmp_path: Path) -> None:
    """Zero-NaN AddFeaturesFrom matches explicit-NaN GT (incl. exact 0.0 labs) + residual offset."""
    lgb = pytest.importorskip("lightgbm")
    import prognos._backends.lightgbm as lgb_mod
    from prognos._backends.lightgbm import fit_lightgbm, load_lightgbm

    rng = np.random.default_rng(101)
    n_tr, n_va = 300, 100
    n_tot = n_tr + n_va
    # Build CSR with 2 binary/count cols + 3 lab cols (incl. explicitly stored 0.0 lab values!).
    rows_l: list[int] = []
    cols_l: list[int] = []
    vals_l: list[float] = []
    y_logit = np.full(n_tot, -1.0, dtype=np.float64)
    for i in range(n_tot):
        if rng.random() < 0.35:
            rows_l.append(i)
            cols_l.append(0)
            vals_l.append(1.0)
            y_logit[i] += 1.1
        if rng.random() < 0.25:
            c_val = float(rng.integers(1, 5))
            rows_l.append(i)
            cols_l.append(1)
            vals_l.append(c_val)
            y_logit[i] += 0.25 * c_val
        # Lab col 2: observed 40% of the time with explicit 0.0, negative, and positive readings.
        if rng.random() < 0.40:
            rows_l.append(i)
            cols_l.append(2)
            v = 0.0 if rng.random() < 0.35 else float(rng.normal(0.0, 1.5))
            vals_l.append(v)
            y_logit[i] += 0.9 if v == 0.0 else (0.5 * v)
        # Lab col 3: pure presence of exact 0.0 (only 0.0 when observed, else absent!)
        if rng.random() < 0.30:
            rows_l.append(i)
            cols_l.append(3)
            vals_l.append(0.0)
            y_logit[i] += 1.4
        # Lab col 4: completely unobserved (all missing)

    mat = csr_array(
        (np.array(vals_l, dtype=np.float64), (np.array(rows_l), np.array(cols_l))),
        shape=(n_tot, 5),
    )
    ref_rows = [
        {
            "covariate_id": 100 + j,
            "name": f"f{j}",
            "analysis": "Concepts" if j < 2 else "MeasurementValues",
            "concept_id": 100 + j,
            "unit_concept_id": None,
            "value_concept_id": None,
            "window_start": -30,
            "window_end": -1,
            "is_binary": j == 0,
            "missing_means_zero": j < 2,
        }
        for j in range(5)
    ]
    ref = pa.Table.from_pylist(ref_rows, schema=reference_schema())
    outcome = rng.random(n_tot) < (1.0 / (1.0 + np.exp(-y_logit)))
    days = np.full(n_tot, 365, dtype=np.int64)
    f_tr = Features.from_csr(mat[:n_tr], ref, row_ids=np.arange(n_tr, dtype=np.int64))
    f_va = Features.from_csr(mat[n_tr:], ref, row_ids=np.arange(n_tr, n_tot, dtype=np.int64))

    # Ground truth via legacy explicit-NaN preparation
    x_tr_gt = lgb_mod._prepare_csr_lightgbm(f_tr)
    x_va_gt = lgb_mod._prepare_csr_lightgbm(f_va)
    dp = {
        "zero_as_missing": False,
        "feature_pre_filter": True,
        "min_data_in_leaf": 10,
        "max_bin": 63,
        "is_enable_sparse": False,
        "force_row_wise": True,
        "deterministic": True,
        "data_random_seed": 7,
        "num_threads": 1,
        "verbose": -1,
    }
    dtr_gt = lgb_mod._lgb_dataset_from_csr(
        lgb, x_tr_gt, label=outcome[:n_tr].astype(np.float32), dataset_params=dp
    )
    dva_gt = lgb_mod._lgb_dataset_from_csr(
        lgb, x_va_gt, label=outcome[n_tr:].astype(np.float32), reference=dtr_gt, dataset_params=dp
    )
    bst_gt = lgb.train(
        {
            **{k: v for k, v in dp.items() if k != "min_data_in_leaf"},
            "objective": "binary",
            "metric": "binary_logloss",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "min_child_samples": 10,
            "lambda_l2": 1.0,
            "seed": 7,
            "feature_fraction_seed": 7,
            "bagging_seed": 7,
        },
        dtr_gt,
        num_boost_round=15,
        valid_sets=[dva_gt],
        callbacks=[lgb.early_stopping(10, verbose=False)],
    )
    p_gt = lgb_mod._lgb_predict_csr(bst_gt, x_va_gt, num_iteration=bst_gt.best_iteration)

    # New zero-NaN AddFeaturesFrom path via fit_lightgbm
    spec = pg.LightGBM(
        n_trees=15,
        num_leaves=15,
        learning_rate=0.1,
        min_child_samples=10,
        min_child_weight=1.0,
        reg_lambda=1.0,
        max_bin=63,
        early_stopping_rounds=10,
    )
    td_va = TrainingData(
        features=f_va,
        outcome=outcome[n_tr:],
        days_at_risk=days[n_tr:],
        validation=None,
        seed=7,
        threads=1,
    )
    td_tr = TrainingData(
        features=f_tr,
        outcome=outcome[:n_tr],
        days_at_risk=days[:n_tr],
        validation=td_va,
        seed=7,
        threads=1,
    )
    fitted = fit_lightgbm(spec, td_tr)
    p_zm = fitted.predict_risk(f_va)
    assert np.max(np.abs(p_gt - p_zm)) < 1e-12

    # Save / reload preserves zero_as_missing_labs and exact predictions
    save_dir = tmp_path / "lgb_zm"
    fitted.save(save_dir)
    header = json.loads((save_dir / "estimator.json").read_text(encoding="utf-8"))
    assert header.get("zero_as_missing_labs") is True
    loaded = load_lightgbm(save_dir)
    assert np.array_equal(p_zm, loaded.predict_risk(f_va))
    assert np.allclose(fitted.predict_margin(f_va), loaded.predict_margin(f_va), rtol=1e-12)

    # All-lab edge case (cnt_cols == 0)
    lab_ref = ref.slice(2, 3)
    f_tr_lab = Features.from_csr(mat[:n_tr, 2:], lab_ref, row_ids=np.arange(n_tr, dtype=np.int64))
    f_va_lab = Features.from_csr(
        mat[n_tr:, 2:], lab_ref, row_ids=np.arange(n_tr, n_tot, dtype=np.int64)
    )
    fitted_lab = fit_lightgbm(
        spec,
        TrainingData(
            features=f_tr_lab,
            outcome=outcome[:n_tr],
            days_at_risk=days[:n_tr],
            validation=TrainingData(
                features=f_va_lab,
                outcome=outcome[n_tr:],
                days_at_risk=days[n_tr:],
                validation=None,
                seed=7,
                threads=1,
            ),
            seed=7,
            threads=1,
        ),
    )
    p_lab = fitted_lab.predict_risk(f_va_lab)
    assert np.all(np.isfinite(p_lab)) and np.all((p_lab >= 0.0) & (p_lab <= 1.0))

    # Residual offset boosting + allow_zero_trees=True returns 0 trees when tree 1 worsens val loss
    # Construct a spurious feature aligned with train residuals and inverted on val so tree 1 hurts.
    spurious_tr = np.where(outcome[:n_tr], 1.0, -1.0)[:, None]
    spurious_va = np.where(outcome[n_tr:], -1.0, 1.0)[:, None]
    noise_x = csr_array(np.vstack([spurious_tr, spurious_va]))
    noise_ref = pa.Table.from_pylist(
        [
            {
                "covariate_id": 200,
                "name": "n0",
                "analysis": "Concepts",
                "concept_id": 200,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -30,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": True,
            }
        ],
        schema=reference_schema(),
    )
    nf_tr = Features.from_csr(noise_x[:n_tr], noise_ref, row_ids=np.arange(n_tr, dtype=np.int64))
    nf_va = Features.from_csr(
        noise_x[n_tr:], noise_ref, row_ids=np.arange(n_tr, n_tot, dtype=np.int64)
    )
    z_fit = fit_lightgbm(
        pg.LightGBM(
            n_trees=10,
            num_leaves=15,
            learning_rate=0.3,
            min_child_samples=5,
            min_child_weight=1.0,
            reg_lambda=1.0,
            early_stopping_rounds=5,
        ),
        TrainingData(
            features=nf_tr,
            outcome=outcome[:n_tr],
            days_at_risk=days[:n_tr],
            validation=TrainingData(
                features=nf_va,
                outcome=outcome[n_tr:],
                days_at_risk=days[n_tr:],
                validation=None,
                seed=7,
                threads=1,
            ),
            seed=7,
            threads=1,
        ),
        train_init_score=y_logit[:n_tr],
        val_init_score=y_logit[n_tr:],
        allow_zero_trees=True,
    )
    assert z_fit.n_trees == 0
    assert z_fit.best_rounds == 0
    assert np.all(z_fit.predict_margin(nf_va) == 0.0)
    z_dir = tmp_path / "lgb_zero_trees"
    z_fit.save(z_dir)
    z_loaded = load_lightgbm(z_dir)
    assert z_loaded.n_trees == 0
    assert np.all(z_loaded.predict_margin(nf_va) == 0.0)


def test_lightgbm_tier2_defaults_bagging_platt_and_auto_mcw(tmp_path: Path) -> None:
    """Default LightGBM runs 5-fold person-grouped bagging + OOF Platt + zero-NaN persistence."""
    pytest.importorskip("lightgbm")
    from prognos._backends.lightgbm import LightGBMFitted, load_lightgbm

    data = _synthetic_prediction_data(n=320, seed=42, with_measurement=True)
    sp = pg.Split(test_fraction=0.25, folds=2)
    spec = pg.LightGBM(n_trees=25, min_child_samples=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dev = pg.develop(PROBLEM, data, estimator=spec, split=sp, seed=42)
    fitted = dev.model.fitted_estimator
    assert isinstance(fitted, LightGBMFitted)
    assert fitted.n_bags == 5
    assert fitted.platt_calibration is not None
    assert fitted.platt_calibration[1] > 0.0
    assert fitted._zero_as_missing_labs is True
    assert dev.model.tuning is not None and dev.model.tuning.num_rows == 6

    # PreparedSplit parity with default LightGBM
    with pg.prepare(
        data, dev.partition, preprocessing=spec.default_preprocessing(), seed=42
    ) as prep:
        m_prep = pg.fit(spec, prep, seed=42)
    p_dev = np.asarray(
        pg.predict(dev.model, data, rows=dev.partition.test).to_arrow().column("risk").to_numpy()
    )
    p_prep = np.asarray(
        pg.predict(m_prep, data, rows=dev.partition.test).to_arrow().column("risk").to_numpy()
    )
    assert np.allclose(p_dev, p_prep, atol=1e-12)

    # Save / reload round-trip of multi-bag + Platt + zero_as_missing_labs artifact
    save_dir = tmp_path / "lgb_bagged"
    dev.model.save(save_dir, min_cell_count=0)
    est_dir = save_dir / "estimator"
    expected_files = {
        "estimator.json",
        "covariates.parquet",
        *(f"model_{k}.txt" for k in range(5)),
    }
    assert {p.name for p in est_dir.iterdir()} == expected_files
    loaded = pg.Model.load(save_dir)
    assert isinstance(loaded.fitted_estimator, LightGBMFitted)
    assert loaded.fitted_estimator.n_bags == 5
    assert loaded.fitted_estimator.platt_calibration == pytest.approx(fitted.platt_calibration)
    p_loaded = np.asarray(
        pg.predict(loaded, data, rows=dev.partition.test).to_arrow().column("risk").to_numpy()
    )
    assert np.allclose(p_dev, p_loaded, atol=1e-12)
    assert loaded.importance is not None and dev.model.importance is not None
    assert loaded.importance.equals(dev.model.importance)

    # Missing model_3.txt raises DataError
    missing_bag = tmp_path / "missing_lgb_bag"
    fitted.save(missing_bag)
    (missing_bag / "model_3.txt").unlink()
    with pytest.raises(DataError, match=r"model_3\.txt"):
        load_lightgbm(missing_bag)


def test_lightgbm_non_finite_validation_and_negative_near_zero_sign() -> None:
    """Non-finite values raise DataError on fit & predict (with/without labs); near-zero sign."""
    pytest.importorskip("lightgbm")
    from prognos._backends.lightgbm import _LGB_ZERO_SHIFT, _split_csr_cnt_lab, fit_lightgbm

    # 1. Sign preservation on sub-threshold negative lab values (both all-lab & mixed, f64 & f32).
    for dtype in (np.float64, np.float32):
        raw_vals = np.array([-1e-34, -1e-35, -1e-36, -0.0, 0.0, 1e-36, 1e-35, 1e-34], dtype=dtype)
        all_lab = csr_array(
            (raw_vals, (np.arange(raw_vals.size), np.zeros(raw_vals.size, dtype=np.int32))),
            shape=(raw_vals.size, 1),
        )
        cnt_a, lab_a = _split_csr_cnt_lab(all_lab, np.array([True]))
        assert cnt_a is None and lab_a is not None
        expected = np.array(
            [
                -1e-34,
                -_LGB_ZERO_SHIFT,
                -_LGB_ZERO_SHIFT,
                _LGB_ZERO_SHIFT,
                _LGB_ZERO_SHIFT,
                _LGB_ZERO_SHIFT,
                _LGB_ZERO_SHIFT,
                1e-34,
            ],
            dtype=dtype,
        )
        assert np.array_equal(lab_a.data, expected)

        # Mixed count + lab columns.
        mixed = csr_array(
            (
                np.concatenate([np.ones(raw_vals.size, dtype=dtype), raw_vals]),
                (
                    np.concatenate([np.arange(raw_vals.size), np.arange(raw_vals.size)]),
                    np.concatenate(
                        [
                            np.zeros(raw_vals.size, dtype=np.int32),
                            np.ones(raw_vals.size, dtype=np.int32),
                        ]
                    ),
                ),
            ),
            shape=(raw_vals.size, 2),
        )
        cnt_m, lab_m = _split_csr_cnt_lab(mixed, np.array([False, True]))
        assert cnt_m is not None and lab_m is not None
        assert np.array_equal(lab_m.data, expected)

    # 2. NaN, +inf, -inf raise DataError on BOTH fit and predict with AND without measurement labs.
    spec = pg.LightGBM(
        n_trees=5,
        num_leaves=7,
        learning_rate=0.2,
        min_child_samples=5,
        reg_lambda=1.0,
        bagging_folds=1,
        calibrate="none",
    )
    for with_measurement in (False, True):
        data = _synthetic_prediction_data(n=120, seed=19, with_measurement=with_measurement)
        row_ids = np.asarray(data.population.column("row_id").to_numpy(), dtype=np.int64)
        outcome = np.asarray(data.population.column("outcome").to_numpy(), dtype=np.bool_)
        days = np.asarray(data.population.column("days_at_risk").to_numpy(), dtype=np.int64)
        ref = data.covariate_data.reference
        base_csr = data.covariate_data.to_csr()
        clean_feats = Features.from_csr(base_csr, ref, row_ids=row_ids)
        fitted = fit_lightgbm(
            spec,
            TrainingData(
                features=clean_feats,
                outcome=outcome,
                days_at_risk=days,
                validation=None,
                seed=0,
                threads=1,
            ),
        )
        assert fitted._zero_as_missing_labs is with_measurement
        # Test corrupting both col 0 (count) and last col (lab when with_measurement=True).
        target_cols = (0, ref.num_rows - 1) if with_measurement else (0,)
        for col_idx in target_cols:
            for bad_val in (np.nan, np.inf, -np.inf):
                bad_mat = csr_array(
                    (
                        np.array([bad_val], dtype=np.float64),
                        (np.array([0], dtype=np.int32), np.array([col_idx], dtype=np.int32)),
                    ),
                    shape=base_csr.shape,
                )
                bad_feats = Features.from_csr(bad_mat, ref, row_ids=row_ids)
                with pytest.raises(DataError, match="infinite or NaN"):
                    fit_lightgbm(
                        spec,
                        TrainingData(
                            features=bad_feats,
                            outcome=outcome,
                            days_at_risk=days,
                            validation=None,
                            seed=0,
                            threads=1,
                        ),
                    )
                with pytest.raises(DataError, match="infinite or NaN"):
                    fitted.predict_risk(bad_feats)
                with pytest.raises(DataError, match="infinite or NaN"):
                    fitted.predict_margin(bad_feats)


def test_lightgbm_multiclass_booster_rejected_without_overflow(tmp_path: Path) -> None:
    """Multiclass model.txt (num_class=3 / num_tree_per_iteration=3) raises DataError safely."""
    lgb = pytest.importorskip("lightgbm")
    from prognos._backends.lightgbm import (
        LightGBMFitted,
        _lgb_predict_csr,
        fit_lightgbm,
        load_lightgbm,
    )

    data = _synthetic_prediction_data(n=90, seed=3)
    row_ids = np.asarray(data.population.column("row_id").to_numpy(), dtype=np.int64)
    outcome = np.asarray(data.population.column("outcome").to_numpy(), dtype=np.bool_)
    days = np.asarray(data.population.column("days_at_risk").to_numpy(), dtype=np.int64)
    ref = data.covariate_data.reference
    csr = data.covariate_data.to_csr()
    feats = Features.from_csr(csr, ref, row_ids=row_ids)

    spec = pg.LightGBM(
        n_trees=4,
        num_leaves=7,
        learning_rate=0.2,
        min_child_samples=5,
        reg_lambda=1.0,
        bagging_folds=1,
        calibrate="none",
    )
    fitted = fit_lightgbm(
        spec,
        TrainingData(
            features=feats,
            outcome=outcome,
            days_at_risk=days,
            validation=None,
            seed=0,
            threads=1,
        ),
    )

    # Train a real 3-class LightGBM booster with matching feature count and >= n_trees trees.
    y_multi = np.arange(90, dtype=np.int32) % 3
    d_multi = lgb.Dataset(csr.toarray(), label=y_multi, free_raw_data=False)
    mc_booster = lgb.train(
        {
            "objective": "multiclass",
            "num_class": 3,
            "num_leaves": 7,
            "min_child_samples": 5,
            "verbose": -1,
            "num_threads": 1,
        },
        d_multi,
        num_boost_round=4,
    )
    assert int(mc_booster.num_model_per_iteration()) == 3
    assert int(mc_booster.num_feature()) == ref.num_rows

    # 1. Loading a tampered directory containing multiclass model.txt raises DataError.
    tampered = tmp_path / "tampered_multiclass"
    fitted.save(tampered)
    mc_booster.save_model(str(tampered / "model.txt"))
    with pytest.raises(DataError, match="single-output"):
        load_lightgbm(tampered)

    # 2. Direct _lgb_predict_csr and LightGBMFitted.predict_risk reject multiclass safely.
    with pytest.raises(DataError, match="single-output"):
        _lgb_predict_csr(mc_booster, csr, num_iteration=4)
    mc_fitted = LightGBMFitted(
        mc_booster,
        covariate_ids=ref.column("covariate_id").to_numpy(zero_copy_only=False),
        n_trees=4,
    )
    with pytest.raises(DataError, match="single-output"):
        mc_fitted.predict_risk(feats)


def test_lightgbm_bagging_fold_cache_no_oof_leak_and_prepared_cap() -> None:
    """Bagged LightGBM must not leak ephemeral oof_features into shared prepared cache."""
    pytest.importorskip("lightgbm")
    from prognos._backends.lightgbm import fit_lightgbm, lightgbm_fold_cache

    for with_measurement in (False, True):
        data = _synthetic_prediction_data(n=180, seed=5, with_measurement=with_measurement)
        row_ids = np.asarray(data.population.column("row_id").to_numpy(), dtype=np.int64)
        person_ids = np.asarray(data.population.column("person_id").to_numpy(), dtype=np.int64)
        outcome = np.asarray(data.population.column("outcome").to_numpy(), dtype=np.bool_)
        days = np.asarray(data.population.column("days_at_risk").to_numpy(), dtype=np.int64)
        feats = Features.from_csr(
            data.covariate_data.to_csr(), data.covariate_data.reference, row_ids=row_ids
        )
        td = TrainingData(
            features=feats,
            outcome=outcome,
            days_at_risk=days,
            person_ids=person_ids,
            validation=None,
            seed=5,
            threads=1,
        )
        spec = pg.LightGBM(
            n_trees=8,
            num_leaves=7,
            learning_rate=0.2,
            min_child_samples=5,
            reg_lambda=1.0,
            bagging_folds=3,
            calibrate="platt",
        )
        shared_entries: dict[Any, Any] = {}
        shared_prepared: dict[Any, Any] = {}
        with lightgbm_fold_cache(entries=shared_entries, prepared=shared_prepared, max_prepared=2):
            fitted = fit_lightgbm(spec, td)
            assert len(shared_prepared) == 0
            assert len(shared_entries) == 0

            # FIFO cap bounds prepared cache on distinct Features objects.
            f1 = Features.from_csr(feats.to_csr(), feats.reference, row_ids=row_ids)
            f2 = Features.from_csr(feats.to_csr(), feats.reference, row_ids=row_ids)
            f3 = Features.from_csr(feats.to_csr(), feats.reference, row_ids=row_ids)
            fitted.predict_risk(f1)
            fitted.predict_risk(f2)
            assert len(shared_prepared) == 2
            fitted.predict_risk(f3)
            assert len(shared_prepared) == 2


def test_lightgbm_zero_feature_roundtrip_residuals_layout_and_header_guards(
    tmp_path: Path,
) -> None:
    """Verify n_features=0 + allow_zero_trees, residual hooks, flipped missing_means_zero, JSON."""
    pytest.importorskip("lightgbm")
    from prognos._backends.lightgbm import fit_lightgbm, load_lightgbm

    data = _synthetic_prediction_data(n=120, seed=13, with_measurement=True)
    row_ids = np.asarray(data.population.column("row_id").to_numpy(), dtype=np.int64)
    outcome = np.asarray(data.population.column("outcome").to_numpy(), dtype=np.bool_)
    days = np.asarray(data.population.column("days_at_risk").to_numpy(), dtype=np.int64)
    ref = data.covariate_data.reference
    empty_ref = ref.slice(0, 0)
    empty_feats = Features.from_csr(
        csr_array((120, 0), dtype=np.float32), empty_ref, row_ids=row_ids
    )
    spec = pg.LightGBM(
        n_trees=8,
        num_leaves=7,
        learning_rate=0.2,
        min_child_samples=5,
        reg_lambda=1.0,
        bagging_folds=1,
        calibrate="none",
    )

    # 1. n_features == 0 with allow_zero_trees=True save/load round-trip.
    z_fit = fit_lightgbm(
        spec,
        TrainingData(
            features=empty_feats,
            outcome=outcome,
            days_at_risk=days,
            validation=None,
            seed=0,
            threads=1,
        ),
        allow_zero_trees=True,
    )
    assert z_fit.n_trees == 0
    z_dir = tmp_path / "lgb_zero_feat_zero_trees"
    z_fit.save(z_dir)
    z_loaded = load_lightgbm(z_dir)
    assert z_loaded.n_trees == 0
    assert np.all(z_loaded.predict_margin(empty_feats) == 0.0)
    assert np.all(z_loaded.predict_risk(empty_feats) == 0.5)
    assert z_loaded.importance() == {}

    # 2. Residual hook validation (train_init_score / val_init_score).
    csr = data.covariate_data.to_csr()
    feats = Features.from_csr(csr, ref, row_ids=row_ids)
    f_tr = Features.from_csr(csr[:90], ref, row_ids=row_ids[:90])
    f_va = Features.from_csr(csr[90:], ref, row_ids=row_ids[90:])
    td_no_val = TrainingData(
        features=feats, outcome=outcome, days_at_risk=days, validation=None, seed=0, threads=1
    )
    td_val = TrainingData(
        features=f_va,
        outcome=outcome[90:],
        days_at_risk=days[90:],
        validation=None,
        seed=0,
        threads=1,
    )
    td_with_val = TrainingData(
        features=f_tr,
        outcome=outcome[:90],
        days_at_risk=days[:90],
        validation=td_val,
        seed=0,
        threads=1,
    )
    with pytest.raises(DataError, match="val_init_score"):
        fit_lightgbm(spec, td_with_val, val_init_score=np.zeros(30))
    with pytest.raises(DataError, match="val_init_score"):
        fit_lightgbm(spec, td_with_val, train_init_score=np.zeros(90))
    with pytest.raises(DataError, match="val_init_score"):
        fit_lightgbm(spec, td_no_val, train_init_score=np.zeros(120), val_init_score=np.zeros(30))
    with pytest.raises(DataError, match="train_init_score"):
        fit_lightgbm(spec, td_no_val, train_init_score=np.zeros((120, 1)))
    with pytest.raises(DataError, match="train_init_score"):
        fit_lightgbm(spec, td_no_val, train_init_score=np.zeros(10))
    for bad in (np.nan, np.inf, -np.inf):
        s_bad = np.zeros(120, dtype=np.float64)
        s_bad[0] = bad
        with pytest.raises(DataError, match="non-finite"):
            fit_lightgbm(spec, td_no_val, train_init_score=s_bad)
    with pytest.raises(DataError, match="val_init_score"):
        fit_lightgbm(spec, td_with_val, train_init_score=np.zeros(90), val_init_score=np.zeros(5))
    v_bad = np.zeros(30, dtype=np.float64)
    v_bad[0] = -np.inf
    with pytest.raises(DataError, match="non-finite"):
        fit_lightgbm(spec, td_with_val, train_init_score=np.zeros(90), val_init_score=v_bad)

    # 3. Flipped missing_means_zero flags at predict time raise DataError (never silent misroute).
    fitted = fit_lightgbm(spec, td_no_val)
    assert fitted._zero_as_missing_labs is True
    mmz_idx = ref.schema.get_field_index("missing_means_zero")
    # Case A: flip lab col 2 from False -> True (all True).
    ref_all_true = ref.set_column(mmz_idx, "missing_means_zero", pa.array([True, True, True]))
    # Case B: swap col 0 and col 2 flags (changes permutation order).
    ref_swapped = ref.set_column(mmz_idx, "missing_means_zero", pa.array([False, True, True]))
    # Case C: flip col 1 from True -> False (keeps permutation [0, 1, 2], changes split point!).
    ref_shift_split = ref.set_column(mmz_idx, "missing_means_zero", pa.array([True, False, False]))

    save_dir = tmp_path / "lgb_layout"
    fitted.save(save_dir)
    reloaded = load_lightgbm(save_dir)
    for flipped_ref in (ref_all_true, ref_swapped, ref_shift_split):
        flipped_feats = Features.from_csr(csr, flipped_ref, row_ids=row_ids)
        with pytest.raises(DataError, match="missing_means_zero"):
            fitted.predict_risk(flipped_feats)
        with pytest.raises(DataError, match="missing_means_zero"):
            fitted.predict_margin(flipped_feats)
        with pytest.raises(DataError, match="missing_means_zero"):
            reloaded.predict_risk(flipped_feats)

    # Backward compatibility: pre-hardening tier2 artifact without n_count_features still loads
    # and still rejects flipped flags that break the permutation or drop all labs.
    legacy_t2 = tmp_path / "lgb_legacy_t2"
    fitted.save(legacy_t2)
    t2_hdr = json.loads((legacy_t2 / "estimator.json").read_text())
    t2_hdr.pop("n_count_features", None)
    (legacy_t2 / "estimator.json").write_text(json.dumps(t2_hdr))
    reloaded_t2 = load_lightgbm(legacy_t2)
    assert np.array_equal(fitted.predict_risk(feats), reloaded_t2.predict_risk(feats))
    for flipped_ref in (ref_all_true, ref_swapped):
        with pytest.raises(DataError, match="missing_means_zero"):
            reloaded_t2.predict_risk(Features.from_csr(csr, flipped_ref, row_ids=row_ids))

    # All-lab model also rejects flipped missing_means_zero=True at predict time.
    lab_only_ref = ref.take([2])
    lab_only_feats = Features.from_csr(csr[:, [2]], lab_only_ref, row_ids=row_ids)
    fitted_all_lab = fit_lightgbm(
        spec,
        TrainingData(
            features=lab_only_feats,
            outcome=outcome,
            days_at_risk=days,
            validation=None,
            seed=0,
            threads=1,
        ),
    )
    flipped_lab_ref = lab_only_ref.set_column(mmz_idx, "missing_means_zero", pa.array([True]))
    with pytest.raises(DataError, match="missing_means_zero"):
        fitted_all_lab.predict_risk(
            Features.from_csr(csr[:, [2]], flipped_lab_ref, row_ids=row_ids)
        )

    # Mismatched validation missing_means_zero flags rejected at fit time.
    bad_val_td = TrainingData(
        features=Features.from_csr(csr[90:], ref_swapped, row_ids=row_ids[90:]),
        outcome=outcome[90:],
        days_at_risk=days[90:],
        validation=None,
        seed=0,
        threads=1,
    )
    with pytest.raises(DataError, match="missing_means_zero"):
        fit_lightgbm(
            spec,
            TrainingData(
                features=f_tr,
                outcome=outcome[:90],
                days_at_risk=days[:90],
                validation=bad_val_td,
                seed=0,
                threads=1,
            ),
        )

    # 4. person_ids validation, non-bool zero_as_missing_labs, and non-positive Platt slope.
    with pytest.raises(DataError, match="person_ids"):
        fit_lightgbm(
            spec,
            TrainingData(
                features=feats,
                outcome=outcome,
                days_at_risk=days,
                person_ids=np.arange(5, dtype=np.int64),
                validation=None,
                seed=0,
                threads=1,
            ),
        )

    for bad_zaml in ("false", "true", 1, 0):
        bad_zaml_dir = tmp_path / f"lgb_bad_zaml_{bad_zaml}"
        fitted.save(bad_zaml_dir)
        z_hdr = json.loads((bad_zaml_dir / "estimator.json").read_text())
        z_hdr["zero_as_missing_labs"] = bad_zaml
        (bad_zaml_dir / "estimator.json").write_text(json.dumps(z_hdr))
        with pytest.raises(DataError, match="zero_as_missing_labs"):
            load_lightgbm(bad_zaml_dir)

    for bad_slope in (0.0, -1.0):
        bad_platt_dir = tmp_path / f"lgb_bad_platt_{bad_slope}"
        fitted.save(bad_platt_dir)
        p_hdr = json.loads((bad_platt_dir / "estimator.json").read_text())
        p_hdr["platt"] = [0.0, bad_slope]
        (bad_platt_dir / "estimator.json").write_text(json.dumps(p_hdr))
        with pytest.raises(DataError, match="Platt"):
            load_lightgbm(bad_platt_dir)
