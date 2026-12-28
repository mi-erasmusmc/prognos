"""Tests for XGBoost (XGBoost) fitting, early stopping, missing values and sharing."""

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
from prognos._errors import DataError, MissingDependencyError, SpecError
from prognos._fitting import _set_aside
from prognos.extend import Features
from tests.sharing_audit import audit_counts, check_risk_tables, development_truth

boosting = pytest.mark.boosting
pytestmark = boosting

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
        # Three regimes for covariate 3 (missing_means_zero=False):
        # stored 0.0 -> low risk, stored 10.0 -> low risk, unstored (missing) -> high risk.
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
    ref_schema = pa.schema(
        [
            pa.field("covariate_id", pa.int64()),
            pa.field("name", pa.string()),
            pa.field("analysis", pa.string()),
            pa.field("concept_id", pa.int64()),
            pa.field("unit_concept_id", pa.int64()),
            pa.field("value_concept_id", pa.int64()),
            pa.field("window_start", pa.int32()),
            pa.field("window_end", pa.int32()),
            pa.field("is_binary", pa.bool_()),
            pa.field("missing_means_zero", pa.bool_()),
        ]
    )
    reference = pa.Table.from_pylist(ref_rows, schema=ref_schema)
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


def test_fit_predict_determinism_and_importance() -> None:
    pytest.importorskip("xgboost")
    data = _synthetic_prediction_data(n=300, seed=7)
    partition = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=7)
    estimator = pg.XGBoost(n_trees=40, max_depth=3, learning_rate=0.1)

    m1 = pg.fit(estimator, data, partition, seed=11)
    m2 = pg.fit(estimator, data, partition, seed=11)
    assert isinstance(m1.estimator, pg.XGBoost)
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


def test_early_stopping_and_hyperparameter_search() -> None:
    pytest.importorskip("xgboost")
    data = _synthetic_prediction_data(n=360, seed=13)
    partition = pg.split(data, pg.Split(test_fraction=0.2, folds=3), seed=13)
    estimator = pg.XGBoost(
        n_trees=150,
        max_depth=pg.Choice([2, 4]),
        learning_rate=pg.Choice([0.1, 0.3]),
        reg_lambda=1.0,
        bagging_folds=1,
        calibrate="none",
        early_stopping_rounds=5,
    )
    model = pg.fit(estimator, data, partition, seed=5)
    assert model.tuning is not None
    assert model.tuning.num_rows == 4
    selected_rows = [r for r in model.tuning.to_pylist() if r["selected"]]
    assert len(selected_rows) == 1
    assert isinstance(model.estimator, pg.XGBoost)
    assert 1 <= model.estimator.n_trees < 150
    assert model.cv_predictions is not None


def test_stratified_set_aside_handles_rare_outcomes() -> None:
    # 40 people, 5 with outcome (one person with two rows), rest without.
    person_ids = np.repeat(np.arange(40, dtype=np.int64), 2)
    outcome = np.zeros(80, dtype=np.bool_)
    outcome[0:10:2] = True  # people 0..4 each have one positive and one negative row
    keep, aside = _set_aside(person_ids, 0.2, seed=0, outcome=outcome)
    assert keep.size > 0 and aside.size > 0
    assert set(person_ids[keep]).isdisjoint(set(person_ids[aside]))
    assert outcome[keep].any() and not outcome[keep].all()
    assert outcome[aside].any() and not outcome[aside].all()

    # With only 1 positive person in the fold, early stopping is skipped cleanly.
    single_pos = np.zeros(80, dtype=np.bool_)
    single_pos[0] = True
    keep1, aside1 = _set_aside(person_ids, 0.2, seed=0, outcome=single_pos)
    assert keep1.size == 80 and aside1.size == 0


def test_native_missing_values_preserve_explicit_zero_for_measurements() -> None:
    pytest.importorskip("xgboost")
    data = _synthetic_prediction_data(n=300, seed=21, with_measurement=True)
    partition = pg.split(data, pg.Split(test_fraction=0.2, folds=2), seed=21)
    estimator = pg.XGBoost(n_trees=30, max_depth=3, learning_rate=0.2)
    # Default preprocessing has NO Impute step.
    model = pg.fit(estimator, data, partition, preprocessing=[], seed=21)
    # Build probe rows directly via Features:
    # Row 0: stored 0.0 on measurement (missing_means_zero=False) -> low risk
    # Row 1: absent on measurement (missing!) -> high risk
    # Row 2: stored 10.0 on measurement -> low risk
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

    # Explicit 0.0 on a missing_means_zero=True column matches unstored (0.0).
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


def test_boosting_edge_cases_and_persistence(tmp_path: Path) -> None:
    xgb = pytest.importorskip("xgboost")
    from prognos.preprocessing import RemoveRareCovariates

    data = _synthetic_prediction_data(n=120, seed=3)
    # Drop all columns via min_fraction=0.99 to exercise zero-feature constant fallback.
    model_empty = pg.fit(
        pg.XGBoost(n_trees=10),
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

    # Unbagged persistence: JSON + Parquet only, exact risk parity, strict format checks.
    model = pg.fit(
        pg.XGBoost(n_trees=20, max_depth=3, reg_lambda=1.0, bagging_folds=1, calibrate="none"),
        data,
        seed=3,
    )
    model.save(tmp_path / "xgb_model", min_cell_count=0)
    est_dir = tmp_path / "xgb_model" / "estimator"
    files = {p.name for p in est_dir.iterdir()}
    assert files == {"estimator.json", "model.json", "covariates.parquet"}
    loaded = pg.Model.load(tmp_path / "xgb_model")
    r_before = np.asarray(
        pg.predict(model, data, label="train").to_arrow().column("risk").to_numpy()
    )
    r_after = np.asarray(
        pg.predict(loaded, data, label="train").to_arrow().column("risk").to_numpy()
    )
    assert np.allclose(r_before, r_after, atol=1e-12)
    assert loaded.importance is not None and model.importance is not None
    assert loaded.importance.equals(model.importance)

    # Zero-row and wrong-width feature predictions + infinite value guard.
    ref = model._input_reference
    empty_feat = Features.from_csr(
        csr_array((0, ref.num_rows)), ref, row_ids=np.empty(0, dtype=np.int64)
    )
    assert model.fitted_estimator.predict_risk(empty_feat).shape == (0,)

    wrong_ref = ref.take([0])
    wrong_feat = Features.from_csr(
        csr_array((2, 1)), wrong_ref, row_ids=np.array([0, 1], dtype=np.int64)
    )
    with pytest.raises(DataError, match=r"expected .* covariates"):
        model.fitted_estimator.predict_risk(wrong_feat)

    inf_csr = csr_array(([np.inf], ([0], [0])), shape=(2, ref.num_rows))
    inf_feat = Features.from_csr(inf_csr, ref, row_ids=np.array([0, 1], dtype=np.int64))
    with pytest.raises(DataError, match="infinite"):
        model.fitted_estimator.predict_risk(inf_feat)

    # Corrupted future version in estimator.json is refused.
    header_path = est_dir / "estimator.json"
    bad = json.loads(header_path.read_text())
    bad["format"] = "prognos.xgboost/99.0"
    header_path.write_text(json.dumps(bad))
    with pytest.raises(DataError):
        pg.Model.load(tmp_path / "xgb_model")

    # Single-class training raises DataError.
    n = 20
    single_csr = csr_array((np.ones(n), (np.arange(n), np.zeros(n, dtype=np.int32))), shape=(n, 1))
    single = Features.from_csr(single_csr, ref.take([0]))
    from prognos.extend import TrainingData

    with pytest.raises(DataError, match="both outcomes and non-outcomes"):
        pg.XGBoost(
            n_trees=5,
            max_depth=3,
            learning_rate=0.1,
            reg_lambda=1.0,
            bagging_folds=1,
            calibrate="none",
        ).fit(
            TrainingData(
                features=single,
                outcome=np.ones(n, dtype=bool),
                days_at_risk=np.full(n, 365, dtype=np.int64),
                validation=None,
                seed=0,
                threads=1,
            )
        )
    assert xgb.__version__


def test_missing_xgboost_dependency_gives_install_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("xgboost")
    from prognos.extend import TrainingData

    data = _synthetic_prediction_data(n=40, seed=9)
    model = pg.fit(pg.XGBoost(n_trees=5, max_depth=2), data, seed=9)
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
        if name == "xgboost":
            raise ImportError("no xgboost")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.delitem(sys.modules, "xgboost", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(MissingDependencyError, match=r"prognos\[xgboost\]"):
        pg.XGBoost(
            n_trees=5,
            max_depth=2,
            learning_rate=0.1,
            reg_lambda=1.0,
            bagging_folds=1,
            calibrate="none",
        ).fit(training)
    with pytest.raises(MissingDependencyError, match=r"prognos\[xgboost\]"):
        pg.XGBoost().load_fitted(model_dir / "estimator")


@pytest.mark.slow
def test_boosting_eunomia_end_to_end_validate_recalibrate_export_and_report(
    cdm: pg.CdmDatabase, eunomia_cache: Path, tmp_path: Path
) -> None:
    from .conftest import no_bootstrap_context

    pytest.importorskip("xgboost")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = pg.develop(
            PROBLEM,
            cdm,
            estimator=pg.XGBoost(n_trees=40, max_depth=3, learning_rate=0.1),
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

    # Confirm Study.save / Study.load / Study.export / collect work cleanly with XGBoost.
    study = pg.Study(
        name="xgb-study",
        analyses=[
            pg.Analysis(
                problem=PROBLEM,
                estimator=pg.XGBoost(n_trees=30, max_depth=3, learning_rate=0.1),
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


def test_boosting_non_binary_zero_materialization_nan_slice_and_hardening(tmp_path: Path) -> None:
    xgb = pytest.importorskip("xgboost")
    import pyarrow as pa

    from prognos._backends.boosting import BoostingFitted, load_boosting
    from prognos._engine.parquet import write_parquet
    from prognos._errors import SpecError
    from prognos._fitting import Candidate, cross_validate
    from prognos.extend import TrainingData

    # 1. Non-binary missing_means_zero=True (e.g. ConceptCounts / age in years):
    # Training only sees {1.0, 5.0} (never 0). Unstored 0 at prediction must route to the
    # low-value leaf (0.0), NOT to the high-value leaf as unseen NaN.
    ref = pa.table(
        {
            "covariate_id": pa.array([201], type=pa.int64()),
            "name": ["visit count"],
            "analysis": ["ConceptCounts"],
            "concept_id": pa.array([201], type=pa.int64()),
            "unit_concept_id": pa.array([None], type=pa.int64()),
            "value_concept_id": pa.array([None], type=pa.int64()),
            "window_start": pa.array([-365], type=pa.int32()),
            "window_end": pa.array([-1], type=pa.int32()),
            "is_binary": pa.array([False], type=pa.bool_()),
            "missing_means_zero": pa.array([True], type=pa.bool_()),
        }
    )
    n = 120
    vals = np.where(np.arange(n) < 60, 1.0, 5.0)
    y = np.arange(n) >= 60  # low count -> False, high count -> True
    train_feat = Features.from_csr(
        csr_array((vals, (np.arange(n), np.zeros(n, dtype=np.int32))), shape=(n, 1)),
        ref,
        row_ids=np.arange(n, dtype=np.int64),
    )
    fitted = pg.XGBoost(
        n_trees=20,
        max_depth=2,
        learning_rate=0.2,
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
    # Row 0: unstored (absent -> 0.0), Row 1: stored 0.0, Row 2: stored 1.0, Row 3: stored 5.0
    probe_csr = csr_array(
        (
            np.array([0.0, 1.0, 5.0], dtype=np.float64),
            np.array([0, 0, 0], dtype=np.int32),
            np.array([0, 0, 1, 2, 3], dtype=np.int32),
        ),
        shape=(4, 1),
    )
    probe = Features.from_csr(probe_csr, ref, row_ids=np.arange(4, dtype=np.int64))
    risks = fitted.predict_risk(probe)
    assert risks[0] == pytest.approx(risks[1], abs=1e-12)
    assert risks[0] < 0.2
    assert risks[2] < 0.2
    assert risks[3] > 0.8

    # 2. NaN and -inf in CSR data raise DataError.
    for bad_val in (np.nan, -np.inf):
        bad_csr = csr_array(([bad_val], ([0], [0])), shape=(2, 1))
        bad_feat = Features.from_csr(bad_csr, ref, row_ids=np.array([0, 1], dtype=np.int64))
        with pytest.raises(DataError, match="infinite or NaN"):
            fitted.predict_risk(bad_feat)

    # 3. Mismatched covariate_id alignment raises DataError.
    wrong_id_ref = ref.set_column(0, "covariate_id", pa.array([999], type=pa.int64()))
    wrong_id_feat = Features.from_csr(probe_csr, wrong_id_ref, row_ids=np.arange(4, dtype=np.int64))
    with pytest.raises(DataError, match="covariate"):
        fitted.predict_risk(wrong_id_feat)

    # 4. Early stopping slices discarded trees from self._booster.
    val_feat = Features.from_csr(
        csr_array((vals[:20], (np.arange(20), np.zeros(20, dtype=np.int32))), shape=(20, 1)),
        ref,
        row_ids=np.arange(20, dtype=np.int64),
    )
    val_td = TrainingData(
        features=val_feat,
        outcome=np.array([False] * 10 + [True] * 10),
        days_at_risk=np.full(20, 365, dtype=np.int64),
        validation=None,
        seed=0,
        threads=1,
    )
    es_fitted = pg.XGBoost(
        n_trees=80,
        max_depth=2,
        learning_rate=0.3,
        reg_lambda=1.0,
        early_stopping_rounds=2,
    ).fit(
        TrainingData(
            features=train_feat,
            outcome=y,
            days_at_risk=np.full(n, 365, dtype=np.int64),
            validation=val_td,
            seed=0,
            threads=1,
        )
    )
    assert isinstance(es_fitted, BoostingFitted)
    assert es_fitted.best_rounds is not None
    assert es_fitted._booster is not None
    assert int(es_fitted._booster.num_boosted_rounds()) == es_fitted.best_rounds

    # 5. Outcome/validation shape mismatch -> DataError; early_stopping_rounds not searchable.
    with pytest.raises(DataError, match="different numbers of rows"):
        pg.XGBoost(
            n_trees=5,
            max_depth=2,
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
        pg.XGBoost(early_stopping_rounds=pg.Choice([5, 10]))  # type: ignore[arg-type]

    # 6. Search on n_trees + provenance spec_hash reflects early-stopped n_trees + multi-thread
    # subsample determinism.
    data = _synthetic_prediction_data(n=240, seed=17)
    part = pg.split(data, pg.Split(test_fraction=0.25, folds=2), seed=17)
    m_a = pg.fit(
        pg.XGBoost(
            n_trees=pg.Choice([20, 40]),
            max_depth=3,
            learning_rate=0.2,
            reg_lambda=1.0,
            subsample=0.8,
            bagging_folds=1,
            calibrate="none",
            early_stopping_rounds=5,
        ),
        data,
        part,
        seed=17,
        threads=2,
    )
    m_b = pg.fit(
        pg.XGBoost(
            n_trees=pg.Choice([20, 40]),
            max_depth=3,
            learning_rate=0.2,
            reg_lambda=1.0,
            subsample=0.8,
            bagging_folds=1,
            calibrate="none",
            early_stopping_rounds=5,
        ),
        data,
        part,
        seed=17,
        threads=2,
    )
    assert m_a.provenance.spec_hash == m_b.provenance.spec_hash
    r_a = np.asarray(pg.predict(m_a, data, rows=part.test).to_arrow().column("risk").to_numpy())
    r_b = np.asarray(pg.predict(m_b, data, rows=part.test).to_arrow().column("risk").to_numpy())
    assert np.array_equal(r_a, r_b)

    # 7. load_boosting tampering checks & Model.save refusing estimator/ directory.
    save_dir = tmp_path / "m_a"
    m_a.save(save_dir, min_cell_count=0)
    with pytest.raises(DataError, match="not a saved model"):
        m_a.save(save_dir / "estimator", min_cell_count=0)
    assert (save_dir / "estimator" / "model.json").is_file()

    # n_trees > num_boosted_rounds -> DataError
    est_dir = tmp_path / "tampered_trees"
    fitted.save(est_dir)
    hdr = json.loads((est_dir / "estimator.json").read_text())
    hdr["n_trees"] = 999
    (est_dir / "estimator.json").write_text(json.dumps(hdr))
    with pytest.raises(DataError, match="fewer trees"):
        load_boosting(est_dir)

    # Corrupt model.json -> DataError
    est_corrupt = tmp_path / "corrupt_json"
    fitted.save(est_corrupt)
    (est_corrupt / "model.json").write_text("{not valid json")
    with pytest.raises(DataError, match="could not be loaded"):
        load_boosting(est_corrupt)

    # Null covariate_id in covariates.parquet -> DataError
    est_null = tmp_path / "null_cov"
    fitted.save(est_null)
    write_parquet(
        pa.table({"covariate_id": pa.array([None], type=pa.int64())}),
        est_null / "covariates.parquet",
    )
    with pytest.raises(DataError, match="covariates do not match"):
        load_boosting(est_null)

    # 8. cross_validate does not select a NaN-scoring candidate.
    opts = [
        Candidate(pg.XGBoost(n_trees=5, max_depth=2, learning_rate=0.1, reg_lambda=1.0), {"a": 1}),
        Candidate(pg.XGBoost(n_trees=5, max_depth=3, learning_rate=0.1, reg_lambda=1.0), {"a": 2}),
    ]
    calls = 0

    def nan_first(_risk: np.ndarray, _y: np.ndarray) -> float:
        nonlocal calls
        calls += 1
        return float("nan") if calls == 1 else -0.5

    cv_res = cross_validate(
        opts,
        (),
        train_feat,
        y,
        np.full(n, 365, dtype=np.int64),
        np.arange(n, dtype=np.int64),
        [np.arange(0, n, 2, dtype=np.int64), np.arange(1, n, 2, dtype=np.int64)],
        scorer=nan_first,
        seed=0,
        threads=1,
    )
    assert cv_res.selected == 1
    assert xgb.__version__

    # 9. Zero-feature boosting with a 0-row validation set leaves best_rounds=None.
    empty_ref = train_feat.reference.slice(0, 0)
    empty_train = Features.from_csr(
        csr_array((n, 0), dtype=np.float32), empty_ref, row_ids=np.arange(n, dtype=np.int64)
    )
    empty_val = Features.from_csr(
        csr_array((0, 0), dtype=np.float32), empty_ref, row_ids=np.arange(0, dtype=np.int64)
    )
    zero_fit = pg.XGBoost(n_trees=5, max_depth=2, learning_rate=0.1, reg_lambda=1.0).fit(
        TrainingData(
            features=empty_train,
            outcome=y,
            days_at_risk=np.full(n, 365, dtype=np.int64),
            validation=TrainingData(
                features=empty_val,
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
    assert isinstance(zero_fit, BoostingFitted)
    assert zero_fit.best_rounds is None


def test_quantile_dmatrix_fold_cache_and_inplace_predict(monkeypatch: pytest.MonkeyPatch) -> None:
    import xgboost as xgb

    import prognos._backends.boosting as boost_mod
    from prognos._backends.boosting import BoostingFitted, _prepare_csr
    from prognos._fitting import Candidate, cross_validate
    from prognos.extend import TrainingData

    data = _synthetic_prediction_data(n=200, seed=21, with_measurement=True)
    row_ids = np.asarray(data.population.column("row_id").to_numpy(), dtype=np.int64)
    outcome = np.asarray(data.population.column("outcome").to_numpy(), dtype=bool)
    days = np.asarray(data.population.column("days_at_risk").to_numpy(), dtype=np.int64)
    features = Features.from_csr(
        data.covariate_data.to_csr(), data.covariate_data.reference, row_ids=row_ids
    )

    qm_calls = 0
    dm_calls = 0
    orig_qm = xgb.QuantileDMatrix
    orig_dm = xgb.DMatrix

    def counting_qm(*args: object, **kwargs: object) -> object:
        nonlocal qm_calls
        qm_calls += 1
        return orig_qm(*args, **kwargs)

    def counting_dm(*args: object, **kwargs: object) -> object:
        nonlocal dm_calls
        dm_calls += 1
        return orig_dm(*args, **kwargs)

    monkeypatch.setattr(xgb, "QuantileDMatrix", counting_qm)
    monkeypatch.setattr(xgb, "DMatrix", counting_dm)

    opts = [
        Candidate(
            pg.XGBoost(n_trees=6, max_depth=d, learning_rate=0.2, reg_lambda=1.0),
            {"max_depth": d},
        )
        for d in (2, 3, 4)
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
    # 2 folds * (dtrain, dval) QuantileDMatrix instead of 2 * 3 candidates.
    assert qm_calls == 4
    assert dm_calls == 0
    assert getattr(boost_mod._BOOSTING_CACHE, "entries", None) is None

    # inplace_predict matches DMatrix predict bit-for-bit on explicit 0.0 and missing NaN entries.
    fitted = pg.XGBoost(
        n_trees=8,
        max_depth=2,
        learning_rate=0.2,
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
    assert isinstance(fitted, BoostingFitted)
    assert fitted._booster is not None
    ip_preds = fitted.predict_risk(features)
    dm_preds = np.asarray(
        fitted._booster.predict(
            xgb.DMatrix(_prepare_csr(features), missing=np.nan),
            iteration_range=(0, fitted.n_trees),
        ),
        dtype=np.float64,
    )
    assert np.array_equal(ip_preds, dm_preds)


def test_prepare_csr_chunked_merge_and_predict_cache_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import prognos._backends.boosting as boost_mod
    import prognos._backends.steps as steps_mod
    from prognos._backends.boosting import _prepare_csr, boosting_fold_cache
    from prognos._db.covariates import reference_schema
    from prognos.extend import TrainingData

    ref = pa.Table.from_pylist(
        [
            {
                "covariate_id": 10,
                "name": "bin_drop_zero",
                "analysis": "Concepts",
                "concept_id": 1,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -365,
                "window_end": -1,
                "is_binary": True,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 20,
                "name": "dense_zero_score",
                "analysis": "RiskScore",
                "concept_id": 2,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -365,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 30,
                "name": "meas_keep_zero",
                "analysis": "MeasurementValues",
                "concept_id": 3,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -365,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": False,
            },
        ],
        schema=reference_schema(),
    )
    # Row 1 is empty in raw CSR -> dense_zero col 20 must materialize explicit 0.0!
    raw = csr_array(
        (
            np.array([0.0, 2.5, 0.0, 1.0, 0.0], dtype=np.float64),
            (np.array([0, 0, 2, 3, 3]), np.array([0, 2, 1, 0, 2])),
        ),
        shape=(4, 3),
    )
    feat = Features.from_csr(raw, ref, row_ids=np.arange(4, dtype=np.int64))
    monkeypatch.setattr(steps_mod, "_CHUNK_NNZ", 2)
    prep = _prepare_csr(feat)
    assert prep.has_canonical_format and prep.has_sorted_indices
    # Explicit 0.0 on binary col 10 dropped; explicit 0.0 on meas col 30 kept;
    # col 20 materialized everywhere.
    stored = {(r, c): float(prep[r, c]) for r, c in zip(*prep.nonzero(), strict=True)}
    for r in range(4):
        assert prep.indptr[r] < prep.indptr[r + 1]
    assert stored[(0, 2)] == 2.5
    assert stored[(3, 0)] == 1.0
    # Verify explicit 0.0 cells in dense_zero (col 1) and meas_keep_zero (col 2, row 3).
    assert [
        (r, c) for r in range(4) for c in prep.indices[prep.indptr[r] : prep.indptr[r + 1]]
    ] == [
        (0, 1),
        (0, 2),
        (1, 1),
        (2, 1),
        (3, 0),
        (3, 1),
        (3, 2),
    ]

    # Verify boosting_fold_cache caches _prepare_csr across predict_risk calls too.
    fitted = pg.XGBoost(
        n_trees=4,
        max_depth=2,
        learning_rate=0.2,
        reg_lambda=1.0,
        bagging_folds=1,
        calibrate="none",
    ).fit(
        TrainingData(
            features=feat,
            outcome=np.array([True, False, True, False], dtype=np.bool_),
            days_at_risk=np.full(4, 365, dtype=np.int64),
            validation=None,
            seed=0,
            threads=1,
        )
    )
    calls = 0
    orig_prep = boost_mod._prepare_csr

    def count_prep(f: Features) -> csr_array:
        nonlocal calls
        calls += 1
        return orig_prep(f)

    monkeypatch.setattr(boost_mod, "_prepare_csr", count_prep)
    with boosting_fold_cache():
        p1 = fitted.predict_risk(feat)
        p2 = fitted.predict_risk(feat)
    assert calls == 1
    assert np.array_equal(p1, p2)


def test_tree_fold_parallelism_gating_and_ram_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tree CV gates parallel folds at threads >= 2 * len(folds) and caps workers by RAM."""
    pytest.importorskip("xgboost")
    import prognos._fitting as fitting

    monkeypatch.setattr(fitting, "_available_memory_bytes", lambda: 64 * 1024**3)
    assert fitting._effective_fold_workers(8, 3, nnz=1_000, bytes_per_nnz=64) == 3

    monkeypatch.setattr(fitting, "_available_memory_bytes", lambda: 1000)
    assert fitting._effective_fold_workers(8, 5, nnz=1_000, bytes_per_nnz=64) == 1

    monkeypatch.setattr(fitting, "_available_memory_bytes", lambda: None)
    assert fitting._effective_fold_workers(4, 5, nnz=1_000, bytes_per_nnz=64) == 4

    monkeypatch.setattr(fitting, "_available_memory_bytes", lambda: 64 * 1024**3)
    data = _synthetic_prediction_data(n=180, seed=1)
    partition = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=1)
    spec = pg.XGBoost(
        n_trees=10,
        max_depth=3,
        learning_rate=pg.Choice((0.05, 0.1)),
        early_stopping_rounds=5,
    )

    from concurrent.futures import ThreadPoolExecutor

    pool_workers: list[int | None] = []
    orig_pool = fitting.ThreadPoolExecutor

    def spy_pool(max_workers: int | None = None) -> ThreadPoolExecutor:
        pool_workers.append(max_workers)
        return orig_pool(max_workers=max_workers)

    monkeypatch.setattr(fitting, "ThreadPoolExecutor", spy_pool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_seq = pg.fit(spec, data, partition, seed=3, threads=4)
        seq_pools = list(pool_workers)
        pool_workers.clear()
        m_par = pg.fit(spec, data, partition, seed=3, threads=6)
        par_pools = list(pool_workers)

    assert seq_pools == []
    assert par_pools == [3]
    assert np.allclose(
        pg.predict(m_seq, data, rows=partition.test).to_arrow().column("risk"),
        pg.predict(m_par, data, rows=partition.test).to_arrow().column("risk"),
        rtol=1e-12,
        atol=1e-12,
    )


def test_gradient_boosting_colsample_bytree_and_parallel_folds(tmp_path: Path) -> None:
    pytest.importorskip("xgboost")
    for bad in (0.0, -0.25, 1.5):
        with pytest.raises(SpecError):
            pg.XGBoost(colsample_bytree=bad)

    data = _synthetic_prediction_data(n=300, seed=0)
    partition = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=0)
    spec = pg.XGBoost(
        n_trees=20,
        max_depth=3,
        learning_rate=pg.Choice((0.05, 0.1)),
        colsample_bytree=0.8,
        early_stopping_rounds=5,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m1 = pg.fit(spec, data, partition, seed=7, threads=1)
        m2 = pg.fit(spec, data, partition, seed=7, threads=6)

    assert isinstance(m1.estimator, pg.XGBoost)
    assert m1.estimator == m2.estimator
    assert m1.estimator.colsample_bytree == pytest.approx(0.8)
    assert m1.cv_predictions is not None and m2.cv_predictions is not None
    assert np.array_equal(
        np.asarray(m1.cv_predictions.to_arrow().column("risk").to_numpy(), dtype=np.float64),
        np.asarray(m2.cv_predictions.to_arrow().column("risk").to_numpy(), dtype=np.float64),
    )
    orig = np.asarray(
        pg.predict(m1, data, rows=partition.test).to_arrow().column("risk").to_numpy(),
        dtype=np.float64,
    )
    pred2 = np.asarray(
        pg.predict(m2, data, rows=partition.test).to_arrow().column("risk").to_numpy(),
        dtype=np.float64,
    )
    assert np.array_equal(orig, pred2)

    save_dir = tmp_path / "gb_colsample"
    m1.save(save_dir)
    loaded = pg.Model.load(save_dir)
    assert loaded.estimator == m1.estimator
    repred = np.asarray(
        pg.predict(loaded, data, rows=partition.test).to_arrow().column("risk").to_numpy(),
        dtype=np.float64,
    )
    assert np.array_equal(repred, orig)


def test_xgboost_tier1_thread_cap_gpu_guard_max_bin_and_colsample_bynode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    xgb = pytest.importorskip("xgboost")
    from concurrent.futures import ThreadPoolExecutor

    import prognos._backends.boosting as boost_mod
    import prognos._fitting as fitting

    # 1. Wide sparse CPU thread capping + env override
    monkeypatch.delenv("PROGNOS_XGB_MAX_WIDE_THREADS", raising=False)
    assert boost_mod._effective_xgb_threads(64, 20_000, device="cpu") == 12
    assert boost_mod._effective_xgb_threads(8, 20_000, device="cpu") == 8
    assert boost_mod._effective_xgb_threads(64, 500, device="cpu") == 64
    assert boost_mod._effective_xgb_threads(64, 20_000, device="cuda:0") == 64

    monkeypatch.setenv("PROGNOS_XGB_MAX_WIDE_THREADS", "0")
    assert boost_mod._effective_xgb_threads(64, 20_000, device="cpu") == 64
    monkeypatch.setenv("PROGNOS_XGB_MAX_WIDE_THREADS", "6")
    assert boost_mod._effective_xgb_threads(64, 20_000, device="cpu") == 6
    monkeypatch.delenv("PROGNOS_XGB_MAX_WIDE_THREADS", raising=False)

    # 2. ELLPACK VRAM estimator & graceful CPU fallback guard
    monkeypatch.setattr(boost_mod, "_xgb_has_cuda_support", lambda _xgb: True)
    monkeypatch.setattr(boost_mod, "_cuda_free_vram_bytes", lambda _idx: 8 * 1024**3)
    assert (
        boost_mod._resolve_xgb_device(
            xgb,
            "cuda:0",
            n_rows=100_000,
            max_row_nnz=200,
            n_cols=20_000,
            n_cont_cols=200,
            max_bin=64,
        )
        == "cuda:0"
    )
    # Heavy-utilizer outlier patient (max_row_nnz=3000 on 5M rows) exceeds 8 GiB VRAM -> CPU
    assert (
        boost_mod._resolve_xgb_device(
            xgb,
            "auto",
            n_rows=5_000_000,
            max_row_nnz=3_000,
            n_cols=50_000,
            n_cont_cols=200,
            max_bin=64,
        )
        == "cpu"
    )
    with pytest.warns(UserWarning, match="falling back to CPU"):
        resolved = boost_mod._resolve_xgb_device(
            xgb,
            "cuda:0",
            n_rows=5_000_000,
            max_row_nnz=3_000,
            n_cols=50_000,
            n_cont_cols=200,
            max_bin=64,
        )
    assert resolved == "cpu"

    # 3. GPU request disables parallel fold threads in cross_validate; falls back cleanly to CPU
    monkeypatch.setattr(boost_mod, "_cuda_free_vram_bytes", lambda _idx: None)
    pool_workers: list[int | None] = []
    orig_pool = fitting.ThreadPoolExecutor

    def spy_pool(max_workers: int | None = None) -> ThreadPoolExecutor:
        pool_workers.append(max_workers)
        return orig_pool(max_workers=max_workers)

    monkeypatch.setattr(fitting, "ThreadPoolExecutor", spy_pool)
    data = _synthetic_prediction_data(n=220, seed=5, with_measurement=True)
    partition = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=5)
    spec_gpu = pg.XGBoost(
        n_trees=15,
        max_depth=3,
        learning_rate=0.1,
        colsample_bynode=0.5,
        max_bin=64,
        device="cuda:0",
        early_stopping_rounds=5,
    )
    with pytest.warns(UserWarning, match="falling back to CPU"):
        m_gpu_fb = pg.fit(spec_gpu, data, partition, seed=5, threads=6)
    assert pool_workers == []

    # 4. Save / load round-trip with max_bin=64 & colsample_bynode=0.5
    spec_cpu = pg.XGBoost(
        n_trees=15,
        max_depth=3,
        learning_rate=0.1,
        colsample_bynode=0.5,
        max_bin=64,
        device="cpu",
        early_stopping_rounds=5,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_cpu = pg.fit(spec_cpu, data, partition, seed=5, threads=1)
    save_dir = tmp_path / "xgb_tier1"
    m_cpu.save(save_dir)
    loaded = pg.Model.load(save_dir)
    assert loaded.estimator == m_cpu.estimator
    p1 = np.asarray(
        pg.predict(m_cpu, data, rows=partition.test).to_arrow().column("risk").to_numpy(),
        dtype=np.float64,
    )
    p2 = np.asarray(
        pg.predict(loaded, data, rows=partition.test).to_arrow().column("risk").to_numpy(),
        dtype=np.float64,
    )
    p3 = np.asarray(
        pg.predict(m_gpu_fb, data, rows=partition.test).to_arrow().column("risk").to_numpy(),
        dtype=np.float64,
    )
    assert np.array_equal(p1, p2)
    assert np.allclose(p1, p3, rtol=1e-12, atol=1e-12)


def test_xgboost_tier2_reg_lambda_margin_and_allow_zero_trees(tmp_path: Path) -> None:
    """XGBoost honors reg_lambda, base_score=0.5 with train_margin, and allow_zero_trees."""
    pytest.importorskip("xgboost")
    from prognos._backends.boosting import fit_boosting, load_boosting
    from prognos._db.covariates import reference_schema
    from prognos.extend import TrainingData

    rng = np.random.default_rng(123)
    n_tr, n_va = 300, 100
    n_tot = n_tr + n_va
    true_logit = rng.normal(-1.5, 1.0, size=n_tot)
    y = rng.random(n_tot) < (1.0 / (1.0 + np.exp(-true_logit)))
    days = np.full(n_tot, 365, dtype=np.int64)
    # Spurious feature aligned with train outcomes and inverted on val so tree 1 worsens val loss.
    spurious_tr = np.where(y[:n_tr], 1.0, -1.0)[:, None].astype(np.float32)
    spurious_va = np.where(y[n_tr:], -1.0, 1.0)[:, None].astype(np.float32)
    x_noise = csr_array(np.vstack([spurious_tr, spurious_va]))
    ref = pa.Table.from_pylist(
        [
            {
                "covariate_id": 300,
                "name": "f0",
                "analysis": "Concepts",
                "concept_id": 300,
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
    f_tr = Features.from_csr(x_noise[:n_tr], ref, row_ids=np.arange(n_tr, dtype=np.int64))
    f_va = Features.from_csr(x_noise[n_tr:], ref, row_ids=np.arange(n_tr, n_tot, dtype=np.int64))
    td_va = TrainingData(
        features=f_va,
        outcome=y[n_tr:],
        days_at_risk=days[n_tr:],
        validation=None,
        seed=9,
        threads=1,
    )
    td_tr = TrainingData(
        features=f_tr,
        outcome=y[:n_tr],
        days_at_risk=days[:n_tr],
        validation=td_va,
        seed=9,
        threads=1,
    )

    # 1. With exact offset and pure noise covariates, allow_zero_trees returns 0 trees
    spec_res = pg.XGBoost(
        n_trees=15,
        max_depth=3,
        learning_rate=0.2,
        reg_lambda=10.0,
        colsample_bynode=0.5,
        max_bin=64,
        early_stopping_rounds=5,
    )
    z_fit = fit_boosting(
        spec_res,
        td_tr,
        train_margin=true_logit[:n_tr],
        val_margin=true_logit[n_tr:],
        allow_zero_trees=True,
    )
    assert z_fit.n_trees == 0
    assert z_fit.best_rounds == 0
    assert np.all(z_fit.predict_margin(f_va) == 0.0)
    z_dir = tmp_path / "xgb_zero_trees"
    z_fit.save(z_dir)
    z_loaded = load_boosting(z_dir)
    assert z_loaded.n_trees == 0
    assert np.all(z_loaded.predict_margin(f_va) == 0.0)

    # 2. Without allow_zero_trees, base_score=0.5 keeps residual margins centered near 0
    # (preventing XGBoost from double-counting the -1.5 intercept shift).
    fit_m = fit_boosting(
        pg.XGBoost(n_trees=3, max_depth=2, learning_rate=0.05, reg_lambda=20.0),
        TrainingData(
            features=f_tr,
            outcome=y[:n_tr],
            days_at_risk=days[:n_tr],
            validation=None,
            seed=9,
            threads=1,
        ),
        train_margin=true_logit[:n_tr],
    )
    res_m = fit_m.predict_margin(f_va)
    assert abs(float(np.mean(res_m))) < 0.25


def test_xgboost_tier2_defaults_bagging_platt_and_auto_mcw(tmp_path: Path) -> None:
    """Verify auto min_child_weight, safeguarded Platt, person-grouped bagging, and persistence."""
    pytest.importorskip("xgboost")
    from prognos._backends.boosting import (
        BoostingFitted,
        _fit_platt_2param,
        _person_stratified_bag_folds,
        _resolve_min_child_weight,
        load_boosting,
    )
    from prognos.extend import TrainingData

    # 1. Prevalence-scaled min_child_weight formula across rare, common, balanced, and tiny N
    y_rare = np.zeros(10_000, dtype=np.bool_)
    y_rare[:10] = True
    assert _resolve_min_child_weight("auto", y_rare) == 1.0
    y_common = np.zeros(1_000, dtype=np.bool_)
    y_common[:250] = True
    assert _resolve_min_child_weight("auto", y_common) == pytest.approx(
        25.0 * 0.25 * 0.75, rel=1e-12
    )
    y_tiny = np.array([True, False] * 10, dtype=np.bool_)
    assert _resolve_min_child_weight("auto", y_tiny) == 1.0
    assert _resolve_min_child_weight(3.5, y_common) == 3.5

    # 2. Safeguarded 2-parameter Platt recovers miscalibrated slope & guards edge cases
    rng = np.random.default_rng(123)
    raw_m = rng.normal(0.0, 1.0, size=4_000)
    true_logit = -0.5 + 1.6 * raw_m
    y_sim = rng.random(4_000) < (1.0 / (1.0 + np.exp(-true_logit)))
    a_hat, b_hat = _fit_platt_2param(raw_m, y_sim)
    assert abs(a_hat - (-0.5)) < 0.12
    assert abs(b_hat - 1.6) < 0.15

    # Anti-correlated noisy margin never inverts rank ordering (b > 0)
    a_bad, b_bad = _fit_platt_2param(-raw_m, y_sim)
    assert b_bad > 0.0 and np.isfinite(a_bad)
    # Constant margin & single-class guards
    a_const, b_const = _fit_platt_2param(np.zeros(100), y_sim[:100])
    assert b_const == 1.0 and np.isfinite(a_const)
    assert _fit_platt_2param(raw_m[:10], np.ones(10, dtype=np.bool_)) == (0.0, 1.0)

    # 3. Person-grouped bagging never splits one person across train/val folds
    person_ids = np.repeat(np.arange(50, dtype=np.int64), 3)
    y_multi = np.zeros(150, dtype=np.bool_)
    y_multi[::6] = True  # 25 positive persons, 25 negative persons
    folds = _person_stratified_bag_folds(y_multi, person_ids, 5, seed=7)
    assert len(folds) == 5
    covered = np.zeros(150, dtype=np.int64)
    for tr_idx, va_idx in folds:
        assert set(person_ids[tr_idx]).isdisjoint(set(person_ids[va_idx]))
        covered[va_idx] += 1
    assert np.all(covered == 1)

    # 4. End-to-end default XGBoost (bagging_folds=5, calibrate='platt', min_child_weight='auto')
    data = _synthetic_prediction_data(n=320, seed=42, with_measurement=True)
    sp = pg.Split(test_fraction=0.25, folds=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dev = pg.develop(
            PROBLEM,
            data,
            estimator=pg.XGBoost(n_trees=25),
            split=sp,
            seed=42,
        )
    fitted = dev.model.fitted_estimator
    assert isinstance(fitted, BoostingFitted)
    assert fitted.n_bags == 5
    assert fitted.platt_calibration is not None
    assert fitted.platt_calibration[1] > 0.0
    assert dev.model.tuning is not None and dev.model.tuning.num_rows == 6

    # PreparedSplit parity with default XGBoost
    with pg.prepare(
        data, dev.partition, preprocessing=pg.XGBoost().default_preprocessing(), seed=42
    ) as prep:
        m_prep = pg.fit(pg.XGBoost(n_trees=25), prep, seed=42)
    p_dev = np.asarray(
        pg.predict(dev.model, data, rows=dev.partition.test).to_arrow().column("risk").to_numpy()
    )
    p_prep = np.asarray(
        pg.predict(m_prep, data, rows=dev.partition.test).to_arrow().column("risk").to_numpy()
    )
    assert np.allclose(p_dev, p_prep, atol=1e-12)

    # Save / reload round-trip of multi-bag + Platt artifact
    save_dir = tmp_path / "xgb_bagged"
    dev.model.save(save_dir, min_cell_count=0)
    est_dir = save_dir / "estimator"
    expected_files = {
        "estimator.json",
        "covariates.parquet",
        *(f"model_{k}.json" for k in range(5)),
    }
    assert {p.name for p in est_dir.iterdir()} == expected_files
    loaded = pg.Model.load(save_dir)
    assert isinstance(loaded.fitted_estimator, BoostingFitted)
    assert loaded.fitted_estimator.n_bags == 5
    assert loaded.fitted_estimator.platt_calibration == pytest.approx(fitted.platt_calibration)
    p_loaded = np.asarray(
        pg.predict(loaded, data, rows=dev.partition.test).to_arrow().column("risk").to_numpy()
    )
    assert np.allclose(p_dev, p_loaded, atol=1e-12)
    assert loaded.importance is not None and dev.model.importance is not None
    assert loaded.importance.equals(dev.model.importance)

    # Tampering checks on multi-bag artifact (missing model_2.json, invalid platt)
    missing_bag = tmp_path / "missing_bag"
    fitted.save(missing_bag)
    (missing_bag / "model_2.json").unlink()
    with pytest.raises(DataError, match=r"model_2\.json"):
        load_boosting(missing_bag)

    bad_platt = tmp_path / "bad_platt"
    fitted.save(bad_platt)
    hdr = json.loads((bad_platt / "estimator.json").read_text())
    hdr["platt"] = [0.0, "bad"]
    (bad_platt / "estimator.json").write_text(json.dumps(hdr))
    with pytest.raises(DataError, match="Platt"):
        load_boosting(bad_platt)

    # 5. Degenerate tiny dataset (only 1 positive person) falls back cleanly without crashing
    ref_one = data.covariate_data.reference.take([0])
    tiny_feats = Features.from_csr(
        csr_array((np.ones(6), (np.arange(6), np.zeros(6, dtype=np.int32))), shape=(6, 1)),
        ref_one,
        row_ids=np.arange(6, dtype=np.int64),
    )
    tiny_fit = pg.XGBoost(n_trees=4, max_depth=2, reg_lambda=1.0).fit(
        TrainingData(
            features=tiny_feats,
            outcome=np.array([True, False, False, False, False, False], dtype=np.bool_),
            days_at_risk=np.full(6, 365, dtype=np.int64),
            validation=None,
            seed=0,
            threads=1,
        )
    )
    assert isinstance(tiny_fit, BoostingFitted)
    assert tiny_fit.n_bags == 1
    assert np.all(np.isfinite(tiny_fit.predict_risk(tiny_feats)))


def test_platt_rare_outcome_clamped_slope_converges_without_oscillation() -> None:
    """Rare-outcome under-dispersed margins hitting slope=20 converge cleanly on intercept."""
    from prognos._backends.boosting import (
        _expit,
        _fit_platt_2param,
        _fit_platt_intercept_only,
    )

    rng = np.random.default_rng(7)
    n = 20_000
    x = rng.normal(0.0, 1.0, size=n)
    # True prevalence ~ 1%, strong signal; raw margin is under-dispersed around -4.6
    # so true slope is 30 > 20 upper clamp.
    raw_m = -4.6 + 0.1 * x
    true_logit = -7.8 + 3.0 * x
    y = rng.random(n) < _expit(true_logit)
    y_f = y.astype(np.float64)
    assert 0.005 < float(np.mean(y_f)) < 0.02

    a_hat, b_hat = _fit_platt_2param(raw_m, y)
    assert b_hat == pytest.approx(20.0, abs=1e-12)
    assert (a_hat, b_hat) != (0.0, 1.0)
    assert np.isfinite(a_hat) and abs(a_hat) > 50.0

    def _logloss(z: np.ndarray) -> float:
        return float(np.mean(np.logaddexp(0.0, z) - y_f * z))

    base_loss = _logloss(raw_m)
    cal_z = a_hat + b_hat * raw_m
    cal_loss = _logloss(cal_z)
    assert cal_loss < base_loss - 1e-3
    # Calibrated mean probability matches observed prevalence closely.
    assert abs(float(np.mean(_expit(cal_z))) - float(np.mean(y_f))) < 1e-3

    # Direct 1-param intercept fit at slope=20 matches and does not oscillate.
    a_direct = _fit_platt_intercept_only(raw_m, y_f, 20.0)
    assert a_direct == pytest.approx(a_hat, rel=1e-6, abs=1e-6)
    g_at_opt = float(np.mean(_expit(a_direct + 20.0 * raw_m) - y_f)) + 1e-6 * a_direct
    assert abs(g_at_opt) < 1e-6


def test_xgboost_bagging_fold_cache_no_oof_leak_and_prepared_cap() -> None:
    """Bagged XGBoost must not leak ephemeral oof_features into shared prepared cache."""
    pytest.importorskip("xgboost")
    from prognos._backends.boosting import boosting_fold_cache, fit_boosting
    from prognos.extend import TrainingData

    data = _synthetic_prediction_data(n=180, seed=5, with_measurement=True)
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
    spec = pg.XGBoost(
        n_trees=8,
        max_depth=2,
        learning_rate=0.2,
        reg_lambda=1.0,
        bagging_folds=3,
        calibrate="platt",
    )
    shared_entries: dict[Any, Any] = {}
    shared_prepared: dict[Any, Any] = {}
    with boosting_fold_cache(entries=shared_entries, prepared=shared_prepared, max_prepared=2):
        fitted = fit_boosting(spec, td)
        assert len(shared_prepared) == 0
        assert len(shared_entries) == 0

        # Defense-in-depth FIFO cap bounds prepared cache on distinct Features objects.
        f1 = Features.from_csr(feats.to_csr(), feats.reference, row_ids=row_ids)
        f2 = Features.from_csr(feats.to_csr(), feats.reference, row_ids=row_ids)
        f3 = Features.from_csr(feats.to_csr(), feats.reference, row_ids=row_ids)
        fitted.predict_risk(f1)
        fitted.predict_risk(f2)
        assert len(shared_prepared) == 2
        fitted.predict_risk(f3)
        assert len(shared_prepared) == 2
        keys = set(shared_prepared.keys())
        assert (id(f1), f1.n_rows, f1.shape[1]) not in keys
        assert (id(f3), f3.n_rows, f3.shape[1]) in keys


def test_xgboost_zero_feature_allow_zero_trees_roundtrip_and_guards(tmp_path: Path) -> None:
    """Verify n_features=0 + allow_zero_trees save/load, residual hooks, person_ids, and platt."""
    pytest.importorskip("xgboost")
    from prognos._backends.boosting import fit_boosting, load_boosting
    from prognos.extend import TrainingData

    data = _synthetic_prediction_data(n=80, seed=11)
    row_ids = np.asarray(data.population.column("row_id").to_numpy(), dtype=np.int64)
    outcome = np.asarray(data.population.column("outcome").to_numpy(), dtype=np.bool_)
    days = np.asarray(data.population.column("days_at_risk").to_numpy(), dtype=np.int64)
    ref = data.covariate_data.reference
    empty_ref = ref.slice(0, 0)
    empty_feats = Features.from_csr(
        csr_array((80, 0), dtype=np.float32), empty_ref, row_ids=row_ids
    )
    spec = pg.XGBoost(
        n_trees=5,
        max_depth=2,
        learning_rate=0.1,
        reg_lambda=1.0,
        bagging_folds=1,
        calibrate="none",
    )

    # 1. n_features == 0 with allow_zero_trees=True save/load round-trip.
    z_fit = fit_boosting(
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
    z_dir = tmp_path / "xgb_zero_feat_zero_trees"
    z_fit.save(z_dir)
    z_loaded = load_boosting(z_dir)
    assert z_loaded.n_trees == 0
    assert np.all(z_loaded.predict_margin(empty_feats) == 0.0)
    assert np.all(z_loaded.predict_risk(empty_feats) == 0.5)
    assert z_loaded.importance() == {}

    # n_features == 0 with n_trees > 0 and constant_risk=None is still refused.
    bad_const = tmp_path / "xgb_zero_feat_null_risk"
    z_fit.save(bad_const)
    hdr = json.loads((bad_const / "estimator.json").read_text())
    hdr["n_trees"] = 1
    (bad_const / "estimator.json").write_text(json.dumps(hdr))
    with pytest.raises(DataError, match="invalid risk"):
        load_boosting(bad_const)

    # 2. Residual hook validation (train_margin / val_margin).
    feats = Features.from_csr(data.covariate_data.to_csr(), ref, row_ids=row_ids)
    f_tr = Features.from_csr(data.covariate_data.to_csr()[:60], ref, row_ids=row_ids[:60])
    f_va = Features.from_csr(data.covariate_data.to_csr()[60:], ref, row_ids=row_ids[60:])
    td_no_val = TrainingData(
        features=feats, outcome=outcome, days_at_risk=days, validation=None, seed=0, threads=1
    )
    td_val = TrainingData(
        features=f_va,
        outcome=outcome[60:],
        days_at_risk=days[60:],
        validation=None,
        seed=0,
        threads=1,
    )
    td_with_val = TrainingData(
        features=f_tr,
        outcome=outcome[:60],
        days_at_risk=days[:60],
        validation=td_val,
        seed=0,
        threads=1,
    )
    with pytest.raises(DataError, match="val_margin"):
        fit_boosting(spec, td_with_val, val_margin=np.zeros(20))
    with pytest.raises(DataError, match="val_margin"):
        fit_boosting(spec, td_with_val, train_margin=np.zeros(60))
    with pytest.raises(DataError, match="val_margin"):
        fit_boosting(spec, td_no_val, train_margin=np.zeros(80), val_margin=np.zeros(20))
    with pytest.raises(DataError, match="train_margin"):
        fit_boosting(spec, td_no_val, train_margin=np.zeros((80, 1)))
    with pytest.raises(DataError, match="train_margin"):
        fit_boosting(spec, td_no_val, train_margin=np.zeros(10))
    for bad in (np.nan, np.inf, -np.inf):
        m_bad = np.zeros(80, dtype=np.float64)
        m_bad[0] = bad
        with pytest.raises(DataError, match="non-finite"):
            fit_boosting(spec, td_no_val, train_margin=m_bad)
    with pytest.raises(DataError, match="val_margin"):
        fit_boosting(spec, td_with_val, train_margin=np.zeros(60), val_margin=np.zeros(5))
    v_bad = np.zeros(20, dtype=np.float64)
    v_bad[0] = np.nan
    with pytest.raises(DataError, match="non-finite"):
        fit_boosting(spec, td_with_val, train_margin=np.zeros(60), val_margin=v_bad)

    # 3. person_ids shape validation in _validate_tree_training.
    with pytest.raises(DataError, match="person_ids"):
        fit_boosting(
            spec,
            TrainingData(
                features=feats,
                outcome=outcome,
                days_at_risk=days,
                person_ids=np.arange(10, dtype=np.int64),
                validation=None,
                seed=0,
                threads=1,
            ),
        )
    with pytest.raises(DataError, match="person_ids"):
        fit_boosting(
            spec,
            TrainingData(
                features=feats,
                outcome=outcome,
                days_at_risk=days,
                person_ids=np.arange(80, dtype=np.int64).reshape(80, 1),
                validation=None,
                seed=0,
                threads=1,
            ),
        )

    # 4. Non-positive Platt slope refused on load.
    fitted = fit_boosting(spec, td_no_val)
    for bad_slope in (0.0, -0.5):
        bad_dir = tmp_path / f"xgb_bad_platt_{bad_slope}"
        fitted.save(bad_dir)
        p_hdr = json.loads((bad_dir / "estimator.json").read_text())
        p_hdr["platt"] = [0.0, bad_slope]
        (bad_dir / "estimator.json").write_text(json.dumps(p_hdr))
        with pytest.raises(DataError, match="Platt"):
            load_boosting(bad_dir)
