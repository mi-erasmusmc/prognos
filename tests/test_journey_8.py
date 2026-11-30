"""End-to-end Journey 8: R PatientLevelPrediction veteran."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

import prognos as pg
from prognos.bridge import plp

FIXTURES = Path(__file__).parent / "fixtures/eunomia-p1a"


def _write_rcri_like_plp_model(directory: Path) -> Path:
    """Create a savePlpModel folder mirroring an R createGlmModel RCRI score."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "attributes.json").write_text(
        json.dumps(
            {
                "class": "plpModel",
                "predictionFunction": "predictGlm",
                "modelType": "binary",
                "saveType": "RtoJson",
            }
        ),
        encoding="utf-8",
    )
    model_obj = {
        "intercept": -2.2,
        "coefficients": {
            "covariateId": [8507001, 4999],
            "coefficient": [0.25, 0.6],
            "attr_class": "data.frame",
        },
        "mapping": "logistic",
        "predictionFunction": "PatientLevelPrediction::predictGlm",
    }
    (directory / "model.json").write_text(json.dumps(model_obj), encoding="utf-8")
    (directory / "modelDesign.json").write_text(
        json.dumps(
            {
                "targetId": 1,
                "outcomeId": 3,
                "covariateSettings": [
                    {
                        "temporal": False,
                        "temporalSequence": False,
                        "DemographicsGender": True,
                        "endDays": -1,
                        "attr_class": "covariateSettings",
                        "attr_fun": "getDbDefaultCovariateData",
                    },
                    {
                        "covariateCohortId": 4,
                        "covariateName": "prior_exposure",
                        "analysisId": 999,
                        "startDay": -9999,
                        "endDay": -1,
                        "attr_class": "covariateSettings",
                        "attr_fun": "getDbCohortBasedCovariateData",
                    },
                ],
                "populationSettings": {
                    "binary": True,
                    "includeAllOutcomes": True,
                    "firstExposureOnly": True,
                    "washoutPeriod": 365,
                    "removeSubjectsWithPriorOutcome": True,
                    "priorOutcomeLookback": 99999,
                    "requireTimeAtRisk": False,
                    "minTimeAtRisk": 0,
                    "riskWindowStart": 1,
                    "startAnchor": "cohort start",
                    "riskWindowEnd": 365,
                    "endAnchor": "cohort start",
                },
                "modelSettings": {
                    "settings": {
                        "modelName": "original_rcri",
                        "predict": "predictGlm",
                        "saveType": "RtoJson",
                        "modelType": "binary",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (directory / "preprocessing.json").write_text(
        json.dumps(
            {"featureEngineering": None, "tidyCovariates": None, "requiresDenseMatrix": False}
        ),
        encoding="utf-8",
    )
    return directory


@pytest.mark.slow
@pytest.mark.cyclops
def test_journey_8_end_to_end(tmp_path: Path) -> None:
    cdm = pg.eunomia()
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )
    result = pg.develop(problem, cdm, estimator=pg.LogisticRegression(variance=0.1))

    # 1. Export prognos results to OHDSI PLP SQLite viewer database
    sqlite_path = tmp_path / "plp_results.sqlite"
    report = plp.export_results(result, sqlite_path)
    assert report.transferred
    assert report.dropped
    conn = sqlite3.connect(str(sqlite_path))
    try:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        perf_count = conn.execute("SELECT COUNT(*) FROM plp_performances").fetchone()[0]
        assert perf_count == 1
    finally:
        conn.close()

    # 2. Import an R PLP model folder and validate it on Eunomia
    rcri_dir = _write_rcri_like_plp_model(tmp_path / "original_rcri")
    model, model_report = plp.import_model(rcri_dir)
    assert model_report.transferred
    validation = pg.validate(model, cdm, target=pg.Cohort(1), outcome=pg.Cohort(3))
    assert validation.evaluation.metric("auroc").value is not None

    # 3. Import data + partition exported from R, refit with R's variance & preprocessing,
    #    verify test AUROC parity, and export the model back to R format.
    plp_problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        first_entry_only=False,
        min_prior_observation=0,
        incomplete_follow_up="drop_non_outcomes",
    )
    data, data_report = plp.import_data(FIXTURES, plp_problem)
    assert data_report.transferred
    partition = plp.import_partition(FIXTURES / "lasso_split.parquet")

    r_model = pg.fit(
        pg.LogisticRegression(variance=0.12460666985022917),
        data,
        partition,
        preprocessing=[
            pg.preprocessing.RemoveRareCovariates(),
            pg.preprocessing.RemoveRedundantCovariates(),
            pg.preprocessing.Normalize(),
        ],
    )
    r_test = pg.predict(r_model, data, rows=partition.test)
    auroc = pg.evaluate(r_test, bootstrap_samples=0).metric("auroc").value
    assert auroc is not None

    r_stats = pq.read_table(FIXTURES / "lasso_eval_evaluationStatistics.parquet").to_pylist()
    r_expected_auc = next(
        float(r["value"]) for r in r_stats if r["evaluation"] == "Test" and r["metric"] == "AUROC"
    )
    # R's tidyCovariateData drops 4 one-hot reference levels and uses floor(minFraction * N),
    # whereas prognos keeps all one-hot levels under L1 shrinkage (~0.008 AUROC delta).
    assert abs(auroc - r_expected_auc) < 0.01

    # Export model back to R savePlpModel format and verify round-trip predictions
    exported_dir = tmp_path / "model_for_r"
    export_report = plp.export_model(r_model, exported_dir)
    assert export_report.transferred
    reloaded, _ = plp.import_model(exported_dir)
    reloaded_preds = pg.predict(reloaded, data, rows=partition.test)
    diff = np.max(
        np.abs(
            r_test.to_arrow().column("risk").to_numpy()
            - reloaded_preds.to_arrow().column("risk").to_numpy()
        )
    )
    assert float(diff) < 1e-12
