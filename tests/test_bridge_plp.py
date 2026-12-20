"""Tests for the R PatientLevelPrediction bridge (prognos.bridge.plp)."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import prognos as pg
from prognos._db.covariates import (
    AGE_YEARS_KEY,
    ATTRIBUTE_CODES,
    RANGE_GROUPS,
    analysis_identity,
    covariate_id,
)
from prognos._errors import DataError, SpecError
from prognos.bridge import plp
from prognos.bridge._fe_map import (
    fe_settings_to_prognos,
    map_fe_covariate_id,
    prognos_covariate_to_fe,
    prognos_to_fe_settings,
)
from prognos.covariates import (
    CohortPresence,
    ConceptCounts,
    Concepts,
    Covariates,
    Demographics,
    Events,
    MeasurementValues,
    RiskScore,
    Window,
)
from prognos.extend import CovariateAnalysis, ExtractionContext
from prognos.preprocessing import Normalize, RemoveRareCovariates, RemoveRedundantCovariates

FIXTURES = Path(__file__).parent / "fixtures/eunomia-p1a"
P1A_LASSO_MODEL = FIXTURES / "plp-native/P1a_lasso/plpResult/model"
P1A_COX_MODEL = FIXTURES / "plp-native/P1a_cox/plpResult/model"

EXPECTED_PLP_TABLES = {
    "cohorts",
    "cohort_definition",
    "database_details",
    "database_meta_data",
    "tars",
    "population_settings",
    "covariate_settings",
    "model_settings",
    "split_settings",
    "plp_data_settings",
    "feature_engineering_settings",
    "tidy_covariates_settings",
    "sample_settings",
    "hyperparameter_settings",
    "model_designs",
    "diagnostics",
    "diagnostic_summary",
    "diagnostic_predictors",
    "diagnostic_participants",
    "diagnostic_outcomes",
    "diagnostic_designs",
    "models",
    "recalibrations",
    "performances",
    "attrition",
    "prediction_distribution",
    "covariate_summary",
    "threshold_summary",
    "calibration_summary",
    "evaluation_statistics",
    "demographic_summary",
    "package_version",
    "migration",
}


def _plp_binary_problem() -> pg.Problem:
    return pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        first_entry_only=False,
        min_prior_observation=0,
        incomplete_follow_up="drop_non_outcomes",
    )


def _plp_cox_problem() -> pg.Problem:
    return pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        first_entry_only=False,
        min_prior_observation=0,
        incomplete_follow_up="keep",
    )


def _make_glm_model_dir(
    dst: Path,
    *,
    mapping: object = "logistic",
    intercept: float = -2.0,
    coefficients: list[tuple[int, float]] | None = None,
    covariate_settings: object = None,
    prediction_function: str = "predictGlm",
    save_type: str = "RtoJson",
) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    coefs = coefficients if coefficients is not None else [(8507001, 0.5), (1901, 0.25)]
    cov_settings = (
        covariate_settings
        if covariate_settings is not None
        else {
            "temporal": False,
            "temporalSequence": False,
            "DemographicsGender": True,
            "CharlsonIndex": True,
            "endDays": -1,
            "attr_class": "covariateSettings",
            "attr_fun": "getDbDefaultCovariateData",
        }
    )
    (dst / "attributes.json").write_text(
        json.dumps(
            {
                "class": "plpModel",
                "predictionFunction": prediction_function,
                "modelType": "binary",
                "saveType": save_type,
            }
        ),
        encoding="utf-8",
    )
    model_obj = {
        "intercept": intercept,
        "coefficients": {
            "covariateId": [c[0] for c in coefs],
            "coefficient": [c[1] for c in coefs],
            "attr_class": "data.frame",
        },
        "mapping": mapping,
        "predictionFunction": f"PatientLevelPrediction::{prediction_function}",
    }
    (dst / "model.json").write_text(json.dumps(model_obj), encoding="utf-8")
    (dst / "modelDesign.json").write_text(
        json.dumps(
            {
                "targetId": 1,
                "outcomeId": 3,
                "covariateSettings": cov_settings,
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
                        "modelName": "existingGlm",
                        "predict": prediction_function,
                        "saveType": save_type,
                        "modelType": "binary",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (dst / "preprocessing.json").write_text(
        json.dumps(
            {"featureEngineering": None, "tidyCovariates": None, "requiresDenseMatrix": False}
        ),
        encoding="utf-8",
    )
    return dst


def _has_r_plp() -> bool:
    if shutil.which("Rscript") is None:
        return False
    proc = subprocess.run(
        ["Rscript", "-e", "cat(requireNamespace('PatientLevelPrediction', quietly = TRUE))"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip() == "TRUE"


# --- 1. FeatureExtraction mapping tests ------------------------------------------------


def test_fe_map_demographics_and_standard_analyses_match_prognos_hashes() -> None:
    settings = {
        "temporal": False,
        "temporalSequence": False,
        "DemographicsGender": True,
        "DemographicsAge": True,
        "DemographicsAgeGroup": True,
        "DemographicsRace": True,
        "DemographicsEthnicity": True,
        "DemographicsIndexYear": True,
        "DemographicsIndexMonth": True,
        "ConditionOccurrenceLongTerm": True,
        "ConditionEraShortTerm": True,
        "ConditionGroupEraLongTerm": True,
        "DrugExposureMediumTerm": True,
        "DrugEraOverlapping": True,
        "DrugGroupEraShortTerm": True,
        "ProcedureOccurrenceLongTerm": True,
        "DeviceExposureShortTerm": True,
        "MeasurementLongTerm": True,
        "MeasurementValueLongTerm": True,
        "MeasurementRangeGroupLongTerm": True,
        "ObservationLongTerm": True,
        "CharlsonIndex": True,
        "Dcsi": True,
        "Chads2": True,
        "Chads2Vasc": True,
        "DistinctConditionCountLongTerm": True,
        "VisitCountShortTerm": True,
        "MeasurementValueAsConceptLongTerm": True,  # unmapped
        "longTermStartDays": -365,
        "mediumTermStartDays": -180,
        "shortTermStartDays": -30,
        "endDays": -1,
    }
    fe_map = fe_settings_to_prognos(settings)
    assert any("MeasurementValueAsConceptLongTerm" in d for d in fe_map.dropped)

    # Demographics exact hash matches
    cases: list[tuple[int, tuple[object, ...]]] = [
        (8507001, ("Demographics", 8507, None, None, None, None)),
        (8532001, ("Demographics", 8532, None, None, None, None)),
        (1002, ("Demographics", AGE_YEARS_KEY, None, None, None, None)),
        (12003, ("Demographics", -(100 + 12), None, None, None, None)),
        (8527004, ("Demographics", 8527, None, ATTRIBUTE_CODES["race"], None, None)),
        (38003564005, ("Demographics", 38003564, None, ATTRIBUTE_CODES["ethnicity"], None, None)),
        (2020006, ("Demographics", -2020, None, None, None, None)),
        (7007, ("Demographics", -(200 + 7), None, None, None, None)),
        # Concepts / Eras / Groups
        (
            201820102,
            (
                analysis_identity(Concepts(domain="condition", window=Window(-365, -1))),
                201820,
                None,
                None,
                -365,
                -1,
            ),
        ),
        (
            201820210,
            (
                analysis_identity(
                    Concepts(domain="condition", eras=True, ancestors=True, window=Window(-365, -1))
                ),
                201820,
                None,
                None,
                -365,
                -1,
            ),
        ),
        (
            1124957405,
            (
                analysis_identity(Concepts(domain="drug", eras=True, window=Window(-1, -1))),
                1124957,
                None,
                None,
                -1,
                -1,
            ),
        ),
        # Measurement value & range group
        (
            3000963 * 1_000_000 + 718 * 1000 + 706,
            (
                analysis_identity(MeasurementValues(window=Window(-365, -1))),
                3000963,
                718,
                None,
                -365,
                -1,
            ),
        ),
        (
            3000963 * 10_000 + 3 * 1000 + 710,
            (
                analysis_identity(MeasurementValues(window=Window(-365, -1), as_range_groups=True)),
                3000963,
                0,
                RANGE_GROUPS["above"],
                -365,
                -1,
            ),
        ),
        # Risk scores & counts
        (1901, (analysis_identity(RiskScore(score="charlson")), 0, None, None, None, -1)),
        (1902, (analysis_identity(RiskScore(score="dcsi")), 0, None, None, None, -1)),
        (1903, (analysis_identity(RiskScore(score="chads2")), 0, None, None, None, -1)),
        (1904, (analysis_identity(RiskScore(score="cha2ds2_vasc")), 0, None, None, None, -1)),
        (
            1905,
            (
                analysis_identity(ConceptCounts(domain="condition", window=Window(-365, -1))),
                0,
                None,
                None,
                -365,
                -1,
            ),
        ),
        (
            1922,
            (
                analysis_identity(ConceptCounts(domain="visit", window=Window(-30, -1))),
                0,
                None,
                None,
                -30,
                -1,
            ),
        ),
    ]
    for fe_id, expected_key in cases:
        mapped = map_fe_covariate_id(fe_id, fe_map)
        assert mapped is not None, f"Failed to map FE covariateId {fe_id}"
        assert mapped.covariate_id == covariate_id(expected_key), f"Hash mismatch for {fe_id}"


def test_fe_map_round_trip_on_default_and_eunomia_covariates() -> None:
    covs = Covariates.plp(end_day=-1)
    exported = prognos_to_fe_settings(covs)
    assert exported.settings["DemographicsGender"] is True
    assert exported.settings["DemographicsAgeGroup"] is True
    assert exported.settings["CharlsonIndex"] is True
    assert exported.settings["endDays"] == -1
    assert exported.notes  # notes occurrence -> era group mapping

    # Encode and decode a sample condition group & charlson reference row
    ref_charlson = {
        "analysis": analysis_identity(RiskScore(score="charlson", window=Window(None, -1))),
        "concept_id": 0,
        "unit_concept_id": None,
        "value_concept_id": None,
        "window_start": None,
        "window_end": -1,
    }
    fe_id, fe_aid, fe_concept = prognos_covariate_to_fe(ref_charlson, exported)
    assert (fe_id, fe_aid, fe_concept) == (1901, 901, 0)
    re_map = fe_settings_to_prognos(exported.settings)
    decoded = map_fe_covariate_id(fe_id, re_map)
    assert decoded is not None
    assert decoded.covariate_id == covariate_id((ref_charlson["analysis"], 0, None, None, None, -1))


# --- 2. import_model numerical parity on P1a_lasso and P1a_cox -------------------------


def test_import_model_p1a_lasso_prediction_parity() -> None:
    model, model_report = plp.import_model(P1A_LASSO_MODEL)
    assert model.outcome_type == "binary"
    assert model.intercept is not None
    assert model.importance is not None
    assert model.importance.num_rows > 0
    assert model_report.transferred

    data, data_report = plp.import_data(FIXTURES, _plp_binary_problem())
    partition = plp.import_partition(FIXTURES / "lasso_split.parquet")
    assert data.population.num_rows == 1767
    assert data_report.transferred
    assert data_report.dropped  # MeasurementValueAsConcept / ObservationValueAsConcept

    preds = pg.predict(model, data, rows=partition.test)
    pred_tbl = preds.to_arrow()
    r_test = pq.read_table(FIXTURES / "lasso_prediction_test.parquet")

    pg_by_row = dict(
        zip(
            pred_tbl.column("row_id").to_pylist(),
            pred_tbl.column("risk").to_pylist(),
            strict=True,
        )
    )
    r_rows = [int(x) for x in r_test.column("rowId").to_pylist()]
    r_risks = np.asarray(r_test.column("value").to_numpy(), dtype=np.float64)
    pg_risks = np.array([pg_by_row[rid] for rid in r_rows], dtype=np.float64)

    max_diff = float(np.max(np.abs(pg_risks - r_risks)))
    assert max_diff < 1e-6, f"Expected near-exact parity with R, got max_diff={max_diff}"

    ev = pg.evaluate(preds, bootstrap_samples=0)
    r_stats = pq.read_table(FIXTURES / "lasso_eval_evaluationStatistics.parquet").to_pylist()
    r_test_auc = next(
        float(r["value"]) for r in r_stats if r["evaluation"] == "Test" and r["metric"] == "AUROC"
    )
    assert ev.metric("auroc").value is not None
    assert abs(ev.metric("auroc").value - r_test_auc) < 1e-6


def test_import_model_p1a_cox_prediction_parity() -> None:
    model, model_report = plp.import_model(P1A_COX_MODEL)
    assert model.outcome_type == "survival"
    assert model.baseline_hazard is not None
    assert model.horizons == (365,)
    assert model_report.transferred

    data, _ = plp.import_data(FIXTURES, _plp_cox_problem())
    partition = plp.import_partition(FIXTURES / "cox_split.parquet")
    assert data.population.num_rows == 1800

    preds = pg.predict(model, data, rows=partition.test, horizons=[90, 365])
    pred_tbl = preds.to_arrow()
    r_test = pq.read_table(FIXTURES / "cox_prediction_test.parquet")

    pg_by_row = dict(
        zip(
            pred_tbl.column("row_id").to_pylist(),
            pred_tbl.column("risk_365").to_pylist(),
            strict=True,
        )
    )
    r_rows = [int(x) for x in r_test.column("rowId").to_pylist()]
    r_risks = np.asarray(r_test.column("value").to_numpy(), dtype=np.float64)
    pg_risks = np.array([pg_by_row[rid] for rid in r_rows], dtype=np.float64)

    max_diff = float(np.max(np.abs(pg_risks - r_risks)))
    assert max_diff < 1e-6, f"Expected near-exact Cox parity with R, got max_diff={max_diff}"
    # Monotonicity across horizons: risk_90 <= risk_365
    r90 = np.asarray(pred_tbl.column("risk_90").to_numpy(), dtype=np.float64)
    r365 = np.asarray(pred_tbl.column("risk_365").to_numpy(), dtype=np.float64)
    assert bool(np.all(r90 <= r365 + 1e-12))


# --- 3. import_data + import_partition + pg.fit parity ---------------------------------


@pytest.mark.cyclops
def test_import_data_and_fit_parity_against_r() -> None:
    data, _ = plp.import_data(FIXTURES, _plp_binary_problem())
    partition = plp.import_partition(FIXTURES / "lasso_split.parquet")

    # Verify R's 1-based sparse rowIds are preserved unchanged
    pop_rids = set(data.population.column("row_id").to_pylist())
    part_rids = set(partition.to_arrow().column("row_id").to_pylist())
    assert pop_rids == part_rids
    assert max(pop_rids) == 1800
    assert data.covariate_data.shape[0] == 1767

    fitted = pg.fit(
        pg.LogisticRegression(variance=0.12460666985022917),
        data,
        partition,
        preprocessing=[
            RemoveRareCovariates(min_fraction=0.001),
            RemoveRedundantCovariates(),
            Normalize(method="max"),
        ],
    )
    test_preds = pg.predict(fitted, data, rows=partition.test)
    ev = pg.evaluate(test_preds, bootstrap_samples=0)

    r_stats = pq.read_table(FIXTURES / "lasso_eval_evaluationStatistics.parquet").to_pylist()
    r_test_auc = next(
        float(r["value"]) for r in r_stats if r["evaluation"] == "Test" and r["metric"] == "AUROC"
    )
    assert ev.metric("auroc").value is not None
    # R's FeatureExtraction::tidyCovariateData drops 4 one-hot reference levels
    # (e.g. index month: 5, gender = FEMALE) and uses floor(minFraction * N),
    # whereas prognos keeps all one-hot levels under L1 shrinkage (~0.008 AUROC delta).
    assert abs(ev.metric("auroc").value - r_test_auc) < 0.01


def test_import_data_and_partition_error_cases(tmp_path: Path) -> None:
    with pytest.raises(DataError):
        plp.import_data(tmp_path / "nonexistent", _plp_binary_problem())

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(DataError):
        plp.import_data(empty_dir, _plp_binary_problem())

    # Partition missing column
    bad_part = tmp_path / "bad_split.parquet"
    pq.write_table(pa.table({"rowId": [1, 2]}), bad_part)
    with pytest.raises(DataError):
        plp.import_partition(bad_part)

    # Partition invalid index (-2)
    bad_idx = tmp_path / "bad_idx.parquet"
    pq.write_table(pa.table({"rowId": [1, 2], "index": [-2, 1]}), bad_idx)
    with pytest.raises(DataError):
        plp.import_partition(bad_idx)

    # Partition with person split across test and fold_0
    split_person = tmp_path / "split_person.parquet"
    pq.write_table(
        pa.table({"rowId": [1, 2], "subjectId": [99, 99], "index": [-1, 1]}),
        split_person,
    )
    with pytest.raises(DataError):
        plp.import_partition(split_person)


# --- 4. createGlmModel import & Eunomia validation -------------------------------------


def test_import_glm_model_and_validate_on_eunomia(tmp_path: Path) -> None:
    # RCRI-style GLM model using CohortPresence + DemographicsGender
    glm_dir = _make_glm_model_dir(
        tmp_path / "rcri_glm",
        mapping="logistic",
        intercept=-2.5,
        coefficients=[(8507001, 0.3), (4999, 0.7)],  # cohortId=4, analysisId=999 -> 4999
        covariate_settings=[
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
                "covariateName": "prior_nsaids",
                "analysisId": 999,
                "startDay": -9999,
                "endDay": -1,
                "attr_class": "covariateSettings",
                "attr_fun": "getDbCohortBasedCovariateData",
            },
        ],
    )
    model, report = plp.import_model(glm_dir)
    assert model.outcome_type == "binary"
    assert model.intercept == pytest.approx(-2.5)
    assert any(isinstance(a, CohortPresence) for a in model.covariates.analyses)
    assert report.transferred

    cdm = pg.eunomia()
    val = pg.validate(model, cdm, target=pg.Cohort(1), outcome=pg.Cohort(3))
    assert val.evaluation.metric("auroc").value is not None

    # Linear / identity mapping
    lin_dir = _make_glm_model_dir(
        tmp_path / "lin_glm",
        mapping="linear",
        intercept=0.1,
        coefficients=[(8507001, 0.05)],
    )
    lin_model, _ = plp.import_model(lin_dir)
    assert lin_model.intercept is None  # identity link has no logit intercept


# --- 5. Security tests on import_model -------------------------------------------------


def test_import_model_security_rejections(tmp_path: Path) -> None:
    # Symlinked model directory
    real_dir = _make_glm_model_dir(tmp_path / "real_glm")
    sym_dir = tmp_path / "sym_glm"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(DataError):
        plp.import_model(sym_dir)

    # Symlinked file inside directory
    inside_sym = tmp_path / "inside_sym"
    shutil.copytree(real_dir, inside_sym)
    (inside_sym / "extra.json").symlink_to(real_dir / "model.json")
    with pytest.raises(DataError):
        plp.import_model(inside_sym)

    # Unsupported saveType (xgboost / python)
    bad_save = _make_glm_model_dir(tmp_path / "bad_save", save_type="xgboost")
    with pytest.raises(DataError):
        plp.import_model(bad_save)

    # Arbitrary code hook in predictionFunction
    bad_pred = _make_glm_model_dir(
        tmp_path / "bad_pred", prediction_function="function(m, d, c) system('id')"
    )
    with pytest.raises(DataError):
        plp.import_model(bad_pred)

    # Arbitrary R code string in GLM mapping
    bad_map = _make_glm_model_dir(tmp_path / "bad_map", mapping="function(x) system('id')")
    with pytest.raises(DataError):
        plp.import_model(bad_map)

    # Non-empty featureEngineering hook
    fe_hook = _make_glm_model_dir(tmp_path / "fe_hook")
    (fe_hook / "preprocessing.json").write_text(
        json.dumps(
            {
                "featureEngineering": [{"attr_fun": "customEvilHook"}],
                "tidyCovariates": None,
                "requiresDenseMatrix": False,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DataError):
        plp.import_model(fe_hook)

    # Non-zero coefficient on unmapped FE covariate (analysis 999 not in settings)
    unmapped_nz = _make_glm_model_dir(tmp_path / "unmapped_nz", coefficients=[(12345999, 0.5)])
    with pytest.raises(DataError):
        plp.import_model(unmapped_nz)


# --- 6. export_model round-trip, rejections, and optional R validation -----------------


@pytest.mark.cyclops
def test_export_model_round_trip_logistic_and_cox(tmp_path: Path) -> None:
    # Logistic round-trip from imported P1a_lasso
    lasso_in, _ = plp.import_model(P1A_LASSO_MODEL)
    data_bin, _ = plp.import_data(FIXTURES, _plp_binary_problem())
    part_bin = plp.import_partition(FIXTURES / "lasso_split.parquet")

    out_lasso = tmp_path / "exported_lasso"
    rep = plp.export_model(lasso_in, out_lasso)
    assert rep.transferred
    assert (out_lasso / "attributes.json").is_file()
    assert (out_lasso / "model.json").is_file()
    assert (out_lasso / "modelDesign.json").is_file()
    assert (out_lasso / "preprocessing.json").is_file()
    assert (out_lasso / "trainDetails.json").is_file()
    assert (out_lasso / "covariateImportance.csv").is_file()

    # Refuses existing path
    with pytest.raises(DataError):
        plp.export_model(lasso_in, out_lasso)

    lasso_rt, _ = plp.import_model(out_lasso)
    p1 = pg.predict(lasso_in, data_bin, rows=part_bin.test).to_arrow().column("risk").to_numpy()
    p2 = pg.predict(lasso_rt, data_bin, rows=part_bin.test).to_arrow().column("risk").to_numpy()
    assert float(np.max(np.abs(p1 - p2))) < 1e-12

    # Cox round-trip from imported P1a_cox
    cox_in, _ = plp.import_model(P1A_COX_MODEL)
    data_cox, _ = plp.import_data(FIXTURES, _plp_cox_problem())
    part_cox = plp.import_partition(FIXTURES / "cox_split.parquet")

    out_cox = tmp_path / "exported_cox"
    plp.export_model(cox_in, out_cox)
    cox_rt, _ = plp.import_model(out_cox)
    c1 = (
        pg.predict(cox_in, data_cox, rows=part_cox.test, horizons=[365])
        .to_arrow()
        .column("risk_365")
        .to_numpy()
    )
    c2 = (
        pg.predict(cox_rt, data_cox, rows=part_cox.test, horizons=[365])
        .to_arrow()
        .column("risk_365")
        .to_numpy()
    )
    assert float(np.max(np.abs(c1 - c2))) < 1e-12

    # Optional real R loadPlpModel validation
    if _has_r_plp():
        for folder in (out_lasso, out_cox):
            proc = subprocess.run(
                [
                    "Rscript",
                    "-e",
                    f"m <- PatientLevelPrediction::loadPlpModel({str(folder)!r}); "
                    "stopifnot(inherits(m, 'plpModel'), "
                    "!is.null(m$model), !is.null(m$modelDesign))",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"R loadPlpModel failed: {proc.stderr}"


@pytest.mark.slow
def test_export_model_rejects_unsupported_models_and_covariates(tmp_path: Path) -> None:
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )

    # Points score rejected
    points_model = pg.Model.from_coefficients(
        problem,
        Covariates([Demographics(age="none", sex=True)]),
        coefficients={("demographics", "sex:male"): 1.0},
        risk_by_score={0: 0.05, 1: 0.15},
    )
    with pytest.raises(DataError):
        plp.export_model(points_model, tmp_path / "points")

    # CohortPresence rejected
    cp_model = pg.Model.from_coefficients(
        problem,
        Covariates([CohortPresence(cohorts=[pg.Cohort(4)], name="cp")]),
        coefficients={("cp", 4): 0.5},
        intercept=-2.0,
    )
    with pytest.raises(DataError):
        plp.export_model(cp_model, tmp_path / "cp")

    # Events rejected
    ev_model = pg.Model.from_coefficients(
        problem,
        Covariates([Events(domains=["condition"], window=Window(-365, -1), name="ev")]),
        coefficients={("ev", 201820): 0.5},
        intercept=-2.0,
    )
    with pytest.raises(DataError):
        plp.export_model(ev_model, tmp_path / "ev")

    # Custom analysis rejected
    @dataclass(frozen=True, slots=True, kw_only=True)
    class _CustomCov(CovariateAnalysis):
        is_binary: ClassVar[bool] = True

        def build_sql(self, context: ExtractionContext) -> str:
            return ""

    custom_model = pg.Model.from_coefficients(
        problem,
        Covariates([_CustomCov(name="mycustom")]),
        coefficients={("mycustom", 1): 0.5},
        intercept=-2.0,
    )
    with pytest.raises(DataError):
        plp.export_model(custom_model, tmp_path / "custom")

    # Tree / boosting model rejected
    cdm = pg.eunomia()
    gbm_res = pg.develop(
        problem,
        cdm,
        covariates=Covariates([Demographics()]),
        estimator=pg.XGBoost(n_trees=5, max_depth=2, learning_rate=0.1),
    )
    with pytest.raises(DataError):
        plp.export_model(gbm_res.model, tmp_path / "gbm")


# --- 7. export_results SQLite schema, FK integrity & strict privacy suppression --------


@pytest.mark.slow
@pytest.mark.cyclops
def test_export_results_sqlite_schema_fk_and_suppression(tmp_path: Path) -> None:
    cdm = pg.eunomia()
    problem_bin = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    dev_bin = pg.develop(
        problem_bin,
        cdm,
        estimator=pg.LogisticRegression(variance=0.1),
        preprocessing=pg.preprocessing.plp(),
    )
    val_bin = pg.validate(dev_bin.model, cdm, target=pg.Cohort(1), outcome=pg.Cohort(3))

    problem_cox = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    dev_cox = pg.develop(
        problem_cox,
        cdm,
        estimator=pg.CoxRegression(variance=0.1),
        horizons=[180, 365],
    )

    # Validation of table_prefix & min_cell_count
    with pytest.raises(SpecError):
        plp.export_results(dev_bin, tmp_path / "bad1.sqlite", min_cell_count=-1)
    with pytest.raises(SpecError):
        plp.export_results(dev_bin, tmp_path / "bad2.sqlite", table_prefix="plp;DROP TABLE")
    with pytest.raises(SpecError):
        plp.export_results(dev_bin, tmp_path / "bad3.sqlite", table_prefix="123bad")
    with pytest.raises(SpecError):
        plp.export_results(dev_bin, tmp_path / "bad4.sqlite", table_prefix="___")

    db_path = tmp_path / "results.sqlite"
    report = plp.export_results([dev_bin, val_bin, dev_cox], db_path, min_cell_count=5)
    assert len(report.transferred) == 3
    assert any("calibration curve" in d.lower() for d in report.dropped)
    assert any("net_benefit" in d.lower() for d in report.dropped)
    assert any("horizon" in d.lower() for d in report.dropped)
    assert any("c_index_uno" in d or "integrated_brier" in d for d in report.dropped)

    # Refuses existing DB
    with pytest.raises(DataError):
        plp.export_results(dev_bin, db_path)

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        fk = conn.execute("PRAGMA foreign_key_check").fetchall()
        assert fk == [], f"Foreign key violations: {fk}"

        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        expected = {f"plp_{t}" for t in EXPECTED_PLP_TABLES}
        assert tables == expected

        ver = conn.execute("SELECT version_number FROM plp_package_version").fetchall()
        assert ver == [("6.7.0",)]
        migs = conn.execute(
            "SELECT migration_file, migration_order FROM plp_migration ORDER BY migration_order"
        ).fetchall()
        assert migs == [
            ("Migration_1-store_version.sql", 1),
            ("Migration_2-add_hyperparameter_settings.sql", 2),
            ("Migration_3-add_model_name.sql", 3),
        ]

        # No host filesystem paths in plp_model_file
        model_files = [
            r[0] for r in conn.execute("SELECT plp_model_file FROM plp_models").fetchall()
        ]
        assert model_files
        assert all("/" not in mf and "\\" not in mf for mf in model_files)

        # Performances: 2 dev (1) and 1 val (0)
        dev_flags = [
            r[0]
            for r in conn.execute(
                "SELECT model_development FROM plp_performances ORDER BY performance_id"
            ).fetchall()
        ]
        assert dev_flags == [1, 0, 1]

        # Evaluation statistics contains mapped PLP metric names
        metrics = {
            r[0] for r in conn.execute("SELECT DISTINCT metric FROM plp_evaluation_statistics")
        }
        assert {"AUROC", "AUPRC", "brier score", "populationSize", "outcomeCount"} <= metrics
        assert "C-statistic" in metrics

        # STRICT privacy check: ZERO small counts (0 < c < 5) across EVERY count-bearing table!
        _assert_no_small_counts(conn, "plp_", min_cell_count=5)
    finally:
        conn.close()

    # Extreme suppression threshold: min_cell_count=500 suppresses small cells AND dependent means!
    strict_db = tmp_path / "strict_suppression.sqlite"
    plp.export_results(dev_bin, strict_db, min_cell_count=500)
    conn2 = sqlite3.connect(str(strict_db))
    try:
        assert conn2.execute("PRAGMA foreign_key_check").fetchall() == []
        _assert_no_small_counts(conn2, "plp_", min_cell_count=500)
        # When outcomeCount < 500, AUROC must be NULL (suppressed)
        auroc_vals = [
            r[0]
            for r in conn2.execute(
                "SELECT value FROM plp_evaluation_statistics WHERE metric = 'AUROC'"
            ).fetchall()
        ]
        assert auroc_vals and all(v is None for v in auroc_vals)
        # Calibration summary: observed_incidence must also be NULL when counts are suppressed
        cal_rows = conn2.execute(
            "SELECT person_count_at_risk, person_count_with_outcome, observed_incidence "
            "FROM plp_calibration_summary"
        ).fetchall()
        assert cal_rows
        for n_c, e_c, obs in cal_rows:
            if n_c is None or e_c is None:
                assert obs is None
    finally:
        conn2.close()

    # Custom prefix & unprefixed StudyResult export
    study = pg.Study.grid(
        name="bridge-study",
        problems=[problem_bin],
        estimators=[pg.LogisticRegression(variance=0.1)],
    )
    study_res = pg.run(study, cdm)
    unprefixed = tmp_path / "unprefixed.sqlite"
    plp.export_results(study_res, unprefixed, table_prefix="")
    conn3 = sqlite3.connect(str(unprefixed))
    try:
        t3 = {
            r[0]
            for r in conn3.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert t3 == EXPECTED_PLP_TABLES
        assert conn3.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        conn3.close()


def _assert_no_small_counts(conn: sqlite3.Connection, p: str, *, min_cell_count: int) -> None:
    """Assert ZERO small counts (0 < c < min_cell_count) or unblanked dependent stats."""

    def check_val(v: object, ctx: str) -> None:
        if v is None:
            return
        val = float(v)  # type: ignore[arg-type]
        assert not (0 < val < min_cell_count), f"Small count {val} leaked in {ctx}"

    # attrition
    for tc, up, out in conn.execute(
        f"SELECT target_count, unique_people, outcomes FROM {p}attrition"
    ):
        check_val(tc, "attrition.target_count")
        check_val(up, "attrition.unique_people")
        check_val(out, "attrition.outcomes")
        if tc is not None and out is not None:
            check_val(tc - out, "attrition.target_count - outcomes")

    # evaluation_statistics counts
    for ev, metric, val in conn.execute(
        f"SELECT evaluation, metric, value FROM {p}evaluation_statistics "
        "WHERE metric IN ('populationSize', 'outcomeCount')"
    ):
        check_val(val, f"evaluation_statistics.{ev}.{metric}")

    # calibration_summary
    for row in conn.execute(
        f"SELECT person_count_at_risk, person_count_with_outcome, "
        f"average_predicted_probability, observed_incidence FROM {p}calibration_summary"
    ):
        n_c, e_c, avg_p, obs = row
        check_val(n_c, "calibration_summary.n")
        check_val(e_c, "calibration_summary.e")
        if n_c is not None and e_c is not None:
            check_val(n_c - e_c, "calibration_summary.n-e")
        if n_c is None or e_c is None:
            assert avg_p is None and obs is None

    # threshold_summary
    for row in conn.execute(
        f"SELECT positive_count, negative_count, true_count, false_count, "
        f"true_positive_count, true_negative_count, false_positive_count, false_negative_count, "
        f"sensitivity, specificity FROM {p}threshold_summary"
    ):
        counts = row[:8]
        sens, spec = row[8], row[9]
        for c in counts:
            check_val(c, "threshold_summary.count")
        if any(c is None for c in counts):
            assert all(c is None for c in counts)
            assert sens is None and spec is None

    # prediction_distribution
    for row in conn.execute(
        f"SELECT person_count, average_predicted_probability, median_predicted_probability "
        f"FROM {p}prediction_distribution"
    ):
        cnt, avg_p, med_p = row
        check_val(cnt, "prediction_distribution.person_count")
        if cnt is None:
            assert avg_p is None and med_p is None

    # demographic_summary
    for row in conn.execute(
        f"SELECT person_count_at_risk, person_count_with_outcome, average_predicted_probability "
        f"FROM {p}demographic_summary"
    ):
        n_c, e_c, avg_p = row
        check_val(n_c, "demographic_summary.n")
        check_val(e_c, "demographic_summary.e")
        if n_c is not None and e_c is not None:
            check_val(n_c - e_c, "demographic_summary.n-e")
        if n_c is None or e_c is None:
            assert avg_p is None

    # covariate_summary
    for row in conn.execute(
        f"SELECT covariate_count, covariate_mean, "
        f"with_no_outcome_covariate_count, with_no_outcome_covariate_mean, "
        f"with_outcome_covariate_count, with_outcome_covariate_mean, standardized_mean_diff "
        f"FROM {p}covariate_summary"
    ):
        cnt, mean, c_no, m_no, c_out, m_out, smd = row
        check_val(cnt, "covariate_summary.count")
        check_val(c_no, "covariate_summary.count_no_outcome")
        check_val(c_out, "covariate_summary.count_outcome")
        if cnt is None:
            assert mean is None
        if c_no is None or c_out is None:
            assert m_no is None and m_out is None and smd is None


# --- 8. import_analysis strict vs non-strict -------------------------------------------


def test_import_analysis_p1a_lasso_and_cox_and_strict_mode(tmp_path: Path) -> None:
    lasso_analysis, lasso_report = plp.import_analysis(P1A_LASSO_MODEL / "modelDesign.json")
    assert lasso_analysis.problem.target.id == 1
    assert lasso_analysis.problem.outcome.id == 3
    assert lasso_analysis.problem.time_at_risk == pg.TimeAtRisk(1, 365)
    assert lasso_analysis.problem.incomplete_follow_up == "drop_non_outcomes"
    assert isinstance(lasso_analysis.estimator, pg.LogisticRegression)
    assert lasso_analysis.estimator.penalty == "lasso"
    assert lasso_analysis.split is not None
    assert lasso_analysis.split.test_fraction == pytest.approx(0.25)
    assert lasso_analysis.split.folds == 3
    assert lasso_analysis.seed == 12
    assert lasso_report.transferred

    cox_analysis, _ = plp.import_analysis(P1A_COX_MODEL / "modelDesign.json")
    assert isinstance(cox_analysis.estimator, pg.CoxRegression)
    assert cox_analysis.problem.incomplete_follow_up == "keep"

    # studyStartDate / studyEndDate map cleanly into Problem(start_date=..., end_date=...)
    dated = json.loads((P1A_LASSO_MODEL / "modelDesign.json").read_text(encoding="utf-8"))
    dated["restrictPlpDataSettings"]["studyStartDate"] = "20100101"
    dated["restrictPlpDataSettings"]["studyEndDate"] = "20191231"
    dated_path = tmp_path / "dated_design.json"
    dated_path.write_text(json.dumps(dated), encoding="utf-8")
    dated_analysis, dated_report = plp.import_analysis(dated_path, strict=True)
    assert dated_analysis.problem.start_date == "2010-01-01"
    assert dated_analysis.problem.end_date == "2019-12-31"
    assert any("2010-01-01" in t for t in dated_report.transferred)

    # Population-changing setting without equivalent (partial minTimeAtRisk) -> SpecError when
    # strict=True, dropped when False
    modified = json.loads((P1A_LASSO_MODEL / "modelDesign.json").read_text(encoding="utf-8"))
    modified["populationSettings"]["minTimeAtRisk"] = 100
    mod_path = tmp_path / "strict_design.json"
    mod_path.write_text(json.dumps(modified), encoding="utf-8")

    with pytest.raises(SpecError):
        plp.import_analysis(mod_path, strict=True)

    relaxed, relaxed_report = plp.import_analysis(mod_path, strict=False)
    assert any("minTimeAtRisk" in d for d in relaxed_report.dropped)
    assert relaxed.problem.incomplete_follow_up == "keep"

    # Prior outcome lookback: R's 30 excludes the first day -> 29 in prognos
    lookback_design = json.loads((P1A_LASSO_MODEL / "modelDesign.json").read_text(encoding="utf-8"))
    lookback_design["populationSettings"]["priorOutcomeLookback"] = 30
    lb_path = tmp_path / "lookback_design.json"
    lb_path.write_text(json.dumps(lookback_design), encoding="utf-8")
    lb_analysis, _ = plp.import_analysis(lb_path)
    assert lb_analysis.problem.prior_outcome_lookback == 29


# --- 9. export_model on Covariates.default() + GLM coefficients & recalibration note ----


@pytest.mark.slow
@pytest.mark.cyclops
def test_export_model_default_covariates_and_glm_round_trip(tmp_path: Path) -> None:
    cdm = pg.eunomia()
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    dev = pg.develop(
        problem,
        cdm,
        covariates=pg.Covariates.plp(),
        estimator=pg.LogisticRegression(variance=0.1),
        preprocessing=pg.preprocessing.plp(),
    )

    # Classic PLP covariates use Concepts(eras=False, ancestors=True); export_model must succeed
    # and document the occurrence -> era group note in BridgeReport.
    out_default = tmp_path / "exported_default"
    rep = plp.export_model(dev.model, out_default)
    assert rep.transferred
    assert any("era" in d.lower() for d in rep.dropped)
    if _has_r_plp():
        proc = subprocess.run(
            [
                "Rscript",
                "-e",
                f"m <- PatientLevelPrediction::loadPlpModel({str(out_default)!r}); "
                "stopifnot(inherits(m, 'plpModel'), !is.null(m$model))",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"R loadPlpModel failed: {proc.stderr}"

    # Export recalibrated ValidationResult -> dropped notes recalibration
    val_base = pg.validate(dev.model, cdm)
    recal = pg.recalibrate(val_base, method="intercept")
    val_recal = val_base._with_recalibration(recal)
    recal_db = tmp_path / "recal.sqlite"
    recal_rep = plp.export_results(val_recal, recal_db)
    assert any("recalibration" in d.lower() for d in recal_rep.dropped)
    conn = sqlite3.connect(str(recal_db))
    try:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        conn.close()

    # Export adjusted (recalibrated) model with FE-exact covariates -> adjustment folded into
    # intercept & reproduces predictions to < 1e-12 on fresh CDM extraction
    dev_exact = pg.develop(
        problem,
        cdm,
        covariates=Covariates(
            [
                Demographics(age="years", sex=True),
                Concepts(domain="condition", eras=True, ancestors=True, window=Window(-365, -1)),
            ]
        ),
        estimator=pg.LogisticRegression(variance=0.1),
        preprocessing=pg.preprocessing.plp(),
    )
    recal_exact = pg.recalibrate(pg.validate(dev_exact.model, cdm), method="intercept")
    out_recal = tmp_path / "exported_recal"
    plp.export_model(recal_exact.model, out_recal)
    reloaded_recal, _ = plp.import_model(out_recal)
    p_orig = pg.predict(recal_exact.model, cdm).to_arrow().column("risk").to_numpy()
    p_rel = pg.predict(reloaded_recal, cdm).to_arrow().column("risk").to_numpy()
    assert float(np.max(np.abs(p_orig - p_rel))) < 1e-12

    # Export Model.from_coefficients (logistic + identity) and verify round-trip parity
    data = pg.extract(problem, cdm, covariates=Covariates([Demographics(age="years", sex=True)]))
    for link, coefs, intercept in (
        ("logistic", {("demographics", "age"): 0.02, ("demographics", "sex:male"): 0.3}, -2.5),
        ("identity", {("demographics", "age"): 0.002, ("demographics", "sex:male"): 0.05}, 0.05),
    ):
        coef_model = pg.Model.from_coefficients(
            problem,
            Covariates([Demographics(age="years", sex=True)]),
            coefficients=coefs,
            intercept=intercept,
            link=link,
        )
        out_glm = tmp_path / f"glm_{link}"
        glm_rep = plp.export_model(coef_model, out_glm)
        assert glm_rep.transferred
        reloaded, _ = plp.import_model(out_glm)
        p1 = pg.predict(coef_model, data).to_arrow().column("risk").to_numpy()
        p2 = pg.predict(reloaded, data).to_arrow().column("risk").to_numpy()
        assert float(np.max(np.abs(p1 - p2))) < 1e-12


# --- 10. Review remediation regression tests -------------------------------------------


def test_sqlite_rejects_reserved_prefix_and_enforces_2d_demographic_privacy(tmp_path: Path) -> None:
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    # Build synthetic 100-row population where Test split has 20-29 Male=(3,1), 30-39 Male=(10,3),
    # 40-49 Male=(10,3), Female cells large enough individually, plus a 50-59 zero Female cell.
    # Grand remainders alone (rem_n=23, rem_e=7) exceed 5, so 2D marginal suppression is tested!
    rows_age: list[int] = []
    rows_sex: list[str] = []
    rows_out: list[int] = []
    specs = [
        # Test rows (put in test via custom Partition at indices 0..)
        (25, "male", 3, 1),
        (25, "female", 12, 6),
        (35, "male", 10, 3),
        (35, "female", 12, 6),
        (45, "male", 10, 3),
        (45, "female", 12, 6),
        (55, "male", 12, 6),
        # (55, "female") intentionally 0 rows -> must emit NULL identically when hidden != empty!
    ]
    test_count = sum(n for _, _, n, _ in specs)
    for age_v, sex_v, n_v, e_v in specs:
        for i in range(n_v):
            rows_age.append(age_v)
            rows_sex.append(sex_v)
            rows_out.append(1 if i < e_v else 0)
    # Add 80 train rows (fold_0 & fold_1) so train/cv metrics are well-populated
    train_count = 80
    for i in range(train_count):
        rows_age.append(25 if i % 2 == 0 else 45)
        rows_sex.append("male" if i % 3 else "female")
        rows_out.append(1 if i < 20 else 0)

    n_total = test_count + train_count
    pop = pa.table(
        {
            "row_id": pa.array(np.arange(n_total, dtype=np.int32)),
            "person_id": pa.array(np.arange(1, n_total + 1, dtype=np.int64)),
            "index_date": pa.array([date(2020, 1, 1)] * n_total, type=pa.date32()),
            "outcome": pa.array([bool(o) for o in rows_out], type=pa.bool_()),
            "days_to_outcome": pa.array([10 if o else None for o in rows_out], type=pa.int32()),
            "days_at_risk": pa.array([365] * n_total, type=pa.int32()),
            "follow_up_complete": pa.array([True] * n_total, type=pa.bool_()),
            "age": pa.array(rows_age, type=pa.int16()),
            "sex": pa.array(rows_sex, type=pa.string()),
            "days_of_prior_observation": pa.array([400] * n_total, type=pa.int32()),
            "race": pa.nulls(n_total, pa.string()),
            "ethnicity": pa.nulls(n_total, pa.string()),
        }
    )
    cov_ref = pa.table(
        {
            "covariate_id": pa.array([101], type=pa.int64()),
            "name": pa.array(["age in years"], type=pa.string()),
            "analysis": pa.array(["Demographics"], type=pa.string()),
            "concept_id": pa.array([AGE_YEARS_KEY], type=pa.int64()),
            "unit_concept_id": pa.nulls(1, pa.int64()),
            "value_concept_id": pa.nulls(1, pa.int64()),
            "window_start": pa.nulls(1, pa.int32()),
            "window_end": pa.nulls(1, pa.int32()),
            "is_binary": pa.array([False], type=pa.bool_()),
            "missing_means_zero": pa.array([False], type=pa.bool_()),
        }
    )
    cov_long = pa.table(
        {
            "row_id": pa.array(np.arange(n_total, dtype=np.int32)),
            "covariate_id": pa.array([101] * n_total, type=pa.int64()),
            "value": pa.array(rows_age, type=pa.float32()),
            "day_offset": pa.nulls(n_total, pa.int32()),
        }
    )
    data = pg.PredictionData.from_arrow(
        problem, population=pop, covariates=cov_long, covariate_reference=cov_ref
    )
    part_labels = ["test"] * test_count + [
        "fold_0" if i % 2 == 0 else "fold_1" for i in range(train_count)
    ]
    partition = pg.Partition._create(
        pa.table(
            {
                "row_id": pa.array(np.arange(n_total, dtype=np.int64)),
                "person_id": pa.array(np.arange(1, n_total + 1, dtype=np.int64)),
                "part": pa.array(part_labels, type=pa.string()),
            }
        )
    )
    from prognos._analysis.development import DevelopmentResult, _filled

    analysis = _filled(
        pg.Analysis(
            problem=problem,
            covariates=Covariates([Demographics()]),
            estimator=pg.XGBoost(n_trees=3, max_depth=2, learning_rate=0.1),
        )
    )
    assert analysis.estimator is not None and analysis.preprocessing is not None
    model = pg.fit(
        analysis.estimator,
        data,
        partition,
        preprocessing=analysis.preprocessing,
        seed=0,
    )
    predictions = {
        "train": pg.predict(model, data, rows=partition.train, label="train"),
        "test": pg.predict(model, data, rows=partition.test, label="test"),
    }
    evaluation = {k: pg.evaluate(v, bootstrap_samples=0) for k, v in predictions.items()}
    dev_res = DevelopmentResult._create(
        analysis=analysis,
        model=model,
        evaluation=evaluation,
        diagnostics=pg.diagnose(data, partition=partition),
        data=data,
        partition=partition,
        predictions=predictions,
        provenance=data.provenance,
    )

    for reserved in ("sqlite_", "sqlite", "SQLITE_tmp_"):
        with pytest.raises(SpecError, match="sqlite_"):
            plp.export_results(dev_res, tmp_path / f"{reserved}.sqlite", table_prefix=reserved)

    out_db = tmp_path / "demog_privacy.sqlite"
    plp.export_results(dev_res, out_db, min_cell_count=5)
    conn = sqlite3.connect(str(out_db))
    try:
        # 1. Only Test/Validation rows in demographic_summary — never Train or CV
        evals = {
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT evaluation FROM plp_demographic_summary"
            ).fetchall()
        }
        assert evals == {"Test"}

        # 2. Every cell in 4 ages x 2 sexes grid exists (zero cell matches suppressed cells)
        demo_rows = conn.execute(
            "SELECT age_group, gen_group, person_count_at_risk, person_count_with_outcome "
            "FROM plp_demographic_summary"
        ).fetchall()
        assert len(demo_rows) == 8
        by_cell = {(a, s): (n_c, e_c) for a, s, n_c, e_c in demo_rows}
        assert by_cell[("50-59", "FEMALE")] == (None, None)
        # Every row where MALE was small MUST also hide FEMALE (2D row marginal suppression)
        for age_band in ("20-29", "30-39", "40-49"):
            assert by_cell[(age_band, "MALE")] == (None, None)
            assert by_cell[(age_band, "FEMALE")] == (None, None)
    finally:
        conn.close()


def test_sqlite_links_validation_to_developed_model_design(tmp_path: Path) -> None:
    cdm = pg.eunomia()
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    dev = pg.develop(
        problem,
        cdm,
        covariates=Covariates([Demographics()]),
        estimator=pg.XGBoost(n_trees=5, max_depth=2, learning_rate=0.1),
    )
    val = pg.validate(dev.model, cdm)

    for label, items in (("fwd", [dev, val]), ("rev", [val, dev])):
        db_file = tmp_path / f"{label}.sqlite"
        plp.export_results(items, db_file)
        conn = sqlite3.connect(str(db_file))
        try:
            assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
            design_ids = conn.execute("SELECT model_design_id FROM plp_model_designs").fetchall()
            assert len(design_ids) == 1
            perf_designs = conn.execute(
                "SELECT model_development, model_design_id "
                "FROM plp_performances ORDER BY performance_id"
            ).fetchall()
            assert len(perf_designs) == 2
            assert {d_id for _, d_id in perf_designs} == {design_ids[0][0]}
        finally:
            conn.close()


def test_import_data_edge_cases_sparse_diagnose_save_and_load(tmp_path: Path) -> None:
    # Build minimal synthetic R export directory with sparse rowIds and 0 mapped analyses
    exp = tmp_path / "r_export"
    exp.mkdir()
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        first_entry_only=False,
        min_prior_observation=0,
        incomplete_follow_up="keep",
    )

    def _write_r_export(
        folder: Path,
        row_ids: list[int],
        cov_values: list[float],
        *,
        cov_aids: list[int] | None = None,
        an_domain: str = "Demographics",
    ) -> None:
        n = len(row_ids)
        pq.write_table(
            pa.table(
                {
                    "rowId": pa.array(row_ids, type=pa.int64()),
                    "subjectId": pa.array(list(range(100, 100 + n)), type=pa.int64()),
                    "cohortStartDate": pa.array([date(2020, 1, 1)] * n, type=pa.date32()),
                    "daysFromObsStart": pa.array([400] * n, type=pa.int64()),
                    "daysToCohortEnd": pa.array([10] * n, type=pa.int64()),
                    "daysToObsEnd": pa.array([400] * n, type=pa.int64()),
                    "ageYear": pa.array([40 + i for i in range(n)], type=pa.int64()),
                    "gender": pa.array(
                        [8507 if i % 2 == 0 else 8532 for i in range(n)], type=pa.int64()
                    ),
                }
            ),
            folder / "plpdata_cohorts.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "rowId": pa.array([row_ids[0]], type=pa.int64()),
                    "outcomeId": pa.array([3], type=pa.int64()),
                    "daysToEvent": pa.array([30], type=pa.int64()),
                }
            ),
            folder / "plpdata_outcomes.parquet",
        )
        used_aids = cov_aids or [999]
        pq.write_table(
            pa.table(
                {
                    "rowId": pa.array(row_ids, type=pa.int64()),
                    "covariateId": pa.array([1000 + used_aids[0]] * n, type=pa.int64()),
                    "covariateValue": pa.array(cov_values, type=pa.float64()),
                }
            ),
            folder / "covariates.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "covariateId": pa.array([1000 + used_aids[0]], type=pa.int64()),
                    "covariateName": pa.array(
                        ["unmapped" if used_aids[0] == 999 else "age"], type=pa.string()
                    ),
                    "analysisId": pa.array([used_aids[0]], type=pa.int64()),
                    "conceptId": pa.array([0], type=pa.int64()),
                }
            ),
            folder / "covariate_ref.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "analysisId": pa.array([used_aids[0]], type=pa.int64()),
                    "analysisName": pa.array(["custom"], type=pa.string()),
                    "domainId": pa.array([an_domain], type=pa.string()),
                    "startDay": pa.array([-365], type=pa.int64()),
                    "endDay": pa.array([-1], type=pa.int64()),
                    "isBinary": pa.array(["Y"], type=pa.string()),
                    "missingMeansZero": pa.array(["Y"], type=pa.string()),
                }
            ),
            folder / "analysis_ref.parquet",
        )

    # 1. Zero mapped analyses with non-empty covariates.parquet must NOT crash with IndexError
    _write_r_export(exp, [10, 20, 30, 40], [1.0, 1.0, 1.0, 1.0], cov_aids=[999])
    d_unmapped, rep_unmapped = plp.import_data(exp, problem)
    assert d_unmapped.covariate_data.shape == (4, 0)
    assert any("unmapped" in d.lower() for d in rep_unmapped.dropped)

    # 2. Out-of-range int32 rowId rejected
    bad_id_dir = tmp_path / "bad_rowid"
    bad_id_dir.mkdir()
    _write_r_export(bad_id_dir, [10, 2**32 + 10], [1.0, 1.0], cov_aids=[2])
    with pytest.raises(DataError, match="32-bit"):
        plp.import_data(bad_id_dir, problem)

    # 3. Non-finite covariateValue rejected
    bad_val_dir = tmp_path / "bad_val"
    bad_val_dir.mkdir()
    _write_r_export(bad_val_dir, [10, 20], [1.0, float("nan")], cov_aids=[2])
    with pytest.raises(DataError, match="NaN or Inf"):
        plp.import_data(bad_val_dir, problem)

    # 4. Sparse rowIds work with diagnose(), PredictionData.save(), and PredictionData.load()
    sparse_dir = tmp_path / "sparse_ok"
    sparse_dir.mkdir()
    sparse_ids = [10, 20, 30, 40, 50, 60]
    _write_r_export(sparse_dir, sparse_ids, [40.0, 41.0, 42.0, 43.0, 44.0, 45.0], cov_aids=[2])
    part_path = tmp_path / "sparse_split.parquet"
    pq.write_table(
        pa.table(
            {
                "rowId": pa.array(sparse_ids, type=pa.int64()),
                "index": pa.array([1, 2, 1, 2, -1, -1], type=pa.int64()),
            }
        ),
        part_path,
    )
    (tmp_path / "plpdata_cohorts.parquet").write_bytes(
        (sparse_dir / "plpdata_cohorts.parquet").read_bytes()
    )

    sparse_data, _ = plp.import_data(sparse_dir, problem)
    sparse_part = plp.import_partition(part_path)
    diag = pg.diagnose(sparse_data, partition=sparse_part, preprocessing=[Normalize()])
    assert diag.checks
    saved_dir = tmp_path / "saved_sparse"
    sparse_data.save(saved_dir)
    loaded_data = pg.PredictionData.load(saved_dir)
    assert loaded_data.population.num_rows == 6
    assert loaded_data.covariate_summary().equals(sparse_data.covariate_summary())
    assert pg.diagnose(loaded_data, partition=sparse_part).checks

    # 5. import_data also maps PLP cohort covariates from analysis_ref (domainId='cohort covariate')
    cohort_cov_dir = tmp_path / "cohort_cov_export"
    cohort_cov_dir.mkdir()
    _write_r_export(
        cohort_cov_dir, sparse_ids, [1.0] * 6, cov_aids=[456], an_domain="cohort covariate"
    )
    pq.write_table(
        pa.table(
            {
                "rowId": pa.array(sparse_ids, type=pa.int64()),
                "covariateId": pa.array([401456] * 6, type=pa.int64()),
                "covariateValue": pa.array([1.0] * 6, type=pa.float64()),
            }
        ),
        cohort_cov_dir / "covariates.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "covariateId": pa.array([401456], type=pa.int64()),
                "covariateName": pa.array(["Prior GI Bleed"], type=pa.string()),
                "analysisId": pa.array([456], type=pa.int64()),
                "conceptId": pa.array([-1], type=pa.int64()),
            }
        ),
        cohort_cov_dir / "covariate_ref.parquet",
    )
    d_cohort_cov, _ = plp.import_data(cohort_cov_dir, problem)
    assert d_cohort_cov.covariate_data.shape == (6, 1)
    assert any(
        isinstance(a, CohortPresence) and a.cohorts[0].id == 4
        for a in d_cohort_cov.covariates.analyses
    )


def test_security_hardening_and_prior_lookback_and_cohort_covs(tmp_path: Path) -> None:
    # 1. Copy P1A_LASSO_MODEL and mutate/verify security & numeric guards
    mod_dir = tmp_path / "mod_copy"
    shutil.copytree(P1A_LASSO_MODEL, mod_dir)

    # Overflow / NaN in covariateImportance.csv handled without uncaught OverflowError/ValueError
    (mod_dir / "covariateImportance.csv").write_text(
        "covariateId,covariateName,analysisId,conceptId,covariateValue\n"
        "1e309,overflow,2,0,0.1\n"
        "8507001,male,NaN,NaN,0.2\n",
        encoding="utf-8",
    )
    m_imp, _ = plp.import_model(mod_dir)
    assert m_imp is not None

    # featureEngineeringSettings with 'funct' rejected
    md_path = mod_dir / "modelDesign.json"
    md = json.loads(md_path.read_text(encoding="utf-8"))
    md_bad_funct = json.loads(json.dumps(md))
    md_bad_funct["featureEngineeringSettings"] = [{"funct": "eval", "settings": {}}]
    md_path.write_text(json.dumps(md_bad_funct), encoding="utf-8")
    with pytest.raises(DataError, match="featureEngineeringSettings"):
        plp.import_model(mod_dir)

    # NaN in modelDesign.json rejected strictly
    md_path.write_text('{"targetId": NaN}', encoding="utf-8")
    with pytest.raises(DataError, match=r"Could not read modelDesign\.json"):
        plp.import_model(mod_dir)

    # Symlinks rejected across all import entrypoints
    design_real = tmp_path / "real_design.json"
    design_real.write_text(json.dumps(md), encoding="utf-8")
    sym_design = tmp_path / "sym_design.json"
    sym_design.symlink_to(design_real)
    with pytest.raises(DataError, match="symlink"):
        plp.import_analysis(sym_design)

    sym_dir = tmp_path / "sym_model"
    sym_dir.symlink_to(P1A_LASSO_MODEL)
    with pytest.raises(DataError, match="symlink"):
        plp.import_model(sym_dir)

    # Symlinked data directory & partition file rejected
    with pytest.raises(DataError, match="symlink"):
        plp.import_data(
            sym_dir,
            pg.Problem(
                target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
            ),
        )
    sym_part = tmp_path / "sym_part.parquet"
    sym_part.symlink_to(FIXTURES / "lasso_split.parquet")
    with pytest.raises(DataError, match="symlink"):
        plp.import_partition(sym_part)

    # 2. Duplicate GLM covariateIds sum cleanly; duplicate Cyclops covariateIds fail
    glm_dir = tmp_path / "glm_dup"
    shutil.copytree(P1A_LASSO_MODEL, glm_dir)
    (glm_dir / "attributes.json").write_text(
        json.dumps({"saveType": "RtoJson", "predictionFunction": "predictGlm"}), encoding="utf-8"
    )
    (glm_dir / "model.json").write_text(
        json.dumps(
            {
                "intercept": -2.0,
                "mapping": "logistic",
                "coefficients": {"covariateId": [8507001, 8507001], "coefficient": [0.1, 0.2]},
            }
        ),
        encoding="utf-8",
    )
    glm_model, _ = plp.import_model(glm_dir)
    imp_fn = glm_model.fitted_estimator.importance()
    assert imp_fn is not None
    betas = list(imp_fn.values())
    assert pytest.approx(0.3, abs=1e-6) == sum(betas)

    dup_cyc_dir = tmp_path / "cyc_dup"
    shutil.copytree(P1A_LASSO_MODEL, dup_cyc_dir)
    cyc_m = json.loads((dup_cyc_dir / "model.json").read_text(encoding="utf-8"))
    cyc_m["coefficients"] = {
        "covariateIds": ["(Intercept)", "8507001", "8507001"],
        "betas": [-1.0, 0.1, 0.2],
    }
    (dup_cyc_dir / "model.json").write_text(json.dumps(cyc_m), encoding="utf-8")
    with pytest.raises(DataError, match="Duplicate Cyclops covariateId"):
        plp.import_model(dup_cyc_dir)

    # 3. priorOutcomeLookback=0 boundary behavior
    lb0_tar1 = json.loads(json.dumps(md))
    lb0_tar1["populationSettings"]["riskWindowStart"] = 1
    lb0_tar1["populationSettings"]["priorOutcomeLookback"] = 0
    lb0_tar1_path = tmp_path / "lb0_tar1.json"
    lb0_tar1_path.write_text(json.dumps(lb0_tar1), encoding="utf-8")
    a_tar1, _ = plp.import_analysis(lb0_tar1_path)
    assert a_tar1.problem.prior_outcome == "keep"
    assert a_tar1.problem.prior_outcome_lookback is None

    lb0_tar7 = json.loads(json.dumps(md))
    lb0_tar7["populationSettings"]["riskWindowStart"] = 7
    lb0_tar7["populationSettings"]["minTimeAtRisk"] = 358
    lb0_tar7["populationSettings"]["priorOutcomeLookback"] = 0
    lb0_tar7_path = tmp_path / "lb0_tar7.json"
    lb0_tar7_path.write_text(json.dumps(lb0_tar7), encoding="utf-8")
    a_tar7, rep_tar7 = plp.import_analysis(lb0_tar7_path)
    assert a_tar7.problem.prior_outcome == "exclude"
    assert a_tar7.problem.prior_outcome_lookback == 0
    assert any("priorOutcomeLookback=0" in d for d in rep_tar7.dropped)

    # 4. PLP createCohortCovariateSettings (cohortIds, endDays, stride=1e5)
    plp_cohort_setting = {
        "covariateName": "GI Bleed Cohort",
        "covariateId": 401456,
        "cohortIds": 4,
        "startDay": -365,
        "endDays": -1,
        "count": False,
        "ageInteraction": False,
        "lnAgeInteraction": False,
        "analysisId": 456,
        "reportedAnalysisId": 456,
        "attr_fun": "PatientLevelPrediction::getCohortCovariateData",
    }
    fe_map = fe_settings_to_prognos([plp_cohort_setting], allow_index_day=False)
    decoded = map_fe_covariate_id(
        401456, fe_map, analysis_id=456, concept_id=-1, covariate_name="GI"
    )
    assert decoded is not None and decoded.concept_id == 4

    plp_count_setting = dict(plp_cohort_setting, count=True)
    fe_count = fe_settings_to_prognos([plp_count_setting])
    assert not fe_count.covariates.analyses and fe_count.dropped


def test_export_model_collision_guards_and_unit_warnings(tmp_path: Path) -> None:
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    # 1. Concepts(eras=False, anc=True) + Concepts(eras=True, anc=True) collapse on FE 210
    dup_covs = Covariates(
        [
            Concepts(domain="condition", eras=False, ancestors=True, window=Window(-365, -1)),
            Concepts(domain="condition", eras=True, ancestors=True, window=Window(-365, -1)),
        ]
    )
    with pytest.raises(DataError, match="analysisId"):
        prognos_to_fe_settings(dup_covs)

    # 2. MeasurementValues with unit_concept_id=8840 and unit_concept_id=840 collide mod 1000
    meas_spec = MeasurementValues(window=Window(-365, -1), aggregate="last")
    m_covs = Covariates([meas_spec])
    aid_str = analysis_identity(meas_spec)
    cid_8840 = covariate_id((aid_str, 3000963, 8840, None, -365, -1))
    cid_840 = covariate_id((aid_str, 3000963, 840, None, -365, -1))
    ref = pa.table(
        {
            "covariate_id": pa.array(sorted([cid_8840, cid_840]), type=pa.int64()),
            "name": pa.array(
                ["meas 840", "meas 8840"] if cid_840 < cid_8840 else ["meas 8840", "meas 840"],
                type=pa.string(),
            ),
            "analysis": pa.array([aid_str, aid_str], type=pa.string()),
            "concept_id": pa.array([3000963, 3000963], type=pa.int64()),
            "unit_concept_id": pa.array(
                [840, 8840] if cid_840 < cid_8840 else [8840, 840], type=pa.int64()
            ),
            "value_concept_id": pa.nulls(2, pa.int64()),
            "window_start": pa.array([-365, -365], type=pa.int32()),
            "window_end": pa.array([-1, -1], type=pa.int32()),
            "is_binary": pa.array([False, False], type=pa.bool_()),
            "missing_means_zero": pa.array([False, False], type=pa.bool_()),
        }
    )
    glm_base = pg.Model.from_coefficients(
        problem,
        Covariates([Demographics()]),
        coefficients={("demographics", "sex:male"): 0.1},
        intercept=-1.0,
    )
    # Build direct GLM model with colliding 8840 and 840 units -> export_model rejects collision!
    colliding_model = pg.Model._create(
        problem=problem,
        covariates=m_covs,
        estimator=glm_base.estimator,
        preprocessing=(),
        fitted_steps=(),
        fitted_estimator=glm_base.fitted_estimator,
        input_reference=ref,
        horizons=glm_base.horizons,
        tuning=None,
        cv_predictions=None,
        development=glm_base.development,
        provenance=glm_base.provenance,
    )
    with pytest.raises(DataError, match="collide"):
        plp.export_model(colliding_model, tmp_path / "collide_units")

    # 3. Single unit_concept_id=8840 succeeds with warning note in BridgeReport.dropped
    ref_single = ref.filter(pa.array([cid_8840 < cid_840, cid_8840 > cid_840]))
    single_model = pg.Model._create(
        problem=problem,
        covariates=m_covs,
        estimator=colliding_model.estimator,
        preprocessing=(),
        fitted_steps=(),
        fitted_estimator=colliding_model.fitted_estimator,
        input_reference=ref_single,
        horizons=colliding_model.horizons,
        tuning=None,
        cv_predictions=None,
        development=colliding_model.development,
        provenance=colliding_model.provenance,
    )
    rep_single = plp.export_model(single_model, tmp_path / "warn_unit_8840")
    assert any("1000" in d for d in rep_single.dropped)
