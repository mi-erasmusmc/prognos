"""Tests for MEDS-Tab covariates, count/lab extraction, LogTransform, and scaled GBDT CSR."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pytest
from scipy.sparse import csr_array

import prognos as pg
from prognos._backends import boosting as boosting_mod
from prognos._backends import lightgbm as lightgbm_mod
from prognos._codec import from_json, to_json
from prognos._data import PredictionData
from prognos._db.covariates import (
    analysis_identity,
    concepts_multi_window_sql,
    concepts_sql,
    measurement_values_multi_sql,
    measurement_values_sql,
    reference_schema,
)
from prognos._errors import DataError, SpecError
from prognos.bridge._fe_map import prognos_to_fe_settings
from prognos.covariates import Concepts, Covariates, MeasurementValues, Window
from prognos.extend import ExtractionContext, Features, TrainingData
from prognos.preprocessing import Impute, LogTransform, Normalize, RemoveRareCovariates

SITE = pg.DataSource(
    name="synthetic",
    cdm_source_name="Synthetic",
    cdm_version="v5.4",
    vocabulary_version=None,
    source_release_date=None,
    dialect="duckdb",
)


def _mini_omop_db(tmp_path: Path) -> pg.CdmDatabase:
    """Create a tiny DuckDB OMOP CDM covering counts, ancestors (with self-edges), labs & obs."""
    db_path = tmp_path / "mini_medstab.duckdb"
    conn = duckdb.connect(str(db_path))
    conn.execute("""
        CREATE TABLE cdm_source (
            cdm_source_name VARCHAR,
            cdm_source_abbreviation VARCHAR,
            cdm_version VARCHAR,
            vocabulary_version VARCHAR,
            source_release_date DATE
        );
        INSERT INTO cdm_source VALUES ('MiniSite', 'MS', 'v5.4', 'v5.0', DATE '2025-01-01');

        CREATE TABLE person (
            person_id BIGINT,
            gender_concept_id BIGINT,
            year_of_birth INT,
            month_of_birth INT,
            day_of_birth INT,
            race_concept_id BIGINT,
            ethnicity_concept_id BIGINT
        );
        INSERT INTO person VALUES
            (1, 8507, 1970, 1, 1, 0, 0),
            (2, 8532, 1985, 6, 15, 0, 0),
            (3, 8507, 1960, 3, 20, 0, 0);

        CREATE TABLE observation_period (
            observation_period_id BIGINT,
            person_id BIGINT,
            observation_period_start_date DATE,
            observation_period_end_date DATE,
            period_type_concept_id BIGINT
        );
        INSERT INTO observation_period VALUES
            (1, 1, DATE '2015-01-01', DATE '2025-01-01', 0),
            (2, 2, DATE '2015-01-01', DATE '2025-01-01', 0),
            (3, 3, DATE '2015-01-01', DATE '2025-01-01', 0);

        CREATE TABLE cohort (
            cohort_definition_id BIGINT,
            subject_id BIGINT,
            cohort_start_date DATE,
            cohort_end_date DATE
        );
        INSERT INTO cohort VALUES
            (1, 1, DATE '2020-06-01', DATE '2022-06-01'),
            (1, 2, DATE '2020-06-01', DATE '2022-06-01'),
            (1, 3, DATE '2020-06-01', DATE '2022-06-01'),
            (2, 1, DATE '2020-09-01', DATE '2020-09-02');

        CREATE TABLE concept (
            concept_id BIGINT,
            concept_name VARCHAR,
            domain_id VARCHAR,
            vocabulary_id VARCHAR,
            concept_class_id VARCHAR,
            standard_concept VARCHAR,
            concept_code VARCHAR,
            invalid_reason VARCHAR
        );
        INSERT INTO concept VALUES
            (441840, 'Clinical finding', 'Condition', 'SNOMED', 'Clinical Finding',
             'S', 'CF', NULL),
            (10, 'Child A', 'Condition', 'SNOMED', 'Clinical Finding', 'S', 'C10', NULL),
            (11, 'Child B', 'Condition', 'SNOMED', 'Clinical Finding', 'S', 'C11', NULL),
            (100, 'Parent AB', 'Condition', 'SNOMED', 'Clinical Finding', 'S', 'C100', NULL),
            (200, 'Glucose', 'Measurement', 'LOINC', 'Lab Test', 'S', 'M200', NULL),
            (300, 'BMI', 'Observation', 'LOINC', 'Clinical Observation', 'S', 'O300', NULL),
            (8840, 'mg/dL', 'Unit', 'UCUM', 'Unit', 'S', 'mg/dL', NULL),
            (9531, 'kg/m2', 'Unit', 'UCUM', 'Unit', 'S', 'kg/m2', NULL);

        -- Include self-edges (10,10), (11,11), (100,100), root 441840 -> 100 at level 3,
        -- and descendant->ancestor edges (100, 10), (100, 11).
        CREATE TABLE concept_ancestor (
            ancestor_concept_id BIGINT,
            descendant_concept_id BIGINT,
            min_levels_of_separation INT,
            max_levels_of_separation INT
        );
        INSERT INTO concept_ancestor VALUES
            (441840, 100, 3, 3),
            (441840, 10, 4, 4),
            (441840, 11, 4, 4),
            (10, 10, 0, 0),
            (11, 11, 0, 0),
            (100, 100, 0, 0),
            (100, 10, 1, 1),
            (100, 11, 1, 1);

        CREATE TABLE condition_era (
            condition_era_id BIGINT,
            person_id BIGINT,
            condition_concept_id BIGINT,
            condition_era_start_date DATE,
            condition_era_end_date DATE
        );
        -- Person 1: era ongoing past index date (2020-06-01) -> capped at window.end!
        -- Person 2: era ended 2020-05-10 (22 days before index date).
        INSERT INTO condition_era VALUES
            (1, 1, 10, DATE '2020-05-01', DATE '2020-07-01'),
            (2, 2, 10, DATE '2020-04-01', DATE '2020-05-10');

        CREATE TABLE condition_occurrence (
            condition_occurrence_id BIGINT,
            person_id BIGINT,
            condition_concept_id BIGINT,
            condition_start_date DATE,
            condition_end_date DATE,
            condition_type_concept_id BIGINT
        );
        -- Index date is 2020-06-01.
        -- Person 1: concept 10 x2 in [-30, -1], concept 11 x1 in [-30, -1],
        --           concept 100 x1 in [-30, -1] (direct record of ancestor!),
        --           concept 10 x1 in [-100, -1] (only in 365d window, not 30d).
        -- Person 2: concept 10 x1 in [-10, -1], concept 10 x1 on index day 0 (excluded if end=-1).
        INSERT INTO condition_occurrence VALUES
            (1, 1, 10, DATE '2020-05-20', NULL, 0),
            (2, 1, 10, DATE '2020-05-25', NULL, 0),
            (3, 1, 11, DATE '2020-05-28', NULL, 0),
            (4, 1, 100, DATE '2020-05-15', NULL, 0),
            (5, 1, 10, DATE '2020-02-01', NULL, 0),
            (6, 2, 10, DATE '2020-05-22', NULL, 0),
            (7, 2, 10, DATE '2020-06-01', NULL, 0);

        CREATE TABLE measurement (
            measurement_id BIGINT,
            person_id BIGINT,
            measurement_concept_id BIGINT,
            measurement_date DATE,
            value_as_number DOUBLE,
            value_as_concept_id BIGINT,
            unit_concept_id BIGINT,
            range_low DOUBLE,
            range_high DOUBLE
        );
        -- Person 1: Glucose(200, unit=8840):
        --   2020-05-10: 100.0
        --   2020-05-20: 120.0 (same-date tie with 140.0 -> lower value wins)
        --   2020-05-20: 140.0
        --   2020-01-10: 80.0 (only in 365d window, not 30d)
        -- Person 2: Glucose(200, unit=8840):
        --   2020-05-15: 90.0 (single observation -> std must be omitted!)
        -- Person 3: Glucose(200, unit=8840):
        --   2020-05-10: 110.0, 2020-05-12: 110.0 (two identical -> std == 0.0!)
        INSERT INTO measurement VALUES
            (1, 1, 200, DATE '2020-05-10', 100.0, NULL, 8840, 70.0, 110.0),
            (2, 1, 200, DATE '2020-05-20', 120.0, NULL, 8840, 70.0, 110.0),
            (3, 1, 200, DATE '2020-05-20', 140.0, NULL, 8840, 70.0, 110.0),
            (4, 1, 200, DATE '2020-01-10', 80.0,  NULL, 8840, 70.0, 110.0),
            (5, 2, 200, DATE '2020-05-15', 90.0,  NULL, 8840, 70.0, 110.0),
            (6, 3, 200, DATE '2020-05-10', 110.0, NULL, 8840, 70.0, 110.0),
            (7, 3, 200, DATE '2020-05-12', 110.0, NULL, 8840, 70.0, 110.0),
            -- Same-date-only pair for Person 2 on concept 201 (no unit):
            (8, 2, 201, DATE '2020-05-15', 90.0,  NULL, NULL, NULL, NULL),
            (9, 2, 201, DATE '2020-05-15', 130.0, NULL, NULL, NULL, NULL);

        CREATE TABLE observation (
            observation_id BIGINT,
            person_id BIGINT,
            observation_concept_id BIGINT,
            observation_date DATE,
            value_as_number DOUBLE,
            value_as_concept_id BIGINT,
            unit_concept_id BIGINT
        );
        INSERT INTO observation VALUES
            (1, 1, 300, DATE '2020-05-05', 25.0, NULL, 9531),
            (2, 1, 300, DATE '2020-05-25', 27.0, NULL, 9531),
            (3, 1, 300, DATE '2020-01-05', 23.0, NULL, 9531),
            (4, 2, 300, DATE '2020-05-18', 22.0, NULL, 9531);
    """)
    conn.close()
    return pg.connect(db_path, cdm_schema="main", cohort_schema="main", name="mini")


def test_concepts_count_single_multi_and_ancestor_rust_sql_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concepts(value='count') matches exact counts and Rust vs SQL ancestor rollup."""
    cdm = _mini_omop_db(tmp_path)
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(2),
        time_at_risk=pg.TimeAtRisk(1, 365),
        min_prior_observation=365,
    )
    try:
        # 1. Backward compatibility: Concepts() and Concepts(value="presence") share ids.
        cov_default = Covariates(analyses=[Concepts("condition", window=Window(-30, -1))])
        cov_explicit = Covariates(
            analyses=[Concepts("condition", window=Window(-30, -1), value="presence")]
        )
        d_def = pg.extract(problem, cdm, covariates=cov_default)
        d_exp = pg.extract(problem, cdm, covariates=cov_explicit)
        assert (
            d_def.covariate_data.reference.to_pylist() == d_exp.covariate_data.reference.to_pylist()
        )

        # 2. Multi-window count without ancestors: exact counts and metadata.
        cov_counts = Covariates(
            analyses=[
                Concepts("condition", window=Window(-30, -1), value="count"),
                Concepts("condition", window=Window(-365, -1), value="count"),
            ]
        )
        d_counts = pg.extract(problem, cdm, covariates=cov_counts)
        ref_rows = {
            (int(r["concept_id"]), int(r["window_start"])): r
            for r in d_counts.covariate_data.reference.to_pylist()
        }
        assert all(not r["is_binary"] and r["missing_means_zero"] for r in ref_rows.values())

        def _as_map(data: PredictionData) -> dict[tuple[int, int, int], float]:
            p = {int(r["row_id"]): int(r["person_id"]) for r in data.population.to_pylist()}
            cm = {
                int(r["covariate_id"]): (int(r["concept_id"]), int(r["window_start"]))
                for r in data.covariate_data.reference.to_pylist()
            }
            out: dict[tuple[int, int, int], float] = {}
            for r in data.covariate_data.to_arrow().to_pylist():
                out[(p[int(r["row_id"])], *cm[int(r["covariate_id"])])] = float(r["value"])
            return out

        vals = _as_map(d_counts)
        assert vals[(1, 10, -30)] == pytest.approx(2.0)
        assert vals[(1, 10, -365)] == pytest.approx(3.0)
        assert vals[(1, 11, -30)] == pytest.approx(1.0)
        assert vals[(1, 100, -30)] == pytest.approx(1.0)
        # Person 2: index-day record excluded because end=-1 -> count is 1, not 2.
        assert vals[(2, 10, -30)] == pytest.approx(1.0)
        assert vals[(2, 10, -365)] == pytest.approx(1.0)

        # 3. Ancestor additive count rollup: Rust vs SQL parity & no self-edge double-count.
        cov_anc = Covariates(
            analyses=[
                Concepts("condition", window=Window(-30, -1), ancestors=True, value="count"),
                Concepts("condition", window=Window(-365, -1), ancestors=True, value="count"),
            ]
        )
        d_rust = pg.extract(problem, cdm, covariates=cov_anc)
        monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
        d_sql = pg.extract(problem, cdm, covariates=cov_anc)
        monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)

        m_rust = _as_map(d_rust)
        m_sql = _as_map(d_sql)
        assert m_rust == m_sql
        # Person 1 in 30d: direct 100 (1) + child 10 (2) + child 11 (1) = 4 (NOT 5 from self-edge!)
        assert m_rust[(1, 100, -30)] == pytest.approx(4.0)
        # Person 1 in 365d: direct 100 (1) + child 10 (3) + child 11 (1) = 5
        assert m_rust[(1, 100, -365)] == pytest.approx(5.0)
        assert m_rust[(1, 10, -30)] == pytest.approx(2.0)
        assert m_rust[(1, 11, -30)] == pytest.approx(1.0)
        # Person 2 has only child 10 (1) -> ancestor 100 gets 1!
        assert m_rust[(2, 100, -30)] == pytest.approx(1.0)
    finally:
        cdm.close()


def test_measurement_and_observation_all_aggregates_fused_vs_standalone(tmp_path: Path) -> None:
    """Fused DuckDB MeasurementValues matches standalone SQL across all 8 aggregates & domains."""
    cdm = _mini_omop_db(tmp_path)
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(2),
        time_at_risk=pg.TimeAtRisk(1, 365),
        min_prior_observation=365,
    )
    aggs = (
        "last",
        "first",
        "min",
        "max",
        "mean",
        "count",
        "sum",
        "std",
        "delta",
        "trend",
        "range",
        "slope",
    )
    try:
        analyses: list[Any] = []
        for dom in ("measurement", "observation"):
            for ws in (-30, -365):
                for agg in aggs:
                    analyses.append(
                        MeasurementValues(window=Window(ws, -1), aggregate=agg, domain=dom)
                    )
        fused = pg.extract(problem, cdm, covariates=Covariates(analyses=analyses))

        def _val_map(data: PredictionData) -> dict[tuple[int, int], float]:
            p = {int(r["row_id"]): int(r["person_id"]) for r in data.population.to_pylist()}
            return {
                (p[int(r["row_id"])], int(r["covariate_id"])): float(r["value"])
                for r in data.covariate_data.to_arrow().to_pylist()
            }

        fused_vals = _val_map(fused)
        fused_refs = {int(r["covariate_id"]): r for r in fused.covariate_data.reference.to_pylist()}
        for spec in analyses:
            single = pg.extract(problem, cdm, covariates=Covariates(analyses=[spec]))
            single_vals = _val_map(single)
            for key, val in single_vals.items():
                assert key in fused_vals, f"Missing {key} for {spec}"
                assert fused_vals[key] == pytest.approx(val, rel=1e-6, abs=1e-6), (
                    f"Mismatch for {spec}"
                )
            for row in single.covariate_data.reference.to_pylist():
                cid = int(row["covariate_id"])
                assert fused_refs[cid]["missing_means_zero"] == (spec.aggregate == "count")
                assert fused_refs[cid]["name"] == row["name"]

        # Verify std ground truth on Glucose (concept 200) in [-30, -1]:
        # Person 1: [100, 120, 140] -> std 20.0; Person 2: n=1 omitted; Person 3: [110, 110] -> 0.0
        std_cids = [
            int(r["covariate_id"])
            for r in fused_refs.values()
            if r["concept_id"] == 200 and r["window_start"] == -30 and "std" in str(r["analysis"])
        ]
        assert len(std_cids) == 1
        std_cid = std_cids[0]
        assert fused_vals[(1, std_cid)] == pytest.approx(20.0, abs=1e-5)
        assert (2, std_cid) not in fused_vals
        assert fused_vals[(3, std_cid)] == pytest.approx(0.0, abs=1e-6)

        # Observation BMI (concept 300) in [-30, -1]: Person 1 [25.0, 27.0] -> last=27, first=25
        obs_last = [
            int(r["covariate_id"])
            for r in fused_refs.values()
            if r["concept_id"] == 300 and r["window_start"] == -30 and "last" in str(r["analysis"])
        ]
        obs_first = [
            int(r["covariate_id"])
            for r in fused_refs.values()
            if r["concept_id"] == 300 and r["window_start"] == -30 and "first" in str(r["analysis"])
        ]
        assert len(obs_last) == 1 and len(obs_first) == 1
        assert fused_vals[(1, obs_last[0])] == pytest.approx(27.0)
        assert fused_vals[(1, obs_first[0])] == pytest.approx(25.0)
        assert fused_vals[(2, obs_last[0])] == pytest.approx(22.0)

        # Non-DuckDB dialect uses STDDEV_SAMP on observation table.
        sql_pg = measurement_values_sql(
            MeasurementValues(window=Window(-30, -1), aggregate="std", domain="observation"),
            ExtractionContext(
                dialect="postgresql",
                cdm_schema="cdm",
                cohort_table="pop",
                generated_cohorts="cohort.cohort",
            ),
        )
        assert "STDDEV_SAMP" in sql_pg and '"cdm"."observation"' in sql_pg
        sql_mssql = measurement_values_sql(
            MeasurementValues(window=Window(-30, -1), aggregate="std", domain="observation"),
            ExtractionContext(
                dialect="sqlserver",
                cdm_schema="cdm",
                cohort_table="pop",
                generated_cohorts="cohort.cohort",
            ),
        )
        assert "STDEV(" in sql_mssql and "[cdm].[observation]" in sql_mssql
    finally:
        cdm.close()


def test_meds_tab_preset_codec_select_and_plp_guard(tmp_path: Path) -> None:
    """Covariates.meds_tab round-trips JSON, enforces select_covariates, and guards R PLP export."""
    cov = Covariates.meds_tab()
    assert from_json(to_json(cov, kind="covariates"), Covariates, kind="covariates") == cov
    assert any(isinstance(a, Concepts) and a.value == "count" for a in cov.analyses)
    assert any(isinstance(a, MeasurementValues) and a.domain == "observation" for a in cov.analyses)
    assert all(
        a.window.end == -1 for a in cov.analyses if isinstance(a, (Concepts, MeasurementValues))
    )

    # R PLP bridge rejects Concepts(value='count') and MeasurementValues(domain='observation').
    with pytest.raises(DataError, match="count"):
        prognos_to_fe_settings(
            Covariates(analyses=[Concepts("condition", window=Window(-30, -1), value="count")])
        )
    with pytest.raises(DataError, match="observation"):
        prognos_to_fe_settings(
            Covariates(analyses=[MeasurementValues(window=Window(-30, -1), domain="observation")])
        )

    # select_covariates must not confuse Concepts(value='presence') with Concepts(value='count').
    cdm = _mini_omop_db(tmp_path)
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(2),
        time_at_risk=pg.TimeAtRisk(1, 365),
        min_prior_observation=365,
    )
    try:
        extracted = pg.extract(
            problem,
            cdm,
            covariates=Covariates(
                analyses=[
                    Concepts("condition", window=Window(-30, -1), value="presence"),
                    Concepts("condition", window=Window(-30, -1), value="count"),
                ]
            ),
        )
        only_counts = extracted.select_covariates(
            Covariates(analyses=[Concepts("condition", window=Window(-30, -1), value="count")])
        )
        assert only_counts.covariate_data.reference.num_rows > 0
        assert all(not r["is_binary"] for r in only_counts.covariate_data.reference.to_pylist())
        with pytest.raises(SpecError):
            only_counts.select_covariates(
                Covariates(
                    analyses=[Concepts("condition", window=Window(-30, -1), value="presence")]
                )
            )
    finally:
        cdm.close()


def test_log_transform_native_vs_numpy_and_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LogTransform preserves sparsity & missingness, matches Rust/NumPy, and survives save/load."""
    step_counts = LogTransform(columns="counts")
    step_all = LogTransform(columns="non_binary")
    assert from_json(to_json(step_counts, kind="step"), LogTransform, kind="step") == step_counts
    assert from_json(to_json(step_all, kind="step"), LogTransform, kind="step") == step_all
    with pytest.raises(SpecError):
        LogTransform(columns="invalid")  # type: ignore[arg-type]

    ref = pa.Table.from_pylist(
        [
            {
                "covariate_id": 1,
                "name": "bin",
                "analysis": "Concepts",
                "concept_id": 1,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -30,
                "window_end": -1,
                "is_binary": True,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 2,
                "name": "cnt",
                "analysis": "Concepts",
                "concept_id": 2,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -30,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 3,
                "name": "lab",
                "analysis": "MeasurementValues",
                "concept_id": 3,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -30,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": False,
            },
        ],
        schema=reference_schema(),
    )
    mat = csr_array(
        (
            np.array([1.0, 9.0, -3.0, 4.0], dtype=np.float32),
            np.array([0, 1, 2, 1], dtype=np.int32),
            np.array([0, 3, 4, 4], dtype=np.int32),
        ),
        shape=(3, 3),
    )
    feats = Features.from_csr(mat, ref, row_ids=np.array([0, 1, 2], dtype=np.int64))
    td = TrainingData(
        features=feats,
        outcome=np.array([True, False, False], dtype=np.bool_),
        days_at_risk=np.array([100, 200, 300], dtype=np.int64),
        validation=None,
        seed=0,
        threads=1,
    )

    for mode in ("counts", "non_binary"):
        step = LogTransform(columns=mode)
        fitted_rust = step.fit(td)
        out_rust = fitted_rust.transform(feats)

        monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
        fitted_py = step.fit(td)
        out_py = fitted_py.transform(feats)
        monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)

        assert out_rust.to_csr().nnz == mat.nnz
        assert np.allclose(out_rust.to_csr().toarray(), out_py.to_csr().toarray(), atol=1e-6)
        arr = out_rust.to_csr().toarray()
        assert arr[0, 0] == pytest.approx(1.0)
        assert arr[0, 1] == pytest.approx(np.log1p(9.0), rel=1e-6)
        assert arr[1, 1] == pytest.approx(np.log1p(4.0), rel=1e-6)
        if mode == "counts":
            assert arr[0, 2] == pytest.approx(-3.0)
        else:
            assert arr[0, 2] == pytest.approx(-np.log1p(3.0), rel=1e-6)
        assert out_rust.to_csr().indptr[2] == out_rust.to_csr().indptr[3]

        reloaded = step.load_fitted(fitted_rust.state())
        out_reloaded = reloaded.transform(feats)
        assert np.array_equal(out_reloaded.to_csr().data, out_rust.to_csr().data)


@pytest.mark.cyclops
def test_meds_tab_end_to_end_eunomia_cyclops(tmp_path: Path) -> None:
    """Covariates.meds_tab runs end-to-end on Eunomia with Cyclops + LogTransform."""
    pytest.importorskip("cyclops")
    cdm = pg.eunomia()
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )
    meds_cov = Covariates.meds_tab(windows=(-30, -365))
    data = pg.extract(problem, cdm, covariates=meds_cov)
    sp = pg.Split(test_fraction=0.25, folds=2)

    # 1. Cyclops LogisticRegression with LogTransform + Normalize + Impute + save/load + HTML report
    lr_steps = [RemoveRareCovariates(), LogTransform(), Normalize("max"), Impute()]
    res_lr = pg.develop(
        problem,
        data,
        estimator=pg.LogisticRegression(variance=0.1),
        preprocessing=lr_steps,
        split=sp,
        seed=1,
    )
    model_dir = tmp_path / "lr_medstab"
    res_lr.model.save(model_dir)
    loaded_lr = pg.Model.load(model_dir)
    p1 = pg.predict(res_lr.model, data, label="train").to_arrow().column("risk").to_numpy()
    p2 = pg.predict(loaded_lr, data, label="train").to_arrow().column("risk").to_numpy()
    assert np.max(np.abs(p1 - p2)) < 1e-12
    report_html = res_lr.report(tmp_path / "lr_report.html")
    assert "LogTransform" in report_html.read_text(encoding="utf-8")

    # 2. Cyclops CoxRegression with LogTransform
    cox_problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        incomplete_follow_up="keep",
    )
    cox_data = pg.extract(cox_problem, cdm, covariates=meds_cov)
    res_cox = pg.develop(
        cox_problem,
        cox_data,
        estimator=pg.CoxRegression(variance=0.1),
        preprocessing=lr_steps,
        split=sp,
        seed=1,
    )
    c_val = res_cox.evaluation["test"].metric("c_index").value
    assert c_val is not None and np.isfinite(c_val)


@pytest.mark.boosting
@pytest.mark.lightgbm
def test_meds_tab_end_to_end_eunomia_gbdt() -> None:
    """Covariates.meds_tab runs end-to-end on Eunomia with XGBoost and LightGBM."""
    cdm = pg.eunomia()
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )
    meds_cov = Covariates.meds_tab(windows=(-30, -365))
    data = pg.extract(problem, cdm, covariates=meds_cov)
    sp = pg.Split(test_fraction=0.25, folds=2)

    res_xgb = pg.develop(
        problem,
        data,
        estimator=pg.XGBoost(n_trees=15, max_depth=3, learning_rate=0.1),
        split=sp,
        seed=1,
    )
    res_lgb = pg.develop(
        problem,
        data,
        estimator=pg.LightGBM(n_trees=15, num_leaves=15, learning_rate=0.1),
        split=sp,
        seed=1,
    )
    xgb_auc = res_xgb.evaluation["test"].metric("auroc").value
    lgb_auc = res_lgb.evaluation["test"].metric("auroc").value
    assert xgb_auc is not None and np.isfinite(xgb_auc)
    assert lgb_auc is not None and np.isfinite(lgb_auc)


@pytest.mark.boosting
@pytest.mark.lightgbm
def test_large_scale_gbdt_streaming_and_hybrid_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """XGBoost DataIter streaming & LightGBM zero-NaN dense/sparse modes match predictions."""
    rng = np.random.default_rng(7)
    n = 240
    x_bin = (rng.random(n) < 0.4).astype(np.float64)
    x_cnt = rng.poisson(1.5, size=n).astype(np.float64)
    x_age = rng.normal(60.0, 12.0, size=n)
    x_lab1 = np.where(rng.random(n) < 0.6, rng.normal(100.0, 15.0, size=n), np.nan)
    x_lab2 = np.where(rng.random(n) < 0.5, rng.normal(5.0, 1.0, size=n), np.nan)
    logit = -1.0 + 1.2 * x_bin + 0.3 * np.log1p(x_cnt) + 0.03 * (x_age - 60.0)
    logit += np.where(np.isnan(x_lab1), 0.7, 0.02 * (x_lab1 - 100.0))
    logit += np.where(np.isnan(x_lab2), -0.5, 0.4 * (x_lab2 - 5.0))
    outcome = rng.random(n) < (1.0 / (1.0 + np.exp(-logit)))

    rows: list[dict[str, Any]] = []
    for i in range(n):
        if x_bin[i] > 0:
            rows.append({"row_id": i, "covariate_id": 10, "value": 1.0, "day_offset": None})
        if x_cnt[i] > 0:
            rows.append(
                {"row_id": i, "covariate_id": 11, "value": float(x_cnt[i]), "day_offset": None}
            )
        rows.append({"row_id": i, "covariate_id": 12, "value": float(x_age[i]), "day_offset": None})
        if not np.isnan(x_lab1[i]):
            rows.append(
                {"row_id": i, "covariate_id": 13, "value": float(x_lab1[i]), "day_offset": None}
            )
        if not np.isnan(x_lab2[i]):
            rows.append(
                {"row_id": i, "covariate_id": 14, "value": float(x_lab2[i]), "day_offset": None}
            )

    cov_schema = pa.schema(
        [
            pa.field("row_id", pa.int32()),
            pa.field("covariate_id", pa.int64()),
            pa.field("value", pa.float32()),
            pa.field("day_offset", pa.int32()),
        ]
    )
    ref = pa.Table.from_pylist(
        [
            {
                "covariate_id": 10,
                "name": "cond bin",
                "analysis": "Concepts",
                "concept_id": 10,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -30,
                "window_end": -1,
                "is_binary": True,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 11,
                "name": "cond count",
                "analysis": analysis_identity(
                    Concepts("condition", window=Window(-30, -1), value="count")
                ),
                "concept_id": 11,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -30,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 12,
                "name": "age",
                "analysis": "Demographics",
                "concept_id": None,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": None,
                "window_end": None,
                "is_binary": False,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 13,
                "name": "lab1",
                "analysis": "MeasurementValues",
                "concept_id": 13,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -30,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": False,
            },
            {
                "covariate_id": 14,
                "name": "lab2",
                "analysis": "MeasurementValues",
                "concept_id": 14,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -30,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": False,
            },
        ],
        schema=reference_schema(),
    )
    pop = pa.table(
        {
            "row_id": pa.array(range(n), pa.int32()),
            "person_id": pa.array(range(n), pa.int64()),
            "index_date": pa.array(np.zeros(n, dtype=np.int32)).cast(pa.date32()),
            "outcome": pa.array(outcome, pa.bool_()),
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
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(2), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    data = PredictionData.from_arrow(
        problem,
        population=pop,
        covariates=pa.Table.from_pylist(rows, schema=cov_schema),
        covariate_reference=ref,
        source=SITE,
    )

    # Check XGBoost keeps Concepts(value='count') sparse (not in fill_mask!).
    feats = Features.from_csr(
        csr_array((n, 5), dtype=np.float32), ref, row_ids=np.arange(n, dtype=np.int64)
    )
    fill_mask, _ = boosting_mod._xgboost_fill_masks(feats)
    assert fill_mask.tolist() == [False, False, True, False, False]

    # 1. XGBoost monolithic vs forced DataIter streaming + chunked predict:
    xgb_spec = pg.XGBoost(n_trees=20, max_depth=3, learning_rate=0.1)
    sp = pg.Split(test_fraction=0.25, folds=2)
    res_xgb_mono = pg.develop(problem, data, estimator=xgb_spec, split=sp, seed=42)
    p_xgb_mono = (
        pg.predict(res_xgb_mono.model, data, label="train").to_arrow().column("risk").to_numpy()
    )

    monkeypatch.setattr(boosting_mod, "_MAX_DENSE_ZERO_ELEMENTS", 100)
    res_xgb_stream = pg.develop(problem, data, estimator=xgb_spec, split=sp, seed=42)
    p_xgb_stream = (
        pg.predict(res_xgb_stream.model, data, label="train").to_arrow().column("risk").to_numpy()
    )
    monkeypatch.undo()
    assert np.max(np.abs(p_xgb_mono - p_xgb_stream)) < 1e-6

    # 2. LightGBM zero-NaN path: dense vs sparse=True parity + save/load + importance:
    lgb_spec = pg.LightGBM(n_trees=20, num_leaves=15, learning_rate=0.1)
    res_lgb_dense = pg.develop(problem, data, estimator=lgb_spec, split=sp, seed=42)
    p_lgb_dense = (
        pg.predict(res_lgb_dense.model, data, label="train").to_arrow().column("risk").to_numpy()
    )

    monkeypatch.setattr(lightgbm_mod, "_SPARSE_CELL_THRESHOLD", 0)
    res_lgb_sparse = pg.develop(problem, data, estimator=lgb_spec, split=sp, seed=42)
    p_lgb_sparse = (
        pg.predict(res_lgb_sparse.model, data, label="train").to_arrow().column("risk").to_numpy()
    )
    lgb_dir = tmp_path / "lgb_zero_nan"
    res_lgb_sparse.model.save(lgb_dir)
    loaded_lgb = pg.Model.load(lgb_dir)
    p_lgb_loaded = pg.predict(loaded_lgb, data, label="train").to_arrow().column("risk").to_numpy()
    monkeypatch.undo()

    assert isinstance(res_lgb_sparse.model.fitted_estimator, lightgbm_mod.LightGBMFitted)
    assert res_lgb_sparse.model.fitted_estimator._zero_as_missing_labs is True
    assert np.max(np.abs(p_lgb_dense - p_lgb_sparse)) < 1e-12
    assert np.max(np.abs(p_lgb_sparse - p_lgb_loaded)) == 0.0
    assert res_lgb_dense.model.fitted_estimator.importance() == pytest.approx(
        loaded_lgb.fitted_estimator.importance(), rel=1e-12
    )


@pytest.mark.lightgbm
def test_lightgbm_streamed_validation_with_constant_and_empty_cols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: binary LightGBM streamed CSR aligns validation mappers with sparse=True."""
    rng = np.random.default_rng(19)
    n_tr, n_va = 400, 100
    n_sp, n_lab = 12, 8
    x_tr = np.zeros((n_tr, n_sp + n_lab), dtype=np.float64)
    x_va = np.zeros((n_va, n_sp + n_lab), dtype=np.float64)
    x_tr[:, 0] = 1.0  # constant 1.0 sparse col
    x_va[:, 0] = 1.0
    x_tr[:, 2:n_sp] = (rng.random((n_tr, n_sp - 2)) < 0.1).astype(np.float64)
    x_va[:, 2:n_sp] = (rng.random((n_va, n_sp - 2)) < 0.1).astype(np.float64)
    x_tr[:, n_sp + 1 :] = np.where(
        rng.random((n_tr, n_lab - 1)) < 0.2, rng.normal(size=(n_tr, n_lab - 1)), 0.0
    )
    x_va[:, n_sp + 1 :] = np.where(
        rng.random((n_va, n_lab - 1)) < 0.2, rng.normal(size=(n_va, n_lab - 1)), 0.0
    )
    ref_rows = [
        {
            "covariate_id": 500 + j,
            "name": f"c{j}",
            "analysis": "Concepts" if j < n_sp else "MeasurementValues",
            "concept_id": 500 + j,
            "unit_concept_id": None,
            "value_concept_id": None,
            "window_start": -30,
            "window_end": -1,
            "is_binary": j == 0,
            "missing_means_zero": j < n_sp,
        }
        for j in range(n_sp + n_lab)
    ]
    ref = pa.Table.from_pylist(ref_rows, schema=reference_schema())
    f_tr = Features.from_csr(csr_array(x_tr), ref, row_ids=np.arange(n_tr, dtype=np.int64))
    f_va = Features.from_csr(csr_array(x_va), ref, row_ids=np.arange(n_va, dtype=np.int64))
    y_tr = rng.random(n_tr) < (0.15 + 0.3 * x_tr[:, 2])
    y_va = rng.random(n_va) < (0.15 + 0.3 * x_va[:, 2])
    td_va = TrainingData(
        features=f_va,
        outcome=y_va,
        days_at_risk=np.full(n_va, 365, dtype=np.int64),
        validation=None,
        seed=1,
        threads=2,
    )
    td_tr = TrainingData(
        features=f_tr,
        outcome=y_tr,
        days_at_risk=np.full(n_tr, 365, dtype=np.int64),
        validation=td_va,
        seed=1,
        threads=2,
    )
    spec = pg.LightGBM(
        n_trees=20, num_leaves=15, learning_rate=0.1, reg_lambda=1.0, early_stopping_rounds=5
    )

    p_dense = spec.fit(td_tr).predict_risk(f_va)
    monkeypatch.setattr(lightgbm_mod, "_SPARSE_CELL_THRESHOLD", 0)
    p_sparse = spec.fit(td_tr).predict_risk(f_va)
    monkeypatch.undo()

    assert np.max(np.abs(p_dense - p_sparse)) < 1e-12

    # Also exercise the subsampled column-binning branch (sample_cnt < n_rows).
    lgb = lightgbm_mod._lightgbm()
    dp_sub = {
        "zero_as_missing": False,
        "feature_pre_filter": False,
        "is_enable_sparse": True,
        "force_row_wise": True,
        "deterministic": True,
        "data_random_seed": 7,
        "bin_construct_sample_cnt": 150,
        "num_threads": 2,
        "verbose": -1,
    }
    csr_tr = f_tr.to_csr().astype(np.float64)
    csr_va = f_va.to_csr().astype(np.float64)
    d_tr = lightgbm_mod._build_streamed_lgb_dataset(
        lgb,
        n_rows=n_tr,
        n_cols=n_sp + n_lab,
        chunk_fn=lambda a, b: csr_tr[a:b],
        sample_fn=lambda idx: csr_tr[idx],
        label=y_tr.astype(np.float32),
        dataset_params=dp_sub,
        chunk_rows=100,
    )
    d_va = lightgbm_mod._build_streamed_lgb_dataset(
        lgb,
        n_rows=n_va,
        n_cols=n_sp + n_lab,
        chunk_fn=lambda a, b: csr_va[a:b],
        sample_fn=lambda idx: csr_va[idx],
        label=y_va.astype(np.float32),
        dataset_params=dp_sub,
        reference=d_tr,
        chunk_rows=50,
    )
    booster = lgb.train(
        {**dp_sub, "objective": "binary", "num_leaves": 15},
        d_tr,
        num_boost_round=5,
        valid_sets=[d_va],
        valid_names=["val"],
    )
    assert booster.num_trees() == 5


def test_concepts_recency_exact_ancestors_eras_and_dialects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concepts(value='recency') computes 1/(1+ln(1+days)), max-rolls ancestors, and caps eras."""
    import math

    def _rec(days: int) -> float:
        return 1.0 / (1.0 + math.log1p(days))

    cdm = _mini_omop_db(tmp_path)
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(2),
        time_at_risk=pg.TimeAtRisk(1, 365),
        min_prior_observation=365,
    )
    try:
        # 1. Multi-window recency without ancestors + index-day recency == 1.0.
        cov_rec = Covariates(
            analyses=[
                Concepts("condition", window=Window(-30, -1), value="recency"),
                Concepts("condition", window=Window(-365, -1), value="recency"),
            ]
        )
        assert from_json(to_json(cov_rec, kind="covariates"), Covariates, kind="covariates") == (
            cov_rec
        )
        d_rec = pg.extract(problem, cdm, covariates=cov_rec)
        refs = d_rec.covariate_data.reference.to_pylist()
        assert all(not r["is_binary"] and r["missing_means_zero"] for r in refs)
        assert all("recency" in str(r["name"]) for r in refs)

        def _as_map(data: PredictionData) -> dict[tuple[int, int, int | None], float]:
            p = {int(r["row_id"]): int(r["person_id"]) for r in data.population.to_pylist()}
            cm = {
                int(r["covariate_id"]): (int(r["concept_id"]), r["window_start"])
                for r in data.covariate_data.reference.to_pylist()
            }
            out: dict[tuple[int, int, int | None], float] = {}
            for r in data.covariate_data.to_arrow().to_pylist():
                out[(p[int(r["row_id"])], *cm[int(r["covariate_id"])])] = float(r["value"])
            return out

        vals = _as_map(d_rec)
        # Index date 2020-06-01:
        # Person 1: concept 10 most recent 2020-05-25 -> 7 days; concept 11 on 2020-05-28 -> 4 days;
        #           concept 100 on 2020-05-15 -> 17 days.
        # Person 2: concept 10 on 2020-05-22 -> 10 days (2020-06-01 excluded by end=-1).
        assert vals[(1, 10, -30)] == pytest.approx(_rec(7), rel=1e-5)
        assert vals[(1, 10, -365)] == pytest.approx(_rec(7), rel=1e-5)
        assert vals[(1, 11, -30)] == pytest.approx(_rec(4), rel=1e-5)
        assert vals[(1, 100, -30)] == pytest.approx(_rec(17), rel=1e-5)
        assert vals[(2, 10, -30)] == pytest.approx(_rec(10), rel=1e-5)

        # Index-day event (window end=0): Person 2 has concept 10 on 2020-06-01 -> days=0 -> 1.0!
        d_idx0 = pg.extract(
            problem,
            cdm,
            covariates=Covariates(
                analyses=[Concepts("condition", window=Window(-30, 0), value="recency")]
            ),
        )
        m_idx0 = _as_map(d_idx0)
        assert m_idx0[(2, 10, -30)] == pytest.approx(1.0, rel=1e-6)

        # 2. Ancestor MAX rollup: Rust vs SQL parity (single-window AND multi-window).
        cov_anc = Covariates(
            analyses=[
                Concepts("condition", window=Window(-30, -1), ancestors=True, value="recency"),
                Concepts("condition", window=Window(-365, -1), ancestors=True, value="recency"),
            ]
        )
        d_rust = pg.extract(problem, cdm, covariates=cov_anc)
        monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
        d_sql = pg.extract(problem, cdm, covariates=cov_anc)
        # Single-window SQL vs Rust parity too.
        cov_anc_1 = Covariates(
            analyses=[
                Concepts("condition", window=Window(-30, -1), ancestors=True, value="recency")
            ]
        )
        d_sql_1 = pg.extract(problem, cdm, covariates=cov_anc_1)
        monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
        d_rust_1 = pg.extract(problem, cdm, covariates=cov_anc_1)

        m_rust = _as_map(d_rust)
        m_sql = _as_map(d_sql)
        assert m_rust.keys() == m_sql.keys()
        for k in m_rust:
            assert m_rust[k] == pytest.approx(m_sql[k], rel=1e-6, abs=1e-6)
        assert _as_map(d_rust_1).keys() == _as_map(d_sql_1).keys()
        for k in _as_map(d_rust_1):
            assert _as_map(d_rust_1)[k] == pytest.approx(_as_map(d_sql_1)[k], rel=1e-6, abs=1e-6)

        # Person 1 ancestor 100: direct 05-15 (17d), child 10 05-25 (7d), child 11 05-28 (4d)
        # -> MAX recency = _rec(4)!
        assert m_rust[(1, 100, -30)] == pytest.approx(_rec(4), rel=1e-5)
        assert m_rust[(1, 100, -365)] == pytest.approx(_rec(4), rel=1e-5)
        # Person 2 ancestor 100: only child 10 on 05-22 (10d) -> _rec(10)!
        assert m_rust[(2, 100, -30)] == pytest.approx(_rec(10), rel=1e-5)

        # 3. Era recency caps ongoing eras at window.end (zero future leakage!).
        d_era = pg.extract(
            problem,
            cdm,
            covariates=Covariates(
                analyses=[
                    Concepts("condition", window=Window(-365, -31), eras=True, value="recency"),
                    Concepts("condition", window=Window(-30, -1), eras=True, value="recency"),
                ]
            ),
        )
        m_era = _as_map(d_era)
        # Person 1 era [2020-05-01, 2020-07-01] overlaps [-365, -31] (capped to -31 -> 31d)
        # and [-30, -1] (capped to -1 -> 1d)!
        assert m_era[(1, 10, -365)] == pytest.approx(_rec(31), rel=1e-5)
        assert m_era[(1, 10, -30)] == pytest.approx(_rec(1), rel=1e-5)
        # Person 2 era [2020-04-01, 2020-05-10] ended 22d before index:
        # capped to 31d in [-365, -31], actual 22d in [-30, -1]!
        assert m_era[(2, 10, -365)] == pytest.approx(_rec(31), rel=1e-5)
        assert m_era[(2, 10, -30)] == pytest.approx(_rec(22), rel=1e-5)

        # 4. select_covariates distinguishes presence / count / recency cleanly.
        d_all3 = pg.extract(
            problem,
            cdm,
            covariates=Covariates(
                analyses=[
                    Concepts("condition", window=Window(-30, -1), value="presence"),
                    Concepts("condition", window=Window(-30, -1), value="count"),
                    Concepts("condition", window=Window(-30, -1), value="recency"),
                ]
            ),
        )
        only_rec = d_all3.select_covariates(
            Covariates(analyses=[Concepts("condition", window=Window(-30, -1), value="recency")])
        )
        assert only_rec.covariate_data.reference.num_rows > 0
        assert all(
            "recency" in str(r["analysis"]) for r in only_rec.covariate_data.reference.to_pylist()
        )
        with pytest.raises(SpecError):
            only_rec.select_covariates(
                Covariates(analyses=[Concepts("condition", window=Window(-30, -1), value="count")])
            )

        # 5. R PLP bridge rejects value='recency'.
        with pytest.raises(DataError, match="recency"):
            prognos_to_fe_settings(
                Covariates(
                    analyses=[Concepts("condition", window=Window(-30, -1), value="recency")]
                )
            )

        # 6. Multi-dialect SQL uses LOG() on sqlserver and LN() on postgresql/databricks.
        for dial, expected_fn in (
            ("postgresql", "LN("),
            ("databricks", "LN("),
            ("sqlserver", "LOG("),
        ):
            ctx = ExtractionContext(
                dialect=dial, cdm_schema="cdm", cohort_table="pop", generated_cohorts="cohort.c"
            )
            sql_1 = concepts_sql(
                Concepts("condition", window=Window(-30, -1), value="recency", ancestors=True),
                ctx,
                names=True,
            )
            sql_m, _ = concepts_multi_window_sql(
                [
                    Concepts("condition", window=Window(-30, -1), value="recency", ancestors=True),
                    Concepts("condition", window=Window(-365, -1), value="recency", ancestors=True),
                ],
                ctx,
            )
            for s in (sql_1, sql_m):
                assert expected_fn in s
                if dial == "sqlserver":
                    assert "LN(" not in s
    finally:
        cdm.close()


def test_measurement_trajectory_aggregates_ground_truth_and_guards(tmp_path: Path) -> None:
    """delta/trend/range/slope produce exact values, omit n<2 / var(t)=0, and guard range groups."""
    cdm = _mini_omop_db(tmp_path)
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(2),
        time_at_risk=pg.TimeAtRisk(1, 365),
        min_prior_observation=365,
    )
    traj_aggs = ("delta", "trend", "range", "slope")
    for agg in traj_aggs:
        with pytest.raises(SpecError, match="as_range_groups=True"):
            MeasurementValues(window=Window(-30, -1), aggregate=agg, as_range_groups=True)
        with pytest.raises(DataError, match=agg):
            prognos_to_fe_settings(
                Covariates(analyses=[MeasurementValues(window=Window(-30, -1), aggregate=agg)])
            )

    cov_preset = Covariates.meds_tab(
        windows=(-30, -365),
        measurement_aggregates=("last", "mean", "delta", "trend", "range", "slope"),
    )
    assert from_json(to_json(cov_preset, kind="covariates"), Covariates, kind="covariates") == (
        cov_preset
    )

    try:
        analyses = [
            MeasurementValues(window=Window(ws, -1), aggregate=agg)
            for ws in (-30, -365)
            for agg in traj_aggs
        ]
        data = pg.extract(problem, cdm, covariates=Covariates(analyses=analyses))
        p_by_row = {int(r["row_id"]): int(r["person_id"]) for r in data.population.to_pylist()}
        refs = data.covariate_data.reference.to_pylist()
        assert all(not r["is_binary"] and not r["missing_means_zero"] for r in refs)
        cid_map: dict[tuple[int, int, str], int] = {}
        for r in refs:
            for agg in traj_aggs:
                if f'"{agg}"' in str(r["analysis"]):
                    cid_map[(int(r["concept_id"]), int(r["window_start"]), agg)] = int(
                        r["covariate_id"]
                    )
        vals = {
            (p_by_row[int(r["row_id"])], int(r["covariate_id"])): float(r["value"])
            for r in data.covariate_data.to_arrow().to_pylist()
        }

        # Person 1 Glucose(200) in [-30, -1]:
        # 05-10 (t=-22): 100; 05-20 (t=-12): 120 & 140 (last=120 tie-break, first=100, mean=120)
        assert vals[(1, cid_map[(200, -30, "delta")])] == pytest.approx(0.0, abs=1e-6)
        assert vals[(1, cid_map[(200, -30, "trend")])] == pytest.approx(20.0, abs=1e-5)
        assert vals[(1, cid_map[(200, -30, "range")])] == pytest.approx(40.0, abs=1e-5)
        assert vals[(1, cid_map[(200, -30, "slope")])] == pytest.approx(3.0, abs=1e-5)

        # Person 1 Glucose(200) in [-365, -1]: adds 01-10 (80.0) -> mean=110, last=120, first=80
        assert vals[(1, cid_map[(200, -365, "delta")])] == pytest.approx(10.0, abs=1e-5)
        assert vals[(1, cid_map[(200, -365, "trend")])] == pytest.approx(40.0, abs=1e-5)
        assert vals[(1, cid_map[(200, -365, "range")])] == pytest.approx(60.0, abs=1e-5)
        # Person 2 Glucose(200): single observation -> all 4 omitted!
        for agg in traj_aggs:
            assert (2, cid_map[(200, -30, agg)]) not in vals
            assert (2, cid_map[(200, -365, agg)]) not in vals

        # Person 3 Glucose(200): two equal values (110, 110) on distinct dates -> all 4 == 0.0!
        for agg in traj_aggs:
            assert vals[(3, cid_map[(200, -30, agg)])] == pytest.approx(0.0, abs=1e-6)

        # Person 2 concept 201: two observations on SAME date (90, 130):
        #   last=90, first=90, mean=110 -> delta=-20, trend=0, range=40, slope omitted!
        assert vals[(2, cid_map[(201, -30, "delta")])] == pytest.approx(-20.0, abs=1e-5)
        assert vals[(2, cid_map[(201, -30, "trend")])] == pytest.approx(0.0, abs=1e-6)
        assert vals[(2, cid_map[(201, -30, "range")])] == pytest.approx(40.0, abs=1e-5)
        assert (201, -30, "slope") not in cid_map

        # Multi-dialect SQL generation & non-DuckDB fusion guards.
        for dial in ("postgresql", "databricks", "sqlserver"):
            ctx = ExtractionContext(
                dialect=dial, cdm_schema="cdm", cohort_table="pop", generated_cohorts="cohort.c"
            )
            for agg in traj_aggs:
                sql = measurement_values_sql(
                    MeasurementValues(window=Window(-30, -1), aggregate=agg), ctx
                )
                if dial == "sqlserver":
                    assert "REGR_SLOPE(" not in sql
                elif agg == "slope":
                    assert "REGR_SLOPE(" in sql
            # Non-DuckDB multi-sql accepts range & slope, rejects delta & trend.
            sql_multi = measurement_values_multi_sql(
                [
                    MeasurementValues(window=Window(-30, -1), aggregate="range"),
                    MeasurementValues(window=Window(-365, -1), aggregate="slope"),
                ],
                ctx,
            )
            if dial == "sqlserver":
                assert "REGR_SLOPE(" not in sql_multi
            else:
                assert "REGR_SLOPE(" in sql_multi
            with pytest.raises(ValueError, match="duckdb"):
                measurement_values_multi_sql(
                    [MeasurementValues(window=Window(-30, -1), aggregate="delta")], ctx
                )
    finally:
        cdm.close()


@pytest.mark.cyclops
def test_recency_and_trajectories_end_to_end_eunomia(eunomia_file: Path) -> None:
    """Concepts(value='recency') and trajectory aggregates integrate cleanly with LASSO+splines."""
    pytest.importorskip("cyclops")
    from prognos.preprocessing import PresenceIndicators, QuantileSplines

    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )
    cov = pg.Covariates.meds_tab(
        windows=(-30, -365, None),
        domains=("condition", "drug"),
        measurement_aggregates=("last", "mean", "delta", "trend", "range", "slope"),
        ancestors=True,
    ).add(
        Concepts("condition", window=Window(None, -1), ancestors=True, value="recency"),
        Concepts("drug", window=Window(None, -1), ancestors=True, value="recency"),
    )
    with pg.connect(eunomia_file) as cdm:
        data = pg.extract(problem, cdm, covariates=cov, max_persons=400, seed=42)
    ref_analyses = [str(r["analysis"]) for r in data.covariate_data.reference.to_pylist()]
    assert any('"value":"recency"' in a for a in ref_analyses)
    res = pg.develop(
        problem,
        data,
        estimator=pg.LogisticRegression(),
        preprocessing=[
            RemoveRareCovariates(),
            PresenceIndicators(columns="all"),
            LogTransform(columns="non_binary"),
            Normalize(method="robust"),
            QuantileSplines(bins=6, columns="non_binary"),
        ],
        split=pg.Split(test_fraction=0.25, folds=3),
        ci=None,
        seed=42,
    )
    auroc = next(
        float(r["value"])
        for r in res.evaluation["test"].metrics.to_pylist()
        if r["metric"] == "auroc" and r["subgroup"] is None
    )
    assert 0.5 <= auroc <= 1.0
