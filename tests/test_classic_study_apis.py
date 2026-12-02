"""Tests for API additions motivated by classic OHDSI PLP studies.

Covers:
- ``index_year`` subgroup evaluation and cross-table small-cell suppression.
- ``Problem(start_date=..., end_date=...)`` calendar filtering, attrition, codec, and bridge.
- ``Split(method="temporal", split_date=...)`` fixed-date temporal splitting.
- ``Model.from_coefficients`` with ``MeasurementValues`` (numeric + range groups) and ``defaults``.
- ``RemoveRareCovariates(min_count=...)`` and ``Study.grid(..., validations=...)``.
"""

from __future__ import annotations

import datetime
import math
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pytest

import prognos as pg
from prognos._codec import decode, encode, spec_hash
from prognos._db.population import STEPS, label, select_new
from prognos._export.suppression import suppress_across_tables
from prognos.bridge import plp
from prognos.covariates import (
    Covariates,
    Demographics,
    MeasurementValues,
    RiskScore,
    Window,
)
from prognos.extend import Features, TrainingData
from prognos.preprocessing import RemoveRareCovariates

# ---------------------------------------------------------------------------
# 1. index_year subgroup
# ---------------------------------------------------------------------------


def test_index_year_subgroup_binary_and_survival() -> None:
    n = 120
    rng = np.random.default_rng(7)
    years = np.array([2018] * 40 + [2019] * 40 + [2020] * 40)
    dates = [datetime.date(int(y), 6, 15) for y in years]
    risk = np.clip(rng.uniform(0.05, 0.85, size=n), 0.01, 0.99)
    outcome = (rng.uniform(size=n) < risk).astype(bool)
    # Ensure both outcomes in each year
    for offset in (0, 40, 80):
        outcome[offset] = True
        outcome[offset + 1] = False
    days_at_risk = np.where(outcome, rng.integers(10, 300, size=n), 365).astype(np.int32)

    table = pa.table(
        {
            "row_id": pa.array(np.arange(n, dtype=np.int32)),
            "person_id": pa.array(np.arange(1, n + 1, dtype=np.int64)),
            "index_date": pa.array(dates, type=pa.date32()),
            "outcome": pa.array(outcome, type=pa.bool_()),
            "days_at_risk": pa.array(days_at_risk, type=pa.int32()),
            "age": pa.array(np.full(n, 55, dtype=np.int16)),
            "sex": pa.array(["female"] * (n // 2) + ["male"] * (n // 2), type=pa.string()),
            "risk": pa.array(risk, type=pa.float64()),
        }
    )
    preds = pg.Predictions._create(table, outcome_type="binary", horizons=(365,), label="test")
    ev = pg.evaluate(preds, subgroups=("sex", "index_year"), bootstrap_samples=0)
    sg_names = ev.subgroups.column("subgroup").to_pylist()
    assert "index_year=2018" in sg_names
    assert "index_year=2019" in sg_names
    assert "index_year=2020" in sg_names
    assert ev.metric("auroc", subgroup="index_year=2019").value is not None

    # Survival predictions with index_year subgroup
    surv_table = table.drop(["risk"]).append_column("risk_365", pa.array(risk, type=pa.float64()))
    surv_preds = pg.Predictions._create(
        surv_table, outcome_type="survival", horizons=(365,), label="test"
    )
    surv_ev = pg.evaluate(surv_preds, subgroups=("index_year",), bootstrap_samples=0)
    assert surv_ev.subgroups.column("subgroup").to_pylist() == [
        "index_year=2018",
        "index_year=2019",
        "index_year=2020",
    ]
    assert (
        surv_ev.metric("auc_at_horizon", horizon=365, subgroup="index_year=2020").value is not None
    )


def test_index_year_cross_table_suppression() -> None:
    summary = pa.table(
        {
            "analysis": ["Demographics", "Demographics"],
            "name": ["index year: 2019", "index year: 2020"],
            "count": pa.array([100, 100], type=pa.int64()),
            "count_outcome": pa.array([20, 20], type=pa.int64()),
            "count_no_outcome": pa.array([80, 80], type=pa.int64()),
        }
    )
    # Test has 98 of the 100 rows in 2019 -> training rest in 2019 is 2 (< 5), must suppress
    subgroups = pa.table(
        {
            "subgroup": ["index_year=2019", "index_year=2020"],
            "n": pa.array([98, 50], type=pa.int64()),
            "n_outcomes": pa.array([18, 10], type=pa.int64()),
        }
    )
    out_summary, out_subgroups = suppress_across_tables(
        summary,
        subgroups,
        population=(200, 40),
        part=(148, 28),
        rest={"index_year=2019": (2, 2), "index_year=2020": (50, 10)},
        rest_total=(52, 12),
        min_cell_count=5,
    )
    assert out_subgroups.column("n").to_pylist()[0] is None
    assert out_summary.num_rows == 2


# ---------------------------------------------------------------------------
# 2. Problem(start_date=..., end_date=...) & Split(split_date=...)
# ---------------------------------------------------------------------------


def test_problem_date_bounds_validation_codec_and_hash() -> None:
    base = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
    # Default start_date=None / end_date=None omitted from JSON to keep existing hashes stable
    assert "start_date" not in base.to_json()
    assert "end_date" not in base.to_json()

    bounded_str = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        start_date="2018-01-01",
        end_date="2020-12-31",
    )
    bounded_date = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        start_date=datetime.date(2018, 1, 1),
        end_date=datetime.date(2020, 12, 31),
    )
    assert bounded_str == bounded_date
    assert bounded_str.start_date == "2018-01-01"
    assert bounded_str.end_date == "2020-12-31"
    assert spec_hash(bounded_str) == spec_hash(bounded_date)
    assert spec_hash(bounded_str) != spec_hash(base)
    assert pg.Problem.from_json(bounded_str.to_json()) == bounded_str

    with pytest.raises(pg.SpecError, match="before"):
        pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
            start_date="2020-06-01",
            end_date="2020-01-01",
        )
    with pytest.raises(pg.SpecError, match="ISO date"):
        pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
            start_date="20200101",
        )
    with pytest.raises(pg.SpecError, match="not datetime"):
        pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
            start_date=datetime.datetime(2020, 1, 1, 12, 0),
        )


def test_problem_date_bounds_filter_before_first_entry_only() -> None:
    # Person 1 has an entry in 2017 (outside window) and 2020 (inside window):
    # start_date runs before first_entry_only so person 1's 2020 entry is kept.
    # Person 2 has entries in 2020-03 and 2020-09: first_entry_only keeps 2020-03.
    # Person 3 has only an entry in 2021 (after end_date): removed.
    cohort_rows = pa.table(
        {
            "row_id": pa.array([0, 1, 2, 3, 4], type=pa.int64()),
            "person_id": pa.array([1, 1, 2, 2, 3], type=pa.int64()),
            "index_date": pa.array(
                [
                    datetime.date(2017, 5, 1),
                    datetime.date(2020, 2, 1),
                    datetime.date(2020, 3, 1),
                    datetime.date(2020, 9, 1),
                    datetime.date(2021, 4, 1),
                ],
                type=pa.date32(),
            ),
            "days_to_cohort_end": pa.array([0, 0, 0, 0, 0], type=pa.int64()),
            "days_from_obs_start": pa.array([500, 500, 500, 500, 500], type=pa.int64()),
            "days_to_obs_end": pa.array([500, 500, 500, 500, 500], type=pa.int64()),
            "age": pa.array([50, 53, 60, 60, 45], type=pa.int16()),
            "sex": pa.array(["female", "female", "male", "male", "female"], type=pa.string()),
            "race": pa.array([None] * 5, type=pa.string()),
            "ethnicity": pa.array([None] * 5, type=pa.string()),
        }
    )
    outcomes = pa.table(
        {
            "row_id": pa.array([1], type=pa.int64()),
            "days_to_outcome": pa.array([30], type=pa.int64()),
        }
    )
    prob = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        start_date="2020-01-01",
        end_date="2020-12-31",
    )
    res = label(cohort_rows, outcomes, prob)
    assert res.population.column("person_id").to_pylist() == [1, 2]
    assert res.population.column("index_date").to_pylist() == [
        datetime.date(2020, 2, 1),
        datetime.date(2020, 3, 1),
    ]
    step_names = tuple(s.step for s in res.steps)
    assert "study_period" in step_names
    assert step_names.index("study_period") == 2  # right after target_cohort, in_observation

    # Without date bounds, exact STEPS tuple is preserved
    unbounded = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    res_unbounded = label(cohort_rows, outcomes, unbounded)
    assert tuple(s.step for s in res_unbounded.steps) == STEPS

    # select_new applies the same study_period filter
    res_new = select_new(cohort_rows, None, prob)
    assert res_new.population.column("person_id").to_pylist() == [1, 2]
    assert "study_period" in tuple(s.step for s in res_new.steps)


def test_temporal_split_with_fixed_split_date() -> None:
    # Build synthetic PredictionData spanning 2018-2020, including multi-entry persons
    # crossing the 2020-01-01 boundary.
    rows = []
    # 30 train-only people in 2018-2019 (before gap), 10 outcomes
    for i in range(30):
        rows.append((i, i + 1, datetime.date(2018, 1 + (i % 12), 10), i < 10))
    # 5 train-only people in late 2019 (within 365d gap of 2020-01-01 -> unused!)
    for i in range(5):
        rows.append((30 + i, 31 + i, datetime.date(2019, 8, 1 + i), i == 0))
    # Person 40 has an entry in 2018 AND an entry in 2020 -> 2018 becomes unused, 2020 is test
    rows.append((35, 40, datetime.date(2018, 3, 1), False))
    rows.append((36, 40, datetime.date(2020, 3, 1), True))
    # 10 test-only people in 2020
    for i in range(10):
        rows.append((37 + i, 41 + i, datetime.date(2020, 2 + (i % 10), 5), i < 3))

    n = len(rows)
    pop = pa.table(
        {
            "row_id": pa.array([r[0] for r in rows], type=pa.int32()),
            "person_id": pa.array([r[1] for r in rows], type=pa.int64()),
            "index_date": pa.array([r[2] for r in rows], type=pa.date32()),
            "outcome": pa.array([r[3] for r in rows], type=pa.bool_()),
            "days_to_outcome": pa.array([30 if r[3] else None for r in rows], type=pa.int32()),
            "days_at_risk": pa.array([365] * n, type=pa.int32()),
            "follow_up_complete": pa.array([True] * n, type=pa.bool_()),
            "days_of_prior_observation": pa.array([400] * n, type=pa.int32()),
            "age": pa.array([50] * n, type=pa.int16()),
            "sex": pa.array(["female"] * n, type=pa.string()),
            "race": pa.array([None] * n, type=pa.string()),
            "ethnicity": pa.array([None] * n, type=pa.string()),
        }
    )
    sp = pg.Split(method="temporal", split_date=datetime.date(2020, 1, 1), folds=3)
    assert sp.split_date == "2020-01-01"
    assert decode(encode(sp), pg.Split) == sp

    from prognos._split import _partition

    part = _partition(pop, sp, seed=0, tar_end=365)
    # Test set holds ONLY entries on/after 2020-01-01 (row 36 + rows 37..46)
    assert set(part.test.tolist()) == {36, *range(37, 47)}
    # Training set holds ONLY the 30 entries from 2018 (rows 0..29)
    assert set(part.train.tolist()) == set(range(30))
    # Late-2019 gap rows (30..34) and person 40's earlier 2018 row (35) are unused
    assert set(part.unused.tolist()) == {30, 31, 32, 33, 34, 35}

    # Validation errors on Split.split_date
    with pytest.raises(pg.SpecError, match="method is 'random'"):
        pg.Split(method="random", split_date="2020-01-01")
    with pytest.raises(pg.SpecError, match="custom test_fraction"):
        pg.Split(method="temporal", test_fraction=0, split_date="2020-01-01")
    # Out-of-range split_date raises DataError
    with pytest.raises(pg.DataError, match="no entries in the test set"):
        _partition(pop, pg.Split(method="temporal", split_date="2025-01-01"), seed=0, tar_end=365)
    with pytest.raises(pg.DataError, match="no entries for training"):
        _partition(pop, pg.Split(method="temporal", split_date="2015-01-01"), seed=0, tar_end=365)


# ---------------------------------------------------------------------------
# 3. MeasurementValues in Model.from_coefficients + missing-value defaults
# ---------------------------------------------------------------------------


def _make_measurement_cdm() -> pg.CdmDatabase:
    conn = duckdb.connect(":memory:")
    conn.execute("""
        CREATE TABLE person (
            person_id BIGINT, gender_concept_id BIGINT, year_of_birth INT,
            race_concept_id BIGINT, ethnicity_concept_id BIGINT
        );
        CREATE TABLE observation_period (
            person_id BIGINT, observation_period_start_date DATE, observation_period_end_date DATE
        );
        CREATE TABLE concept (concept_id BIGINT, concept_name VARCHAR);
        CREATE TABLE measurement (
            person_id BIGINT, measurement_concept_id BIGINT, measurement_date DATE,
            value_as_number DOUBLE, unit_concept_id BIGINT, range_low DOUBLE, range_high DOUBLE
        );
        CREATE TABLE cohort (
            cohort_definition_id BIGINT, subject_id BIGINT,
            cohort_start_date DATE, cohort_end_date DATE
        );
    """)
    conn.execute(
        "INSERT INTO concept VALUES "
        "(3038553, 'BMI'), (9531, 'kg/m2'), (3016723, 'Creatinine'), (8840, 'mg/dL')"
    )
    # 4 people:
    # P1: BMI = 30.0 (kg/m2), Creatinine = 2.5 (above normal 0.6..1.2), outcome=True
    # P2: BMI = 0.0 (recorded zero!), Creatinine = 0.9 (within normal), outcome=False
    # P3: BMI missing (should receive default=25.0), Creatinine missing, outcome=True
    # P4: BMI = 22.0 (kg/m2), Creatinine = 0.4 (below normal), outcome=False
    for pid, gender, yob in [(1, 8532, 1955), (2, 8507, 1960), (3, 8532, 1950), (4, 8507, 1965)]:
        conn.execute("INSERT INTO person VALUES (?, ?, ?, 0, 0)", [pid, gender, yob])
        conn.execute(
            "INSERT INTO observation_period VALUES (?, DATE '2015-01-01', DATE '2025-01-01')",
            [pid],
        )
        conn.execute(
            "INSERT INTO cohort VALUES (1, ?, DATE '2020-01-01', DATE '2020-01-01')", [pid]
        )
    conn.execute("INSERT INTO cohort VALUES (3, 1, DATE '2020-06-01', DATE '2020-06-01')")
    conn.execute("INSERT INTO cohort VALUES (3, 3, DATE '2020-09-01', DATE '2020-09-01')")
    conn.execute("""
        INSERT INTO measurement VALUES
            (1, 3038553, DATE '2019-12-01', 30.0, 9531, 18.5, 25.0),
            (2, 3038553, DATE '2019-12-01', 0.0,  9531, 18.5, 25.0),
            (4, 3038553, DATE '2019-12-01', 22.0, 9531, 18.5, 25.0),
            (1, 3016723, DATE '2019-12-01', 2.5,  8840, 0.6,  1.2),
            (2, 3016723, DATE '2019-12-01', 0.9,  8840, 0.6,  1.2),
            (4, 3016723, DATE '2019-12-01', 0.4,  8840, 0.6,  1.2)
    """)
    return pg.connect(
        conn, dialect="duckdb", cdm_schema="main", cohort_schema="main", name="meas_db"
    )


def test_from_coefficients_measurement_values_defaults_and_save_load(tmp_path: Path) -> None:
    cdm = _make_measurement_cdm()
    prob = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 1825),
        min_prior_observation=365,
        incomplete_follow_up="keep",
    )
    covs = Covariates(
        [
            Demographics(age="years", sex=True, name="demo"),
            MeasurementValues(window=Window(-365, -1), include_concepts=[3038553], name="bmi"),
            MeasurementValues(
                window=Window(-365, -1),
                include_concepts=[3016723],
                as_range_groups=True,
                name="cr_range",
            ),
        ]
    )
    h0 = -math.log(0.9969)
    model = pg.Model.from_coefficients(
        prob,
        covs,
        coefficients={
            ("demo", "age"): 0.05,
            ("bmi", 3038553, 9531): -0.1,
            ("cr_range", 3016723, 8840, "above"): 0.8,
        },
        defaults={("bmi", 3038553, 9531): 25.0},
        intercept=-2.0,
        link="cox",
        baseline_hazard={1825: h0},
        horizons=[1825],
    )
    data = pg.extract(prob, cdm, covariates=covs)
    preds = pg.predict(model, data)
    got_risk = pa.table(preds).column("risk_1825").to_numpy()

    # Expected linear predictors:
    # P1: age=65, bmi=30.0, cr=above -> -2.0 + 0.05*65 - 0.1*30.0 + 0.8 = -0.95
    # P2: age=60, bmi=0.0 (recorded zero, NOT defaulted!), cr=within -> -2.0 + 0.05*60 = 1.0
    # P3: age=70, bmi=missing (default=25.0!), cr=missing -> -2.0 + 0.05*70 - 0.1*25.0 = -1.0
    # P4: age=55, bmi=22.0, cr=below -> -2.0 + 0.05*55 - 0.1*22.0 = -1.45
    expected_lp = np.array([-0.95, 1.0, -1.0, -1.45])
    expected_risk = 1.0 - np.exp(-h0 * np.exp(expected_lp))
    np.testing.assert_allclose(got_risk, expected_risk, rtol=1e-6, atol=1e-7)

    # Save & load round-trip preserves defaults and predictions identically
    saved_dir = tmp_path / "walters_like_model"
    model.save(saved_dir)
    reloaded = pg.Model.load(saved_dir)
    preds_reloaded = pg.predict(reloaded, data)
    np.testing.assert_allclose(
        pa.table(preds_reloaded).column("risk_1825").to_numpy(),
        expected_risk,
        rtol=1e-6,
        atol=1e-7,
    )

    # export_model refuses defaults cleanly
    with pytest.raises(pg.DataError, match="missing-value defaults"):
        plp.export_model(model, tmp_path / "r_export")

    # Validation errors on bad measurement keys / defaults
    with pytest.raises(pg.SpecError, match="unit"):
        pg.Model.from_coefficients(prob, covs, coefficients={("bmi", 3038553): -0.1})
    with pytest.raises(pg.SpecError, match="4-tuple"):
        pg.Model.from_coefficients(prob, covs, coefficients={("cr_range", 3016723, 8840): 0.8})
    with pytest.raises(pg.SpecError, match="unknown range group"):
        pg.Model.from_coefficients(
            prob, covs, coefficients={("cr_range", 3016723, 8840, "high"): 0.8}
        )
    with pytest.raises(pg.SpecError, match="include_concepts"):
        pg.Model.from_coefficients(prob, covs, coefficients={("bmi", 999999, 9531): 0.1})
    with pytest.raises(pg.SpecError, match="already means 0"):
        pg.Model.from_coefficients(
            prob,
            covs,
            coefficients={("cr_range", 3016723, 8840, "above"): 0.8},
            defaults={("cr_range", 3016723, 8840, "above"): 1.0},
        )
    with pytest.raises(pg.SpecError, match="not in coefficients"):
        pg.Model.from_coefficients(
            prob,
            covs,
            coefficients={("demo", "age"): 0.05},
            defaults={("bmi", 3038553, 9531): 25.0},
        )


def test_from_coefficients_defaults_apply_when_measurement_absent_from_site() -> None:
    # A site with zero BMI rows at all should still substitute default=25.0 for every person.
    cdm = _make_measurement_cdm()
    cdm._adapter.execute("DELETE FROM measurement")
    prob = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        min_prior_observation=365,
    )
    covs = Covariates(
        [
            Demographics(age="years", sex=False, name="demo"),
            MeasurementValues(window=Window(-365, -1), include_concepts=[3038553], name="bmi"),
        ]
    )
    model = pg.Model.from_coefficients(
        prob,
        covs,
        coefficients={("demo", "age"): 0.02, ("bmi", 3038553, 9531): -0.1},
        defaults={("bmi", 3038553, 9531): 25.0},
        intercept=1.0,
        link="logistic",
    )
    val = pg.validate(model, cdm, bootstrap_samples=0)
    expected_lp = 1.0 + 0.02 * np.array([65.0, 60.0, 70.0, 55.0]) - 0.1 * 25.0
    expected_risk = 1.0 / (1.0 + np.exp(-expected_lp))
    np.testing.assert_allclose(
        pa.table(val.predictions).column("risk").to_numpy(), expected_risk, rtol=1e-6, atol=1e-7
    )


# ---------------------------------------------------------------------------
# 4. RemoveRareCovariates(min_count=...) & Study.grid(..., validations=...)
# ---------------------------------------------------------------------------


def test_remove_rare_covariates_min_count() -> None:
    from scipy.sparse import csr_matrix

    # 100 rows, 3 covariates present in 5, 10, and 25 rows
    rows = list(range(5)) + list(range(10)) + list(range(25))
    cols = [0] * 5 + [1] * 10 + [2] * 25
    mat = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(100, 3))
    ref = pa.table(
        {
            "covariate_id": pa.array([101, 102, 103], type=pa.int64()),
            "name": ["c1", "c2", "c3"],
            "analysis": ["Concepts"] * 3,
            "concept_id": pa.array([1, 2, 3], type=pa.int64()),
            "unit_concept_id": pa.array([None, None, None], type=pa.int64()),
            "value_concept_id": pa.array([None, None, None], type=pa.int64()),
            "window_start": pa.array([-365] * 3, type=pa.int32()),
            "window_end": pa.array([-1] * 3, type=pa.int32()),
            "is_binary": pa.array([True] * 3, type=pa.bool_()),
            "missing_means_zero": pa.array([True] * 3, type=pa.bool_()),
        }
    )
    feats = Features._from_canonical_csr(mat, ref, row_ids=np.arange(100, dtype=np.int64))
    training = TrainingData(
        features=feats,
        outcome=np.zeros(100, dtype=np.bool_),
        days_at_risk=np.full(100, 365, dtype=np.int32),
        validation=None,
        seed=0,
        threads=1,
    )

    step = RemoveRareCovariates(min_count=10)
    assert step.min_fraction == 0.0
    assert step.min_count == 10
    assert step.threshold(100) == 10.0
    assert step.threshold(100_000) == 10.0
    fitted = step.fit(training)
    assert fitted.state()["removed_covariate_ids"] == [101]

    # Explicit min_fraction + min_count takes max of both
    both = RemoveRareCovariates(min_fraction=0.005, min_count=10)
    assert both.threshold(100) == 10.0
    assert both.threshold(10_000) == 50.0

    # Default min_count=None omitted from JSON to preserve hashes; round-trip works
    from prognos._codec import decode, encode

    default_step = RemoveRareCovariates()
    assert default_step.min_fraction == 0.001
    assert default_step.min_count is None
    assert "min_count" not in encode(default_step)
    assert decode(encode(step), RemoveRareCovariates) == step
    assert spec_hash(step) != spec_hash(default_step)

    with pytest.raises(pg.SpecError, match="min_count"):
        RemoveRareCovariates(min_count=0)
    with pytest.raises(pg.SpecError, match="min_count"):
        RemoveRareCovariates(min_count=-1)


def test_study_grid_accepts_validations() -> None:
    prob = pg.Problem(
        target=pg.Cohort(1, name="AFib"),
        outcome=pg.Cohort(3, name="Stroke"),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )
    score_covs = Covariates([RiskScore("cha2ds2_vasc", name="cha2ds2_vasc")])
    score_model = pg.Model.from_coefficients(
        prob,
        score_covs,
        coefficients={"cha2ds2_vasc": 1.0},
        risk_by_score={0: 0.002, 1: 0.006, 2: 0.022, 3: 0.032},
    )
    study = pg.Study.grid(
        name="stroke_benchmark",
        problems=[prob],
        estimators={"lasso": pg.LogisticRegression()},
        subgroups=("sex", "age_group", "index_year"),
        bootstrap_samples=0,
        seed=7,
        validations=[
            pg.ModelValidation(model=score_model, recalibrate="slope", name="CHA2DS2-VASc")
        ],
    )
    assert len(study.analyses) == 1
    assert len(study.validations) == 1
    val = study.validations[0]
    assert val.name == "CHA2DS2-VASc"
    assert val.subgroups == ("sex", "age_group", "index_year")
    assert val.bootstrap_samples == 0
    assert val.seed == 7


# ---------------------------------------------------------------------------
# 5. Deep review regression tests (predict/validate dates, reports, bridge,
#    LedgerStorage validations, safe date casting, gap_days, defaults polish)
# ---------------------------------------------------------------------------


def test_study_period_handles_date64_timestamp_iso_string_and_nulls() -> None:
    """_date_days_column normalizes non-date32 inputs and never retains NULL dates."""
    from prognos._db.population import _descriptions, label

    assert (
        _descriptions(
            pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(2), time_at_risk=pg.TimeAtRisk(1, 30))
        )["study_period"]
        == "No study period restriction"
    )

    prob = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(2),
        time_at_risk=pg.TimeAtRisk(1, 30),
        end_date="2020-12-31",
    )
    outcomes = pa.table(
        {
            "row_id": pa.array([], type=pa.int64()),
            "days_to_outcome": pa.array([], type=pa.int64()),
        }
    )
    for col in (
        pa.array([datetime.date(2020, 5, 1), None, datetime.date(2021, 5, 1)], type=pa.date64()),
        pa.array(
            [datetime.datetime(2020, 5, 1, 9, 30), None, datetime.datetime(2021, 5, 1, 14, 0)],
            type=pa.timestamp("us"),
        ),
        pa.array(["2020-05-01", None, "2021-05-01"], type=pa.string()),
    ):
        rows = pa.table(
            {
                "row_id": pa.array([0, 1, 2], type=pa.int64()),
                "person_id": pa.array([1, 2, 3], type=pa.int64()),
                "index_date": col,
                "days_to_cohort_end": pa.array([0, 0, 0], type=pa.int64()),
                "days_from_obs_start": pa.array([400, 400, 400], type=pa.int64()),
                "days_to_obs_end": pa.array([400, 400, 400], type=pa.int64()),
                "age": pa.array([50, 55, 60], type=pa.int16()),
                "sex": pa.array(["male", "female", "male"], type=pa.string()),
                "race": pa.array([None, None, None], type=pa.string()),
                "ethnicity": pa.array([None, None, None], type=pa.string()),
            }
        )
        labelled = label(rows, outcomes, prob)
        assert labelled.population.column("person_id").to_pylist() == [1]


def test_predict_and_validate_do_not_inherit_historical_accrual_dates(tmp_path: Path) -> None:
    """A 2019-bounded model still predicts and validates on 2020+ cohorts cleanly."""
    import warnings

    import duckdb

    db = tmp_path / "prospective.duckdb"
    con = duckdb.connect(str(db))
    con.execute(
        "CREATE TABLE person (person_id BIGINT, gender_concept_id BIGINT, "
        "year_of_birth INT, race_concept_id BIGINT, ethnicity_concept_id BIGINT)"
    )
    con.execute(
        "CREATE TABLE observation_period (person_id BIGINT, "
        "observation_period_start_date DATE, observation_period_end_date DATE)"
    )
    con.execute("CREATE TABLE concept (concept_id BIGINT, concept_name VARCHAR)")
    con.execute(
        "CREATE TABLE condition_occurrence (person_id BIGINT, "
        "condition_concept_id BIGINT, condition_start_date DATE)"
    )
    con.execute(
        "CREATE TABLE cohort (cohort_definition_id BIGINT, subject_id BIGINT, "
        "cohort_start_date DATE, cohort_end_date DATE)"
    )

    for pid in range(1, 61):
        yr = 2018 if pid <= 30 else 2020
        con.execute(
            "INSERT INTO person VALUES (?, ?, ?, 0, 0)", [pid, 8532 if pid % 2 else 8507, 1965]
        )
        con.execute(
            "INSERT INTO observation_period VALUES (?, DATE '2010-01-01', DATE '2025-12-31')", [pid]
        )
        con.execute(
            "INSERT INTO cohort VALUES (?, ?, ?, ?)",
            [1 if pid <= 30 else 10, pid, datetime.date(yr, 6, 1), datetime.date(yr, 6, 1)],
        )
        if pid % 3 == 0:
            con.execute(
                "INSERT INTO cohort VALUES (2, ?, ?, ?)",
                [pid, datetime.date(yr, 6, 15), datetime.date(yr, 6, 15)],
            )
    con.close()

    with pg.connect(db, cdm_schema="main", cohort_schema="main") as cdm:
        hist_prob = pg.Problem(
            target=pg.Cohort(1, name="Pre-2020"),
            outcome=pg.Cohort(2, name="Event"),
            time_at_risk=pg.TimeAtRisk(1, 30),
            end_date="2019-12-31",
        )
        covs = Covariates([Demographics(age="years", sex=True, name="demo")])
        model = pg.Model.from_coefficients(
            hist_prob,
            covs,
            intercept=-2.0,
            coefficients={("demo", "age"): 0.02, ("demo", "sex:female"): 0.3},
        )
        # Prospective predict on 2020 cohort (id=10) gets all 30 patients (not 0!)
        preds = pg.predict(model, cdm, target=pg.Cohort(10, name="2020"))
        assert preds.n == 30

        # External validate on 2020 cohort (id=10) gets all 30 patients without date blocking
        val = pg.validate(model, cdm, target=pg.Cohort(10, name="2020"), bootstrap_samples=0)
        assert val.evaluation.n == 30
        assert val.problem.end_date is None

        # Explicit validation date window via problem= applies dates without modified-rule warning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            val_bounded = pg.validate(
                model,
                cdm,
                problem=pg.Problem(
                    target=pg.Cohort(10, name="2020"),
                    outcome=pg.Cohort(2, name="Event"),
                    time_at_risk=pg.TimeAtRisk(1, 30),
                    start_date="2020-01-01",
                    end_date="2020-12-31",
                ),
                bootstrap_samples=0,
            )
        assert val_bounded.evaluation.n == 30
        assert val_bounded.problem.start_date == "2020-01-01"
        assert not any("modified Problem rules" in str(w.message) for w in caught)

        # Validation HTML report accurately reflects calendar bounds & does not say "no restriction"
        report_path = val_bounded.report(tmp_path / "val_report.html")
        html_text = report_path.read_text(encoding="utf-8")
        assert "2020-01-01" in html_text
        assert "2020-12-31" in html_text
        assert "no restriction on calendar time" not in html_text

        # max_persons samples from eligible in-period persons in both extract and count_population
        combined = pg.Problem(
            target=pg.Cohort(10, name="2020"),
            outcome=pg.Cohort(2, name="Event"),
            time_at_risk=pg.TimeAtRisk(1, 30),
            start_date="2020-01-01",
            end_date="2020-12-31",
        )
        ext = pg.extract(combined, cdm, covariates=covs, max_persons=10, seed=0)
        assert ext.n == 10
        counts = pg.count_population([combined], cdm, max_persons=10, seed=0)
        assert counts[0].n == 10


def test_split_date_guards_and_outer_test_key() -> None:
    """Split(split_date) rejects custom test_fraction, out-of-range dates, and 0-train gaps."""
    from prognos._analysis.runner import _outer_test_key

    with pytest.raises(pg.SpecError, match="test_fraction"):
        pg.Split(method="temporal", test_fraction=0.1, split_date="2020-01-01")

    prob = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(2),
        time_at_risk=pg.TimeAtRisk(1, 365),
        start_date="2018-01-01",
        end_date="2020-12-31",
    )
    with pytest.raises(pg.SpecError, match=r"Problem\.start_date"):
        pg.Analysis(
            problem=prob,
            split=pg.Split(method="temporal", split_date="2018-01-01"),
        )
    with pytest.raises(pg.SpecError, match=r"Problem\.end_date"):
        pg.Analysis(
            problem=prob,
            split=pg.Split(method="temporal", split_date="2021-01-01"),
        )

    # Distinct split_date values produce distinct Level-2 outer_test_keys
    a1 = pg.Analysis(problem=prob, split=pg.Split(method="temporal", split_date="2019-06-01"))
    a2 = pg.Analysis(problem=prob, split=pg.Split(method="temporal", split_date="2020-01-01"))
    assert _outer_test_key(a1) != _outer_test_key(a2)

    # gap_days leaving 0 training entries raises a clear gap_days DataError
    pop = pa.table(
        {
            "row_id": pa.array(range(10), type=pa.int32()),
            "person_id": pa.array(range(1, 11), type=pa.int64()),
            "index_date": pa.array(
                [datetime.date(2019, 10, 1)] * 5 + [datetime.date(2020, 2, 1)] * 5,
                type=pa.date32(),
            ),
            "outcome": pa.array([True, False] * 5, type=pa.bool_()),
            "days_to_outcome": pa.array(
                [10 if i % 2 == 0 else None for i in range(10)], type=pa.int32()
            ),
            "days_at_risk": pa.array([365] * 10, type=pa.int32()),
            "follow_up_complete": pa.array([True] * 10, type=pa.bool_()),
            "days_of_prior_observation": pa.array([400] * 10, type=pa.int32()),
            "age": pa.array([50] * 10, type=pa.int16()),
            "sex": pa.array(["male"] * 10, type=pa.string()),
            "race": pa.array([None] * 10, type=pa.string()),
            "ethnicity": pa.array([None] * 10, type=pa.string()),
        }
    )
    from prognos._split import _partition

    with pytest.raises(pg.DataError, match="gap_days"):
        _partition(
            pop,
            pg.Split(method="temporal", split_date="2020-01-01", folds=2),
            tar_end=365,
            seed=0,
        )


@pytest.mark.cyclops
def test_study_grid_validations_run_ledger_save_load_and_shard_guard(tmp_path: Path) -> None:
    """Study.grid validations run under LedgerStorage and round-trip save/load."""
    from prognos.types import Execution, LedgerStorage

    with pg.eunomia() as cdm:
        prob = pg.Problem(
            target=pg.Cohort(1, name="Celecoxib"),
            outcome=pg.Cohort(3, name="GI bleed"),
            time_at_risk=pg.TimeAtRisk(1, 365),
            name="gi_bleed",
        )
        score_covs = Covariates([Demographics(age="years", sex=True, name="demo")])
        score_model = pg.Model.from_coefficients(
            prob,
            score_covs,
            intercept=-3.0,
            coefficients={("demo", "age"): 0.03, ("demo", "sex:female"): 0.2},
        )
        study = pg.Study.grid(
            name="grid_with_val",
            problems=[prob],
            estimators={"lasso": pg.LogisticRegression(variance=0.5)},
            covariates=[score_covs],
            subgroups=("sex", "age_group", "index_year"),
            bootstrap_samples=0,
            seeds=[0, 1],
            validations=[
                pg.ModelValidation(
                    model=score_model,
                    recalibrate="intercept",
                    start_date="1950-01-01",
                    end_date="2025-12-31",
                    name="score_val",
                )
            ],
        )

        # Save & load round-trip (compact factorized JSON + validation fields)
        study_dir = study.save(tmp_path / "saved_study")
        loaded = pg.Study.load(study_dir)
        assert len(loaded.analyses) == 2
        assert len(loaded.validations) == 1
        assert loaded.validations[0].start_date == "1950-01-01"
        assert loaded.validations[0].end_date == "2025-12-31"
        assert loaded.validations[0].subgroups == ("sex", "age_group", "index_year")
        assert loaded.validations[0].bootstrap_samples == 0

        # End-to-end LedgerStorage run executes AND records both developments and validations
        res = pg.run(
            study,
            cdm,
            output=tmp_path / "ledger_out",
            storage=LedgerStorage(),
        )
        tbl = res.table()
        kinds = set(tbl.column("kind").to_pylist())
        analyses = set(tbl.column("analysis").to_pylist())
        assert kinds == {"development", "validation"}
        assert "score_val" in analyses

        # Sharded / extract_only runs refuse validations loudly instead of silently dropping them
        with pytest.raises(pg.SpecError, match="validations"):
            pg.run(
                study,
                cdm,
                output=tmp_path / "sharded_out",
                execution=Execution(shard=(1, 2)),
            )


@pytest.mark.cyclops
def test_bridge_export_import_model_preserves_dates_and_min_count_note(tmp_path: Path) -> None:
    """export_model -> import_model round-trips start_date/end_date and logs min_count."""
    from prognos.bridge import plp

    with pg.eunomia() as cdm:
        prob = pg.Problem(
            target=pg.Cohort(1, name="Celecoxib"),
            outcome=pg.Cohort(3, name="GI bleed"),
            time_at_risk=pg.TimeAtRisk(1, 365),
            start_date="1950-01-01",
            end_date="2025-12-31",
        )
        covs = Covariates([Demographics(age="five_year_groups", sex=True)])
        dev = pg.develop(
            prob,
            cdm,
            covariates=covs,
            estimator=pg.LogisticRegression(variance=0.5),
            preprocessing=[RemoveRareCovariates(min_count=10)],
            split=pg.Split(method="temporal", split_date="2010-01-01", folds=3, gap_days=0),
            bootstrap_samples=0,
            seed=0,
        )
        # Development HTML report accurately reports date bounds and split_date
        dev_html = dev.report(tmp_path / "dev_report.html").read_text(encoding="utf-8")
        assert "1950-01-01" in dev_html
        assert "2025-12-31" in dev_html
        assert "2010-01-01" in dev_html
        assert "no restriction on calendar time" not in dev_html

        r_dir = tmp_path / "r_model"
        export_report = plp.export_model(dev.model, r_dir)
        assert any("min_count=10" in note for note in export_report.dropped)

        imported, _ = plp.import_model(r_dir)
        assert imported.problem.start_date == "1950-01-01"
        assert imported.problem.end_date == "2025-12-31"

    # 8-digit integer studyStartDate / studyEndDate also parse cleanly
    from prognos.bridge._data import _parse_r_study_date

    assert _parse_r_study_date(20150101) == "2015-01-01"
    assert _parse_r_study_date(True) is None


def test_defaults_zero_equivalence_model_property_and_types_export(tmp_path: Path) -> None:
    """Zero defaults preserve spec_hash & R export; Model.defaults and CoefficientKey work."""
    from prognos.bridge import plp
    from prognos.types import CoefficientKey

    prob = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(2),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )
    covs = Covariates([MeasurementValues(name="bmi", window=Window(-365, 0))])
    key: CoefficientKey = ("bmi", 3038553, 9531)

    m_none = pg.Model.from_coefficients(prob, covs, coefficients={key: 0.1})
    m_zero = pg.Model.from_coefficients(prob, covs, coefficients={key: 0.1}, defaults={key: 0.0})
    m_pos = pg.Model.from_coefficients(prob, covs, coefficients={key: 0.1}, defaults={key: 25.0})

    assert m_none.defaults == {}
    assert m_zero.defaults == {}
    assert m_zero.provenance.spec_hash == m_none.provenance.spec_hash
    assert len(m_pos.defaults) == 1
    assert list(m_pos.defaults.values()) == [25.0]
    assert "Defaults:" in str(m_pos)

    # Zero-default model can still export to R PLP cleanly
    plp.export_model(m_zero, tmp_path / "r_zero_default")
