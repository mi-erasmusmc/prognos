"""Models built from published coefficients or points scores (Model.from_coefficients).

The covariate ids of the keys are checked against an extraction, and the risks against
scores computed by hand, from the long covariate table or straight from the cohort table.
"""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import warnings
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import prognos as pg
from prognos._backends.coefficients import step_risk
from prognos._errors import DataError, SpecError
from prognos._metrics import adjusted_risk
from prognos.covariates import (
    CohortPresence,
    Concepts,
    Covariates,
    Demographics,
    MeasurementValues,
    RiskScore,
    Window,
)

PROBLEM = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
COVARIATES = Covariates(
    [
        Demographics(age="years", name="demo"),
        CohortPresence(cohorts=[pg.Cohort(4)], window=Window(None, 0), name="nsaid"),
        CohortPresence(cohorts=[pg.Cohort(2), pg.Cohort(4)], window=Window(-30, -1), name="two"),
        Concepts(domain="condition", window=Window(-365, -1), name="conditions"),
        RiskScore(score="charlson", name="charlson"),
    ]
)


@pytest.fixture(scope="module")
def data(eunomia_file: Path) -> pg.PredictionData:
    with pg.eunomia() as cdm:
        return pg.extract(PROBLEM, cdm, covariates=COVARIATES)


def _common_concept(data: pg.PredictionData) -> int:
    reference = data.covariate_data.reference.to_pylist()
    long = data.covariate_data.to_arrow()
    counts: dict[int, int] = {}
    for cid in long.column("covariate_id").to_pylist():
        counts[cid] = counts.get(cid, 0) + 1
    rows = [r for r in reference if r["analysis"].startswith("Concepts")]
    return int(max(rows, key=lambda r: counts[r["covariate_id"]])["concept_id"])


def _weights(data: pg.PredictionData) -> dict[str | tuple[str, int], float]:
    return {
        ("demo", -1): 0.03,
        ("demo", 8532): -0.2,
        "nsaid": 0.7,
        ("conditions", _common_concept(data)): 0.4,
        "charlson": 0.25,
    }


# --- keys and covariate ids ------------------------------------------------------------


def test_keys_give_the_ids_an_extraction_gives(data: pg.PredictionData) -> None:
    model = pg.Model.from_coefficients(PROBLEM, COVARIATES, coefficients=_weights(data))
    columns = ["covariate_id", "analysis", "concept_id", "window_start", "window_end"]
    extracted = {r["covariate_id"]: r for r in data.covariate_data.reference.to_pylist()}
    built = model._input_reference.to_pylist()
    assert len(built) == 5
    for row in built:
        # Each id was found by SQL in the extraction and by the key here, without a database.
        assert row["covariate_id"] in extracted
        assert {c: row[c] for c in columns} == {
            c: extracted[row["covariate_id"]][c] for c in columns
        }
        assert row["is_binary"] == extracted[row["covariate_id"]]["is_binary"]


def test_risks_are_the_logistic_of_the_weighted_sum(data: pg.PredictionData) -> None:
    weights = _weights(data)
    model = pg.Model.from_coefficients(PROBLEM, COVARIATES, coefficients=weights, intercept=-2.5)
    names = model._input_reference.column("name").to_pylist()
    ids = model._input_reference.column("covariate_id").to_pylist()
    assert len(set(names)) == 5
    # The weight of each id, from the key's covariate (looked up by its concept or key).
    keys = model._input_reference.column("concept_id").to_pylist()
    by_key = {(-1): 0.03, 8532: -0.2, 4: 0.7, _common_concept(data): 0.4, 0: 0.25}
    by_id = {cid: by_key[key] for cid, key in zip(ids, keys, strict=True)}
    # By hand: walk the long table of the extraction and add up the weights.
    total = np.full(data.population.num_rows, -2.5)
    long = data.covariate_data.to_arrow()
    for row, cid, value in zip(
        long.column("row_id").to_pylist(),
        long.column("covariate_id").to_pylist(),
        long.column("value").to_pylist(),
        strict=True,
    ):
        total[row] += by_id.get(cid, 0.0) * value
    expected = 1 / (1 + np.exp(-total))
    predictions = pg.predict(model, data)
    table = predictions.to_arrow()
    assert predictions.label == "validation"
    assert np.allclose(table.column("risk").to_numpy(), expected[table.column("row_id").to_numpy()])
    assert model.intercept == -2.5
    importance = model.importance
    assert importance is not None
    assert sorted(importance.column("value").to_pylist()) == sorted(weights.values())
    assert importance.column("value").to_pylist()[0] == 0.7  # largest first


def test_a_covariate_the_database_lacks_is_zero_for_everyone(data: pg.PredictionData) -> None:
    covariates = Covariates(
        [Demographics(age="years", name="demo"), CohortPresence(cohorts=[pg.Cohort(999)], name="x")]
    )
    with_missing = pg.Model.from_coefficients(
        PROBLEM, covariates, coefficients={("demo", -1): 0.05, "x": 3.0}, intercept=-4
    )
    age = np.asarray(data.population.column("age").to_numpy(), dtype=float)
    with pg.eunomia() as cdm, pytest.warns(UserWarning, match="cohort 999"):
        here = pg.extract(PROBLEM, cdm, covariates=covariates)
    risk = pg.predict(with_missing, here).to_arrow().column("risk").to_numpy()
    assert here.population.column("person_id").equals(data.population.column("person_id"))
    assert np.allclose(risk, 1 / (1 + np.exp(-(-4 + 0.05 * age))))


def test_the_identity_link_uses_the_sum_as_the_risk(data: pg.PredictionData) -> None:
    model = pg.Model.from_coefficients(
        PROBLEM, COVARIATES, coefficients={("demo", 8532): 0.2}, intercept=0.05, link="identity"
    )
    table = pg.predict(model, data).to_arrow()
    female = np.array([s == "female" for s in table.column("sex").to_pylist()])
    assert 0 < female.sum() < table.num_rows
    assert np.allclose(table.column("risk").to_numpy(), np.where(female, 0.25, 0.05))
    assert model.intercept is None  # Model.intercept is on the logit scale
    too_high = pg.Model.from_coefficients(
        PROBLEM, COVARIATES, coefficients={"nsaid": 2.0}, link="identity"
    )
    with pytest.raises(DataError, match="identity link gave risks outside 0 to 1"):
        pg.predict(too_high, data)


@given(
    table=st.dictionaries(
        st.integers(-5, 20), st.floats(0, 1, allow_nan=False), min_size=1, max_size=8
    ),
    scores=st.lists(st.floats(-50, 50, allow_nan=False), min_size=1, max_size=30),
)
def test_a_points_score_is_a_step_function(table: dict[int, float], scores: list[float]) -> None:
    pairs = sorted((float(k), v) for k, v in table.items())
    got = step_risk(np.asarray(scores), pairs)
    lowest = min(table)
    for score, risk in zip(scores, got, strict=True):
        # A total within 1e-9 of a whole number is that number (floating-point sums).
        whole = round(score)
        snapped = whole if abs(score - whole) <= 1e-9 else score
        at_or_below = [k for k in table if k <= snapped]
        expected = table[max(at_or_below)] if at_or_below else table[lowest]
        assert risk == expected


def test_a_total_that_sums_to_a_whole_number_takes_its_row() -> None:
    # 0.7 + 0.2 + 0.1 is 0.9999999999999999 in floating point; it is the score 1.
    total = 0.0
    for points in (0.7, 0.2, 0.1):
        total += points
    assert total < 1.0
    table = [(0.0, 0.01), (1.0, 0.05), (2.0, 0.10)]
    assert step_risk(np.array([total, 1.5, 2 - 1e-6, -1e-12]), table).tolist() == [
        0.05,
        0.05,
        0.05,
        0.01,
    ]


# --- what is refused --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("coefficients", "match"),
    [
        ({"nothing": 1.0}, "names an analysis that the covariates do not have"),
        ({"two": 1.0}, "one covariate per cohort"),
        ({("two", 3): 1.0}, "has no cohort 3"),
        ({"conditions": 1.0}, "one covariate per concept"),
        ({"demo": 1.0}, "Demographics gives several covariates"),
        ({("demo", -105): 1.0}, "do not give the key -105"),
        ({("charlson", 4): 1.0}, "with key 0"),
        ({"nsaid": 1.0, ("nsaid", 4): 2.0}, "name the same covariate"),
        ({("nsaid", "4"): 1.0}, "has no cohort named '4'"),
        ({("nsaid", 1.5): 1.0}, "not a recognised covariate key"),
        ({"nsaid": float("nan")}, "not a finite number"),
    ],
)
def test_keys_that_do_not_name_one_covariate_are_refused(
    coefficients: dict[str | tuple[str, object], float], match: str
) -> None:
    with pytest.raises(SpecError, match=match):
        pg.Model.from_coefficients(PROBLEM, COVARIATES, coefficients=coefficients)  # type: ignore[arg-type]


def test_a_concept_the_covariates_exclude_cannot_be_named() -> None:
    # Its covariate is never extracted, so its coefficient would silently be zero and
    # validation coverage would call it absent (review finding T10).
    excluding = Covariates(COVARIATES.analyses, exclude_concepts=[4285898])
    with pytest.raises(SpecError, match=r"excludes.*4285898"):
        pg.Model.from_coefficients(
            PROBLEM, excluding, coefficients={("conditions", 4285898): 2.0}, intercept=-3
        )
    # A key that is not a concept (a cohort, a demographic) is not checked against it.
    cohort_excluded = Covariates(COVARIATES.analyses, exclude_concepts=[4, 8532])
    model = pg.Model.from_coefficients(
        PROBLEM, cohort_excluded, coefficients={("two", 4): 1.0, ("demo", 8532): 0.5}
    )
    assert model.importance.num_rows == 2


def test_measurement_values_cannot_be_named_without_a_database() -> None:
    covariates = Covariates([MeasurementValues(name="labs")])
    with pytest.raises(SpecError, match="unit"):
        pg.Model.from_coefficients(PROBLEM, covariates, coefficients={("labs", 3004410): 1.0})


def test_an_unnamed_analysis_goes_by_its_label() -> None:
    covariates = Covariates([CohortPresence(cohorts=[pg.Cohort(4)])])
    model = pg.Model.from_coefficients(
        PROBLEM, covariates, coefficients={"cohort (any time before, to day -1)": 1.0}
    )
    assert model._input_reference.column("concept_id").to_pylist() == [4]


def test_links_and_tables_that_disagree_are_refused() -> None:
    def build(**kwargs: object) -> pg.Model:
        return pg.Model.from_coefficients(
            PROBLEM,
            COVARIATES,
            coefficients={"nsaid": 1.0},
            **kwargs,  # type: ignore[arg-type]
        )

    with pytest.raises(SpecError, match="risk_by_score with link='identity'"):
        build(link="identity", risk_by_score={0: 0.1})
    with pytest.raises(SpecError, match="risk_by_score with link='cox'"):
        build(link="cox", risk_by_score={0: 0.1}, baseline_hazard={30: 0.01})
    with pytest.raises(SpecError, match="link='cox' without baseline_hazard"):
        build(link="cox")
    with pytest.raises(SpecError, match="baseline_hazard with link='logistic'"):
        build(baseline_hazard={30: 0.01})
    with pytest.raises(SpecError, match="unknown link"):
        build(link="probit")
    with pytest.raises(SpecError, match="invalid risk_by_score"):
        build(risk_by_score={0: 1.5})
    with pytest.raises(SpecError, match="invalid risk_by_score"):
        build(risk_by_score={})
    # Milestone 5 built link="cox"; an invalid baseline hazard is refused instead.
    with pytest.raises(SpecError, match="invalid baseline_hazard"):
        build(link="cox", baseline_hazard={30: 0.02, 60: 0.01})
    with pytest.raises(SpecError, match="invalid baseline_hazard"):
        build(link="cox", baseline_hazard={0: 0.01})
    with pytest.raises(SpecError, match="invalid baseline_hazard"):
        build(link="cox", baseline_hazard={30: -0.01})
    assert build(link="cox", baseline_hazard={30: 0.01}).outcome_type == "survival"


def test_a_model_from_coefficients_cannot_be_fitted(data: pg.PredictionData) -> None:
    model = pg.Model.from_coefficients(PROBLEM, COVARIATES, coefficients={"nsaid": 1.0})
    with pytest.raises(SpecError, match="cannot be fitted"):
        pg.fit(model.estimator, data)


# --- saving and loading ------------------------------------------------------------------


def test_save_and_load_give_identical_risks_and_data_files_only(
    data: pg.PredictionData, tmp_path: Path
) -> None:
    model = pg.Model.from_coefficients(
        PROBLEM,
        COVARIATES,
        coefficients=_weights(data),
        risk_by_score={0: 0.01, 1: 0.05, 3: 0.2},
    )
    model.save(tmp_path / "m")
    loaded = pg.Model.load(tmp_path / "m")
    before = pg.predict(model, data).to_arrow().column("risk").to_numpy()
    after = pg.predict(loaded, data).to_arrow().column("risk").to_numpy()
    assert np.array_equal(before, after)
    assert loaded.estimator == model.estimator
    assert loaded.importance is not None and model.importance is not None
    assert loaded.importance.equals(model.importance)
    assert loaded.provenance.spec_hash == model.provenance.spec_hash
    files = sorted(str(p.relative_to(tmp_path / "m")) for p in (tmp_path / "m").rglob("*"))
    assert all(f.endswith((".json", ".parquet")) or f == "estimator" for f in files), files
    header = json.loads((tmp_path / "m" / "model.json").read_text())
    assert header["estimator"] == {"type": "prognos.FromCoefficients", "link": "points"}
    saved = json.loads((tmp_path / "m" / "estimator" / "estimator.json").read_text())
    assert saved["risk_by_score"] == [[0.0, 0.01], [1.0, 0.05], [3.0, 0.2]]
    development = json.loads((tmp_path / "m" / "development.json").read_text())
    assert development["n"] == 0 and development["n_outcomes"] is None
    assert development["attrition"] == [] and development["performance"] is None
    assert loaded.development.performance is None
    assert "from coefficients, link points" in str(loaded)


def test_a_recalibrated_model_from_coefficients(data: pg.PredictionData, tmp_path: Path) -> None:
    model = pg.Model.from_coefficients(
        PROBLEM, COVARIATES, coefficients=_weights(data), intercept=-2.0
    )
    recalibrated = model._recalibrated(method="slope", intercept=0.3, slope=0.6, source=None)
    before = pg.predict(model, data).to_arrow().column("risk").to_numpy()
    after = pg.predict(recalibrated, data).to_arrow().column("risk").to_numpy()
    assert np.allclose(after, adjusted_risk(before, 0.3, 0.6), atol=1e-15)
    recalibrated.save(tmp_path / "r")
    again = pg.predict(pg.Model.load(tmp_path / "r"), data).to_arrow().column("risk").to_numpy()
    assert np.array_equal(again, after)


# --- the windows check with a time-at-risk from day 0 ----------------------------------


def test_a_window_on_the_index_day_is_refused_with_a_time_at_risk_from_day_0() -> None:
    day0 = dataclasses.replace(PROBLEM, time_at_risk=pg.TimeAtRisk(0, 30))
    on_index = Covariates([CohortPresence(cohorts=[pg.Cohort(4)], window=Window(None, 0))])
    with pytest.raises(SpecError, match="overlaps the time-at-risk, which starts on day 0"):
        pg.Model.from_coefficients(
            day0, on_index, coefficients={("cohort (any time before, to day 0)", 4): 1.0}
        )
    # A window that ends the day before is allowed; the one horizon is the 31 days at risk.
    before = Covariates([CohortPresence(cohorts=[pg.Cohort(4)], name="c")])
    model = pg.Model.from_coefficients(day0, before, coefficients={"c": 1.0})
    assert tuple(model.horizons) == (31,)


# --- acceptance scenario P5: an RCRI-shaped points score on Eunomia ---------------------

RCRI_CONDITIONS = (372328, 28060, 81151, 378001, 4283893, 257012)
"""Six conditions of Eunomia that stand in for the six RCRI items, as cohorts 101 to 106."""
RCRI_RISK = {0: 0.004, 1: 0.009, 2: 0.07, 3: 0.11}
P5 = pg.Problem(
    target=pg.Cohort(1),
    outcome=pg.Cohort(3),
    time_at_risk=pg.TimeAtRisk(0, 30),
    incomplete_follow_up="keep",
)
P5_COVARIATES = Covariates(
    [
        CohortPresence(
            cohorts=[pg.Cohort(100 + k, name=f"item {k}") for k in range(1, 7)],
            window=Window(None, -1),
            name="rcri",
        )
    ]
)


@pytest.fixture(scope="module")
def p5_file(eunomia_file: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A copy of Eunomia with six item cohorts, and item 6 also on some index dates."""
    copy = tmp_path_factory.mktemp("p5") / "eunomia.duckdb"
    shutil.copy(eunomia_file, copy)
    cdm = pg.connect(copy, work_schema="main")
    try:
        for k, concept in enumerate(RCRI_CONDITIONS, start=1):
            cdm._adapter.execute(
                "INSERT INTO cohort (cohort_definition_id, subject_id, cohort_start_date, "
                f"cohort_end_date) SELECT {100 + k}, person_id, condition_start_date, "
                f"condition_start_date FROM condition_occurrence "
                f"WHERE condition_concept_id = {concept}"
            )
        # An item recorded on the index date itself: day 0 is in the time-at-risk, so the
        # covariate window ends on day -1 and this entry must not count.
        cdm._adapter.execute(
            "INSERT INTO cohort (cohort_definition_id, subject_id, cohort_start_date, "
            "cohort_end_date) SELECT 106, subject_id, cohort_start_date, cohort_start_date "
            "FROM cohort WHERE cohort_definition_id = 1 AND subject_id % 3 = 0"
        )
    finally:
        cdm.close()
    return copy


@pytest.fixture
def p5_cdm(p5_file: Path) -> Iterator[pg.CdmDatabase]:
    cdm = pg.connect(p5_file)
    try:
        yield cdm
    finally:
        cdm.close()


def _rcri() -> pg.Model:
    return pg.Model.from_coefficients(
        P5,
        P5_COVARIATES,
        coefficients={("rcri", 100 + k): 1 for k in range(1, 7)},
        risk_by_score=RCRI_RISK,
    )


def _hand_scores(cdm: pg.CdmDatabase) -> dict[tuple[int, object], int]:
    """The score of every target entry, counted in SQL from the cohort table."""
    table = cdm._adapter.fetch_arrow(
        "SELECT t.subject_id AS person_id, t.cohort_start_date AS index_date, "
        "COUNT(DISTINCT g.cohort_definition_id) AS score FROM cohort t "
        "LEFT JOIN cohort g ON g.subject_id = t.subject_id "
        "AND g.cohort_definition_id BETWEEN 101 AND 106 "
        "AND g.cohort_start_date < t.cohort_start_date "
        "WHERE t.cohort_definition_id = 1 GROUP BY 1, 2"
    )
    return {
        (int(p), d): int(s)
        for p, d, s in zip(
            table.column("person_id").to_pylist(),
            table.column("index_date").to_pylist(),
            table.column("score").to_pylist(),
            strict=True,
        )
    }


def _risk_of(score: int) -> float:
    return RCRI_RISK[min(score, 3)]


def test_p5_rcri_points_score_on_eunomia(p5_cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    model = _rcri()
    data = pg.extract(P5, p5_cdm, covariates=model.covariates)
    predictions = pg.predict(model, data)
    table = predictions.to_arrow()
    scores = _hand_scores(p5_cdm)
    keys = list(
        zip(
            table.column("person_id").to_pylist(),
            table.column("index_date").to_pylist(),
            strict=True,
        )
    )
    expected = np.array([_risk_of(scores[k]) for k in keys])
    risk = table.column("risk").to_numpy()
    assert np.array_equal(risk, expected)
    # The score spreads over the table, including above its highest key.
    assert {scores[k] for k in keys} >= {0, 1, 2, 3, 4}

    # Item 6 entries on the index date exist, and the hand score above left them out, as
    # the window (ending on day -1) must.
    on_index_day = p5_cdm._adapter.fetch_arrow(
        "SELECT COUNT(*) AS n FROM cohort t JOIN cohort g ON g.subject_id = t.subject_id "
        "AND g.cohort_definition_id = 106 AND g.cohort_start_date = t.cohort_start_date "
        "WHERE t.cohort_definition_id = 1"
    )
    assert on_index_day.column("n").to_pylist()[0] > 0

    # Saved and loaded: identical risks.
    model.save(tmp_path / "rcri")
    loaded = pg.Model.load(tmp_path / "rcri")
    assert np.array_equal(pg.predict(loaded, data).to_arrow().column("risk").to_numpy(), risk)

    # Evaluated like any other model.
    evaluation = pg.evaluate(predictions)
    outcome = np.asarray(table.column("outcome").to_numpy(zero_copy_only=False), dtype=float)
    assert evaluation.n == table.num_rows and evaluation.n_outcomes == int(outcome.sum())
    brier = float(np.mean((risk - outcome) ** 2))
    assert math.isclose(evaluation.metric("brier").value, brier, rel_tol=1e-9)


def test_p5_with_a_day0_time_at_risk_refuses_a_window_ending_on_day_0(
    p5_cdm: pg.CdmDatabase,
) -> None:
    on_index = Covariates(
        [CohortPresence(cohorts=[pg.Cohort(101)], window=Window(None, 0), name="item")]
    )
    with pytest.raises(SpecError, match="starts on day 0"):
        pg.Model.from_coefficients(P5, on_index, coefficients={"item": 1})
    statements = len(p5_cdm._adapter.statements)
    with pytest.raises(SpecError, match="starts on day 0"), warnings.catch_warnings():
        pg.extract(P5, p5_cdm, covariates=on_index)
    # Refused before any query.
    assert len(p5_cdm._adapter.statements) == statements


def test_readable_demographic_string_subkeys_match_integer_keys() -> None:
    years_cov = Covariates(
        [
            Demographics(
                age="years",
                sex=True,
                race=True,
                ethnicity=True,
                index_month=True,
                index_year=True,
                name="demo",
            )
        ]
    )
    readable_years = pg.Model.from_coefficients(
        PROBLEM,
        years_cov,
        coefficients={
            ("demo", "age"): 0.04,
            ("demo", "sex:female"): -0.3,
            ("demo", "male"): 0.2,
            ("demo", "month:3"): 0.1,
            ("demo", "year:2020"): 0.05,
            ("demo", "race:8527"): 0.15,
            ("demo", "ethnicity:38003563"): -0.25,
        },
    )
    legacy_no_eth = pg.Model.from_coefficients(
        PROBLEM,
        Covariates(
            [
                Demographics(
                    age="years",
                    sex=True,
                    race=True,
                    ethnicity=False,
                    index_month=True,
                    index_year=True,
                    name="demo",
                )
            ]
        ),
        coefficients={
            ("demo", -1): 0.04,
            ("demo", 8532): -0.3,
            ("demo", 8507): 0.2,
            ("demo", -203): 0.1,
            ("demo", -2020): 0.05,
            ("demo", 8527): 0.15,
        },
    )
    by_id = {
        r["concept_id"]: (r["covariate_id"], r["value"])
        for r in readable_years.importance.to_pylist()
    }
    legacy_by_id = {
        r["concept_id"]: (r["covariate_id"], r["value"])
        for r in legacy_no_eth.importance.to_pylist()
    }
    for cid in (-1, 8532, 8507, -203, -2020, 8527):
        assert by_id[cid] == legacy_by_id[cid]
    assert 38003563 in by_id

    groups_cov = Covariates([Demographics(age="five_year_groups", name="demo")])
    m_group_str = pg.Model.from_coefficients(
        PROBLEM, groups_cov, coefficients={("demo", "age:65-69"): 0.5}
    )
    m_group_int = pg.Model.from_coefficients(
        PROBLEM, groups_cov, coefficients={("demo", -113): 0.5}
    )
    assert m_group_str.importance.equals(m_group_int.importance)

    # Ambiguous integer when both race and ethnicity are True is still rejected.
    with pytest.raises(SpecError, match="race and ethnicity"):
        pg.Model.from_coefficients(PROBLEM, years_cov, coefficients={("demo", 8527): 0.1})
    # Duplicate alias for same covariate is rejected.
    with pytest.raises(SpecError, match="same covariate"):
        pg.Model.from_coefficients(
            PROBLEM, years_cov, coefficients={("demo", "female"): 0.1, ("demo", 8532): 0.2}
        )
    # Invalid demographic strings are rejected.
    for bad in ("age:60-69", "month:13", "sex:unknown", "year:900"):
        with pytest.raises(SpecError):
            pg.Model.from_coefficients(PROBLEM, groups_cov, coefficients={("demo", bad): 0.1})


def test_cohort_presence_string_subkeys_and_errors() -> None:
    cov = Covariates(
        [
            CohortPresence(
                cohorts=[pg.Cohort(11, name="Drug A"), pg.Cohort(12, name="Drug B")],
                name="drugs",
            )
        ]
    )
    by_name = pg.Model.from_coefficients(
        PROBLEM, cov, coefficients={("drugs", "Drug A"): 0.5, ("drugs", "drug b"): 0.7}
    )
    by_id = pg.Model.from_coefficients(
        PROBLEM, cov, coefficients={("drugs", 11): 0.5, ("drugs", 12): 0.7}
    )
    assert by_name.importance.equals(by_id.importance)

    with pytest.raises(SpecError, match="no cohort named"):
        pg.Model.from_coefficients(PROBLEM, cov, coefficients={("drugs", "Missing"): 0.5})

    dup_cov = Covariates(
        [
            CohortPresence(
                cohorts=[pg.Cohort(11, name="Dup"), pg.Cohort(12, name="Dup")],
                name="drugs",
            )
        ]
    )
    with pytest.raises(SpecError, match="multiple cohorts"):
        pg.Model.from_coefficients(PROBLEM, dup_cov, coefficients={("drugs", "Dup"): 0.5})


def test_from_coefficients_horizons_option() -> None:
    cov = Covariates([Demographics(age="years", name="demo")])
    coeffs = {("demo", "age"): 0.05}
    hazard = {100: 0.01, 200: 0.02}

    default_cox = pg.Model.from_coefficients(
        PROBLEM, cov, coefficients=coeffs, link="cox", baseline_hazard=hazard
    )
    assert tuple(default_cox.horizons) == (365,)

    custom_cox = pg.Model.from_coefficients(
        PROBLEM,
        cov,
        coefficients=coeffs,
        link="cox",
        baseline_hazard=hazard,
        horizons=[180, 90],
    )
    assert tuple(custom_cox.horizons) == (90, 180)

    with pytest.raises(DataError, match="beyond"):
        pg.Model.from_coefficients(
            PROBLEM,
            cov,
            coefficients=coeffs,
            link="cox",
            baseline_hazard=hazard,
            horizons=[250],
        )
    with pytest.raises(DataError, match="outside the time-at-risk"):
        pg.Model.from_coefficients(
            PROBLEM,
            cov,
            coefficients=coeffs,
            link="cox",
            baseline_hazard={100: 0.01, 500: 0.05},
            horizons=[400],
        )
    with pytest.raises(SpecError, match="binary model was given other horizons"):
        pg.Model.from_coefficients(PROBLEM, cov, coefficients=coeffs, horizons=[180])


def test_from_coefficients_refuses_mismatched_link_and_corrupt_files(tmp_path: Path) -> None:
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    cov = Covariates([Demographics(age="years", name="demo")])
    coeffs = {("demo", "age"): 0.05}
    logistic = pg.Model.from_coefficients(PROBLEM, cov, coefficients=coeffs, link="logistic")
    cox = pg.Model.from_coefficients(
        PROBLEM, cov, coefficients=coeffs, link="cox", baseline_hazard={100: 0.01}
    )

    cox_dir = tmp_path / "cox_bad_link"
    cox.save(cox_dir, min_cell_count=0)
    est_json = cox_dir / "estimator" / "estimator.json"
    header = json.loads(est_json.read_text())
    header["link"] = "logistic"
    est_json.write_text(json.dumps(header))
    with pytest.raises(DataError):
        pg.Model.load(cox_dir)

    log_dir = tmp_path / "log_null_coef"
    logistic.save(log_dir, min_cell_count=0)
    pq.write_table(
        pa.table(
            {
                "covariate_id": pa.array([0], pa.int64()),
                "coefficient": pa.array([None], pa.float64()),
            }
        ),
        log_dir / "estimator" / "coefficients.parquet",
    )
    with pytest.raises(DataError):
        pg.Model.load(log_dir)
