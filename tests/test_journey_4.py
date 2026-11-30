"""Journey 4 and acceptance scenario P5: a published score validated at another site.

The coordinator has an RCRI-shaped points score, built from coefficients, whose items are
cohorts 101 to 106 and whose target and outcome are cohorts 1 and 3. The site has the
same cohorts under its own ids (target 10, outcome 11, items 201 to 206) and nothing
under the coordinator's ids. The site analyst loads the model, validates it,
recalibrates it, saves the recalibrated model and applies it to new people, as
``design/journeys.md`` writes it.
"""

from __future__ import annotations

import shutil
import warnings
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

import prognos as pg
from prognos._errors import CohortError, DataError
from prognos._metrics import adjusted_risk
from prognos.covariates import CohortPresence, Covariates, Window

CONDITIONS = (372328, 28060, 81151, 378001, 4283893, 257012)
RISK = {0: 0.004, 1: 0.009, 2: 0.07, 3: 0.11}
PROBLEM = pg.Problem(
    target=pg.Cohort(1, name="Surgery"),
    outcome=pg.Cohort(3, name="MACE"),
    time_at_risk=pg.TimeAtRisk(0, 30),
    incomplete_follow_up="keep",
)
COVARIATES = Covariates(
    [
        CohortPresence(
            cohorts=[pg.Cohort(100 + k, name=f"item {k}") for k in range(1, 7)],
            window=Window(None, -1),
            name="rcri",
        )
    ]
)
SITE_ITEMS = {100 + k: pg.Cohort(200 + k) for k in range(1, 7)}


@pytest.fixture(scope="module")
def model_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """What the coordinator sends: a folder of data files, made without any database."""
    model = pg.Model.from_coefficients(
        PROBLEM,
        COVARIATES,
        coefficients={("rcri", 100 + k): 1 for k in range(1, 7)},
        risk_by_score=RISK,
    )
    folder = tmp_path_factory.mktemp("coordinator") / "rcri_model"
    model.save(folder)
    return folder


@pytest.fixture(scope="module")
def site_file(eunomia_file: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A copy of Eunomia that numbers its cohorts its own way."""
    copy = tmp_path_factory.mktemp("site") / "site_a.duckdb"
    shutil.copy(eunomia_file, copy)
    cdm = pg.connect(copy, work_schema="main")
    try:
        run = cdm._adapter.execute
        for k, concept in enumerate(CONDITIONS, start=1):
            run(
                "INSERT INTO cohort (cohort_definition_id, subject_id, cohort_start_date, "
                f"cohort_end_date) SELECT {200 + k}, person_id, condition_start_date, "
                f"condition_start_date FROM condition_occurrence "
                f"WHERE condition_concept_id = {concept}"
            )
        # Target 1 becomes 10, outcome 3 becomes 11, and cohort 2 (other people) is 12,
        # the people whose outcome is not known yet. Nothing is left under the
        # coordinator's ids, so a result can only come through the site's own cohorts.
        run("UPDATE cohort SET cohort_definition_id = 10 WHERE cohort_definition_id = 1")
        run("UPDATE cohort SET cohort_definition_id = 11 WHERE cohort_definition_id = 3")
        run("UPDATE cohort SET cohort_definition_id = 12 WHERE cohort_definition_id = 2")
        run("DELETE FROM cohort WHERE cohort_definition_id < 10")
    finally:
        cdm.close()
    return copy


@pytest.fixture
def cdm(site_file: Path) -> Iterator[pg.CdmDatabase]:
    database = pg.connect(site_file, name="site_a")
    try:
        yield database
    finally:
        database.close()


def _hand_risks(cdm: pg.CdmDatabase, target: int) -> dict[tuple[int, object], float]:
    """The risk of every entry of a target cohort, from a score counted in SQL."""
    table = cdm._adapter.fetch_arrow(
        "SELECT t.subject_id AS person_id, t.cohort_start_date AS index_date, "
        "COUNT(DISTINCT g.cohort_definition_id) AS score FROM cohort t "
        "LEFT JOIN cohort g ON g.subject_id = t.subject_id "
        "AND g.cohort_definition_id BETWEEN 201 AND 206 "
        "AND g.cohort_start_date < t.cohort_start_date "
        f"WHERE t.cohort_definition_id = {target} GROUP BY 1, 2"
    )
    return {
        (int(person), date): RISK[min(int(score), 3)]
        for person, date, score in zip(
            table.column("person_id").to_pylist(),
            table.column("index_date").to_pylist(),
            table.column("score").to_pylist(),
            strict=True,
        )
    }


def _risks(predictions: pg.Predictions) -> dict[tuple[int, object], float]:
    table = predictions.to_arrow()
    return dict(
        zip(
            zip(
                table.column("person_id").to_pylist(),
                table.column("index_date").to_pylist(),
                strict=True,
            ),
            table.column("risk").to_pylist(),
            strict=True,
        )
    )


@pytest.mark.slow
def test_the_site_analyst_validates_recalibrates_and_applies_a_published_score(
    cdm: pg.CdmDatabase, model_folder: Path, tmp_path: Path
) -> None:
    model = pg.Model.load(model_folder)

    # Without the site's cohorts the model's own ids are looked for, and are not there.
    with pytest.raises(CohortError, match="target cohort is missing or empty"):
        pg.validate(model, cdm)

    validation = pg.validate(
        model, cdm, target=pg.Cohort(10), outcome=pg.Cohort(11), cohorts=SITE_ITEMS
    )

    # The problem is the model's, applied to this site's cohorts.
    assert validation.problem.target == pg.Cohort(10)
    assert validation.problem.time_at_risk == PROBLEM.time_at_risk
    assert validation.same_source_as_development is False
    steps = validation.attrition.to_arrow()
    assert steps.column("entries").to_pylist()[-1] == validation.evaluation.n

    # Every person's risk is the published table applied to a score counted by hand in
    # the site's own cohorts.
    by_hand = _hand_risks(cdm, 10)
    risks = _risks(validation.predictions)
    assert len(risks) == validation.evaluation.n > 1000
    assert all(risks[key] == by_hand[key] for key in risks)
    assert len(set(risks.values())) == 4

    # Coverage lists the six items under the model's ids and names. The model was built
    # from coefficients, so there is no development mean to compare with.
    coverage = validation.coverage.to_pylist()
    assert sorted(row["concept_id"] for row in coverage) == [101, 102, 103, 104, 105, 106]
    assert {row["status"] for row in coverage} == {"present"}
    assert all(row["development_mean"] is None for row in coverage)
    assert all(0 < row["validation_mean"] < 1 for row in coverage)
    assert {row["name"].split(":")[-1].strip() for row in coverage} >= {"item 1", "item 6"}

    evaluation = validation.evaluation
    assert evaluation.label == "validation"
    assert 0 < evaluation.n_outcomes < evaluation.n
    assert 0.0 <= evaluation.metric("auroc").value <= 1.0
    ratio = evaluation.metric("observed_expected_ratio")
    outcome = validation.predictions.to_arrow().column("outcome").to_numpy(zero_copy_only=False)
    assert ratio.value == pytest.approx(outcome.sum() / sum(risks.values()), rel=1e-9)

    # The diagnostics are those of a validation: nothing asks whether there are enough
    # outcomes to fit a model, and one check asks whether there are enough to validate.
    checks = {check.id: check for check in validation.diagnostics.checks}
    assert "sample_size.events_per_parameter" not in checks
    enough = checks["sample_size.validation_outcomes"]
    # Between 100 and 200 outcomes: enough to validate, with wide intervals.
    assert 100 <= evaluation.n_outcomes < 200 and enough.status == "warn"
    assert f"{evaluation.n_outcomes} entries with the outcome" in enough.message

    # Recalibration: the estimate is cross-fitted, the model is the published score
    # followed by one straight line on the logit scale.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # few outcomes in Eunomia: the slope warning
        recalibration = pg.recalibrate(validation, method="slope")
    assert recalibration.evaluation.label == "recalibrated"
    slope = recalibration.evaluation.metric("calibration_slope")
    assert slope.lower < slope.value < slope.upper
    recalibration.model.save(tmp_path / "rcri_model_site_a")

    site_model = pg.Model.load(tmp_path / "rcri_model_site_a")
    again = pg.validate(
        site_model, cdm, target=pg.Cohort(10), outcome=pg.Cohort(11), cohorts=SITE_ITEMS
    )
    parameters = recalibration.parameters
    expected = adjusted_risk(
        np.array([risks[key] for key in risks]), parameters["intercept"], parameters["slope"]
    )
    recalibrated = _risks(again.predictions)
    assert np.allclose([recalibrated[key] for key in risks], expected, atol=1e-12)
    # Apparent, on the data it was fitted on: observed equals expected.
    assert again.evaluation.metric("observed_expected_ratio").value == pytest.approx(1.0, abs=1e-6)
    # The model was recalibrated on this database, so validating it here again is not an
    # external validation: its calibration was fitted on these people (review finding
    # T2). The published score itself, validated above, was external.
    assert again.same_source_as_development is True

    # The same model applied to people whose outcome is not known yet.
    new = pg.predict(
        site_model, cdm, target=pg.Cohort(12), outcome=pg.Cohort(11), cohorts=SITE_ITEMS
    )
    assert new.has_outcomes is False and new.label == "new"
    assert new.attrition is not None
    new_by_hand = _hand_risks(cdm, 12)
    new_risks = _risks(new)
    assert len(new_risks) > 500
    expected_new = adjusted_risk(
        np.array([new_by_hand[key] for key in new_risks]),
        parameters["intercept"],
        parameters["slope"],
    )
    assert np.allclose(list(new_risks.values()), expected_new, atol=1e-12)
    with pytest.raises(DataError):
        pg.evaluate(new)
