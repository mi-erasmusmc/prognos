"""Population parity with R PatientLevelPrediction, from R's own fixtures (no database).

The inputs are R's ``getPlpData`` cohort rows and outcomes; the expected output is R's
``createStudyPopulation`` result with the settings in ``population_settings.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from prognos._db.population import label
from prognos._problem import Cohort, Problem, TimeAtRisk

FIXTURES = Path(__file__).parent / "fixtures/eunomia-p1a"


def problem_from_r_settings(settings: dict[str, Any]) -> Problem:
    anchors = {"cohort start": "cohort_start", "cohort end": "cohort_end"}
    lookback = int(settings["priorOutcomeLookback"])
    return Problem(
        target=Cohort(1),
        outcome=Cohort(3),
        time_at_risk=TimeAtRisk(
            int(settings["riskWindowStart"]),
            int(settings["riskWindowEnd"]),
            start_anchor=anchors[settings["startAnchor"]],  # type: ignore[arg-type]
            end_anchor=anchors[settings["endAnchor"]],  # type: ignore[arg-type]
        ),
        first_entry_only=bool(settings["firstExposureOnly"]),
        min_prior_observation=int(settings["washoutPeriod"]),
        prior_outcome="exclude" if settings["removeSubjectsWithPriorOutcome"] else "keep",
        prior_outcome_lookback=lookback,
        incomplete_follow_up="drop_non_outcomes" if settings["requireTimeAtRisk"] else "keep",
    )


def cohort_rows_from_r() -> pa.Table:
    r = pq.read_table(FIXTURES / "plpdata_cohorts.parquet")
    gender = r.column("gender").to_pylist()
    sex = ["male" if g == 8507 else "female" if g == 8532 else "unknown" for g in gender]
    return pa.table(
        {
            "row_id": r.column("rowId").cast(pa.int64()),
            "person_id": r.column("subjectId").cast(pa.int64()),
            "index_date": r.column("cohortStartDate"),
            "days_to_cohort_end": r.column("daysToCohortEnd").cast(pa.int32()),
            "days_from_obs_start": r.column("daysFromObsStart").cast(pa.int32()),
            "days_to_obs_end": r.column("daysToObsEnd").cast(pa.int32()),
            "age": r.column("ageYear").cast(pa.int16()),
            "sex": pa.array(sex),
            "race": pa.nulls(r.num_rows, pa.string()),
            "ethnicity": pa.nulls(r.num_rows, pa.string()),
        }
    )


def outcomes_from_r() -> pa.Table:
    r = pq.read_table(FIXTURES / "plpdata_outcomes.parquet")
    return pa.table(
        {
            "row_id": r.column("rowId").cast(pa.int64()),
            "days_to_outcome": r.column("daysToEvent").cast(pa.int32()),
        }
    )


@pytest.fixture(scope="module")
def binary_problem() -> Problem:
    settings = json.loads((FIXTURES / "population_settings.json").read_text())["binary"]
    # R keeps non-outcome rows with at least minTimeAtRisk days; prognos' rule is
    # "the whole window observed". With minTimeAtRisk = 364 these differ only for a
    # row with exactly 364 days, which the fixture checks below has none of.
    assert settings["minTimeAtRisk"] == 364
    return problem_from_r_settings(settings)


def test_population_matches_r_binary_population_row_by_row(binary_problem: Problem) -> None:
    labelled = label(cohort_rows_from_r(), outcomes_from_r(), binary_problem)
    expected = pq.read_table(FIXTURES / "population_binary.parquet").sort_by("rowId")
    ours = labelled.population
    assert ours.num_rows == expected.num_rows
    assert labelled.cohort_row_ids.tolist() == expected.column("rowId").cast(pa.int64()).to_pylist()
    assert ours.column("person_id").to_pylist() == (
        expected.column("subjectId").cast(pa.int64()).to_pylist()
    )
    assert ours.column("index_date").to_pylist() == expected.column("cohortStartDate").to_pylist()
    assert ours.column("outcome").to_pylist() == [
        count > 0 for count in expected.column("outcomeCount").to_pylist()
    ]
    expected_days = [
        int(d) if count > 0 else None
        for d, count in zip(
            expected.column("daysToEvent").to_pylist(),
            expected.column("outcomeCount").to_pylist(),
            strict=True,
        )
    ]
    assert ours.column("days_to_outcome").to_pylist() == expected_days
    assert ours.column("days_at_risk").to_pylist() == (
        expected.column("survivalTime").cast(pa.int32()).to_pylist()
    )
    # R's timeAtRisk is the observed part of the window; complete means the whole window.
    window = binary_problem.time_at_risk.end - binary_problem.time_at_risk.start + 1
    assert ours.column("follow_up_complete").to_pylist() == [
        t == window for t in expected.column("timeAtRisk").to_pylist()
    ]
    assert ours.column("days_of_prior_observation").to_pylist() == (
        expected.column("daysFromObsStart").cast(pa.int32()).to_pylist()
    )
    assert ours.column("age").to_pylist() == expected.column("ageYear").cast(pa.int16()).to_pylist()


def test_fixture_has_no_row_where_r_and_prognos_follow_up_rules_differ() -> None:
    expected = pq.read_table(FIXTURES / "population_binary.parquet")
    no_outcome = pc.equal(expected.column("outcomeCount"), 0)
    short = pc.less(expected.column("timeAtRisk"), 365)
    assert pc.sum(pc.and_(no_outcome, short).cast(pa.int64())).as_py() in (0, None)


def test_attrition_matches_r_binary_attrition(binary_problem: Problem) -> None:
    labelled = label(cohort_rows_from_r(), outcomes_from_r(), binary_problem)
    steps = {s.step: s for s in labelled.steps}
    r_rows = pq.read_table(FIXTURES / "attrition_binary.parquet").to_pylist()
    r_by_description = {row["description"]: row for row in r_rows}
    pairs = {
        "Original cohorts": "target_cohort",
        "Initial plpData cohort or population": "min_prior_observation",
        "No prior outcome": "outcome_before_risk",
        "Removing non-outcome subjects with insufficient time at risk (if any)": (
            "incomplete_follow_up"
        ),
    }
    assert set(pairs) == set(r_by_description)
    for description, step in pairs.items():
        r = r_by_description[description]
        ours = steps[step]
        assert (ours.entries, ours.persons, ours.outcomes) == (
            r["targetCount"],
            r["uniquePeople"],
            r["outcomes"],
        ), step


def test_population_matches_r_cox_population_with_follow_up_rule_keep() -> None:
    settings = json.loads((FIXTURES / "population_settings.json").read_text())["cox"]
    problem = problem_from_r_settings(settings)
    assert problem.incomplete_follow_up == "keep"
    labelled = label(cohort_rows_from_r(), outcomes_from_r(), problem)
    expected = pq.read_table(FIXTURES / "population_cox.parquet").sort_by("rowId")
    ours = labelled.population
    assert labelled.cohort_row_ids.tolist() == expected.column("rowId").cast(pa.int64()).to_pylist()
    assert ours.column("outcome").to_pylist() == [
        count > 0 for count in expected.column("outcomeCount").to_pylist()
    ]
    assert ours.column("days_at_risk").to_pylist() == (
        expected.column("survivalTime").cast(pa.int32()).to_pylist()
    )
    steps = {s.step: s for s in labelled.steps}
    r_rows = pq.read_table(FIXTURES / "attrition_cox.parquet").to_pylist()
    last = next(r for r in r_rows if r["description"].startswith("Removing subjects with no time"))
    assert (steps["time_at_risk"].entries, steps["time_at_risk"].outcomes) == (
        last["targetCount"],
        last["outcomes"],
    )
