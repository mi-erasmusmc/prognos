"""Predicting for people whose outcome is not known, straight from a database (ADR 0021)."""

from __future__ import annotations

import dataclasses
import shutil
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import prognos as pg
from prognos._db.population import label, select_new
from prognos._errors import CohortError, DataError, SpecError
from prognos._metrics import adjusted_risk
from prognos.covariates import CohortPresence, Covariates, Demographics, Window
from tests import test_population as population_tests

PROBLEM = pg.Problem(
    target=pg.Cohort(1),
    outcome=pg.Cohort(3),
    time_at_risk=pg.TimeAtRisk(1, 365),
    incomplete_follow_up="drop",
)
COVARIATES = Covariates(
    [
        Demographics(age="years", name="demo"),
        CohortPresence(cohorts=[pg.Cohort(2), pg.Cohort(4)], window=Window(None, 0), name="c"),
    ]
)
WEIGHTS: dict[str | tuple[str, int], float] = {
    ("demo", -1): 0.04,
    ("demo", 8507): 0.3,
    ("c", 2): 0.5,
    ("c", 4): -0.4,
}


def _model(problem: pg.Problem = PROBLEM, covariates: Covariates = COVARIATES) -> pg.Model:
    return pg.Model.from_coefficients(problem, covariates, coefficients=WEIGHTS, intercept=-3.0)


def _by_entry(predictions: pg.Predictions) -> dict[tuple[int, object], float]:
    table = predictions.to_arrow()
    return {
        (int(p), d): float(r)
        for p, d, r in zip(
            table.column("person_id").to_pylist(),
            table.column("index_date").to_pylist(),
            table.column("risk").to_pylist(),
            strict=True,
        )
    }


def _check_same_risks_as_extracted_data(model: pg.Model, cdm: pg.CdmDatabase) -> None:
    new = pg.predict(model, cdm, outcome=pg.Cohort(3))
    data = pg.extract(model.problem, cdm, covariates=model.covariates)
    # Labelled "train": a fitted model was fitted on these rows; the label changes no risk.
    known = _by_entry(pg.predict(model, data, label="train"))
    fresh = _by_entry(new)
    # Every entry of the labelled population is among the new people (they pass fewer
    # rules), and its risk is the same, entry by entry.
    assert set(known) <= set(fresh)
    assert len(fresh) > len(known)
    assert all(fresh[key] == known[key] for key in known)
    assert len(set(known.values())) > 10


# --- the result --------------------------------------------------------------------------


def test_risks_equal_those_of_an_extraction_entry_by_entry(cdm: pg.CdmDatabase) -> None:
    _check_same_risks_as_extracted_data(_model(), cdm)


@pytest.mark.cyclops
def test_a_fitted_model_replays_its_preprocessing_for_new_people(cdm: pg.CdmDatabase) -> None:
    pytest.importorskip("cyclops")
    data = pg.extract(PROBLEM, cdm, covariates=COVARIATES)
    model = pg.fit(pg.LogisticRegression(penalty="ridge", variance=1.0), data)
    assert model.preprocessing  # the default steps, replayed for the new people
    _check_same_risks_as_extracted_data(model, cdm)


def test_new_predictions_have_no_outcomes_and_cannot_be_evaluated(cdm: pg.CdmDatabase) -> None:
    predictions = pg.predict(_model(), cdm)
    table = predictions.to_arrow()
    assert predictions.label == "new" and not predictions.has_outcomes
    assert table.column("outcome").null_count == table.num_rows
    assert table.column("days_at_risk").null_count == table.num_rows
    with pytest.raises(DataError):
        pg.evaluate(predictions)


def test_the_attrition_says_what_was_applied(cdm: pg.CdmDatabase) -> None:
    model = _model()
    data = pg.extract(PROBLEM, cdm, covariates=COVARIATES)
    labelled = {s.step: s for s in data.attrition.steps}
    for outcome in (None, pg.Cohort(3)):
        predictions = pg.predict(model, cdm, outcome=outcome)
        attrition = predictions.attrition
        assert attrition is not None
        steps = {s.step: s for s in attrition.steps}
        assert list(steps) == [s.step for s in data.attrition.steps]
        # The rules without follow-up give the counts the labelled extraction gives.
        for step in (
            "target_cohort",
            "in_observation",
            "first_entry_only",
            "min_prior_observation",
        ):
            assert (steps[step].entries, steps[step].persons) == (
                labelled[step].entries,
                labelled[step].persons,
            )
        for step in ("outcome_before_risk", "time_at_risk", "incomplete_follow_up"):
            assert steps[step].description.startswith("Not applied")
            assert steps[step].removed_entries == 0
        assert all(s.outcomes is None for s in attrition.steps)
        prior = steps["prior_outcome"]
        if outcome is None:
            assert prior.description.startswith("Not applied: no outcome cohort was given")
        else:
            assert prior.entries == labelled["prior_outcome"].entries
        assert steps["incomplete_follow_up"].entries == predictions.to_arrow().num_rows


def test_the_target_defaults_to_the_models_own(cdm: pg.CdmDatabase) -> None:
    model = _model()
    default = pg.predict(model, cdm).to_arrow()
    explicit = pg.predict(model, cdm, target=pg.Cohort(1)).to_arrow()
    assert default.equals(explicit)
    other = pg.predict(model, cdm, target=pg.Cohort(4)).to_arrow()
    assert other.num_rows != default.num_rows


def test_cohorts_map_the_models_cohorts_to_local_ones(cdm: pg.CdmDatabase) -> None:
    # The model knows its target as 9001 and its covariate cohorts as 9002 and 9004.
    theirs = Covariates(
        [
            Demographics(age="years", name="demo"),
            CohortPresence(
                cohorts=[pg.Cohort(9002), pg.Cohort(9004)], window=Window(None, 0), name="c"
            ),
        ]
    )
    remote = pg.Model.from_coefficients(
        dataclasses.replace(PROBLEM, target=pg.Cohort(9001), outcome=pg.Cohort(9003)),
        theirs,
        coefficients={("demo", -1): 0.04, ("demo", 8507): 0.3, ("c", 9002): 0.5, ("c", 9004): -0.4},
        intercept=-3.0,
    )
    mapping = {9001: pg.Cohort(1), 9002: pg.Cohort(2), 9004: pg.Cohort(4)}
    mapped = pg.predict(remote, cdm, cohorts=mapping, outcome=pg.Cohort(3)).to_arrow()
    local = pg.predict(_model(), cdm, outcome=pg.Cohort(3)).to_arrow()
    assert mapped.drop(["risk"]).equals(local.drop(["risk"]))
    assert np.allclose(
        mapped.column("risk").to_numpy(), local.column("risk").to_numpy(), rtol=0.0, atol=1e-14
    )
    with pytest.raises(CohortError, match="target cohort is missing or empty"):
        pg.predict(remote, cdm)


def test_a_recalibrated_model_adjusts_new_risks(cdm: pg.CdmDatabase) -> None:
    model = _model()
    recalibrated = model._recalibrated(method="slope", intercept=0.2, slope=0.8, source=None)
    before = pg.predict(model, cdm).to_arrow().column("risk").to_numpy()
    after = pg.predict(recalibrated, cdm).to_arrow().column("risk").to_numpy()
    assert np.allclose(after, adjusted_risk(before, 0.2, 0.8), atol=1e-15)


def test_the_cache_is_shared_with_extract(cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    model = _model()
    first = pg.predict(model, cdm, cache=tmp_path).to_arrow()
    before = len(cdm._adapter.statements)
    second = pg.predict(model, cdm, cache=tmp_path).to_arrow()
    assert first.equals(second)
    assert not any("prognos:covariates" in s for s in cdm._adapter.statements[before:])


def test_arguments_for_data_are_refused_with_a_database(cdm: pg.CdmDatabase) -> None:
    model = _model()
    with pytest.raises(SpecError, match="rows, label"):
        pg.predict(model, cdm, rows=np.array([0]), label="test")  # type: ignore[call-overload]
    with pytest.raises(SpecError, match="wrong kind of value for target"):
        pg.predict(model, cdm, target=1)  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="other horizons"):
        pg.predict(model, cdm, horizons=[30])
    with pytest.raises(CohortError, match="target cohort is missing or empty"):
        pg.predict(model, cdm, target=pg.Cohort(77))


def test_a_missing_outcome_cohort_is_refused(cdm: pg.CdmDatabase) -> None:
    # A wrong outcome id removed nobody, while the attrition said people with a prior
    # outcome were removed (review finding T7). extract refuses it; so does predict.
    with pytest.raises(CohortError, match="outcome cohort is missing or empty"):
        pg.predict(_model(), cdm, outcome=pg.Cohort(999))


# --- nothing after the index date is read ------------------------------------------------


@pytest.fixture
def writable(eunomia_file: Path, tmp_path: Path) -> Iterator[pg.CdmDatabase]:
    copy = tmp_path / "eunomia.duckdb"
    shutil.copy(eunomia_file, copy)
    cdm = pg.connect(copy, work_schema="main")
    try:
        yield cdm
    finally:
        cdm.close()


def _add_outcomes(cdm: pg.CdmDatabase, offset_days: int, where: str) -> None:
    cdm._adapter.execute(
        "INSERT INTO cohort (cohort_definition_id, subject_id, cohort_start_date, "
        f"cohort_end_date) SELECT 3, subject_id, cohort_start_date + {offset_days}, "
        f"cohort_start_date + {offset_days} FROM cohort "
        f"WHERE cohort_definition_id = 1 AND {where}"
    )


def test_outcomes_after_the_index_date_change_nothing(writable: pg.CdmDatabase) -> None:
    model = _model()
    before = pg.predict(model, writable, outcome=pg.Cohort(3)).to_arrow()
    # Outcomes on the index date and after it, for a third of the target cohort.
    _add_outcomes(writable, 0, "subject_id % 3 = 0")
    _add_outcomes(writable, 5, "subject_id % 3 = 0")
    _add_outcomes(writable, 400, "subject_id % 3 = 1")
    start = len(writable._adapter.statements)
    after = pg.predict(model, writable, outcome=pg.Cohort(3)).to_arrow()
    assert after.equals(before)
    # The only statement that reads the outcome cohort keeps its entries before the
    # index date, in the query.
    reads = [s for s in writable._adapter.statements[start:] if "cohort_definition_id = 3" in s]
    assert len(reads) == 1 and "o.cohort_start_date < c.index_date" in reads[0]


def test_outcomes_before_the_index_date_remove_people(writable: pg.CdmDatabase) -> None:
    model = _model()
    before = pg.predict(model, writable, outcome=pg.Cohort(3)).to_arrow()
    _add_outcomes(writable, -10, "subject_id % 5 = 0")
    after = pg.predict(model, writable, outcome=pg.Cohort(3))
    people = set(after.to_arrow().column("person_id").to_pylist())
    removed = set(before.column("person_id").to_pylist()) - people
    assert removed and all(p % 5 == 0 for p in removed)
    assert not any(p % 5 == 0 for p in people)
    # Without the outcome cohort nobody is removed for it.
    kept = pg.predict(model, writable).to_arrow()
    assert kept.num_rows == before.num_rows
    # With a lookback shorter than 10 days the outcomes are too old to count.
    short = dataclasses.replace(PROBLEM, prior_outcome_lookback=5)
    recent = pg.predict(_model(short), writable, outcome=pg.Cohort(3)).to_arrow()
    assert recent.num_rows == before.num_rows


# --- the rules without follow-up, for any cohort rows -------------------------------------


@settings(max_examples=150, deadline=None)
@given(
    entries=st.lists(population_tests.entry, min_size=1, max_size=15),
    events=st.lists(st.tuples(st.integers(0, 14), st.integers(-400, 800)), max_size=20),
    first_entry_only=st.booleans(),
    min_prior=st.integers(0, 400),
    prior_outcome=st.sampled_from(["exclude", "keep"]),
    lookback=st.one_of(st.none(), st.integers(0, 400)),
    follow_up=st.sampled_from(["keep", "drop", "drop_non_outcomes"]),
    tar_start=st.integers(0, 30),
)
def test_new_people_are_everyone_the_labelled_population_keeps_and_more(
    entries: list[dict[str, Any]],
    events: list[tuple[int, int]],
    first_entry_only: bool,
    min_prior: int,
    prior_outcome: str,
    lookback: int | None,
    follow_up: str,
    tar_start: int,
) -> None:
    for e in entries:
        if e["days_from_obs_start"] is None:
            e["days_to_obs_end"] = None
    problem = population_tests.problem(
        time_at_risk=pg.TimeAtRisk(tar_start, tar_start + 100),
        first_entry_only=first_entry_only,
        min_prior_observation=min_prior,
        prior_outcome=prior_outcome,
        prior_outcome_lookback=None if prior_outcome == "keep" else lookback,
        incomplete_follow_up=follow_up,
    )
    rows = population_tests.rows(*entries)
    labelled = label(rows, population_tests.outcomes(*events), problem)
    # Only outcomes before the index date reach select_new.
    before = population_tests.outcomes(*[e for e in events if e[1] < 0])
    new = select_new(rows, before, problem)
    assert set(labelled.cohort_row_ids.tolist()) <= set(new.cohort_row_ids.tolist())
    # Up to the prior-outcome rule the two give the same counts; after it nobody is removed.
    for ours, theirs in zip(new.steps[:5], labelled.steps[:5], strict=True):
        assert (ours.step, ours.entries, ours.persons) == (
            theirs.step,
            theirs.entries,
            theirs.persons,
        )
    assert all(s.removed_entries == 0 for s in new.steps[5:])
    assert new.steps[-1].entries == new.population.num_rows
    # Without the outcome cohort, the prior-outcome rule removes nobody.
    unknown = select_new(rows, None, problem)
    assert unknown.steps[4].removed_entries == 0
    assert set(new.cohort_row_ids.tolist()) <= set(unknown.cohort_row_ids.tolist())


# --- PostgreSQL --------------------------------------------------------------------------


@pytest.mark.postgresql
def test_risks_equal_those_of_an_extraction_on_postgresql(pg_cdm: pg.CdmDatabase) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _check_same_risks_as_extracted_data(_model(), pg_cdm)


@pytest.mark.postgresql
def test_postgresql_gives_the_risks_duckdb_gives(
    pg_cdm: pg.CdmDatabase, cdm: pg.CdmDatabase
) -> None:
    model = _model()
    start = len(pg_cdm._adapter.statements)
    there = pg.predict(model, pg_cdm, outcome=pg.Cohort(3))
    reads = [s for s in pg_cdm._adapter.statements[start:] if "cohort_definition_id = 3" in s]
    assert len(reads) == 1 and "o.cohort_start_date < c.index_date" in reads[0]
    here = pg.predict(model, cdm, outcome=pg.Cohort(3))
    assert _by_entry(there).keys() == _by_entry(here).keys()
    assert np.allclose(
        np.array(list(dict(sorted(_by_entry(there).items())).values())),
        np.array(list(dict(sorted(_by_entry(here).items())).values())),
        rtol=0,
        atol=1e-12,
    )
