"""Realistic mistakes through the public API give a clear prognos error."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

import prognos as pg
from prognos._errors import DataError, SpecError
from prognos.covariates import Concepts, Covariates, Demographics, Window

PROBLEM = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
SMALL = Covariates([Demographics(), Concepts(domain="condition", window=Window(-365, -1))])


def test_arguments_in_the_wrong_order_are_explained(cdm: pg.CdmDatabase) -> None:
    with pytest.raises(SpecError, match="develop got the wrong kind of value"):
        pg.develop(cdm, PROBLEM)  # type: ignore[call-overload]
    with pytest.raises(SpecError, match="extract got the wrong kind of value for cdm"):
        pg.extract(PROBLEM, "eunomia.duckdb")  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="extract got the wrong kind of value for covariates"):
        pg.extract(PROBLEM, cdm, covariates=[Demographics()])  # type: ignore[arg-type]


def test_numbers_that_must_be_whole_and_positive_are_checked(cdm: pg.CdmDatabase) -> None:
    with pytest.raises(SpecError, match="max_persons"):
        pg.extract(PROBLEM, cdm, max_persons=100.5)  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="threads"):
        pg.develop(PROBLEM, cdm, threads=0)


def test_the_stage_functions_check_what_they_are_given(cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    data = pg.extract(PROBLEM, cdm, covariates=SMALL, cache=tmp_path)
    with pytest.raises(SpecError, match="split got the wrong kind of value for split"):
        pg.split(data, "person")  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="fit got the wrong kind of value for estimator"):
        pg.fit("lasso", data)  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="fit got the wrong kind of value for estimator"):
        pg.fit(data, pg.LogisticRegression())  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="evaluate got the wrong kind of value"):
        pg.evaluate(data)  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="diagnose got the wrong kind of value for data"):
        pg.diagnose("data")  # type: ignore[arg-type]


def test_a_covariate_window_cannot_reach_a_time_at_risk_anchored_on_the_cohort_end(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    problem = dataclasses.replace(
        PROBLEM,
        time_at_risk=pg.TimeAtRisk(0, 30, start_anchor="cohort_end", end_anchor="cohort_end"),
    )
    covariates = Covariates([Concepts(domain="condition", window=Window(-30, 0))])
    with pytest.raises(SpecError, match="overlaps the time-at-risk"):
        pg.extract(problem, cdm, covariates=covariates, cache=tmp_path)


def test_a_changed_clinical_table_is_not_served_from_the_cache(
    writable_cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    cdm = writable_cdm
    first = pg.extract(PROBLEM, cdm, covariates=SMALL, cache=tmp_path)
    before = first.covariate_data.to_arrow().num_rows
    cdm._adapter.execute("DELETE FROM main.condition_occurrence WHERE person_id % 2 = 0")
    second = pg.extract(PROBLEM, cdm, covariates=SMALL, cache=tmp_path)
    assert second.covariate_data.to_arrow().num_rows < before


pytest.importorskip("cyclops")


@pytest.mark.cyclops
def test_a_partition_from_other_data_is_refused(cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    data = pg.extract(PROBLEM, cdm, covariates=SMALL, cache=tmp_path)
    other = pg.extract(
        dataclasses.replace(PROBLEM, target=pg.Cohort(2)), cdm, covariates=SMALL, cache=tmp_path
    )
    assert other.population.column("person_id") != data.population.column("person_id")
    with pytest.raises(DataError, match="does not belong to this data"):
        pg.fit(pg.LogisticRegression(variance=0.05), data, pg.split(other))


@pytest.mark.cyclops
def test_a_model_with_no_coefficients_can_still_be_shown(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    data = pg.extract(PROBLEM, cdm, covariates=SMALL, cache=tmp_path)
    model = pg.fit(pg.LogisticRegression(variance=1e-6), data)
    importance = model.importance
    assert importance is not None and importance.num_rows == 0
    assert "0 used" in str(model)


@pytest.mark.cyclops
def test_renaming_an_analysis_does_not_stop_a_model_from_predicting(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    data = pg.extract(PROBLEM, cdm, covariates=SMALL, cache=tmp_path)
    model = pg.fit(pg.LogisticRegression(variance=0.05), data)
    renamed = Covariates(
        [Demographics(), Concepts(domain="condition", window=Window(-365, -1), name="conditions")]
    )
    again = pg.extract(PROBLEM, cdm, covariates=renamed, cache=tmp_path)
    names = again.covariate_data.reference.column("name").to_pylist()
    assert any(name.startswith("conditions:") for name in names)
    # The model was fitted on every row, so "train" is what these rows are.
    first = pg.predict(model, data, label="train").to_arrow().column("risk").to_pylist()
    second = pg.predict(model, again, label="train").to_arrow().column("risk").to_pylist()
    assert first == second


@pytest.mark.cyclops
def test_importance_lists_the_largest_coefficients_first(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    data = pg.extract(PROBLEM, cdm, covariates=SMALL, cache=tmp_path)
    importance = pg.fit(pg.LogisticRegression(variance=0.05), data).importance
    assert importance is not None and importance.num_rows > 1
    sizes = [abs(value) for value in importance.column("value").to_pylist()]
    assert sizes == sorted(sizes, reverse=True)
    assert all(size > 0 for size in sizes)
