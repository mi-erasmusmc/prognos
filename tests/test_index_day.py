"""A covariate analysis that is allowed to read the index day (``allow_index_day``).

With a time-at-risk that starts on day 0, a covariate window may normally not include
day 0. The RCRI score needs one item that is a fact about the index event itself (the
type of surgery), so an analysis can be allowed to read the index day, and ``diagnose``
says that it was.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

import prognos as pg
from prognos import _codec
from prognos._errors import SpecError
from prognos.covariates import CohortPresence, Concepts, Covariates, Demographics, Window

CONDITIONS = (372328, 28060, 81151, 378001, 4283893)
RISK = {0: 0.004, 1: 0.009, 2: 0.07, 3: 0.11}
DAY_0 = pg.Problem(
    target=pg.Cohort(1),
    outcome=pg.Cohort(3),
    time_at_risk=pg.TimeAtRisk(0, 30),
    incomplete_follow_up="keep",
)
DAY_1 = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
HISTORY = CohortPresence(
    cohorts=[pg.Cohort(100 + k, name=f"item {k}") for k in range(1, 6)],
    window=Window(None, -1),
    name="history",
)


def _surgery(*, allowed: bool) -> CohortPresence:
    """The item that is a fact about the index event: cohort 106, read up to day 0."""
    return CohortPresence(
        cohorts=[pg.Cohort(106, name="high-risk surgery")],
        window=Window(None, 0),
        name="surgery",
        allow_index_day=allowed,
    )


@pytest.fixture(scope="module")
def site_file(eunomia_file: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Eunomia with five history cohorts and a sixth whose entries are on index dates only."""
    copy = tmp_path_factory.mktemp("index_day") / "eunomia.duckdb"
    shutil.copy(eunomia_file, copy)
    cdm = pg.connect(copy, work_schema="main")
    try:
        for k, concept in enumerate(CONDITIONS, start=1):
            cdm._adapter.execute(
                "INSERT INTO cohort (cohort_definition_id, subject_id, cohort_start_date, "
                f"cohort_end_date) SELECT {100 + k}, person_id, condition_start_date, "
                "condition_start_date FROM condition_occurrence "
                f"WHERE condition_concept_id = {concept}"
            )
        cdm._adapter.execute(
            "INSERT INTO cohort (cohort_definition_id, subject_id, cohort_start_date, "
            "cohort_end_date) SELECT 106, subject_id, cohort_start_date, cohort_start_date "
            "FROM cohort WHERE cohort_definition_id = 1 AND subject_id % 3 = 0"
        )
    finally:
        cdm.close()
    return copy


@pytest.fixture
def cdm(site_file: Path) -> Iterator[pg.CdmDatabase]:
    database = pg.connect(site_file)
    try:
        yield database
    finally:
        database.close()


def test_the_flag_is_checked_when_the_analysis_is_built() -> None:
    with pytest.raises(SpecError, match="allow_index_day must be True or False"):
        CohortPresence(cohorts=[pg.Cohort(1)], window=Window(None, 0), allow_index_day=1)  # type: ignore[arg-type]
    # Where it would do nothing it is refused: a window that stops before the index day,
    # and an analysis without a window.
    with pytest.raises(SpecError, match="the window does not end on day 0"):
        CohortPresence(cohorts=[pg.Cohort(1)], window=Window(None, -1), allow_index_day=True)
    with pytest.raises(SpecError, match="the window does not end on day 0"):
        Demographics(allow_index_day=True)
    allowed = _surgery(allowed=True)
    assert allowed.allow_index_day is True and _surgery(allowed=False).allow_index_day is False
    # It travels with the specification.
    covariates = Covariates([HISTORY, allowed])
    assert _codec.decode(_codec.encode(covariates), Covariates) == covariates


def test_a_window_on_the_index_day_needs_the_flag_when_the_time_at_risk_starts_there() -> None:
    with pytest.raises(SpecError, match="overlaps the time-at-risk") as refused:
        pg.Analysis(problem=DAY_0, covariates=Covariates([HISTORY, _surgery(allowed=False)]))
    # The error says how to allow it, and for what.
    assert "allow_index_day=True" in str(refused.value)
    assert "known when the prediction is made" in str(refused.value)
    pg.Analysis(problem=DAY_0, covariates=Covariates([HISTORY, _surgery(allowed=True)]))
    # With a time-at-risk from day 1 the index day is not at risk: no flag is needed,
    # and the hint is not given for other overlaps.
    pg.Analysis(problem=DAY_1, covariates=Covariates([_surgery(allowed=False)]))
    late = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(0, 30))
    with pytest.raises(SpecError, match="overlaps the time-at-risk") as plain:
        pg.Analysis(
            problem=late,
            covariates=Covariates([Concepts(domain="condition", window=Window(-30, 0))]),
        )
    assert "allow_index_day=True" in str(plain.value)  # day 0 with a day-0 start: the hint


def test_the_flag_changes_no_covariate(cdm: pg.CdmDatabase) -> None:
    # Where both are allowed (a time-at-risk from day 1), the flag makes no difference
    # to the ids or the values: it is not part of what a covariate means.
    plain = pg.extract(DAY_1, cdm, covariates=Covariates([_surgery(allowed=False)]))
    flagged = pg.extract(DAY_1, cdm, covariates=Covariates([_surgery(allowed=True)]))
    assert flagged.covariate_data.to_arrow().equals(plain.covariate_data.to_arrow())
    assert flagged.covariate_data.reference.equals(plain.covariate_data.reference)
    assert plain.covariate_data.to_arrow().num_rows > 0


def test_an_rcri_shaped_score_with_an_item_on_the_index_day(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    covariates = Covariates([HISTORY, _surgery(allowed=True)])
    model = pg.Model.from_coefficients(
        DAY_0,
        covariates,
        coefficients={**{("history", 100 + k): 1 for k in range(1, 6)}, "surgery": 1},
        risk_by_score=RISK,
    )
    model.save(tmp_path / "rcri")
    loaded = pg.Model.load(tmp_path / "rcri")
    assert loaded.covariates == covariates

    data = pg.extract(DAY_0, cdm, covariates=covariates)
    table = pg.predict(loaded, data).to_arrow()

    # By hand: history items strictly before the index date, the surgery item on it.
    by_hand = cdm._adapter.fetch_arrow(
        "SELECT t.subject_id AS person_id, t.cohort_start_date AS index_date, "
        "COUNT(DISTINCT CASE WHEN g.cohort_definition_id BETWEEN 101 AND 105 "
        "AND g.cohort_start_date < t.cohort_start_date THEN g.cohort_definition_id END) "
        "AS history, "
        "MAX(CASE WHEN g.cohort_definition_id = 106 "
        "AND g.cohort_start_date <= t.cohort_start_date THEN 1 ELSE 0 END) AS surgery "
        "FROM cohort t LEFT JOIN cohort g ON g.subject_id = t.subject_id "
        "WHERE t.cohort_definition_id = 1 GROUP BY 1, 2"
    ).to_pylist()
    score = {(r["person_id"], r["index_date"]): (r["history"], r["surgery"]) for r in by_hand}
    keys = list(
        zip(
            table.column("person_id").to_pylist(),
            table.column("index_date").to_pylist(),
            strict=True,
        )
    )
    expected = np.array([RISK[min(sum(score[key]), 3)] for key in keys])
    assert np.array_equal(table.column("risk").to_numpy(), expected)
    # The item on the index day is really there and really counted: about a third of
    # the people have it, and without it their risk would be lower.
    with_surgery = [key for key in keys if score[key][1] == 1]
    assert 0.2 < len(with_surgery) / len(keys) < 0.5
    without_item = np.array([RISK[min(score[key][0], 3)] for key in keys])
    assert (expected > without_item).sum() > 100

    # diagnose says which analysis read the index day; it warns, it does not fail.
    checks = {check.id: check for check in pg.diagnose(data).checks}
    index_day = checks["covariates.index_day"]
    assert index_day.status == "warn" and index_day.value == 1.0
    assert "surgery" in index_day.message and "history" not in index_day.message
    assert "allow_index_day=True" in index_day.message
    # A validation carries the same check.
    validation = pg.validate(loaded, data)
    assert "covariates.index_day" in {check.id for check in validation.diagnostics.checks}


def test_no_index_day_check_without_the_flag_or_with_a_later_time_at_risk(
    cdm: pg.CdmDatabase,
) -> None:
    plain = pg.extract(DAY_0, cdm, covariates=Covariates([HISTORY]))
    assert "covariates.index_day" not in {check.id for check in pg.diagnose(plain).checks}
    later = pg.extract(DAY_1, cdm, covariates=Covariates([_surgery(allowed=True)]))
    assert "covariates.index_day" not in {check.id for check in pg.diagnose(later).checks}
