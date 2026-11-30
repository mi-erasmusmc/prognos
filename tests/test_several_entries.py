"""Several cohort entries per person, end to end through develop.

Eunomia's cohorts have one entry per person, so this module builds a copy of the Eunomia
database with a target cohort of two or three entries per person at different dates.
"""

from __future__ import annotations

import itertools
import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import prognos as pg
from prognos._evaluation import evaluate
from prognos._model import Predictions
from prognos.covariates import Concepts, Covariates, Demographics, Window

pytest.importorskip("cyclops")
pytestmark = pytest.mark.cyclops

TARGET = 50
PROBLEM = pg.Problem(
    target=pg.Cohort(TARGET),
    outcome=pg.Cohort(3),
    time_at_risk=pg.TimeAtRisk(1, 365),
    first_entry_only=False,
)
SMALL = Covariates([Demographics(), Concepts(domain="condition", window=Window(-365, -1))])

# Entries for people with the outcome: 100, 500 and 900 days before their first outcome,
# so the first has the outcome in its time-at-risk and the others do not. Entries for
# everyone else: 400, 900 and 1400 days into their observation period. Every entry is
# kept inside observation with a year of prior observation.
_ENTRIES = f"""
INSERT INTO main.cohort
WITH outcome AS (
    SELECT subject_id AS person_id, MIN(cohort_start_date) AS outcome_date
    FROM main.cohort WHERE cohort_definition_id = 3 GROUP BY subject_id
),
offsets AS (SELECT * FROM (VALUES (0), (1), (2)) AS t(k)),
candidates AS (
    SELECT op.person_id,
           CASE WHEN o.outcome_date IS NOT NULL
                THEN CAST(o.outcome_date - INTERVAL (100 + 400 * k) DAY AS DATE)
                ELSE CAST(op.observation_period_start_date + INTERVAL (400 + 500 * k) DAY AS DATE)
           END AS entry_date,
           op.observation_period_start_date AS op_start,
           op.observation_period_end_date AS op_end
    FROM main.observation_period op
    CROSS JOIN offsets
    LEFT JOIN outcome o ON o.person_id = op.person_id
    WHERE op.person_id % 2 = 0 OR o.outcome_date IS NOT NULL
)
SELECT {TARGET}, person_id, entry_date, entry_date
FROM candidates
WHERE entry_date >= CAST(op_start + INTERVAL 365 DAY AS DATE) AND entry_date <= op_end
"""


@pytest.fixture(scope="module")
def database(eunomia_file: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    import duckdb

    from .conftest import _build_once, _shared_root

    def _write(staging: Path) -> None:
        staging.mkdir(parents=True, exist_ok=True)
        path = staging / "several.duckdb"
        shutil.copyfile(eunomia_file, path)
        connection = duckdb.connect(str(path))
        try:
            connection.execute(_ENTRIES)
        finally:
            connection.close()

    return (
        _build_once(_shared_root(tmp_path_factory), "several_entries_db", _write) / "several.duckdb"
    )


@pytest.fixture(scope="module")
def cdm(database: Path) -> Iterator[pg.CdmDatabase]:
    opened = pg.connect(database, cdm_schema="main")
    try:
        yield opened
    finally:
        opened.close()


@pytest.fixture(scope="module")
def result(cdm: pg.CdmDatabase, tmp_path_factory: pytest.TempPathFactory) -> pg.DevelopmentResult:
    from .conftest import _cached_development, _shared_root

    def _build() -> pg.DevelopmentResult:
        estimator = pg.LogisticRegression(variance=pg.Choice([0.01, 0.1]))
        return pg.develop(PROBLEM, cdm, covariates=SMALL, estimator=estimator, seed=3)

    return _cached_development(_shared_root(tmp_path_factory), "several_entries_result", _build)


def test_the_target_cohort_has_several_entries_per_person(result: pg.DevelopmentResult) -> None:
    population = result.data.population
    persons = population.column("person_id").to_numpy()
    _, counts = np.unique(persons, return_counts=True)
    assert counts.max() >= 3 and (counts >= 2).mean() > 0.5
    assert population.num_rows > len(counts)


def test_attrition_counts_entries_and_persons_separately(result: pg.DevelopmentResult) -> None:
    steps = result.attrition.steps
    population = result.data.population
    final = steps[-1]
    assert final.entries == population.num_rows
    assert final.persons == len(set(population.column("person_id").to_pylist()))
    assert steps[0].entries > steps[0].persons
    for before, after in itertools.pairwise(steps):
        assert after.entries == before.entries - after.removed_entries
        assert after.persons == before.persons - after.removed_persons
        assert after.removed_persons <= after.removed_entries


def test_no_person_is_in_two_parts(result: pg.DevelopmentResult) -> None:
    table = result.partition.to_arrow().to_pydict()
    parts: dict[int, set[str]] = {}
    for person, part in zip(table["person_id"], table["part"], strict=True):
        if part != "unused":
            parts.setdefault(person, set()).add(part)
    assert all(len(found) == 1 for found in parts.values())
    several = [p for p, n in _entries_per_person(result).items() if n > 1]
    assert several and all(p in parts for p in several)


def _entries_per_person(result: pg.DevelopmentResult) -> dict[int, int]:
    persons = result.data.population.column("person_id").to_pylist()
    counts: dict[int, int] = {}
    for person in persons:
        counts[person] = counts.get(person, 0) + 1
    return counts


def test_cross_validated_risks_are_out_of_fold_by_person(result: pg.DevelopmentResult) -> None:
    cv = result.predictions["cv"].to_arrow()
    partition = result.partition
    assert sorted(cv.column("row_id").to_pylist()) == sorted(partition.train.tolist())
    # Refit the selected model on every training row outside fold 0, as cross-validation
    # does, and check that it gives fold 0 the same risks: the fold-0 model saw none of
    # the entries of a fold-0 person.
    held = set(partition.fold(0).tolist())
    table = partition.to_arrow()
    parts = [
        "fold_0" if part.startswith("fold") and row not in held else "unused"
        for row, part in zip(table["row_id"].to_pylist(), table["part"].to_pylist(), strict=True)
    ]
    outside = pg.Partition.from_arrow(table.set_column(2, "part", pa.array(parts)))
    held_persons = set(
        np.asarray(table.column("person_id"))[np.isin(table.column("row_id"), list(held))].tolist()
    )
    trained_persons = set(
        np.asarray(table.column("person_id"))[np.isin(table.column("row_id"), outside.train)]
    )
    assert not held_persons & trained_persons
    refit = pg.fit(
        result.model.estimator,
        result.data,
        outside,
        preprocessing=result.analysis.preprocessing,
        seed=3,
    )
    rows = np.sort(np.array(sorted(held), dtype=np.int64))
    again = pg.predict(refit, result.data, rows=rows, label="cv").to_arrow()
    by_row = dict(zip(cv.column("row_id").to_pylist(), cv.column("risk").to_pylist(), strict=True))
    expected = [by_row[r] for r in again.column("row_id").to_pylist()]
    np.testing.assert_allclose(again.column("risk").to_numpy(), expected, rtol=1e-6, atol=1e-9)


def test_the_bootstrap_resamples_persons(result: pg.DevelopmentResult) -> None:
    test = result.predictions["test"]
    table = test.to_arrow()
    persons = table.column("person_id").to_numpy()
    assert len(np.unique(persons)) < table.num_rows  # several test entries per person
    again = evaluate(test, seed=3)
    assert again.metric("auroc") == result.evaluation["test"].metric("auroc")
    # Giving every entry its own person changes the interval: the bootstrap draws persons.
    by_row = table.set_column(
        table.schema.get_field_index("person_id"),
        "person_id",
        pa.array(np.arange(table.num_rows), pa.int64()),
    )
    rows = Predictions._create(by_row, outcome_type="binary", horizons=test.horizons, label="test")
    assert evaluate(rows, seed=3).metric("auroc").lower != again.metric("auroc").lower


def test_the_temporal_split_tests_only_later_entries(
    cdm: pg.CdmDatabase, no_bootstrap: None
) -> None:
    split = pg.Split(method="temporal")
    result = pg.develop(
        PROBLEM,
        cdm,
        covariates=SMALL,
        estimator=pg.LogisticRegression(variance=0.1),
        split=split,
        seed=3,
    )
    assert result.analysis.split == split
    table = result.partition.to_arrow()
    population = result.data.population
    day = dict(
        zip(
            population.column("row_id").to_pylist(),
            pa.compute.cast(population.column("index_date"), pa.int32()).to_pylist(),
            strict=True,
        )
    )
    part = dict(
        zip(table.column("row_id").to_pylist(), table.column("part").to_pylist(), strict=True)
    )
    test_days = [day[r] for r, p in part.items() if p == "test"]
    train_days = [day[r] for r, p in part.items() if p.startswith("fold")]
    assert test_days and train_days
    assert min(test_days) > max(train_days)
