"""extract end to end on Eunomia, the content cache, and saving prediction data."""

from __future__ import annotations

import dataclasses
import gc
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import prognos as pg
from prognos._data import Attrition, CovariateData, PredictionData, extract
from prognos._db.covariates import COVARIATE_TAG
from prognos._engine.parquet import read_parquet, write_parquet
from prognos._errors import CohortError, DataError, SpecError
from prognos.covariates import CohortPresence, Concepts, Covariates, Demographics, Window

from .conftest import FIXTURES

COVARIATES = Covariates(
    (
        Demographics(),
        Concepts(domain="condition", window=Window(-365, -1)),
        Concepts(domain="drug", window=Window(-365, -1)),
    )
)


def r_problem(outcome: int = 3) -> pg.Problem:
    """P1a with R PatientLevelPrediction's population settings."""
    return pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(outcome),
        time_at_risk=pg.TimeAtRisk(1, 365),
        first_entry_only=False,
        min_prior_observation=0,
        prior_outcome_lookback=99999,
        incomplete_follow_up="drop_non_outcomes",
    )


def covariate_queries(cdm: pg.CdmDatabase) -> int:
    return sum(1 for s in cdm._adapter.statements if s.startswith(COVARIATE_TAG))


def test_extract_on_eunomia_gives_the_population_of_r(cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    data = extract(r_problem(), cdm, covariates=COVARIATES, cache=tmp_path)
    expected = pq.read_table(FIXTURES / "population_binary.parquet").sort_by("rowId")
    ours = data.population
    assert ours.column("person_id").to_pylist() == (
        expected.column("subjectId").cast(pa.int64()).to_pylist()
    )
    assert ours.column("index_date").to_pylist() == expected.column("cohortStartDate").to_pylist()
    assert ours.column("outcome").to_pylist() == [
        c > 0 for c in expected.column("outcomeCount").to_pylist()
    ]
    assert ours.column("days_at_risk").to_pylist() == (
        expected.column("survivalTime").cast(pa.int32()).to_pylist()
    )
    assert ours.column("age").to_pylist() == expected.column("ageYear").cast(pa.int16()).to_pylist()
    sexes = ["male" if g == 8507 else "female" for g in expected.column("gender").to_pylist()]
    assert ours.column("sex").cast(pa.string()).to_pylist() == sexes


def test_extract_attrition_matches_r_after_the_observation_step(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    data = extract(r_problem(), cdm, covariates=COVARIATES, cache=tmp_path)
    steps = {s.step: s for s in data.attrition.steps}
    # R's getPlpData drops the 44 entries outside observation before its attrition starts.
    assert (steps["target_cohort"].entries, steps["in_observation"].entries) == (1844, 1800)
    r = {
        row["description"]: row
        for row in pq.read_table(FIXTURES / "attrition_binary.parquet").to_pylist()
    }
    assert steps["outcome_before_risk"].entries == r["No prior outcome"]["targetCount"]
    last = r["Removing non-outcome subjects with insufficient time at risk (if any)"]
    assert (steps["incomplete_follow_up"].entries, steps["incomplete_follow_up"].outcomes) == (
        last["targetCount"],
        last["outcomes"],
    )
    table = data.attrition.to_arrow()
    assert table.column_names == [
        "step",
        "description",
        "entries",
        "persons",
        "outcomes",
        "removed_entries",
        "removed_persons",
    ]
    assert "incomplete_follow_up" in str(data.attrition)
    assert "<table>" in data.attrition._repr_html_()


def test_extract_writes_covariates_sorted_with_a_matching_reference(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    data = extract(r_problem(), cdm, covariates=COVARIATES, cache=tmp_path)
    long = data.covariate_data.to_arrow()
    keys = list(
        zip(long.column("row_id").to_pylist(), long.column("covariate_id").to_pylist(), strict=True)
    )
    assert keys == sorted(keys)
    assert max(long.column("row_id").to_pylist()) < data.population.num_rows
    reference_ids = set(data.covariate_data.reference.column("covariate_id").to_pylist())
    assert set(long.column("covariate_id").to_pylist()) == reference_ids
    assert data.covariate_data.shape == (data.population.num_rows, len(reference_ids))
    names = data.covariate_data.reference.column("name").to_pylist()
    assert "sex = female" in names
    assert any(n.startswith("drug occurrence (days -365 to -1): ") for n in names)


def test_a_second_extract_with_the_same_target_runs_no_covariate_query(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    first = extract(r_problem(), cdm, covariates=COVARIATES, cache=tmp_path)
    assert covariate_queries(cdm) == len(COVARIATES.analyses)
    other_outcome = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(2),
        time_at_risk=pg.TimeAtRisk(1, 365),
        min_prior_observation=0,
    )
    with pytest.raises(DataError):
        # Nobody in cohort 1 is in cohort 2 within a year, but the extraction is reused.
        extract(other_outcome, cdm, covariates=COVARIATES, cache=tmp_path)
    second = extract(r_problem(), cdm, covariates=COVARIATES, cache=tmp_path)
    assert covariate_queries(cdm) == len(COVARIATES.analyses)
    assert second.population.equals(first.population)
    assert second.covariate_data.to_arrow().equals(first.covariate_data.to_arrow())


def test_a_deleted_cache_directory_is_rebuilt(cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    first = extract(r_problem(), cdm, covariates=COVARIATES, cache=tmp_path)
    for entry in tmp_path.iterdir():
        shutil.rmtree(entry)
    second = extract(r_problem(), cdm, covariates=COVARIATES, cache=tmp_path)
    assert covariate_queries(cdm) == 2 * len(COVARIATES.analyses)
    assert second.covariate_data.to_arrow().equals(first.covariate_data.to_arrow())
    keys = list(tmp_path.glob("*/*/key.json"))
    assert len(keys) == 1


def test_different_covariates_get_a_different_cache_entry(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    extract(r_problem(), cdm, covariates=COVARIATES, cache=tmp_path)
    extract(r_problem(), cdm, covariates=Covariates([Demographics()]), cache=tmp_path)
    assert len(list(tmp_path.glob("*/*/key.json"))) == 2


def test_save_then_load_gives_equal_tables(cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    data = extract(r_problem(), cdm, covariates=COVARIATES, cache=tmp_path / "cache")
    data.save(tmp_path / "data")
    assert {p.name for p in (tmp_path / "data").iterdir()} == {
        "data.json",
        "population.parquet",
        "attrition.parquet",
        "covariates.parquet",
        "covariate_reference.parquet",
    }
    loaded = PredictionData.load(tmp_path / "data")
    assert loaded.population.equals(data.population)
    assert loaded.attrition == data.attrition
    assert loaded.covariate_data.to_arrow().equals(data.covariate_data.to_arrow())
    assert loaded.covariate_data.reference.equals(data.covariate_data.reference)
    assert loaded.problem == data.problem
    assert loaded.covariates == data.covariates
    assert loaded.source == data.source
    assert loaded.provenance == data.provenance


def test_load_rejects_a_directory_that_is_not_prediction_data(tmp_path: Path) -> None:
    with pytest.raises(DataError):
        PredictionData.load(tmp_path)
    (tmp_path / "data.json").write_text('{"schema": "prognos.prediction_data"}')
    with pytest.raises(DataError, match="not a saved prognos prediction data"):
        PredictionData.load(tmp_path)
    for newer in ("2.0", "1.9"):
        (tmp_path / "data.json").write_text(f'{{"schema": "prognos.prediction_data/{newer}"}}')
        with pytest.raises(DataError, match=f"format {newer}, which this version"):
            PredictionData.load(tmp_path)
    (tmp_path / "data.json").write_text('{"schema": "prognos.model/1.0"}')
    with pytest.raises(DataError, match="not a saved prognos prediction data"):
        PredictionData.load(tmp_path)


def test_load_says_data_saved_by_the_milestone_1_code_is_an_old_format(tmp_path: Path) -> None:
    # The milestone 1 code wrote the version as a separate number (commit fb03653).
    (tmp_path / "data.json").write_text(
        '{"schema": "prognos.prediction_data", "schema_version": 1}'
    )
    with pytest.raises(DataError, match="saved in an old format") as raised:
        PredictionData.load(tmp_path)
    assert "extract the data again" in str(raised.value)


def test_sample_size_draws_people_by_seed(cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    problem = r_problem()
    a = extract(problem, cdm, covariates=COVARIATES, max_persons=900, seed=1, cache=tmp_path)
    b = extract(problem, cdm, covariates=COVARIATES, max_persons=900, seed=1, cache=tmp_path)
    c = extract(problem, cdm, covariates=COVARIATES, max_persons=900, seed=2, cache=tmp_path)
    assert a.attrition.steps[0].persons == 900
    assert "random sample" in a.attrition.steps[0].description
    assert a.population.column("person_id").equals(b.population.column("person_id"))
    assert not a.population.column("person_id").equals(c.population.column("person_id"))


def test_sampling_uses_its_own_step_seed(cdm: pg.CdmDatabase) -> None:
    # CLAUDE.md: each step derives its own seed from the run's seed and the step name.
    import numpy as np

    from prognos._db.population import cohort_persons_sql, sample_persons
    from prognos._seeds import derive_seed

    adapter = cdm._adapter
    table = adapter.dialect.qualify(cdm.cohort_schema, cdm.cohort_table)
    persons = adapter.fetch_arrow(cohort_persons_sql(adapter.dialect, table, 1))
    ids = np.asarray(persons.column("person_id").to_numpy(), dtype=np.int64)
    expected = set(sample_persons(ids, 900, derive_seed(1, "extract.sample")).tolist())
    data = extract(
        r_problem(), cdm, covariates=Covariates([Demographics()]), max_persons=900, seed=1
    )
    drawn = set(data.population.column("person_id").to_pylist())
    assert drawn <= expected
    assert not drawn <= set(sample_persons(ids, 900, 1).tolist())


def test_a_missing_cohort_raises_cohort_error(cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    problem = pg.Problem(
        target=pg.Cohort(99), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    with pytest.raises(CohortError, match="target cohort is missing or empty"):
        extract(problem, cdm, covariates=COVARIATES, cache=tmp_path)


def test_nobody_with_the_outcome_raises_data_error(cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    # The outcome is the target itself: every outcome is on day 0, before the time-at-risk.
    with pytest.raises(DataError, match="Nobody in the population has the outcome"):
        extract(r_problem(outcome=1), cdm, covariates=COVARIATES, cache=tmp_path)


def test_a_cohort_definition_invalid_or_missing_backend_raises(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    from prognos._errors import MissingDependencyError

    problem = pg.Problem(
        target=pg.Cohort(name="x", definition="{}"),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )
    with pytest.raises((CohortError, MissingDependencyError)):
        extract(problem, cdm, covariates=COVARIATES, cache=tmp_path)


def test_a_covariate_window_overlapping_the_time_at_risk_raises_before_any_query(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    before = len(cdm._adapter.statements)
    covariates = Covariates([Concepts(domain="condition", window=Window(-30, 0))])
    problem = dataclasses.replace(r_problem(), time_at_risk=pg.TimeAtRisk(0, 365))
    with pytest.raises(SpecError, match="overlaps the time-at-risk"):
        extract(problem, cdm, covariates=covariates, cache=tmp_path)
    assert len(cdm._adapter.statements) == before


def test_from_arrow_round_trips_the_tables_of_extracted_data(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    data = extract(r_problem(), cdm, covariates=COVARIATES, cache=tmp_path)
    rebuilt = PredictionData.from_arrow(
        data.problem,
        population=data.population,
        covariates=data.covariate_data.to_arrow(),
        covariate_reference=data.covariate_data.reference,
        source=data.source,
    )
    assert rebuilt.population.equals(data.population)
    assert rebuilt.covariate_data.to_arrow().equals(data.covariate_data.to_arrow())
    assert [s.step for s in rebuilt.attrition.steps] == ["supplied"]
    summary = rebuilt.covariate_summary()
    assert summary.num_rows == data.covariate_data.shape[1]
    female = summary.filter(pa.compute.equal(summary.column("name"), "sex = female")).to_pylist()[0]
    n_female = sum(
        1 for s in data.population.column("sex").cast(pa.string()).to_pylist() if s == "female"
    )
    assert female["count"] == n_female
    assert female["mean"] == pytest.approx(n_female / data.population.num_rows)
    assert "<strong>" in data._repr_html_()


def test_from_arrow_rejects_a_missing_column() -> None:
    population = pa.table({"row_id": pa.array([0], pa.int32())})
    with pytest.raises(DataError, match="lacks required columns"):
        PredictionData.from_arrow(
            r_problem(),
            population=population,
            covariates=pa.table({"row_id": [], "covariate_id": [], "value": []}),
            covariate_reference=pa.table({"covariate_id": []}),
        )


def test_covariate_data_from_a_path_reads_the_parquet_file(tmp_path: Path) -> None:
    table = pa.table(
        {
            "row_id": pa.array([0, 1], pa.int32()),
            "covariate_id": pa.array([5, 5], pa.int64()),
            "value": pa.array([1.0, 1.0], pa.float32()),
            "day_offset": pa.nulls(2, pa.int32()),
        }
    )
    pq.write_table(table, tmp_path / "c.parquet")
    data = CovariateData._create(
        pa.table({"covariate_id": [5]}), n_rows=3, path=tmp_path / "c.parquet"
    )
    assert data.to_arrow().equals(table)
    assert data.shape == (3, 1)
    assert Attrition._create(()).steps == ()


def test_to_csr_refuses_row_ids_that_are_not_rows_of_the_data() -> None:
    import numpy as np

    table = pa.table(
        {
            "row_id": pa.array([0, 1], pa.int32()),
            "covariate_id": pa.array([5, 5], pa.int64()),
            "value": pa.array([1.0, 0.0], pa.float32()),
            "day_offset": pa.nulls(2, pa.int32()),
        }
    )
    reference = pa.table({"covariate_id": [5], "is_binary": [False]})
    data = CovariateData._create(reference, n_rows=3, table=table)
    matrix = data.to_csr(row_ids=np.array([2, 1, 0]))
    assert matrix.toarray().ravel().tolist() == [0.0, 0.0, 1.0]
    assert matrix.nnz == 2  # the recorded 0 of row 1 stays a stored entry
    for bad in ([3], [-1], [0, 7]):
        with pytest.raises(DataError, match="not rows of this data"):
            data.to_csr(row_ids=np.array(bad))


def test_covariates_without_analyses_cannot_be_extracted(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    with pytest.raises(SpecError, match="no analyses"):
        extract(r_problem(), cdm, covariates=Covariates([]), cache=tmp_path)


def test_nothing_is_written_to_disk_without_a_cache(
    cdm: pg.CdmDatabase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A study runs in its own folder: patient-level rows must not collect anywhere else.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "home-cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "home-cache"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    before = len(cdm._adapter.statements)
    data = pg.extract(problem, cdm, covariates=pg.Covariates([Demographics()]))
    assert data.population.num_rows > 0
    assert list(tmp_path.iterdir()) == []
    # Without a cache the queries that build the cache key are not run either.
    assert not any("drug_exposure" in s for s in cdm._adapter.statements[before:])


def test_the_cache_notices_a_changed_covariate_cohort(eunomia_file: Path, tmp_path: Path) -> None:
    # Found by the milestone 2 review: only the target cohort was part of the cache key.
    copy = tmp_path / "eunomia.duckdb"
    shutil.copy(eunomia_file, copy)
    covariates = Covariates(
        [Demographics(), CohortPresence(cohorts=[pg.Cohort(4)], window=Window(None, 0))]
    )
    problem = r_problem()
    cdm = pg.connect(copy, work_schema="main")  # opened for writing: the test edits cohorts
    try:
        first = pg.extract(problem, cdm, covariates=covariates, cache=tmp_path / "cache")
        names = first.covariate_data.reference.column("name").to_pylist()
        assert any(name.startswith("cohort") for name in names)
        cdm._adapter.execute(
            "UPDATE cohort SET cohort_definition_id = 5 WHERE cohort_definition_id = 4"
        )
        with pytest.warns(UserWarning, match="cohort 4 used by CohortPresence has no entries"):
            second = pg.extract(problem, cdm, covariates=covariates, cache=tmp_path / "cache")
        names = second.covariate_data.reference.column("name").to_pylist()
        assert not any(name.startswith("cohort") for name in names)
    finally:
        cdm.close()


def test_a_mapped_cohort_keeps_the_covariate_of_the_specification(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    # A study or a model names its cohorts by its own ids. A site says where each one is
    # in its cohort table, and gets the same problem, covariate ids and values.
    from prognos._data import extract_with_cohorts

    window = Window(None, 0)
    here = Covariates([Demographics(), CohortPresence(cohorts=[pg.Cohort(4)], window=window)])
    theirs = Covariates([Demographics(), CohortPresence(cohorts=[pg.Cohort(9004)], window=window)])
    problem = r_problem()
    renumbered = dataclasses.replace(problem, target=pg.Cohort(9001), outcome=pg.Cohort(9003))
    mapping = {
        9001: problem.target,
        9003: problem.outcome,
        9004: pg.Cohort(4),
    }
    local = pg.extract(problem, cdm, covariates=here)
    mapped = extract_with_cohorts(
        renumbered, cdm, theirs, cohorts=mapping, max_persons=None, seed=0, cache=tmp_path
    )
    assert mapped.problem == renumbered and mapped.covariates == theirs
    assert mapped.population.equals(local.population)
    assert mapped.attrition.to_arrow().equals(local.attrition.to_arrow())

    def cohort_rows(data: pg.PredictionData) -> tuple[int, list[int]]:
        reference = data.covariate_data.reference.to_pylist()
        [row] = [r for r in reference if r["analysis"] == "CohortPresence"]
        long = data.covariate_data.to_arrow()
        ids = long.column("covariate_id").to_pylist()
        rows = long.column("row_id").to_pylist()
        return row["covariate_id"], [
            r for r, i in zip(rows, ids, strict=True) if i == row["covariate_id"]
        ]

    local_id, local_rows = cohort_rows(local)
    mapped_id, mapped_rows = cohort_rows(mapped)
    assert local_rows == mapped_rows and len(local_rows) > 0
    # The id is the specification's: the same as extracting cohort 9004 where it is 9004.
    assert mapped_id != local_id
    again = extract_with_cohorts(
        renumbered, cdm, theirs, cohorts=mapping, max_persons=None, seed=0, cache=tmp_path
    )
    assert again.covariate_data.to_arrow().equals(mapped.covariate_data.to_arrow())
    # Another mapping is another extraction: the cache does not hand back the first.
    with pytest.warns(UserWarning, match="cohort 77 used by CohortPresence has no entries"):
        other = extract_with_cohorts(
            renumbered,
            cdm,
            theirs,
            cohorts={**mapping, 9004: pg.Cohort(77)},
            max_persons=None,
            seed=0,
            cache=tmp_path,
        )
    assert "CohortPresence" not in other.covariate_data.reference.column("analysis").to_pylist()


def test_a_cache_that_is_a_file_is_refused(cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    file = tmp_path / "not-a-folder"
    file.write_text("x")
    with pytest.raises(SpecError, match="cache must be a folder"):
        pg.extract(r_problem(), cdm, covariates=Covariates([Demographics()]), cache=file)


def test_vectorized_population_sex_remap_and_csr_summary() -> None:
    import datetime as dt

    import numpy as np

    from prognos._data import _covariate_summary, _remap_covariates, _sex_column
    from prognos._db.covariates import covariates_schema, reference_schema
    from prognos._db.population import SEX_CATEGORIES, label, population_schema, select_new

    # 1. _sex_column handles valid values, None -> unknown, empty, and unknown values.
    valid = _sex_column(pa.array(["female", "male", None, "unknown"]))
    assert valid.type == pa.dictionary(pa.int8(), pa.string())
    assert valid.to_pylist() == ["female", "male", "unknown", "unknown"]
    empty_sex = _sex_column(pa.array([], type=pa.string()))
    assert empty_sex.type == pa.dictionary(pa.int8(), pa.string())
    assert empty_sex.to_pylist() == []
    with pytest.raises(DataError, match="unknown values"):
        _sex_column(pa.array(["female", "other"]))

    # 2. label and select_new across unsorted/duplicate persons vs sorted unique persons and n=0.
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 30),
        first_entry_only=True,
        min_prior_observation=10,
        incomplete_follow_up="keep",
    )
    rows_unsorted = pa.table(
        {
            "row_id": pa.array([2, 0, 1, 3, 4], pa.int64()),
            "person_id": pa.array([20, 10, 10, 30, 40], pa.int64()),
            "index_date": pa.array([dt.date(2020, 1, d) for d in (5, 1, 2, 1, 1)], pa.date32()),
            "days_to_cohort_end": pa.array([0, 0, 0, 0, 0], pa.int64()),
            "days_from_obs_start": pa.array([20, 20, 30, 5, None], pa.int64()),
            "days_to_obs_end": pa.array([40, 40, 40, 40, None], pa.int64()),
            "age": pa.array([40, 50, 50, 60, 70], pa.int16()),
            "sex": pa.array(["male", "female", None, "other", "unknown"], pa.string()),
            "race": pa.array(["a", "b", "c", "d", "e"], pa.string()),
            "ethnicity": pa.array(["x", "y", "z", "w", "v"], pa.string()),
        }
    )
    outcomes = pa.table(
        {
            "row_id": pa.array([0, 2], pa.int64()),
            "days_to_outcome": pa.array([5, 10], pa.int64()),
        }
    )
    labelled = label(rows_unsorted, outcomes, problem)
    assert labelled.population.column("sex").type == pa.dictionary(pa.int8(), pa.string())
    assert labelled.population.column("sex").to_pylist() == ["female", "male"]
    assert labelled.population.column("person_id").to_pylist() == [10, 20]
    assert [s.persons for s in labelled.steps] == [4, 3, 3, 2, 2, 2, 2, 2]
    assert [s.outcomes for s in labelled.steps] == [2, 2, 2, 2, 2, 2, 2, 2]

    new_lbl = select_new(rows_unsorted, outcomes, problem)
    assert new_lbl.population.column("sex").to_pylist() == ["female", "male"]
    assert [s.persons for s in new_lbl.steps] == [4, 3, 3, 2, 2, 2, 2, 2]
    assert all(s.outcomes is None for s in new_lbl.steps)

    # Sorted unique persons fast path + empty selection.
    rows_sorted = rows_unsorted.take(
        [1, 0, 3]
    )  # row_ids [0, 2, 3], sorted unique persons [10, 20, 30]
    lbl_sorted = label(rows_sorted, outcomes, problem)
    assert lbl_sorted.population.column("sex").to_pylist() == ["female", "male"]
    lbl_empty = label(rows_unsorted.slice(0, 0), outcomes.slice(0, 0), problem)
    assert lbl_empty.population.num_rows == 0
    assert lbl_empty.population.column("sex").type == pa.dictionary(pa.int8(), pa.string())
    new_empty = select_new(rows_unsorted.slice(0, 0), None, problem)
    assert new_empty.population.num_rows == 0
    assert SEX_CATEGORIES == ("female", "male", "unknown")

    # 3. _remap_covariates fast path (dense identity) vs filtered path.
    long = pa.table(
        {
            "row_id": pa.array([0, 1, 2, 2], pa.int64()),
            "covariate_id": pa.array([10, 20, 20, 10], pa.int64()),
            "value": pa.array([1.0, 2.0, 0.0, 1.0], pa.float64()),
            "day_offset": pa.nulls(4, pa.int32()),
        },
        schema=covariates_schema(),
    )
    identity = _remap_covariates(long, np.array([0, 1, 2], dtype=np.int64))
    assert identity.column("row_id").type == pa.int32()
    assert identity.column("row_id").to_pylist() == [0, 1, 2, 2]
    filtered = _remap_covariates(long, np.array([0, 2], dtype=np.int64))
    assert filtered.column("row_id").to_pylist() == [0, 1, 1]
    assert filtered.column("covariate_id").to_pylist() == [10, 20, 10]

    # 4. CSR-backed _covariate_summary: duplicate records, explicit 0.0, sparse row_ids, empty.
    ref = pa.table(
        {
            "covariate_id": pa.array([10, 20], pa.int64()),
            "name": pa.array(["bin", "num"], pa.string()),
            "analysis": pa.array(["Concepts", "MeasurementValues"], pa.string()),
            "concept_id": pa.array([1, 2], pa.int64()),
            "unit_concept_id": pa.nulls(2, pa.int64()),
            "value_concept_id": pa.nulls(2, pa.int64()),
            "window_start": pa.array([-30, -30], pa.int32()),
            "window_end": pa.array([-1, -1], pa.int32()),
            "is_binary": pa.array([True, False], pa.bool_()),
            "missing_means_zero": pa.array([True, False], pa.bool_()),
        },
        schema=reference_schema(),
    )
    sparse_pop = pa.table(
        {
            "row_id": pa.array([20, 5], pa.int32()),
            "person_id": pa.array([1, 2], pa.int64()),
            "index_date": pa.array([dt.date(2020, 1, 1), dt.date(2020, 1, 2)], pa.date32()),
            "outcome": pa.array([True, False], pa.bool_()),
            "days_to_outcome": pa.array([5, None], pa.int32()),
            "days_at_risk": pa.array([5, 30], pa.int32()),
            "follow_up_complete": pa.array([False, True], pa.bool_()),
            "days_of_prior_observation": pa.array([100, 100], pa.int32()),
            "age": pa.array([40, 50], pa.int16()),
            "sex": _sex_column(pa.array(["female", "male"])),
            "race": pa.array(["a", "b"], pa.string()),
            "ethnicity": pa.array(["x", "y"], pa.string()),
        },
        schema=population_schema(),
    )
    cov_sparse = pa.table(
        {
            "row_id": pa.array([20, 20, 5, 5], pa.int32()),
            "covariate_id": pa.array([10, 10, 10, 20], pa.int64()),
            "value": pa.array([1.0, 1.0, 0.0, 0.0], pa.float64()),
            "day_offset": pa.nulls(4, pa.int32()),
        },
        schema=covariates_schema(),
    )
    pdata = PredictionData._create(
        problem=problem,
        covariates=Covariates([Demographics()]),
        population=sparse_pop,
        attrition=Attrition._create(()),
        covariate_data=CovariateData._create(
            ref, n_rows=21, table=cov_sparse, valid_row_ids=np.array([5, 20], dtype=np.int64)
        ),
        source=None,
        provenance=pg.PredictionData.from_arrow(
            problem,
            population=sparse_pop.slice(0, 0),
            covariates=cov_sparse.slice(0, 0),
            covariate_reference=ref,
        ).provenance,
    )
    summary = {r["name"]: r for r in _covariate_summary(pdata).to_pylist()}
    # Row 20 has duplicate [1.0, 1.0] -> 1.0; row 5 has stored 0.0 -> not counted as present.
    assert summary["bin"]["count"] == 1
    assert summary["bin"]["mean"] == pytest.approx(0.5)
    assert summary["num"]["count"] == 1
    assert summary["num"]["count_no_outcome"] == 1
    assert summary["num"]["mean_no_outcome"] == pytest.approx(0.0)
    assert summary["num"]["count_outcome"] == 0
    assert summary["num"]["mean_outcome"] is None

    empty_pop_bad = PredictionData._create(
        problem=problem,
        covariates=Covariates([Demographics()]),
        population=sparse_pop.slice(0, 0),
        attrition=Attrition._create(()),
        covariate_data=CovariateData._create(ref, n_rows=1, table=cov_sparse),
        source=None,
        provenance=pdata.provenance,
    )
    with pytest.raises(DataError, match="outside an empty population"):
        _covariate_summary(empty_pop_bad)


def test_covariate_summary_cache_mixed_types_and_remap_lut_paths() -> None:
    import numpy as np

    from prognos._data import _covariate_summary, _remap_covariates
    from prognos._db.covariates import covariates_schema, reference_schema

    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(2), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    n = 6
    population = pa.table(
        {
            "row_id": pa.array(range(n), pa.int32()),
            "person_id": pa.array(range(100, 100 + n), pa.int64()),
            "index_date": pa.array([pa.scalar(0, type=pa.date32())] * n, pa.date32()),
            "outcome": pa.array([True, True, False, False, False, False], pa.bool_()),
            "days_to_outcome": pa.array([5, 10, None, None, None, None], pa.int32()),
            "days_at_risk": pa.array([365] * n, pa.int32()),
            "follow_up_complete": pa.array([True] * n, pa.bool_()),
            "days_of_prior_observation": pa.array([365] * n, pa.int32()),
            "age": pa.array([40 + i for i in range(n)], pa.int32()),
            "sex": pa.array(["female"] * n, pa.string()),
            "race": pa.array(["unknown"] * n, pa.string()),
            "ethnicity": pa.array(["unknown"] * n, pa.string()),
        }
    )
    ref = pa.Table.from_pylist(
        [
            {
                "covariate_id": 1001,
                "name": "bin_present",
                "analysis": "Concepts",
                "concept_id": 1,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -365,
                "window_end": -1,
                "is_binary": True,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 1002,
                "name": "meas_with_zero",
                "analysis": "MeasurementValues",
                "concept_id": 2,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -365,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": False,
            },
            {
                "covariate_id": 1003,
                "name": "unused_count",
                "analysis": "ConceptCounts",
                "concept_id": 3,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -365,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": True,
            },
        ],
        schema=reference_schema(),
    )
    # Mix binary, non-binary with stored 0.0 and missing, and an unused covariate.
    covs = pa.table(
        {
            "row_id": pa.array([0, 2, 0, 1, 2, 4], pa.int32()),
            "covariate_id": pa.array([1001, 1001, 1002, 1002, 1002, 1002], pa.int64()),
            "value": pa.array([1.0, 2.0, 0.0, 4.0, 0.0, 8.0], pa.float32()),
            "day_offset": pa.nulls(6, pa.int32()),
        },
        schema=covariates_schema(),
    )
    pdata = PredictionData.from_arrow(
        problem, population=population, covariates=covs, covariate_reference=ref
    )
    s1 = pdata.covariate_summary()
    s2 = pdata.covariate_summary()
    assert s1 is s2
    assert s1.equals(_covariate_summary(pdata))
    rows = {r["name"]: r for r in s1.to_pylist()}
    assert rows["bin_present"]["count"] == 2
    assert rows["bin_present"]["mean"] == pytest.approx((1.0 + 2.0) / 6)
    assert rows["meas_with_zero"]["count"] == 4
    assert rows["meas_with_zero"]["mean"] == pytest.approx((0.0 + 4.0 + 0.0 + 8.0) / 4)
    assert rows["meas_with_zero"]["count_outcome"] == 2
    assert rows["meas_with_zero"]["mean_outcome"] == pytest.approx(2.0)
    assert rows["unused_count"]["count"] == 0 and rows["unused_count"]["mean"] == 0.0

    # _remap_covariates LUT path with gaps, all-kept, empty, and non-null day_offset.
    dated = pa.table(
        {
            "row_id": pa.array([1, 3, 5, 9], pa.int32()),
            "covariate_id": pa.array([10, 10, 20, 30], pa.int64()),
            "value": pa.array([1.0, 2.0, 3.0, 4.0], pa.float32()),
            "day_offset": pa.array([-1, None, -5, -2], pa.int32()),
        },
        schema=covariates_schema(),
    )
    remapped = _remap_covariates(dated, np.array([3, 5], dtype=np.int64))
    assert remapped.column("row_id").to_pylist() == [0, 1]
    assert remapped.column("day_offset").to_pylist() == [None, -5]
    all_kept = _remap_covariates(dated.slice(0, 2), np.array([1, 3], dtype=np.int64))
    assert all_kept.column("row_id").to_pylist() == [0, 1]
    assert _remap_covariates(dated, np.array([100], dtype=np.int64)).num_rows == 0


def test_parquet_lz4_round_trip_and_cache_codec(cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    sample = pa.table(
        {
            "row_id": pa.array([0, 1, 2], pa.int64()),
            "val": pa.array([1.5, None, 3.25], pa.float32()),
            "tag": pa.array(["a", "b", "a"]).dictionary_encode(),
        }
    )
    lz4_path = tmp_path / "lz4_sample.parquet"
    write_parquet(sample, lz4_path, compression="lz4")
    meta = pq.ParquetFile(lz4_path).metadata
    assert meta.num_row_groups == 1
    assert meta.row_group(0).column(0).compression == "LZ4"
    assert read_parquet(lz4_path).equals(sample)

    cache_dir = tmp_path / "cache"
    data = extract(r_problem(), cdm, covariates=COVARIATES, cache=cache_dir)
    cached_parquets = sorted(cache_dir.rglob("*.parquet"))
    assert len(cached_parquets) == 3
    for path in cached_parquets:
        pf = pq.ParquetFile(path).metadata
        assert pf.num_row_groups >= 1
        assert pf.row_group(0).column(0).compression == "LZ4"

    save_dir = tmp_path / "saved"
    data.save(save_dir)
    saved_parquets = sorted(save_dir.glob("*.parquet"))
    assert len(saved_parquets) == 4
    for path in saved_parquets:
        pf = pq.ParquetFile(path).metadata
        assert pf.num_row_groups >= 1
        assert pf.row_group(0).column(0).compression == "ZSTD"


def test_extract_out_of_core_parquet_matches_in_memory_and_cleans_up(
    cdm: pg.CdmDatabase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import prognos._db.covariates as cov_sql

    covariates = Covariates(
        (
            Demographics(),
            Concepts(domain="condition", ancestors=True, window=Window(-365, -1)),
            Concepts(domain="condition", ancestors=True, window=Window(-30, -1)),
            Concepts(domain="drug", ancestors=True, eras=True, window=Window(-365, -1)),
        )
    )
    problem = r_problem()
    in_mem = extract(problem, cdm, covariates=covariates)
    expected_arrow = in_mem.covariate_data.to_arrow()
    expected_csr = in_mem.covariate_data.to_csr()
    expected_summary = in_mem.covariate_summary()

    monkeypatch.setattr(cov_sql, "_SPILL_ROWS", 10)
    monkeypatch.setattr(cov_sql, "_BASE_SPILL_ROWS", 10)

    disk_uncached = extract(problem, cdm, covariates=covariates)
    assert disk_uncached.covariate_data._table is None
    assert disk_uncached.covariate_data._path is not None
    owned_dir = disk_uncached.covariate_data._path.parent
    assert owned_dir.is_dir()
    assert disk_uncached.population.equals(in_mem.population)
    assert disk_uncached.covariate_data.to_arrow().equals(expected_arrow)
    csr_disk = disk_uncached.covariate_data.to_csr()
    assert csr_disk.shape == expected_csr.shape
    assert np.array_equal(csr_disk.indptr, expected_csr.indptr)
    assert np.array_equal(csr_disk.indices, expected_csr.indices)
    assert np.allclose(csr_disk.data, expected_csr.data, atol=0.0, rtol=0.0)
    assert disk_uncached.covariate_summary().equals(expected_summary)

    saved_dir = tmp_path / "spilled_saved"
    disk_uncached.save(saved_dir)
    loaded = PredictionData.load(saved_dir)
    assert loaded.covariate_data._table is None
    assert loaded.covariate_data._path is not None
    assert loaded.population.equals(in_mem.population)
    assert loaded.covariate_data.to_arrow().equals(expected_arrow)
    assert loaded.covariate_summary().equals(expected_summary)
    del loaded

    del disk_uncached
    gc.collect()
    assert not owned_dir.exists()

    cache_dir = tmp_path / "spilled_cache"
    cdm._adapter.statements.clear()
    cold = extract(problem, cdm, covariates=covariates, cache=cache_dir)
    cold_queries = covariate_queries(cdm)
    assert cold_queries > 0
    assert cold.covariate_data._table is None
    assert cold.covariate_data.to_arrow().equals(expected_arrow)
    assert cold.covariate_summary().equals(expected_summary)
    cold_owned = cold.covariate_data._path
    assert cold_owned is not None
    cold_owned_dir = cold_owned.parent
    del cold
    gc.collect()
    assert not cold_owned_dir.exists()

    cdm._adapter.statements.clear()
    warm = extract(problem, cdm, covariates=covariates, cache=cache_dir)
    assert covariate_queries(cdm) == 0
    assert warm.covariate_data._table is None
    assert warm.covariate_data.to_arrow().equals(expected_arrow)
    assert warm.covariate_summary().equals(expected_summary)
    warm_owned = warm.covariate_data._path
    assert warm_owned is not None
    warm_owned_dir = warm_owned.parent
    del warm
    gc.collect()
    assert not warm_owned_dir.exists()


def test_effective_spill_rows_ram_tiers(monkeypatch: pytest.MonkeyPatch) -> None:
    """_effective_spill_rows and _effective_base_spill_rows adapt to RAM unless monkeypatched."""
    import prognos._db.covariates as cov_sql

    monkeypatch.setattr(cov_sql, "_available_memory_bytes", lambda: None)
    assert cov_sql._effective_spill_rows() == 80_000_000
    assert cov_sql._effective_base_spill_rows() == 50_000_000

    monkeypatch.setattr(cov_sql, "_available_memory_bytes", lambda: 1 * 1024**3)
    assert cov_sql._effective_spill_rows() == 20_000_000
    assert cov_sql._effective_base_spill_rows() == 15_000_000

    monkeypatch.setattr(cov_sql, "_available_memory_bytes", lambda: 8 * 1024**3)
    assert cov_sql._effective_spill_rows() == int((0.25 * (8 * 1024**3)) // 36)
    assert cov_sql._effective_base_spill_rows() == int((0.20 * (8 * 1024**3)) // 48)

    monkeypatch.setattr(cov_sql, "_available_memory_bytes", lambda: 128 * 1024**3)
    assert cov_sql._effective_spill_rows() == 120_000_000
    assert cov_sql._effective_base_spill_rows() == 60_000_000

    monkeypatch.setattr(cov_sql, "_SPILL_ROWS", 123)
    monkeypatch.setattr(cov_sql, "_BASE_SPILL_ROWS", 456)
    assert cov_sql._effective_spill_rows() == 123
    assert cov_sql._effective_base_spill_rows() == 456


def test_uncached_prefilter_and_hardlink_parity(
    cdm: pg.CdmDatabase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uncached pre-filtered extract and extract_new match cached across spill modes."""
    import prognos._db.covariates as cov_sql
    from prognos._data import extract_new

    cache_dir = tmp_path / "cache_prefilter"
    for spill in (40_000_000, 10):
        monkeypatch.setattr(cov_sql, "_SPILL_ROWS", spill)
        cached = extract(r_problem(), cdm, covariates=COVARIATES, cache=cache_dir)
        uncached = extract(r_problem(), cdm, covariates=COVARIATES, cache=None)
        assert uncached.population.equals(cached.population)
        assert uncached.covariate_data.reference.equals(cached.covariate_data.reference)
        assert uncached.covariate_data.to_arrow().equals(cached.covariate_data.to_arrow())
        assert uncached.covariate_summary().equals(cached.covariate_summary())
        assert uncached.attrition.to_arrow().equals(cached.attrition.to_arrow())
        uncached_path = uncached.covariate_data._path
        del cached, uncached
        gc.collect()
        if uncached_path is not None:
            assert not uncached_path.parent.exists()

        # extract_new non-empty
        new_cache = tmp_path / f"new_cache_{spill}"
        cached_new = extract_new(
            r_problem(),
            cdm,
            covariates=COVARIATES,
            target=None,
            outcome=None,
            cohorts=None,
            cache=new_cache,
        )
        uncached_new = extract_new(
            r_problem(),
            cdm,
            covariates=COVARIATES,
            target=None,
            outcome=None,
            cohorts=None,
            cache=None,
        )
        assert uncached_new.population.equals(cached_new.population)
        assert uncached_new.covariate_data.reference.equals(cached_new.covariate_data.reference)
        assert uncached_new.covariate_data.to_arrow().equals(cached_new.covariate_data.to_arrow())

        # extract_new 0-row filtered case
        empty_prob = pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
            min_prior_observation=999_999,
        )
        empty_cached = extract_new(
            empty_prob,
            cdm,
            covariates=COVARIATES,
            target=None,
            outcome=None,
            cohorts=None,
            cache=new_cache,
        )
        empty_uncached = extract_new(
            empty_prob,
            cdm,
            covariates=COVARIATES,
            target=None,
            outcome=None,
            cohorts=None,
            cache=None,
        )
        assert empty_uncached.population.num_rows == 0
        assert empty_uncached.covariate_data.to_arrow().num_rows == 0
        assert empty_uncached.covariate_data.to_arrow().equals(
            empty_cached.covariate_data.to_arrow()
        )
        assert empty_uncached.covariate_data.reference.equals(empty_cached.covariate_data.reference)


def test_cached_identity_row_hardlink_preserves_cache(
    writable_cdm: pg.CdmDatabase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Identity-row spilled cache hardlinks without deleting cache files on GC."""
    import os

    import prognos._db.covariates as cov_sql

    schema = writable_cdm.cdm_schema
    writable_cdm._adapter.execute(
        f"""
        DELETE FROM {schema}.cohort
        WHERE cohort_definition_id = 1
          AND NOT EXISTS (
              SELECT 1 FROM {schema}.observation_period op
              WHERE op.person_id = cohort.subject_id
                AND cohort.cohort_start_date BETWEEN op.observation_period_start_date
                                                  AND op.observation_period_end_date
          )
        """
    )

    monkeypatch.setattr(cov_sql, "_SPILL_ROWS", 1)
    id_problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        first_entry_only=False,
        min_prior_observation=0,
        prior_outcome_lookback=None,
        incomplete_follow_up="keep",
    )
    id_cache = tmp_path / "id_cache"
    cold = extract(id_problem, writable_cdm, covariates=COVARIATES, cache=id_cache)
    cache_parquets = list(id_cache.rglob("covariates.parquet"))
    assert len(cache_parquets) == 1
    cache_file = cache_parquets[0]
    cold_path = cold.covariate_data._path
    assert cold_path is not None
    assert os.stat(cold_path).st_ino == os.stat(cache_file).st_ino
    expected_arrow = cold.covariate_data.to_arrow()
    del cold
    gc.collect()
    assert cache_file.exists()

    writable_cdm._adapter.statements.clear()
    warm = extract(id_problem, writable_cdm, covariates=COVARIATES, cache=id_cache)
    assert covariate_queries(writable_cdm) == 0
    warm_path = warm.covariate_data._path
    assert warm_path is not None
    assert os.stat(warm_path).st_ino == os.stat(cache_file).st_ino
    assert warm.covariate_data.to_arrow().equals(expected_arrow)
    del warm
    gc.collect()
    assert cache_file.exists()


def test_parquet_has_dated_events_short_circuit(tmp_path: Path) -> None:
    """_parquet_has_dated_events detects all-null day_offset across DuckDB and Arrow."""
    import duckdb

    from prognos._db.covariates import covariates_schema
    from prognos._engine.events import _parquet_has_dated_events, events_from_parquet

    row_ids = np.array([0, 1], dtype=np.int64)
    cov_ids = np.array([10, 20], dtype=np.int64)

    undated = pa.table(
        {
            "row_id": pa.array([0, 1], pa.int32()),
            "covariate_id": pa.array([10, 20], pa.int64()),
            "value": pa.array([1.0, 2.0], pa.float32()),
            "day_offset": pa.array([None, None], pa.int32()),
        },
        schema=covariates_schema(),
    )
    pa_undated = tmp_path / "pa_undated.parquet"
    pq.write_table(undated, pa_undated)
    assert _parquet_has_dated_events(pa_undated) is False
    assert events_from_parquet(pa_undated, row_ids=row_ids, covariate_ids=cov_ids) is None

    duck_undated = tmp_path / "duck_undated.parquet"
    con = duckdb.connect()
    try:
        con.execute(
            f"COPY (SELECT 0::INTEGER AS row_id, 10::BIGINT AS covariate_id, "
            f"1.0::FLOAT AS value, NULL::INTEGER AS day_offset) "
            f"TO '{duck_undated}' (FORMAT PARQUET, COMPRESSION LZ4)"
        )
    finally:
        con.close()
    assert _parquet_has_dated_events(duck_undated) is False
    assert events_from_parquet(duck_undated, row_ids=row_ids, covariate_ids=cov_ids) is None

    dated = pa.table(
        {
            "row_id": pa.array([0, 1], pa.int32()),
            "covariate_id": pa.array([10, 20], pa.int64()),
            "value": pa.array([1.0, 2.0], pa.float32()),
            "day_offset": pa.array([-5, None], pa.int32()),
        },
        schema=covariates_schema(),
    )
    pa_dated = tmp_path / "pa_dated.parquet"
    pq.write_table(dated, pa_dated)
    assert _parquet_has_dated_events(pa_dated) is True
    ev = events_from_parquet(pa_dated, row_ids=row_ids, covariate_ids=cov_ids)
    assert ev is not None and ev.day_offsets.tolist() == [-5]

    no_stats = tmp_path / "no_stats.parquet"
    pq.write_table(undated, no_stats, write_statistics=False)
    assert _parquet_has_dated_events(no_stats) is True
    assert events_from_parquet(no_stats, row_ids=row_ids, covariate_ids=cov_ids) is None
