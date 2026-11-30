"""check: a study against a database, without extracting anything."""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import duckdb
import pytest

import prognos as pg
from prognos._db.covariates import COVARIATE_TAG
from prognos._errors import SpecError
from prognos.covariates import (
    CohortPresence,
    Concepts,
    Covariates,
    Demographics,
    MeasurementValues,
    RiskScore,
    Window,
)
from prognos.extend import Estimator
from prognos.types import Check

COVARIATES = Covariates(
    [
        Demographics(),
        Concepts(domain="condition", window=Window(-365, -1), ancestors=True),
        CohortPresence(cohorts=[pg.Cohort(2, name="diclofenac")]),
    ]
)
PROBLEM = pg.Problem(
    target=pg.Cohort(1, name="celecoxib"), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
)
STUDY = pg.Study(name="s", analyses=[pg.Analysis(problem=PROBLEM, covariates=COVARIATES, name="a")])


def _by_id(diagnostics: pg.Diagnostics) -> dict[str, Check]:
    return {c.id: c for c in diagnostics.checks}


def _count_directly(eunomia_file: Path, cohort_id: int) -> int:
    with duckdb.connect(str(eunomia_file), read_only=True) as connection:
        row = connection.execute(
            "SELECT COUNT(*) FROM main.cohort WHERE cohort_definition_id = ?", [cohort_id]
        ).fetchone()
    assert row is not None
    return int(row[0])


def test_a_valid_study_passes_every_check_and_extracts_nothing(
    cdm: pg.CdmDatabase, eunomia_file: Path
) -> None:
    before = len(cdm._adapter.statements)
    started = time.perf_counter()
    diagnostics = pg.check(STUDY, cdm)
    elapsed = time.perf_counter() - started
    checks = _by_id(diagnostics)
    assert diagnostics.ok and all(c.status == "pass" for c in checks.values())
    assert set(checks) == {
        "specification.a",
        "cohort.1",
        "cohort.3",
        "cohort.2",
        "cdm.person",
        "cdm.observation_period",
        "cdm.condition_occurrence",
        "vocabulary.concept",
        "vocabulary.concept_ancestor",
    }
    for cohort_id in (1, 2, 3):
        n = _count_directly(eunomia_file, cohort_id)
        assert checks[f"cohort.{cohort_id}"].value == n
        assert f"{n} entries" in checks[f"cohort.{cohort_id}"].message
    assert "(celecoxib)" in checks["cohort.1"].message
    # One count of the cohorts and one empty query per table: no covariate query, no
    # cohort-row table, nothing created, no row of a clinical table read.
    statements = cdm._adapter.statements[before:]
    assert not any(s.startswith(COVARIATE_TAG) for s in statements)
    assert not any("CREATE" in s.upper() or "INSERT" in s.upper() for s in statements)
    counts = [s for s in statements if "cohort_definition_id IN" in s]
    probes = [s for s in statements if s.endswith("WHERE 1 = 0")]
    assert len(counts) == 1 and len(probes) == 5
    assert len(statements) == len(counts) + len(probes)
    assert elapsed < 5


def test_check_reads_cohorts_through_the_mapping_as_run_does(
    cdm: pg.CdmDatabase, eunomia_file: Path
) -> None:
    moved = dataclasses.replace(
        PROBLEM, target=pg.Cohort(1001, name="celecoxib"), outcome=pg.Cohort(1003)
    )
    study = pg.Study(name="s", analyses=[pg.Analysis(problem=moved, covariates=COVARIATES)])
    unmapped = _by_id(pg.check(study, cdm))
    assert unmapped["cohort.1001"].status == "fail" and unmapped["cohort.1003"].status == "fail"
    assert unmapped["cohort.1001"].value == 0
    assert "has no entries" in unmapped["cohort.1001"].message
    mapped = pg.check(study, cdm, cohorts={1001: pg.Cohort(1), 1003: pg.Cohort(3)})
    checks = _by_id(mapped)
    assert mapped.ok
    assert checks["cohort.1001"].value == _count_directly(eunomia_file, 1)
    assert "cohort 1 of main.cohort" in checks["cohort.1001"].message
    assert "specification.analysis_1" in checks


def test_a_mapping_key_that_names_no_cohort_of_the_study_fails(cdm: pg.CdmDatabase) -> None:
    # A typo was ignored, and the cohort read under its own id (review finding T11).
    checks = _by_id(pg.check(STUDY, cdm, cohorts={1001: pg.Cohort(1)}))
    assert checks["cohorts.mapping"].status == "fail"
    assert "no cohort of the study: 1001" in checks["cohorts.mapping"].message
    assert "1, 2, 3" in checks["cohorts.mapping"].message
    before = len(cdm._adapter.statements)
    with pytest.raises(pg.SpecError, match="no cohort of the study: 1001"):
        pg.run(STUDY, cdm, cohorts={1001: pg.Cohort(1)})
    assert len(cdm._adapter.statements) == before
    # Two covariate cohorts of one analysis read from one cohort here.
    two = Covariates([Demographics(), CohortPresence(cohorts=[pg.Cohort(2), pg.Cohort(4)])])
    study = pg.Study(name="s", analyses=[pg.Analysis(problem=PROBLEM, covariates=two)])
    checks = _by_id(pg.check(study, cdm, cohorts={4: pg.Cohort(2)}))
    assert "from the same cohort 2" in checks["cohorts.mapping"].message


def test_a_database_without_a_cdm_source_name_is_warned_about(
    eunomia_file: Path, tmp_path: Path
) -> None:
    # Without it, same_source_as_development rests on connection names (review T3).
    copy = tmp_path / "unnamed.duckdb"
    copy.write_bytes(eunomia_file.read_bytes())
    with duckdb.connect(str(copy)) as connection:
        connection.execute("DELETE FROM main.cdm_source")
    with pg.connect(copy) as cdm:
        checks = _by_id(pg.check(STUDY, cdm))
    assert checks["cdm.cdm_source_name"].status == "warn"
    assert "connect(name=...)" in checks["cdm.cdm_source_name"].message


def test_an_empty_covariate_cohort_warns_and_an_empty_target_fails(cdm: pg.CdmDatabase) -> None:
    covariates = Covariates([Demographics(), CohortPresence(cohorts=[pg.Cohort(77)])])
    study = pg.Study(
        name="s",
        analyses=[
            pg.Analysis(problem=PROBLEM, covariates=covariates),
            pg.Analysis(problem=dataclasses.replace(PROBLEM, target=pg.Cohort(78))),
        ],
    )
    checks = _by_id(pg.check(study, cdm))
    assert (
        checks["cohort.77"].status == "warn" and "a covariate only" in checks["cohort.77"].message
    )
    assert (
        checks["cohort.78"].status == "fail" and "target or outcome" in checks["cohort.78"].message
    )


def test_a_cohort_used_as_target_and_as_covariate_fails_when_empty(cdm: pg.CdmDatabase) -> None:
    covariates = Covariates([Demographics(), CohortPresence(cohorts=[pg.Cohort(79)])])
    study = pg.Study(
        name="s",
        analyses=[
            pg.Analysis(problem=PROBLEM, covariates=covariates),
            pg.Analysis(problem=dataclasses.replace(PROBLEM, outcome=pg.Cohort(79))),
        ],
    )
    assert _by_id(pg.check(study, cdm))["cohort.79"].status == "fail"


def test_a_small_cohort_is_counted_but_its_size_not_shown(writable_cdm: pg.CdmDatabase) -> None:
    cdm = writable_cdm
    cdm._adapter.execute(
        "INSERT INTO main.cohort SELECT 50, subject_id, cohort_start_date, cohort_end_date "
        "FROM main.cohort WHERE cohort_definition_id = 1 ORDER BY subject_id LIMIT 3"
    )
    study = pg.Study(
        name="s", analyses=[pg.Analysis(problem=dataclasses.replace(PROBLEM, target=pg.Cohort(50)))]
    )
    diagnostics = pg.check(study, cdm)
    small = _by_id(diagnostics)["cohort.50"]
    assert small.status == "pass" and small.value is None
    assert "fewer than 5 entries" in small.message
    line = next(line for line in str(diagnostics).splitlines() if "Cohort 50" in line)
    assert "3" not in line.replace("Cohort 50", "")
    assert "3" not in json.dumps(
        [r for r in diagnostics.to_arrow().to_pylist() if r["id"] == "cohort.50"]
    ).replace("cohort.50", "").replace("Cohort 50", "")


def test_a_missing_table_fails_with_its_name(writable_cdm: pg.CdmDatabase) -> None:
    cdm = writable_cdm
    cdm._adapter.execute("DROP TABLE main.concept_ancestor")
    covariates = Covariates(
        [Demographics(), MeasurementValues(window=Window(-365, -1)), RiskScore(score="dcsi")]
    )
    study = pg.Study(name="s", analyses=[pg.Analysis(problem=PROBLEM, covariates=covariates)])
    diagnostics = pg.check(study, cdm)
    checks = _by_id(diagnostics)
    assert not diagnostics.ok
    assert checks["vocabulary.concept_ancestor"].status == "fail"
    assert (
        "concept_ancestor is not in the schema main"
        in checks["vocabulary.concept_ancestor"].message
    )
    for present in ("cdm.measurement", "cdm.condition_era", "vocabulary.concept_relationship"):
        assert checks[present].status == "pass"


@dataclasses.dataclass(frozen=True)
class Unregistered(Estimator):
    strength: float = 1.0


def test_a_specification_this_prognos_cannot_run_fails(cdm: pg.CdmDatabase) -> None:
    overlapping = Covariates([Demographics(), Concepts(domain="drug", window=Window(-30, 0))])
    same_day = dataclasses.replace(PROBLEM, time_at_risk=pg.TimeAtRisk(0, 365))
    study = pg.Study(
        name="s",
        analyses=[
            pg.Analysis(problem=PROBLEM, estimator=Unregistered(), name="extension"),
            pg.Analysis(problem=PROBLEM, covariates=Covariates([Demographics()]), name="fine"),
        ],
        validations=[pg.ModelValidation(model="no/such/model", name="missing")],
    )
    # A covariate window that reaches into the time-at-risk never gets as far as a
    # study: the analysis cannot be built.
    with pytest.raises(SpecError, match="overlaps the time-at-risk"):
        pg.Analysis(problem=same_day, covariates=overlapping, name="window")
    checks = _by_id(pg.check(study, cdm))
    assert checks["specification.extension"].status == "fail"
    assert "cannot be fitted" in checks["specification.extension"].message
    assert checks["specification.fine"].status == "pass"
    assert checks["specification.missing"].status == "fail"
    # A failed specification adds no cohort or table checks of its own.
    assert "cdm.drug_exposure" not in checks and "cdm.drug_era" not in checks
    assert "cdm.person" in checks


def test_a_cohort_given_only_as_a_definition_must_be_mapped(cdm: pg.CdmDatabase) -> None:
    definition = json.dumps({"PrimaryCriteria": {"CriteriaList": []}})
    problem = dataclasses.replace(
        PROBLEM, target=pg.Cohort(1001, name="from ATLAS", definition=definition)
    )
    study = pg.Study(name="s", analyses=[pg.Analysis(problem=problem)])
    unmapped = _by_id(pg.check(study, cdm))["cohort.1001"]
    assert unmapped.status == "fail"
    assert pg.check(study, cdm, cohorts={1001: pg.Cohort(1)}).ok


@pytest.mark.postgresql
def test_check_on_postgresql_agrees_with_duckdb(
    pg_cdm: pg.CdmDatabase, cdm: pg.CdmDatabase
) -> None:
    on_postgresql = pg.check(STUDY, pg_cdm)
    on_duckdb = pg.check(STUDY, cdm)
    assert on_postgresql.ok
    assert [(c.id, c.status, c.value) for c in on_postgresql.checks] == [
        (c.id, c.status, c.value) for c in on_duckdb.checks
    ]


@pytest.mark.cyclops
def test_check_and_run_refuse_survival_validation_horizons_beyond_model(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    from prognos._errors import DataError

    pytest.importorskip("cyclops")
    data = pg.extract(PROBLEM, cdm, covariates=Covariates([Demographics()]))
    model = pg.fit(pg.CoxRegression(), data, pg.split(data, seed=1), seed=1)
    model.save(tmp_path / "cox")
    study = pg.Study(
        name="bad_horizon",
        validations=[pg.ModelValidation(model=str(tmp_path / "cox"), horizons=[999], name="coxv")],
    )
    diag = _by_id(pg.check(study, cdm))
    assert diag["specification.coxv"].status == "fail"
    with pytest.raises(DataError):
        pg.run(study, cdm, output=tmp_path / "out")
    assert not (tmp_path / "out" / "validations").exists()
