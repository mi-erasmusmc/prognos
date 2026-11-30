"""collect: combining the zips that sites return, and journey 5 end to end."""

from __future__ import annotations

import dataclasses
import shutil
import warnings
import zipfile
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

import prognos as pg
import prognos._analysis as analysis_module
from prognos._analysis import _merged_order, _study_identity
from prognos._errors import DataError, SpecError
from prognos._validation import ValidationResult
from prognos.covariates import Concepts, Covariates, Demographics, Window

from .test_study_validations import needs

PROBLEM = pg.Problem(
    target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365), name="year"
)
SMALL = Covariates([Demographics(), Concepts(domain="condition", window=Window(-365, -1))])

cyclops = pytest.mark.cyclops


# --- The order of what is collected -------------------------------------------------------------


def _is_subsequence(part: list[str], whole: list[str]) -> bool:
    it = iter(whole)
    return all(name in it for name in part)


@given(
    st.integers(min_value=1, max_value=8).flatmap(
        lambda n: st.tuples(
            st.permutations([f"a{k}" for k in range(n)]),
            st.lists(st.lists(st.booleans(), min_size=n, max_size=n), min_size=1, max_size=4),
        )
    )
)
def test_the_merged_order_keeps_every_files_order(case: tuple[list[str], list[list[bool]]]) -> None:
    study, masks = case
    sequences = [[name for name, kept in zip(study, mask, strict=True) if kept] for mask in masks]
    position = _merged_order(sequences)
    merged = sorted(position, key=position.__getitem__)
    assert set(merged) == {name for sequence in sequences for name in sequence}
    for sequence in sequences:
        assert _is_subsequence(sequence, merged)
    # A file in which everything finished gives the study order exactly.
    if any(all(mask) for mask in masks):
        assert merged == study


def test_the_merged_order_places_an_item_that_failed_somewhere() -> None:
    # Site A lost the second analysis, site B the first.
    position = _merged_order([["a1", "a3"], ["a2", "a3"]])
    assert sorted(position, key=position.__getitem__) == ["a1", "a2", "a3"]


# --- collect with read_study_export patched --------------------------------------------------


@pytest.fixture(scope="module")
def finished(eunomia_network_study: analysis_module.StudyResult) -> analysis_module.StudyResult:
    return eunomia_network_study


def _source(provenance: pg.Provenance, database: str) -> pg.Provenance:
    assert provenance.source is not None
    return dataclasses.replace(
        provenance, source=dataclasses.replace(provenance.source, name=database)
    )


def _development(result: pg.DevelopmentResult, database: str) -> dict[str, Any]:
    return {
        "analysis": result.analysis,
        "model": result.model,
        "evaluation": dict(result.evaluation),
        "diagnostics": result.diagnostics,
        "data": None,
        "partition": None,
        "predictions": None,
        "provenance": _source(result.provenance, database),
    }


def _validation(result: ValidationResult, database: str, *, same: bool) -> dict[str, Any]:
    provenance = _source(result.provenance, database)
    recalibration = result.recalibration
    return {
        "validation": {
            "model": result.model,
            "problem": result.problem,
            "evaluation": result.evaluation,
            "coverage": result.coverage,
            "diagnostics": result.diagnostics,
            "attrition": result.attrition,
            "source": provenance.source,
            "same_source_as_development": same,
            "predictions": None,
            "data": None,
            "name": result._name,
            "provenance": provenance,
        },
        "recalibration": None
        if recalibration is None
        else {
            "model": recalibration.model,
            "evaluation": recalibration.evaluation,
            "method": recalibration.method,
            "parameters": dict(recalibration.parameters),
            "provenance": recalibration.provenance,
        },
    }


def _failure(name: str, database: str, stage: str) -> dict[str, str]:
    return {
        "analysis": name,
        "database": database,
        "kind": "validation" if name == "check" else "development",
        "stage": stage,
        "error": "E",
        "message": "",
    }


class Zips:
    """Stands in for read_study_export: a fake export for each file name."""

    def __init__(self) -> None:
        self.exports: dict[str, dict[str, Any]] = {}

    def add(
        self,
        path: Path,
        result: analysis_module.StudyResult,
        database: str,
        *,
        developments: tuple[str, ...] = ("first", "second"),
        validated: bool = True,
        failures: tuple[dict[str, str], ...] = (),
        identity: str = "same study",
        name: str = "network",
        min_cell_count: int = 5,
    ) -> Path:
        self.exports[str(path)] = {
            "name": name,
            "identity": identity,
            "min_cell_count": min_cell_count,
            "developments": [
                _development(r, database)
                for r in result.developments
                if r.analysis.name in developments
            ],
            "validations": [
                _validation(v, database, same=database == "site_a")
                for v in result.validations
                if validated
            ],
            "failures": list(failures),
        }
        return path


@pytest.fixture
def zips(monkeypatch: pytest.MonkeyPatch) -> Zips:
    fake = Zips()

    def read(path: Any) -> dict[str, Any]:  # noqa: ANN401
        return fake.exports[str(path)]

    monkeypatch.setattr("prognos._results.read_study_export", read)
    return fake


def _where(items: Any) -> list[tuple[str, str]]:  # noqa: ANN401
    out = []
    for item in items:
        name = item.analysis.name if isinstance(item, pg.DevelopmentResult) else item._name
        assert item.provenance.source is not None
        out.append((name, item.provenance.source.name))
    return out


@cyclops
def test_collect_orders_by_study_then_database(
    finished: analysis_module.StudyResult,
    zips: Zips,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = [
        zips.add(
            tmp_path / "c.zip",
            finished,
            "site_c",
            validated=False,
            failures=(_failure("check", "site_c", "evaluate"),),
        ),
        zips.add(tmp_path / "a.zip", finished, "site_a", min_cell_count=10),
        zips.add(
            tmp_path / "b.zip",
            finished,
            "site_b",
            developments=("second",),
            failures=(_failure("first", "site_b", "fit"),),
        ),
    ]
    combined = pg.collect(paths)
    assert _where(combined.developments) == [
        ("first", "site_a"),
        ("first", "site_c"),
        ("second", "site_a"),
        ("second", "site_b"),
        ("second", "site_c"),
    ]
    assert _where(combined.validations) == [("check", "site_a"), ("check", "site_b")]
    assert combined.validations[0].recalibration is not None
    assert sorted(combined.failures.column("analysis").to_pylist()) == ["check", "first"]

    # A failure keeps the kind its export recorded, and the development site is left
    # out of compare.
    rows = combined.compare("auroc").to_pylist()
    kinds = {(r["analysis"], r["database"]): r["kind"] for r in rows}
    assert kinds[("check", "site_c")] == "validation"
    assert kinds[("first", "site_b")] == "development"
    assert ("check", "site_a") not in kinds and ("check", "site_b") in kinds
    assert next(r for r in rows if r["database"] == "site_c" and r["analysis"] == "check")[
        "label"
    ] == ("validation")

    # The result exports again with the study's identity and the smallest minimum:
    # each item is written at the minimum its own site exported it with (site_a's at
    # 10), which a larger common minimum would override with counts the files lack.
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "prognos._export.export_study", lambda path, **arguments: seen.append(arguments)
    )
    combined.export(tmp_path / "again.zip")
    assert seen[0]["identity"] == "same study" and seen[0]["min_cell_count"] == 5
    assert seen[0]["name"] == "network"


@cyclops
def test_a_collected_result_has_no_patient_level_parts(
    finished: analysis_module.StudyResult, zips: Zips, tmp_path: Path
) -> None:
    combined = pg.collect([zips.add(tmp_path / "a.zip", finished, "site_a")])
    development = combined.developments[0]
    for part in ("data", "partition", "predictions"):
        with pytest.raises(DataError, match="exports hold no patient-level data"):
            getattr(development, part)
    with pytest.raises(DataError, match="exports hold no patient-level data"):
        _ = combined.validations[0].predictions
    # One file is enough, and the metrics are those of the site.
    assert combined.table().num_rows > 0
    original = finished.table().drop_columns(["database"])
    assert combined.table().drop_columns(["database"]).equals(original)


@cyclops
def test_collect_refuses_files_of_different_studies(
    finished: analysis_module.StudyResult, zips: Zips, tmp_path: Path
) -> None:
    first = zips.add(tmp_path / "round_one.zip", finished, "site_a")
    other = zips.add(
        tmp_path / "round_two.zip", finished, "site_b", identity="another", name="network-v2"
    )
    with pytest.raises(DataError, match="different studies") as raised:
        pg.collect([first, other])
    text = str(raised.value)
    for named in ("round_one.zip", "round_two.zip", "'network'", "'network-v2'"):
        assert named in text


@cyclops
def test_collect_refuses_two_files_from_one_database(
    finished: analysis_module.StudyResult, zips: Zips, tmp_path: Path
) -> None:
    first = zips.add(tmp_path / "monday.zip", finished, "site_a")
    # The second run of site A finished nothing; it is known by its failures.
    second = zips.add(
        tmp_path / "tuesday.zip",
        finished,
        "site_a",
        developments=(),
        validated=False,
        failures=(_failure("first", "site_a", "extract"),),
    )
    with pytest.raises(DataError, match="same database") as raised:
        pg.collect([first, second])
    assert "monday.zip" in str(raised.value) and "tuesday.zip" in str(raised.value)
    assert "'site_a'" in str(raised.value)


def test_collect_needs_a_list(tmp_path: Path) -> None:
    for wrong in (str(tmp_path / "a.zip"), tmp_path / "a.zip", []):
        with pytest.raises(SpecError, match="collect needs a list of files"):
            pg.collect(wrong)  # type: ignore[arg-type]


# --- With the real export and reader -----------------------------------------------------------


@cyclops
@needs("export_study", "read_study_export")
def test_an_exported_study_comes_back_through_collect(
    finished: analysis_module.StudyResult, tmp_path: Path
) -> None:
    finished.export(tmp_path / "site.zip")
    combined = pg.collect([tmp_path / "site.zip"])
    assert _where(combined.developments) == _where(finished.developments)
    assert _where(combined.validations) == _where(finished.validations)
    before = {
        (r["analysis"], r["metric"]): r["value"]
        for r in finished.table().to_pylist()
        if r["metric"] in ("auroc", "brier")
    }
    after = {
        (r["analysis"], r["metric"]): r["value"]
        for r in combined.table().to_pylist()
        if r["metric"] in ("auroc", "brier")
    }
    assert after == pytest.approx(before, abs=1e-9)
    with pytest.raises(DataError):
        _ = combined.developments[0].predictions


# --- Journey 5 ------------------------------------------------------------------------------------


def _site_copy(eunomia_file: Path, folder: Path, name: str, cohort_offset: int) -> Path:
    """Copy Eunomia as another database: its own CDM source name, perhaps other cohort ids."""
    import duckdb

    folder.mkdir(parents=True)
    copy = folder / "cdm.duckdb"
    shutil.copy(eunomia_file, copy)
    connection = duckdb.connect(str(copy))
    try:
        connection.execute("UPDATE cdm_source SET cdm_source_name = ?", [f"{name} database"])
        if cohort_offset:
            connection.execute(
                "UPDATE cohort SET cohort_definition_id = cohort_definition_id + ?",
                [cohort_offset],
            )
    finally:
        connection.close()
    return copy


PATIENT_LEVEL_COLUMNS = {"person_id", "row_id", "subject_id", "index_date", "risk"}
# The smoothed calibration curve is given on a fixed grid of risks, the same in every
# export, in a column called risk; no other file may have a column of that name.
RISK_GRID_FILE = "calibration_curve.csv"


def _assert_no_patient_level_file(archive: Path, folder: Path) -> None:
    import pyarrow.csv
    import pyarrow.parquet

    with zipfile.ZipFile(archive) as opened:
        names = opened.namelist()
        opened.extractall(folder)
    assert names
    for name in names:
        lowered = name.lower()
        assert not any(
            word in lowered for word in ("prediction", "population", "partition", "cache")
        ), name
        path = folder / name
        if name.endswith(".parquet"):
            columns = set(pyarrow.parquet.read_schema(path).names)
        elif name.endswith(".csv") and path.stat().st_size:
            columns = set(pyarrow.csv.read_csv(path).column_names)
        else:
            continue
        found = columns & PATIENT_LEVEL_COLUMNS
        if name.endswith("/" + RISK_GRID_FILE) or name == RISK_GRID_FILE:
            found -= {"risk"}
        assert not found, (name, found)


@cyclops
@pytest.mark.slow
@needs("export_study", "read_study_export", "save_validation", "load_validation")
def test_journey_5_runs_end_to_end(eunomia_file: Path, tmp_path: Path) -> None:
    """design/journeys.md, journey 5, as far as milestone 4 allows.

    Cohorts by id instead of Cohort.from_file (generation arrives in milestone 8), two
    fixed-variance logistic regressions instead of GradientBoosting (milestone 6), and
    three copies of Eunomia, each with its own CDM source name, as the sites. Site C
    keeps its cohorts under other ids.
    """
    pytest.importorskip("cyclops")
    offsets = {"site_a": 0, "site_b": 0, "site_c": 100}
    copies = {
        site: _site_copy(eunomia_file, tmp_path / site, site, offset)
        for site, offset in offsets.items()
    }
    mappings = {
        site: {1001: pg.Cohort(1 + offset), 1002: pg.Cohort(3 + offset)}
        for site, offset in offsets.items()
    }

    # The coordinator writes the study.
    problem = pg.Problem(
        target=pg.Cohort(1001, name="celecoxib"),
        outcome=pg.Cohort(1002, name="gi_bleed"),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )
    study = pg.Study.grid(
        name="gi-bleed-network",
        problems=[problem],
        estimators={
            "lasso": pg.LogisticRegression(variance=0.1),
            "boosting": pg.LogisticRegression(variance=0.01),
        },
    )
    study.save(tmp_path / "gi_bleed_network")

    # Each site runs it.
    returned = []
    for site, copy in copies.items():
        site_study = pg.Study.load(tmp_path / "gi_bleed_network")
        with pg.connect(copy, name=site) as cdm, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            checked = pg.check(site_study, cdm, cohorts=mappings[site])
            assert checked.ok, str(checked)
            results = pg.run(
                site_study, cdm, output=tmp_path / site / "results", cohorts=mappings[site]
            )
        assert results.failures.num_rows == 0, results.failures.to_pylist()
        archive = tmp_path / site / "results" / f"{site}.zip"
        results.export(archive)
        _assert_no_patient_level_file(archive, tmp_path / site / "unpacked")
        returned.append(archive)

    # The coordinator combines what comes back.
    combined = pg.collect(returned)
    table = combined.table()
    compared = combined.compare("auroc")
    assert table.num_rows > 0
    assert compared.num_rows == 6
    assert set(compared.column("database").to_pylist()) == set(offsets)
    assert all(value is not None for value in compared.column("value").to_pylist())
    # The same analysis has the same id at every site, whatever the site's cohort ids.
    ids: dict[str, set[str]] = {}
    for development in combined.developments:
        name = development.analysis.name
        assert name is not None
        ids.setdefault(name, set()).add(development.provenance.spec_hash)
    assert sorted(ids) == ["1/boosting", "1/lasso"]
    assert all(len(hashes) == 1 for hashes in ids.values())
    folders = [
        sorted(p.name for p in (tmp_path / site / "results" / "analyses").iterdir())
        for site in offsets
    ]
    assert folders[0] == folders[1] == folders[2]
    assert _study_identity(pg.Study.load(tmp_path / "gi_bleed_network")) == _study_identity(study)

    # Second round: every site validates the model developed at site A.
    site_a_model = combined.select(database="site_a").developments[0].model
    second_round = pg.Study(
        name="gi-bleed-validation",
        validations=[pg.ModelValidation(model=site_a_model, recalibrate=True)],
    )
    second_round.save(tmp_path / "gi_bleed_validation")
    returned = []
    for site, copy in copies.items():
        site_study = pg.Study.load(tmp_path / "gi_bleed_validation")
        with pg.connect(copy, name=site) as cdm, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = pg.run(
                site_study, cdm, output=tmp_path / site / "validation", cohorts=mappings[site]
            )
        assert results.failures.num_rows == 0, results.failures.to_pylist()
        archive = tmp_path / site / "validation" / f"{site}_validation.zip"
        results.export(archive)
        _assert_no_patient_level_file(archive, tmp_path / site / "unpacked_validation")
        returned.append(archive)

    validated = pg.collect(returned)
    slopes = validated.compare("calibration_slope")
    assert slopes.column("database").to_pylist() == ["site_b", "site_c"]
    assert set(slopes.column("kind").to_pylist()) == {"validation"}
    assert all(value is not None for value in slopes.column("value").to_pylist())
    assert validated.validations[0].recalibration is not None
    flags = {
        v.provenance.source.name: v.same_source_as_development  # type: ignore[union-attr]
        for v in validated.validations
    }
    assert flags == {"site_a": True, "site_b": False, "site_c": False}
    with_site_a = validated.compare("calibration_slope", include_development_site=True)
    assert with_site_a.column("database").to_pylist() == ["site_a", "site_b", "site_c"]
