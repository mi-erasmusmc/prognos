"""Studies: building them, running them with resumption, and reading their results."""

from __future__ import annotations

import dataclasses
import json
import logging
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import prognos as pg
import prognos._analysis as analysis_module
from prognos._codec import decode, encode
from prognos._errors import DataError, SpecError
from prognos.covariates import Concepts, Covariates, Demographics, Window

PROBLEM = pg.Problem(
    target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365), name="year"
)
SHORT = dataclasses.replace(PROBLEM, time_at_risk=pg.TimeAtRisk(1, 90), name="quarter")
SMALL = Covariates([Demographics(), Concepts(domain="condition", window=Window(-365, -1))])


# --- Study and Study.grid: no database --------------------------------------------------


def test_a_study_converts_lists_to_tuples_and_round_trips_through_the_codec() -> None:
    first = pg.Analysis(problem=PROBLEM, name="a")
    study = pg.Study(name="s", analyses=[first], description="what for")
    assert study.analyses == (first,)
    assert study.validations == ()
    assert decode(encode(study), pg.Study) == study


@pytest.mark.parametrize(
    ("arguments", "match"),
    [
        ({"name": ""}, "Study.name must be a non-empty name"),
        ({"name": "a/b"}, "Study.name must be a non-empty name"),
        ({"name": "s", "analyses": [PROBLEM]}, "Study.analyses must hold only Analysis"),
        ({"name": "s", "analyses": pg.Analysis(problem=PROBLEM)}, "must be a sequence"),
        ({"name": "s", "validations": ["model"]}, "Study.validations must hold only"),
        ({"name": "s", "min_cell_count": -1}, "Study.min_cell_count must be at least 0"),
        ({"name": "s", "min_cell_count": 5.0}, "Study.min_cell_count must be a whole number"),
        ({"name": "s", "description": None}, "Study.description must be text"),
    ],
)
def test_a_study_is_validated_when_built(arguments: dict[str, Any], match: str) -> None:
    with pytest.raises(SpecError, match=match):
        pg.Study(**arguments)


def test_grid_orders_and_names_analyses() -> None:
    unnamed = dataclasses.replace(PROBLEM, name=None)
    study = pg.Study.grid(
        name="g",
        problems=[PROBLEM, unnamed],
        estimators={
            "lasso": pg.LogisticRegression(),
            "ridge": pg.LogisticRegression(penalty="ridge"),
        },
        covariates=[None, SMALL],
        split=pg.Split(test_fraction=0.3),
        min_cell_count=10,
        seed=7,
    )
    assert [a.name for a in study.analyses] == [
        "year/lasso/1",
        "year/lasso/2",
        "year/ridge/1",
        "year/ridge/2",
        "2/lasso/1",
        "2/lasso/2",
        "2/ridge/1",
        "2/ridge/2",
    ]
    assert study.min_cell_count == 10
    first = study.analyses[1]
    assert first.problem == PROBLEM and first.covariates == SMALL
    assert first.split == pg.Split(test_fraction=0.3) and first.seed == 7
    assert first.estimator == pg.LogisticRegression()


def test_grid_tells_estimators_of_one_class_apart_and_drops_a_single_covariate_set() -> None:
    study = pg.Study.grid(
        name="g",
        problems=[PROBLEM],
        estimators=[pg.LogisticRegression(), pg.LogisticRegression(penalty="ridge"), pg.MLP()],
    )
    assert [a.name for a in study.analyses] == [
        "year/LogisticRegression_1",
        "year/LogisticRegression_2",
        "year/MLP",
    ]
    assert all(a.covariates is None for a in study.analyses)


@pytest.mark.parametrize(
    ("arguments", "match"),
    [
        ({"problems": [], "estimators": [pg.LogisticRegression()]}, "problems must be"),
        ({"problems": [PROBLEM], "estimators": []}, "estimators must be"),
        ({"problems": [PROBLEM], "estimators": [PROBLEM]}, "estimators must be"),
        (
            {"problems": [PROBLEM], "estimators": [pg.LogisticRegression()], "covariates": []},
            "covariates must be",
        ),
    ],
)
def test_grid_refuses_empty_or_wrong_lists(arguments: dict[str, Any], match: str) -> None:
    with pytest.raises(SpecError, match=match):
        pg.Study.grid(name="g", **arguments)


# --- run on Eunomia -----------------------------------------------------------------------

cyclops = pytest.mark.cyclops


class Calls:
    """Counts calls of fit and extract inside run, and makes chosen fits fail."""

    def __init__(self) -> None:
        self.fits: list[str] = []
        self.extracts: list[str] = []
        self.failing: set[float] = set()


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[Calls]:
    counter = Calls()
    # `run` extracts through extract_with_cohorts, which also takes the site's cohorts.
    real_fit, real_extract = analysis_module.fit, analysis_module.extract_with_cohorts

    def fit(estimator: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        counter.fits.append(repr(estimator))
        if getattr(estimator, "variance", None) in counter.failing:
            raise RuntimeError("the fit was made to fail")
        return real_fit(estimator, *args, **kwargs)

    def extract(problem: pg.Problem, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        counter.extracts.append(problem.name or "")
        return real_extract(problem, *args, **kwargs)

    monkeypatch.setattr(analysis_module, "fit", fit)
    monkeypatch.setattr(analysis_module, "extract_with_cohorts", extract)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield counter


def _fixed(variance: float) -> pg.LogisticRegression:
    return pg.LogisticRegression(variance=variance)


def _study(*variances: float, problems: tuple[pg.Problem, ...] = (PROBLEM,)) -> pg.Study:
    return pg.Study.grid(
        name="resume",
        problems=list(problems),
        estimators={f"v{v}": _fixed(v) for v in variances},
        covariates=[SMALL],
    )


@cyclops
def test_run_without_output_shares_extractions_in_memory_and_writes_nothing(
    cdm: pg.CdmDatabase,
    calls: Calls,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_bootstrap: None,
) -> None:
    pytest.importorskip("cyclops")
    monkeypatch.chdir(tmp_path)
    study = _study(0.05, 0.1, problems=(PROBLEM, SHORT))
    results = pg.run(study, cdm)
    assert calls.extracts == ["year", "quarter"]
    assert len(calls.fits) == 4
    assert [r.analysis.name for r in results.developments] == [
        "year/v0.05",
        "year/v0.1",
        "quarter/v0.05",
        "quarter/v0.1",
    ]
    # Analyses of one problem share the data and, through the seed, the partition.
    first, second = results.developments[:2]
    assert first.data is second.data
    assert first.partition.to_arrow().equals(second.partition.to_arrow())
    assert results.failures.num_rows == 0
    assert list(tmp_path.iterdir()) == []


@cyclops
def test_a_failed_analysis_is_recorded_and_only_it_runs_again(
    cdm: pg.CdmDatabase, calls: Calls, tmp_path: Path, no_bootstrap: None
) -> None:
    pytest.importorskip("cyclops")
    output = tmp_path / "out"
    study = _study(0.05, 0.1, 0.2)
    calls.failing = {0.1}
    first = pg.run(study, cdm, output=output)
    assert [r.analysis.name for r in first.developments] == ["year/v0.05", "year/v0.2"]
    failures = first.failures.to_pylist()
    assert failures == [
        {
            "analysis": "year/v0.1",
            "database": first.developments[0].provenance.source.name,  # type: ignore[union-attr]
            "kind": "development",
            "stage": "fit",
            "error": "RuntimeError",
            "message": "the fit was made to fail",
        }
    ]
    assert len(calls.fits) == 3 and len(calls.extracts) == 1
    assert len(list((output / "failures").iterdir())) == 1
    assert "year/v0.1  " in str(first) and "in fit: RuntimeError" in str(first)

    # Fixed, and run again: only the failed analysis runs, on the cached extraction.
    calls.failing = set()
    calls.fits.clear()
    calls.extracts.clear()
    second = pg.run(study, cdm, output=output)
    assert len(calls.fits) == 1 and "0.1" in calls.fits[0]
    assert calls.extracts == ["year"]
    assert [r.analysis.name for r in second.developments] == [
        "year/v0.05",
        "year/v0.1",
        "year/v0.2",
    ]
    assert second.failures.num_rows == 0
    assert list((output / "failures").iterdir()) == []
    assert second.table().num_rows > 0
    kept = second.select(analysis="year/v0.05").table()
    assert kept.equals(first.select(analysis="year/v0.05").table())

    # Nothing left to do: a third run fits nothing and extracts nothing.
    calls.fits.clear()
    calls.extracts.clear()
    third = pg.run(study, cdm, output=output)
    assert calls.fits == [] and calls.extracts == []
    assert third.table().equals(second.table())
    loaded = third.developments[1]
    assert (
        loaded.predictions["test"]
        .to_arrow()
        .equals(second.developments[1].predictions["test"].to_arrow())
    )

    # resume=False runs everything again.
    pg.run(study, cdm, output=output, resume=False)
    assert len(calls.fits) == 3


@cyclops
def test_a_changed_analysis_runs_again_and_a_renamed_one_does_not(
    cdm: pg.CdmDatabase, calls: Calls, tmp_path: Path, no_bootstrap: None
) -> None:
    pytest.importorskip("cyclops")
    output = tmp_path / "out"
    pg.run(_study(0.05, 0.1), cdm, output=output)
    calls.fits.clear()
    changed = _study(0.05, 0.3)
    again = pg.run(changed, cdm, output=output)
    assert len(calls.fits) == 1 and "0.3" in calls.fits[0]
    assert [r.analysis.name for r in again.developments] == ["year/v0.05", "year/v0.3"]

    calls.fits.clear()
    # Every name may change: the analysis's, the problem's, its cohorts' and the
    # covariates'. None is part of the hash, so nothing runs again.
    problem = dataclasses.replace(
        PROBLEM,
        name="new problem",
        target=pg.Cohort(1, name="new target"),
        outcome=pg.Cohort(3, name="new outcome"),
    )
    renamed = pg.Study(
        name="resume",
        analyses=[
            dataclasses.replace(a, name=f"new {a.name}", problem=problem) for a in changed.analyses
        ],
    )
    third = pg.run(renamed, cdm, output=output)
    assert calls.fits == []
    assert [r.analysis.name for r in third.developments] == ["new year/v0.05", "new year/v0.3"]
    for result in third.developments:
        assert result.analysis.problem == problem
        assert result.analysis.problem.target.name == "new target"
        assert result.model.problem.name == "new problem"
        assert result.model.problem.outcome.name == "new outcome"
        assert result.data.problem.name == "new problem"

    # Nested renames (problem/cohort/covariate) propagate even when analysis.name is unchanged.
    calls.fits.clear()
    nested_problem = dataclasses.replace(
        PROBLEM,
        name="nested problem",
        target=pg.Cohort(1, name="nested target"),
        outcome=pg.Cohort(3, name="nested outcome"),
    )
    nested_cov = Covariates(
        [
            Demographics(name="nested_demo"),
            Concepts(domain="condition", window=Window(-365, -1), name="nested_cond"),
        ]
    )
    nested_renamed = pg.Study(
        name="resume",
        analyses=[
            dataclasses.replace(a, problem=nested_problem, covariates=nested_cov)
            for a in changed.analyses
        ],
    )
    fourth = pg.run(nested_renamed, cdm, output=output)
    assert calls.fits == []
    assert [r.analysis.name for r in fourth.developments] == ["year/v0.05", "year/v0.3"]
    for result in fourth.developments:
        assert result.analysis.problem == nested_problem
        assert result.analysis.covariates == nested_cov
        assert result.model.problem.target.name == "nested target"
        assert result.model.covariates == nested_cov
        assert result.data.problem.name == "nested problem"


@cyclops
def test_one_extraction_per_target_is_shared_through_the_cache(
    cdm: pg.CdmDatabase,
    calls: Calls,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    no_bootstrap: None,
) -> None:
    pytest.importorskip("cyclops")
    study = _study(0.05, problems=(PROBLEM, SHORT))
    with caplog.at_level(logging.INFO, logger="prognos"):
        results = pg.run(study, cdm, output=tmp_path / "out")
    assert len(results.developments) == 2
    reused = [r for r in caplog.records if "Reusing the cached extraction" in r.getMessage()]
    assert len(reused) == 1
    assert (tmp_path / "out" / "cache").is_dir()


@cyclops
def test_a_failed_extraction_fails_every_analysis_that_needs_it_once(
    cdm: pg.CdmDatabase, calls: Calls, no_bootstrap: None
) -> None:
    pytest.importorskip("cyclops")
    missing = dataclasses.replace(PROBLEM, target=pg.Cohort(99), name="missing")
    study = _study(0.05, 0.1, problems=(missing, PROBLEM))
    results = pg.run(study, cdm)
    assert calls.extracts == ["missing", "year"]
    failures = results.failures.to_pylist()
    assert [(f["analysis"], f["stage"], f["error"]) for f in failures] == [
        ("missing/v0.05", "extract", "CohortError"),
        ("missing/v0.1", "extract", "CohortError"),
    ]
    assert len(results.developments) == 2

    compared = results.compare("auroc").to_pylist()
    assert [row["analysis"] for row in compared] == [
        "year/v0.05",
        "year/v0.1",
        "missing/v0.05",
        "missing/v0.1",
    ]
    assert all(row["value"] is not None for row in compared[:2])
    assert compared[2]["value"] is None and "failed in extract" in compared[2]["reason"]
    assert results.compare("c_index").column("reason").to_pylist()[0] == (
        "c_index is not computed for a binary evaluation."
    )
    assert results.compare("auroc", label="validation").column("value").null_count == 4

    table = results.table()
    assert set(table.column("analysis").to_pylist()) == {"year/v0.05", "year/v0.1"}
    assert set(table.column("label").to_pylist()) == {"test"}
    assert table.column("same_source_as_development").to_pylist() == [True] * table.num_rows
    assert results.table(label="cv").column("label").unique().to_pylist() == ["cv"]
    database = results.developments[0].provenance.source.name  # type: ignore[union-attr]
    assert results.select(database="elsewhere").developments == ()
    only = results.select(analysis="missing/v0.1", database=database)
    assert only.developments == () and only.failures.num_rows == 1

    text = str(results)
    assert "2 analyses finished, 2 failed" in text
    assert "missing/v0.1" in text and "CohortError" in text
    assert "cohort_definition_id" not in text  # messages stay in .failures
    assert "<table>" in results._repr_html_()


@cyclops
def test_run_maps_study_cohorts_to_local_ones(
    cdm: pg.CdmDatabase, calls: Calls, no_bootstrap: None
) -> None:
    pytest.importorskip("cyclops")
    renumbered = dataclasses.replace(PROBLEM, target=pg.Cohort(1001), outcome=pg.Cohort(1003))
    study = _study(0.05, problems=(renumbered,))
    results = pg.run(study, cdm, cohorts={1001: pg.Cohort(1), 1003: pg.Cohort(3)})
    plain = pg.run(_study(0.05), cdm)
    [result] = results.developments
    # The analysis keeps the study's ids, so it is the same analysis at every site; the
    # mapping only says where its cohorts are here.
    assert result.analysis.problem.target == pg.Cohort(1001)
    assert result.analysis.problem.outcome == pg.Cohort(1003)
    assert result.model.problem.target == pg.Cohort(1001)
    assert result.attrition.to_arrow().equals(plain.developments[0].attrition.to_arrow())
    assert result.evaluation["test"].metrics.equals(
        plain.developments[0].evaluation["test"].metrics
    )


def test_run_checks_its_arguments_before_any_work(tmp_path: Path) -> None:
    study = pg.Study(name="s", analyses=[pg.Analysis(problem=PROBLEM)])
    afile = tmp_path / "file"
    afile.write_text("")

    class NoDatabase(pg.CdmDatabase):
        def __init__(self) -> None:
            pass

    with pytest.raises(SpecError, match="run got the wrong kind of value for study"):
        pg.run(PROBLEM, NoDatabase())  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="run got an invalid threads"):
        pg.run(study, NoDatabase(), threads=0)
    with pytest.raises(SpecError, match="extensions"):
        pg.run(study, NoDatabase(), extensions="mylab")
    # A model to validate that cannot be read stops the run before any work.
    validating = pg.Study(name="v", validations=[pg.ModelValidation(model=tmp_path / "none")])
    with pytest.raises(DataError, match="none"):
        pg.run(validating, NoDatabase())
    with pytest.raises(SpecError, match="output must be a folder"):
        pg.run(study, NoDatabase(), output=afile)


@cyclops
def test_a_saved_failure_record_names_the_analysis_hash(
    eunomia_file: Path, calls: Calls, tmp_path: Path
) -> None:
    pytest.importorskip("cyclops")
    calls.failing = {0.1}
    study = _study(0.1)
    with pg.eunomia() as cdm:
        pg.run(study, cdm, output=tmp_path)
    [record] = list((tmp_path / "failures").iterdir())
    document = json.loads(record.read_text())
    assert record.stem == document["analysis_hash"]
    assert document["stage"] == "fit"


# --- Journey 3 ----------------------------------------------------------------------------


@cyclops
@pytest.mark.slow
def test_journey_3_runs_end_to_end(
    eunomia_file: Path, calls: Calls, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """design/journeys.md, journey 3, on Eunomia instead of ohdsi.duckdb."""
    pytest.importorskip("cyclops")
    output = tmp_path / "results/tar-sensitivity"
    cdm = pg.eunomia()
    problems = [
        pg.Problem(target=pg.Cohort(target), outcome=pg.Cohort(3), time_at_risk=window)
        for target in (1, 4)
        for window in (pg.TimeAtRisk(1, 365), pg.TimeAtRisk(1, 90))
    ]
    study = pg.Study.grid(
        name="tar-sensitivity",
        problems=problems,
        estimators=[pg.LogisticRegression(), pg.XGBoost()],
    )
    with caplog.at_level(logging.INFO, logger="prognos"):
        results = pg.run(study, cdm, output=output, threads=8)

    failures = results.failures
    table = results.table()
    compared = results.compare("auroc")
    first = results.developments[0]
    tar, brier = first.analysis.problem.time_at_risk, first.evaluation["cv"].metric("brier")

    lasso = [f"{p}/LogisticRegression" for p in (1, 2, 3, 4)]
    boosting = [f"{p}/XGBoost" for p in (1, 2, 3, 4)]
    expected_order = [
        name for p in range(1, 5) for name in (f"{p}/LogisticRegression", f"{p}/XGBoost")
    ]
    assert failures.num_rows == 0, failures.to_pylist()
    assert [r.analysis.name for r in results.developments] == expected_order
    assert tar == pg.TimeAtRisk(1, 365)
    assert brier.value is not None and 0 < brier.value < 0.25
    assert compared.num_rows == 8
    assert set(table.column("analysis").to_pylist()) == set(lasso) | set(boosting)
    # Extraction runs once per target cohort and is reused across windows and models:
    # each problem labels its population, and the second problem of each target reads
    # the cohort rows and covariates from the cache.
    assert len(calls.extracts) == 4
    reused = [r for r in caplog.records if "Reusing the cached extraction" in r.getMessage()]
    assert len(reused) == 2

    # A rerun with the same output skips what is finished.
    calls.fits.clear()
    again = pg.run(study, cdm, output=output, threads=8)
    assert calls.fits == []
    assert again.table().equals(table)
    cdm.close()


@cyclops
def test_a_result_from_other_cohort_rows_or_another_database_is_not_reused(
    eunomia_file: Path, calls: Calls, tmp_path: Path, no_bootstrap: None
) -> None:
    # Found by the milestone 3 review: the folder of a finished analysis is named by the
    # hash of the analysis alone, so a rerun returned the result made before a cohort was
    # generated again, or on another database.
    import shutil

    pytest.importorskip("cyclops")
    output = tmp_path / "out"
    copy = tmp_path / "site.duckdb"
    shutil.copy(eunomia_file, copy)
    study = _study(0.05)
    with pg.connect(copy, work_schema="main") as cdm:
        first = pg.run(study, cdm, output=output)
        assert len(calls.fits) == 1
        calls.fits.clear()
        assert pg.run(study, cdm, output=output).developments and calls.fits == []
        # The target cohort is generated again with fewer people.
        cdm._adapter.execute(
            "DELETE FROM cohort WHERE cohort_definition_id = 1 AND subject_id % 2 = 0"
        )
        second = pg.run(study, cdm, output=output)
    assert len(calls.fits) == 1
    before = first.developments[0].data.population.num_rows
    assert second.developments[0].data.population.num_rows < before

    # The same analysis and output folder on a database with another name.
    calls.fits.clear()
    with pg.connect(copy, name="another site") as other:
        pg.run(study, other, output=output)
    assert len(calls.fits) == 1


def test_run_refuses_an_output_folder_whose_parts_are_files(tmp_path: Path) -> None:
    (tmp_path / "failures").write_text("")
    with pg.eunomia() as cdm, pytest.raises(SpecError, match="output/failures must be a folder"):
        pg.run(_study(0.05), cdm, output=tmp_path)


def test_survival_analysis_and_model_validation_guards_and_study_summary(
    cdm: pg.CdmDatabase, tmp_path: Path, no_bootstrap: None
) -> None:
    pytest.importorskip("cyclops")

    # Analysis normalizes survival horizons, requires explicit horizons on cohort_end,
    # and validates tuning metric compatibility.
    analysed = pg.Analysis(problem=PROBLEM, estimator=pg.CoxRegression(), horizons=[180, 30, 180])
    assert analysed.horizons == (30, 180)
    cohort_end_prob = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(0, 30, end_anchor="cohort_end"),
    )
    with pytest.raises(SpecError, match="cohort_end"):
        pg.Analysis(problem=cohort_end_prob, estimator=pg.CoxRegression())
    with pytest.raises(SpecError, match="cannot score a survival model"):
        pg.Analysis(problem=PROBLEM, estimator=pg.CoxRegression(), tuning=pg.Tuning(metric="auroc"))

    # Survival StudyResult prints c_index_uno and ModelValidation validates survival horizons.
    surv_problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 1825)
    )
    surv_study = pg.Study(
        name="surv_summary",
        analyses=[
            pg.Analysis(
                problem=surv_problem,
                covariates=SMALL,
                estimator=pg.CoxRegression(),
                horizons=[365, 1095],
                name="cox",
            )
        ],
    )
    bin_study = pg.Study(
        name="mixed_check",
        analyses=[pg.Analysis(problem=PROBLEM, covariates=SMALL, name="log")],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        surv_res = pg.run(surv_study, cdm)
        bin_res = pg.run(bin_study, cdm)
    assert "c_index_uno" in str(surv_res) and "c_index_uno" in surv_res._repr_html_()

    mixed_res = pg.StudyResult._create(
        name="mixed",
        developments=[*bin_res.developments, *surv_res.developments],
        validations=[],
        failures=[],
    )
    assert "discrimination" in str(mixed_res)
    assert "auroc=" in str(mixed_res) and "c_index_uno=" in str(mixed_res)
    assert "discrimination" in mixed_res._repr_html_()

    cox_model = surv_res.developments[0].model
    mv = pg.ModelValidation(model=cox_model, horizons=[1095, 365])
    assert mv.horizons == (365, 1095)
    with pytest.raises(DataError):
        pg.ModelValidation(model=cox_model, horizons=[2000])

    cox_model.save(tmp_path / "cox_m")
    bad_path_study = pg.Study(
        name="bad_path_h",
        validations=[pg.ModelValidation(model=str(tmp_path / "cox_m"), horizons=[2000], name="v")],
    )
    with pytest.raises(DataError):
        bad_path_study.save(tmp_path / "saved_bad")

    # ModelValidation checks invalid non-sequence horizons with SpecError, and checks
    # CoefficientsFitted.baseline via Model.from_coefficients(link="cox").
    with pytest.raises(SpecError, match="horizons"):
        pg.ModelValidation(model=cox_model, horizons=400)  # type: ignore[arg-type]

    pub_cox = pg.Model.from_coefficients(
        surv_problem,
        SMALL,
        coefficients={("demographics", "sex:female"): 0.2},
        link="cox",
        baseline_hazard={10: 0.01, 100: 0.2},
    )
    with pytest.raises(DataError, match="baseline hazard"):
        pg.ModelValidation(model=pub_cox, horizons=[500])
    with pytest.raises(DataError, match="baseline hazard"):
        pg.ModelValidation(model=pub_cox)
