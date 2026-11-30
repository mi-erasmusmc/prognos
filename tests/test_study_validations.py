"""Studies that validate models: run, the study result, and resumption.

Some functions this file needs are built in parallel (milestone 4, second half):
``save_validation``, ``load_validation``, ``export_study``, ``read_study_export`` and
``write_study_report``. Tests of what is decided here patch them; tests that need the
real ones carry ``needs(...)`` and run by themselves once the functions exist.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import prognos as pg
import prognos._analysis as analysis_module
from prognos._analysis import _study_identity
from prognos._evaluation import evaluate
from prognos._model import Predictions
from prognos._validation import ValidationResult
from prognos.covariates import Concepts, Covariates, Demographics, Window

PROBLEM = pg.Problem(
    target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365), name="year"
)
SMALL = Covariates([Demographics(), Concepts(domain="condition", window=Window(-365, -1))])

cyclops = pytest.mark.cyclops


# --- The guard for functions built in parallel ---------------------------------------------


def _empty_result() -> analysis_module.StudyResult:
    return analysis_module.StudyResult._create(name="s", developments=[], failures=[])


def _probe(name: str, folder: Path) -> None:
    from prognos import _export, _report, _results

    if name == "save_validation":
        _results.save_validation(None, folder / "v")  # type: ignore[arg-type]
    elif name == "load_validation":
        _results.load_validation(folder / "missing")
    elif name == "read_study_export":
        _results.read_study_export(folder / "missing.zip")
    elif name == "export_study":
        _export.export_study(
            folder / "s.zip",
            name="s",
            identity="",
            min_cell_count=5,
            developments=[],
            validations=[],
            failures=_empty_result().failures,
        )
    elif name == "write_study_report":
        _report.write_study_report(_empty_result(), folder / "r.html")
    else:  # pragma: no cover - a typo in a test
        raise ValueError(name)


def built(name: str) -> bool:
    """Return whether a function of the parallel half is built (not the stub)."""
    with tempfile.TemporaryDirectory() as folder:
        try:
            _probe(name, Path(folder))
        except NotImplementedError as error:
            return "milestone 4" not in str(error)
        except Exception:
            return True
    return True


def needs(*names: str) -> pytest.MarkDecorator:
    """Skip a test while any of the named functions is still a stub."""
    missing = [name for name in names if not built(name)]
    return pytest.mark.skipif(
        bool(missing), reason=f"built in the other half of milestone 4: {', '.join(missing)}"
    )


# --- A model and a study with validations, run once -----------------------------------------


@pytest.fixture(scope="module")
def model(eunomia_small_v01_development: pg.DevelopmentResult) -> pg.Model:
    return eunomia_small_v01_development.model


def _study(model: pg.Model) -> pg.Study:
    return pg.Study(
        name="validations",
        analyses=[
            pg.Analysis(
                problem=PROBLEM,
                covariates=SMALL,
                estimator=pg.LogisticRegression(variance=0.1),
                name="dev",
            )
        ],
        validations=[
            pg.ModelValidation(model=model, name="same"),
            # Study cohort ids, mapped to this site's below.
            pg.ModelValidation(
                model=model, target=pg.Cohort(1004), outcome=pg.Cohort(1003), recalibrate=True
            ),
            pg.ModelValidation(model=model, target=pg.Cohort(999)),
        ],
        min_cell_count=7,
    )


MAPPING = {1004: pg.Cohort(4), 1003: pg.Cohort(3)}


class Ran:
    def __init__(self, study: pg.Study, result: analysis_module.StudyResult) -> None:
        self.study = study
        self.result = result
        self.extracts: list[tuple[int | None, int | None]] = []


@pytest.fixture(scope="module")
def ran(
    model: pg.Model,
    _session_cdm: pg.CdmDatabase,
    tmp_path_factory: pytest.TempPathFactory,
) -> Ran:
    from .conftest import _build_once, _load_study_result, _save_study_result, _shared_root

    study = _study(model)
    built: list[Ran] = []

    def _write(staging: Path) -> None:
        order: list[tuple[int | None, int | None]] = []
        real = analysis_module.extract_with_cohorts

        def extract(problem: pg.Problem, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            order.append((problem.target.id, problem.outcome.id))
            return real(problem, *args, **kwargs)

        with (
            pytest.MonkeyPatch.context() as patch,
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("ignore")
            patch.setattr(analysis_module, "extract_with_cohorts", extract)
            result = pg.run(study, _session_cdm, cohorts=MAPPING)
        _save_study_result(result, staging / "study")
        (staging / "extracts.json").write_text(json.dumps(order), encoding="utf-8")
        done = Ran(study, result)
        done.extracts = order
        built.append(done)

    target = _build_once(_shared_root(tmp_path_factory), "study_validations_ran", _write)
    if built:
        return built[0]
    loaded_result = _load_study_result(target / "study")
    raw_order = json.loads((target / "extracts.json").read_text(encoding="utf-8"))
    done = Ran(study, loaded_result)
    done.extracts = [(pair[0], pair[1]) for pair in raw_order]
    return done


@pytest.fixture(scope="module")
def direct(model: pg.Model, _session_cdm: pg.CdmDatabase) -> dict[str, Any]:
    """The same validations by pg.validate and pg.recalibrate, one by one."""
    from .conftest import no_bootstrap_context

    with no_bootstrap_context(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        same = pg.validate(model, _session_cdm)
        other = pg.validate(model, _session_cdm, target=pg.Cohort(4), outcome=pg.Cohort(3))
        return {"same": same, "other": other, "recalibration": pg.recalibrate(other)}


def _auroc(evaluation: pg.Evaluation) -> float | None:
    return evaluation.metric("auroc").value


# --- run ------------------------------------------------------------------------------------


@cyclops
def test_validations_run_after_the_analyses_in_study_order(ran: Ran) -> None:
    # The analysis is extracted first, then each validation, the second through the
    # site's mapping of the study's cohorts 1004 and 1003.
    assert ran.extracts == [(1, 3), (1, 3), (1004, 1003), (999, 3)]
    result = ran.result
    assert [v._name for v in result.validations] == ["same", "validation_2"]
    assert [d.analysis.name for d in result.developments] == ["dev"]
    # The problem keeps the study's cohort ids; the mapping only says where to read them.
    assert result.validations[1].problem.target == pg.Cohort(1004)


@cyclops
def test_a_validation_in_a_study_equals_validate_one_by_one(
    ran: Ran, direct: dict[str, Any]
) -> None:
    same, other = ran.result.validations
    assert _auroc(same.evaluation) == pytest.approx(_auroc(direct["same"].evaluation), abs=1e-12)
    assert other.evaluation.n == direct["other"].evaluation.n
    assert _auroc(other.evaluation) == pytest.approx(_auroc(direct["other"].evaluation), abs=1e-12)
    assert same.recalibration is None
    assert other.recalibration is not None
    expected = direct["recalibration"].parameters
    assert dict(other.recalibration.parameters) == pytest.approx(dict(expected), abs=1e-12)
    # The recalibration points at the named validation.
    assert other.recalibration.validation._name == "validation_2"


@cyclops
def test_a_failed_validation_is_recorded_and_the_others_continue(ran: Ran) -> None:
    failures = ran.result.failures.to_pylist()
    assert len(failures) == 1
    (failure,) = failures
    assert failure["analysis"] == "validation_3"
    assert failure["stage"] == "extract" and failure["error"] == "CohortError"
    assert "999" in failure["message"]
    assert failure["database"] == "Synthea synthetic health database"


@cyclops
@pytest.mark.parametrize("stage", ["predict", "evaluate", "recalibrate", "save"])
def test_a_failure_names_the_stage_it_happened_in(
    stage: str,
    model: pg.Model,
    cdm: pg.CdmDatabase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    no_bootstrap: None,
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        raise RuntimeError(f"made to fail in {stage}")

    if stage == "predict":
        # Inside the real predict, so the stage is found from where it failed.
        monkeypatch.setattr(pg.Model, "_risk", fail)
    elif stage == "evaluate":
        monkeypatch.setattr("prognos._validation.evaluate", fail)
    elif stage == "recalibrate":
        monkeypatch.setattr("prognos._validation.recalibrate", fail)
    else:
        monkeypatch.setattr("prognos._results.save_validation", fail)
    study = pg.Study(
        name="s",
        validations=[
            pg.ModelValidation(model=model, recalibrate=True),
            pg.ModelValidation(model=model),
        ],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = pg.run(study, cdm, output=tmp_path if stage == "save" else None)
    failures = result.failures.to_pylist()
    expected = 1 if stage == "recalibrate" else 2
    assert [f["stage"] for f in failures] == [stage] * expected
    assert {f["error"] for f in failures} == {"RuntimeError"}
    # A recalibration that fails keeps its validation (review finding U2).
    assert len(result.validations) == (2 if stage == "recalibrate" else 0)
    if stage == "save":
        records = sorted((tmp_path / "failures").iterdir())
        assert len(records) == 2
        for record in records:
            assert json.loads(record.read_text())["validation_hash"] == record.stem


def test_no_bootstrap_does_not_leak_after_monkeypatch_teardown() -> None:
    import prognos._evaluation as eval_module
    import prognos._validation as val_module

    # Regression for LIFO teardown ordering when monkeypatch precedes no_bootstrap.
    assert val_module.evaluate is eval_module.evaluate
    assert pg.evaluate is eval_module.evaluate


# --- The study result -----------------------------------------------------------------------


@cyclops
def test_table_lists_validations_by_label(ran: Ran) -> None:
    same, other = ran.result.validations
    table = ran.result.table().to_pylist()
    validations = [r for r in table if r["kind"] == "validation"]
    assert {r["analysis"] for r in validations} == {"same", "validation_2"}
    assert {r["label"] for r in validations} == {"validation"}
    # Both ran on the database the model was developed on.
    assert {r["same_source_as_development"] for r in validations} == {True}
    auroc = {r["analysis"]: r["value"] for r in validations if r["metric"] == "auroc"}
    assert auroc == {"same": _auroc(same.evaluation), "validation_2": _auroc(other.evaluation)}
    assert {r["kind"] for r in table} == {"development", "validation"}

    assert other.recalibration is not None
    recalibrated = ran.result.table(label="recalibrated").to_pylist()
    assert {(r["analysis"], r["kind"], r["label"]) for r in recalibrated} == {
        ("validation_2", "validation", "recalibrated")
    }
    value = next(r["value"] for r in recalibrated if r["metric"] == "auroc")
    assert value == _auroc(other.recalibration.evaluation)


@cyclops
def test_compare_leaves_out_the_development_site_unless_asked(ran: Ran) -> None:
    rows = ran.result.compare("auroc").to_pylist()
    assert [(r["analysis"], r["kind"]) for r in rows] == [
        ("dev", "development"),
        ("validation_3", "validation"),
    ]
    assert rows[1]["label"] == "validation" and rows[1]["value"] is None
    assert rows[1]["reason"] == "The validation failed in extract: CohortError."

    included = ran.result.compare("auroc", include_development_site=True).to_pylist()
    assert [r["analysis"] for r in included] == ["dev", "same", "validation_2", "validation_3"]
    same = included[1]
    assert same["value"] == _auroc(ran.result.validations[0].evaluation)
    assert same["lower"] is not None and same["upper"] is not None

    recalibrated = ran.result.compare(
        "calibration_slope", label="recalibrated", include_development_site=True
    ).to_pylist()
    reasons = {r["analysis"]: r["reason"] for r in recalibrated}
    assert reasons["dev"] == "This analysis has no recalibrated evaluation."
    assert reasons["same"] == "This validation was not recalibrated."
    other = ran.result.validations[1]
    assert other.recalibration is not None
    slope = next(r["value"] for r in recalibrated if r["analysis"] == "validation_2")
    assert slope == other.recalibration.evaluation.metric("calibration_slope").value


@cyclops
def test_select_matches_validation_names_and_keeps_the_study(
    ran: Ran, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    picked = ran.result.select(analysis="validation_2")
    assert picked.developments == () and [v._name for v in picked.validations] == ["validation_2"]
    assert picked.failures.num_rows == 0
    database = "Synthea synthetic health database"
    assert len(ran.result.select(database=database).validations) == 2
    assert ran.result.select(database="elsewhere").validations == ()
    assert ran.result.select(analysis="validation_3").failures.num_rows == 1

    seen: list[dict[str, Any]] = []

    def export_study(path: Path, **arguments: Any) -> None:  # noqa: ANN401
        seen.append({"path": path, **arguments})

    monkeypatch.setattr("prognos._export.export_study", export_study)
    picked.export(tmp_path / "a.zip")
    (call,) = seen
    assert call["identity"] == _study_identity(ran.study)
    assert call["min_cell_count"] == 7 and call["name"] == "validations"


@cyclops
def test_export_hands_everything_to_export_study(
    ran: Ran, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[dict[str, Any]] = []

    def export_study(path: Path, **arguments: Any) -> None:  # noqa: ANN401
        seen.append({"path": path, **arguments})

    monkeypatch.setattr("prognos._export.export_study", export_study)
    ran.result.export(tmp_path / "site.zip")
    (call,) = seen
    assert call["path"] == tmp_path / "site.zip"
    assert call["name"] == "validations" and call["min_cell_count"] == 7
    # The identity is the study's, computed from the study the site was given.
    assert call["identity"] == _study_identity(ran.study)
    assert list(call["developments"]) == list(ran.result.developments)
    assert list(call["validations"]) == list(ran.result.validations)
    assert call["failures"].equals(ran.result.failures)


@cyclops
def test_report_hands_the_result_to_write_study_report(
    ran: Ran, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[tuple[Any, ...]] = []

    def write(result: Any, path: Any, *, min_cell_count: int) -> None:  # noqa: ANN401
        seen.append((result, path, min_cell_count))

    monkeypatch.setattr("prognos._report.write_study_report", write)
    ran.result.report(tmp_path / "r.html", min_cell_count=10)
    assert seen == [(ran.result, tmp_path / "r.html", 10)]
    # The real one writes the page (tested in test_report_study.py).
    monkeypatch.undo()
    ran.result.report(tmp_path / "r.html", min_cell_count=10)
    text = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert text.startswith("<!DOCTYPE html>") and "minimum cell count 10" in text
    assert text.count('<section id="validation-') == len(ran.result.validations)


@cyclops
def test_the_printed_summary_lists_validations(ran: Ran) -> None:
    text = str(ran.result)
    assert "Study validations: 1 analysis and 2 validations finished, 1 failed" in text
    same = ran.result.validations[0]
    value = _auroc(same.evaluation)
    assert value is not None
    assert f"{value:.3f} (validation, not external)" in text
    assert "validation_3  Synthea synthetic health database  in extract: CohortError" in text
    page = ran.result._repr_html_()
    assert "validation_2" in page and "validation_3" in page
    assert "validations=2" in repr(ran.result)


@cyclops
def test_the_printed_summary_hides_the_metric_of_a_validation_with_few_outcomes(
    ran: Ran,
) -> None:
    # Keep every entry without the outcome and three with it: under the rule of a
    # printed summary (a minimum of 5), the outcome count is withheld, and so is the AUROC.
    same = ran.result.validations[0]
    table = same.predictions.to_arrow()
    outcome = table.column("outcome").to_pylist()
    keep = [k for k, o in enumerate(outcome) if not o] + [k for k, o in enumerate(outcome) if o][:3]
    small = evaluate(
        Predictions._create(
            table.take(keep),
            outcome_type="binary",
            horizons=same.predictions.horizons,
            label="validation",
        ),
        bootstrap_samples=0,
    )
    assert small.n_outcomes == 3
    few = ValidationResult._create(
        model=same.model,
        problem=same.problem,
        evaluation=small,
        coverage=same.coverage,
        diagnostics=same.diagnostics,
        attrition=same.attrition,
        source=same._source,
        same_source_as_development=False,
        predictions=same._predictions,
        data=None,
        recalibration=None,
        name="few",
        provenance=same.provenance,
    )
    shown = analysis_module.StudyResult._create(
        name="s", developments=[], failures=[], validations=[few]
    )
    auroc = _auroc(small)
    assert auroc is not None
    text = str(shown)
    assert "suppressed (validation)" in text
    assert f"{auroc:.3f}" not in text and f"{auroc:.3f}" not in shown._repr_html_()


# --- Resumption -------------------------------------------------------------------------------


class Store:
    """Stands in for save_validation and load_validation, and counts validate calls."""

    def __init__(self) -> None:
        self.saved: dict[str, ValidationResult] = {}
        self.validated = 0


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Store:
    kept = Store()
    import prognos._validation as validation_module

    real_validate = validation_module.validate

    def save(result: ValidationResult, path: Path) -> None:
        if Path(path).exists():
            shutil.rmtree(path)
        Path(path).mkdir(parents=True)
        (Path(path) / "saved").write_text("")
        kept.saved[str(path)] = result

    def load(path: Path) -> dict[str, Any]:
        return {"path": str(path)}

    def assembled(parts: dict[str, Any]) -> ValidationResult:
        return kept.saved[parts["path"]]

    def validate(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        kept.validated += 1
        return real_validate(*args, **kwargs)

    monkeypatch.setattr("prognos._results.save_validation", save)
    monkeypatch.setattr("prognos._results.load_validation", load)
    monkeypatch.setattr("prognos._validation.assembled", assembled)
    monkeypatch.setattr("prognos._validation.validate", validate)
    return kept


def _two(model: pg.Model, *, target: int = 1, name: str = "plain") -> pg.Study:
    return pg.Study(
        name="resume",
        validations=[
            pg.ModelValidation(model=model, target=pg.Cohort(target), name=name),
            pg.ModelValidation(model=model, recalibrate=True, name="recalibrated"),
        ],
    )


def _quiet(call: Callable[[], analysis_module.StudyResult]) -> analysis_module.StudyResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


@cyclops
def test_a_finished_validation_is_not_run_again_unless_what_it_reads_changed(
    model: pg.Model, store: Store, tmp_path: Path, eunomia_file: Path, no_bootstrap: None
) -> None:
    output = tmp_path / "out"
    copy = tmp_path / "site.duckdb"
    shutil.copy(eunomia_file, copy)
    with pg.connect(copy, work_schema="main") as cdm:
        first = _quiet(lambda: pg.run(_two(model), cdm, output=output))
        assert store.validated == 2 and first.failures.num_rows == 0
        folders = sorted(p.name for p in (output / "validations").iterdir())
        assert len(folders) == 2

        # A rerun runs nothing again and returns the saved validations.
        store.validated = 0
        second = _quiet(lambda: pg.run(_two(model), cdm, output=output))
        assert store.validated == 0
        assert [v._name for v in second.validations] == ["plain", "recalibrated"]
        assert second.validations[1] is first.validations[1]

        # The name is not part of the folder's hash: a renamed validation is loaded,
        # under its new name.
        renamed = _quiet(lambda: pg.run(_two(model, name="renamed"), cdm, output=output))
        assert store.validated == 0
        assert [v._name for v in renamed.validations] == ["renamed", "recalibrated"]
        assert sorted(p.name for p in (output / "validations").iterdir()) == folders

        # Another target cohort is another validation.
        _quiet(lambda: pg.run(_two(model, target=4), cdm, output=output))
        assert store.validated == 1
        assert len(list((output / "validations").iterdir())) == 3

        # The target cohort is generated again with fewer people: both validations read
        # it, so both run again.
        store.validated = 0
        cdm._adapter.execute(
            "DELETE FROM cohort WHERE cohort_definition_id = 1 AND subject_id % 2 = 0"
        )
        again = _quiet(lambda: pg.run(_two(model), cdm, output=output))
        assert store.validated == 2
        assert again.validations[0].evaluation.n < first.validations[0].evaluation.n

        # resume=False runs everything again.
        store.validated = 0
        _quiet(lambda: pg.run(_two(model), cdm, output=output, resume=False))
        assert store.validated == 2


@cyclops
def test_a_failed_validation_runs_again(
    model: pg.Model,
    store: Store,
    cdm: pg.CdmDatabase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_bootstrap: None,
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        raise RuntimeError("the recalibration was made to fail")

    with monkeypatch.context() as patch:
        patch.setattr("prognos._validation.recalibrate", fail)
        first = _quiet(lambda: pg.run(_two(model), cdm, output=tmp_path))
    assert first.failures.column("analysis").to_pylist() == ["recalibrated"]
    (record,) = list((tmp_path / "failures").iterdir())
    assert json.loads(record.read_text())["stage"] == "recalibrate"
    # The validation itself finished and is kept (review finding U2).
    assert len(first.validations) == 2
    assert first.validations[1].recalibration is None

    store.validated = 0
    second = _quiet(lambda: pg.run(_two(model), cdm, output=tmp_path))
    # Only the recalibration runs again, on the saved validation.
    assert store.validated == 0
    assert second.failures.num_rows == 0 and len(second.validations) == 2
    assert second.validations[1].recalibration is not None
    assert list((tmp_path / "failures").iterdir()) == []


@cyclops
@pytest.mark.slow
@needs("save_validation", "load_validation")
def test_a_rerun_loads_saved_validations_with_the_real_files(
    model: pg.Model,
    cdm: pg.CdmDatabase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import prognos._validation as validation_module

    calls: list[int] = []
    real = validation_module.validate

    def validate(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr("prognos._validation.validate", validate)
    first = _quiet(lambda: pg.run(_two(model), cdm, output=tmp_path))
    assert len(calls) == 2
    second = _quiet(lambda: pg.run(_two(model, name="renamed"), cdm, output=tmp_path))
    assert len(calls) == 2
    # A changed cohort runs again.
    _quiet(lambda: pg.run(_two(model, target=4), cdm, output=tmp_path))
    assert len(calls) == 3
    assert [v._name for v in second.validations] == ["renamed", "recalibrated"]
    for before, after in zip(first.validations, second.validations, strict=True):
        assert after.evaluation.metrics.equals(before.evaluation.metrics)
        assert after.predictions.to_arrow().equals(before.predictions.to_arrow())
    recalibration = second.validations[1].recalibration
    assert recalibration is not None and first.validations[1].recalibration is not None
    assert dict(recalibration.parameters) == dict(first.validations[1].recalibration.parameters)
    assert (
        second.table().drop_columns(["analysis"]).equals(first.table().drop_columns(["analysis"]))
    )
