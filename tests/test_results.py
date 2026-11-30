"""Saving and loading a whole development result."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

import prognos as pg
from prognos._errors import DataError
from prognos.covariates import Concepts, Covariates, Demographics, Window

pytest.importorskip("cyclops")
pytestmark = pytest.mark.cyclops

PROBLEM = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
SMALL = Covariates([Demographics(), Concepts(domain="condition", window=Window(-365, -1))])


@pytest.fixture(scope="module")
def result(eunomia_small_development_seed2: pg.DevelopmentResult) -> pg.DevelopmentResult:
    return eunomia_small_development_seed2


@pytest.fixture(scope="module")
def saved(result: pg.DevelopmentResult, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("saved") / "result"
    result.save(path)
    return path


def test_a_loaded_result_equals_the_saved_one_in_every_table(
    result: pg.DevelopmentResult, saved: Path
) -> None:
    loaded = pg.DevelopmentResult.load(saved)
    assert loaded.analysis == result.analysis
    assert loaded.provenance == result.provenance
    assert loaded.diagnostics == result.diagnostics
    assert loaded.attrition == result.attrition

    assert loaded.data.population.equals(result.data.population)
    assert loaded.data.attrition == result.data.attrition
    assert loaded.data.covariate_data.to_arrow().equals(result.data.covariate_data.to_arrow())
    assert loaded.data.covariate_data.reference.equals(result.data.covariate_data.reference)
    assert loaded.data.problem == result.data.problem
    assert loaded.data.provenance == result.data.provenance
    assert loaded.partition.to_arrow().equals(result.partition.to_arrow())

    assert set(loaded.predictions) == set(result.predictions) == {"train", "cv", "test"}
    for label, rows in result.predictions.items():
        again = loaded.predictions[label]
        assert again.to_arrow().equals(rows.to_arrow()), label
        assert (again.label, again.outcome_type, again.horizons) == (
            rows.label,
            rows.outcome_type,
            rows.horizons,
        )

    assert set(loaded.evaluation) == set(result.evaluation)
    for label, evaluation in result.evaluation.items():
        again = loaded.evaluation[label]
        assert again.metrics.equals(evaluation.metrics), label
        assert again.calibration.equals(evaluation.calibration), label
        assert again.calibration_curve.equals(evaluation.calibration_curve), label
        # The curve's support is saved and loaded with it (milestone 3 review).
        assert again.calibration_curve.column("n").equals(evaluation.calibration_curve["n"])
        assert again.thresholds.equals(evaluation.thresholds), label
        assert again.subgroups.equals(evaluation.subgroups), label
        assert evaluation.subgroups.num_rows > 0
        assert (again.n, again.n_outcomes, again.label) == (
            evaluation.n,
            evaluation.n_outcomes,
            evaluation.label,
        )
        assert (again.confidence_level, again.bootstrap_samples) == (
            evaluation.confidence_level,
            evaluation.bootstrap_samples,
        )
        assert evaluation.bootstrap_samples is not None
        assert str(again) == str(evaluation)
        assert again.metric("auroc") == evaluation.metric("auroc")

    model, original = loaded.model, result.model
    assert model.estimator == original.estimator
    assert model.preprocessing == original.preprocessing
    assert model.intercept == original.intercept
    importance, before = model.importance, original.importance
    assert importance is not None and before is not None and importance.equals(before)
    tuning, tuned = model.tuning, original.tuning
    assert tuning is not None and tuned is not None and tuning.equals(tuned)
    development, kept = model.development, original.development
    assert development.attrition == kept.attrition
    assert (development.n, development.n_outcomes) == (kept.n, kept.n_outcomes)
    test = result.evaluation["test"]
    assert (kept.test_n, kept.test_n_outcomes) == (test.n, test.n_outcomes)
    assert (development.test_n, development.test_n_outcomes) == (test.n, test.n_outcomes)
    assert development.covariate_summary.equals(kept.covariate_summary)
    assert development.performance is not None and kept.performance is not None
    assert development.performance.equals(kept.performance)
    # The out-of-fold predictions are saved with the result, so the model gets them back.
    cv = model.cv_predictions
    assert cv is not None and cv.to_arrow().equals(result.predictions["cv"].to_arrow())
    assert str(loaded) == str(result)


def test_a_loaded_result_gives_the_same_predictions(
    result: pg.DevelopmentResult, saved: Path
) -> None:
    loaded = pg.DevelopmentResult.load(saved)
    rows = loaded.partition.test
    again = pg.predict(loaded.model, loaded.data, rows=rows, label="test").to_arrow()
    assert again.equals(result.predictions["test"].to_arrow())


def test_a_saved_result_holds_data_files_only(saved: Path) -> None:
    suffixes = {p.suffix for p in saved.rglob("*") if p.is_file()}
    assert suffixes <= {".json", ".parquet"}
    document = json.loads((saved / "result.json").read_text())
    assert document["schema"] == "prognos.development_result/1.0"
    assert (saved / "model" / "model.json").is_file()
    # The model inside is a model directory of its own.
    assert pg.Model.load(saved / "model").estimator is not None


def test_saving_again_replaces_a_saved_result_and_refuses_anything_else(
    result: pg.DevelopmentResult, tmp_path: Path
) -> None:
    path = tmp_path / "result"
    result.save(path)
    result.save(path)
    assert not (tmp_path / "result.partial").exists()
    assert pg.DevelopmentResult.load(path).analysis == result.analysis
    other = tmp_path / "other"
    other.mkdir()
    (other / "notes.txt").write_text("keep me")
    with pytest.raises(DataError, match="not a saved development result"):
        result.save(other)
    assert (other / "notes.txt").read_text() == "keep me"


def test_a_foreign_or_damaged_directory_gives_a_clear_error(saved: Path, tmp_path: Path) -> None:
    with pytest.raises(DataError, match="not a saved development result"):
        pg.DevelopmentResult.load(tmp_path)

    copy = tmp_path / "copy"
    shutil.copytree(saved, copy)
    header = copy / "result.json"
    document = json.loads(header.read_text())
    for schema, match in [
        ("prognos.development_result/2.0", "format 2.0, which this version"),
        ("prognos.development_result/1.9", "format 1.9, which this version"),
        ("prognos.model/1.0", "not a saved prognos development result"),
    ]:
        header.write_text(json.dumps({**document, "schema": schema}))
        with pytest.raises(DataError, match=match):
            pg.DevelopmentResult.load(copy)
    header.write_text(json.dumps(document))

    (copy / "evaluation" / "test" / "metrics.parquet").unlink()
    with pytest.raises(DataError, match="incomplete or damaged"):
        pg.DevelopmentResult.load(copy)

    shutil.rmtree(copy)
    shutil.copytree(saved, copy)
    header.write_text(json.dumps({**document, "analysis": {"type": "Problem"}}))
    with pytest.raises(DataError, match="incomplete or damaged"):
        pg.DevelopmentResult.load(copy)

    header.write_text("{not json")
    with pytest.raises(DataError, match="not a saved development result"):
        pg.DevelopmentResult.load(copy)


def test_a_result_saved_without_subgroup_sizes_loads_without_them(
    saved: Path, tmp_path: Path
) -> None:
    # A result written before evaluations carried their subgroup sizes: no subgroups file
    # and no bootstrap_samples in result.json. It loads; an export then shows no subgroup.
    import json
    import shutil

    old = tmp_path / "old"
    shutil.copytree(saved, old)
    document = json.loads((old / "result.json").read_text())
    for label, about in document["evaluation"].items():
        del about["bootstrap_samples"]
        (old / "evaluation" / label / "subgroups.parquet").unlink()
    (old / "result.json").write_text(json.dumps(document))
    loaded = pg.DevelopmentResult.load(old)
    test = loaded.evaluation["test"]
    assert test.subgroups.num_rows == 0 and test.bootstrap_samples is None
    loaded.export(tmp_path / "export")
    text = (tmp_path / "export" / "metric.csv").read_text().splitlines()
    subgroup_rows = [line for line in text[1:] if "sex=" in line or "age_group=" in line]
    assert subgroup_rows and all(line.endswith(",suppressed") for line in subgroup_rows)


def test_saving_does_not_replace_a_folder_of_another_tool(tmp_path: Path) -> None:
    # Found by the milestone 3 review: a folder with a file named result.json was taken
    # for a saved result and replaced, with everything else in it.
    from prognos._errors import DataError
    from prognos._results import _is_saved_result

    folder = tmp_path / "thesis"
    folder.mkdir()
    (folder / "result.json").write_text('{"tool": "something else"}')
    (folder / "notes.txt").write_text("keep me")
    assert not _is_saved_result(folder)

    class _Unused:
        pass

    from prognos._results import save_development

    with pytest.raises(DataError, match="not a saved development result"):
        save_development(_Unused(), folder)  # type: ignore[arg-type]
    assert (folder / "notes.txt").read_text() == "keep me"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["thesis"]
