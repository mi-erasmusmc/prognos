"""A validation saved locally and loaded back equals the original in every part."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import prognos as pg
from prognos._errors import DataError
from prognos._results import load_validation, save_validation
from prognos._validation import assembled
from tests.test_export import _hand_built, validated, validation_data

pytestmark = pytest.mark.cyclops


@pytest.fixture(scope="module")
def model() -> pg.Model:
    pytest.importorskip("cyclops")
    return _hand_built(test_outcomes=20).model


def _same_evaluation(a: pg.Evaluation, b: pg.Evaluation) -> None:
    assert (a.label, a.outcome_type, a.n, a.n_outcomes) == (
        b.label,
        b.outcome_type,
        b.n,
        b.n_outcomes,
    )
    assert (a.confidence_level, a.bootstrap_samples) == (b.confidence_level, b.bootstrap_samples)
    for name in ("metrics", "calibration", "calibration_curve", "thresholds", "subgroups"):
        assert getattr(a, name).equals(getattr(b, name)), name
    assert a.metric("auroc") == b.metric("auroc")


@pytest.mark.parametrize("method", [None, "slope"])
def test_a_saved_validation_loads_back_equal(
    model: pg.Model, tmp_path: Path, method: str | None
) -> None:
    data = validation_data(300, 60)
    result = validated(model, data, recalibrate=method)
    save_validation(result, tmp_path / "saved")
    document = json.loads((tmp_path / "saved" / "result.json").read_text())
    assert document["schema"] == "prognos.validation_result/1.0"
    loaded = assembled(load_validation(tmp_path / "saved"))
    _same_evaluation(result.evaluation, loaded.evaluation)
    assert loaded.predictions.to_arrow().equals(result.predictions.to_arrow())
    assert loaded.coverage.equals(result.coverage)
    assert loaded.attrition == result.attrition
    assert loaded.diagnostics.checks == result.diagnostics.checks
    assert loaded.problem == result.problem
    assert loaded.same_source_as_development == result.same_source_as_development
    assert loaded._source == result._source and loaded._name == result._name
    assert loaded.provenance == result.provenance
    assert loaded._data is not None
    assert loaded._data.population.equals(data.population)
    assert loaded._data.covariate_data.to_arrow().equals(data.covariate_data.to_arrow())
    # The model predicts what the original predicts, and keeps its development summary.
    risks = pg.predict(loaded.model, data).to_arrow().column("risk")
    assert risks.equals(pg.predict(result.model, data).to_arrow().column("risk"))
    assert loaded.model.development.covariate_summary.equals(
        result.model.development.covariate_summary
    )
    assert loaded.model.development.n_outcomes == result.model.development.n_outcomes
    if method is None:
        assert loaded.recalibration is None
        return
    assert result.recalibration is not None and loaded.recalibration is not None
    assert loaded.recalibration.validation is not None
    assert loaded.recalibration.method == method
    assert loaded.recalibration.parameters == result.recalibration.parameters
    assert loaded.recalibration.provenance == result.recalibration.provenance
    _same_evaluation(result.recalibration.evaluation, loaded.recalibration.evaluation)
    adjusted = pg.predict(loaded.recalibration.model, data).to_arrow().column("risk")
    expected = pg.predict(result.recalibration.model, data).to_arrow().column("risk")
    assert np.array_equal(adjusted.to_numpy(), expected.to_numpy())
    # A loaded validation can be recalibrated again: it has its predictions.
    assert (
        pg.recalibrate(loaded, method="intercept", folds=3).parameters["intercept"]
        == (pg.recalibrate(result, method="intercept", folds=3).parameters["intercept"])
    )


def test_saving_replaces_a_saved_validation_and_refuses_anything_else(
    model: pg.Model, tmp_path: Path
) -> None:
    result = validated(model, validation_data(300, 60))
    save_validation(result, tmp_path / "saved")
    save_validation(result, tmp_path / "saved")
    assert assembled(load_validation(tmp_path / "saved")).evaluation.n == 300
    # Not another tool's folder, a saved development, or a stray result.json.
    other = tmp_path / "other"
    other.mkdir()
    (other / "result.json").write_text('{"schema": "prognos.development_result/1.0"}')
    with pytest.raises(DataError, match="not a saved validation result"):
        save_validation(result, other)
    assert (other / "result.json").is_file()
    # No staging folder is left behind.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["other", "saved"]


def test_an_interrupted_save_leaves_no_readable_result(
    model: pg.Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = validated(model, validation_data(300, 60))

    def fail(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("prognos._results.write_parquet", fail)
    with pytest.raises(KeyboardInterrupt):
        save_validation(result, tmp_path / "saved")
    assert list(tmp_path.iterdir()) == []


def test_loading_refuses_what_is_not_a_saved_validation(model: pg.Model, tmp_path: Path) -> None:
    with pytest.raises(DataError, match="not a saved validation result"):
        load_validation(tmp_path)
    result = validated(model, validation_data(300, 60))
    save_validation(result, tmp_path / "saved")
    document = json.loads((tmp_path / "saved" / "result.json").read_text())
    (tmp_path / "saved" / "result.json").write_text(
        json.dumps(document | {"schema": "prognos.validation_result/2.0"})
    )
    with pytest.raises(DataError, match="validation result"):
        load_validation(tmp_path / "saved")
    (tmp_path / "saved" / "result.json").write_text(json.dumps(document))
    (tmp_path / "saved" / "coverage.parquet").unlink()
    with pytest.raises(DataError, match="incomplete or damaged"):
        load_validation(tmp_path / "saved")
