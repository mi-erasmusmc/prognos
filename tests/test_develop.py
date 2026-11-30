"""Journey 1 end to end: develop a model on Eunomia from two cohort ids."""

from __future__ import annotations

import dataclasses
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import prognos as pg
from prognos._errors import DataError, SpecError
from prognos.covariates import Concepts, Covariates, Demographics, Window

pytest.importorskip("cyclops")
pytestmark = pytest.mark.cyclops

PROBLEM = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
SMALL = Covariates([Demographics(), Concepts(domain="condition", window=Window(-365, -1))])


@pytest.fixture(scope="module")
def result(eunomia_development: pg.DevelopmentResult) -> pg.DevelopmentResult:
    return eunomia_development


def test_develop_needs_only_a_problem_and_a_database(result: pg.DevelopmentResult) -> None:
    assert set(result.evaluation) == {"train", "cv", "test"}
    auroc = result.evaluation["test"].metric("auroc")
    assert auroc.value is not None and 0.55 < auroc.value < 0.80
    assert auroc.lower is not None and auroc.upper is not None
    assert auroc.lower < auroc.value < auroc.upper


def test_develop_skips_bootstrap_on_train_only(result: pg.DevelopmentResult) -> None:
    assert result.evaluation["train"].bootstrap_samples == 0
    assert result.evaluation["cv"].bootstrap_samples == 1000
    assert result.evaluation["test"].bootstrap_samples == 1000
    train_auc = result.evaluation["train"].metric("auroc")
    assert train_auc.value is not None
    assert train_auc.lower is None and train_auc.upper is None


def test_the_recorded_analysis_has_every_default_filled_in(result: pg.DevelopmentResult) -> None:
    analysis = result.analysis
    assert analysis.covariates == Covariates.default()
    assert isinstance(analysis.estimator, pg.LogisticRegression)
    assert analysis.preprocessing == tuple(pg.LogisticRegression().default_preprocessing())
    assert analysis.split == pg.Split()
    assert analysis.tuning == pg.Tuning()


def test_no_person_is_in_both_the_training_and_the_test_set(result: pg.DevelopmentResult) -> None:
    parts = result.partition.to_arrow().to_pydict()
    by_person: dict[int, set[str]] = {}
    for person, part in zip(parts["person_id"], parts["part"], strict=True):
        by_person.setdefault(person, set()).add("test" if part == "test" else "train")
    assert all(len(kinds) == 1 for kinds in by_person.values())
    assert (
        len(result.partition.test) + len(result.partition.train) == result.data.population.num_rows
    )


def test_the_variance_is_chosen_by_cross_validation(result: pg.DevelopmentResult) -> None:
    tuning = result.model.tuning
    assert tuning is not None
    rows = tuning.to_pylist()
    assert len(rows) >= 2
    variances = [json.loads(row["hyperparameters"])["variance"] for row in rows]
    assert all(0.001 <= value <= 10.0 for value in variances)
    best = max(rows, key=lambda row: row["score"])
    assert best["selected"] is True
    assert sum(row["selected"] for row in rows) == 1
    chosen = json.loads(best["hyperparameters"])["variance"]
    assert result.model.estimator == dataclasses.replace(pg.LogisticRegression(), variance=chosen)


def test_cross_validated_predictions_cover_every_training_row_once(
    result: pg.DevelopmentResult,
) -> None:
    cv = result.predictions["cv"].to_arrow()
    assert sorted(cv.column("row_id").to_pylist()) == sorted(result.partition.train.tolist())
    assert result.predictions["cv"].label == "cv"


def test_apparent_performance_is_not_below_cross_validated(result: pg.DevelopmentResult) -> None:
    train = result.evaluation["train"].metric("auroc").value
    cv = result.evaluation["cv"].metric("auroc").value
    assert train is not None and cv is not None and train >= cv


def test_the_model_carries_its_development_performance(result: pg.DevelopmentResult) -> None:
    performance = result.model.development.performance
    assert performance is not None
    assert performance.equals(result.evaluation["test"].metrics)
    assert result.model.development.n == result.data.population.num_rows


@pytest.mark.slow
def test_develop_is_reproducible_for_a_seed(eunomia_file: Path, tmp_path: Path) -> None:
    def run(seed: int) -> np.ndarray:
        with pg.eunomia() as cdm:
            out = pg.develop(
                PROBLEM,
                cdm,
                covariates=SMALL,
                estimator=pg.LogisticRegression(variance=0.05),
                seed=seed,
                cache=tmp_path,
            )
        table = out.predictions["test"].to_arrow().sort_by("row_id")
        return np.asarray(table.column("risk").to_numpy())

    first, again, other = run(1), run(1), run(2)
    assert np.array_equal(first, again)
    assert first.shape != other.shape or not np.array_equal(first, other)


def test_an_analysis_can_be_run_as_it_is_and_round_trips_as_json(
    cdm: pg.CdmDatabase, tmp_path: Path, no_bootstrap: None
) -> None:
    analysis = pg.Analysis(
        problem=PROBLEM,
        covariates=SMALL,
        estimator=pg.LogisticRegression(variance=0.05),
        seed=3,
        name="small",
    )
    assert pg.Analysis.from_json(analysis.to_json()) == analysis
    out = pg.develop(analysis, cdm, cache=tmp_path)
    assert out.analysis.name == "small"
    assert out.model.tuning is None
    with pytest.raises(SpecError, match="complete analysis"):
        pg.develop(analysis, cdm, seed=4)


def test_a_saved_model_predicts_the_same_after_loading(
    result: pg.DevelopmentResult, tmp_path: Path
) -> None:
    result.model.save(tmp_path / "model")
    loaded = pg.Model.load(tmp_path / "model")
    rows = result.partition.test
    before = pg.predict(result.model, result.data, rows=rows).to_arrow()
    after = pg.predict(loaded, result.data, rows=rows).to_arrow()
    assert before.equals(after)
    assert loaded.problem == result.model.problem
    assert loaded.covariates == result.model.covariates
    assert loaded.estimator == result.model.estimator
    assert loaded.preprocessing == result.model.preprocessing
    assert loaded.intercept == result.model.intercept
    assert loaded.cv_predictions is None
    importance, original = loaded.importance, result.model.importance
    assert importance is not None and original is not None
    assert importance.equals(original)


def test_artifacts_are_built_one_way_and_take_no_new_attributes(
    result: pg.DevelopmentResult,
) -> None:
    artifacts = [
        result,
        result.model,
        result.data,
        result.data.covariate_data,
        result.partition,
        result.evaluation["test"],
        result.predictions["test"],
    ]
    for artifact in artifacts:
        kind = type(artifact)
        assert "_create" in vars(kind), kind.__name__
        assert "__init__" not in vars(kind), kind.__name__
        assert not hasattr(artifact, "__dict__"), kind.__name__
        with pytest.raises(AttributeError):
            artifact.extra = 1  # type: ignore[union-attr]
    with pytest.raises(TypeError):
        pg.Model(problem=PROBLEM)  # type: ignore[call-arg]


def test_a_model_saved_in_a_newer_format_is_refused(
    result: pg.DevelopmentResult, tmp_path: Path
) -> None:
    result.model.save(tmp_path / "model")
    header_path = tmp_path / "model" / "model.json"
    header = json.loads(header_path.read_text())
    assert header["schema"] == "prognos.model/1.0"
    for schema, match in [
        ("prognos.model/2.0", "format 2.0, which this version"),
        ("prognos.model/1.7", "format 1.7, which this version"),
        ("prognos.prediction_data/1.0", "not a saved prognos model"),
    ]:
        header_path.write_text(json.dumps({**header, "schema": schema}))
        with pytest.raises(DataError, match=match):
            pg.Model.load(tmp_path / "model")


def test_a_saved_model_holds_no_code_and_no_patient_level_rows(
    result: pg.DevelopmentResult, tmp_path: Path
) -> None:
    result.model.save(tmp_path / "model")
    files = sorted(
        p.relative_to(tmp_path / "model").as_posix() for p in (tmp_path / "model").rglob("*")
    )
    assert files == [
        "covariate_summary.parquet",
        "covariates.parquet",
        "development.json",
        "estimator",
        "estimator/coefficients.parquet",
        "estimator/estimator.json",
        "model.json",
        "preprocessing.json",
    ]
    text = "".join(p.read_text() for p in (tmp_path / "model").rglob("*.json"))
    assert "person_id" not in text and "row_id" not in text


def test_saving_suppresses_small_development_counts(
    result: pg.DevelopmentResult, tmp_path: Path
) -> None:
    result.model.save(tmp_path / "model", min_cell_count=50)
    loaded = pg.Model.load(tmp_path / "model")
    steps = {step.step: step for step in loaded.development.attrition.steps}
    # 44 entries are outside observation, below 50. The final population is always shown,
    # so the count before the removal is what is blanked, with the removal itself.
    assert steps["in_observation"].removed_entries is None
    assert steps["target_cohort"].entries is None
    assert steps["in_observation"].entries == 1800
    assert steps["incomplete_follow_up"].entries == 1800
    summary = loaded.development.covariate_summary.to_pydict()
    for count, mean in zip(summary["count"], summary["mean"], strict=True):
        assert count is None or count == 0 or count >= 50
        assert count is not None or mean is None
    assert str(loaded.development.attrition)


def test_predicting_on_data_with_other_covariates_is_refused(
    result: pg.DevelopmentResult, eunomia_file: Path, tmp_path: Path
) -> None:
    with pg.eunomia() as cdm:
        other = pg.extract(PROBLEM, cdm, covariates=SMALL, cache=tmp_path)
    with pytest.raises(DataError, match="different covariates"):
        pg.predict(result.model, other)


def _same_rows_as(data: pg.PredictionData, **changes: object) -> pg.PredictionData:
    parts: dict[str, object] = {
        "problem": data.problem,
        "covariates": data.covariates,
        "population": data.population,
        "attrition": data.attrition,
        "covariate_data": data.covariate_data,
        "source": data.source,
        "provenance": data.provenance,
    }
    return pg.PredictionData._create(**{**parts, **changes})  # type: ignore[arg-type]


def test_predict_gives_a_truthful_default_label(result: pg.DevelopmentResult) -> None:
    model, data = result.model, result.data
    assert pg.predict(model, data, rows=result.partition.test).label == "test"
    # Every row of the development data includes the training rows: no default is true.
    with pytest.raises(SpecError, match="without a label"):
        pg.predict(model, data)
    assert pg.predict(model, data, label="train").label == "train"
    assert data.source is not None
    elsewhere = _same_rows_as(data, source=dataclasses.replace(data.source, name="other site"))
    every = pg.predict(model, elsewhere)
    assert every.label == "validation"
    assert every.to_arrow().num_rows == data.population.num_rows


def test_predict_on_data_refuses_arguments_for_a_database(result: pg.DevelopmentResult) -> None:
    model, data, rows = result.model, result.data, result.partition.test
    for name, value in [
        ("target", pg.Cohort(1)),
        ("outcome", pg.Cohort(3)),
        ("cohorts", {5: pg.Cohort(6)}),
        ("cache", "somewhere"),
    ]:
        with pytest.raises(SpecError, match=f"predict got {name}, which do not apply to data"):
            pg.predict(model, data, rows=rows, **{name: value})  # type: ignore[call-overload]
    with pytest.raises(SpecError, match="other horizons"):
        pg.predict(model, data, rows=rows, horizons=[30])
    same = pg.predict(model, data, rows=rows, horizons=list(model.horizons))
    assert list(same.horizons) == [365]
    with pg.eunomia() as cdm, pytest.raises(SpecError, match="do not apply to a database"):
        pg.predict(model, cdm, rows=rows)  # type: ignore[call-overload]


def test_predict_refuses_data_labelled_with_another_time_at_risk(
    result: pg.DevelopmentResult,
) -> None:
    longer = dataclasses.replace(PROBLEM, time_at_risk=pg.TimeAtRisk(1, 730))
    other = _same_rows_as(result.data, problem=longer)
    with pytest.raises(DataError, match="different time-at-risk"):
        pg.predict(result.model, other, rows=result.partition.test)
    # Other cohort ids are allowed: another database numbers its cohorts its own way.
    renumbered = dataclasses.replace(PROBLEM, target=pg.Cohort(101), outcome=pg.Cohort(303))
    other_ids = _same_rows_as(result.data, problem=renumbered)
    risks = pg.predict(result.model, other_ids, label="validation")
    assert risks.label == "validation"
    # Found by the milestone 2 review: data from the development database can hold the
    # training people whatever its problem says, so no default label is true for it.
    with pytest.raises(SpecError, match="development database is predicted without a label"):
        pg.predict(result.model, other_ids)


def test_fit_without_a_partition_uses_every_row(eunomia_file: Path, tmp_path: Path) -> None:
    with pg.eunomia() as cdm:
        data = pg.extract(PROBLEM, cdm, covariates=SMALL, cache=tmp_path)
    model = pg.fit(pg.LogisticRegression(variance=0.05), data)
    cv = model.cv_predictions
    assert cv is not None
    assert cv.to_arrow().num_rows == data.population.num_rows
    assert model.development.performance is None


def test_the_diagnostics_are_part_of_the_result(result: pg.DevelopmentResult) -> None:
    # This test used to check that report() said "milestone 3"; report is built in
    # milestone 3 elsewhere and tested with it.
    assert result.diagnostics.checks
    assert "Design check" not in str(result)


def test_a_printed_result_shows_no_small_count(result: pg.DevelopmentResult) -> None:
    text = str(result)
    assert f"Entries: {result.model.development.n}," in text
    few = dataclasses.replace(result.model.development, n_outcomes=3)
    tiny = pg.DevelopmentResult._create(
        analysis=result.analysis,
        model=result.model._replace(development=few),
        evaluation={},
        diagnostics=result.diagnostics,
        data=None,
        partition=None,
        predictions=None,
        provenance=result.provenance,
    )
    assert "outcomes: suppressed" in str(tiny)
    assert "outcomes: 3" not in str(tiny)


@pytest.mark.cyclops
def test_a_model_with_only_an_intercept_is_a_converged_fit(
    cdm: pg.CdmDatabase, no_bootstrap: None
) -> None:
    # Found by the milestone 2 review: on 200 sampled people with demographics only the
    # best model keeps no covariate. Cyclops reports that as POOR_BLR_STEP under the
    # gradient criterion, and develop raised "did not converge".
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = pg.develop(
            PROBLEM, cdm, covariates=Covariates([Demographics()]), max_persons=200, seed=0
        )
    assert all(row["score"] is not None for row in result.model.tuning.to_pylist())
    train = result.predictions["train"].to_arrow()
    outcome = np.asarray(train.column("outcome").to_pylist(), dtype=float)
    risk = np.asarray(train.column("risk").to_pylist())
    if result.model.importance.num_rows == 0:
        # Intercept only: everyone gets the overall risk of the training set.
        np.testing.assert_allclose(risk, outcome.mean(), rtol=1e-6)


def test_analysis_validates_fields_eagerly_and_develop_detects_explicit_seed(
    eunomia_file: Path,
) -> None:
    from prognos.preprocessing import Normalize

    bad_tar = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(-5, 365)
    )
    with pytest.raises(SpecError, match="overlaps"):
        pg.Analysis(problem=bad_tar)

    for bad_kwargs in [
        {"problem": "not_a_problem"},
        {"problem": PROBLEM, "covariates": []},
        {"problem": PROBLEM, "estimator": "lasso"},
        {"problem": PROBLEM, "preprocessing": [object()]},
        {"problem": PROBLEM, "split": {}},
        {"problem": PROBLEM, "tuning": {}},
        {"problem": PROBLEM, "extra_metrics": ["bad"]},
        {"problem": PROBLEM, "horizons": [180]},
        {"problem": PROBLEM, "estimator": pg.CoxRegression(), "horizons": []},
        {"problem": PROBLEM, "estimator": pg.CoxRegression(), "horizons": [0]},
        {"problem": PROBLEM, "max_persons": 0},
        {"problem": PROBLEM, "max_persons": True},
        {"problem": PROBLEM, "seed": -1},
        {"problem": PROBLEM, "seed": True},
        {"problem": PROBLEM, "name": 123},
    ]:
        with pytest.raises(SpecError):
            pg.Analysis(**bad_kwargs)  # type: ignore[arg-type]

    with pytest.raises(DataError, match="outside the time-at-risk"):
        pg.Analysis(problem=PROBLEM, estimator=pg.CoxRegression(), horizons=[400])

    # Valid preprocessing sequence passes.
    valid = pg.Analysis(problem=PROBLEM, preprocessing=[Normalize()])
    assert valid.preprocessing == (Normalize(),)

    # develop rejects explicit seed=0 with an Analysis object.
    analysis = pg.Analysis(problem=PROBLEM, seed=42)
    with pg.eunomia() as cdm, pytest.raises(SpecError, match="Options were given together"):
        pg.develop(analysis, cdm, seed=0)  # type: ignore[call-overload]
