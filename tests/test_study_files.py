"""A study as files: Study.save, Study.load and the study's identity."""

from __future__ import annotations

import dataclasses
import json
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import prognos as pg
from prognos._analysis import _model_identity, _study_identity
from prognos._errors import DataError, MissingDependencyError, SpecError
from prognos.covariates import (
    CohortPresence,
    ConceptCounts,
    Concepts,
    Covariates,
    Demographics,
    Events,
    MeasurementValues,
    RiskScore,
    Window,
)
from prognos.extend import Estimator
from prognos.preprocessing import Impute, Normalize, RemoveRareCovariates

DEFINITION = json.dumps(
    {"ConceptSets": [], "PrimaryCriteria": {"CriteriaList": [], "ObservationWindow": {}}}
)
PROBLEM = pg.Problem(
    target=pg.Cohort(1, name="celecoxib"),
    outcome=pg.Cohort(3),
    time_at_risk=pg.TimeAtRisk(1, 365),
    name="year",
)
EVERYTHING = pg.Analysis(
    problem=pg.Problem(
        target=pg.Cohort(1001, name="from ATLAS", definition=DEFINITION),
        outcome=pg.Cohort(1002, definition=DEFINITION),
        time_at_risk=pg.TimeAtRisk(0, 30, start_anchor="cohort_start", end_anchor="cohort_end"),
        first_entry_only=False,
        min_prior_observation=180,
        prior_outcome="keep",
        incomplete_follow_up="drop_non_outcomes",
        name="every option",
    ),
    covariates=Covariates(
        [
            Demographics(),
            Concepts(domain="drug", window=Window(-30, -1), eras=True, ancestors=True),
            ConceptCounts(domain="visit", window=Window(-365, -1)),
            MeasurementValues(window=Window(-180, -1), as_range_groups=True),
            RiskScore(score="charlson"),
            CohortPresence(cohorts=[pg.Cohort(7, name="frailty")], window=Window(None, -1)),
            Events(domains=["condition", "drug"], window=Window(-90, -1)),
        ],
        exclude_concepts=[1118084],
    ),
    estimator=pg.XGBoost(n_trees=50, max_depth=pg.Choice([2, 3])),
    preprocessing=[RemoveRareCovariates(min_fraction=0.01), Impute(), Normalize(method="robust")],
    split=pg.Split(test_fraction=0.3, folds=5, stratify=False),
    tuning=pg.Tuning(strategy="random", candidates=4, metric="auprc"),
    max_persons=1000,
    seed=11,
    name="everything",
)


def _round_trip(study: pg.Study, path: Path) -> pg.Study:
    study.save(path)
    return pg.Study.load(path)


# --- Specifications: no database ------------------------------------------------------------


def test_every_kind_of_specification_comes_back_equal(tmp_path: Path) -> None:
    study = pg.Study(
        name="every",
        analyses=[
            EVERYTHING,
            pg.Analysis(problem=PROBLEM),
            pg.Analysis(problem=PROBLEM, estimator=pg.MLP(layers=pg.Choice([1, 2])), horizons=None),
            pg.Analysis(
                problem=PROBLEM,
                estimator=pg.LogisticRegression(penalty="ridge", variance=pg.LogUniform(0.01, 1)),
            ),
        ],
        description="Every option a study can carry.",
        min_cell_count=11,
    )
    loaded = _round_trip(study, tmp_path / "study")
    assert loaded == study
    # Cohort definitions travel inside study.json, as data.
    document = json.loads((tmp_path / "study" / "study.json").read_text())
    assert document["schema"] == "prognos.study/1.0"
    target = document["analyses"][0]["problem"]["target"]
    assert target["definition"] == json.loads(DEFINITION)
    assert (
        loaded.analyses[0].problem.target.definition == study.analyses[0].problem.target.definition
    )
    assert sorted(p.name for p in (tmp_path / "study").iterdir()) == ["study.json"]


def test_a_grid_comes_back_equal(tmp_path: Path) -> None:
    study = pg.Study.grid(
        name="grid",
        problems=[PROBLEM, dataclasses.replace(PROBLEM, time_at_risk=pg.TimeAtRisk(1, 90))],
        estimators={"lasso": pg.LogisticRegression(), "boosting": pg.XGBoost()},
        covariates=[None, Covariates([Demographics()])],
        split=pg.Split(folds=4),
        min_cell_count=10,
        seed=3,
    )
    assert _round_trip(study, tmp_path / "grid") == study


cohorts = st.builds(pg.Cohort, st.integers(0, 2**31 - 1), name=st.none() | st.text(max_size=12))
problems = st.builds(
    pg.Problem,
    target=cohorts,
    outcome=cohorts,
    time_at_risk=st.builds(pg.TimeAtRisk, st.integers(1, 30), st.integers(31, 900)),
    first_entry_only=st.booleans(),
    min_prior_observation=st.integers(0, 1000),
    name=st.none() | st.text(min_size=1, max_size=12),
)
estimators = st.one_of(
    st.builds(pg.LogisticRegression, variance=st.floats(0.001, 10.0)),
    st.builds(pg.XGBoost, n_trees=st.integers(1, 500)),
)
analyses = st.builds(
    pg.Analysis,
    problem=problems,
    estimator=st.none() | estimators,
    split=st.none() | st.builds(pg.Split, folds=st.integers(2, 10)),
    seed=st.integers(0, 2**31),
    name=st.none() | st.text(min_size=1, max_size=20),
)
names = st.text(min_size=1, max_size=20).filter(
    lambda s: s.strip() != "" and not any(c in s for c in "/\\:")
)
studies = st.builds(
    pg.Study,
    name=names,
    analyses=st.lists(analyses, max_size=4),
    description=st.text(max_size=40),
    min_cell_count=st.integers(0, 50),
)


@settings(max_examples=40, deadline=None)
@given(studies)
def test_any_study_round_trips_with_the_same_identity(study: pg.Study) -> None:
    with tempfile.TemporaryDirectory() as folder:
        loaded = _round_trip(study, Path(folder) / "s")
    assert loaded == study
    assert _study_identity(loaded) == _study_identity(study)


def test_the_identity_follows_what_the_study_asks_for() -> None:
    study = pg.Study(name="s", analyses=[pg.Analysis(problem=PROBLEM, name="a")])
    same = _study_identity(study)
    assert len(same) == 64 and int(same, 16) >= 0
    # Not the description or the minimum cell count: they do not change what is computed.
    assert _study_identity(dataclasses.replace(study, description="x", min_cell_count=20)) == same
    # Every analysis, its name, the study's name and the order of analyses.
    changed_tar = dataclasses.replace(PROBLEM, time_at_risk=pg.TimeAtRisk(1, 366))
    other = pg.Analysis(problem=PROBLEM, name="b", seed=1)
    for changed in (
        pg.Study(name="s", analyses=[pg.Analysis(problem=changed_tar, name="a")]),
        pg.Study(name="s", analyses=[pg.Analysis(problem=PROBLEM, name="a", seed=1)]),
        pg.Study(name="s", analyses=[pg.Analysis(problem=PROBLEM, name="renamed")]),
        pg.Study(name="t", analyses=[pg.Analysis(problem=PROBLEM, name="a")]),
        pg.Study(name="s", analyses=[pg.Analysis(problem=PROBLEM, name="a"), other]),
    ):
        assert _study_identity(changed) != same
    swapped = pg.Study(name="s", analyses=[other, study.analyses[0]])
    assert _study_identity(swapped) != _study_identity(
        pg.Study(name="s", analyses=[study.analyses[0], other])
    )


# --- What cannot travel, and what is not a study ------------------------------------------


@dataclasses.dataclass(frozen=True)
class Unregistered(Estimator):
    strength: float = 1.0


class FakeClassifier:
    def fit(self, X: Any, y: Any) -> FakeClassifier:  # noqa: ANN401
        return self

    def predict_proba(self, X: Any) -> Any:  # noqa: ANN401
        return X

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {}

    def set_params(self, **params: object) -> FakeClassifier:
        return self


@pytest.mark.parametrize(
    ("estimator", "match"),
    [
        (Unregistered(), "has no registered name"),
        (pg.SklearnClassifier(FakeClassifier()), "SklearnClassifier, which cannot be part"),  # type: ignore[arg-type]
    ],
)
def test_an_analysis_that_cannot_travel_is_refused_before_anything_is_written(
    tmp_path: Path, estimator: Estimator, match: str
) -> None:
    study = pg.Study(
        name="s",
        analyses=[pg.Analysis(problem=PROBLEM), pg.Analysis(problem=PROBLEM, estimator=estimator)],
    )
    with pytest.raises(SpecError, match=match):
        study.save(tmp_path / "study")
    assert list(tmp_path.iterdir()) == []


def test_save_replaces_a_study_and_nothing_else(tmp_path: Path) -> None:
    first = pg.Study(name="first", analyses=[pg.Analysis(problem=PROBLEM)])
    second = pg.Study(name="second")
    first.save(tmp_path / "study")
    second.save(tmp_path / "study")
    assert pg.Study.load(tmp_path / "study") == second
    assert sorted(p.name for p in tmp_path.iterdir()) == ["study"]

    other = tmp_path / "other"
    other.mkdir()
    (other / "study.json").write_text('{"schema": "somebody.else/1.0"}')
    (other / "notes.txt").write_text("keep me")
    with pytest.raises(DataError, match="not a saved study"):
        second.save(other)
    assert (other / "notes.txt").read_text() == "keep me"
    afile = tmp_path / "file"
    afile.write_text("x")
    with pytest.raises(DataError, match="not a saved study"):
        second.save(afile)
    # An empty folder is fine.
    (tmp_path / "empty").mkdir()
    second.save(tmp_path / "empty")
    assert pg.Study.load(tmp_path / "empty") == second


def test_load_refuses_what_is_not_a_study(tmp_path: Path) -> None:
    with pytest.raises(SpecError, match=r"has no study\.json"):
        pg.Study.load(tmp_path)
    (tmp_path / "study.json").write_text("not json")
    with pytest.raises(SpecError, match="cannot be read as JSON"):
        pg.Study.load(tmp_path)
    for schema in ("prognos.model/1.0", "prognos.study/2.0", "prognos.study/1.9"):
        (tmp_path / "study.json").write_text(json.dumps({"schema": schema, "name": "s"}))
        with pytest.raises(SpecError, match="study"):
            pg.Study.load(tmp_path)
    (tmp_path / "study.json").write_text(
        json.dumps({"schema": "prognos.study/1.0", "name": "s", "connection": "x"})
    )
    with pytest.raises(SpecError, match="does not know: connection"):
        pg.Study.load(tmp_path)


def test_load_names_an_extension_package_that_is_not_installed(tmp_path: Path) -> None:
    pg.Study(name="s", analyses=[pg.Analysis(problem=PROBLEM)]).save(tmp_path / "s")
    file = tmp_path / "s" / "study.json"
    document = json.loads(file.read_text())
    document["analyses"][0]["estimator"] = {"type": "notinstalledlab.Model"}
    file.write_text(json.dumps(document))
    with pytest.raises(MissingDependencyError, match="notinstalledlab"):
        pg.Study.load(tmp_path / "s")


def test_a_study_file_holds_no_connection_details(tmp_path: Path, eunomia_file: Path) -> None:
    study = pg.Study(name="s", analyses=[pg.Analysis(problem=PROBLEM)])
    study.save(tmp_path / "s")
    text = (tmp_path / "s" / "study.json").read_text()
    assert str(eunomia_file) not in text and "duckdb" not in text.lower()


# --- Models in a study (Cyclops) -------------------------------------------------------------

cyclops = pytest.mark.cyclops
SMALL = Covariates([Demographics(), Concepts(domain="condition", window=Window(-365, -1))])


@pytest.fixture(scope="module")
def developed(
    _session_cdm: pg.CdmDatabase,
    eunomia_cache: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> pg.DevelopmentResult:
    pytest.importorskip("cyclops")
    from .conftest import _cached_development, _shared_root

    def _build() -> pg.DevelopmentResult:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pg.develop(
                PROBLEM,
                _session_cdm,
                covariates=SMALL,
                estimator=pg.LogisticRegression(variance=0.1),
                cache=eunomia_cache,
            )

    return _cached_development(_shared_root(tmp_path_factory), "study_files_developed", _build)


def _risks(model: pg.Model, result: pg.DevelopmentResult) -> np.ndarray:
    table = pg.predict(model, result.data, rows=result.partition.test).to_arrow()
    return np.asarray(table.column("risk").to_numpy())


@cyclops
def test_a_model_given_as_an_object_or_a_path_travels_in_the_study(
    developed: pg.DevelopmentResult, tmp_path: Path
) -> None:
    developed.model.save(tmp_path / "saved_model")
    study = pg.Study(
        name="validation",
        validations=[
            pg.ModelValidation(model=developed.model, recalibrate=True, name="object"),
            pg.ModelValidation(
                model=tmp_path / "saved_model",
                target=pg.Cohort(2),
                outcome=pg.Cohort(3, name="bleed"),
                horizons=[365],
                name="path",
            ),
        ],
        min_cell_count=7,
    )
    loaded = _round_trip(study, tmp_path / "study")
    assert sorted(p.name for p in (tmp_path / "study" / "models").iterdir()) == [
        "validation_1",
        "validation_2",
    ]
    # Written with the study's minimum cell count.
    for folder in ("validation_1", "validation_2"):
        written = json.loads(
            (tmp_path / "study" / "models" / folder / "development.json").read_text()
        )
        assert written["min_cell_count"] == 7
    first, second = loaded.validations
    assert isinstance(first.model, pg.Model) and isinstance(second.model, pg.Model)
    assert (first.recalibrate, first.name, first.target, first.horizons) == (
        True,
        "object",
        None,
        None,
    )
    assert second.target == pg.Cohort(2) and second.outcome == pg.Cohort(3, name="bleed")
    assert second.horizons == (365,) and second.name == "path"
    # The model that comes back gives the same risks as the one that was developed.
    expected = _risks(developed.model, developed)
    np.testing.assert_allclose(_risks(first.model, developed), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(_risks(second.model, developed), expected, rtol=0, atol=1e-12)
    # The identity is the same before and after, and the same for the object and the path.
    assert _study_identity(loaded) == _study_identity(study)
    assert _model_identity(developed.model) == _model_identity(tmp_path / "saved_model")
    assert _model_identity(first.model) == _model_identity(developed.model)


@cyclops
def test_the_identity_of_a_model_is_its_content(
    developed: pg.DevelopmentResult,
    tmp_path: Path,
    cdm: pg.CdmDatabase,
    eunomia_cache: Path,
    no_bootstrap: None,
) -> None:
    study = pg.Study(name="v", validations=[pg.ModelValidation(model=developed.model)])
    same = _study_identity(study)
    assert _study_identity(dataclasses.replace(study, min_cell_count=50)) == same
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        other = pg.develop(
            PROBLEM,
            cdm,
            covariates=SMALL,
            estimator=pg.LogisticRegression(variance=0.01),
            cache=eunomia_cache,
        )
    assert _model_identity(other.model) != _model_identity(developed.model)
    changed = pg.Study(name="v", validations=[pg.ModelValidation(model=other.model)])
    assert _study_identity(changed) != same
    recalibrating = pg.Study(
        name="v", validations=[pg.ModelValidation(model=developed.model, recalibrate=True)]
    )
    assert _study_identity(recalibrating) != same


@cyclops
def test_a_damaged_model_in_a_study_is_named(
    developed: pg.DevelopmentResult, tmp_path: Path
) -> None:
    pg.Study(name="v", validations=[pg.ModelValidation(model=developed.model)]).save(tmp_path / "s")
    (tmp_path / "s" / "models" / "validation_1" / "model.json").unlink()
    with pytest.raises(SpecError, match="models/validation_1 cannot be read"):
        pg.Study.load(tmp_path / "s")
    document = json.loads((tmp_path / "s" / "study.json").read_text())
    document["validations"][0]["model"] = "../elsewhere"
    (tmp_path / "s" / "study.json").write_text(json.dumps(document))
    with pytest.raises(SpecError, match="outside the study's models folder"):
        pg.Study.load(tmp_path / "s")


@cyclops
def test_a_label_that_does_not_exist_names_the_labels_that_do(
    developed: pg.DevelopmentResult,
) -> None:
    with pytest.raises(
        KeyError, match=r"no evaluation for the label 'Test'.*'train', 'cv', 'test'"
    ):
        developed.evaluation["Test"]  # type: ignore[index]
    with pytest.raises(KeyError, match="no predictions for the label 'validation'"):
        developed.predictions["validation"]
    assert developed.evaluation.get("Test") is None  # type: ignore[call-overload]
    assert "test" in developed.evaluation and "Test" not in developed.evaluation
    assert list(developed.evaluation) == ["train", "cv", "test"]
    with pytest.raises(TypeError):
        developed.evaluation["test"] = developed.evaluation["cv"]  # type: ignore[index]
