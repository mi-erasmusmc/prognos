"""The JSON codec: type names, versioned files, the specification hash and register."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from prognos import _codec
from prognos._errors import MissingDependencyError, SpecError
from prognos._problem import Cohort, Problem, TimeAtRisk
from prognos._split import Split
from prognos.covariates import Concepts, CovariateAnalysis, Covariates, Demographics, Window
from prognos.extend import Estimator, register
from prognos.models import LogisticRegression, XGBoost
from prognos.preprocessing import Impute, PreprocessingStep, RemoveRareCovariates


def problem(**changes: object) -> Problem:
    arguments: dict[str, object] = {
        "target": Cohort(1),
        "outcome": Cohort(3),
        "time_at_risk": TimeAtRisk(1, 365),
    }
    arguments.update(changes)
    return Problem(**arguments)  # type: ignore[arg-type]


@register("codectest.Strength")
@dataclass(frozen=True, slots=True, kw_only=True)
class Strength(Estimator):
    strength: float = 1.0
    name: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Unregistered(Estimator):
    strength: float = 1.0


def test_encode_writes_type_and_every_field_including_defaults() -> None:
    data = _codec.encode(LogisticRegression())
    assert data == {
        "type": "LogisticRegression",
        "penalty": "lasso",
        "variance": {"type": "LogUniform", "low": 0.001, "high": 10.0},
        "tolerance": 1e-6,
        "max_iterations": 5000,
    }


def test_encode_writes_tuples_as_lists_and_nested_specifications_as_objects() -> None:
    data = _codec.encode(Covariates([Demographics()], exclude_concepts=[1, 2]))
    assert data["exclude_concepts"] == [1, 2]
    assert data["analyses"][0]["type"] == "Demographics"


def test_encode_and_decode_handle_other_modules_dataclasses_generically() -> None:
    for value in (Split(), RemoveRareCovariates(), Impute()):
        assert _codec.decode(_codec.encode(value), type(value)) == value


def test_decode_fills_absent_fields_with_defaults() -> None:
    decoded = _codec.decode({"type": "XGBoost", "n_trees": 50}, XGBoost)
    assert decoded == XGBoost(n_trees=50)


def test_decode_unknown_type_raises_missing_dependency_naming_it() -> None:
    with pytest.raises(MissingDependencyError, match=r"otherlab\.Model"):
        _codec.decode({"type": "otherlab.Model"}, Estimator)


def test_decode_unknown_field_raises_spec_error() -> None:
    with pytest.raises(SpecError, match="colour"):
        _codec.decode({"type": "Window", "colour": "red"}, Window)


def test_decode_missing_required_field_raises_spec_error() -> None:
    with pytest.raises(SpecError, match="domain"):
        _codec.decode({"type": "Concepts"}, CovariateAnalysis)


def test_decode_wrong_expected_class_raises_spec_error() -> None:
    with pytest.raises(SpecError):
        _codec.decode(_codec.encode(Window()), Problem)


def test_decode_not_an_object_raises_spec_error() -> None:
    with pytest.raises(SpecError):
        _codec.decode([1, 2], Window)  # type: ignore[arg-type]


def test_decode_invalid_value_raises_spec_error_from_validation() -> None:
    with pytest.raises(SpecError, match="after the index date"):
        _codec.decode({"type": "Window", "start": -10, "end": 5}, Window)


def test_to_json_writes_schema_version() -> None:
    data = json.loads(_codec.to_json(problem(), kind="problem"))
    assert data["schema"] == "prognos.problem/1.0"


def test_from_json_refuses_newer_major_version_naming_it() -> None:
    text = problem().to_json().replace("prognos.problem/1.0", "prognos.problem/2.0")
    with pytest.raises(SpecError, match=r"2\.0"):
        Problem.from_json(text)


def test_from_json_refuses_newer_minor_version() -> None:
    text = problem().to_json().replace("prognos.problem/1.0", "prognos.problem/1.7")
    with pytest.raises(SpecError, match=r"1\.7"):
        Problem.from_json(text)


def test_from_json_accepts_current_minor_with_defaults_filled() -> None:
    text = json.dumps(
        {
            "schema": "prognos.problem/1.0",
            "type": "Problem",
            "target": {"type": "Cohort", "id": 1},
            "outcome": {"type": "Cohort", "id": 3},
            "time_at_risk": {"type": "TimeAtRisk", "start": 1, "end": 365},
        }
    )
    assert Problem.from_json(text) == problem()


def test_from_json_refuses_missing_schema() -> None:
    data = _codec.encode(problem())
    with pytest.raises(SpecError):
        Problem.from_json(json.dumps(data))


def test_from_json_refuses_text_that_is_not_json() -> None:
    with pytest.raises(SpecError):
        Problem.from_json("not json")


def test_hash_is_64_hex_characters() -> None:
    digest = _codec.spec_hash(problem())
    assert len(digest) == 64
    assert int(digest, 16) >= 0


def test_hash_ignores_names_at_every_level() -> None:
    named = problem(name="GI bleed", target=Cohort(1, name="Celecoxib new users"))
    assert _codec.spec_hash(named) == _codec.spec_hash(problem())
    covariates = Covariates([Concepts(domain="drug", name="drugs")])
    assert _codec.spec_hash(covariates) == _codec.spec_hash(Covariates([Concepts(domain="drug")]))


def test_hash_with_a_default_written_explicitly_is_the_same() -> None:
    explicit = problem(min_prior_observation=365, incomplete_follow_up="keep")
    assert _codec.spec_hash(explicit) == _codec.spec_hash(problem())
    decoded = _codec.decode({"type": "Window", "start": -365, "end": -1}, Window)
    assert _codec.spec_hash(decoded) == _codec.spec_hash(Window())


def test_hash_changes_when_a_value_changes() -> None:
    assert _codec.spec_hash(problem()) != _codec.spec_hash(problem(time_at_risk=TimeAtRisk(1, 730)))


def test_registered_extension_round_trips_under_its_name() -> None:
    data = _codec.encode(Strength(strength=2.0))
    assert data["type"] == "codectest.Strength"
    assert _codec.decode(data, Estimator) == Strength(strength=2.0)


def test_hash_ignores_name_field_of_extension() -> None:
    assert _codec.spec_hash(Strength(name="a")) == _codec.spec_hash(Strength(name="b"))


def test_register_same_class_twice_under_same_name_is_allowed() -> None:
    assert register("codectest.Strength")(Strength) is Strength


def test_register_name_taken_by_another_class_raises_spec_error() -> None:
    with pytest.raises(SpecError, match="already registered"):
        register("codectest.Strength")(Unregistered)


def test_register_second_name_for_the_same_class_raises_spec_error() -> None:
    with pytest.raises(SpecError):
        register("codectest.Other")(Strength)


def test_register_name_without_package_raises_spec_error() -> None:
    @dataclass(frozen=True)
    class Step(PreprocessingStep):
        pass

    with pytest.raises(SpecError, match=r"package\.Thing"):
        register("Step")(Step)


def test_encoding_an_unregistered_extension_raises_spec_error() -> None:
    with pytest.raises(SpecError, match="register"):
        _codec.encode(Unregistered())


def test_unregistered_extension_still_has_a_hash() -> None:
    assert _codec.spec_hash(Unregistered()) != _codec.spec_hash(Unregistered(strength=2.0))
