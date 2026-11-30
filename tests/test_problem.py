"""Cohort, TimeAtRisk and Problem: validation at construction and JSON."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from prognos import _codec
from prognos._errors import SpecError
from prognos._problem import Cohort, Problem, TimeAtRisk


def assert_four_parts(error: SpecError) -> None:
    text = str(error)
    assert text.count(". ") >= 3
    assert " Got " in text
    assert text.endswith(".")


def problem(**changes: object) -> Problem:
    arguments: dict[str, object] = {
        "target": Cohort(1),
        "outcome": Cohort(3),
        "time_at_risk": TimeAtRisk(1, 365),
    }
    arguments.update(changes)
    return Problem(**arguments)  # type: ignore[arg-type]


BAD: dict[str, Callable[[], object]] = {
    "cohort_without_id_or_definition": lambda: Cohort(),
    "cohort_id_not_int": lambda: Cohort("1"),  # type: ignore[arg-type]
    "cohort_id_bool": lambda: Cohort(True),
    "cohort_id_negative": lambda: Cohort(-1),
    "cohort_name_not_text": lambda: Cohort(1, name=5),  # type: ignore[arg-type]
    "cohort_definition_not_json": lambda: Cohort(definition="{not json"),
    "cohort_definition_not_object": lambda: Cohort(definition="[1, 2]"),
    "cohort_definition_not_text": lambda: Cohort(definition={"a": 1}),  # type: ignore[arg-type]
    "tar_start_not_int": lambda: TimeAtRisk(1.5, 365),  # type: ignore[arg-type]
    "tar_end_not_int": lambda: TimeAtRisk(1, "365"),  # type: ignore[arg-type]
    "tar_start_anchor_unknown": lambda: TimeAtRisk(1, 2, start_anchor="index"),  # type: ignore[arg-type]
    "tar_end_anchor_unknown": lambda: TimeAtRisk(1, 2, end_anchor="exit"),  # type: ignore[arg-type]
    "tar_end_before_start": lambda: TimeAtRisk(5, 1),
    "problem_target_not_cohort": lambda: problem(target=1),
    "problem_outcome_not_cohort": lambda: problem(outcome=3),
    "problem_time_at_risk_not_tar": lambda: problem(time_at_risk=(1, 365)),
    "problem_first_entry_only_not_bool": lambda: problem(first_entry_only=1),
    "problem_min_prior_observation_negative": lambda: problem(min_prior_observation=-1),
    "problem_min_prior_observation_not_int": lambda: problem(min_prior_observation=365.0),
    "problem_prior_outcome_unknown": lambda: problem(prior_outcome="drop"),
    "problem_lookback_negative": lambda: problem(prior_outcome_lookback=-30),
    "problem_follow_up_unknown": lambda: problem(incomplete_follow_up="weight"),
    "problem_name_not_text": lambda: problem(name=1),
}

GOOD: dict[str, Callable[[], object]] = {
    "cohort_with_id": lambda: Cohort(1),
    "cohort_with_id_zero": lambda: Cohort(0),
    "cohort_with_definition_only": lambda: Cohort(definition='{"PrimaryCriteria": {}}'),
    "cohort_with_name": lambda: Cohort(1, name="Celecoxib new users"),
    "tar_start_and_end_equal": lambda: TimeAtRisk(1, 1),
    "tar_end_before_start_with_other_anchor": lambda: TimeAtRisk(30, 0, end_anchor="cohort_end"),
    "tar_both_anchors_cohort_end": lambda: TimeAtRisk(
        0, 0, start_anchor="cohort_end", end_anchor="cohort_end"
    ),
    "problem_defaults": lambda: problem(),
    "problem_first_entry_only_false": lambda: problem(first_entry_only=False),
    "problem_min_prior_observation_zero": lambda: problem(min_prior_observation=0),
    "problem_prior_outcome_keep": lambda: problem(prior_outcome="keep"),
    "problem_lookback_zero": lambda: problem(prior_outcome_lookback=0),
    "problem_follow_up_drop_non_outcomes": lambda: problem(
        incomplete_follow_up="drop_non_outcomes"
    ),
    "problem_follow_up_drop": lambda: problem(incomplete_follow_up="drop"),
    "problem_name": lambda: problem(name="GI bleed"),
}


@pytest.mark.parametrize("case", sorted(BAD))
def test_invalid_value_raises_spec_error_with_four_parts(case: str) -> None:
    with pytest.raises(SpecError) as caught:
        BAD[case]()
    assert_four_parts(caught.value)


@pytest.mark.parametrize("case", sorted(GOOD))
def test_valid_value_is_accepted(case: str) -> None:
    GOOD[case]()


def test_error_message_shows_offending_value() -> None:
    with pytest.raises(SpecError, match=r"Got TimeAtRisk\(start=5, end=1"):
        TimeAtRisk(5, 1)


def test_cohort_definition_is_stored_as_equivalent_json() -> None:
    cohort = Cohort(1, definition='{\n  "PrimaryCriteria":   {"a": [1, 2]}\n}')
    assert cohort.definition is not None
    assert json.loads(cohort.definition) == {"PrimaryCriteria": {"a": [1, 2]}}


def test_from_file_reads_definition_and_names_after_file(tmp_path: Path) -> None:
    path = tmp_path / "gi_bleed.json"
    path.write_text('{"PrimaryCriteria": {"CriteriaList": []}}')
    cohort = Cohort.from_file(path)
    assert cohort.name == "gi_bleed"
    assert cohort.definition is not None
    assert json.loads(cohort.definition) == {"PrimaryCriteria": {"CriteriaList": []}}
    assert cohort.id is not None and 0 <= cohort.id < 2**31


def test_from_file_derives_the_same_id_from_the_same_content(tmp_path: Path) -> None:
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    first.write_text('{"PrimaryCriteria": {"x": 1}}')
    second.write_text('{ "PrimaryCriteria" : { "x" : 1 } }')
    assert Cohort.from_file(first).id == Cohort.from_file(second).id


def test_from_file_keeps_given_id_and_name(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    path.write_text('{"PrimaryCriteria": {}}')
    cohort = Cohort.from_file(path, id=7, name="Mine")
    assert (cohort.id, cohort.name) == (7, "Mine")


def test_from_file_refuses_json_that_is_not_circe(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    path.write_text('{"something": 1}')
    with pytest.raises(SpecError) as caught:
        Cohort.from_file(path)
    assert_four_parts(caught.value)


def test_from_file_refuses_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    path.write_text("{")
    with pytest.raises(SpecError):
        Cohort.from_file(path)


def test_from_file_refuses_missing_file(tmp_path: Path) -> None:
    with pytest.raises(SpecError) as caught:
        Cohort.from_file(tmp_path / "missing.json")
    assert_four_parts(caught.value)


def test_problem_json_embeds_cohort_definition_as_object() -> None:
    target = Cohort(1, definition='{"PrimaryCriteria": {"a": 1}}')
    data = json.loads(problem(target=target).to_json())
    assert data["schema"] == "prognos.problem/1.0"
    assert data["type"] == "Problem"
    assert data["target"]["definition"] == {"PrimaryCriteria": {"a": 1}}
    assert data["min_prior_observation"] == 365


def test_problem_from_json_refuses_other_kind() -> None:
    text = problem().to_json().replace("prognos.problem/", "prognos.covariates/")
    with pytest.raises(SpecError):
        Problem.from_json(text)


definitions = st.dictionaries(
    st.text(max_size=5), st.integers() | st.text(max_size=5), max_size=3
).map(json.dumps)
cohorts = st.builds(
    Cohort,
    id=st.integers(0, 2**31),
    name=st.none() | st.text(max_size=10),
    definition=st.none() | definitions,
)
times_at_risk = st.builds(
    lambda start, length, anchor: TimeAtRisk(
        start, start + length, start_anchor=anchor, end_anchor=anchor
    ),
    st.integers(-10, 400),
    st.integers(0, 3650),
    st.sampled_from(["cohort_start", "cohort_end"]),
)
problems = st.sampled_from(["exclude", "keep"]).flatmap(
    lambda prior: st.builds(
        Problem,
        target=cohorts,
        outcome=cohorts,
        time_at_risk=times_at_risk,
        first_entry_only=st.booleans(),
        min_prior_observation=st.integers(0, 10_000),
        prior_outcome=st.just(prior),
        prior_outcome_lookback=(
            st.none() if prior == "keep" else (st.none() | st.integers(0, 10_000))
        ),
        incomplete_follow_up=st.sampled_from(["keep", "drop", "drop_non_outcomes"]),
        name=st.none() | st.text(max_size=10),
    )
)


@given(problems)
def test_problem_round_trips_through_json_with_a_stable_hash(value: Problem) -> None:
    rebuilt = Problem.from_json(value.to_json())
    assert rebuilt == value
    assert _codec.decode(_codec.encode(value), Problem) == value
    assert _codec.spec_hash(rebuilt) == _codec.spec_hash(value)
