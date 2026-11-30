"""The population rules, one at a time, on hand-built cohort rows."""

from __future__ import annotations

import itertools
from datetime import date, timedelta
from typing import Any

import numpy as np
import pyarrow as pa
from hypothesis import given, settings
from hypothesis import strategies as st

from prognos._db.population import STEPS, Labelled, label, sample_persons
from prognos._problem import Cohort, Problem, TimeAtRisk

BASE = date(2010, 1, 1)


def rows(*entries: dict[str, Any]) -> pa.Table:
    """Cohort rows; each entry gives person and any of the day columns."""
    defaults = {
        "days_to_cohort_end": 0,
        "days_from_obs_start": 1000,
        "days_to_obs_end": 1000,
        "age": 50,
        "sex": "female",
    }
    full = [defaults | entry for entry in entries]
    return pa.table(
        {
            "row_id": pa.array(range(len(full)), pa.int64()),
            "person_id": pa.array([e["person"] for e in full], pa.int64()),
            "index_date": pa.array(
                [BASE + timedelta(days=e.get("index", 0)) for e in full], pa.date32()
            ),
            "days_to_cohort_end": pa.array([e["days_to_cohort_end"] for e in full], pa.int32()),
            "days_from_obs_start": pa.array([e["days_from_obs_start"] for e in full], pa.int32()),
            "days_to_obs_end": pa.array([e["days_to_obs_end"] for e in full], pa.int32()),
            "age": pa.array([e["age"] for e in full], pa.int16()),
            "sex": pa.array([e["sex"] for e in full]),
            "race": pa.nulls(len(full), pa.string()),
            "ethnicity": pa.nulls(len(full), pa.string()),
        }
    )


def outcomes(*pairs: tuple[int, int]) -> pa.Table:
    return pa.table(
        {
            "row_id": pa.array([p[0] for p in pairs], pa.int64()),
            "days_to_outcome": pa.array([p[1] for p in pairs], pa.int32()),
        }
    )


def problem(**rules: Any) -> Problem:  # noqa: ANN401
    settings_: dict[str, Any] = {"min_prior_observation": 0} | rules
    tar = settings_.pop("time_at_risk", TimeAtRisk(1, 365))
    return Problem(target=Cohort(1), outcome=Cohort(2), time_at_risk=tar, **settings_)


def removed(result: Labelled, step: str) -> int:
    return next(s.removed_entries for s in result.steps if s.step == step)


def column(result: Labelled, name: str) -> list[Any]:
    return result.population.column(name).to_pylist()


def test_every_step_is_listed_in_order_even_when_it_removes_nobody() -> None:
    result = label(rows({"person": 1}), outcomes(), problem())
    assert tuple(s.step for s in result.steps) == STEPS
    assert all(s.removed_entries == 0 for s in result.steps)
    assert result.steps[0].description == "Entries in the target cohort"


def test_entries_outside_observation_are_removed_first() -> None:
    table = rows({"person": 1}, {"person": 2, "days_from_obs_start": None, "days_to_obs_end": None})
    result = label(table, outcomes(), problem())
    assert removed(result, "in_observation") == 1
    assert column(result, "person_id") == [1]
    assert result.steps[0].entries == 2


def test_first_entry_only_keeps_each_persons_earliest_entry() -> None:
    table = rows({"person": 1, "index": 50}, {"person": 1, "index": 10}, {"person": 2})
    result = label(table, outcomes(), problem(first_entry_only=True))
    assert removed(result, "first_entry_only") == 1
    assert column(result, "index_date") == [BASE + timedelta(days=10), BASE]
    kept = label(table, outcomes(), problem(first_entry_only=False))
    assert kept.population.num_rows == 3


def test_first_entry_only_runs_before_later_rules_so_a_failing_first_entry_removes_the_person() -> (
    None
):
    table = rows(
        {"person": 1, "index": 0, "days_from_obs_start": 10},
        {"person": 1, "index": 400, "days_from_obs_start": 410},
    )
    result = label(table, outcomes(), problem(first_entry_only=True, min_prior_observation=365))
    assert result.population.num_rows == 0
    assert removed(result, "first_entry_only") == 1
    assert removed(result, "min_prior_observation") == 1
    assert result.steps[-1].persons == 0


def test_min_prior_observation_counts_days_before_the_index_date_inclusive() -> None:
    table = rows(
        {"person": 1, "days_from_obs_start": 364},
        {"person": 2, "days_from_obs_start": 365},
    )
    result = label(table, outcomes(), problem(min_prior_observation=365))
    assert column(result, "person_id") == [2]
    assert column(result, "days_of_prior_observation") == [365]


def test_prior_outcome_removes_outcomes_before_the_first_day_at_risk() -> None:
    table = rows({"person": 1}, {"person": 2}, {"person": 3})
    result = label(table, outcomes((0, -100), (1, 0), (2, 1)), problem(prior_outcome="exclude"))
    # Day -100 and day 0 (the index date, before day 1 at risk) remove the entry. The
    # attrition counts the two apart: history, and an outcome the model could not predict.
    assert column(result, "person_id") == [3]
    assert removed(result, "prior_outcome") == 1
    assert removed(result, "outcome_before_risk") == 1
    assert column(result, "outcome") == [True]


def test_prior_outcome_lookback_includes_both_bounds() -> None:
    table = rows({"person": 1}, {"person": 2})
    result = label(table, outcomes((0, -30), (1, -31)), problem(prior_outcome_lookback=30))
    assert column(result, "person_id") == [2]


def test_prior_outcome_keep_removes_nobody_but_the_step_is_listed() -> None:
    table = rows({"person": 1})
    result = label(table, outcomes((0, -5)), problem(prior_outcome="keep"))
    assert result.population.num_rows == 1
    assert removed(result, "prior_outcome") == 0
    assert removed(result, "outcome_before_risk") == 0
    assert column(result, "outcome") == [False]


def test_entries_without_a_day_at_risk_in_observation_are_removed() -> None:
    table = rows({"person": 1, "days_to_obs_end": 0}, {"person": 2, "days_to_obs_end": 1})
    result = label(table, outcomes(), problem())
    assert removed(result, "time_at_risk") == 1
    assert column(result, "person_id") == [2]
    assert column(result, "days_at_risk") == [1]
    assert column(result, "follow_up_complete") == [False]


def test_follow_up_rule_keep_keeps_incomplete_follow_up() -> None:
    table = rows({"person": 1, "days_to_obs_end": 100}, {"person": 2})
    result = label(table, outcomes(), problem(incomplete_follow_up="keep"))
    assert column(result, "follow_up_complete") == [False, True]
    assert column(result, "days_at_risk") == [100, 365]


def test_follow_up_rule_drop_keeps_only_complete_follow_up() -> None:
    table = rows(
        {"person": 1, "days_to_obs_end": 100},
        {"person": 2, "days_to_obs_end": 100},
        {"person": 3},
    )
    result = label(table, outcomes((1, 50)), problem(incomplete_follow_up="drop"))
    assert column(result, "person_id") == [3]
    assert removed(result, "incomplete_follow_up") == 2


def test_follow_up_rule_drop_non_outcomes_keeps_outcomes_with_incomplete_follow_up() -> None:
    table = rows(
        {"person": 1, "days_to_obs_end": 100},
        {"person": 2, "days_to_obs_end": 100},
        {"person": 3},
    )
    result = label(table, outcomes((1, 50)), problem(incomplete_follow_up="drop_non_outcomes"))
    assert column(result, "person_id") == [2, 3]
    assert column(result, "outcome") == [True, False]
    assert column(result, "days_to_outcome") == [50, None]
    assert column(result, "days_at_risk") == [50, 365]


def test_outcomes_after_the_end_of_follow_up_or_the_window_do_not_count() -> None:
    table = rows({"person": 1, "days_to_obs_end": 100}, {"person": 2})
    result = label(table, outcomes((0, 101), (1, 366), (1, 400)), problem())
    assert column(result, "outcome") == [False, False]
    assert column(result, "days_at_risk") == [100, 365]


def test_the_first_outcome_in_the_window_is_the_one_labelled() -> None:
    table = rows({"person": 1})
    result = label(table, outcomes((0, 200), (0, 20), (0, 500)), problem())
    assert column(result, "days_to_outcome") == [20]
    assert column(result, "days_at_risk") == [20]


def test_cohort_end_anchor_counts_from_the_exit_date() -> None:
    tar = TimeAtRisk(1, 30, start_anchor="cohort_start", end_anchor="cohort_end")
    table = rows({"person": 1, "days_to_cohort_end": 10})
    result = label(table, outcomes((0, 35)), problem(time_at_risk=tar))
    assert column(result, "outcome") == [True]
    assert column(result, "days_at_risk") == [35]
    assert column(result, "follow_up_complete") == [True]


def test_population_row_ids_are_dense_and_columns_have_the_documented_types() -> None:
    table = rows({"person": 5}, {"person": 6, "days_from_obs_start": None}, {"person": 7})
    result = label(table, outcomes(), problem())
    assert column(result, "row_id") == [0, 1]
    assert result.cohort_row_ids.tolist() == [0, 2]
    schema = result.population.schema
    assert schema.field("row_id").type == pa.int32()
    assert schema.field("age").type == pa.int16()
    assert schema.field("sex").type == pa.dictionary(pa.int8(), pa.string())
    assert result.population.column("sex").combine_chunks().dictionary.to_pylist() == [
        "female",
        "male",
        "unknown",
    ]


def test_sample_persons_depends_only_on_the_seed_and_the_people() -> None:
    people = np.arange(1, 1001, dtype=np.int64)
    first = sample_persons(people, 100, seed=1)
    assert first.size == 100
    assert np.array_equal(first, sample_persons(people[::-1].copy(), 100, seed=1))
    assert not np.array_equal(first, sample_persons(people, 100, seed=2))
    assert np.array_equal(sample_persons(people, 5000, seed=1), people)


entry = st.fixed_dictionaries(
    {
        "person": st.integers(1, 6),
        "index": st.integers(0, 50),
        "days_from_obs_start": st.one_of(st.none(), st.integers(0, 800)),
        "days_to_obs_end": st.integers(0, 800),
        "days_to_cohort_end": st.integers(0, 60),
    }
)


@settings(max_examples=150, deadline=None)
@given(
    entries=st.lists(entry, min_size=1, max_size=15),
    events=st.lists(st.tuples(st.integers(0, 14), st.integers(-400, 800)), max_size=20),
    first_entry_only=st.booleans(),
    min_prior=st.integers(0, 400),
    prior_outcome=st.sampled_from(["exclude", "keep"]),
    lookback=st.one_of(st.none(), st.integers(0, 400)),
    follow_up=st.sampled_from(["keep", "drop", "drop_non_outcomes"]),
    tar_start=st.integers(0, 30),
    tar_length=st.integers(0, 400),
)
def test_attrition_never_increases_from_step_to_step(
    entries: list[dict[str, Any]],
    events: list[tuple[int, int]],
    first_entry_only: bool,
    min_prior: int,
    prior_outcome: str,
    lookback: int | None,
    follow_up: str,
    tar_start: int,
    tar_length: int,
) -> None:
    for e in entries:
        if e["days_from_obs_start"] is None:
            e["days_to_obs_end"] = None
    p = problem(
        time_at_risk=TimeAtRisk(tar_start, tar_start + tar_length),
        first_entry_only=first_entry_only,
        min_prior_observation=min_prior,
        prior_outcome=prior_outcome,
        prior_outcome_lookback=None if prior_outcome == "keep" else lookback,
        incomplete_follow_up=follow_up,
    )
    result = label(rows(*entries), outcomes(*events), p)
    steps = result.steps
    assert tuple(s.step for s in steps) == STEPS
    for before, after in itertools.pairwise(steps):
        assert after.entries <= before.entries
        assert after.persons <= before.persons
        assert after.outcomes <= before.outcomes
        assert after.removed_entries == before.entries - after.entries
        assert after.removed_persons == before.persons - after.persons
    assert steps[-1].entries == result.population.num_rows
    assert all(d >= 1 for d in column(result, "days_at_risk"))
