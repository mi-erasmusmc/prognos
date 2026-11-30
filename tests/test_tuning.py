"""Searches and Tuning: validation at construction."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from hypothesis import given
from hypothesis import strategies as st

from prognos import _codec
from prognos._errors import SpecError
from prognos._tuning import Choice, LogUniform, Search, Tuning, Uniform


def assert_four_parts(error: SpecError) -> None:
    text = str(error)
    assert text.count(". ") >= 3
    assert " Got " in text
    assert text.endswith(".")


BAD: dict[str, Callable[[], object]] = {
    "choice_empty": lambda: Choice([]),
    "choice_text": lambda: Choice("abc"),
    "choice_not_sequence": lambda: Choice(4),  # type: ignore[arg-type]
    "choice_repeated": lambda: Choice([4, 4]),
    "uniform_high_not_above_low": lambda: Uniform(1.0, 1.0),
    "uniform_low_not_number": lambda: Uniform("0", 1.0),  # type: ignore[arg-type]
    "uniform_high_infinite": lambda: Uniform(0.0, float("inf")),
    "log_uniform_low_zero": lambda: LogUniform(0.0, 1.0),
    "log_uniform_high_below_low": lambda: LogUniform(10.0, 1.0),
    "log_uniform_low_nan": lambda: LogUniform(float("nan"), 1.0),
    "tuning_strategy_unknown": lambda: Tuning(strategy="bayes"),  # type: ignore[arg-type]
    "tuning_candidates_zero": lambda: Tuning(candidates=0),
    "tuning_candidates_not_int": lambda: Tuning(candidates=2.5),  # type: ignore[arg-type]
    "tuning_metric_unknown": lambda: Tuning(metric="accuracy"),  # type: ignore[arg-type]
}

GOOD: dict[str, Callable[[], object]] = {
    "choice_one_value": lambda: Choice([4]),
    "choice_text_values": lambda: Choice(["a", "b"]),
    "uniform_negative_range": lambda: Uniform(-1.0, 1.0),
    "log_uniform": lambda: LogUniform(0.001, 10.0),
    "tuning_defaults": lambda: Tuning(),
    "tuning_random_one_candidate": lambda: Tuning(strategy="random", candidates=1),
    "tuning_brier": lambda: Tuning(metric="brier"),
}


@pytest.mark.parametrize("case", sorted(BAD))
def test_invalid_value_raises_spec_error_with_four_parts(case: str) -> None:
    with pytest.raises(SpecError) as caught:
        BAD[case]()
    assert_four_parts(caught.value)


@pytest.mark.parametrize("case", sorted(GOOD))
def test_valid_value_is_accepted(case: str) -> None:
    GOOD[case]()


def test_choice_values_become_a_tuple() -> None:
    assert Choice([4, 6, 8]).values == (4, 6, 8)


def test_range_bounds_become_floats() -> None:
    search = LogUniform(1, 10)
    assert isinstance(search.low, float) and isinstance(search.high, float)
    assert search == LogUniform(1.0, 10.0)


def test_search_is_encoded_as_an_object() -> None:
    assert _codec.encode(Choice([4, 6, 8])) == {"type": "Choice", "values": [4, 6, 8]}
    assert _codec.encode(Uniform(0, 1)) == {"type": "Uniform", "low": 0.0, "high": 1.0}


searches: st.SearchStrategy[Search[object]] = st.one_of(
    st.lists(st.integers() | st.text(max_size=5), min_size=1, max_size=4, unique=True).map(Choice),
    st.tuples(st.floats(-1e6, 1e6), st.floats(1e-3, 1e6)).map(lambda t: Uniform(t[0], t[0] + t[1])),
    st.tuples(st.floats(1e-6, 1e3), st.floats(1.5, 1e3)).map(
        lambda t: LogUniform(t[0], t[0] * t[1])
    ),
)


@given(searches)
def test_search_round_trips_through_json(value: Search[object]) -> None:
    assert _codec.decode(_codec.encode(value), Search) == value


@given(
    st.builds(
        Tuning,
        strategy=st.sampled_from(["auto", "grid", "random"]),
        candidates=st.integers(1, 1000),
        metric=st.sampled_from(["auto", "auroc", "auprc", "brier", "c_index", "c_index_uno"]),
    )
)
def test_tuning_round_trips_through_json(value: Tuning) -> None:
    assert _codec.decode(_codec.encode(value), Tuning) == value
