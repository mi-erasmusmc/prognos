"""Covariate specifications: validation at construction, the default set and JSON."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from hypothesis import given
from hypothesis import strategies as st

from prognos import _codec
from prognos._errors import SpecError
from prognos._problem import Cohort
from prognos.covariates import (
    CohortPresence,
    ConceptCounts,
    Concepts,
    CovariateAnalysis,
    Covariates,
    Demographics,
    Events,
    MeasurementValues,
    RiskScore,
    Window,
)


def assert_four_parts(error: SpecError) -> None:
    text = str(error)
    assert text.count(". ") >= 3
    assert " Got " in text
    assert text.endswith(".")


BAD: dict[str, Callable[[], object]] = {
    "window_end_after_index_date": lambda: Window(-365, 1),
    "window_end_before_start": lambda: Window(-1, -30),
    "window_start_not_int": lambda: Window(-365.0, -1),  # type: ignore[arg-type]
    "window_end_not_int": lambda: Window(-365, None),  # type: ignore[arg-type]
    "analysis_name_not_text": lambda: Concepts(domain="drug", name=3),  # type: ignore[arg-type]
    "analysis_window_not_window": lambda: Concepts(domain="drug", window=(-365, -1)),  # type: ignore[arg-type]
    "analysis_window_none_where_needed": lambda: ConceptCounts(domain="drug", window=None),  # type: ignore[arg-type]
    "demographics_with_window": lambda: Demographics(window=Window()),
    "demographics_age_unknown": lambda: Demographics(age="decades"),  # type: ignore[arg-type]
    "demographics_sex_not_bool": lambda: Demographics(sex="yes"),  # type: ignore[arg-type]
    "demographics_index_year_not_bool": lambda: Demographics(index_year=1),  # type: ignore[arg-type]
    "demographics_all_off": lambda: Demographics(age="none", sex=False),
    "concepts_domain_unknown": lambda: Concepts(domain="lab"),  # type: ignore[arg-type]
    "concepts_eras_for_procedures": lambda: Concepts(domain="procedure", eras=True),
    "concepts_ancestors_not_bool": lambda: Concepts(domain="drug", ancestors=None),  # type: ignore[arg-type]
    "concepts_value_unknown": lambda: Concepts(domain="drug", value="sum"),  # type: ignore[arg-type]
    "concept_counts_domain_unknown": lambda: ConceptCounts(domain="note"),  # type: ignore[arg-type]
    "measurement_aggregate_unknown": lambda: MeasurementValues(aggregate="median"),  # type: ignore[arg-type]
    "measurement_domain_unknown": lambda: MeasurementValues(domain="drug"),  # type: ignore[arg-type]
    "measurement_range_groups_observation": lambda: MeasurementValues(
        domain="observation", as_range_groups=True
    ),
    "measurement_range_groups_std": lambda: MeasurementValues(
        aggregate="std", as_range_groups=True
    ),
    "measurement_range_groups_not_bool": lambda: MeasurementValues(as_range_groups=0),  # type: ignore[arg-type]
    "risk_score_unknown": lambda: RiskScore(score="elixhauser"),  # type: ignore[arg-type]
    "cohort_presence_empty": lambda: CohortPresence(cohorts=[]),
    "cohort_presence_not_cohort": lambda: CohortPresence(cohorts=[1]),  # type: ignore[list-item]
    "cohort_presence_repeated": lambda: CohortPresence(cohorts=[Cohort(1), Cohort(1)]),
    "events_domains_empty": lambda: Events(domains=()),
    "events_domain_unknown": lambda: Events(domains=["lab"]),  # type: ignore[list-item]
    "events_domains_repeated": lambda: Events(domains=["drug", "drug"]),
    "events_domains_text": lambda: Events(domains="drug"),  # type: ignore[arg-type]
    "covariates_not_analysis": lambda: Covariates([Window()]),  # type: ignore[list-item]
    "covariates_names_repeated": lambda: Covariates(
        [Concepts(domain="drug", name="a"), Concepts(domain="condition", name="a")]
    ),
    "covariates_same_analysis_twice": lambda: Covariates(
        [Concepts(domain="drug", name="a"), Concepts(domain="drug", name="b")]
    ),
    "covariates_exclude_not_int": lambda: Covariates([Demographics()], exclude_concepts=["1"]),  # type: ignore[list-item]
    "covariates_exclude_text": lambda: Covariates([Demographics()], exclude_concepts="1"),  # type: ignore[arg-type]
    "covariates_exclude_descendants_not_bool": lambda: Covariates(
        [Demographics()],
        exclude_descendants="no",  # type: ignore[arg-type]
    ),
    "default_end_day_after_index_date": lambda: Covariates.default(end_day=1),
}

GOOD: dict[str, Callable[[], object]] = {
    "window_ending_on_index_date": lambda: Window(-365, 0),
    "window_all_history": lambda: Window(None, -1),
    "window_one_day": lambda: Window(-1, -1),
    "demographics_defaults": lambda: Demographics(),
    "demographics_all_on": lambda: Demographics(
        age="years", race=True, ethnicity=True, index_year=True, index_month=True
    ),
    "concepts_eras_for_drugs": lambda: Concepts(domain="drug", eras=True, ancestors=True),
    "concepts_count": lambda: Concepts(domain="drug", value="count", ancestors=True),
    "concepts_visits": lambda: Concepts(domain="visit"),
    "concept_counts": lambda: ConceptCounts(domain="visit"),
    "measurement_values": lambda: MeasurementValues(aggregate="mean", as_range_groups=True),
    "measurement_values_std": lambda: MeasurementValues(aggregate="std"),
    "measurement_values_observation": lambda: MeasurementValues(
        domain="observation", aggregate="first"
    ),
    "meds_tab_preset": lambda: Covariates.meds_tab(),
    "risk_score": lambda: RiskScore(score="chads2"),
    "cohort_presence": lambda: CohortPresence(cohorts=[Cohort(1), Cohort(2)]),
    "events_one_domain": lambda: Events(domains=["drug"]),
    "covariates_distinct_windows": lambda: Covariates(
        [Concepts(domain="drug"), Concepts(domain="drug", window=Window(-30, -1))]
    ),
    "covariates_exclude_concepts": lambda: Covariates([Demographics()], exclude_concepts=[1118084]),
    "default_end_day_zero": lambda: Covariates.default(end_day=0),
}


@pytest.mark.parametrize("case", sorted(BAD))
def test_invalid_value_raises_spec_error_with_four_parts(case: str) -> None:
    with pytest.raises(SpecError) as caught:
        BAD[case]()
    assert_four_parts(caught.value)


@pytest.mark.parametrize("case", sorted(GOOD))
def test_valid_value_is_accepted(case: str) -> None:
    GOOD[case]()


def test_window_error_shows_offending_window() -> None:
    with pytest.raises(SpecError, match=r"Got Window\(start=-365, end=1\)\.$"):
        Window(-365, 1)


def test_sequences_become_tuples() -> None:
    covariates = Covariates(
        [CohortPresence(cohorts=[Cohort(1)]), Events(domains=["drug"])],
        exclude_concepts=[5],
    )
    assert isinstance(covariates.analyses, tuple)
    assert isinstance(covariates.exclude_concepts, tuple)
    presence, events = covariates.analyses
    assert isinstance(presence, CohortPresence) and isinstance(presence.cohorts, tuple)
    assert isinstance(events, Events) and events.domains == ("drug",)


def test_default_has_demographics_two_windows_per_domain_and_charlson() -> None:
    plp_covs = Covariates.plp(exclude_concepts=[1118084])
    kinds = [type(analysis).__name__ for analysis in plp_covs.analyses]
    assert kinds.count("Demographics") == 1
    assert kinds.count("Concepts") == 10
    assert kinds.count("RiskScore") == 1
    windows = {analysis.window for analysis in plp_covs.analyses if isinstance(analysis, Concepts)}
    assert windows == {Window(-365, -1), Window(-30, -1)}
    ancestors = {
        analysis.domain
        for analysis in plp_covs.analyses
        if isinstance(analysis, Concepts) and analysis.ancestors
    }
    assert ancestors == {"condition", "drug"}
    assert plp_covs.exclude_concepts == (1118084,)
    assert not any(
        isinstance(analysis, Demographics) and analysis.index_year for analysis in plp_covs.analyses
    )

    rich = Covariates.default(exclude_concepts=[1118084])
    assert rich == Covariates.meds_tab(ancestors=True, recency=True, exclude_concepts=[1118084])
    recency = [a for a in rich.analyses if isinstance(a, Concepts) and a.value == "recency"]
    assert len(recency) == 7
    assert {a.domain for a in recency if a.ancestors} == {"condition", "drug"}
    assert {a.window for a in recency} == {Window(None, -1)}


def test_default_end_day_sets_every_window_end() -> None:
    covariates = Covariates.default(end_day=0)
    ends = {analysis.window.end for analysis in covariates.analyses if analysis.window is not None}
    assert ends == {0}


def test_covariates_json_round_trip() -> None:
    covariates = Covariates.default()
    assert Covariates.from_json(covariates.to_json()) == covariates


windows = st.builds(
    lambda end, length: Window(None if length is None else end - length, end),
    st.integers(-1000, 0),
    st.none() | st.integers(0, 1000),
)
domains = st.sampled_from(
    ["condition", "drug", "procedure", "measurement", "observation", "device", "visit"]
)
concepts = domains.flatmap(
    lambda domain: st.builds(
        Concepts,
        domain=st.just(domain),
        window=windows,
        eras=st.booleans() if domain in ("condition", "drug") else st.just(False),
        ancestors=st.booleans() if domain in ("condition", "drug") else st.just(False),
    )
)
demographics_st = (
    st.tuples(
        st.sampled_from(["five_year_groups", "years", "none"]),
        st.booleans(),
        st.booleans(),
        st.booleans(),
    )
    .filter(lambda t: t[0] != "none" or any(t[1:]))
    .map(lambda t: Demographics(age=t[0], sex=t[1], race=t[2], index_year=t[3]))
)
analyses: st.SearchStrategy[CovariateAnalysis] = st.one_of(
    demographics_st,
    concepts,
    st.builds(ConceptCounts, domain=domains, window=windows),
    st.builds(
        MeasurementValues,
        window=windows,
        aggregate=st.sampled_from(["last", "min", "max", "mean"]),
        as_range_groups=st.booleans(),
    ),
    st.builds(
        RiskScore,
        score=st.sampled_from(["charlson", "chads2", "cha2ds2_vasc", "dcsi"]),
        window=windows,
    ),
    st.builds(
        CohortPresence,
        cohorts=st.lists(st.builds(Cohort, id=st.integers(0, 1000)), min_size=1, unique=True),
        window=windows,
    ),
    st.builds(Events, domains=st.lists(domains, min_size=1, unique=True), window=windows),
)


def _non_overlapping(items: list[CovariateAnalysis]) -> bool:
    seen_events: set[Window] = set()
    seen_cohorts: set[tuple[Window, int | None]] = set()
    for item in items:
        if isinstance(item, Events):
            if item.window in seen_events:
                return False
            seen_events.add(item.window)
        elif isinstance(item, CohortPresence):
            for cohort in item.cohorts:
                key = (item.window, cohort.id)
                if key in seen_cohorts:
                    return False
                seen_cohorts.add(key)
    return True


covariate_sets = st.builds(
    Covariates,
    st.lists(analyses, min_size=1, max_size=5, unique=True).filter(_non_overlapping),
    exclude_concepts=st.lists(st.integers(0, 2**40), max_size=3),
    exclude_descendants=st.booleans(),
)


@given(covariate_sets)
def test_covariates_round_trip_through_json_with_a_stable_hash(value: Covariates) -> None:
    rebuilt = _codec.decode(_codec.encode(value), Covariates)
    assert rebuilt == value
    assert Covariates.from_json(value.to_json()) == value
    assert _codec.spec_hash(rebuilt) == _codec.spec_hash(value)


def test_analyses_that_would_collide_are_refused_at_construction() -> None:
    # Found by the milestone 2 review: these used to fail only at extraction, after the
    # queries, and for Events only on databases where a concept is in two domains.
    with pytest.raises(SpecError, match="use cohort 7 with the same window"):
        Covariates(
            [
                CohortPresence(cohorts=[Cohort(7)], name="a"),
                CohortPresence(cohorts=[Cohort(7), Cohort(8)], name="b"),
            ]
        )
    with pytest.raises(SpecError, match="Two Events analyses have the same window"):
        Covariates([Events(domains=["measurement"]), Events(domains=["observation"])])
    # Different windows are different covariates.
    Covariates(
        [
            CohortPresence(cohorts=[Cohort(7)]),
            CohortPresence(cohorts=[Cohort(7)], window=Window(-30, -1)),
            Events(domains=["measurement"]),
            Events(domains=["observation"], window=Window(-30, -1)),
        ]
    )


def test_default_covariates_need_room_for_the_thirty_day_window() -> None:
    with pytest.raises(SpecError, match="before day -30"):
        Covariates.plp(end_day=-31)
    Covariates.plp(end_day=-30)
    rich_shifted = Covariates.default(end_day=-30)
    assert all(
        a.window.start is None or a.window.start <= -30
        for a in rich_shifted.analyses
        if isinstance(a, Concepts)
    )
