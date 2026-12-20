"""diagnose: each check on hand-built data, the Eunomia problem of journey 1, invariants."""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import prognos as pg
from prognos._data import Attrition, AttritionStep, PredictionData
from prognos._diagnostics import Check, Diagnostics, diagnose
from prognos._errors import DataError, SpecError
from prognos._split import Partition
from prognos.covariates import Concepts, Covariates, Window

PROBLEM = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))


def population(
    outcome: Sequence[bool],
    *,
    complete: Sequence[bool] | None = None,
    prior: Sequence[int | None] | None = None,
    days_at_risk: Sequence[int] | None = None,
) -> pa.Table:
    n = len(outcome)
    at_risk = list(days_at_risk) if days_at_risk is not None else [100] * n
    return pa.table(
        {
            "row_id": pa.array(range(n), pa.int32()),
            "person_id": pa.array(range(1, n + 1), pa.int64()),
            "index_date": pa.array([0] * n, pa.int32()).cast(pa.date32()),
            "outcome": pa.array(list(outcome), pa.bool_()),
            "days_to_outcome": pa.array(
                [d if o else None for o, d in zip(outcome, at_risk, strict=True)], pa.int32()
            ),
            "days_at_risk": pa.array(at_risk, pa.int32()),
            "follow_up_complete": pa.array(
                list(complete) if complete is not None else [True] * n, pa.bool_()
            ),
            "days_of_prior_observation": pa.array(
                list(prior) if prior is not None else [400] * n, pa.int32()
            ),
            "age": pa.array([50] * n, pa.int16()),
            "sex": pa.array(["female"] * n),
        }
    )


def reference(n_covariates: int, window_start: int | None = -365) -> pa.Table:
    return pa.table(
        {
            "covariate_id": pa.array(range(1, n_covariates + 1), pa.int64()),
            "name": [f"covariate {i}" for i in range(n_covariates)],
            "analysis": ["Concepts"] * n_covariates,
            "concept_id": pa.array(range(n_covariates), pa.int64()),
            "window_start": pa.array([window_start] * n_covariates, pa.int32()),
            "window_end": pa.array([-1] * n_covariates, pa.int32()),
            "is_binary": [True] * n_covariates,
            "missing_means_zero": [True] * n_covariates,
        }
    )


def long(pairs: Sequence[tuple[int, int]]) -> pa.Table:
    return pa.table(
        {
            "row_id": pa.array([r for r, _ in pairs], pa.int32()),
            "covariate_id": pa.array([c for _, c in pairs], pa.int64()),
            "value": pa.array([1.0] * len(pairs), pa.float32()),
        }
    )


def data_of(
    outcome: Sequence[bool],
    *,
    n_covariates: int = 1,
    pairs: Sequence[tuple[int, int]] = (),
    window_start: int | None = -365,
    problem: pg.Problem = PROBLEM,
    **columns: Sequence[object] | None,
) -> PredictionData:
    return PredictionData.from_arrow(
        problem,
        population=population(outcome, **columns),  # type: ignore[arg-type]
        covariates=long(pairs),
        covariate_reference=reference(n_covariates, window_start),
    )


def with_attrition(data: PredictionData, steps: Sequence[AttritionStep]) -> PredictionData:
    return PredictionData._create(
        problem=data.problem,
        covariates=data.covariates,
        population=data.population,
        attrition=Attrition._create(steps),
        covariate_data=data.covariate_data,
        source=data.source,
        provenance=data.provenance,
    )


def step(name: str, entries: int, removed: int | None = 0) -> AttritionStep:
    return AttritionStep(
        step=name,
        description=name,
        entries=entries,
        persons=entries,
        outcomes=0,
        removed_entries=removed,
        removed_persons=removed,
    )


def check(diagnostics: Diagnostics, check_id: str) -> Check:
    found = [c for c in diagnostics.checks if c.id == check_id]
    assert len(found) == 1, [c.id for c in diagnostics.checks]
    return found[0]


def outcomes(n: int, events: int) -> list[bool]:
    return [i < events for i in range(n)]


def partition(n: int, test: Sequence[int]) -> Partition:
    test_rows = set(test)
    parts = ["test" if i in test_rows else f"fold_{i % 3}" for i in range(n)]
    return Partition.from_arrow(
        pa.table(
            {
                "row_id": pa.array(range(n), pa.int64()),
                "person_id": pa.array(range(1, n + 1), pa.int64()),
                "part": parts,
            }
        )
    )


# --- Sample size --------------------------------------------------------------------------


def riley_size(n: int, events: int, p: int) -> float:
    """Riley et al. 2020 criteria (i) and (ii), written out independently of prognos."""
    phi = events / n
    max_r2 = 1 - math.exp(2 * (phi * math.log(phi) + (1 - phi) * math.log(1 - phi)))
    r2 = 0.15 * max_r2
    s2 = r2 / (r2 + 0.05 * max_r2)
    return max(p / ((s - 1) * math.log(1 - r2 / s)) for s in (0.9, s2))


def test_riley_size_matches_the_published_example_scale() -> None:
    # Risk 0.2: a conservative R2 gives about 90 entries (18 outcomes) per covariate.
    assert riley_size(1000, 200, 1) == pytest.approx(89.8, abs=0.5)


@pytest.mark.parametrize(
    ("n", "events", "p", "status"),
    [
        (2000, 400, 10, "pass"),  # 2000 >= about 900 needed
        (750, 150, 10, "warn"),  # 15 per covariate, but Riley needs about 900 entries
        (1000, 50, 10, "warn"),  # 5 per covariate: named low, but this check never fails
    ],
)
def test_events_per_parameter_pass_warn_and_fail(n: int, events: int, p: int, status: str) -> None:
    result = check(
        diagnose(data_of(outcomes(n, events), n_covariates=p)), "sample_size.events_per_parameter"
    )
    assert result.status == status
    assert result.value == pytest.approx(events / p)
    assert (n >= riley_size(n, events, p)) == (status == "pass")
    assert "Riley" in result.message


def test_events_per_parameter_counts_training_outcomes_and_covariates_left_after_rare_removal() -> (
    None
):
    n = 4000
    test = list(range(3000, 4000))
    flags = [i < 100 or 3000 <= i < 3050 for i in range(n)]  # 100 training outcomes, 50 test
    pairs = [(r, 1) for r in range(3000)]  # common in training
    pairs += [(r, 2) for r in range(3000, 4000)]  # only in the test set
    pairs += [(0, 3), (1, 3)]  # two of 3000 training rows: below 0.001 * 3000, so rare
    pairs += [(0, 4), (1, 4), (2, 4)]  # three rows: kept
    data = data_of(flags, n_covariates=4, pairs=pairs)
    without = check(diagnose(data), "sample_size.events_per_parameter")
    assert without.value == pytest.approx(150 / 4)
    with_partition = check(diagnose(data, partition(n, test)), "sample_size.events_per_parameter")
    assert with_partition.value == pytest.approx(100 / 2)
    assert "training set" in with_partition.message


def test_events_per_parameter_counts_what_the_given_preprocessing_leaves() -> None:
    # Found by the milestone 2 review: diagnose assumed the default RemoveRareCovariates
    # threshold whatever preprocessing develop was given.
    from prognos.preprocessing import RemoveRareCovariates

    n = 4000
    test = list(range(3000, 4000))
    flags = [i < 100 or 3000 <= i < 3050 for i in range(n)]
    pairs = [(r, 1) for r in range(3000)]  # in every training row
    pairs += [(r, 2) for r in range(0, 3000, 2)]  # in half of them
    pairs += [(0, 3), (1, 3)]  # rare at the default threshold
    data = data_of(flags, n_covariates=3, pairs=pairs)
    parts = partition(n, test)

    def epp(steps: Sequence[pg.preprocessing.PreprocessingStep] | None) -> Check:
        return check(diagnose(data, parts, preprocessing=steps), "sample_size.events_per_parameter")

    assert epp(None).value == pytest.approx(100 / 2)
    assert epp([]).value == pytest.approx(100 / 3)
    strict = epp([RemoveRareCovariates(min_fraction=0.6)])
    assert strict.value == pytest.approx(100 / 1)
    assert "left by the preprocessing fitted in the training set" in strict.message
    assert epp([RemoveRareCovariates(min_fraction=0.4)]).value == pytest.approx(100 / 2)
    # Without a partition the preprocessing is fitted on the whole population.
    whole = check(
        diagnose(data, preprocessing=[RemoveRareCovariates(min_fraction=0.6)]),
        "sample_size.events_per_parameter",
    )
    assert whole.value == pytest.approx(150 / 1)  # covariate 1 is in 75% of all rows


def test_events_per_parameter_without_covariates_warns() -> None:
    result = check(
        diagnose(data_of(outcomes(100, 20), n_covariates=0)), "sample_size.events_per_parameter"
    )
    assert (result.status, result.value) == ("warn", None)


def test_events_per_parameter_without_outcomes_warns() -> None:
    result = check(diagnose(data_of(outcomes(100, 0))), "sample_size.events_per_parameter")
    assert result.status == "warn"


def test_events_per_parameter_hides_a_small_number_of_outcomes() -> None:
    result = check(
        diagnose(data_of(outcomes(500, 3), n_covariates=7)), "sample_size.events_per_parameter"
    )
    assert result.status == "warn"
    assert result.value is None
    assert "Fewer than 5" in result.message
    assert not re.search(r"(?<![\d.])3(?![\d.])", result.message)


@pytest.mark.parametrize(
    ("n", "events", "status"), [(1000, 200, "pass"), (100, 50, "warn"), (40, 8, "warn")]
)
def test_overall_risk_needs_a_margin_of_at_most_five_points(
    n: int, events: int, status: str
) -> None:
    result = check(diagnose(data_of(outcomes(n, events))), "sample_size.overall_risk")
    phi = events / n
    assert result.value == pytest.approx(1.959964 * math.sqrt(phi * (1 - phi) / n))
    assert result.status == status
    assert str(math.ceil((1.959964 / 0.05) ** 2 * phi * (1 - phi))) in result.message


def test_overall_risk_never_fails_and_says_so_for_rare_outcomes() -> None:
    result = check(diagnose(data_of(outcomes(2000, 20))), "sample_size.overall_risk")
    assert result.status == "pass"
    assert "rare" in result.message


@pytest.mark.parametrize(("events", "status"), [(250, "pass"), (150, "warn"), (50, "fail")])
def test_test_outcomes_need_at_least_one_hundred(events: int, status: str) -> None:
    n = 2000
    test = list(range(1000, 2000))
    flags = [1000 <= i < 1000 + events or i < 300 for i in range(n)]
    result = check(diagnose(data_of(flags), partition(n, test)), "sample_size.test_outcomes")
    assert (result.status, result.value) == (status, float(events))


def test_test_outcomes_are_left_out_without_a_test_set_and_hide_small_counts() -> None:
    n = 400
    assert "sample_size.test_outcomes" not in {
        c.id for c in diagnose(data_of(outcomes(n, 50))).checks
    }
    flags = [i < 50 or i in (300, 301) for i in range(n)]
    result = check(
        diagnose(data_of(flags), partition(n, range(300, 400))), "sample_size.test_outcomes"
    )
    assert (result.status, result.value) == ("fail", None)
    assert "fewer than 5" in result.message


# --- Follow-up --------------------------------------------------------------------------


@pytest.mark.parametrize(("incomplete", "status"), [(0, "pass"), (30, "pass"), (100, "warn")])
def test_incomplete_follow_up_warns_above_five_percent(incomplete: int, status: str) -> None:
    n = 1000
    data = data_of(outcomes(n, 100), complete=[i >= incomplete for i in range(n)])
    result = check(diagnose(data), "follow_up.incomplete_share")
    assert result.status == status
    assert result.value == pytest.approx(incomplete / n)
    if status == "warn":
        assert "'keep'" in result.message and "CoxRegression" in result.message


def test_incomplete_follow_up_counts_entries_the_drop_rules_removed() -> None:
    problem = dataclasses.replace(PROBLEM, incomplete_follow_up="drop")
    data = data_of(outcomes(900, 100), problem=problem)
    data = with_attrition(
        data, [step("time_at_risk", 1000), step("incomplete_follow_up", 900, removed=100)]
    )
    result = check(diagnose(data), "follow_up.incomplete_share")
    assert (result.status, result.value) == ("warn", pytest.approx(0.1))
    assert "'drop'" in result.message
    problem = dataclasses.replace(PROBLEM, incomplete_follow_up="drop_non_outcomes")
    data = data_of(outcomes(960, 100), problem=problem, complete=[i >= 20 for i in range(960)])
    data = with_attrition(
        data, [step("time_at_risk", 1000), step("incomplete_follow_up", 960, removed=40)]
    )
    result = check(diagnose(data), "follow_up.incomplete_share")
    assert (result.status, result.value) == ("warn", pytest.approx(0.06))
    assert "over-estimates" in result.message


def test_incomplete_follow_up_hides_a_small_share() -> None:
    data = data_of(outcomes(200, 20), complete=[i >= 2 for i in range(200)])
    result = check(diagnose(data), "follow_up.incomplete_share")
    assert (result.status, result.value) == ("pass", None)
    assert "Fewer than 5" in result.message


# --- Observed history ---------------------------------------------------------------------


@pytest.mark.parametrize(("short", "status"), [(0, "pass"), (40, "pass"), (200, "warn")])
def test_observed_history_warns_when_windows_reach_before_it(short: int, status: str) -> None:
    n = 1000
    prior = [100 if i < short else 365 for i in range(n)]
    result = check(diagnose(data_of(outcomes(n, 100), prior=prior)), "covariates.observed_history")
    assert (result.status, result.value) == (status, pytest.approx(short / n))
    assert "365 days" in result.message
    if status == "warn":
        assert "min_prior_observation" in result.message


def test_observed_history_uses_the_longest_bounded_window_of_the_specification_too() -> None:
    data = data_of(outcomes(100, 20), prior=[400] * 100, window_start=None)
    assert check(diagnose(data), "covariates.observed_history").status == "pass"
    covariates = Covariates([Concepts(domain="condition", window=Window(-730, -1))])
    data = PredictionData._create(
        problem=data.problem,
        covariates=covariates,
        population=data.population,
        attrition=data.attrition,
        covariate_data=data.covariate_data,
        source=None,
        provenance=data.provenance,
    )
    result = check(diagnose(data), "covariates.observed_history")
    assert (result.status, result.value) == ("warn", 1.0)
    assert "730 days" in result.message


def test_observed_history_without_the_column_warns_that_it_cannot_tell() -> None:
    result = check(
        diagnose(data_of(outcomes(100, 20), prior=[None] * 100)), "covariates.observed_history"
    )
    assert (result.status, result.value) == ("warn", None)


# --- Outcome timing -------------------------------------------------------------------------


@pytest.mark.parametrize(("first", "status"), [(0, "pass"), (5, "pass"), (30, "warn")])
def test_outcome_on_the_first_day_at_risk(first: int, status: str) -> None:
    n = 1000
    days = [1 if i < first else 50 for i in range(n)]
    result = check(
        diagnose(data_of(outcomes(n, 200), days_at_risk=days)), "population.outcome_on_first_day"
    )
    assert (result.status, result.value) == (status, pytest.approx(first / 200))


def test_outcome_on_the_first_day_allows_for_a_short_time_at_risk() -> None:
    problem = dataclasses.replace(PROBLEM, time_at_risk=pg.TimeAtRisk(1, 10))
    days = [1 if i < 30 else 5 for i in range(1000)]  # 15% of outcomes; even spread is 10%
    data = data_of(outcomes(1000, 200), days_at_risk=days, problem=problem)
    assert check(diagnose(data), "population.outcome_on_first_day").status == "pass"


def test_outcome_before_risk_is_left_out_when_the_attrition_does_not_count_it() -> None:
    ids = {c.id for c in diagnose(data_of(outcomes(100, 20))).checks}
    assert "population.outcome_before_risk" not in ids


@pytest.mark.parametrize(
    ("removed", "status", "value"),
    [(0, "pass", 0.0), (5, "pass", 5.0), (30, "warn", 30.0), (2, "pass", None)],
)
def test_outcome_before_risk_from_the_attrition(
    removed: int, status: str, value: float | None
) -> None:
    data = with_attrition(
        data_of(outcomes(1000, 200)),
        [step("prior_outcome", 1100), step("outcome_before_risk", 1000, removed=removed)],
    )
    result = check(diagnose(data), "population.outcome_before_risk")
    assert (result.status, result.value) == (status, value)
    if removed == 2:
        assert "fewer than 5" in result.message


# --- The artifact -------------------------------------------------------------------------


def test_diagnostics_is_an_immutable_artifact_with_text_html_and_arrow() -> None:
    data = data_of(outcomes(1000, 50), n_covariates=10, complete=[i >= 100 for i in range(1000)])
    diagnostics = diagnose(data)
    assert diagnostics.ok  # too few outcomes per covariate warns; it does not fail
    text = str(diagnostics)
    statuses = [
        line.split("]")[0].strip(" [") for line in text.splitlines() if line.startswith("  [")
    ]
    assert statuses == sorted(statuses, key=["fail", "warn", "pass"].index)
    assert statuses[0] == "warn"
    table = diagnostics.to_arrow()
    assert table.column_names == ["id", "status", "message", "value"]
    assert table.schema.field("value").type == pa.float64()
    assert table.column("id").to_pylist() == [c.id for c in diagnostics.checks]
    assert "<table>" in diagnostics._repr_html_()
    assert diagnose(data) == diagnostics
    with pytest.raises(AttributeError):
        diagnostics._checks = ()  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        diagnostics.checks[0].status = "pass"  # type: ignore[misc]


def test_html_is_escaped() -> None:
    diagnostics = Diagnostics._create([Check(id="x", status="warn", message="<b>a & b</b>")])
    assert "<b>" not in diagnostics._repr_html_()
    assert diagnostics.ok
    assert repr(diagnostics) == "Diagnostics(checks=1, ok=True)"


def test_diagnose_checks_its_arguments() -> None:
    with pytest.raises(SpecError, match="diagnose got the wrong kind of value for data"):
        diagnose("data")  # type: ignore[arg-type]
    data = data_of(outcomes(10, 5))
    with pytest.raises(SpecError, match="partition"):
        diagnose(data, "partition")  # type: ignore[arg-type]
    with pytest.raises(DataError, match="not in the population"):
        diagnose(data, partition(20, range(15, 20)))


# --- Eunomia --------------------------------------------------------------------------------


def test_the_eunomia_problem_of_journey_one(cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    data = pg.extract(PROBLEM, cdm, covariates=pg.Covariates.plp(), cache=tmp_path)
    diagnostics = pg.diagnose(data)
    ids = [c.id for c in diagnostics.checks]
    assert ids == [
        "sample_size.events_per_parameter",
        "sample_size.overall_risk",
        "follow_up.incomplete_share",
        "covariates.observed_history",
        "population.outcome_on_first_day",
        "population.outcome_before_risk",
    ]
    complete = data.population.column("follow_up_complete").to_pylist()
    follow_up = check(diagnostics, "follow_up.incomplete_share")
    assert follow_up.value == pytest.approx(complete.count(False) / len(complete))
    # A year of prior observation is required and the longest default window is a year.
    assert check(diagnostics, "covariates.observed_history").value == 0.0
    # Thousands of candidate covariates for a few hundred outcomes.
    assert check(diagnostics, "sample_size.events_per_parameter").status == "warn"
    assert diagnostics.ok

    trained = pg.diagnose(data, pg.split(data))
    epp = check(trained, "sample_size.events_per_parameter")
    assert epp.value is not None
    assert "sample_size.test_outcomes" in {c.id for c in trained.checks}
    whole = check(diagnostics, "sample_size.events_per_parameter").value
    assert whole is not None and epp.value > whole  # fewer covariates are left than outcomes


# --- Invariants -----------------------------------------------------------------------------

_INTEGER = re.compile(r"(?<![\d.])\d+(?![\d.])")


@st.composite
def prediction_data(draw: st.DrawFn) -> tuple[PredictionData, Partition | None]:
    n = draw(st.integers(1, 80))
    flags = draw(st.lists(st.booleans(), min_size=n, max_size=n))
    complete = draw(st.lists(st.booleans(), min_size=n, max_size=n))
    prior = draw(st.lists(st.one_of(st.none(), st.integers(0, 800)), min_size=n, max_size=n))
    days = draw(st.lists(st.integers(1, 365), min_size=n, max_size=n))
    p = draw(st.sampled_from([0, 5, 6, 9, 12]))
    window = draw(st.sampled_from([None, -30, -365]))
    pairs = draw(st.lists(st.tuples(st.integers(0, n - 1), st.integers(1, max(p, 1))), max_size=60))
    pairs = [(r, c) for r, c in set(pairs) if p > 0]
    rule = draw(st.sampled_from(["keep", "drop", "drop_non_outcomes"]))
    problem = dataclasses.replace(PROBLEM, incomplete_follow_up=rule)
    data = PredictionData.from_arrow(
        problem,
        population=population(flags, complete=complete, prior=prior, days_at_risk=days),
        covariates=long(sorted(pairs)),
        covariate_reference=reference(p, window),
    )
    if draw(st.booleans()):
        removed = draw(st.integers(0, 12))
        data = with_attrition(
            data, [step("prior_outcome", n + removed), step("outcome_before_risk", n, removed)]
        )
    chosen = None
    if draw(st.booleans()):
        parts = draw(
            st.lists(
                st.sampled_from(["test", "fold_0", "fold_1", "unused"]), min_size=n, max_size=n
            )
        )
        parts[0] = "fold_0"
        if n > 1:
            parts[1] = "fold_1"
        chosen = Partition.from_arrow(
            pa.table(
                {
                    "row_id": pa.array(range(n), pa.int64()),
                    "person_id": pa.array(range(n), pa.int64()),
                    "part": parts,
                }
            )
        )
    return data, chosen


def _small(count: int) -> bool:
    return 0 < count < 5


@given(prediction_data())
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_diagnose_never_raises_and_never_shows_a_small_count(
    drawn: tuple[PredictionData, Partition | None],
) -> None:
    data, chosen = drawn
    diagnostics = diagnose(data, chosen)
    assert isinstance(diagnostics.ok, bool)
    str(diagnostics)
    diagnostics._repr_html_()
    assert diagnostics.to_arrow().num_rows == len(diagnostics.checks)

    pop = data.population
    flags = np.array(pop.column("outcome").to_pylist(), dtype=bool)
    complete = np.array(pop.column("follow_up_complete").to_pylist(), dtype=bool)
    days = np.array(pop.column("days_at_risk").to_pylist())
    prior = pop.column("days_of_prior_observation").to_pylist()
    train = flags if chosen is None else flags[np.asarray(chosen.train)]
    lookbacks = [-s for s in data.covariate_data.reference.column("window_start").to_pylist() if s]
    pairs: dict[str, tuple[int, int]] = {
        "sample_size.events_per_parameter": (int(train.sum()), int(train.size)),
        "sample_size.overall_risk": (int(train.sum()), int(train.size)),
        "follow_up.incomplete_share": (int((~complete).sum()), int(complete.size)),
        "population.outcome_on_first_day": (int((flags & (days == 1)).sum()), int(flags.sum())),
    }
    if lookbacks:
        known = [v for v in prior if v is not None]
        pairs["covariates.observed_history"] = (
            sum(v < max(lookbacks) for v in known),
            len(known),
        )
    if chosen is not None:
        test = flags[np.asarray(chosen.test)]
        pairs["sample_size.test_outcomes"] = (int(test.sum()), int(test.sum()))
    for step_ in data.attrition.steps:
        if step_.step == "outcome_before_risk" and step_.removed_entries is not None:
            pairs["population.outcome_before_risk"] = (step_.removed_entries,) * 2
    for c in diagnostics.checks:
        # No integer from 1 to 4 appears in a message (decimals and items like 4.1 aside).
        # The number of candidate covariates is not a count of people and may be small.
        text = re.sub(r"\d+ candidate covariates", "candidate covariates", c.message)
        tokens = {int(t) for t in _INTEGER.findall(text)}
        assert not tokens & {1, 2, 3, 4}, (c.id, c.message)
        if c.value is not None:
            part, total = pairs[c.id]
            assert not _small(part) and not _small(total - part), (c.id, c.value, part, total)


def test_a_training_count_does_not_reveal_a_small_count_outside_the_training_set() -> None:
    # Found by the milestone 2 review: 7 outcomes in training next to 10 in the population
    # gave away the 3 in the test set.
    data = data_of(outcomes(60, 10), n_covariates=3)
    rows = list(range(60))
    test_rows = rows[7:10] + rows[40:60]  # 3 of the 10 outcomes are in the test set
    diagnostics = diagnose(data, partition(60, test_rows))
    shown = " ".join(c.message for c in diagnostics.checks if c.id.startswith("sample_size"))
    assert not re.search(r"(?<![\d.])7 entries with the outcome", shown)
    assert check(diagnostics, "sample_size.events_per_parameter").value is None
    assert check(diagnostics, "sample_size.overall_risk").value is None


def test_outcome_before_risk_says_when_prior_outcomes_are_kept() -> None:
    import dataclasses

    kept = dataclasses.replace(PROBLEM, prior_outcome="keep")
    data = with_attrition(
        data_of(outcomes(1000, 100), problem=kept),
        [step("prior_outcome", 1000), step("outcome_before_risk", 1000, removed=0)],
    )
    result = check(diagnose(data), "population.outcome_before_risk")
    assert result.status == "pass" and "prior_outcome='keep'" in result.message


def test_the_outcomes_of_a_validation_are_checked_against_the_same_limits() -> None:
    from prognos._diagnostics import validation_outcomes

    few, some, enough = (validation_outcomes(n) for n in (99, 100, 200))
    assert (few.status, some.status, enough.status) == ("fail", "warn", "pass")
    assert {few.id, some.id, enough.id} == {"sample_size.validation_outcomes"}
    assert "99 entries with the outcome" in few.message and "method='intercept'" in few.message
    assert few.value == 99.0
    # A count from 1 to 4 is not written, in the message or as the value.
    tiny = validation_outcomes(3)
    assert tiny.status == "fail" and tiny.value is None and " 3 " not in tiny.message


def test_incomplete_follow_up_passes_for_survival_keep_and_warns_otherwise() -> None:
    from prognos._diagnostics import diagnose_for_outcome

    n = 1000
    keep_data = data_of(outcomes(n, 100), complete=[i >= 200 for i in range(n)])
    assert check(diagnose(keep_data), "follow_up.incomplete_share").status == "warn"
    surv = check(
        diagnose_for_outcome(keep_data, outcome_type="survival"), "follow_up.incomplete_share"
    )
    assert surv.status == "pass"
    assert surv.value == pytest.approx(0.2)
    assert "censored" in surv.message

    drop_problem = dataclasses.replace(PROBLEM, incomplete_follow_up="drop")
    drop_data = data_of(
        outcomes(n, 100), problem=drop_problem, complete=[i >= 200 for i in range(n)]
    )
    surv_drop = check(
        diagnose_for_outcome(drop_data, outcome_type="survival"), "follow_up.incomplete_share"
    )
    assert surv_drop.status == "warn"


def test_diagnose_candidate_covariates_avoids_to_arrow_and_matches_across_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CSR, Arrow, and disk-backed Parquet agree and avoid materializing long Arrow."""
    from scipy.sparse import csr_matrix

    n = 4000
    test = list(range(3000, 4000))
    flags = [i < 100 or 3000 <= i < 3050 for i in range(n)]
    # Covariate 1 (missing_means_zero=True): non-zero in 3000 training rows -> kept.
    # Covariate 2 (missing_means_zero=True): non-zero only in test rows -> dropped.
    # Covariate 3 (missing_means_zero=True): non-zero in 2 training rows (< 0.001*3000) -> dropped.
    # Covariate 4 (missing_means_zero=False): stored 0.0 in 10 training rows -> kept!
    rows_l = list(range(3000)) + list(range(3000, 4000)) + [0, 1] + list(range(10))
    cols_l = [0] * 3000 + [1] * 1000 + [2, 2] + [3] * 10
    vals_l = [1.0] * 3000 + [1.0] * 1000 + [1.0, 1.0] + [0.0] * 10
    mat = csr_matrix((np.array(vals_l, dtype=np.float32), (rows_l, cols_l)), shape=(n, 4))

    csr_data = PredictionData.from_csr(
        mat,
        outcome=np.array(flags, dtype=np.bool_),
        person_ids=np.arange(1, n + 1, dtype=np.int64),
        days_at_risk=np.full(n, 100, dtype=np.int64),
        covariate_ids=np.array([1, 2, 3, 4], dtype=np.int64),
        is_binary=np.array([True, True, True, False], dtype=np.bool_),
        missing_means_zero=np.array([True, True, True, False], dtype=np.bool_),
    )
    parts = partition(n, test)

    # Disk-backed Parquet round-trip via save/load
    saved_dir = csr_data.save(tmp_path / "saved_data")
    disk_data = PredictionData.load(saved_dir)

    # In-memory Arrow table with duplicate binary pairs to confirm deduplication
    arrow_ref = csr_data.covariate_data.reference
    arrow_covs = pa.table(
        {
            "row_id": pa.array([*rows_l, 0], pa.int32()),
            "covariate_id": pa.array([*(c + 1 for c in cols_l), 1], pa.int64()),
            "value": pa.array([*vals_l, 1.0], pa.float32()),
        }
    )
    arrow_data = PredictionData.from_arrow(
        PROBLEM,
        population=population(flags),
        covariates=arrow_covs,
        covariate_reference=arrow_ref,
    )

    def _forbid_to_arrow(self: object) -> None:
        raise AssertionError("diagnose() must not materialize CovariateData.to_arrow()")

    monkeypatch.setattr(pg.CovariateData, "to_arrow", _forbid_to_arrow)

    for label, ds in (("csr", csr_data), ("disk", disk_data), ("arrow", arrow_data)):
        epp = check(diagnose(ds, parts), "sample_size.events_per_parameter")
        # 100 training outcomes / 2 kept covariates (1 and 4) = 50.0
        assert epp.value == pytest.approx(100 / 2), label
