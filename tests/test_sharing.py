"""What a saved model may reveal: no small count, read directly or rebuilt by subtraction."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import prognos as pg
from prognos._errors import DataError
from prognos._export import (
    demographic_variable,
    model_outcomes_withheld,
    suppress,
    suppress_attrition,
    suppress_covariate_summary,
    suppress_levels,
)

LEVELS = ("entries", "persons", "outcomes")


def _attrition(entries: list[int], outcomes: list[int]) -> pa.Table:
    rows = []
    for i, (n, o) in enumerate(zip(entries, outcomes, strict=True)):
        removed = 0 if i == 0 else entries[i - 1] - n
        rows.append(
            {
                "step": f"step_{i}",
                "description": "",
                "entries": n,
                "persons": n,
                "outcomes": o,
                "removed_entries": removed,
                "removed_persons": removed,
            }
        )
    return pa.Table.from_pylist(rows)


def test_a_small_removal_cannot_be_rebuilt_from_its_neighbours() -> None:
    # 3 entries are removed first, then 7. The count before the small removal is hidden,
    # so 3 cannot be found as 100 - 97; the removal of 7 may be shown.
    out = suppress_attrition(_attrition([100, 97, 90], [30, 30, 30]), min_cell_count=5).to_pylist()
    assert [row["entries"] for row in out] == [None, 97, 90]
    assert [row["removed_entries"] for row in out] == [None, None, 7]


def test_the_only_removal_being_small_hides_the_count_before_it() -> None:
    out = suppress_attrition(_attrition([1844, 1800, 1800], [355, 355, 355]), min_cell_count=50)
    rows = out.to_pylist()
    assert [row["entries"] for row in rows] == [None, 1800, 1800]
    assert [row["removed_entries"] for row in rows] == [None, None, 0]


def test_a_small_final_outcome_count_blanks_every_outcome_count() -> None:
    out = suppress_attrition(_attrition([500, 400], [3, 3]), min_cell_count=5).to_pylist()
    assert [row["outcomes"] for row in out] == [None, None]
    assert [row["entries"] for row in out] == [500, 400]


@settings(max_examples=200, deadline=None)
@given(
    drops=st.lists(st.integers(0, 12), min_size=1, max_size=7),
    outcome_drops=st.lists(st.integers(0, 3), min_size=7, max_size=7),
    final=st.integers(0, 60),
    final_outcomes=st.integers(0, 20),
    minimum=st.integers(2, 10),
)
def test_no_difference_of_shown_attrition_counts_is_small(
    drops: list[int], outcome_drops: list[int], final: int, final_outcomes: int, minimum: int
) -> None:
    entries, outcomes = [final], [min(final, final_outcomes)]
    for drop, outcome_drop in zip(reversed(drops), outcome_drops, strict=False):
        outcomes.insert(0, outcomes[0] + min(drop, outcome_drop))
        entries.insert(0, entries[0] + drop)
    rows = suppress_attrition(_attrition(entries, outcomes), min_cell_count=minimum).to_pylist()

    def small(value: int) -> bool:
        return 0 < abs(value) < minimum

    for row in rows:
        for name in ("removed_entries", "removed_persons"):
            assert row[name] is None or not small(row[name])
    for name in LEVELS:
        shown = [row[name] for row in rows if row[name] is not None]
        for a, b in itertools.combinations(shown, 2):
            assert not small(a - b)
    assert rows[-1]["entries"] == final


def _attrition_with_persons(
    entries: list[int], persons: list[int], outcomes: list[int]
) -> pa.Table:
    rows = []
    for i, (n, p, o) in enumerate(zip(entries, persons, outcomes, strict=True)):
        rows.append(
            {
                "step": f"step_{i}",
                "description": "",
                "entries": n,
                "persons": p,
                "outcomes": o,
                "removed_entries": 0 if i == 0 else entries[i - 1] - n,
                "removed_persons": 0 if i == 0 else persons[i - 1] - p,
            }
        )
    return pa.Table.from_pylist(rows)


def test_a_small_drop_of_entries_without_the_outcome_hides_the_row() -> None:
    # 10 entries and 7 outcomes go: each is allowed, but 3 entries without the outcome
    # went too, which 100 - 30 and 90 - 23 would show.
    table = _attrition_with_persons([100, 90], [100, 90], [30, 23])
    rows = suppress_attrition(table, min_cell_count=5).to_pylist()
    assert [row["entries"] for row in rows] == [None, 90]
    assert [row["outcomes"] for row in rows] == [None, 23]


def test_few_entries_beyond_each_persons_first_hide_the_counts_of_people() -> None:
    # 3 people have a second entry: entries minus persons would show it.
    table = _attrition_with_persons([200, 103], [197, 100], [20, 20])
    rows = suppress_attrition(table, min_cell_count=5).to_pylist()
    assert [row["persons"] for row in rows] == [None, None]
    assert [row["removed_persons"] for row in rows] == [None, None]
    assert rows[-1]["entries"] == 103


def test_suppressing_attrition_refuses_a_negative_minimum() -> None:
    with pytest.raises(pg.SpecError, match="negative"):
        suppress_attrition(_attrition([10], [5]), min_cell_count=-1)


@settings(max_examples=300, deadline=None)
@given(
    steps=st.lists(
        st.tuples(st.integers(0, 12), st.integers(0, 12), st.integers(0, 6)),
        min_size=1,
        max_size=7,
    ),
    # The final population is always shown (it is the size of the development data),
    # so it is drawn at least as large as the largest minimum.
    final=st.tuples(st.integers(10, 60), st.integers(0, 30), st.integers(0, 20)),
    minimum=st.integers(2, 10),
    withhold=st.booleans(),
)
def test_no_count_or_complement_of_shown_attrition_rows_can_be_rebuilt(
    steps: list[tuple[int, int, int]], final: tuple[int, int, int], minimum: int, withhold: bool
) -> None:
    # Built backwards from the final row: each step removes people, extra entries of
    # people who stay, and some entries with the outcome among those removed.
    persons, extra, outcomes = final[0], min(final[1], final[0] * 3), min(final[2], final[0])
    rows = [(persons + extra, persons, outcomes)]
    for removed_persons, removed_extra, removed_outcomes in steps:
        entries, persons, outcomes = rows[0]
        removed_entries = removed_persons + removed_extra
        rows.insert(
            0,
            (
                entries + removed_entries,
                persons + removed_persons,
                outcomes + min(removed_outcomes, removed_entries),
            ),
        )
    table = _attrition_with_persons(*(list(column) for column in zip(*rows, strict=True)))
    out = suppress_attrition(table, min_cell_count=minimum, withhold_outcomes=withhold).to_pylist()
    if withhold:
        assert all(r["outcomes"] is None for r in out)

    def ok(value: int | None) -> bool:
        return value is None or value == 0 or abs(value) >= minimum

    derived: dict[str, list[int | None]] = {
        "entries": [r["entries"] for r in out],
        "persons": [r["persons"] for r in out],
        "outcomes": [r["outcomes"] for r in out],
        "without": [
            None if r["entries"] is None or r["outcomes"] is None else r["entries"] - r["outcomes"]
            for r in out
        ],
        "beyond": [
            None if r["entries"] is None or r["persons"] is None else r["entries"] - r["persons"]
            for r in out
        ],
    }
    for values in derived.values():
        shown = [v for v in values if v is not None]
        assert all(ok(v) for v in shown)
        assert all(ok(a - b) for a, b in itertools.combinations(shown, 2))
    for row in out:
        assert ok(row["removed_entries"]) and ok(row["removed_persons"])
    # An attrition collected from an export, suppressed again, is the same table: a
    # collected result exports to the same tables (milestone 4).
    again = suppress_attrition(
        suppress_attrition(table, min_cell_count=minimum, withhold_outcomes=withhold),
        min_cell_count=minimum,
    )
    assert again.to_pylist() == out


def test_withheld_outcomes_blank_the_outcome_column_and_keep_the_rest() -> None:
    # ADR 0011, milestone 3 review: outcome counts are all or nothing. A small removal of
    # outcomes no longer hides a row when no outcome count is shown.
    table = _attrition_with_persons([100, 90], [100, 90], [33, 30])
    plain = suppress_attrition(table, min_cell_count=5).to_pylist()
    assert [r["entries"] for r in plain] == [None, 90]
    rows = suppress_attrition(table, min_cell_count=5, withhold_outcomes=True).to_pylist()
    assert [r["outcomes"] for r in rows] == [None, None]
    assert [r["entries"] for r in rows] == [100, 90]
    assert [r["removed_entries"] for r in rows] == [0, 10]


def _summary(rows: list[tuple[str, str, int, int, int]]) -> pa.Table:
    return pa.Table.from_pylist(
        [
            {
                "covariate_id": i,
                "name": name,
                "analysis": analysis,
                "count": count,
                "mean": count / 100,
                "sd": 0.1,
                "count_outcome": with_outcome,
                "mean_outcome": with_outcome / 14,
                "sd_outcome": 0.1,
                "count_no_outcome": without,
                "mean_no_outcome": without / 86,
                "sd_no_outcome": 0.1,
            }
            for i, (name, analysis, count, with_outcome, without) in enumerate(rows)
        ]
    )


def test_the_absence_of_any_covariate_is_protected() -> None:
    # Found by the milestone 3 review: a Charlson row with 13 of the 14 outcomes showed
    # that exactly 1 outcome entry had no score. Every covariate's complements against
    # the shown totals (100 entries, 14 outcomes, 86 without) must be 0 or allowed.
    summary = _summary(
        [
            ("charlson index", "Charlson", 95, 13, 82),
            ("condition a", "Concepts", 98, 14, 84),
            ("condition b", "Concepts", 50, 7, 43),
            ("condition c", "Concepts", 100, 14, 86),
        ]
    )
    out = suppress_covariate_summary(summary, n=100, n_outcomes=14, min_cell_count=5)
    assert out.column("count").to_pylist() == [None, None, 50, 100]
    assert out.column("mean_outcome").to_pylist()[:2] == [None, None]
    # With the outcome counts withheld only the entries without the covariate are
    # checked, and every column by outcome is blanked.
    out = suppress_covariate_summary(
        summary, n=100, n_outcomes=14, min_cell_count=5, withhold_outcomes=True
    )
    assert out.column("count").to_pylist() == [95, None, 50, 100]
    assert out.column("mean").to_pylist()[0] == 0.95
    for name in ("count_outcome", "mean_outcome", "count_no_outcome", "sd_no_outcome"):
        assert out.column(name).null_count == out.num_rows, name


def test_one_blanked_level_takes_the_next_smallest_with_it() -> None:
    table = pa.table(
        {
            "name": ["age group: 0-4", "age group: 5-9", "age group: 10-14", "sex = female"],
            "count": pa.array([3, 500, 497, 600], type=pa.int64()),
            "mean": [0.003, 0.5, 0.497, 0.6],
        }
    )
    primary = suppress(table, counts=["count"], dependents=["mean"], min_cell_count=5)
    assert primary.column("count").to_pylist() == [None, 500, 497, 600]
    out = suppress_levels(
        primary,
        group=["age group", "age group", "age group", "sex"],
        counts=["count"],
        dependents=["mean"],
    )
    assert out.column("count").to_pylist() == [None, 500, None, 600]
    assert out.column("mean").to_pylist() == [None, 0.5, None, 0.6]


def test_levels_that_do_not_cover_the_total_leave_no_small_rest() -> None:
    # 3 people have unknown sex and no level: 600 - 300 - 297 would show them.
    table = pa.table(
        {
            "count": pa.array([300, 297, 40], type=pa.int64()),
            "mean": [0.5, 0.495, 0.07],
        }
    )
    out = suppress_levels(
        table,
        group=["sex", "sex", None],
        counts=["count"],
        dependents=["mean"],
        totals={"count": 600},
        min_cell_count=5,
    )
    # The levels do not cover the total, so the one blanked level takes the other with
    # it: another table (subgroup sizes by sex) may show the 3 of unknown sex
    # (milestone 4 review, sharing finding 2; this test asserted 297 alone before).
    assert out.column("count").to_pylist() == [None, None, 40]
    assert out.column("mean").to_pylist() == [None, None, 0.07]


def test_levels_with_no_or_several_blanked_rows_are_left_alone() -> None:
    table = pa.table({"count": pa.array([None, None, 40, 50], type=pa.int64())})
    out = suppress_levels(table, group=["a", "a", "a", "b"], counts=["count"])
    assert out.equals(table)


@settings(max_examples=300, deadline=None)
@given(
    levels=st.lists(st.integers(0, 40), min_size=1, max_size=6),
    uncovered=st.integers(0, 12),
    minimum=st.integers(2, 10),
)
def test_a_covariate_summary_suppressed_twice_is_the_same(
    levels: list[int], uncovered: int, minimum: int
) -> None:
    # Age groups of a population with `uncovered` entries in no level, then one
    # covariate; with every total known, suppressing what was suppressed changes nothing
    # (a collected result exports to the same tables), and no rest is small.
    n = sum(levels) + uncovered
    rows = [(f"age group: {5 * i}-{5 * i + 4}", "Demographics", c) for i, c in enumerate(levels)]
    rows.append(("covariate a", "Concepts", n // 2))
    summary = pa.table(
        {
            "covariate_id": pa.array(range(len(rows)), pa.int64()),
            "name": [r[0] for r in rows],
            "analysis": [r[1] for r in rows],
            "count": pa.array([r[2] for r in rows], pa.int64()),
            "mean": [r[2] / max(n, 1) for r in rows],
            "sd": [0.1] * len(rows),
            **{
                name: pa.nulls(len(rows), pa.int64() if name.startswith("count") else pa.float64())
                for name in (
                    "count_outcome",
                    "mean_outcome",
                    "sd_outcome",
                    "count_no_outcome",
                    "mean_no_outcome",
                    "sd_no_outcome",
                )
            },
        }
    )
    once = suppress_covariate_summary(
        summary, n=n, n_outcomes=None, min_cell_count=minimum, withhold_outcomes=True
    )
    twice = suppress_covariate_summary(
        once, n=n, n_outcomes=None, min_cell_count=minimum, withhold_outcomes=True
    )
    assert twice.equals(once)
    shown = [c for c in once.column("count").to_pylist()[:-1] if c is not None]
    rest = n - sum(shown)
    assert rest == 0 or rest >= minimum or n < minimum  # a small population: nothing to hide in


pytest.importorskip("cyclops")


@pytest.fixture(scope="module")
def developed(eunomia_development_v005: pg.DevelopmentResult) -> pg.DevelopmentResult:
    return eunomia_development_v005


@pytest.mark.cyclops
def test_a_saved_model_has_no_subgroup_performance(
    developed: pg.DevelopmentResult, tmp_path: Path
) -> None:
    in_memory = developed.model.development.performance
    assert in_memory is not None
    assert any(group is not None for group in in_memory.column("subgroup").to_pylist())
    developed.model.save(tmp_path / "model")
    saved = json.loads((tmp_path / "model" / "development.json").read_text())
    assert saved["performance"]
    assert all(row["subgroup"] is None for row in saved["performance"])


@pytest.mark.cyclops
def test_saved_demographic_counts_cannot_be_rebuilt_from_the_total(
    developed: pg.DevelopmentResult, tmp_path: Path
) -> None:
    developed.model.save(tmp_path / "model", min_cell_count=100)
    loaded = pg.Model.load(tmp_path / "model")
    summary = loaded.development.covariate_summary.to_pylist()
    ages = [row for row in summary if row["name"].startswith("age group")]
    blanked = [row for row in ages if row["count"] is None]
    assert len(blanked) != 1
    assert all(row["count"] is None or row["count"] == 0 or row["count"] >= 100 for row in summary)


@pytest.mark.cyclops
def test_a_damaged_model_directory_gives_a_clear_error(
    developed: pg.DevelopmentResult, tmp_path: Path
) -> None:
    developed.model.save(tmp_path / "model")
    (tmp_path / "model" / "preprocessing.json").unlink()
    with pytest.raises(DataError, match="incomplete or damaged"):
        pg.Model.load(tmp_path / "model")
    with pytest.raises(DataError, match="not a saved model"):
        pg.Model.load(tmp_path / "nothing-here")


@pytest.mark.cyclops
def test_saving_replaces_a_model_and_refuses_other_content(
    developed: pg.DevelopmentResult, tmp_path: Path
) -> None:
    target = tmp_path / "model"
    developed.model.save(target)
    (target / "stale.txt").write_text("left over")
    developed.model.save(target)
    assert not (target / "stale.txt").exists()
    other = tmp_path / "other"
    other.mkdir()
    (other / "notes.txt").write_text("mine")
    with pytest.raises(DataError, match="not a saved model"):
        developed.model.save(other)
    assert (other / "notes.txt").read_text() == "mine"


@pytest.mark.cyclops
@pytest.mark.parametrize("minimum", [5, 100])
def test_the_shared_covariate_summary_is_the_saved_models(
    developed: pg.DevelopmentResult, tmp_path: Path, minimum: int
) -> None:
    # One rule: an export and a report show what a saved model holds.
    developed.model.save(tmp_path / "model", min_cell_count=minimum)
    saved = pg.Model.load(tmp_path / "model").development.covariate_summary
    development = developed.model.development
    shared = suppress_covariate_summary(
        development.covariate_summary,
        n=development.n,
        n_outcomes=development.n_outcomes,
        min_cell_count=minimum,
        withhold_outcomes=model_outcomes_withheld(development, min_cell_count=minimum),
    )
    assert shared.column_names == saved.column_names
    for name in shared.column_names:
        assert shared.column(name).to_pylist() == saved.column(name).to_pylist(), name
    assert any(v is None for v in shared.column("count").to_pylist())


def test_demographic_levels_are_named_by_their_variable() -> None:
    names = {
        ("Demographics", "age group: 40-44"): "age group",
        ("Demographics", "sex = female"): "sex",
        ("Demographics", "race = Asian"): "race",
        ("Demographics", "index year: 2010"): "index year",
        ("Concepts", "sex = female"): None,
        ("Demographics", None): None,
    }
    for (analysis, name), variable in names.items():
        assert demographic_variable(analysis, name) == variable


@pytest.mark.cyclops
def test_a_negative_minimum_is_refused_before_anything_is_written(
    developed: pg.DevelopmentResult, tmp_path: Path
) -> None:
    # Found by the milestone 3 review: the estimator was written first, and the leftover
    # blocked the next save to that path.
    with pytest.raises(pg.SpecError, match="negative"):
        developed.model.save(tmp_path / "model", min_cell_count=-1)
    assert not (tmp_path / "model").exists()
    developed.model.save(tmp_path / "model", min_cell_count=5)


def _with_development(model: pg.Model, **changes: int | None) -> pg.Model:
    import dataclasses

    return model._replace(development=dataclasses.replace(model.development, **changes))


def _saved(model: pg.Model, target: Path, minimum: int) -> dict[str, Any]:
    model.save(target, min_cell_count=minimum)
    document: dict[str, Any] = json.loads((target / "development.json").read_text())
    document["tuning"] = json.loads((target / "model.json").read_text())["tuning"]
    document["loaded"] = pg.Model.load(target)
    return document


@pytest.mark.cyclops
def test_the_test_performance_is_saved_only_when_the_test_counts_allow_it(
    developed: pg.DevelopmentResult, tmp_path: Path
) -> None:
    # Found by the milestone 3 review: the saved performance gave a test set's 2 outcomes
    # back (calibration-in-the-large with the observed / expected ratio).
    model = developed.model
    test = developed.evaluation["test"]
    development = model.development
    assert (development.test_n, development.test_n_outcomes) == (test.n, test.n_outcomes)
    plain = _saved(model, tmp_path / "plain", 5)
    assert plain["performance"] and plain["test_n"] == test.n
    assert plain["loaded"].development.test_n == test.n
    # Unknown test counts: left out above a minimum of 1, kept at 0.
    unknown = _with_development(model, test_n=None, test_n_outcomes=None)
    assert _saved(unknown, tmp_path / "unknown_5", 5)["performance"] is None
    assert _saved(unknown, tmp_path / "unknown_0", 0)["performance"]
    # A test set with 3 outcomes: everything that depends on outcomes goes, since the
    # split gives the training outcomes from the population's and the other way round.
    few = _saved(_with_development(model, test_n_outcomes=3), tmp_path / "few", 5)
    assert few["performance"] is None and few["n_outcomes"] is None
    assert few["test_n"] is None and few["test_n_outcomes"] is None
    assert all(step["outcomes"] is None for step in few["attrition"])
    summary = few["loaded"].development.covariate_summary
    assert summary.column("count_outcome").null_count == summary.num_rows
    assert summary.column("count").null_count < summary.num_rows
    # (Tuning scores, absent here, are checked on a tuned model in test_export.py.)
    # The coefficients stay: a fitted model must still be shareable.
    assert few["loaded"].intercept == model.intercept


@pytest.mark.cyclops
def test_a_printed_model_shows_no_outcome_count_from_1_to_4(
    developed: pg.DevelopmentResult,
) -> None:
    # Found by the milestone 3 review: print(model) showed "Outcomes: 3".
    model = developed.model
    assert f"Outcomes: {model.development.n_outcomes}" in str(model)
    for changes in ({"n_outcomes": 3}, {"test_n_outcomes": 2}):
        changed = _with_development(model, **changes)
        assert "Outcomes: suppressed" in str(changed), changes
        assert "suppressed" in changed._repr_html_()
