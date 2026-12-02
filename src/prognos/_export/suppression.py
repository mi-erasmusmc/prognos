"""Small-cell suppression rules for exported tables and printed summaries."""

from __future__ import annotations

import numbers
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from prognos._errors import SpecError, message

if TYPE_CHECKING:
    import pyarrow as pa

    from prognos._model import DevelopmentSummary


def safe_count(value: int, *, minimum: int = 5) -> str:
    """Return ``value`` as text, or ``"fewer than <minimum>"`` when it is small."""
    return f"fewer than {minimum}" if 0 < value < minimum else str(value)


def check_minimum(min_cell_count: int) -> None:
    """Refuse a non-integer or negative minimum cell count; called before anything is written.

    Args:
        min_cell_count: The smallest count that may be shown.

    Raises:
        SpecError: If ``min_cell_count`` is not a whole number or is negative.
    """
    if isinstance(min_cell_count, bool) or not isinstance(min_cell_count, numbers.Integral):
        raise SpecError(
            message(
                "The minimum cell count is not a whole number.",
                "It is the smallest count that may be shown, and counts are whole.",
                "Give a whole number such as 5, or 0 to suppress nothing.",
                min_cell_count,
            )
        )
    if min_cell_count < 0:
        raise SpecError(
            message(
                "The minimum cell count is negative.",
                "It is the smallest count that may be shown.",
                "Give 0 to suppress nothing, or a positive number such as 5.",
                min_cell_count,
            )
        )


def _allowed(value: int | None, min_cell_count: int) -> bool:
    """Return whether a count, or a difference of counts, may be shown."""
    return value is None or value == 0 or abs(value) >= min_cell_count


def suppress(
    table: pa.Table,
    *,
    counts: Sequence[str],
    dependents: Sequence[str] = (),
    min_cell_count: int,
) -> pa.Table:
    """Blank the rows of a table that would reveal a small count.

    In any row where a count is above zero and below ``min_cell_count``, every count
    column and every dependent column is set to missing: one small count can be
    recovered from the other counts in its row, and from the values computed from it.

    Args:
        table: The table to suppress.
        counts: The columns that hold counts of people or entries.
        dependents: Columns computed from those counts, such as means.
        min_cell_count: The smallest count that may be shown. ``0`` or ``1`` suppresses
            nothing.

    Returns:
        A new table; ``table`` is not changed.

    Raises:
        SpecError: If ``min_cell_count`` is negative.
    """
    import numpy as np

    check_minimum(min_cell_count)
    if min_cell_count <= 1 or table.num_rows == 0 or not counts:
        return table
    small = np.zeros(table.num_rows, dtype=np.bool_)
    for name in counts:
        values = table.column(name).to_pylist()
        small |= np.array([v is not None and 0 < v < min_cell_count for v in values])
    return _blank_rows(table, (*counts, *dependents), small.tolist())


_ATTRITION_LEVELS = ("entries", "persons", "outcomes")


_ATTRITION_REMOVED = ("removed_entries", "removed_persons")


def _attrition_levels(row: Mapping[str, Any]) -> tuple[int, ...]:
    """Return the counts of one attrition row that must not differ by a small number.

    Besides entries, persons and outcomes these are the entries beyond each person's
    first (entries minus persons) and the entries without the outcome (entries minus
    outcomes). All five only shrink from step to step.
    """
    entries = row["entries"] or 0
    persons = row["persons"] or 0
    outcomes = row["outcomes"] or 0
    return entries, persons, outcomes, entries - persons, entries - outcomes


def suppress_attrition(
    table: pa.Table, *, min_cell_count: int, withhold_outcomes: bool = False
) -> pa.Table:
    """Blank attrition counts so that no small count can be read or rebuilt by subtraction.

    The last row (the final population) is always shown: its size is the size of the
    development data. Working backwards from it, an earlier row is shown only if what it
    lost on the way to the next shown row is each zero or at least ``min_cell_count``:
    entries, people, outcomes, entries without the outcome, and entries beyond each
    person's first. The number a step removed is shown only if the rows on both sides of
    it are shown. Steps with a small removal are in effect merged with their neighbours.
    Because every one of these counts only shrinks, a difference between any two shown
    rows is a sum of allowed differences, and is allowed too. A row whose entries are
    already missing (an attrition read back from an export) stays blanked and is never
    an anchor, so suppressing a suppressed table again changes nothing.

    In every row, the outcome counts are blanked when the final number of outcomes, or
    of entries without the outcome, is small, or when ``withhold_outcomes`` says so; the
    counts of people are blanked when the final number of entries beyond each person's
    first is small. With the outcome counts blanked, differences of outcomes do not
    decide which rows are shown.

    Args:
        table: The attrition, with the columns of ``Attrition.to_arrow``, in step order.
        min_cell_count: The smallest count that may be shown.
        withhold_outcomes: Blank the outcome counts of every row (ADR 0011: outcome
            counts are shown all or nothing).

    Returns:
        A new table with the same rows.

    Raises:
        SpecError: If ``min_cell_count`` is negative.
    """
    import pyarrow as pa

    check_minimum(min_cell_count)
    if min_cell_count <= 1 or table.num_rows == 0:
        return table
    rows = table.to_pylist()
    last = len(rows) - 1
    _, _, outcomes, beyond_first, without = _attrition_levels(rows[last])
    hide_outcomes = (
        withhold_outcomes
        or rows[last]["outcomes"] is None
        or not (_allowed(outcomes, min_cell_count) and _allowed(without, min_cell_count))
    )
    hide_persons = rows[last]["persons"] is None or not _allowed(beyond_first, min_cell_count)
    # Entries, persons and entries beyond each person's first; outcomes and entries
    # without the outcome only when the outcome counts are shown.
    compared = (0, 1, 3) if hide_outcomes else (0, 1, 2, 3, 4)
    shown = [False] * len(rows)
    shown[last] = True
    anchor = _attrition_levels(rows[last])
    for i in range(last - 1, -1, -1):
        if rows[i]["entries"] is None:
            continue
        levels = _attrition_levels(rows[i])
        if all(_allowed(levels[k] - anchor[k], min_cell_count) for k in compared):
            shown[i] = True
            anchor = levels
    for i, row in enumerate(rows):
        if not shown[i]:
            for name in _ATTRITION_LEVELS:
                row[name] = None
        if not (shown[i] and (i == 0 or shown[i - 1])):
            for name in _ATTRITION_REMOVED:
                row[name] = None
        if hide_outcomes:
            row["outcomes"] = None
        if hide_persons:
            row["persons"] = None
            row["removed_persons"] = None
    schema = pa.schema([field.with_nullable(True) for field in table.schema])
    return pa.Table.from_pylist(rows, schema)


def suppress_levels(
    table: pa.Table,
    *,
    group: Sequence[str | None],
    counts: Sequence[str],
    dependents: Sequence[str] = (),
    totals: Mapping[str, int | None] | None = None,
    min_cell_count: int = 0,
    cross_checked: Collection[str] = (),
) -> pa.Table:
    """Blank a second row where one blanked row could be rebuilt from its group's total.

    Rows whose ``group`` value is the same are levels of one variable that add up to a
    known total, such as age groups. If exactly one of them has been blanked, its count
    is the total minus the others, so the level with the smallest remaining count is
    blanked too. Rows whose group is ``None`` are left alone.

    With ``totals``, the total of a count column is known (the size of the population,
    say), and the levels need not cover all of it: people of unknown sex have no level.
    The total minus the shown levels of a group must then be zero or at least
    ``min_cell_count``; while it is not, the shown level with the smallest count in that
    column is blanked too.

    The rule of one blanked level is applied after that check, whether or not the totals
    are known, on the final set of blanked levels. A table alone cannot prove that its
    levels cover the total: the people of unknown sex have no level in a covariate
    summary, but another table of the same export (the subgroup sizes) may show them, and
    then one blanked level is the total minus the others. After one pass every group has
    no blanked level or at least two (or one and nothing left to blank), and blanking a
    shown level only adds an allowed count to the rest, so suppressing a table that was
    already suppressed this way changes nothing.

    The rule of one blanked level is not applied to the variables in ``cross_checked``:
    sex and age group, whose levels `suppress_across_tables` checks against the
    table that could supply what the levels leave out (the subgroup sizes). There the
    check that sees both tables decides, and blanks only what it needs (a large
    development otherwise lost its level ``sex = female`` because ``sex = male`` was
    blanked, although the people of unknown sex were protected by the cross-table check).
    The totals check above still applies to them.

    Args:
        table: A table already passed through `suppress`.
        group: For each row, the name of the variable it is a level of, or ``None``.
        counts: The count columns; the first one decides which rows are blanked.
        dependents: Columns computed from the counts.
        totals: The known total of some count columns, by column name.
        min_cell_count: The smallest count that may be shown; used with ``totals``.
        cross_checked: Groups left out of the rule of one blanked level.

    Returns:
        A new table with the same rows.
    """
    if table.num_rows == 0 or not counts:
        return table
    columns = {name: table.column(name).to_pylist() for name in counts}
    first = columns[counts[0]]
    by_group: dict[str, list[int]] = {}
    for i, name in enumerate(group):
        if name is not None:
            by_group.setdefault(name, []).append(i)
    extra: set[int] = set()
    known = {c: t for c, t in (totals or {}).items() if t is not None and c in columns}
    for variable, members in by_group.items():
        changed = min_cell_count > 1
        while changed:
            changed = False
            for name, total in known.items():
                shown = [
                    (int(v), i)
                    for i in members
                    if i not in extra and (v := columns[name][i]) is not None
                ]
                rest = total - sum(v for v, _ in shown)
                positive = [item for item in shown if item[0] > 0]
                if not _allowed(rest, min_cell_count) and positive:
                    extra.add(min(positive)[1])
                    changed = True
        blanked = [i for i in members if first[i] is None or i in extra]
        visible = [
            (int(count), i)
            for i in members
            if i not in extra and (count := first[i]) is not None and count > 0
        ]
        if len(blanked) == 1 and visible and variable not in cross_checked:
            extra.add(min(visible)[1])
    if not extra:
        return table
    return _blank_rows(table, (*counts, *dependents), [i in extra for i in range(table.num_rows)])


_SUMMARY_COUNTS = ("count", "count_outcome", "count_no_outcome")


_SUMMARY_DEPENDENTS = (
    "mean",
    "sd",
    "mean_outcome",
    "sd_outcome",
    "mean_no_outcome",
    "sd_no_outcome",
)


_SUMMARY_BY_OUTCOME = (
    "count_outcome",
    "mean_outcome",
    "sd_outcome",
    "count_no_outcome",
    "mean_no_outcome",
    "sd_no_outcome",
)


def model_outcomes_withheld(development: DevelopmentSummary, *, min_cell_count: int) -> bool:
    """Return whether a model shared with this minimum leaves out what depends on outcomes.

    ADR 0011: outcome counts are all or nothing. The split is deterministic and usually
    stratified, so the outcome counts of the training and test rows follow from the
    population's, and the other way round. What a model knows of them is the
    population's counts and, when recorded, the test set's
    (``DevelopmentSummary.test_n``). If the population, the test set or the rest of the
    population beside it has from 1 to ``min_cell_count - 1`` entries with or without
    the outcome, or the population's outcome count is not known, everything that depends
    on outcomes is left out.

    Args:
        development: The model's development summary.
        min_cell_count: The smallest count that may be shown.

    Returns:
        Whether to leave out the outcome counts, the columns by outcome of the covariate
        summary, the test performance and the tuning scores.
    """
    if min_cell_count <= 1:
        return False
    n, e = development.n, development.n_outcomes
    if e is None or not all(_allowed_split(n, e, min_cell_count)):
        return True
    test_n, test_e = development.test_n, development.test_n_outcomes
    if test_n is None or test_e is None:
        return False
    return not (
        all(_allowed_split(test_n, test_e, min_cell_count))
        and all(_allowed_split(n - test_n, e - test_e, min_cell_count))
    )


def demographic_variable(analysis: str | None, name: str | None) -> str | None:
    """Return the variable a demographic covariate is a level of, or ``None``.

    Age groups, sex, race, ethnicity, index year and index month each split the
    population into levels that add up to its size. Their names start with the variable
    ("age group: 40-44", "sex = female"), which is what identifies the variable here.

    Args:
        analysis: The covariate's analysis, such as ``"Demographics"``.
        name: The covariate's name.

    Returns:
        The variable, or ``None`` for a covariate that is not a demographic level.
    """
    if analysis != "Demographics" or not name:
        return None
    return name.split(":")[0].split(" =")[0].strip()


def suppress_covariate_summary(
    summary: pa.Table,
    *,
    n: int,
    n_outcomes: int | None,
    min_cell_count: int,
    withhold_outcomes: bool = False,
) -> pa.Table:
    """Blank covariate summary rows that show, or let one rebuild, a small count.

    With ``withhold_outcomes`` (ADR 0011: outcome counts are shown all or nothing), the
    columns by outcome (counts, means and standard deviations with and without the
    outcome) are blanked in every row first, and only the entries with each covariate
    are checked below.

    A row's counts (entries with the covariate, of them with and without the outcome)
    and the means and standard deviations computed from them are blanked together when
    any of the counts is small (`suppress`), or when the complement of any of them
    against the population's total is small: the entries without the covariate
    (``n - count``), and, when the outcome counts are shown, the entries with the
    outcome without the covariate and the entries without the outcome without it.

    The levels of a demographic variable (`demographic_variable`) add up to at
    most the population's totals; so, as in `suppress_levels` with those totals,
    while the total minus a variable's shown levels is small in any count column, the
    shown level with the smallest count there is blanked too. The rule of one blanked
    level applies to race, ethnicity, index year and index month; for sex and age group
    `suppress_across_tables` decides, with the subgroup sizes beside them.

    Args:
        summary: The covariate summary, with the columns of
            ``DevelopmentSummary.covariate_summary``.
        n: Entries in the population.
        n_outcomes: Entries with the outcome, or ``None`` if not known.
        min_cell_count: The smallest count that may be shown.
        withhold_outcomes: Blank every column by outcome.

    Returns:
        A new table with the same rows.

    Raises:
        SpecError: If ``min_cell_count`` is negative.
    """
    check_minimum(min_cell_count)
    if min_cell_count <= 1:
        return summary
    if withhold_outcomes:
        table = _blank_rows(summary, _SUMMARY_BY_OUTCOME)
        counts: tuple[str, ...] = ("count",)
        dependents: tuple[str, ...] = ("mean", "sd")
        totals: dict[str, int | None] = {"count": n}
    else:
        table, counts, dependents = summary, _SUMMARY_COUNTS, _SUMMARY_DEPENDENTS
        totals = {
            "count": n,
            "count_outcome": n_outcomes,
            "count_no_outcome": None if n_outcomes is None else n - n_outcomes,
        }
    shown = suppress(table, counts=counts, dependents=dependents, min_cell_count=min_cell_count)
    complement_small = [
        any(
            row[name] is not None
            and total is not None
            and not _allowed(total - row[name], min_cell_count)
            for name, total in totals.items()
        )
        for row in shown.select(list(counts)).to_pylist()
    ]
    if any(complement_small):
        shown = _blank_rows(shown, (*counts, *dependents), complement_small)
    return suppress_levels(
        shown,
        group=[
            demographic_variable(analysis, name)
            for analysis, name in zip(
                shown.column("analysis").to_pylist(),
                shown.column("name").to_pylist(),
                strict=True,
            )
        ],
        counts=counts,
        dependents=dependents,
        totals=totals,
        min_cell_count=min_cell_count,
        cross_checked=("age group", "sex"),
    )


_LINKED_VARIABLES = {"age_group": "age group", "sex": "sex", "index_year": "index year"}
"""Subgroup variables, and the demographic covariate variable that counts the same people."""


_LINKED_COLUMNS = ("n", "outcomes", "without")


_FINE_COLUMNS = {"n": "count", "outcomes": "count_outcome", "without": "count_no_outcome"}


_Counts = dict[str, int | None]


def _subgroup_unit(variable: str, name: str) -> str | None:
    """Return the subgroup a demographic covariate's level lies in, or ``None``.

    ``"age group: 60-64"`` lies in ``"age_group=60-69"`` (the ten-year band holds two
    five-year groups); ``"sex = female"`` is ``"sex=female"``; ``"index year: 2020"`` is
    ``"index_year=2020"``.
    """
    if variable == "age group":
        try:
            low = int(name.split(":", 1)[1].strip().split("-")[0])
        except (IndexError, ValueError):
            return None
        band = low // 10 * 10
        return f"age_group={band}-{band + 9}"
    if variable == "sex" and "=" in name:
        return "sex=" + name.split("=", 1)[1].strip()
    if variable == "index year" and ":" in name:
        year = name.split(":", 1)[1].strip()
        return f"index_year={year}" if year else None
    return None


def _subgroup_counts(row: Mapping[str, Any]) -> _Counts:
    n, e = row["n"], row["n_outcomes"]
    return {"n": n, "outcomes": e, "without": None if n is None or e is None else n - e}


def _split_counts(counts: tuple[int | None, int | None] | None) -> _Counts:
    n, e = counts if counts is not None else (None, None)
    return {"n": n, "outcomes": e, "without": None if n is None or e is None else n - e}


def _rest_totals(
    population: tuple[int | None, int | None],
    part: tuple[int | None, int | None],
    rest_total: tuple[int | None, int | None] | None,
) -> _Counts:
    """Return the training rows' counts: as given, or the population minus the part."""
    if rest_total is not None and rest_total[0] is not None:
        return _split_counts(rest_total)
    pairs = zip(population, part, strict=True)
    n, e = (None if a is None or b is None else a - b for a, b in pairs)
    return _split_counts((n, e))


def suppress_across_tables(
    summary: pa.Table,
    subgroups: pa.Table,
    *,
    population: tuple[int | None, int | None],
    part: tuple[int | None, int | None],
    rest: Mapping[str, tuple[int, int]] | None = None,
    rest_total: tuple[int | None, int | None] | None = None,
    dependents: Sequence[str] = (),
    min_cell_count: int,
) -> tuple[pa.Table, pa.Table]:
    """Blank what two tables of one export give back together: demographic levels.

    The covariate summary of a development, the coverage of a validation and the
    covariate summary in a model directory count the population by sex and by five-year
    age group; the subgroup sizes count a part of it (the test rows of a development,
    every entry of a validation) by sex and by ten-year age band. Each is suppressed on
    its own first; this function then looks at both together, one variable at a time,
    in every count column (entries, with the outcome, without), so that no file of an
    export can be subtracted from another.

    The rule. Call a *unit* a shown subgroup level (``"age_group=60-69"``,
    ``"sex=female"``) and the *remainder* everyone outside the units (people of unknown
    sex or age, and of levels shown nowhere). The shown numbers of one variable are the
    population's levels that ``summary`` shows (a level the table has no row for is not
    shown, but its people are still in their band), the part's units, the population's
    and the part's totals, and in a development the training rows' total. A ten-year
    band is the sum of its two five-year groups, a subgroup level of sex is the
    summary's level of the same sex, and the parts add up to the population. In a unit,
    or in the remainder, *H* is its people minus the summary levels shown inside it (the
    five-year groups that are blanked or have no row). Working out which sets of people
    these numbers determine (every set whose indicator is a linear combination of the
    shown sets' indicators), every such set is a union of the following, so it is enough
    that each of these holds 0 or at least ``min_cell_count`` entries, in every column:

    - each shown level of either table (checked by its own rule before);
    - with one part (a validation): each unit's *H* and the remainder's *H*;
    - with two parts (a development's test rows, beside the training rows ``rest``):
      the training rows of each unit; the part minus its units; the training rows
      minus theirs when the remainder's *H* is empty; and every sum that takes, from
      each unit and the remainder whose *H* is not empty, either its *H* or its
      training rows (the people outside a set made of test rows and shown levels).

    While one of these is small, one shown level is blanked: the one with the fewest
    entries among those whose blanking changes it (a summary level inside the unit or
    the remainder, which adds at least the minimum to *H*, or the unit itself, which
    joins the remainder). Each check reads only shown numbers, the totals and ``rest``,
    so suppressing the tables this returns again changes nothing. When every group is
    large nothing is blanked.

    Args:
        summary: A covariate summary already suppressed on its own, with the columns
            ``analysis``, ``name`` and ``count`` (``count_outcome`` and
            ``count_no_outcome`` when shown). Rows that are not demographic levels are
            left alone.
        subgroups: The part's subgroup sizes already suppressed on their own: columns
            ``subgroup``, ``n``, ``n_outcomes``.
        population: Entries, and entries with the outcome (``None`` if withheld), in
            the population.
        part: The same for the part the subgroups count.
        rest: In a development, the training rows' size by subgroup (entries and
            outcomes), when the training and test rows make up the population.
        rest_total: The training rows' entries and outcomes, with ``rest``.
        dependents: Columns of ``summary`` computed from its counts, blanked with them.
        min_cell_count: The smallest count that may be shown.

    Returns:
        The summary and the subgroup sizes, with the levels blanked.
    """
    if min_cell_count <= 1 or (summary.num_rows == 0 and subgroups.num_rows == 0):
        return summary, subgroups
    fine_columns = {c: name for c, name in _FINE_COLUMNS.items() if name in summary.column_names}
    fine_rows = summary.select(["analysis", "name", *fine_columns.values()]).to_pylist()
    fine: list[tuple[str, str | None, _Counts]] = []
    for row in fine_rows:
        variable = demographic_variable(row["analysis"], row["name"])
        counts = {c: row.get(name) for c, name in _FINE_COLUMNS.items()}
        unit = None if variable is None else _subgroup_unit(variable, row["name"])
        fine.append((variable or "", unit, counts))
    coarse = [
        (_variable(row["subgroup"]), row["subgroup"], _subgroup_counts(row))
        for row in subgroups.select(["subgroup", "n", "n_outcomes"]).to_pylist()
    ]
    totals = _split_counts(population)
    main_total = _split_counts(part)
    rest_totals: _Counts | None = None
    if rest is not None:
        # The training rows are the population minus the part (``rest`` is given only
        # when the two make up the population), whether or not their size is shown.
        rest_totals = _rest_totals(population, part, rest_total)
    rests = {name: _split_counts(counts) for name, counts in (rest or {}).items()}
    fine_hidden: set[int] = set()
    coarse_hidden: set[int] = set()

    def violation() -> tuple[set[int], set[int]] | None:
        """Return the levels whose blanking could fix the first small set, or ``None``."""
        for sub_variable, variable in _LINKED_VARIABLES.items():
            for c in _LINKED_COLUMNS:
                found = check(sub_variable, variable, c)
                if found is not None:
                    return found
        return None

    def check(sub_variable: str, variable: str, c: str) -> tuple[set[int], set[int]] | None:
        units: dict[str, tuple[int, int]] = {}
        for i, (v, name, counts) in enumerate(coarse):
            value = counts[c]
            if v == sub_variable and i not in coarse_hidden and value is not None:
                units[name] = (i, int(value))
        levels: list[tuple[int, str, int]] = []
        for i, (v, unit, counts) in enumerate(fine):
            value = counts[c]
            if v == variable and i not in fine_hidden and value is not None:
                levels.append((i, unit or "", int(value)))

        def rest_of(name: str) -> int:
            return int(rests.get(name, {}).get(c) or 0)

        def small(value: int) -> bool:
            return not _allowed(value, min_cell_count)

        inside: dict[str, int] = {}
        for _, unit, value in levels:
            if unit in units:
                inside[unit] = inside.get(unit, 0) + value
        outside = [(j, v) for j, unit, v in levels if unit not in units]
        # For each unit, then the remainder: its H, its training rows (None if not
        # known), the summary levels whose blanking adds to H, and the units whose
        # blanking does.
        pieces: list[tuple[int, int | None, set[int], set[int]]] = []
        for name, (i, value) in units.items():
            if rest is not None and small(rest_of(name)):
                return set(), {i}
            held = value + rest_of(name) - inside.get(name, 0)
            inner = {j for j, unit, v in levels if unit == name and v}
            pieces.append((held, rest_of(name), inner, {i}))
        if main_total[c] is not None:
            left = int(main_total[c] or 0) - sum(v for _, v in units.values())
            if small(left):
                return set(), {i for i, v in units.values() if v}
        if totals[c] is not None:
            shown = sum(v + rest_of(name) for name, (_, v) in units.items())
            held = int(totals[c] or 0) - shown - sum(v for _, v in outside)
            training = None
            if rest_totals is not None and rest_totals[c] is not None:
                training = int(rest_totals[c] or 0) - sum(rest_of(name) for name in units)
            widen = {i for (held_b, _, _, units_of) in pieces if held_b for i in units_of}
            pieces.append((held, training, {j for j, v in outside if v}, widen))
            if rest is not None and held == 0 and training is not None and small(training):
                return set(), {i for name, (i, _) in units.items() if rest_of(name)}
        if rest is None:
            # One part: each unit's H and the remainder's H are the smallest sets.
            for held, _, levels_in, units_of in pieces:
                if small(held):
                    return levels_in, units_of
            return None
        # Two parts: every sum taking H or the training rows of each unit, and of the
        # remainder, whose H is not empty.
        chosen = [piece for piece in pieces if piece[0] != 0]
        reachable = {0}
        for held, training, _, _ in chosen:
            options = [o for o in (abs(held), training) if o is not None and o < min_cell_count]
            reachable = {s + o for s in reachable for o in options if s + o < min_cell_count}
        if chosen and any(small(total) for total in reachable):
            fixes: set[int] = set()
            groups: set[int] = set()
            for held, training, levels_in, units_of in chosen:
                if abs(held) < min_cell_count or (
                    training is not None and training < min_cell_count
                ):
                    fixes |= levels_in
                    groups |= units_of
            return fixes, groups
        return None

    while (found := violation()) is not None:
        fixes, groups = found
        candidates = [(int(fine[j][2]["n"] or 0), 0, j) for j in fixes]
        candidates += [(int(coarse[i][2]["n"] or 0), 1, i) for i in groups]
        if not candidates:
            break
        _, kind, index = min(candidates)
        (fine_hidden if kind == 0 else coarse_hidden).add(index)
    if fine_hidden:
        summary = _blank_rows(
            summary,
            (*fine_columns.values(), *dependents),
            [i in fine_hidden for i in range(summary.num_rows)],
        )
    if coarse_hidden:
        subgroups = _blank_rows(
            subgroups, ("n", "n_outcomes"), [i in coarse_hidden for i in range(subgroups.num_rows)]
        )
    return summary, subgroups


def _allowed_split(n: int, outcomes: int, min_cell_count: int) -> tuple[bool, bool]:
    """Return whether a size, and its outcomes and non-outcomes, may be shown."""
    return (
        _allowed(n, min_cell_count),
        _allowed(outcomes, min_cell_count) and _allowed(n - outcomes, min_cell_count),
    )


def _blank_rows(
    table: pa.Table, names: Iterable[str], hide: Sequence[bool] | None = None
) -> pa.Table:
    """Set the columns ``names`` to missing in the rows ``hide`` marks (all rows if ``None``)."""
    import pyarrow as pa

    result = table
    for name in names:
        index = result.schema.get_field_index(name)
        field = result.schema.field(name).with_nullable(True)
        values = result.column(name).to_pylist()
        flags = [True] * len(values) if hide is None else hide
        blanked = [None if h else v for v, h in zip(values, flags, strict=True)]
        result = result.set_column(index, field, pa.array(blanked, type=field.type))
    return result


def _variable(subgroup: str) -> str:
    """Return the variable a subgroup is a level of: ``"sex"`` for ``"sex=female"``."""
    return subgroup.split("=")[0]
