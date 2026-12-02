"""The population: SQL for cohort rows and outcomes, and the labelling rules.

The SQL builds the cohort-row table (one row per target entry, with the observation
period that contains the index date) and fetches outcome entries as day offsets. The
labelling then runs on Arrow tables, so that it can be tested without a database.
"""

from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from prognos._db.dialect import Dialect
from prognos._errors import DataError, message
from prognos._seeds import derive_seed, hash_ids

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray

    from prognos._problem import Problem

__all__ = [
    "COHORT_ROW_COLUMNS",
    "SEX_CATEGORIES",
    "STEPS",
    "Labelled",
    "StepCounts",
    "cohort_fingerprint_sql",
    "cohort_persons_sql",
    "cohort_rows_sql",
    "label",
    "outcomes_sql",
    "population_schema",
    "prior_outcomes_sql",
    "sample_persons",
    "sample_persons_outcome_aware",
    "select_new",
    "subsample_labelled",
]

STEPS = (
    "target_cohort",
    "in_observation",
    "first_entry_only",
    "min_prior_observation",
    "prior_outcome",
    "outcome_before_risk",
    "time_at_risk",
    "incomplete_follow_up",
)
"""The attrition steps, in the order they run."""

SEX_CATEGORIES = ("female", "male", "unknown")

COHORT_ROW_COLUMNS = (
    "row_id",
    "person_id",
    "index_date",
    "days_to_cohort_end",
    "days_from_obs_start",
    "days_to_obs_end",
    "age",
    "sex",
    "race",
    "ethnicity",
)
"""The columns of the cohort-row table. The ``days_*`` columns count from the index date;
``days_from_obs_start`` and ``days_to_obs_end`` are null for an entry outside observation."""

_NO_DAY = np.iinfo(np.int64).max


def cohort_persons_sql(
    dialect: Dialect,
    cohort_table: str,
    cohort_id: int,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    """Return a query for the distinct people in a cohort (used for sampling)."""
    clauses = [f"cohort_definition_id = {int(cohort_id)}"]
    if start_date is not None:
        clauses.append(
            f"{dialect.cast('cohort_start_date', 'date')} >= "
            f"{dialect.cast(dialect.literal(start_date), 'date')}"
        )
    if end_date is not None:
        clauses.append(
            f"{dialect.cast('cohort_start_date', 'date')} <= "
            f"{dialect.cast(dialect.literal(end_date), 'date')}"
        )
    where = "\n  AND ".join(clauses)
    return (
        f"SELECT DISTINCT {dialect.cast('subject_id', 'bigint')} AS person_id\n"
        f"FROM {cohort_table}\nWHERE {where}"
    )


def cohort_fingerprint_sql(dialect: Dialect, cohort_table: str, cohort_id: int) -> str:
    """Return a cheap query that summarises a cohort's rows, for the cache key."""
    epoch = dialect.date_diff(dialect.cast("'1970-01-01'", "date"), "cohort_start_date")
    end = dialect.date_diff(dialect.cast("'1970-01-01'", "date"), "cohort_end_date")
    # subject_id is a 32-bit integer in the PostgreSQL CDM DDL; multiplying it by a day
    # count would overflow there.
    person = dialect.cast("subject_id", "bigint")
    return (
        f"SELECT {dialect.cast('COUNT(*)', 'bigint')} AS entries,\n"
        f"  {dialect.cast('SUM(subject_id)', 'double')} AS person_sum,\n"
        f"  {dialect.cast(f'SUM({epoch})', 'double')} AS start_sum,\n"
        f"  {dialect.cast(f'SUM({end})', 'double')} AS end_sum,\n"
        f"  {dialect.cast(f'SUM({person} * {epoch})', 'double')} AS cross_sum\n"
        f"FROM {cohort_table}\nWHERE cohort_definition_id = {int(cohort_id)}"
    )


def cohort_rows_sql(
    dialect: Dialect,
    cdm_schema: str,
    cohort_table: str,
    cohort_id: int,
    *,
    sample_table: str | None = None,
) -> str:
    """Return the query for the cohort-row table.

    One row per entry of the target cohort, numbered by person and index date from 0,
    with the observation period that contains the index date (null when none does), age
    in years on the index date, sex, race and ethnicity.
    """
    d = dialect

    def cdm(table: str) -> str:
        return d.qualify(cdm_schema, table)

    sample_join = ""
    if sample_table is not None:
        sample_join = f"INNER JOIN {sample_table} s ON s.person_id = t.subject_id\n"
    return f"""SELECT
  {
        d.cast(
            "ROW_NUMBER() OVER (ORDER BY t.subject_id, t.cohort_start_date, t.cohort_end_date) - 1",
            "bigint",
        )
    } AS row_id,
  {d.cast("t.subject_id", "bigint")} AS person_id,
  {d.cast("t.cohort_start_date", "date")} AS index_date,
  {d.date_diff("t.cohort_start_date", "t.cohort_end_date")} AS days_to_cohort_end,
  {d.date_diff("op.observation_period_start_date", "t.cohort_start_date")} AS days_from_obs_start,
  {d.date_diff("t.cohort_start_date", "op.observation_period_end_date")} AS days_to_obs_end,
  {d.cast(f"{d.year('t.cohort_start_date')} - p.year_of_birth", "smallint")} AS age,
  CASE p.gender_concept_id WHEN 8532 THEN 'female' WHEN 8507 THEN 'male'
    ELSE 'unknown' END AS sex,
  rc.concept_name AS race,
  ec.concept_name AS ethnicity
FROM {cohort_table} t
{sample_join}LEFT JOIN {cdm("observation_period")} op
  ON op.person_id = t.subject_id
  AND op.observation_period_start_date <= t.cohort_start_date
  AND op.observation_period_end_date >= t.cohort_start_date
LEFT JOIN {cdm("person")} p ON p.person_id = t.subject_id
LEFT JOIN {cdm("concept")} rc ON rc.concept_id = p.race_concept_id AND p.race_concept_id <> 0
LEFT JOIN {cdm("concept")} ec
  ON ec.concept_id = p.ethnicity_concept_id AND p.ethnicity_concept_id <> 0
WHERE t.cohort_definition_id = {int(cohort_id)}"""


def outcomes_sql(dialect: Dialect, rows_table: str, cohort_table: str, outcome_id: int) -> str:
    """Return the query for outcome entries of the people in the cohort-row table.

    ``rows_table`` and ``cohort_table`` are already-formatted SQL table references.
    One row per (cohort row, outcome entry): ``row_id`` and ``days_to_outcome``, the
    days from the index date to the outcome's entry date.
    """
    d = dialect
    return f"""SELECT c.row_id AS row_id,
  {d.date_diff("c.index_date", "o.cohort_start_date")} AS days_to_outcome
FROM {rows_table} c
INNER JOIN {cohort_table} o ON o.subject_id = c.person_id
WHERE o.cohort_definition_id = {int(outcome_id)}
ORDER BY c.row_id, days_to_outcome"""


def prior_outcomes_sql(
    dialect: Dialect, rows_table: str, cohort_table: str, outcome_id: int
) -> str:
    """Return the query for the outcome entries that start before each row's index date.

    As `outcomes_sql`, but the condition on the start date is in the query, so no
    outcome on or after the index date leaves the database. Used to predict for new
    people, whose follow-up is not read.
    """
    d = dialect
    return f"""SELECT c.row_id AS row_id,
  {d.date_diff("c.index_date", "o.cohort_start_date")} AS days_to_outcome
FROM {rows_table} c
INNER JOIN {cohort_table} o ON o.subject_id = c.person_id
WHERE o.cohort_definition_id = {int(outcome_id)}
  AND o.cohort_start_date < c.index_date
ORDER BY c.row_id, days_to_outcome"""


def sample_persons(person_ids: NDArray[np.int64], size: int, seed: int) -> NDArray[np.int64]:
    """Return at most ``size`` people, chosen by a hash of the person id and the seed.

    The choice depends only on the seed and the person ids, not on their order or on
    the platform: each person gets a SplitMix64 hash of ``person_id`` mixed with the
    seed, and the people with the smallest hashes are kept (breaking exact hash ties
    by smallest ``person_id``).
    """
    ids = np.unique(np.asarray(person_ids, dtype=np.int64))
    if ids.size <= size:
        return ids
    if size <= 0:
        return np.empty(0, dtype=np.int64)
    z = hash_ids(ids, seed)
    # O(N) selection identical to lexsort((ids, z))[:size], handling exact hash ties at pivot.
    part = np.argpartition(z, size - 1)
    pivot = z[part[size - 1]]
    less = ids[z < pivot]
    if less.size == size:
        return np.sort(less)
    need = size - less.size
    tied = np.sort(ids[z == pivot])[:need]
    return np.sort(np.concatenate([less, tied]))


def sample_persons_outcome_aware(
    person_ids: NDArray[np.int64],
    person_outcomes: NDArray[np.int64],
    max_outcomes: int,
    seed: int,
    *,
    require_remaining_outcome: bool = False,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Select whole persons up to ``max_outcomes`` outcomes while preserving prevalence.

    Persons are ordered independently within the outcome-positive and outcome-negative
    strata by a SplitMix64 hash of ``person_id`` and ``seed`` so selection is deterministic,
    order-independent, and nested as ``max_outcomes`` grows. Outcome-positive persons are
    selected greedily up to ``max_outcomes`` outcome entries, and the same share
    ``selected_outcomes / total_outcomes`` of outcome-negative persons is selected so true
    outcome prevalence is preserved without distorting model calibration.

    Args:
        person_ids: Distinct ``person_id`` values, shape ``(n_persons,)``.
        person_outcomes: Number of outcome-positive entries for each person in
            ``person_ids``, shape ``(n_persons,)``.
        max_outcomes: Upper bound on selected outcome-positive entries (at least 1).
        seed: Seed for the per-person hash ordering.
        require_remaining_outcome: If true, raise `DataError` if no outcome-positive
            entries would remain unselected (for example for a held-out test set).

    Returns:
        ``(selected_pos_idx, selected_neg_idx)``: positional indices into ``person_ids`` of
        the selected outcome-positive and outcome-negative persons.

    Raises:
        DataError: If ``require_remaining_outcome`` is true and selecting whole persons
            leaves zero unselected outcomes.
    """
    pos_idx = np.flatnonzero(person_outcomes > 0)
    neg_idx = np.flatnonzero(person_outcomes == 0)
    total_outcomes = int(person_outcomes[pos_idx].sum())
    if pos_idx.size == 0 or total_outcomes == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    pos_hash = hash_ids(person_ids[pos_idx], seed)
    pos_ordered = pos_idx[np.lexsort((person_ids[pos_idx], pos_hash))]
    neg_hash = hash_ids(person_ids[neg_idx], seed)
    neg_ordered = neg_idx[np.lexsort((person_ids[neg_idx], neg_hash))]

    pos_counts = person_outcomes[pos_ordered]
    if int(np.max(pos_counts)) == 1:
        n_take = min(max_outcomes, int(pos_ordered.size))
        selected_pos = pos_ordered[:n_take].astype(np.int64, copy=False)
        selected_outcomes = n_take
    else:
        chosen: list[int] = []
        selected_outcomes = 0
        for p_idx, cnt_val in zip(pos_ordered.tolist(), pos_counts.tolist(), strict=True):
            if selected_outcomes == 0 and cnt_val > max_outcomes:
                chosen.append(p_idx)
                selected_outcomes += cnt_val
                break
            if selected_outcomes + cnt_val <= max_outcomes:
                chosen.append(p_idx)
                selected_outcomes += cnt_val
                if selected_outcomes == max_outcomes:
                    break
        selected_pos = np.array(chosen, dtype=np.int64)

    if require_remaining_outcome and (total_outcomes - selected_outcomes) <= 0:
        raise DataError(
            message(
                "Outcome-limited splitting would leave no outcomes in the test set.",
                "Because all entries of a person move together, selecting up to "
                f"{max_outcomes} training outcomes consumed all {total_outcomes} outcomes.",
                "Reduce max_training_outcomes, set test_fraction=0, or use a larger population.",
                {"max_training_outcomes": max_outcomes, "total_outcomes": total_outcomes},
            )
        )

    fraction = selected_outcomes / total_outcomes
    n_neg = math.floor(neg_ordered.size * fraction)
    selected_neg = neg_ordered[:n_neg].astype(np.int64, copy=False)
    return selected_pos, selected_neg


def subsample_labelled(labelled: Labelled, max_outcomes: int, seed: int) -> Labelled:
    """Apply prevalence-preserving outcome-aware person subsampling to a labelled population.

    When the labelled population has more than ``max_outcomes`` outcome entries, selects
    whole persons up to ``max_outcomes`` outcomes and the matching fraction of non-outcome
    persons, preserving true outcome prevalence and person-level integrity. Records an
    ``outcome_aware_sample`` attrition step either way so the cap is visible in attrition.
    """
    import pyarrow as pa

    pop = labelled.population
    n_entries = pop.num_rows
    outcome = np.asarray(pop.column("outcome").to_numpy(zero_copy_only=False), dtype=bool)
    person = np.asarray(pop.column("person_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    total_outcomes = int(np.count_nonzero(outcome))
    persons, inverse = np.unique(person, return_inverse=True)
    n_persons = int(persons.size)

    if total_outcomes <= max_outcomes:
        step = StepCounts(
            step="outcome_aware_sample",
            description=(
                f"Prevalence-preserving sample of at most {max_outcomes} outcomes "
                f"(seed {seed}; not triggered, {total_outcomes} outcomes available)"
            ),
            entries=n_entries,
            persons=n_persons,
            outcomes=total_outcomes,
            removed_entries=0,
            removed_persons=0,
        )
        return Labelled(
            population=pop,
            cohort_row_ids=labelled.cohort_row_ids,
            steps=(*labelled.steps, step),
        )

    person_outcomes = np.bincount(inverse, weights=outcome, minlength=n_persons).astype(np.int64)
    sel_pos, sel_neg = sample_persons_outcome_aware(
        persons,
        person_outcomes,
        max_outcomes,
        derive_seed(seed, "extract.sample_outcomes"),
        require_remaining_outcome=False,
    )
    keep_person = np.zeros(n_persons, dtype=bool)
    keep_person[sel_pos] = True
    keep_person[sel_neg] = True
    keep_row = keep_person[inverse]
    selected = np.flatnonzero(keep_row)

    take = pa.array(selected, type=pa.int64())
    filtered = pop.take(take)
    filtered = filtered.set_column(
        0, "row_id", pa.array(np.arange(selected.size, dtype=np.int32), type=pa.int32())
    )
    kept_persons = int(sel_pos.size + sel_neg.size)
    kept_outcomes = int(np.count_nonzero(outcome[selected]))
    step = StepCounts(
        step="outcome_aware_sample",
        description=(
            f"Prevalence-preserving sample of at most {max_outcomes} outcomes (seed {seed})"
        ),
        entries=int(selected.size),
        persons=kept_persons,
        outcomes=kept_outcomes,
        removed_entries=n_entries - int(selected.size),
        removed_persons=n_persons - kept_persons,
    )
    return Labelled(
        population=filtered,
        cohort_row_ids=labelled.cohort_row_ids[selected],
        steps=(*labelled.steps, step),
    )


@dataclass(frozen=True, slots=True)
class StepCounts:
    """The counts of one attrition step. ``outcomes`` is ``None`` when outcomes are not known."""

    step: str
    description: str
    entries: int
    persons: int
    outcomes: int | None
    removed_entries: int
    removed_persons: int


@dataclass(frozen=True, slots=True)
class Labelled:
    """The result of `label`.

    Attributes:
        population: The population table (standard population schema), with
            dense ``row_id`` from 0.
        cohort_row_ids: For each population row, the ``row_id`` in the cohort-row table.
        steps: The attrition, one entry per step in `STEPS` (plus the optional
            ``"study_period"`` step after ``"in_observation"`` when calendar date bounds
            are configured on `Problem`).
    """

    population: pa.Table
    cohort_row_ids: NDArray[np.int64]
    steps: tuple[StepCounts, ...]


def population_schema() -> pa.Schema:
    """Return the schema of the population table."""
    import pyarrow as pa

    fields: list[pa.Field[Any]] = [
        pa.field("row_id", pa.int32()),
        pa.field("person_id", pa.int64()),
        pa.field("index_date", pa.date32()),
        pa.field("outcome", pa.bool_()),
        pa.field("days_to_outcome", pa.int32()),
        pa.field("days_at_risk", pa.int32()),
        pa.field("follow_up_complete", pa.bool_()),
        pa.field("days_of_prior_observation", pa.int32()),
        pa.field("age", pa.int16()),
        pa.field("sex", pa.dictionary(pa.int8(), pa.string())),
        pa.field("race", pa.string()),
        pa.field("ethnicity", pa.string()),
    ]
    return pa.schema(fields)


def _int_column(
    table: pa.Table, name: str, fill: int
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    import pyarrow as pa

    column = table.column(name)
    valid = np.asarray(column.is_valid().to_numpy(zero_copy_only=False), dtype=bool)
    filled = column.fill_null(pa.scalar(fill, type=column.type))
    values = np.asarray(filled.to_numpy(zero_copy_only=False))
    return values.astype(np.int64), valid


_EPOCH = _dt.date(1970, 1, 1)


def _date_to_epoch_days(value: str | _dt.date) -> int:
    d = value if isinstance(value, _dt.date) else _dt.date.fromisoformat(value)
    return (d - _EPOCH).days


def _date_days_column(table: pa.Table, name: str) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """Return a date column as (days since 1970-01-01, non-null mask).

    Normalizes ``date32``, ``date64``, timestamps, and ISO strings safely via ``date32``.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    col = table.column(name)
    valid_arr = pc.is_valid(col)
    assert isinstance(valid_arr, pa.Array | pa.ChunkedArray)
    valid = np.asarray(valid_arr.to_numpy(zero_copy_only=False), dtype=bool)
    as_date = pc.cast(col, pa.date32(), safe=False)
    as_int = pc.cast(as_date, pa.int32())
    filled = pc.fill_null(as_int, pa.scalar(0, type=pa.int32()))
    assert isinstance(filled, pa.Array | pa.ChunkedArray)
    days = np.asarray(filled.to_numpy(zero_copy_only=False), dtype=np.int64)
    return days, valid


def _study_period_mask(
    index_days: NDArray[np.int64],
    index_valid: NDArray[np.bool_],
    problem: Problem,
) -> NDArray[np.bool_]:
    mask = index_valid.copy()
    if problem.start_date is not None:
        mask &= index_days >= _date_to_epoch_days(problem.start_date)
    if problem.end_date is not None:
        mask &= index_days <= _date_to_epoch_days(problem.end_date)
    return mask


def _study_period_description(problem: Problem) -> str:
    if problem.start_date is not None and problem.end_date is not None:
        return f"Index date between {problem.start_date} and {problem.end_date}"
    if problem.start_date is not None:
        return f"Index date on or after {problem.start_date}"
    if problem.end_date is not None:
        return f"Index date on or before {problem.end_date}"
    return "No study period restriction"


def _descriptions(problem: Problem) -> dict[str, str]:
    lookback = problem.prior_outcome_lookback
    window = "all prior history" if lookback is None else f"the last {lookback} days"
    excluded = problem.prior_outcome == "exclude"
    prior = (
        f"No outcome in {window} before the index date"
        if excluded
        else "Prior outcomes kept (prior_outcome='keep')"
    )
    before_risk = (
        "No outcome from the index date to the day before the first day at risk"
        if excluded
        else "Outcomes before the first day at risk kept (prior_outcome='keep')"
    )
    follow_up = {
        "keep": "Incomplete follow-up kept (incomplete_follow_up='keep')",
        "drop": "Whole time-at-risk observed (incomplete_follow_up='drop')",
        "drop_non_outcomes": "Whole time-at-risk observed, or outcome "
        "(incomplete_follow_up='drop_non_outcomes')",
    }[problem.incomplete_follow_up]
    return {
        "target_cohort": "Entries in the target cohort",
        "in_observation": "Index date inside an observation period",
        "study_period": _study_period_description(problem),
        "first_entry_only": "First entry of each person"
        if problem.first_entry_only
        else "All entries kept (first_entry_only=False)",
        "min_prior_observation": f"At least {problem.min_prior_observation} days of prior "
        "observation",
        "prior_outcome": prior,
        "outcome_before_risk": before_risk,
        "time_at_risk": "At least one day at risk inside the observation period",
        "incomplete_follow_up": follow_up,
    }


def _first_entries(
    keep: NDArray[np.bool_],
    row_id: NDArray[np.int64],
    index_days: NDArray[np.int64],
    person: NDArray[np.int64],
) -> NDArray[np.bool_]:
    """Return ``keep`` narrowed to the earliest kept entry of each person."""
    candidates = np.flatnonzero(keep)
    if candidates.size <= 1:
        return keep
    kept_persons = person[candidates]
    if bool(np.all(kept_persons[1:] > kept_persons[:-1])):
        return keep
    ranked = candidates[np.lexsort((row_id[candidates], index_days[candidates], kept_persons))]
    first = np.ones(ranked.size, dtype=bool)
    first[1:] = person[ranked][1:] != person[ranked][:-1]
    narrowed = np.zeros_like(keep)
    narrowed[ranked[first]] = True
    return narrowed


def _sorted_order(row_id: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return indices sorting ``row_id`` stably, avoiding an ``argsort`` when already ordered."""
    n = row_id.size
    if n <= 1 or bool(np.all(row_id[1:] >= row_id[:-1])):
        return np.arange(n, dtype=np.int64)
    return np.argsort(row_id, kind="stable")


def _count_unique_persons(
    person: NDArray[np.int64], keep: NDArray[np.bool_], entries: int, *, person_sorted: bool
) -> int:
    """Count distinct persons among kept rows, avoiding a sort when ``person`` is ordered."""
    if entries == 0:
        return 0
    kept = person if entries == person.size else person[keep]
    if person_sorted:
        return int(1 + np.count_nonzero(kept[1:] != kept[:-1]))
    return int(np.unique(kept).size)


def _record_step_counts(
    steps: list[StepCounts],
    *,
    step: str,
    description: str,
    keep: NDArray[np.bool_],
    person: NDArray[np.int64],
    person_sorted: bool,
    outcome: NDArray[np.bool_] | None = None,
) -> None:
    """Append the counts for one attrition step, reusing counts when ``keep`` is unchanged."""
    entries = int(np.count_nonzero(keep))
    if steps and entries == steps[-1].entries:
        persons = steps[-1].persons
        outcomes = steps[-1].outcomes
    else:
        persons = _count_unique_persons(person, keep, entries, person_sorted=person_sorted)
        outcomes = None if outcome is None else int(np.count_nonzero(outcome & keep))
    before_entries = steps[-1].entries if steps else entries
    before_persons = steps[-1].persons if steps else persons
    steps.append(
        StepCounts(
            step=step,
            description=description,
            entries=entries,
            persons=persons,
            outcomes=outcomes,
            removed_entries=before_entries - entries,
            removed_persons=before_persons - persons,
        )
    )


def _encode_sex(column: Any, take: Any) -> Any:  # noqa: ANN401
    """Map selected sex strings into an Arrow dictionary of ``SEX_CATEGORIES``."""
    import pyarrow as pa
    import pyarrow.compute as pc

    categories = pa.array(SEX_CATEGORIES, type=pa.string())
    taken = column.take(take).cast(pa.string())
    unknown_code = pa.scalar(SEX_CATEGORIES.index("unknown"), type=pa.int32())
    indices = pc.fill_null(pc.index_in(taken, value_set=categories), unknown_code).cast(pa.int8())
    flat = indices.combine_chunks() if isinstance(indices, pa.ChunkedArray) else indices
    assert isinstance(flat, pa.Array)
    return pa.DictionaryArray.from_arrays(flat, categories)


def label(
    cohort_rows: pa.Table,
    outcomes: pa.Table,
    problem: Problem,
    *,
    target_description: str | None = None,
) -> Labelled:
    """Label the cohort rows and apply the population rules in their fixed order.

    Args:
        cohort_rows: The cohort-row table, with the columns of `COHORT_ROW_COLUMNS`.
        outcomes: ``row_id`` and ``days_to_outcome`` (from the index date) of every
            outcome entry of the people in ``cohort_rows``; rows of other ``row_id`` are
            ignored.
        problem: The time-at-risk and the population rules.
        target_description: Replaces the description of the first attrition step, for
            example to say that the cohort was sampled.

    Returns:
        The population, the cohort row of each population row, and the attrition.
    """
    import pyarrow as pa

    n = cohort_rows.num_rows
    row_id, _ = _int_column(cohort_rows, "row_id", 0)
    person, _ = _int_column(cohort_rows, "person_id", 0)
    to_cohort_end, _ = _int_column(cohort_rows, "days_to_cohort_end", 0)
    from_obs_start, in_observation = _int_column(cohort_rows, "days_from_obs_start", -1)
    to_obs_end, has_end = _int_column(cohort_rows, "days_to_obs_end", -1)
    in_observation &= has_end
    index_days, index_valid = _date_days_column(cohort_rows, "index_date")

    tar = problem.time_at_risk
    tar_start = tar.start + (to_cohort_end if tar.start_anchor == "cohort_end" else 0)
    tar_end = tar.end + (to_cohort_end if tar.end_anchor == "cohort_end" else 0)
    tar_start = np.broadcast_to(np.asarray(tar_start, dtype=np.int64), (n,))
    tar_end = np.broadcast_to(np.asarray(tar_end, dtype=np.int64), (n,))
    end_of_follow_up = np.minimum(tar_end, to_obs_end)
    follow_up_complete = in_observation & (to_obs_end >= tar_end)

    # Outcomes, matched to cohort rows by row_id.
    order = _sorted_order(row_id)
    sorted_ids = row_id[order]
    o_row, _ = _int_column(outcomes, "row_id", -1)
    o_day, o_valid = _int_column(outcomes, "days_to_outcome", 0)
    position = np.searchsorted(sorted_ids, o_row)
    position = np.clip(position, 0, max(n - 1, 0))
    matched = o_valid & (n > 0)
    if n > 0:
        matched &= sorted_ids[position] == o_row
    o_index = order[position[matched]] if n > 0 else np.zeros(0, dtype=np.int64)
    o_day = o_day[matched]

    in_tar = (o_day >= tar_start[o_index]) & (o_day <= end_of_follow_up[o_index])
    first_day = np.full(n, _NO_DAY, dtype=np.int64)
    np.minimum.at(first_day, o_index[in_tar], o_day[in_tar])
    outcome = in_observation & (first_day != _NO_DAY)

    # An outcome before the first day at risk removes the entry. The attrition counts the
    # two cases apart: an outcome before the index date is history, an outcome from the
    # index date to the day before the first day at risk is one the model could never
    # predict (design/adr/0014).
    before_risk_start = o_day < tar_start[o_index]
    prior_window = before_risk_start & (o_day < 0)
    if problem.prior_outcome_lookback is not None:
        prior_window &= o_day >= -problem.prior_outcome_lookback
    prior = np.zeros(n, dtype=bool)
    prior[o_index[prior_window]] = True
    before_risk = np.zeros(n, dtype=bool)
    before_risk[o_index[before_risk_start & (o_day >= 0)]] = True

    descriptions = _descriptions(problem)
    if target_description is not None:
        descriptions["target_cohort"] = target_description

    keep = np.ones(n, dtype=bool)
    person_sorted = bool(n <= 1 or np.all(person[1:] >= person[:-1]))
    steps: list[StepCounts] = []

    def record(step: str) -> None:
        _record_step_counts(
            steps,
            step=step,
            description=descriptions[step],
            keep=keep,
            person=person,
            person_sorted=person_sorted,
            outcome=outcome,
        )

    record("target_cohort")
    keep &= in_observation
    record("in_observation")
    if problem.start_date is not None or problem.end_date is not None:
        keep &= _study_period_mask(index_days, index_valid, problem)
        record("study_period")
    if problem.first_entry_only:
        keep = _first_entries(keep, row_id, index_days, person)
    record("first_entry_only")
    keep &= from_obs_start >= problem.min_prior_observation
    record("min_prior_observation")
    if problem.prior_outcome == "exclude":
        keep &= ~prior
    record("prior_outcome")
    if problem.prior_outcome == "exclude":
        keep &= ~before_risk
    record("outcome_before_risk")
    keep &= end_of_follow_up >= tar_start
    record("time_at_risk")
    if problem.incomplete_follow_up == "drop":
        keep &= follow_up_complete
    elif problem.incomplete_follow_up == "drop_non_outcomes":
        keep &= follow_up_complete | outcome
    record("incomplete_follow_up")

    selected = order[np.flatnonzero(keep[order])]
    last_day = np.where(outcome, first_day, end_of_follow_up)
    days_at_risk = last_day - tar_start + 1
    take = pa.array(selected, type=pa.int64())
    population = pa.table(
        [
            pa.array(np.arange(selected.size, dtype=np.int32)),
            pa.array(person[selected], type=pa.int64()),
            cohort_rows.column("index_date").take(take).cast(pa.date32(), safe=False),
            pa.array(outcome[selected], type=pa.bool_()),
            pa.array(
                first_day[selected].astype(np.int32),
                mask=~outcome[selected],
                type=pa.int32(),
            ),
            pa.array(days_at_risk[selected].astype(np.int32), type=pa.int32()),
            pa.array(follow_up_complete[selected], type=pa.bool_()),
            pa.array(from_obs_start[selected].astype(np.int32), type=pa.int32()),
            cohort_rows.column("age").take(take).cast(pa.int16()),
            _encode_sex(cohort_rows.column("sex"), take),
            cohort_rows.column("race").take(take).cast(pa.string()),
            cohort_rows.column("ethnicity").take(take).cast(pa.string()),
        ],
        schema=population_schema(),
    )
    return Labelled(
        population=population,
        cohort_row_ids=row_id[selected].astype(np.int64),
        steps=tuple(steps),
    )


_NEEDS_FOLLOW_UP = "Not applied: it needs the days after the index date, which are not read"


def select_new(
    cohort_rows: pa.Table,
    prior_outcomes: pa.Table | None,
    problem: Problem,
) -> Labelled:
    """Apply the population rules that need no follow-up, for people whose outcome is not known.

    The rules run in the order of `label`: in observation, first entry only,
    minimum prior observation and, when ``prior_outcomes`` is given, the prior-outcome
    rule. The rules that need the days after the index date (an outcome before the first
    day at risk, a day at risk, complete follow-up) are listed with nobody removed and a
    description that says they were not applied. Outcomes are not known, so every
    ``outcomes`` count is ``None`` and the population's ``outcome``, ``days_to_outcome``,
    ``days_at_risk`` and ``follow_up_complete`` are null.

    Args:
        cohort_rows: The cohort-row table, with the columns of `COHORT_ROW_COLUMNS`.
        prior_outcomes: ``row_id`` and ``days_to_outcome`` of the outcome entries before
            each index date (`prior_outcomes_sql`), or ``None`` when no outcome
            cohort was given. Entries on or after the index date are ignored.
        problem: The population rules.

    Returns:
        The population, the cohort row of each population row, and the attrition.
    """
    import pyarrow as pa

    n = cohort_rows.num_rows
    row_id, _ = _int_column(cohort_rows, "row_id", 0)
    person, _ = _int_column(cohort_rows, "person_id", 0)
    from_obs_start, in_observation = _int_column(cohort_rows, "days_from_obs_start", -1)
    _, has_end = _int_column(cohort_rows, "days_to_obs_end", -1)
    in_observation &= has_end
    index_days, index_valid = _date_days_column(cohort_rows, "index_date")

    order = _sorted_order(row_id)
    prior = np.zeros(n, dtype=bool)
    if prior_outcomes is not None and n:
        o_row, _ = _int_column(prior_outcomes, "row_id", -1)
        o_day, o_valid = _int_column(prior_outcomes, "days_to_outcome", 0)
        position = np.clip(np.searchsorted(row_id[order], o_row), 0, n - 1)
        hit = o_valid & (row_id[order][position] == o_row) & (o_day < 0)
        if problem.prior_outcome_lookback is not None:
            hit &= o_day >= -problem.prior_outcome_lookback
        prior[order[position[hit]]] = True

    descriptions = _descriptions(problem)
    if prior_outcomes is None:
        descriptions["prior_outcome"] = (
            "Not applied: no outcome cohort was given, so people who already had the "
            "outcome are kept"
        )
    for step in ("outcome_before_risk", "time_at_risk", "incomplete_follow_up"):
        descriptions[step] = _NEEDS_FOLLOW_UP

    keep = np.ones(n, dtype=bool)
    person_sorted = bool(n <= 1 or np.all(person[1:] >= person[:-1]))
    steps: list[StepCounts] = []

    def record(step: str) -> None:
        _record_step_counts(
            steps,
            step=step,
            description=descriptions[step],
            keep=keep,
            person=person,
            person_sorted=person_sorted,
            outcome=None,
        )

    record("target_cohort")
    keep &= in_observation
    record("in_observation")
    if problem.start_date is not None or problem.end_date is not None:
        keep &= _study_period_mask(index_days, index_valid, problem)
        record("study_period")
    if problem.first_entry_only:
        keep = _first_entries(keep, row_id, index_days, person)
    record("first_entry_only")
    keep &= from_obs_start >= problem.min_prior_observation
    record("min_prior_observation")
    if prior_outcomes is not None and problem.prior_outcome == "exclude":
        keep &= ~prior
    for step in STEPS[4:]:
        record(step)

    selected = order[np.flatnonzero(keep[order])]
    take = pa.array(selected, type=pa.int64())
    size = selected.size
    population = pa.table(
        [
            pa.array(np.arange(size, dtype=np.int32)),
            pa.array(person[selected], type=pa.int64()),
            cohort_rows.column("index_date").take(take).cast(pa.date32(), safe=False),
            pa.nulls(size, pa.bool_()),
            pa.nulls(size, pa.int32()),
            pa.nulls(size, pa.int32()),
            pa.nulls(size, pa.bool_()),
            pa.array(from_obs_start[selected].astype(np.int32), type=pa.int32()),
            cohort_rows.column("age").take(take).cast(pa.int16()),
            _encode_sex(cohort_rows.column("sex"), take),
            cohort_rows.column("race").take(take).cast(pa.string()),
            cohort_rows.column("ethnicity").take(take).cast(pa.string()),
        ],
        schema=population_schema(),
    )
    return Labelled(
        population=population,
        cohort_row_ids=row_id[selected].astype(np.int64),
        steps=tuple(steps),
    )
