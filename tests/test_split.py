from __future__ import annotations

import datetime as dt

import numpy as np
import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from prognos._errors import DataError, SpecError
from prognos._seeds import hash_uniform
from prognos._split import Partition, Split, _partition


def _population(seed: int, n_persons: int, outcome_rate: float, max_entries: int = 3) -> pa.Table:
    rng = np.random.default_rng(seed)
    persons = rng.choice(10**9, n_persons, replace=False) + 10**10
    entries = rng.integers(1, max_entries + 1, n_persons)
    person = np.repeat(persons, entries)
    n = person.size
    order = rng.permutation(n)
    start = dt.date(2010, 1, 1)
    days = rng.integers(0, 3000, n)
    return pa.table(
        {
            "row_id": pa.array(np.arange(n), pa.int32()),
            "person_id": pa.array(person[order], pa.int64()),
            "index_date": pa.array([start + dt.timedelta(days=int(d)) for d in days], pa.date32()),
            "outcome": pa.array(rng.random(n) < outcome_rate),
        }
    )


def _check(partition: Partition, population: pa.Table, n_folds: int) -> None:
    table = partition.to_arrow()
    assert sorted(table["row_id"].to_pylist()) == sorted(population["row_id"].to_pylist())
    used = table.filter(pa.compute.not_equal(table["part"], "unused"))
    parts: dict[int, set[str]] = {}
    for person, part in zip(used["person_id"].to_pylist(), used["part"].to_pylist(), strict=True):
        parts.setdefault(person, set()).add(part)
    assert all(len(p) == 1 for p in parts.values())
    assert partition.n_folds == n_folds
    outcome = dict(
        zip(population["row_id"].to_pylist(), population["outcome"].to_pylist(), strict=True)
    )
    folds = [partition.fold(i) for i in range(n_folds)]
    for fold in folds:
        assert any(outcome[int(r)] for r in fold)
    counted = np.concatenate([partition.test, *folds])
    assert np.unique(counted).size == counted.size
    assert sorted(partition.train.tolist()) == sorted(np.concatenate(folds).tolist())


splits = st.builds(
    Split,
    test_fraction=st.sampled_from([0.0, 0.2, 0.25, 0.5]),
    folds=st.integers(2, 5),
    method=st.sampled_from(["random", "temporal"]),
    stratify=st.booleans(),
)


@settings(max_examples=80, deadline=None)
@given(
    seed=st.integers(0, 2**31),
    n_persons=st.integers(1, 120),
    rate=st.sampled_from([0.0, 0.05, 0.3]),
    spec=splits,
    split_seed=st.integers(0, 1000),
)
def test_split_keeps_each_person_in_one_part_and_is_deterministic(
    seed: int, n_persons: int, rate: float, spec: Split, split_seed: int
) -> None:
    population = _population(seed, n_persons, rate)
    try:
        partition = _partition(population, spec, seed=split_seed, tar_end=365)
    except DataError as error:
        assert "no outcomes" in str(error)
        return
    _check(partition, population, spec.folds)
    again = _partition(population, spec, seed=split_seed, tar_end=365)
    assert again.to_arrow().equals(partition.to_arrow())


def test_split_stratified_keeps_the_outcome_share_in_every_part() -> None:
    population = _population(1, 4000, 0.1, max_entries=1)
    partition = _partition(population, Split(), seed=3, tar_end=365)
    outcome = np.asarray(population["outcome"].to_numpy(zero_copy_only=False))
    rate = outcome.mean()
    for part in [partition.test, *(partition.fold(i) for i in range(3))]:
        assert abs(outcome[part].mean() - rate) < 0.005
    assert abs(partition.test.size / 4000 - 0.25) < 0.001


def test_split_unstratified_keeps_the_same_test_people_across_populations() -> None:
    population = _population(2, 3000, 0.2)
    spec = Split(stratify=False)
    full = _partition(population, spec, seed=5, tar_end=365)
    half = population.slice(0, 1500)
    variant = _partition(half, spec, seed=5, tar_end=365)
    test_full = set(
        full.to_arrow()
        .filter(pa.compute.equal(full.to_arrow()["part"], "test"))["person_id"]
        .to_pylist()
    )
    test_half = set(
        variant.to_arrow()
        .filter(pa.compute.equal(variant.to_arrow()["part"], "test"))["person_id"]
        .to_pylist()
    )
    assert test_half <= test_full
    other = _partition(population, spec, seed=6, tar_end=365)
    assert not other.to_arrow().equals(full.to_arrow())


def test_hash_uniform_is_roughly_uniform() -> None:
    u = hash_uniform(np.arange(100_000, dtype=np.int64), 17)
    assert 0 <= u.min() and u.max() < 1
    np.testing.assert_allclose(np.histogram(u, bins=10, range=(0, 1))[0] / 100_000, 0.1, atol=0.01)


def test_split_temporal_tests_the_latest_people_and_leaves_out_the_gap() -> None:
    population = _population(4, 2000, 0.3)
    partition = _partition(population, Split(method="temporal", gap_days=100), seed=0, tar_end=365)
    table = partition.to_arrow()  # sorted by row_id, which is the population's row order
    days = pa.compute.cast(population["index_date"], pa.int32()).to_numpy()
    part = np.array(table["part"].to_pylist())
    person = table["person_id"].to_numpy()
    test_people = np.unique(person[part == "test"])
    latest = {p: days[person == p].max() for p in np.unique(person)}
    cutoff = min(latest[p] for p in test_people)
    train_latest = [latest[p] for p in np.unique(person[~np.isin(person, test_people)])]
    assert max(train_latest) <= cutoff
    assert np.all(days[np.char.startswith(part, "fold")] + 100 < cutoff)
    assert np.all(days[part == "test"] >= cutoff)
    training_people = set(person[np.char.startswith(part, "fold")].tolist())
    unused = part == "unused"
    in_training = np.array([p in training_people for p in person])
    assert np.all(days[unused & in_training] + 100 >= cutoff)
    assert np.all(days[unused & np.isin(person, test_people)] < cutoff)
    assert (part == "unused").any()


@settings(max_examples=100, deadline=None)
@given(
    seed=st.integers(0, 2**31),
    n_persons=st.integers(2, 80),
    test_fraction=st.sampled_from([0.1, 0.25, 0.5]),
    gap=st.one_of(st.none(), st.integers(0, 400)),
    stratify=st.booleans(),
)
def test_temporal_test_set_holds_only_entries_from_the_split_date_on(
    seed: int, n_persons: int, test_fraction: float, gap: int | None, stratify: bool
) -> None:
    population = _population(seed, n_persons, 0.4, max_entries=4)
    spec = Split(method="temporal", test_fraction=test_fraction, gap_days=gap, stratify=stratify)
    try:
        partition = _partition(population, spec, seed=seed % 1000, tar_end=365)
    except DataError as error:
        assert "no outcomes" in str(error)
        return
    _check(partition, population, spec.folds)
    table = partition.to_arrow()
    part = np.array(table["part"].to_pylist())
    person = table["person_id"].to_numpy()
    days = pa.compute.cast(population["index_date"], pa.int32()).to_numpy()
    if not (part == "test").any():
        return
    test_people = set(person[part == "test"].tolist())
    # The split date: the earliest latest index date among the test people.
    cutoff = min(int(days[person == p].max()) for p in test_people)
    is_test_person = np.isin(person, list(test_people))
    assert np.all(days[part == "test"] >= cutoff)
    assert np.all(part[is_test_person & (days < cutoff)] == "unused")
    assert np.all(part[is_test_person & (days >= cutoff)] == "test")
    used_gap = 365 if gap is None else gap
    trained = np.char.startswith(part, "fold")
    assert np.all(days[trained] + used_gap < cutoff)
    assert np.all(part[~is_test_person & (days + used_gap >= cutoff)] == "unused")


def test_split_raises_when_a_fold_has_no_outcomes() -> None:
    population = _population(5, 50, 0.0)
    with pytest.raises(DataError, match="no outcomes"):
        _partition(population, Split(), seed=0, tar_end=365)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"test_fraction": 1.0},
        {"test_fraction": -0.1},
        {"test_fraction": True},
        {"folds": 1},
        {"folds": 2.0},
        {"method": "sorted"},
        {"gap_days": 10},
        {"method": "temporal", "gap_days": -1},
        {"stratify": 1},
    ],
)
def test_split_rejects_values_out_of_range(kwargs: dict[str, object]) -> None:
    with pytest.raises(SpecError):
        Split(**kwargs)  # type: ignore[arg-type]


def test_partition_from_arrow_rejects_a_person_in_two_parts() -> None:
    table = pa.table(
        {"row_id": [0, 1, 2], "person_id": [7, 7, 8], "part": ["test", "fold_0", "fold_0"]}
    )
    with pytest.raises(DataError, match="more than one part"):
        Partition.from_arrow(table)


def test_partition_from_arrow_checks_columns_parts_and_fold_numbers() -> None:
    with pytest.raises(DataError, match="lacks the columns"):
        Partition.from_arrow(pa.table({"row_id": [0], "part": ["test"]}))
    with pytest.raises(DataError, match="not 'test'"):
        Partition.from_arrow(pa.table({"row_id": [0], "person_id": [1], "part": ["fold_x"]}))
    with pytest.raises(DataError, match="without gaps"):
        Partition.from_arrow(pa.table({"row_id": [0], "person_id": [1], "part": ["fold_1"]}))
    with pytest.raises(DataError, match="more than once"):
        Partition.from_arrow(
            pa.table({"row_id": [0, 0], "person_id": [1, 2], "part": ["test", "test"]})
        )


def test_partition_from_arrow_refuses_a_missing_person_id() -> None:
    table = pa.table(
        {
            "row_id": pa.array([0, 1], pa.int64()),
            "person_id": pa.array([7, None], pa.int64()),
            "part": ["test", "fold_0"],
        }
    )
    with pytest.raises(DataError, match="missing values in \\['person_id'\\]"):
        Partition.from_arrow(table)
    with pytest.raises(DataError, match="missing values in \\['part'\\]"):
        Partition.from_arrow(
            pa.table({"row_id": [0, 1], "person_id": [7, 8], "part": ["test", None]})
        )


def test_partition_from_arrow_round_trips_and_allows_unused_entries_of_a_person() -> None:
    table = pa.table(
        {
            "row_id": pa.array([3, 0, 1, 2], pa.int64()),
            "person_id": pa.array([9, 7, 7, 8], pa.int64()),
            "part": ["test", "fold_1", "unused", "fold_0"],
        }
    )
    partition = Partition.from_arrow(table)
    assert partition.n_folds == 2
    np.testing.assert_array_equal(partition.test, [3])
    np.testing.assert_array_equal(partition.train, [0, 2])
    np.testing.assert_array_equal(partition.fold(1), [0])
    with pytest.raises(SpecError):
        partition.fold(2)
    with pytest.raises(ValueError, match="read-only"):
        partition.test[0] = 1
    assert Partition.from_arrow(partition.to_arrow()).to_arrow().equals(partition.to_arrow())
