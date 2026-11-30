"""Per-step seeds and the person hash."""

from __future__ import annotations

import numpy as np

from prognos._db.population import sample_persons
from prognos._seeds import derive_seed, hash_ids


def test_steps_get_different_seeds() -> None:
    names = ["split", "extract.sample", "fit.fold_0.preprocessing", "fit.fold_0.estimator"]
    assert len({derive_seed(0, name) for name in names}) == len(names)


def test_hash_does_not_depend_on_order() -> None:
    ids = np.array([5, 3, 9, 1], dtype=np.int64)
    order = np.array([2, 0, 3, 1])
    assert np.array_equal(hash_ids(ids, 11)[order], hash_ids(ids[order], 11))


def test_sampling_keeps_the_people_with_the_smallest_hashes() -> None:
    # One SplitMix64 for the split and for sampling: sample_persons must agree with hash_ids.
    ids = np.arange(1, 500, dtype=np.int64)
    chosen = sample_persons(ids, 50, 123)
    expected = np.sort(ids[np.lexsort((ids, hash_ids(ids, 123)))[:50]])
    assert np.array_equal(chosen, expected)
