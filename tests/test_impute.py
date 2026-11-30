"""Impute: fills numeric covariates whose absence is not a zero."""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
from scipy.sparse import csr_matrix

from prognos._db.covariates import reference_schema
from prognos.extend import Features, TrainingData
from prognos.preprocessing import Impute, Normalize, RemoveRareCovariates, RemoveRedundantCovariates

BINARY, COUNT, LAB, COMPLETE = 11, 22, 33, 44


def _reference() -> pa.Table:
    def row(covariate_id: int, name: str, binary: bool, means_zero: bool) -> dict[str, object]:
        return {
            "covariate_id": covariate_id,
            "name": name,
            "analysis": "test",
            "concept_id": covariate_id,
            "unit_concept_id": None,
            "value_concept_id": None,
            "window_start": -365,
            "window_end": -1,
            "is_binary": binary,
            "missing_means_zero": means_zero,
        }

    rows = [
        row(BINARY, "condition", True, True),
        row(COUNT, "visit count", False, True),
        row(LAB, "creatinine", False, False),
        row(COMPLETE, "age", False, False),
    ]
    return pa.Table.from_pylist(rows, reference_schema())


def _features(lab: list[float], row_start: int = 0) -> Features:
    n = len(lab)
    dense = np.zeros((n, 4))
    dense[:, 0] = np.arange(n) % 2
    dense[:, 1] = np.arange(n) % 3
    dense[:, 2] = lab
    dense[:, 3] = 40 + np.arange(n)
    return Features.from_csr(
        csr_matrix(dense), _reference(), row_ids=np.arange(n, dtype=np.int64) + row_start
    )


def _training(features: Features) -> TrainingData:
    n = features.n_rows
    return TrainingData(
        features=features,
        outcome=np.zeros(n, dtype=np.bool_),
        days_at_risk=np.ones(n, dtype=np.int64),
        validation=None,
        seed=0,
        threads=1,
    )


def _dense(features: Features) -> dict[int, list[float]]:
    ids = features.reference.column("covariate_id").to_pylist()
    matrix = features.to_csr().toarray()
    return {covariate_id: matrix[:, j].tolist() for j, covariate_id in enumerate(ids)}


def test_absent_values_are_filled_with_the_training_median() -> None:
    features = _features([1.0, 0.0, 3.0, 0.0, 8.0])
    out = _dense(Impute().fit(_training(features)).transform(features))
    assert out[LAB] == [1.0, 3.0, 3.0, 3.0, 8.0]


def test_the_mean_can_be_used_instead() -> None:
    features = _features([1.0, 0.0, 3.0, 0.0, 8.0])
    out = _dense(Impute(method="mean").fit(_training(features)).transform(features))
    assert out[LAB] == [1.0, 4.0, 3.0, 4.0, 8.0]


def test_covariates_whose_absence_means_zero_are_left_alone() -> None:
    features = _features([1.0, 0.0, 3.0, 0.0, 8.0])
    before = _dense(features)
    after = _dense(Impute().fit(_training(features)).transform(features))
    assert after[BINARY] == before[BINARY]
    assert after[COUNT] == before[COUNT]
    assert after[COMPLETE] == before[COMPLETE]


def test_an_indicator_marks_the_rows_that_were_filled() -> None:
    features = _features([1.0, 0.0, 3.0, 0.0, 8.0])
    out = Impute().fit(_training(features)).transform(features)
    names = out.reference.column("name").to_pylist()
    assert names == ["condition", "visit count", "creatinine", "age", "missing: creatinine"]
    indicator = out.reference.to_pylist()[-1]
    assert indicator["is_binary"] is True
    assert indicator["missing_means_zero"] is True
    assert _dense(out)[indicator["covariate_id"]] == [0.0, 1.0, 0.0, 1.0, 0.0]


def test_no_indicator_without_add_indicator_or_without_absent_training_values() -> None:
    features = _features([1.0, 0.0, 3.0, 0.0, 8.0])
    plain = Impute(add_indicator=False).fit(_training(features)).transform(features)
    assert plain.shape[1] == 4
    complete = _features([1.0, 2.0, 3.0, 4.0, 8.0])
    assert Impute().fit(_training(complete)).transform(complete).shape[1] == 4


def test_new_rows_are_filled_with_the_value_learned_in_training() -> None:
    fitted = Impute().fit(_training(_features([1.0, 0.0, 3.0, 0.0, 8.0])))
    new = _features([0.0, 100.0, 0.0], row_start=50)
    out = _dense(fitted.transform(new))
    assert out[LAB] == [3.0, 100.0, 3.0]
    assert fitted.state()["values"][0] == 3.0


def test_state_round_trips_through_json() -> None:
    features = _features([1.0, 0.0, 3.0, 0.0, 8.0])
    step = Impute()
    fitted = step.fit(_training(features))
    rebuilt = step.load_fitted(json.loads(json.dumps(fitted.state())))
    first, second = fitted.transform(features), rebuilt.transform(features)
    assert _dense(first) == _dense(second)
    assert first.reference.equals(second.reference)


# --- A measurement recorded as exactly 0 is present ------------------------------------


def _with_stored_zeros(lab: list[float | None]) -> Features:
    """Features whose creatinine is absent where ``None`` and stored where 0.0."""
    base = _features([0.0 if v is None else v for v in lab]).to_csr().tocoo()
    zeros = [i for i, v in enumerate(lab) if v == 0.0]
    matrix = csr_matrix(
        (
            np.concatenate([base.data, np.zeros(len(zeros))]),
            (
                np.concatenate([base.row, zeros]),
                np.concatenate([base.col, np.full(len(zeros), 2)]),
            ),
        ),
        shape=base.shape,
    )
    return Features.from_csr(matrix, _reference(), row_ids=np.arange(len(lab), dtype=np.int64))


def _stored_rows(features: Features, covariate_id: int) -> list[int]:
    ids = features.reference.column("covariate_id").to_pylist()
    column = features.to_csr().tocsc()[:, ids.index(covariate_id)]
    return sorted(column.indices.tolist())


def test_a_stored_zero_is_not_imputed_and_counts_towards_the_value() -> None:
    features = _with_stored_zeros([0.0, None, 4.0, None, 0.0])
    assert _stored_rows(features, LAB) == [0, 2, 4]
    out = Impute().fit(_training(features)).transform(features)
    # The median of the recorded values 0, 4, 0 is 0; only the absent rows 1 and 3 are filled.
    assert _dense(out)[LAB] == [0.0, 0.0, 4.0, 0.0, 0.0]
    indicator = out.reference.column("covariate_id").to_pylist()[-1]
    assert _dense(out)[indicator] == [0.0, 1.0, 0.0, 1.0, 0.0]
    mean = Impute(method="mean").fit(_training(features)).transform(features)
    assert _dense(mean)[LAB] == [0.0, 4 / 3, 4.0, 4 / 3, 0.0]
    # The recorded zeros stay stored entries; nothing eliminates them.
    assert _stored_rows(mean, LAB) == [0, 1, 2, 3, 4]
    assert mean.to_csr().nnz >= features.to_csr().nnz


def test_remove_rare_counts_a_stored_zero_as_present() -> None:
    features = _with_stored_zeros([0.0, 0.0, 0.0, None, None])
    kept = RemoveRareCovariates(min_fraction=0.5).fit(_training(features)).transform(features)
    assert LAB in kept.reference.column("covariate_id").to_pylist()
    assert _stored_rows(kept, LAB) == [0, 1, 2]
    absent = _with_stored_zeros([5.0, None, None, None, None])
    dropped = RemoveRareCovariates(min_fraction=0.5).fit(_training(absent)).transform(absent)
    assert LAB not in dropped.reference.column("covariate_id").to_pylist()


def test_normalize_keeps_stored_zeros() -> None:
    features = _with_stored_zeros([0.0, None, 4.0, None, 0.0])
    out = Normalize().fit(_training(features)).transform(features)
    assert _dense(out)[LAB] == [0.0, 0.0, 1.0, 0.0, 0.0]
    assert _stored_rows(out, LAB) == [0, 2, 4]


def test_remove_redundant_keeps_a_covariate_recorded_as_zero_in_some_rows() -> None:
    # Recorded as 0 in some rows and absent in the others: whether it was measured varies.
    features = _with_stored_zeros([0.0, None, 0.0, None, None])
    out = RemoveRedundantCovariates().fit(_training(features)).transform(features)
    assert LAB in out.reference.column("covariate_id").to_pylist()
    assert _stored_rows(out, LAB) == [0, 2]
    everywhere = _with_stored_zeros([0.0] * 5)
    out = RemoveRedundantCovariates().fit(_training(everywhere)).transform(everywhere)
    assert LAB not in out.reference.column("covariate_id").to_pylist()
