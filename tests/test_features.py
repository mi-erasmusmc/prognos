from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
from scipy.sparse import csr_matrix

from prognos._errors import DataError
from prognos.extend import Features


def _reference(ids: list[int], binary: list[bool] | None = None) -> pa.Table:
    columns: dict[str, object] = {"covariate_id": pa.array(ids, pa.int64())}
    if binary is not None:
        columns["is_binary"] = binary
    return pa.table(columns)


def test_features_from_arrow_orders_rows_by_row_id_and_columns_by_reference() -> None:
    table = pa.table(
        {"row_id": [7, 3, 7, 3], "covariate_id": [20, 10, 10, 10], "value": [2.0, 1.0, 1.0, 1.0]}
    )
    features = Features.from_arrow(table, _reference([20, 10, 30], [False, True, False]))
    assert features.shape == (2, 3)
    assert features.n_rows == 2
    np.testing.assert_array_equal(features.row_ids, [3, 7])
    np.testing.assert_array_equal(features.to_csr().toarray(), [[0, 1, 0], [2, 1, 0]])


def test_features_to_arrow_round_trips_through_from_arrow() -> None:
    matrix = csr_matrix(np.array([[0.0, 1.5], [2.0, 0.0], [0.0, 0.0]]))
    reference = _reference([11, 12])
    features = Features.from_csr(matrix, reference, row_ids=np.array([5, 6, 9]))
    table = features.to_arrow()
    assert table.column_names == ["row_id", "covariate_id", "value", "day_offset"]
    assert table["row_id"].to_pylist() == [5, 6]
    assert table["covariate_id"].to_pylist() == [12, 11]
    back = Features.from_arrow(table, reference)
    np.testing.assert_array_equal(back.to_csr().toarray(), matrix.toarray()[:2])


def test_features_cannot_be_changed_through_returned_arrays() -> None:
    matrix = csr_matrix(np.array([[1.0, 0.0], [0.0, 3.0]]))
    features = Features.from_csr(matrix, _reference([1, 2]), row_ids=np.array([0, 1]))
    matrix.data[:] = 99.0
    out = features.to_csr()
    with pytest.raises(ValueError, match="read-only"):
        out.data[0] = 5.0
    with pytest.raises(ValueError, match="read-only"):
        features.row_ids[0] = 5
    np.testing.assert_array_equal(features.to_csr().toarray(), [[1.0, 0.0], [0.0, 3.0]])


def test_features_from_csr_defaults_row_ids_and_rejects_bad_shapes() -> None:
    matrix = csr_matrix(np.eye(2))
    np.testing.assert_array_equal(Features.from_csr(matrix, _reference([1, 2])).row_ids, [0, 1])
    with pytest.raises(DataError, match="numbers of covariates"):
        Features.from_csr(matrix, _reference([1]))
    with pytest.raises(DataError, match="numbers of rows"):
        Features.from_csr(matrix, _reference([1, 2]), row_ids=np.array([1]))
    with pytest.raises(DataError, match="covariate_id column"):
        Features.from_csr(matrix, pa.table({"name": ["a", "b"]}))


def test_features_from_arrow_rejects_unknown_covariates_and_missing_columns() -> None:
    table = pa.table({"row_id": [1], "covariate_id": [99], "value": [1.0]})
    with pytest.raises(DataError, match="not in the reference"):
        Features.from_arrow(table, _reference([1]))
    with pytest.raises(DataError, match="lacks the columns"):
        Features.from_arrow(table.drop_columns(["value"]), _reference([99]))


def test_to_arrow_keeps_a_stored_zero_of_a_covariate_whose_absence_means_missing() -> None:
    # A measured value of exactly 0 is not the same as no measurement.
    matrix = csr_matrix(
        (np.array([0.0, 0.0, 2.5]), np.array([0, 1, 1]), np.array([0, 2, 3])), shape=(2, 2)
    )
    reference = pa.table(
        {"covariate_id": pa.array([7, 8], pa.int64()), "missing_means_zero": [True, False]}
    )
    table = Features.from_csr(matrix, reference).to_arrow()
    assert list(zip(*[table.column(c).to_pylist() for c in ("row_id", "covariate_id", "value")],
                    strict=True)) == [(0, 8, 0.0), (1, 8, 2.5)]  # fmt: skip
