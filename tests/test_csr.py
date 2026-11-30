from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix

from prognos._engine import csr as csr_module
from prognos._engine.csr import csr_from_parquet, csr_from_table
from prognos._errors import DataError


def _long(rng: np.random.Generator, n: int, n_rows: int, n_cols: int) -> pa.Table:
    rows = rng.integers(0, n_rows, n)
    cols = rng.integers(0, n_cols, n) * 7 + 3
    values = rng.integers(1, 4, n).astype(np.float64)
    order = np.lexsort((cols, rows))
    return pa.table(
        {
            "row_id": pa.array(rows[order], pa.int32()),
            "covariate_id": pa.array(cols[order], pa.int64()),
            "value": pa.array(values[order], pa.float32()),
            "day_offset": pa.nulls(n, pa.int32()),
        }
    )


def _expected(
    table: pa.Table,
    row_ids: NDArray[np.int64],
    covariate_ids: NDArray[np.int64],
    binary: NDArray[np.bool_],
) -> NDArray[np.float64]:
    row_pos = {int(r): i for i, r in enumerate(row_ids)}
    col_pos = {int(c): j for j, c in enumerate(covariate_ids)}
    rows, cols, vals = [], [], []
    for r, c, v in zip(
        table["row_id"].to_pylist(),
        table["covariate_id"].to_pylist(),
        table["value"].to_pylist(),
        strict=True,
    ):
        if r in row_pos and c in col_pos:
            rows.append(row_pos[r])
            cols.append(col_pos[c])
            vals.append(v)
    shape = (len(row_ids), len(covariate_ids))
    summed = coo_matrix((vals, (rows, cols)), shape=shape).toarray()
    counts = coo_matrix((np.ones(len(vals)), (rows, cols)), shape=shape).toarray()
    nonzero = np.array([v != 0 for v in vals], dtype=np.float64)
    present = coo_matrix((nonzero, (rows, cols)), shape=shape).toarray() > 0
    repeated = counts[:, binary] > 1
    summed[:, binary] = np.where(repeated, present[:, binary].astype(float), summed[:, binary])
    return summed


def _assert_canonical(matrix: csr_matrix) -> None:
    assert matrix.dtype == np.float64
    assert matrix.indices.dtype == np.int32
    assert matrix.indptr.dtype == np.int32
    copy = matrix.copy()
    copy.sum_duplicates()
    assert copy.nnz == matrix.nnz
    assert matrix.has_sorted_indices


@settings(max_examples=60, deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    n=st.integers(0, 200),
    shuffle_rows=st.booleans(),
    shuffle_cols=st.booleans(),
)
def test_csr_from_table_matches_scipy_with_dropped_and_empty_rows(
    seed: int, n: int, shuffle_rows: bool, shuffle_cols: bool
) -> None:
    rng = np.random.default_rng(seed)
    table = _long(rng, n, 15, 10)
    # Keep some rows (and add rows with no records); keep some covariates.
    row_ids = np.r_[rng.choice(15, 10, replace=False), [100, 101]].astype(np.int64)
    covariate_ids = (rng.choice(10, 7, replace=False) * 7 + 3).astype(np.int64)
    if not shuffle_rows:
        row_ids.sort()
    if not shuffle_cols:
        covariate_ids.sort()
    binary = rng.random(7) < 0.5
    result = csr_from_table(table, row_ids=row_ids, covariate_ids=covariate_ids, binary=binary)
    _assert_canonical(result)
    np.testing.assert_array_equal(
        result.toarray(), _expected(table, row_ids, covariate_ids, binary)
    )


def test_csr_duplicates_are_summed_unless_binary() -> None:
    table = pa.table(
        {"row_id": [0, 0, 0, 0, 1], "covariate_id": [5, 5, 6, 6, 6], "value": [1.0, 1.0, 2, 3, 4]}
    )
    ids = np.array([0, 1], dtype=np.int64)
    cov = np.array([5, 6], dtype=np.int64)
    summed = csr_from_table(table, row_ids=ids, covariate_ids=cov)
    np.testing.assert_array_equal(summed.toarray(), [[2.0, 5.0], [0.0, 4.0]])
    mixed = csr_from_table(table, row_ids=ids, covariate_ids=cov, binary=np.array([True, False]))
    np.testing.assert_array_equal(mixed.toarray(), [[1.0, 5.0], [0.0, 4.0]])


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), batch_rows=st.integers(1, 17))
def test_csr_from_parquet_streamed_equals_table_and_single_batch(
    tmp_path_factory: pytest.TempPathFactory, seed: int, batch_rows: int
) -> None:
    rng = np.random.default_rng(seed)
    table = _long(rng, 120, 20, 12)
    path = tmp_path_factory.mktemp("csr") / "covariates.parquet"
    pq.write_table(table, path, row_group_size=13)
    row_ids = rng.permutation(np.arange(-2, 22)).astype(np.int64)
    covariate_ids = (np.arange(12) * 7 + 3).astype(np.int64)
    binary = rng.random(12) < 0.5
    kwargs = {"row_ids": row_ids, "covariate_ids": covariate_ids, "binary": binary}
    from_table = csr_from_table(table, **kwargs)
    streamed = csr_from_parquet(path, batch_rows=batch_rows, **kwargs)
    single = csr_from_parquet(path, batch_rows=10_000, **kwargs)
    for other in (streamed, single):
        _assert_canonical(other)
        np.testing.assert_array_equal(other.indptr, from_table.indptr)
        np.testing.assert_array_equal(other.indices, from_table.indices)
        np.testing.assert_array_equal(other.data, from_table.data)


def test_csr_with_no_rows_or_columns_is_empty() -> None:
    table = pa.table({"row_id": [1], "covariate_id": [2], "value": [1.0]})
    empty = np.array([], dtype=np.int64)
    assert csr_from_table(table, row_ids=empty, covariate_ids=empty).shape == (0, 0)
    result = csr_from_table(table, row_ids=np.array([1]), covariate_ids=empty)
    assert result.shape == (1, 0)
    assert result.nnz == 0


def test_csr_rejects_missing_columns_and_duplicate_ids(tmp_path: Path) -> None:
    table = pa.table({"row_id": [1], "covariate_id": [2]})
    with pytest.raises(DataError, match="value"):
        csr_from_table(table, row_ids=np.array([1]), covariate_ids=np.array([2]))
    path = tmp_path / "c.parquet"
    pq.write_table(table, path)
    with pytest.raises(DataError, match="value"):
        csr_from_parquet(path, row_ids=np.array([1]), covariate_ids=np.array([2]))
    full = pa.table({"row_id": [1], "covariate_id": [2], "value": [1.0]})
    with pytest.raises(DataError, match="duplicates"):
        csr_from_table(full, row_ids=np.array([1, 1]), covariate_ids=np.array([2]))
    with pytest.raises(DataError, match="binary"):
        csr_from_table(
            full, row_ids=np.array([1]), covariate_ids=np.array([2]), binary=np.array([True, False])
        )


def test_csr_rejects_more_non_zeros_than_a_matrix_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(csr_module, "_MAX_NNZ", 2)
    table = pa.table({"row_id": [0, 0, 1], "covariate_id": [1, 2, 1], "value": [1.0, 1, 1]})
    with pytest.raises(DataError, match="non-zeros"):
        csr_from_table(table, row_ids=np.array([0, 1]), covariate_ids=np.array([1, 2]))


def _stored(matrix: csr_matrix) -> set[tuple[int, int]]:
    """The (row, column) of every stored entry, zeros included."""
    rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    return set(zip(rows.tolist(), matrix.indices.tolist(), strict=True))


def _both_builders(
    table: pa.Table,
    tmp_path: Path,
    *,
    row_ids: NDArray[np.int64],
    covariate_ids: NDArray[np.int64],
    binary: NDArray[np.bool_],
) -> list[csr_matrix]:
    """The matrix from the table, and from the same records streamed from Parquet."""
    path = tmp_path / "covariates.parquet"
    pq.write_table(table, path, row_group_size=7)
    ids = {"row_ids": row_ids, "covariate_ids": covariate_ids, "binary": binary}
    return [csr_from_table(table, **ids), csr_from_parquet(path, batch_rows=5, **ids)]


# One event: (row, concept, day offset). Concepts are few so that repeats are common.
_events = st.lists(
    st.tuples(st.integers(0, 5), st.integers(0, 3), st.integers(-30, -1)), max_size=60
)


@settings(max_examples=60, deadline=None)
@given(events=_events, sort=st.booleans())
def test_an_event_on_several_days_is_present_once(
    tmp_path_factory: pytest.TempPathFactory, events: list[tuple[int, int, int]], sort: bool
) -> None:
    # Events give one record per day; a model that does not use time sees presence.
    if sort:
        events = sorted(events)
    table = pa.table(
        {
            "row_id": pa.array([e[0] for e in events], pa.int32()),
            "covariate_id": pa.array([100 + e[1] for e in events], pa.int64()),
            "value": pa.array([1.0] * len(events), pa.float32()),
            "day_offset": pa.array([e[2] for e in events], pa.int32()),
        }
    )
    row_ids = np.arange(6, dtype=np.int64)
    covariate_ids = np.arange(100, 104, dtype=np.int64)
    expected = np.zeros((6, 4))
    for row, concept, _ in events:
        expected[row, concept] = 1.0
    for matrix in _both_builders(
        table,
        tmp_path_factory.mktemp("events"),
        row_ids=row_ids,
        covariate_ids=covariate_ids,
        binary=np.ones(4, dtype=np.bool_),
    ):
        _assert_canonical(matrix)
        assert matrix.nnz == len({(e[0], e[1]) for e in events}), "no duplicate column index"
        assert set(matrix.data.tolist()) <= {1.0}, "1, not the number of days"
        np.testing.assert_array_equal(matrix.toarray(), expected)


# One measurement: (row, covariate, value), with exact zeros common.
_values = st.one_of(st.just(0.0), st.floats(-5, 5, allow_nan=False, width=32))
_measurements = st.lists(
    st.tuples(st.integers(0, 5), st.integers(0, 3), _values),
    max_size=40,
    unique_by=lambda m: (m[0], m[1]),
)


@settings(max_examples=60, deadline=None)
@given(measurements=_measurements, binary=st.lists(st.booleans(), min_size=4, max_size=4))
def test_a_stored_zero_stays_a_stored_entry(
    tmp_path_factory: pytest.TempPathFactory,
    measurements: list[tuple[int, int, float]],
    binary: list[bool],
) -> None:
    # For a covariate whose absence does not mean zero, an absent entry is missing and a
    # stored 0 is a measured 0, so the builders must not drop zeros.
    table = pa.table(
        {
            "row_id": pa.array([m[0] for m in measurements], pa.int32()),
            "covariate_id": pa.array([200 + m[1] for m in measurements], pa.int64()),
            "value": pa.array([m[2] for m in measurements], pa.float32()),
        }
    )
    cells = {(m[0], m[1]): np.float64(np.float32(m[2])) for m in measurements}
    for matrix in _both_builders(
        table,
        tmp_path_factory.mktemp("zeros"),
        row_ids=np.arange(6, dtype=np.int64),
        covariate_ids=np.arange(200, 204, dtype=np.int64),
        binary=np.array(binary),
    ):
        _assert_canonical(matrix)
        assert _stored(matrix) == set(cells)
        for (row, col), value in cells.items():
            assert matrix[row, col] == value


def test_repeated_zeros_stay_a_stored_zero() -> None:
    # Two records of 0 for one cell: summed (numeric) or present (binary), still a stored 0.
    table = pa.table(
        {"row_id": [0, 0, 0, 0, 1], "covariate_id": [5, 5, 6, 6, 6], "value": [0.0, 0, 0, 0, 0]}
    )
    for binary in (np.array([True, False]), np.array([False, True])):
        matrix = csr_from_table(
            table,
            row_ids=np.array([0, 1], dtype=np.int64),
            covariate_ids=np.array([5, 6], dtype=np.int64),
            binary=binary,
        )
        _assert_canonical(matrix)
        assert _stored(matrix) == {(0, 0), (0, 1), (1, 1)}
        assert matrix.data.tolist() == [0.0, 0.0, 0.0]
    mixed = pa.table({"row_id": [0, 0], "covariate_id": [5, 5], "value": [0.0, 1.0]})
    matrix = csr_from_table(
        mixed,
        row_ids=np.array([0], dtype=np.int64),
        covariate_ids=np.array([5], dtype=np.int64),
        binary=np.array([True]),
    )
    assert matrix.data.tolist() == [1.0]


def test_csr_from_table_chunked_lut_and_sparse_batch_paths() -> None:
    rng = np.random.default_rng(17)
    n_records = 100
    raw_rows = rng.integers(-2, 12, size=n_records, dtype=np.int64)
    raw_cols = rng.choice([0, 2, 5, 9, 20_000_000, -1], size=n_records).astype(np.int64)
    raw_vals = rng.integers(1, 5, size=n_records).astype(np.float64)

    single = pa.table(
        {
            "row_id": pa.array(raw_rows, pa.int64()),
            "covariate_id": pa.array(raw_cols, pa.int64()),
            "value": pa.array(raw_vals, pa.float64()),
        }
    )
    chunked = pa.table(
        {
            "row_id": pa.chunked_array(
                [pa.array(raw_rows[i : i + 2], pa.int64()) for i in range(0, n_records, 2)]
            ),
            "covariate_id": pa.chunked_array(
                [pa.array(raw_cols[i : i + 2], pa.int64()) for i in range(0, n_records, 2)]
            ),
            "value": pa.chunked_array(
                [pa.array(raw_vals[i : i + 2], pa.float64()) for i in range(0, n_records, 2)]
            ),
        }
    )

    cov_ids = np.array([0, 2, 5, 9], dtype=np.int64)
    binary = np.array([True, False, True, False], dtype=np.bool_)

    # Monotone and unsorted LUT paths + heavily chunked Arrow table match exact oracle.
    for row_ids in (
        np.array([0, 2, 5, 9], dtype=np.int64),
        np.array([9, 2, 5, 0], dtype=np.int64),
    ):
        m_single = csr_from_table(single, row_ids=row_ids, covariate_ids=cov_ids, binary=binary)
        m_chunked = csr_from_table(chunked, row_ids=row_ids, covariate_ids=cov_ids, binary=binary)
        _assert_canonical(m_single)
        _assert_canonical(m_chunked)
        np.testing.assert_array_equal(m_chunked.indptr, m_single.indptr)
        np.testing.assert_array_equal(m_chunked.indices, m_single.indices)
        np.testing.assert_array_equal(m_chunked.data, m_single.data)
        np.testing.assert_array_equal(
            m_chunked.toarray(), _expected(single, row_ids, cov_ids, binary)
        )

    # searchsorted fallbacks: negative ids and ids exceeding the LUT cap (monotone & unsorted).
    for row_ids in (
        np.array([-5, 0, 10], dtype=np.int64),
        np.array([10, -5, 0], dtype=np.int64),
        np.array([0, 20_000_000], dtype=np.int64),
        np.array([20_000_000, 0], dtype=np.int64),
    ):
        for col_ids in (
            np.array([0, 20_000_000], dtype=np.int64),
            np.array([20_000_000, 0], dtype=np.int64),
        ):
            b2 = np.array([False, True], dtype=np.bool_)
            m_ss = csr_from_table(chunked, row_ids=row_ids, covariate_ids=col_ids, binary=b2)
            _assert_canonical(m_ss)
            np.testing.assert_array_equal(m_ss.toarray(), _expected(single, row_ids, col_ids, b2))

    # Sparse-batch np.add.at path (kept_rows.size * 8 < n_rows).
    sparse_tbl = pa.table(
        {
            "row_id": pa.array([3, 150, 150], pa.int32()),
            "covariate_id": pa.array([1, 2, 2], pa.int64()),
            "value": pa.array([2.0, 3.0, 4.0], pa.float64()),
        }
    )
    sparse_rows = np.arange(200, dtype=np.int64)
    sparse_cols = np.array([1, 2], dtype=np.int64)
    m_sparse = csr_from_table(sparse_tbl, row_ids=sparse_rows, covariate_ids=sparse_cols)
    _assert_canonical(m_sparse)
    np.testing.assert_array_equal(
        m_sparse.toarray(),
        _expected(sparse_tbl, sparse_rows, sparse_cols, np.array([False, False], dtype=np.bool_)),
    )


def test_csr_63bit_arrow_lookup_monotone_batches_and_all_cols_known(tmp_path: Path) -> None:
    hash_cols = np.array(
        [
            (1 << 60) + 101,
            (1 << 58) + 202,
            (1 << 55) + 303,
            (1 << 50) + 404,
            (1 << 45) + 505,
        ],
        dtype=np.int64,
    )
    # Row 1 spans two batches; includes unknown rows (-1, 99) and duplicate entries.
    rows = [0, 1, 1, 1, 1, 2, 4, 99, -1]
    cols = [
        int(hash_cols[0]),
        int(hash_cols[2]),
        int(hash_cols[1]),
        int(hash_cols[1]),
        int(hash_cols[3]),
        int(hash_cols[4]),
        int(hash_cols[0]),
        int(hash_cols[0]),
        int(hash_cols[2]),
    ]
    vals = [1.0, 2.0, 1.0, 3.0, 0.0, 5.0, 1.0, 9.0, 8.0]
    table = pa.table(
        {
            "row_id": pa.array(rows, pa.int32()),
            "covariate_id": pa.array(cols, pa.int64()),
            "value": pa.array(vals, pa.float32()),
        }
    )
    parquet_path = tmp_path / "covs_63bit.parquet"
    pq.write_table(table, parquet_path)

    # Known-column contract (rows filtering + monotone sequential pass + multi-batch spanning row).
    row_subset = np.array([0, 1, 2, 4, 5], dtype=np.int64)
    binary = np.array([True, False, True, False, True], dtype=np.bool_)
    m_tbl_known = csr_from_table(
        table, row_ids=row_subset, covariate_ids=hash_cols, binary=binary, all_cols_known=True
    )
    m_tbl_check = csr_from_table(
        table, row_ids=row_subset, covariate_ids=hash_cols, binary=binary, all_cols_known=False
    )
    m_pq_known = csr_from_parquet(
        parquet_path,
        row_ids=row_subset,
        covariate_ids=hash_cols,
        binary=binary,
        batch_rows=3,
        all_cols_known=True,
    )
    expected = _expected(table, row_subset, hash_cols, binary)
    for mat in (m_tbl_known, m_tbl_check, m_pq_known):
        _assert_canonical(mat)
        np.testing.assert_array_equal(mat.toarray(), expected)

    # Unsorted row_ids fallback with 63-bit columns and subset of known covariates.
    perm_rows = np.array([4, 1, 0, 5], dtype=np.int64)
    sub_cols = np.array([hash_cols[3], hash_cols[1], hash_cols[0]], dtype=np.int64)
    sub_bin = np.array([False, True, True], dtype=np.bool_)
    m_unsorted = csr_from_parquet(
        parquet_path, row_ids=perm_rows, covariate_ids=sub_cols, binary=sub_bin, batch_rows=2
    )
    _assert_canonical(m_unsorted)
    np.testing.assert_array_equal(
        m_unsorted.toarray(), _expected(table, perm_rows, sub_cols, sub_bin)
    )

    # Exercise searchsorted fallback when value batch is tiny relative to large column universe.
    large_cols = (np.arange(5000, dtype=np.int64) + 1) * (1 << 20)
    tiny_tbl = pa.table(
        {
            "row_id": pa.array([0, 1], pa.int32()),
            "covariate_id": pa.array([large_cols[10], large_cols[4990]], pa.int64()),
            "value": pa.array([2.0, 4.0], pa.float64()),
        }
    )
    m_tiny = csr_from_table(
        tiny_tbl, row_ids=np.array([0, 1], dtype=np.int64), covariate_ids=large_cols
    )
    _assert_canonical(m_tiny)
    assert m_tiny[0, 10] == 2.0 and m_tiny[1, 4990] == 4.0 and m_tiny.nnz == 2
