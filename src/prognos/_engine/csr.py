"""Build SciPy CSR matrices from long-format covariates, in memory or streamed from Parquet.

The input has the columns ``row_id``, ``covariate_id`` and ``value`` (other columns, such
as ``day_offset``, are ignored). The caller chooses the rows and the columns of the result
and their order: rows follow ``row_ids`` and columns follow ``covariate_ids``. Records of
a row or a covariate that is not listed are dropped; a listed row without records is an
empty row.

Records keep their stored value, including an explicit 0: for a covariate whose absence
does not mean zero, a stored 0 (a measurement of 0) and an absent entry (missing) differ,
so no builder drops zeros. Several records for one cell (such as an event on several days,
which differ only in ``day_offset``) give one entry: their sum, or for a binary column 1.

Both builders make two passes over the records. The first reads only the identifiers and
counts the records of each output row; the second writes values and column indices
straight into arrays of the final size. Peak memory is therefore about the size of the
result plus one batch, and nothing is densified.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from prognos._engine.native import canonical_csr, native_module
from prognos._errors import DataError, message

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray
    from scipy.sparse import csr_matrix

__all__ = ["csr_from_parquet", "csr_from_table"]

_INT64_MAX = int(np.iinfo(np.int64).max)
_MAX_NNZ = _INT64_MAX
"""The most non-zeros one matrix can hold (SciPy indexes them with int64 at most)."""

_INT32_MAX = int(np.iinfo(np.int32).max)
_TABLE_BATCH_ROWS = 2_000_000

_Batch = tuple[
    "NDArray[np.int64]",
    "NDArray[np.int64] | None",
    "NDArray[np.float64] | None",
]
_Batches = Callable[[bool, bool], Iterator[_Batch]]


def _validate_ids(
    ids: NDArray[np.int64], what: str
) -> tuple[NDArray[np.int64], NDArray[np.intp], NDArray[np.int64], bool]:
    """Validate 1D uniqueness of row or covariate IDs and return sort metadata."""
    arr = np.asarray(ids, dtype=np.int64)
    if arr.ndim != 1:
        raise DataError(
            message(
                f"The {what} must be a one-dimensional array.",
                "Each entry names one row or column of the matrix.",
                "Pass a flat array of identifiers.",
                arr.shape,
            )
        )
    size = int(arr.size)
    if size <= 1 or bool(np.all(arr[1:] > arr[:-1])):
        return arr, np.arange(size, dtype=np.intp), arr, True
    order = np.argsort(arr, kind="stable")
    sorted_ids = arr[order]
    if bool(np.any(sorted_ids[1:] == sorted_ids[:-1])):
        raise DataError(
            message(
                f"The {what} contain duplicates.",
                "Each identifier must name exactly one row or column of the matrix.",
                "Pass unique identifiers.",
                int(sorted_ids[np.flatnonzero(sorted_ids[1:] == sorted_ids[:-1])[0]]),
            )
        )
    monotone = bool(np.array_equal(order, np.arange(size)))
    return arr, order, sorted_ids, monotone


def _validate_binary(binary: NDArray[np.bool_] | None, n_cols: int) -> NDArray[np.bool_]:
    if binary is None:
        return np.zeros(n_cols, dtype=np.bool_)
    is_binary = np.asarray(binary, dtype=np.bool_)
    if is_binary.shape != (n_cols,):
        raise DataError(
            message(
                "binary has a different length from covariate_ids.",
                "It says, for each column, whether duplicate records give 1.",
                "Pass one boolean per covariate id.",
                is_binary.shape,
            )
        )
    return is_binary


def _try_native_csr_from_table(
    table: pa.Table,
    row_ids: NDArray[np.int64],
    covariate_ids: NDArray[np.int64],
    binary: NDArray[np.bool_] | None,
    all_cols_known: bool,
    dtype: Literal["float32", "float64"] = "float64",
) -> csr_matrix | None:
    if table.num_rows > _MAX_NNZ:
        return None
    native = native_module()
    if native is None:
        return None
    import pyarrow as pa

    row_col = table.column("row_id")
    cov_col = table.column("covariate_id")
    val_col = table.column("value")
    if (
        row_col.null_count
        or cov_col.null_count
        or val_col.null_count
        or not pa.types.is_integer(row_col.type)
        or not pa.types.is_integer(cov_col.type)
        or not (pa.types.is_floating(val_col.type) or pa.types.is_integer(val_col.type))
    ):
        return None

    row_arr, _, _, _ = _validate_ids(row_ids, "row ids")
    col_arr, _, _, _ = _validate_ids(covariate_ids, "covariate ids")
    is_binary = _validate_binary(binary, int(col_arr.size))
    n_rows, n_cols = int(row_arr.size), int(col_arr.size)
    out_dtype = np.float32 if dtype == "float32" else np.float64
    if n_rows == 0 or n_cols == 0 or table.num_rows == 0:
        return canonical_csr(
            np.zeros(n_rows + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=out_dtype),
            (n_rows, n_cols),
        )

    row_chunks: list[NDArray[Any]] = []
    col_chunks: list[NDArray[Any]] = []
    val_chunks: list[NDArray[Any]] = []
    for batch in table.select(["row_id", "covariate_id", "value"]).to_batches(
        max_chunksize=_TABLE_BATCH_ROWS
    ):
        r = batch.column(0).to_numpy(zero_copy_only=False)
        if r.dtype not in (np.int32, np.int64):
            r = r.astype(np.int64, copy=False)
        c = batch.column(1).to_numpy(zero_copy_only=False)
        if c.dtype not in (np.int32, np.int64):
            c = c.astype(np.int64, copy=False)
        v = batch.column(2).to_numpy(zero_copy_only=False)
        if v.dtype not in (np.float32, np.float64):
            v = v.astype(out_dtype, copy=False)
        row_chunks.append(r)
        col_chunks.append(c)
        val_chunks.append(v)

    indptr, indices, data = native.build_csr_from_chunks(
        row_chunks,
        col_chunks,
        val_chunks,
        row_arr,
        col_arr,
        is_binary,
        all_cols_known,
        as_float32=(dtype == "float32"),
    )
    return canonical_csr(indptr, indices, data, (n_rows, n_cols))


def csr_from_table(
    table: pa.Table,
    *,
    row_ids: NDArray[np.int64],
    covariate_ids: NDArray[np.int64],
    binary: NDArray[np.bool_] | None = None,
    all_cols_known: bool = False,
    dtype: Literal["float32", "float64"] = "float64",
) -> csr_matrix:
    """Build a CSR matrix from a long-format Arrow table.

    Args:
        table: Columns ``row_id``, ``covariate_id`` and ``value``, in any order.
        row_ids: The ``row_id`` of each output row, in row order. Must be unique.
        covariate_ids: The ``covariate_id`` of each output column, in column order. Must
            be unique.
        binary: Per column, true where several records for one cell give 1 (0 if every
            one of them is 0). Elsewhere duplicate records are summed. ``None`` means no
            column is binary.
        all_cols_known: Whether every ``covariate_id`` in ``table`` is already guaranteed
            to appear in ``covariate_ids``, letting pass 1 skip column lookups.
        dtype: Floating-point dtype for stored CSR values (``"float64"`` or ``"float32"``).

    Returns:
        A CSR matrix of shape ``(len(row_ids), len(covariate_ids))`` with sorted indices
        and no duplicate entries.

    Raises:
        DataError: If a column is missing, the identifiers are not unique, or the result
            would have more non-zeros than one matrix can hold.
    """
    _require_columns(table.column_names, "table")
    built = _try_native_csr_from_table(
        table, row_ids, covariate_ids, binary, all_cols_known, dtype=dtype
    )
    if built is not None:
        return built

    def batches(with_cols: bool, with_values: bool) -> Iterator[_Batch]:
        n = table.num_rows
        for offset in range(0, n, _TABLE_BATCH_ROWS):
            yield _arrays(table.slice(offset, _TABLE_BATCH_ROWS), with_cols, with_values)

    return _build(
        batches,
        row_ids,
        covariate_ids,
        binary,
        all_cols_known=all_cols_known,
        dtype=dtype,
    )


def _try_native_csr_from_parquet(
    source: str,
    row_ids: NDArray[np.int64],
    covariate_ids: NDArray[np.int64],
    binary: NDArray[np.bool_] | None,
    batch_rows: int,
    all_cols_known: bool,
    dtype: Literal["float32", "float64"] = "float64",
) -> csr_matrix | None:
    native = native_module()
    if native is None:
        return None
    import pyarrow as pa
    import pyarrow.parquet as pq

    row_arr, _, _, _ = _validate_ids(row_ids, "row ids")
    col_arr, _, _, _ = _validate_ids(covariate_ids, "covariate ids")
    is_binary = _validate_binary(binary, int(col_arr.size))
    n_rows, n_cols = int(row_arr.size), int(col_arr.size)
    out_dtype = np.float32 if dtype == "float32" else np.float64
    as_f32 = dtype == "float32"

    if _MAX_NNZ >= _INT64_MAX:
        fast = native.parquet_build_csr(
            source, row_arr, col_arr, is_binary, all_cols_known, as_float32=as_f32
        )
        if fast is not None:
            indptr, indices, data = fast
            return canonical_csr(indptr, indices, data, (n_rows, n_cols))

    with pq.ParquetFile(source) as pf:
        schema = pf.schema_arrow
        _require_columns(schema.names, source)
        row_field = schema.field("row_id")
        cov_field = schema.field("covariate_id")
        val_field = schema.field("value")
        if (
            not pa.types.is_integer(row_field.type)
            or not pa.types.is_integer(cov_field.type)
            or not (pa.types.is_floating(val_field.type) or pa.types.is_integer(val_field.type))
        ):
            return None
        num_rows = pf.metadata.num_rows
        if num_rows > _MAX_NNZ:
            return None
        if n_rows == 0 or n_cols == 0 or num_rows == 0:
            return canonical_csr(
                np.zeros(n_rows + 1, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=out_dtype),
                (n_rows, n_cols),
            )

        builder = native.CsrStreamBuilder(
            row_arr, col_arr, is_binary, all_cols_known, as_float32=as_f32
        )
        pass1_cols = ["row_id"] if all_cols_known else ["row_id", "covariate_id"]
        for batch in pf.iter_batches(batch_size=batch_rows, columns=pass1_cols, use_threads=True):
            r_col = batch.column(0)
            if r_col.null_count:
                return None
            r = r_col.to_numpy(zero_copy_only=False)
            if r.dtype not in (np.int32, np.int64):
                r = r.astype(np.int64, copy=False)
            c: NDArray[Any] | None = None
            if not all_cols_known:
                c_col = batch.column(1)
                if c_col.null_count:
                    return None
                c = c_col.to_numpy(zero_copy_only=False)
                if c.dtype not in (np.int32, np.int64):
                    c = c.astype(np.int64, copy=False)
            builder.count_batch(r, c)

        nnz = builder.prepare_fill()
        if nnz > _MAX_NNZ:
            raise DataError(
                message(
                    "The covariates have more non-zeros than one matrix can hold.",
                    f"A SciPy sparse matrix holds at most {_MAX_NNZ} non-zeros.",
                    "Select fewer rows or covariates.",
                    nnz,
                )
            )
        if nnz == 0:
            return canonical_csr(
                np.zeros(n_rows + 1, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=out_dtype),
                (n_rows, n_cols),
            )

        pass2_cols = ["row_id", "covariate_id", "value"]
        for batch in pf.iter_batches(batch_size=batch_rows, columns=pass2_cols, use_threads=True):
            r_col = batch.column(0)
            c_col = batch.column(1)
            v_col = batch.column(2)
            if v_col.null_count or (all_cols_known and c_col.null_count):
                return None
            r = r_col.to_numpy(zero_copy_only=False)
            if r.dtype not in (np.int32, np.int64):
                r = r.astype(np.int64, copy=False)
            c = c_col.to_numpy(zero_copy_only=False)
            if c.dtype not in (np.int32, np.int64):
                c = c.astype(np.int64, copy=False)
            v = v_col.to_numpy(zero_copy_only=False)
            if v.dtype not in (np.float32, np.float64):
                v = v.astype(out_dtype, copy=False)
            builder.fill_batch(r, c, v)

        indptr, indices, data = builder.finish()
        return canonical_csr(indptr, indices, data, (n_rows, n_cols))


def csr_from_parquet(
    path: str | os.PathLike[str],
    *,
    row_ids: NDArray[np.int64],
    covariate_ids: NDArray[np.int64],
    binary: NDArray[np.bool_] | None = None,
    batch_rows: int = 1_000_000,
    all_cols_known: bool = False,
    dtype: Literal["float32", "float64"] = "float64",
) -> csr_matrix:
    """Build a CSR matrix from a long-format Parquet file, streaming record batches.

    Args:
        path: A Parquet file with columns ``row_id``, ``covariate_id`` and ``value``,
            sorted by ``row_id`` then ``covariate_id`` (any order gives the same result,
            sorted input is only faster).
        row_ids: The ``row_id`` of each output row, in row order. Must be unique.
        covariate_ids: The ``covariate_id`` of each output column, in column order. Must
            be unique.
        binary: Per column, true where several records for one cell give 1 (0 if every
            one of them is 0). Elsewhere duplicate records are summed. ``None`` means no
            column is binary.
        batch_rows: The number of records read at a time.
        all_cols_known: Whether every ``covariate_id`` in the file is already guaranteed
            to appear in ``covariate_ids``, letting pass 1 read only ``row_id``.
        dtype: Floating-point dtype for stored CSR values (``"float64"`` or ``"float32"``).

    Returns:
        The same matrix as `csr_from_table` on the whole file.

    Raises:
        DataError: If a column is missing, the identifiers are not unique, or the result
            would have more non-zeros than one matrix can hold.
    """
    import pyarrow.parquet as pq

    if batch_rows < 1:
        raise DataError(
            message(
                "batch_rows must be at least 1.",
                "Each batch reads at least one record.",
                "Pass a positive number.",
                batch_rows,
            )
        )
    source = os.fspath(path)
    built = _try_native_csr_from_parquet(
        source, row_ids, covariate_ids, binary, batch_rows, all_cols_known, dtype=dtype
    )
    if built is not None:
        return built
    _require_columns(pq.read_schema(source).names, source)

    def batches(with_cols: bool, with_values: bool) -> Iterator[_Batch]:
        columns = ["row_id"]
        if with_cols:
            columns.append("covariate_id")
        if with_values:
            columns.append("value")
        with pq.ParquetFile(source) as file:
            for batch in file.iter_batches(
                batch_size=batch_rows, columns=columns, use_threads=True
            ):
                yield _arrays(batch, with_cols, with_values)

    return _build(
        batches,
        row_ids,
        covariate_ids,
        binary,
        all_cols_known=all_cols_known,
        dtype=dtype,
    )


def _require_columns(names: list[str], source: str) -> None:
    missing = [c for c in ("row_id", "covariate_id", "value") if c not in names]
    if missing:
        raise DataError(
            message(
                f"Long-format covariates in {source} lack the columns {missing}.",
                "A matrix is built from row_id, covariate_id and value.",
                "Pass covariates with these three columns.",
                names,
            )
        )


def _arrays(batch: pa.RecordBatch | pa.Table, with_cols: bool, with_values: bool) -> _Batch:
    rows = batch.column("row_id").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    cols = (
        batch.column("covariate_id").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        if with_cols
        else None
    )
    values = (
        batch.column("value").to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        if with_values
        else None
    )
    return rows, cols, values


class _Lookup:
    """Map identifiers to their position in an array of unique identifiers."""

    def __init__(self, ids: NDArray[np.int64], what: str) -> None:
        arr, self.order, self.sorted, self.monotone = _validate_ids(ids, what)
        self.size = int(arr.size)
        self.is_identity = bool(
            self.monotone
            and (self.size == 0 or (self.sorted[0] == 0 and self.sorted[-1] == self.size - 1))
        )
        self._lut: NDArray[np.int32] | None = None
        self._pa_ids: pa.Array[Any] | None = None
        if not self.is_identity and 0 < self.size <= _INT32_MAX:
            if int(self.sorted[0]) >= 0:
                max_id = int(self.sorted[-1])
                if max_id < min(max(4 * self.size, 4_000_000), 16_000_000):
                    lut = np.full(max_id + 1, -1, dtype=np.int32)
                    lut[self.sorted] = self.order.astype(np.int32, copy=False)
                    self._lut = lut
            if self._lut is None:
                import pyarrow as pa

                self._pa_ids = pa.array(arr, type=pa.int64())

    def _find_raw(
        self, values: NDArray[np.int64]
    ) -> tuple[NDArray[np.intp], NDArray[np.bool_] | None]:
        """Return positions and an optional boolean found mask (``None`` when all match)."""
        if values.size == 0:
            return np.zeros(0, dtype=np.intp), None
        if self.size == 0:
            return np.zeros(values.size, dtype=np.intp), np.zeros(values.size, dtype=np.bool_)
        if self.is_identity:
            found = (values >= 0) & (values < self.size)
            if bool(np.all(found)):
                return values.astype(np.intp, copy=False), None
            pos = np.where(found, values, 0).astype(np.intp, copy=False)
            return pos, found
        if self._lut is not None:
            in_range = (values >= 0) & (values < self._lut.size)
            if bool(np.all(in_range)):
                mapped = self._lut[values]
            else:
                mapped = np.full(values.size, -1, dtype=np.int32)
                mapped[in_range] = self._lut[values[in_range]]
            found = mapped >= 0
            if bool(np.all(found)):
                return mapped.astype(np.intp, copy=False), None
            pos = np.where(found, mapped, 0).astype(np.intp, copy=False)
            return pos, found
        if self._pa_ids is not None and (values.size >= 256 or self.size <= 4096):
            import pyarrow as pa
            import pyarrow.compute as pc

            idx = pc.index_in(pa.array(values, type=pa.int64()), value_set=self._pa_ids)
            if idx.null_count == 0:
                return np.asarray(idx.to_numpy(zero_copy_only=False), dtype=np.intp), None
            filled = np.asarray(
                idx.fill_null(-1).to_numpy(zero_copy_only=False),
                dtype=np.int32,
            )
            found = filled >= 0
            pos = np.where(found, filled, 0).astype(np.intp, copy=False)
            return pos, found
        where = np.searchsorted(self.sorted, values)
        np.minimum(where, self.size - 1, out=where)
        found = self.sorted[where] == values
        pos = where if self.monotone else self.order[where]
        if bool(np.all(found)):
            return pos, None
        return pos, found

    def find(self, values: NDArray[np.int64]) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
        """Return the position of each value and whether it was found."""
        pos, found = self._find_raw(values)
        if found is None:
            return pos, np.ones(values.size, dtype=np.bool_)
        return pos, found


def _build(
    batches: _Batches,
    row_ids: NDArray[np.int64],
    covariate_ids: NDArray[np.int64],
    binary: NDArray[np.bool_] | None,
    *,
    all_cols_known: bool = False,
    dtype: Literal["float32", "float64"] = "float64",
) -> csr_matrix:
    from scipy.sparse import csr_matrix

    out_dtype = np.float32 if dtype == "float32" else np.float64
    rows = _Lookup(row_ids, "row ids")
    cols = _Lookup(covariate_ids, "covariate ids")
    n_rows, n_cols = rows.size, cols.size
    is_binary = _validate_binary(binary, n_cols)
    if n_rows == 0 or n_cols == 0:
        return canonical_csr(
            np.zeros(n_rows + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=out_dtype),
            (n_rows, n_cols),
        )

    # Pass 1: count the records of each output row and check row-position monotonicity.
    counts = np.zeros(n_rows, dtype=np.int64)
    monotone = True
    last_row = -1
    need_cols_pass1 = not all_cols_known
    for batch_rows, batch_cols, _ in batches(need_cols_pass1, False):
        row_pos, row_found = rows._find_raw(batch_rows)
        if all_cols_known:
            keep = row_found
        else:
            assert batch_cols is not None
            _, col_found = cols._find_raw(batch_cols)
            if row_found is None:
                keep = col_found
            elif col_found is None:
                keep = row_found
            else:
                keep = row_found & col_found
        kept_rows = row_pos if keep is None else row_pos[keep]
        if kept_rows.size:
            if monotone:
                if int(kept_rows[0]) < last_row or (
                    kept_rows.size > 1 and bool(np.any(kept_rows[1:] < kept_rows[:-1]))
                ):
                    monotone = False
                else:
                    last_row = int(kept_rows[-1])
            if kept_rows.size * 8 < n_rows:
                np.add.at(counts, kept_rows, 1)
            else:
                counts += np.bincount(kept_rows, minlength=n_rows)
    nnz = int(counts.sum())
    if nnz > _MAX_NNZ:
        raise DataError(
            message(
                "The covariates have more non-zeros than one matrix can hold.",
                f"A SciPy sparse matrix holds at most {_MAX_NNZ} non-zeros.",
                "Select fewer rows or covariates.",
                nnz,
            )
        )
    index_dtype = np.int32 if max(nnz, n_cols) <= _INT32_MAX else np.int64
    indptr = np.zeros(n_rows + 1, dtype=index_dtype)
    np.cumsum(counts, out=indptr[1:])
    del counts

    # Pass 2: write each record at its place in the final arrays.
    data = np.empty(nnz, dtype=out_dtype)
    indices = np.empty(nnz, dtype=index_dtype)
    if nnz > 0:
        if monotone:
            cursor = 0
            for batch_rows, batch_cols, values in batches(True, True):
                assert batch_cols is not None and values is not None
                _, row_found = rows._find_raw(batch_rows)
                col_pos, col_found = cols._find_raw(batch_cols)
                if row_found is None and (all_cols_known or col_found is None):
                    k = col_pos.size
                    if k:
                        indices[cursor : cursor + k] = col_pos
                        data[cursor : cursor + k] = values
                        cursor += k
                else:
                    if row_found is None:
                        keep = col_found
                    elif all_cols_known or col_found is None:
                        keep = row_found
                    else:
                        keep = row_found & col_found
                    assert keep is not None
                    col_pos = col_pos[keep]
                    k = col_pos.size
                    if k:
                        indices[cursor : cursor + k] = col_pos
                        data[cursor : cursor + k] = values[keep]
                        cursor += k
        else:
            fill = indptr[:-1].astype(np.int64)
            for batch_rows, batch_cols, values in batches(True, True):
                assert batch_cols is not None and values is not None
                row_pos, row_found = rows._find_raw(batch_rows)
                col_pos, col_found = cols._find_raw(batch_cols)
                if row_found is None and (all_cols_known or col_found is None):
                    vals = values
                else:
                    if row_found is None:
                        keep = col_found
                    elif all_cols_known or col_found is None:
                        keep = row_found
                    else:
                        keep = row_found & col_found
                    assert keep is not None
                    row_pos, col_pos, vals = row_pos[keep], col_pos[keep], values[keep]
                if row_pos.size == 0:
                    continue
                if row_pos.size > 1 and bool(np.any(row_pos[1:] < row_pos[:-1])):
                    order = np.argsort(row_pos, kind="stable")
                    row_pos, col_pos, vals = row_pos[order], col_pos[order], vals[order]
                starts = np.flatnonzero(np.r_[True, row_pos[1:] != row_pos[:-1]])
                lengths = np.diff(np.r_[starts, row_pos.size])
                rank = np.arange(row_pos.size) - np.repeat(starts, lengths)
                dest = fill[row_pos] + rank
                indices[dest] = col_pos
                data[dest] = vals
                fill[row_pos[starts]] += lengths
            del fill

    matrix = csr_matrix((data, indices, indptr), shape=(n_rows, n_cols), copy=False)
    if nnz == 0:
        matrix.has_sorted_indices = True
        matrix.has_canonical_format = True
        return matrix
    row_start = np.zeros(nnz, dtype=np.bool_)
    row_starts = indptr[:-1].astype(np.int64)
    row_start[row_starts[row_starts < nnz]] = True
    not_row_start = ~row_start[1:]
    del row_start, row_starts
    if bool(np.any((indices[1:] < indices[:-1]) & not_row_start)):
        matrix.has_sorted_indices = False
        matrix.sort_indices()
        indices, data = matrix.indices, matrix.data
    duplicate = (indices[1:] == indices[:-1]) & not_row_start
    if not bool(np.any(duplicate)):
        matrix.has_sorted_indices = True
        matrix.has_canonical_format = True
        return matrix
    first = np.r_[True, ~duplicate]
    del not_row_start, duplicate
    group_starts = np.flatnonzero(first)
    sums = np.add.reduceat(data.astype(np.float64, copy=False), group_starts)
    sizes = np.diff(np.r_[group_starts, nnz])
    group_cols = indices[group_starts]
    repeated_binary = (sizes > 1) & is_binary[group_cols]
    if bool(np.any(repeated_binary)):
        # A binary covariate recorded several times (an event on several days) is present
        # once: 1 if any record is non-zero. Records of exactly 0 stay a stored 0.
        nonzero = np.add.reduceat((data != 0).astype(np.int64), group_starts)
        sums[repeated_binary] = (nonzero[repeated_binary] > 0).astype(np.float64)
    if out_dtype != np.float64:
        sums = sums.astype(out_dtype)
    groups_before = np.r_[0, np.cumsum(first)]
    new_indptr = groups_before[indptr].astype(index_dtype)
    result = csr_matrix((sums, group_cols, new_indptr), shape=(n_rows, n_cols), copy=False)
    result.has_sorted_indices = True
    result.has_canonical_format = True
    return result
