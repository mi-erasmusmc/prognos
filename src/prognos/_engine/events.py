"""Ragged per-row event arrays for dated covariates (``Events``)."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from prognos._engine.csr import _Lookup
from prognos._errors import DataError, message

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray

__all__ = ["EventArrays", "events_from_parquet", "events_from_table"]


def _parquet_has_dated_events(path: str | os.PathLike[str]) -> bool:
    """Return whether a Parquet file contains at least one non-null ``day_offset`` entry."""
    import pyarrow.parquet as pq

    source = os.fspath(path)
    with pq.ParquetFile(source) as pf:
        names = pf.schema_arrow.names
        if "day_offset" not in names or pf.metadata.num_rows == 0:
            return False
        col_idx = names.index("day_offset")
        meta = pf.metadata
        for rg_i in range(meta.num_row_groups):
            rg = meta.row_group(rg_i)
            if rg.num_rows == 0:
                continue
            stats = rg.column(col_idx).statistics
            if (
                stats is None
                or not getattr(stats, "has_null_count", False)
                or stats.null_count != rg.num_rows
            ):
                return True
    return False


_EventBatch = tuple[
    "NDArray[np.int64]",
    "NDArray[np.int64]",
    "NDArray[np.int32]",
    "NDArray[np.float64] | None",
]
_EventBatches = Callable[[bool], Iterator[_EventBatch]]


@dataclass(frozen=True, slots=True)
class EventArrays:
    """Immutable CSR-like storage of dated events with raw ``day_offset`` per row.

    Attributes:
        indptr: Row pointer array of shape ``(n_rows + 1,)``, int64.
        indices: Feature column index array of shape ``(nnz,)``, int32.
        data: Event values of shape ``(nnz,)``, float64.
        day_offsets: Signed days from index date of shape ``(nnz,)``, int32
            (negative before the index date).
        event_columns: Boolean mask of shape ``(n_cols,)`` marking covariates that
            represent dated events rather than static per-row values.
    """

    indptr: NDArray[np.int64]
    indices: NDArray[np.int32]
    data: NDArray[np.float64]
    day_offsets: NDArray[np.int32]
    event_columns: NDArray[np.bool_]

    def __post_init__(self) -> None:
        if (
            self.indptr.ndim != 1
            or self.indptr.size < 1
            or int(self.indptr[0]) != 0
            or int(self.indptr[-1]) != self.data.size
            or self.indices.size != self.data.size
            or self.day_offsets.size != self.data.size
        ):
            raise DataError(
                message(
                    "EventArrays arrays have inconsistent lengths or shapes.",
                    "indptr[-1] must match indices, data, and day_offsets lengths.",
                    "Construct EventArrays via events_from_table or events_from_parquet.",
                    (
                        self.indptr.shape,
                        self.indices.size,
                        self.data.size,
                        self.day_offsets.size,
                    ),
                )
            )
        for array in (self.indptr, self.indices, self.data, self.day_offsets, self.event_columns):
            array.flags.writeable = False

    @property
    def n_rows(self) -> int:
        """The number of cohort entries."""
        return int(self.indptr.size - 1)

    @property
    def n_cols(self) -> int:
        """The number of covariates in the matching feature reference."""
        return int(self.event_columns.size)

    @property
    def nnz(self) -> int:
        """The total number of stored dated event occurrences across rows."""
        return int(self.data.size)

    def take_rows(self, positions: NDArray[np.int64]) -> EventArrays:
        """Select and reorder rows by 0-based position in ``positions``."""
        pos = np.asarray(positions, dtype=np.int64)
        if pos.size == 0:
            return EventArrays(
                indptr=np.zeros(1, dtype=np.int64),
                indices=np.empty(0, dtype=np.int32),
                data=np.empty(0, dtype=np.float64),
                day_offsets=np.empty(0, dtype=np.int32),
                event_columns=self.event_columns,
            )
        if bool(np.any((pos < 0) | (pos >= self.n_rows))):
            raise DataError(
                message(
                    "EventArrays.take_rows received an out-of-range row position.",
                    f"Valid row positions are 0 to {self.n_rows - 1}.",
                    "Pass valid 0-based row positions.",
                    int(pos[(pos < 0) | (pos >= self.n_rows)][0]),
                )
            )
        starts = self.indptr[pos]
        lengths = self.indptr[pos + 1] - starts
        new_indptr = np.empty(pos.size + 1, dtype=np.int64)
        new_indptr[0] = 0
        np.cumsum(lengths, out=new_indptr[1:])
        total = int(new_indptr[-1])
        if total == 0:
            return EventArrays(
                indptr=new_indptr,
                indices=np.empty(0, dtype=np.int32),
                data=np.empty(0, dtype=np.float64),
                day_offsets=np.empty(0, dtype=np.int32),
                event_columns=self.event_columns,
            )
        row_starts = np.repeat(starts, lengths)
        offsets = np.arange(total, dtype=np.int64) - np.repeat(new_indptr[:-1], lengths)
        take = row_starts + offsets
        return EventArrays(
            indptr=new_indptr,
            indices=self.indices[take],
            data=self.data[take],
            day_offsets=self.day_offsets[take],
            event_columns=self.event_columns,
        )

    def filter_columns(self, keep: NDArray[np.intp] | NDArray[np.int64]) -> EventArrays:
        """Drop columns omitted from ``keep`` and remap remaining column indices."""
        kept = np.asarray(keep, dtype=np.int64)
        new_event_cols = self.event_columns[kept]
        col_map = np.full(self.n_cols, -1, dtype=np.int32)
        col_map[kept] = np.arange(kept.size, dtype=np.int32)
        mapped = col_map[self.indices]
        mask = mapped >= 0
        if bool(np.all(mask)):
            return EventArrays(
                indptr=self.indptr,
                indices=mapped,
                data=self.data,
                day_offsets=self.day_offsets,
                event_columns=new_event_cols,
            )
        row_idx = np.repeat(np.arange(self.n_rows, dtype=np.int64), np.diff(self.indptr))
        counts = np.bincount(row_idx[mask], minlength=self.n_rows)
        new_indptr = np.empty(self.n_rows + 1, dtype=np.int64)
        new_indptr[0] = 0
        np.cumsum(counts, out=new_indptr[1:])
        return EventArrays(
            indptr=new_indptr,
            indices=mapped[mask],
            data=self.data[mask],
            day_offsets=self.day_offsets[mask],
            event_columns=new_event_cols,
        )

    def scale_values(self, scale: NDArray[np.float64]) -> EventArrays:
        """Divide each stored event value by ``scale[col_idx]``."""
        if self.nnz == 0:
            return self
        scaled = np.asarray(self.data / scale[self.indices], dtype=np.float64)
        return EventArrays(
            indptr=self.indptr,
            indices=self.indices,
            data=scaled,
            day_offsets=self.day_offsets,
            event_columns=self.event_columns,
        )

    def robust_scale_values(
        self,
        listed: NDArray[np.bool_],
        median: NDArray[np.float64],
        iqr: NDArray[np.float64],
    ) -> EventArrays:
        """Apply robust scaling ``z / sqrt(1 + (z / 3)^2)`` on listed columns."""
        if self.nnz == 0:
            return self
        cols = self.indices
        z = (self.data - median[cols]) / iqr[cols]
        scaled = np.where(listed[cols], z / np.sqrt(1.0 + (z / 3.0) ** 2), self.data)
        return EventArrays(
            indptr=self.indptr,
            indices=self.indices,
            data=np.asarray(scaled, dtype=np.float64),
            day_offsets=self.day_offsets,
            event_columns=self.event_columns,
        )

    def log_transform_values(self, apply_mask: NDArray[np.bool_]) -> EventArrays:
        """Apply ``sign(x) * log1p(|x|)`` on columns where ``apply_mask`` is true."""
        if self.nnz == 0 or not bool(np.any(apply_mask)):
            return self
        hit = apply_mask[self.indices]
        if not bool(np.any(hit)):
            return self
        transformed = self.data.astype(np.float64, copy=True)
        vals = transformed[hit]
        transformed[hit] = np.sign(vals) * np.log1p(np.abs(vals))
        return EventArrays(
            indptr=self.indptr,
            indices=self.indices,
            data=transformed,
            day_offsets=self.day_offsets,
            event_columns=self.event_columns,
        )

    def append_static_columns(self, n_added: int) -> EventArrays:
        """Append ``n_added`` non-event (static) columns to ``event_columns``."""
        if n_added <= 0:
            return self
        extra = np.zeros(n_added, dtype=np.bool_)
        return EventArrays(
            indptr=self.indptr,
            indices=self.indices,
            data=self.data,
            day_offsets=self.day_offsets,
            event_columns=np.concatenate([self.event_columns, extra]),
        )


def _require_event_columns(names: list[str], source: str) -> None:
    missing = [c for c in ("row_id", "covariate_id", "value") if c not in names]
    if missing:
        raise DataError(
            message(
                f"Long-format covariates in {source} lack the columns {missing}.",
                "Event extraction needs row_id, covariate_id, value and day_offset.",
                "Pass covariates with these columns.",
                names,
            )
        )


def _extract_batch(batch: pa.RecordBatch, with_values: bool) -> _EventBatch | None:
    import pyarrow.compute as pc

    day_col = batch.column("day_offset")
    if day_col.null_count == batch.num_rows:
        return None
    if day_col.null_count > 0:
        valid = pc.invert(pc.is_null(day_col))
        batch = batch.filter(valid)
        day_col = batch.column("day_offset")
    rows = batch.column("row_id").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    cols = batch.column("covariate_id").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    days = day_col.to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    values = None
    if with_values:
        values = batch.column("value").to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    return rows, cols, days, values


def _build_events(
    batches: _EventBatches,
    row_ids: NDArray[np.int64],
    covariate_ids: NDArray[np.int64],
    *,
    selected_rows_only: bool = False,
) -> EventArrays | None:
    rows = _Lookup(row_ids, "row ids")
    cols = _Lookup(covariate_ids, "covariate ids")
    n_rows, n_cols = rows.size, cols.size
    event_columns = np.zeros(n_cols, dtype=np.bool_)

    # Pass 1: detect dated columns and count dated events per selected row.
    counts = np.zeros(n_rows, dtype=np.int64)
    saw_any_dated = False
    for batch_rows, batch_cols, _, _ in batches(False):
        col_pos, col_found = cols.find(batch_cols)
        row_pos, row_found = rows.find(batch_rows)
        keep = row_found & col_found
        if selected_rows_only:
            if bool(np.any(keep)):
                saw_any_dated = True
                event_columns[col_pos[keep]] = True
        else:
            saw_any_dated = True
            if bool(np.any(col_found)):
                event_columns[col_pos[col_found]] = True
        if n_rows and bool(np.any(keep)):
            counts += np.bincount(row_pos[keep], minlength=n_rows)

    if not saw_any_dated:
        return None

    nnz = int(counts.sum())
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    del counts
    if nnz == 0:
        return EventArrays(
            indptr=indptr,
            indices=np.empty(0, dtype=np.int32),
            data=np.empty(0, dtype=np.float64),
            day_offsets=np.empty(0, dtype=np.int32),
            event_columns=event_columns,
        )

    # Pass 2: scatter entries directly into their row segments.
    indices = np.empty(nnz, dtype=np.int32)
    data = np.empty(nnz, dtype=np.float64)
    day_offsets = np.empty(nnz, dtype=np.int32)
    fill = indptr[:-1].copy()
    for batch_rows, batch_cols, batch_days, values in batches(True):
        assert values is not None
        row_pos, row_found = rows.find(batch_rows)
        col_pos, col_found = cols.find(batch_cols)
        keep = row_found & col_found
        row_pos = row_pos[keep]
        if row_pos.size == 0:
            continue
        col_pos = col_pos[keep].astype(np.int32, copy=False)
        days_kept = batch_days[keep]
        vals_kept = values[keep]
        if row_pos.size > 1 and bool(np.any(row_pos[1:] < row_pos[:-1])):
            order = np.argsort(row_pos, kind="stable")
            row_pos = row_pos[order]
            col_pos = col_pos[order]
            days_kept = days_kept[order]
            vals_kept = vals_kept[order]
        starts = np.flatnonzero(np.r_[True, row_pos[1:] != row_pos[:-1]])
        lengths = np.diff(np.r_[starts, row_pos.size])
        rank = np.arange(row_pos.size, dtype=np.int64) - np.repeat(starts, lengths)
        dest = fill[row_pos] + rank
        indices[dest] = col_pos
        data[dest] = vals_kept
        day_offsets[dest] = days_kept
        fill[row_pos[starts]] += lengths
    del fill

    # Guarantee per-row ordering by (day_offset ascending, col_pos ascending).
    if nnz > 1:
        row_start = np.zeros(nnz, dtype=np.bool_)
        row_starts = indptr[:-1]
        row_start[row_starts[row_starts < nnz]] = True
        in_same_row = ~row_start[1:]
        day_back = day_offsets[1:] < day_offsets[:-1]
        same_day_col_back = (day_offsets[1:] == day_offsets[:-1]) & (indices[1:] < indices[:-1])
        needs_sort = bool(np.any(in_same_row & (day_back | same_day_col_back)))
        if needs_sort:
            expanded_rows = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(indptr))
            order = np.lexsort((indices, day_offsets, expanded_rows))
            indices = indices[order]
            data = data[order]
            day_offsets = day_offsets[order]

    return EventArrays(
        indptr=indptr,
        indices=indices,
        data=data,
        day_offsets=day_offsets,
        event_columns=event_columns,
    )


def events_from_table(
    table: pa.Table,
    *,
    row_ids: NDArray[np.int64],
    covariate_ids: NDArray[np.int64],
    selected_rows_only: bool = False,
) -> EventArrays | None:
    """Build `EventArrays` from a long-format Arrow table, or ``None`` if undated."""
    _require_event_columns(table.column_names, "table")
    if "day_offset" not in table.column_names:
        return None
    day_col = table.column("day_offset")
    if table.num_rows == 0 or day_col.null_count == table.num_rows:
        return None

    def batches(with_values: bool) -> Iterator[_EventBatch]:
        for batch in table.to_batches():
            extracted = _extract_batch(batch, with_values)
            if extracted is not None:
                yield extracted

    return _build_events(
        batches,
        row_ids,
        covariate_ids,
        selected_rows_only=selected_rows_only,
    )


def events_from_parquet(
    path: str | os.PathLike[str],
    *,
    row_ids: NDArray[np.int64],
    covariate_ids: NDArray[np.int64],
    batch_rows: int = 1_000_000,
    selected_rows_only: bool = False,
) -> EventArrays | None:
    """Stream dated events from a Parquet file into `EventArrays`, or ``None`` if undated."""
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
    names = pq.read_schema(source).names
    _require_event_columns(names, source)
    if "day_offset" not in names or not _parquet_has_dated_events(source):
        return None

    def batches(with_values: bool) -> Iterator[_EventBatch]:
        columns = (
            ["row_id", "covariate_id", "day_offset", "value"]
            if with_values
            else ["row_id", "covariate_id", "day_offset"]
        )
        with pq.ParquetFile(source) as file:
            for batch in file.iter_batches(batch_size=batch_rows, columns=columns):
                extracted = _extract_batch(batch, with_values)
                if extracted is not None:
                    yield extracted

    return _build_events(
        batches,
        row_ids,
        covariate_ids,
        selected_rows_only=selected_rows_only,
    )
