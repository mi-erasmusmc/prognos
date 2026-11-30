"""Tokenized covariate datasets and per-batch collation for PyTorch neural networks."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from prognos._backends._torch_types import TokenBatch, check_finite_features, import_torch
from prognos._engine.events import EventArrays
from prognos._errors import DataError, SpecError, is_int, message

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from prognos.extend import Features

__all__ = ["TokenDataset", "collate_token_batch", "iter_batches"]

_DEFAULT_MAX_EVENTS = 256


def _absence_is_unknown(features: Features) -> NDArray[np.bool_]:
    """Return per-column flags where ``missing_means_zero`` is explicitly ``False``."""
    reference = features.reference
    if "missing_means_zero" not in reference.column_names:
        return np.zeros(features.shape[1], dtype=np.bool_)
    return np.array(
        [flag is False for flag in reference.column("missing_means_zero").to_pylist()],
        dtype=np.bool_,
    )


def _is_binary_columns(features: Features) -> NDArray[np.bool_]:
    """Return per-column flags indicating whether each covariate is binary."""
    reference = features.reference
    if "is_binary" not in reference.column_names:
        return np.ones(features.shape[1], dtype=np.bool_)
    return np.array(
        [bool(flag) for flag in reference.column("is_binary").to_pylist()],
        dtype=np.bool_,
    )


def _validate_events(events: EventArrays, *, n_rows: int, n_cols: int) -> None:
    """Validate that ``events`` is a finite ``EventArrays`` aligned with ``features``."""
    if not isinstance(events, EventArrays):
        raise DataError(
            message(
                "Dated events must be an EventArrays instance.",
                "Temporal tokenization reads ragged per-row event arrays.",
                "Pass EventArrays built by events_from_table or events_from_parquet, or None.",
                type(events).__name__,
            )
        )
    if events.n_rows != n_rows or events.n_cols != n_cols:
        raise DataError(
            message(
                "EventArrays shape does not match the features matrix.",
                f"Expected ({n_rows}, {n_cols}), got ({events.n_rows}, {events.n_cols}).",
                "Pass EventArrays aligned with the rows and columns of features.",
                ((n_rows, n_cols), (events.n_rows, events.n_cols)),
            )
        )
    if events.data.size and not bool(np.all(np.isfinite(events.data))):
        raise DataError(
            message(
                "The covariates contain an infinite or NaN value.",
                "Neural networks require finite input values.",
                "Impute, clip, or remove non-finite values before fitting or predicting.",
                "non-finite",
            )
        )
    if events.indices.size:
        min_col = int(np.min(events.indices))
        max_col = int(np.max(events.indices))
        if min_col < 0 or max_col >= n_cols:
            raise DataError(
                message(
                    "EventArrays contains an out-of-range covariate column index.",
                    f"Valid column indices are 0 to {n_cols - 1}.",
                    "Ensure EventArrays matches features.reference.",
                    (min_col, max_col),
                )
            )
        if not bool(np.all(events.event_columns[events.indices])):
            raise DataError(
                message(
                    "EventArrays contains a dated event on a non-event column.",
                    "Every dated event column must be marked True in event_columns.",
                    "Construct EventArrays via events_from_table or events_from_parquet.",
                    int(events.indices[~events.event_columns[events.indices]][0]),
                )
            )


def _ensure_sorted_events(
    events: EventArrays,
    n_rows: int,
) -> tuple[NDArray[np.int32], NDArray[np.float64], NDArray[np.int32]]:
    """Return event arrays guaranteed sorted per row by ``(day_offset asc, col_idx asc)``."""
    indices = events.indices
    data = events.data
    day_offsets = events.day_offsets
    nnz = data.size
    if nnz <= 1:
        return indices, data, day_offsets

    row_start = np.zeros(nnz, dtype=np.bool_)
    row_starts = events.indptr[:-1]
    row_start[row_starts[row_starts < nnz]] = True
    in_same_row = ~row_start[1:]
    day_back = day_offsets[1:] < day_offsets[:-1]
    same_day_col_back = (day_offsets[1:] == day_offsets[:-1]) & (indices[1:] < indices[:-1])
    needs_sort = bool(np.any(in_same_row & (day_back | same_day_col_back)))
    if not needs_sort:
        return indices, data, day_offsets

    expanded_rows = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(events.indptr))
    order = np.lexsort((indices, day_offsets, expanded_rows))
    return indices[order], data[order], day_offsets[order]


class TokenDataset:
    """Compact CSR-backed token dataset for PyTorch models.

    Each covariate column ``c`` maps to 1-based token id ``c + 1``, reserving ``0`` for
    padding. Stored ``0.0`` entries in the feature matrix are dropped only when both
    ``missing_means_zero`` and ``is_binary`` are true; measured zeros on numeric or
    ``missing_means_zero=False`` columns are preserved.

    In temporal mode with dated `EventArrays`, static
    covariates are kept ahead of dated events and are never truncated by ``max_events``,
    while dated events keep up to ``max_events`` most recent entries per row ordered
    chronologically by ``(day_offset ascending, col_idx ascending)``.
    """

    __slots__ = (
        "_day_offsets",
        "_feature_ids",
        "_feature_values",
        "_has_temporal_events",
        "_has_time",
        "_indptr",
        "_lengths",
        "_n_features",
        "_n_rows",
    )

    _indptr: NDArray[np.int64]
    _feature_ids: NDArray[np.int32]
    _feature_values: NDArray[np.float32]
    _day_offsets: NDArray[np.float32] | None
    _has_time: NDArray[np.bool_] | None
    _lengths: NDArray[np.int64]
    _has_temporal_events: bool
    _n_features: int
    _n_rows: int

    def __init__(
        self,
        features: Features,
        events: EventArrays | None = None,
        temporal: bool = False,
        max_events: int | None = None,
    ) -> None:
        check_finite_features(features)
        if max_events is not None and (not is_int(max_events) or int(max_events) < 1):
            raise SpecError(
                message(
                    "max_events must be a whole number >= 1.",
                    "Temporal truncation keeps at least one dated event per row.",
                    "Pass a positive integer for max_events or None for the default.",
                    max_events,
                )
            )
        limit = _DEFAULT_MAX_EVENTS if max_events is None else int(max_events)

        matrix = features.to_csr()
        n_rows, n_cols = matrix.shape
        resolved_events = getattr(features, "_events", None) if events is None else events
        if resolved_events is not None:
            _validate_events(resolved_events, n_rows=n_rows, n_cols=n_cols)

        absence_is_unknown = _absence_is_unknown(features)
        is_binary = _is_binary_columns(features)
        drop_zero = is_binary & (~absence_is_unknown)

        has_temporal_events = bool(
            temporal and resolved_events is not None and bool(np.any(resolved_events.event_columns))
        )

        if not has_temporal_events:
            indptr, feature_ids, feature_values = self._build_non_temporal(
                matrix=matrix,
                n_rows=n_rows,
                drop_zero=drop_zero,
            )
            day_offsets: NDArray[np.float32] | None = None
            has_time: NDArray[np.bool_] | None = None
        else:
            assert resolved_events is not None
            indptr, feature_ids, feature_values, day_offsets, has_time = self._build_temporal(
                matrix=matrix,
                events=resolved_events,
                n_rows=n_rows,
                drop_zero=drop_zero,
                max_events=limit,
            )

        lengths = np.diff(indptr).astype(np.int64, copy=False)
        for array in (indptr, feature_ids, feature_values, lengths):
            array.flags.writeable = False
        if day_offsets is not None:
            day_offsets.flags.writeable = False
        if has_time is not None:
            has_time.flags.writeable = False

        self._indptr = indptr
        self._feature_ids = feature_ids
        self._feature_values = feature_values
        self._day_offsets = day_offsets
        self._has_time = has_time
        self._lengths = lengths
        self._has_temporal_events = has_temporal_events
        self._n_features = int(n_cols)
        self._n_rows = int(n_rows)

    @staticmethod
    def _build_non_temporal(
        *,
        matrix: Any,
        n_rows: int,
        drop_zero: NDArray[np.bool_],
    ) -> tuple[NDArray[np.int64], NDArray[np.int32], NDArray[np.float32]]:
        if n_rows == 0 or matrix.nnz == 0:
            return (
                np.zeros(n_rows + 1, dtype=np.int64),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float32),
            )
        keep = ~((matrix.data == 0.0) & drop_zero[matrix.indices])
        if bool(np.all(keep)):
            indptr = np.asarray(matrix.indptr, dtype=np.int64).copy()
            feature_ids = matrix.indices.astype(np.int32, copy=True) + np.int32(1)
            feature_values = matrix.data.astype(np.float32, copy=True)
            return indptr, feature_ids, feature_values

        row_idx = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(matrix.indptr))
        counts = np.bincount(row_idx[keep], minlength=n_rows).astype(np.int64, copy=False)
        indptr = np.empty(n_rows + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(counts, out=indptr[1:])
        feature_ids = matrix.indices[keep].astype(np.int32, copy=False) + np.int32(1)
        feature_values = matrix.data[keep].astype(np.float32, copy=False)
        return indptr, feature_ids, feature_values

    @staticmethod
    def _build_temporal(
        *,
        matrix: Any,
        events: EventArrays,
        n_rows: int,
        drop_zero: NDArray[np.bool_],
        max_events: int,
    ) -> tuple[
        NDArray[np.int64],
        NDArray[np.int32],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.bool_],
    ]:
        static_col = ~events.event_columns
        if n_rows > 0 and matrix.nnz > 0:
            keep_static = static_col[matrix.indices] & ~(
                (matrix.data == 0.0) & drop_zero[matrix.indices]
            )
            s_row_idx = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(matrix.indptr))
            s_counts = np.bincount(s_row_idx[keep_static], minlength=n_rows).astype(
                np.int64, copy=False
            )
            s_indptr = np.empty(n_rows + 1, dtype=np.int64)
            s_indptr[0] = 0
            np.cumsum(s_counts, out=s_indptr[1:])
            s_ids = matrix.indices[keep_static].astype(np.int32, copy=False) + np.int32(1)
            s_vals = matrix.data[keep_static].astype(np.float32, copy=False)
        else:
            s_counts = np.zeros(n_rows, dtype=np.int64)
            s_indptr = np.zeros(n_rows + 1, dtype=np.int64)
            s_ids = np.empty(0, dtype=np.int32)
            s_vals = np.empty(0, dtype=np.float32)

        e_indices, e_data, e_days = _ensure_sorted_events(events, n_rows)
        raw_e_counts = np.diff(events.indptr).astype(np.int64, copy=False)
        e_counts = np.minimum(raw_e_counts, max_events)
        e_indptr = np.empty(n_rows + 1, dtype=np.int64)
        e_indptr[0] = 0
        np.cumsum(e_counts, out=e_indptr[1:])
        e_total = int(e_indptr[-1])

        if e_total == 0:
            kept_e_ids = np.empty(0, dtype=np.int32)
            kept_e_vals = np.empty(0, dtype=np.float32)
            kept_e_days = np.empty(0, dtype=np.float32)
        elif e_total == e_data.size:
            kept_e_ids = e_indices.astype(np.int32, copy=False) + np.int32(1)
            kept_e_vals = e_data.astype(np.float32, copy=False)
            kept_e_days = e_days.astype(np.float32, copy=False)
        else:
            tail_starts = events.indptr[1:] - e_counts
            take = (
                np.repeat(tail_starts, e_counts)
                + np.arange(e_total, dtype=np.int64)
                - np.repeat(e_indptr[:-1], e_counts)
            )
            kept_e_ids = e_indices[take].astype(np.int32, copy=False) + np.int32(1)
            kept_e_vals = e_data[take].astype(np.float32, copy=False)
            kept_e_days = e_days[take].astype(np.float32, copy=False)

        total_counts = s_counts + e_counts
        indptr = np.empty(n_rows + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(total_counts, out=indptr[1:])
        total_nnz = int(indptr[-1])

        feature_ids = np.empty(total_nnz, dtype=np.int32)
        feature_values = np.empty(total_nnz, dtype=np.float32)
        day_offsets = np.zeros(total_nnz, dtype=np.float32)
        has_time = np.zeros(total_nnz, dtype=np.bool_)

        if s_ids.size > 0:
            s_dest = (
                np.repeat(indptr[:-1], s_counts)
                + np.arange(s_ids.size, dtype=np.int64)
                - np.repeat(s_indptr[:-1], s_counts)
            )
            feature_ids[s_dest] = s_ids
            feature_values[s_dest] = s_vals

        if kept_e_ids.size > 0:
            e_dest = (
                np.repeat(indptr[:-1] + s_counts, e_counts)
                + np.arange(kept_e_ids.size, dtype=np.int64)
                - np.repeat(e_indptr[:-1], e_counts)
            )
            feature_ids[e_dest] = kept_e_ids
            feature_values[e_dest] = kept_e_vals
            day_offsets[e_dest] = kept_e_days
            has_time[e_dest] = True

        return indptr, feature_ids, feature_values, day_offsets, has_time

    def __len__(self) -> int:
        return self._n_rows

    @property
    def has_temporal_events(self) -> bool:
        """Whether this dataset emits dated-event timing tensors."""
        return self._has_temporal_events

    @property
    def n_features(self) -> int:
        """Number of covariate columns in the source feature reference."""
        return self._n_features

    @property
    def lengths(self) -> NDArray[np.int64]:
        """Read-only per-row token counts of shape ``(len(self),)``."""
        return self._lengths


def collate_token_batch(
    dataset: TokenDataset,
    indices: Sequence[int] | NDArray[np.int64],
) -> TokenBatch:
    """Collate the selected rows of ``dataset`` into a per-batch padded `TokenBatch`.

    Padding length is ``max(1, max(lengths of indices))``, so batches are padded only to
    their own longest sequence rather than cohort-wide. Empty rows yield ``lengths[i] == 0``
    and an all-``False`` mask even when ``L >= 1``.
    """
    raw = np.asarray(indices)
    if raw.ndim != 1 or raw.size == 0:
        raise DataError(
            message(
                "Batch indices must be a non-empty 1D sequence of row positions.",
                "At least one row index is required to collate a TokenBatch.",
                "Pass one or more valid 0-based row indices, or use iter_batches for empty sets.",
                raw.shape,
            )
        )
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise DataError(
            message(
                "Batch indices must contain integer row positions.",
                f"Got array dtype {raw.dtype}.",
                "Pass 0-based integer row indices.",
                str(raw.dtype),
            )
        )
    idx = raw.astype(np.int64, copy=False)
    n_rows = len(dataset)
    if bool(np.any((idx < 0) | (idx >= n_rows))):
        bad = int(idx[(idx < 0) | (idx >= n_rows)][0])
        raise DataError(
            message(
                f"Batch index {bad} is out of range for dataset of length {n_rows}.",
                f"Valid row indices are 0 to {n_rows - 1}."
                if n_rows > 0
                else "The dataset is empty.",
                "Pass valid 0-based row positions within range(len(dataset)).",
                bad,
            )
        )

    batch_size = int(idx.size)
    row_lengths = dataset.lengths[idx].copy()
    max_len = max(1, int(np.max(row_lengths)))

    feature_ids = np.zeros((batch_size, max_len), dtype=np.int64)
    feature_values = np.zeros((batch_size, max_len), dtype=np.float32)
    mask = np.zeros((batch_size, max_len), dtype=np.bool_)
    day_offsets: NDArray[np.float32] | None = (
        np.zeros((batch_size, max_len), dtype=np.float32) if dataset.has_temporal_events else None
    )
    has_time: NDArray[np.bool_] | None = (
        np.zeros((batch_size, max_len), dtype=np.bool_) if dataset.has_temporal_events else None
    )

    total = int(row_lengths.sum())
    if total > 0:
        starts = dataset._indptr[idx]
        batch_indptr = np.empty(batch_size + 1, dtype=np.int64)
        batch_indptr[0] = 0
        np.cumsum(row_lengths, out=batch_indptr[1:])
        positions = np.arange(total, dtype=np.int64) - np.repeat(batch_indptr[:-1], row_lengths)
        src = np.repeat(starts, row_lengths) + positions
        rows = np.repeat(np.arange(batch_size, dtype=np.int64), row_lengths)

        feature_ids[rows, positions] = dataset._feature_ids[src]
        feature_values[rows, positions] = dataset._feature_values[src]
        mask[rows, positions] = True
        if day_offsets is not None and has_time is not None:
            assert dataset._day_offsets is not None and dataset._has_time is not None
            day_offsets[rows, positions] = dataset._day_offsets[src]
            has_time[rows, positions] = dataset._has_time[src]

    torch = import_torch()
    return TokenBatch(
        feature_ids=torch.from_numpy(feature_ids),
        feature_values=torch.from_numpy(feature_values),
        mask=torch.from_numpy(mask),
        day_offsets=None if day_offsets is None else torch.from_numpy(day_offsets),
        has_time=None if has_time is None else torch.from_numpy(has_time),
        lengths=torch.from_numpy(row_lengths),
    )


def _yield_batches(
    dataset: TokenDataset,
    *,
    order: NDArray[np.int64],
    batch_size: int,
    targets: NDArray[np.float32] | None,
    torch: Any,
) -> Iterator[tuple[TokenBatch, Any | None]]:
    n_rows = int(order.size)
    for start in range(0, n_rows, batch_size):
        batch_idx = order[start : start + batch_size]
        batch = collate_token_batch(dataset, batch_idx)
        batch_targets = None if targets is None else torch.from_numpy(targets[batch_idx].copy())
        yield batch, batch_targets


def iter_batches(
    dataset: TokenDataset,
    *,
    batch_size: int,
    targets: NDArray[np.bool_] | None = None,
    shuffle: bool = False,
    seed: int = 0,
) -> Iterator[tuple[TokenBatch, Any | None]]:
    """Iterate over per-batch collated ``(TokenBatch, targets)`` pairs.

    Validates ``batch_size`` and ``targets`` eagerly before yielding. When ``len(dataset)``
    is ``0``, returns an empty iterator. When ``shuffle=True``, row order is generated
    deterministically using a seeded ``torch.Generator`` and ``torch.randperm``.
    """
    if not is_int(batch_size) or int(batch_size) < 1:
        raise SpecError(
            message(
                "batch_size must be a whole number >= 1.",
                "Each mini-batch contains at least one cohort entry.",
                "Pass a positive integer for batch_size.",
                batch_size,
            )
        )
    if not is_int(seed):
        raise SpecError(
            message(
                "seed must be an integer.",
                "Deterministic batch shuffling requires an integer RNG seed.",
                "Pass an integer for seed.",
                seed,
            )
        )
    n_rows = len(dataset)
    target_f32: NDArray[np.float32] | None = None
    if targets is not None:
        target_arr = np.asarray(targets)
        if target_arr.shape != (n_rows,):
            raise DataError(
                message(
                    "targets shape does not match dataset length.",
                    f"Expected shape ({n_rows},), got {target_arr.shape}.",
                    "Pass one target value per row of the TokenDataset.",
                    (n_rows, target_arr.shape),
                )
            )
        target_f32 = target_arr.astype(np.float32, copy=True)
        if target_f32.size and not bool(np.all(np.isfinite(target_f32))):
            raise DataError(
                message(
                    "targets contain an infinite or NaN value.",
                    "Neural network losses require finite target values.",
                    "Pass a finite boolean or numeric target array.",
                    "non-finite",
                )
            )

    torch = import_torch()
    if n_rows == 0:
        return iter(())

    step = int(batch_size)
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        order = torch.randperm(n_rows, generator=generator).numpy().astype(np.int64, copy=False)
    else:
        order = np.arange(n_rows, dtype=np.int64)
    return _yield_batches(
        dataset,
        order=order,
        batch_size=step,
        targets=target_f32,
        torch=torch,
    )
