"""Implementations of the built-in preprocessing steps.

Each ``fit_*`` function learns from the training features only and returns a fitted
step; each ``load_*`` function rebuilds a fitted step from its JSON-compatible state. A
fitted step identifies covariates by ``covariate_id``, not by column position, so it can
be replayed on features whose columns differ from the training columns.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from prognos._engine.native import canonical_csr, native_module
from prognos._errors import DataError, message
from prognos.extend import Features, FittedStep, TrainingData

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from scipy.sparse import csr_matrix

__all__ = [
    "FittedImputation",
    "FittedLogTransform",
    "FittedPresenceIndicators",
    "FittedQuantileSplines",
    "FittedRemoval",
    "FittedScaling",
    "FittedScreenedInteractions",
    "fit_impute",
    "fit_log_transform",
    "fit_normalize_max",
    "fit_presence_indicators",
    "fit_quantile_splines",
    "fit_remove_rare",
    "fit_remove_redundant",
    "fit_screened_interactions",
    "load_imputation",
    "load_log_transform",
    "load_presence_indicators",
    "load_quantile_splines",
    "load_removal",
    "load_scaling",
    "load_screened_interactions",
]


def _covariate_ids(features: Features) -> NDArray[np.int64]:
    column = features.reference.column("covariate_id")
    return np.asarray(column.to_numpy(zero_copy_only=False), dtype=np.int64)


def _absence_is_unknown(features: Features) -> NDArray[np.bool_]:
    """Return, per column, whether an absent value is unknown rather than zero.

    These are the covariates with ``missing_means_zero`` false, such as measurement
    values. For them a stored entry is a recorded value, even when it is exactly 0.
    """
    reference = features.reference
    if "missing_means_zero" not in reference.column_names:
        return np.zeros(features.shape[1], dtype=np.bool_)
    return np.array(
        [flag is False for flag in reference.column("missing_means_zero").to_pylist()],
        dtype=np.bool_,
    )


_CHUNK_NNZ = 4_000_000


def _present_counts(features: Features) -> NDArray[np.int64]:
    """Return the number of rows in which each covariate is present.

    A covariate whose absence means zero is present where it is non-zero. A covariate
    whose absence is unknown is present where it is stored, so a recorded 0 counts.
    """
    matrix = features.to_csr()
    n_cols = matrix.shape[1]
    if matrix.nnz == 0:
        return np.zeros(n_cols, dtype=np.int64)
    native = native_module()
    if native is not None:
        has_unknown = "missing_means_zero" in features.reference.column_names
        unk = _absence_is_unknown(features) if has_unknown else None
        if unk is not None and not bool(np.any(unk)):
            unk = None
        counts_native: NDArray[np.int64] = native.present_counts_csr(
            matrix.indices, matrix.data, unk, n_cols
        )
        return counts_native
    has_zero = bool(np.any(matrix.data == 0))
    if not has_zero:
        return np.bincount(matrix.indices, minlength=n_cols).astype(np.int64)
    unknown = _absence_is_unknown(features)
    if not bool(np.any(unknown)):
        return np.bincount(matrix.indices[matrix.data != 0], minlength=n_cols).astype(np.int64)
    nonzero = np.bincount(matrix.indices[matrix.data != 0], minlength=n_cols)
    stored = np.bincount(matrix.indices, minlength=n_cols)
    counts: NDArray[np.int64] = np.where(unknown, stored, nonzero)
    return counts


def _row_chunks_by_nnz(
    indptr: NDArray[np.integer[Any]], target_nnz: int = _CHUNK_NNZ
) -> list[tuple[int, int]]:
    """Split matrix rows into contiguous chunks of at most ``target_nnz`` non-zeros."""
    n_rows = int(indptr.size) - 1
    if n_rows <= 0:
        return []
    chunks: list[tuple[int, int]] = []
    r0 = 0
    while r0 < n_rows:
        start_ptr = int(indptr[r0])
        if int(indptr[-1]) - start_ptr <= target_nnz:
            chunks.append((r0, n_rows))
            break
        limit = start_ptr + target_nnz
        r1 = int(np.searchsorted(indptr, limit, side="right")) - 1
        r1 = max(r1, r0 + 1)
        chunks.append((r0, r1))
        r0 = r1
    return chunks


def _filter_csr_columns(matrix: csr_matrix, keep: NDArray[np.intp]) -> csr_matrix:
    """Return ``matrix[:, keep]`` in two streaming passes without SciPy sparse matmat."""
    from scipy.sparse import csr_matrix

    n_rows, n_cols = matrix.shape
    n_keep = int(keep.size)
    if n_keep == 0 or n_rows == 0 or matrix.nnz == 0:
        empty = csr_matrix((n_rows, n_keep), dtype=matrix.data.dtype)
        return canonical_csr(empty.indptr, empty.indices, empty.data, (n_rows, n_keep))
    native = native_module()
    if native is not None:
        indptr, indices, data = native.filter_csr_columns(
            matrix.indptr,
            matrix.indices,
            matrix.data,
            np.ascontiguousarray(keep, dtype=np.int64),
            n_cols,
        )
        return canonical_csr(indptr, indices, data, (n_rows, n_keep))
    remap = np.full(n_cols, -1, dtype=np.int32)
    remap[keep] = np.arange(n_keep, dtype=np.int32)
    indptr = matrix.indptr
    indices = matrix.indices
    data = matrix.data
    chunks = _row_chunks_by_nnz(indptr)
    row_counts = np.zeros(n_rows, dtype=np.int64)
    for r0, r1 in chunks:
        p0, p1 = int(indptr[r0]), int(indptr[r1])
        if p1 == p0:
            continue
        m = remap[indices[p0:p1]] >= 0
        cs = np.empty(p1 - p0 + 1, dtype=np.int64)
        cs[0] = 0
        np.cumsum(m, out=cs[1:])
        local_ptr = indptr[r0 : r1 + 1] - p0
        row_counts[r0:r1] = cs[local_ptr[1:]] - cs[local_ptr[:-1]]
    new_nnz = int(row_counts.sum())
    index_dtype = np.int32 if max(new_nnz, n_keep) <= np.iinfo(np.int32).max else np.int64
    new_indptr = np.zeros(n_rows + 1, dtype=index_dtype)
    np.cumsum(row_counts, out=new_indptr[1:])
    del row_counts
    new_indices = np.empty(new_nnz, dtype=index_dtype)
    new_data = np.empty(new_nnz, dtype=data.dtype)
    for r0, r1 in chunks:
        p0, p1 = int(indptr[r0]), int(indptr[r1])
        dst0, dst1 = int(new_indptr[r0]), int(new_indptr[r1])
        if dst1 == dst0:
            continue
        mapped = remap[indices[p0:p1]]
        m = mapped >= 0
        new_indices[dst0:dst1] = mapped[m]
        new_data[dst0:dst1] = data[p0:p1][m]
    out = csr_matrix((new_data, new_indices, new_indptr), shape=(n_rows, n_keep), copy=False)
    out.has_sorted_indices = bool(matrix.has_sorted_indices)
    out.has_canonical_format = bool(matrix.has_canonical_format)
    for arr in (new_data, new_indices, new_indptr):
        arr.flags.writeable = False
    return out


class FittedRemoval(FittedStep):
    """A fitted step that drops a fixed set of covariates."""

    __slots__ = ("_removed",)

    def __init__(self, removed: Sequence[int]) -> None:
        self._removed = np.unique(np.asarray(removed, dtype=np.int64))
        self._removed.flags.writeable = False

    def transform(self, features: Features) -> Features:
        """Return the features without the removed covariates."""
        keep = np.flatnonzero(~np.isin(_covariate_ids(features), self._removed))
        if keep.size == features.shape[1]:
            return features
        matrix = _filter_csr_columns(features.to_csr(), keep)
        # Features.to_csr() comes from canonical storage; column filtering keeps uniqueness.
        matrix.has_sorted_indices = True
        matrix.has_canonical_format = True
        events = getattr(features, "_events", None)
        return Features._from_canonical_csr(
            matrix,
            features.reference.take(keep),
            row_ids=features.row_ids,
            events=None if events is None else events.filter_columns(keep),
        )

    def state(self) -> Mapping[str, Any]:
        """Return ``{"removed_covariate_ids": [...]}``."""
        return {"removed_covariate_ids": [int(i) for i in self._removed]}


class FittedScaling(FittedStep):
    """A fitted step that divides each listed covariate by a factor.

    Zeros stay zero, and the sparsity pattern is kept: a stored 0 stays stored.
    """

    __slots__ = ("_factors", "_ids")

    def __init__(self, covariate_ids: Sequence[int], factors: Sequence[float]) -> None:
        ids = np.asarray(covariate_ids, dtype=np.int64)
        values = np.asarray(factors, dtype=np.float64)
        order = np.argsort(ids, kind="stable")
        self._ids, self._factors = ids[order], values[order]
        self._ids.flags.writeable = False
        self._factors.flags.writeable = False

    def transform(self, features: Features) -> Features:
        """Return the features with each listed covariate divided by its factor."""
        ids = _covariate_ids(features)
        scale = np.ones(ids.size, dtype=np.float64)
        if self._ids.size and ids.size:
            where = np.minimum(np.searchsorted(self._ids, ids), self._ids.size - 1)
            found = self._ids[where] == ids
            scale[found] = self._factors[where[found]]
        changed = scale != 1.0
        if not bool(np.any(changed)):
            return features
        matrix = features.to_csr()
        events = getattr(features, "_events", None)
        if matrix.nnz == 0:
            if events is None:
                return features
            matrix.has_canonical_format = True
            return Features._from_canonical_csr(
                matrix,
                features.reference,
                row_ids=features.row_ids,
                events=events.scale_values(scale),
            )
        native = native_module()
        if native is not None:
            data = native.scale_csr_data(matrix.indices, matrix.data, scale)
        elif int(np.count_nonzero(changed)) * 4 < ids.size:
            hit = changed[matrix.indices]
            if not bool(np.any(hit)):
                if events is None:
                    return features
                matrix.has_canonical_format = True
                return Features._from_canonical_csr(
                    matrix,
                    features.reference,
                    row_ids=features.row_ids,
                    events=events.scale_values(scale),
                )
            if matrix.data.dtype == np.float32:
                data = matrix.data.astype(np.float32, copy=True)
                data[hit] = (data[hit].astype(np.float64) / scale[matrix.indices[hit]]).astype(
                    np.float32
                )
            else:
                data = matrix.data.astype(np.float64, copy=True)
                data[hit] /= scale[matrix.indices[hit]]
        elif matrix.data.dtype == np.float32:
            data = np.asarray(
                matrix.data.astype(np.float64) / scale[matrix.indices], dtype=np.float32
            )
        else:
            data = np.asarray(matrix.data / scale[matrix.indices], dtype=np.float64)
        if data.dtype == np.float32 and not bool(np.isfinite(data).all()):
            if bool(np.isfinite(matrix.data).all()):
                data = np.asarray(
                    matrix.data.astype(np.float64) / scale[matrix.indices], dtype=np.float64
                )
        scaled = canonical_csr(matrix.indptr, matrix.indices, data, matrix.shape)
        return Features._from_canonical_csr(
            scaled,
            features.reference,
            row_ids=features.row_ids,
            events=None if events is None else events.scale_values(scale),
        )

    def state(self) -> Mapping[str, Any]:
        """Return ``{"covariate_ids": [...], "factors": [...]}``."""
        return {
            "covariate_ids": [int(i) for i in self._ids],
            "factors": [float(f) for f in self._factors],
        }


class FittedLogTransform(FittedStep):
    """A fitted step that applies ``sign(x) * log1p(|x|)`` to listed covariates.

    Zeros stay zero, absent entries stay absent, and the sparsity pattern is preserved.
    """

    __slots__ = ("_ids",)

    def __init__(self, covariate_ids: Sequence[int]) -> None:
        ids = np.unique(np.asarray(covariate_ids, dtype=np.int64))
        ids.flags.writeable = False
        self._ids = ids

    def transform(self, features: Features) -> Features:
        """Return features with each listed covariate transformed by ``sign(x) * log1p(|x|)``."""
        ids = _covariate_ids(features)
        if not self._ids.size or not ids.size:
            return features
        where = np.minimum(np.searchsorted(self._ids, ids), self._ids.size - 1)
        apply_mask = self._ids[where] == ids
        if not bool(np.any(apply_mask)):
            return features
        matrix = features.to_csr()
        events = getattr(features, "_events", None)
        if matrix.nnz == 0:
            if events is None:
                return features
            matrix.has_canonical_format = True
            return Features._from_canonical_csr(
                matrix,
                features.reference,
                row_ids=features.row_ids,
                events=events.log_transform_values(apply_mask),
            )
        native = native_module()
        if native is not None:
            data = native.log_transform_csr(matrix.indices, matrix.data, apply_mask)
        else:
            hit = apply_mask[matrix.indices]
            if not bool(np.any(hit)):
                if events is None:
                    return features
                matrix.has_canonical_format = True
                return Features._from_canonical_csr(
                    matrix,
                    features.reference,
                    row_ids=features.row_ids,
                    events=events.log_transform_values(apply_mask),
                )
            if matrix.data.dtype == np.float32:
                data = matrix.data.astype(np.float32, copy=True)
                vals = data[hit].astype(np.float64)
                data[hit] = (np.sign(vals) * np.log1p(np.abs(vals))).astype(np.float32)
            else:
                data = matrix.data.astype(np.float64, copy=True)
                vals = data[hit]
                data[hit] = np.sign(vals) * np.log1p(np.abs(vals))
        transformed = canonical_csr(matrix.indptr, matrix.indices, data, matrix.shape)
        return Features._from_canonical_csr(
            transformed,
            features.reference,
            row_ids=features.row_ids,
            events=None if events is None else events.log_transform_values(apply_mask),
        )

    def state(self) -> Mapping[str, Any]:
        """Return ``{"covariate_ids": [...]}``."""
        return {"covariate_ids": [int(i) for i in self._ids]}


def _is_recency_flags(features: Features) -> NDArray[np.bool_]:
    """Return per-column flags for ``Concepts(value='recency')`` covariates."""
    reference = features.reference
    n_cols = features.shape[1]
    if "analysis" not in reference.column_names:
        return np.zeros(n_cols, dtype=np.bool_)
    analyses = reference.column("analysis").to_pylist()
    return np.array(
        [
            isinstance(a, str) and a.startswith("Concepts{") and '"value":"recency"' in a
            for a in analyses
        ],
        dtype=np.bool_,
    )


def _redundant_recency_flags(features: Features) -> NDArray[np.bool_]:
    """Return per-column flags for recency columns shadowed by a same-window count/presence."""
    reference = features.reference
    n_cols = features.shape[1]
    if "analysis" not in reference.column_names or n_cols == 0:
        return np.zeros(n_cols, dtype=np.bool_)
    analyses = reference.column("analysis").to_pylist()
    has_recency = any(
        isinstance(a, str) and a.startswith("Concepts{") and '"value":"recency"' in a
        for a in analyses
    )
    if not has_recency:
        return np.zeros(n_cols, dtype=np.bool_)

    rows = reference.to_pylist()
    covered: set[tuple[Any, ...]] = set()
    recency_keys: list[tuple[int, tuple[Any, ...]]] = []
    parsed_cache: dict[str, tuple[str, bool, bool, str] | None] = {}

    for j, row in enumerate(rows):
        ident = row.get("analysis")
        if not isinstance(ident, str) or not ident.startswith("Concepts{"):
            continue
        parsed = parsed_cache.get(ident)
        if ident not in parsed_cache:
            try:
                spec = json.loads(ident[len("Concepts") :])
                parsed = (
                    str(spec.get("domain", "")),
                    bool(spec.get("eras", False)),
                    bool(spec.get("ancestors", False)),
                    str(spec.get("value", "presence")),
                )
            except (ValueError, TypeError, AttributeError):
                parsed = None
            parsed_cache[ident] = parsed
        if parsed is None:
            continue
        domain, eras, ancestors, val_kind = parsed
        key = (
            domain,
            eras,
            ancestors,
            row.get("concept_id"),
            row.get("window_start"),
            row.get("window_end"),
        )
        if val_kind in ("presence", "count"):
            covered.add(key)
        elif val_kind == "recency":
            recency_keys.append((j, key))

    out = np.zeros(n_cols, dtype=np.bool_)
    for j, key in recency_keys:
        if key in covered:
            out[j] = True
    return out


def fit_log_transform(features: Features, columns: str = "counts") -> FittedLogTransform:
    """Select non-binary covariates to log1p-transform from training metadata."""
    ids = _covariate_ids(features)
    n_cols = ids.size
    if n_cols == 0:
        return FittedLogTransform(())
    reference = features.reference
    if "is_binary" in reference.column_names:
        is_binary = np.array(
            [bool(flag) for flag in reference.column("is_binary").to_pylist()],
            dtype=np.bool_,
        )
    else:
        matrix = features.to_csr()
        is_binary = np.ones(n_cols, dtype=np.bool_)
        if matrix.nnz:
            non_one = matrix.data != 1.0
            if bool(np.any(non_one)):
                is_binary[matrix.indices[non_one]] = False
    unknown = _absence_is_unknown(features)
    is_recency = _is_recency_flags(features)
    selected = (~is_binary) & (~unknown) & (~is_recency) if columns == "counts" else ~is_binary
    return FittedLogTransform(ids[selected].tolist())


def load_log_transform(state: Mapping[str, Any]) -> FittedLogTransform:
    """Rebuild a `FittedLogTransform` from its state."""
    return FittedLogTransform(_int_list(state, "covariate_ids"))


def fit_remove_rare(
    features: Features,
    min_fraction: float,
    *,
    min_count: int | None = None,
) -> FittedRemoval:
    """Learn which covariates are present in fewer than the required training rows.

    A measurement recorded as exactly 0 is present (see `_present_counts`).
    """
    counts = _present_counts(features)
    threshold = float(min_fraction) * features.n_rows
    if min_count is not None:
        threshold = max(threshold, float(min_count))
    rare = counts < threshold
    return FittedRemoval(_covariate_ids(features)[rare].tolist())


def fit_normalize_max(features: Features) -> FittedScaling:
    """Learn the largest absolute value of each covariate.

    Covariates that are zero in every training row are left as they are.
    """
    matrix = features.to_csr()
    n_cols = matrix.shape[1]
    native = native_module()
    if native is not None and matrix.nnz:
        largest = native.normalize_max_csr(matrix.indices, matrix.data, n_cols)
    else:
        largest = np.zeros(n_cols, dtype=np.float64)
        if matrix.nnz:
            non_one = matrix.data != 1.0
            if bool(np.all(non_one)):
                np.maximum.at(largest, matrix.indices, np.abs(matrix.data))
            else:
                has_one = np.zeros(n_cols, dtype=np.bool_)
                has_one[matrix.indices[~non_one]] = True
                largest[has_one] = 1.0
                if bool(np.any(non_one)):
                    np.maximum.at(largest, matrix.indices[non_one], np.abs(matrix.data[non_one]))
    used = largest > 0
    return FittedScaling(_covariate_ids(features)[used].tolist(), largest[used].tolist())


def _percentiles_with_zeros(values: NDArray[np.float64], n_rows: int) -> tuple[float, float, float]:
    """Return exact 25th, 50th, 75th percentiles including ``n_rows - len(values)`` zeros."""
    if values.size == n_rows:
        q25, q50, q75 = np.percentile(values, [25.0, 50.0, 75.0])
        return float(q25), float(q50), float(q75)
    positions = [(p / 100.0) * (n_rows - 1) for p in (25.0, 50.0, 75.0)]
    min_idx = math.floor(positions[0])
    max_idx = math.ceil(positions[2])
    neg_mask = values < 0.0
    pos_mask = values > 0.0
    n_neg = int(np.count_nonzero(neg_mask))
    n_pos = int(np.count_nonzero(pos_mask))
    pos_start = n_rows - n_pos
    if max_idx < pos_start and min_idx >= n_neg:
        return 0.0, 0.0, 0.0
    neg = np.sort(values[neg_mask]) if min_idx < n_neg else np.empty(0, dtype=np.float64)
    pos = np.sort(values[pos_mask]) if max_idx >= pos_start else np.empty(0, dtype=np.float64)

    def at(index: int) -> float:
        if index < n_neg:
            return float(neg[index])
        if index >= pos_start:
            return float(pos[index - pos_start])
        return 0.0

    out: list[float] = []
    for pos_f in positions:
        lo = math.floor(pos_f)
        hi = math.ceil(pos_f)
        v_lo = at(lo)
        out.append(v_lo if lo == hi else v_lo + (pos_f - lo) * (at(hi) - v_lo))
    return out[0], out[1], out[2]


class FittedRobustScaling(FittedStep):
    """A fitted robust normalisation: centre, scale and squash each listed covariate.

    Each value ``x`` becomes ``z / sqrt(1 + (z / 3) ** 2)`` with
    ``z = (x - median) / iqr``. For covariates whose absence means zero (counts and
    scores), unstored entries represent ``x = 0``: when ``median == 0`` they stay
    unstored ``0`` (preserving sparsity), and when ``median != 0`` they are transformed
    from ``0`` so ordering is preserved. For covariates whose absence is unknown
    (measurements), unstored entries are left alone, and a stored value that becomes
    ``0`` stays stored.
    """

    __slots__ = ("_ids", "_iqrs", "_medians", "_missing_means_zero")

    def __init__(
        self,
        covariate_ids: Sequence[int],
        medians: Sequence[float],
        iqrs: Sequence[float],
        missing_means_zero: Sequence[bool] | None = None,
    ) -> None:
        ids = np.asarray(covariate_ids, dtype=np.int64)
        order = np.argsort(ids, kind="stable")
        self._ids = ids[order]
        self._medians = np.asarray(medians, dtype=np.float64)[order]
        self._iqrs = np.asarray(iqrs, dtype=np.float64)[order]
        mmz = (
            np.zeros(ids.size, dtype=np.bool_)
            if missing_means_zero is None
            else np.asarray(missing_means_zero, dtype=np.bool_)
        )
        self._missing_means_zero = mmz[order]
        for array in (self._ids, self._medians, self._iqrs, self._missing_means_zero):
            array.flags.writeable = False

    def transform(self, features: Features) -> Features:
        """Return the features with each listed covariate centred, scaled and squashed."""
        from scipy.sparse import coo_matrix, csr_matrix

        ids = _covariate_ids(features)
        median = np.zeros(ids.size, dtype=np.float64)
        iqr = np.ones(ids.size, dtype=np.float64)
        listed = np.zeros(ids.size, dtype=bool)
        fill_zero_mask = np.zeros(ids.size, dtype=bool)
        if self._ids.size and ids.size:
            where = np.minimum(np.searchsorted(self._ids, ids), self._ids.size - 1)
            listed = self._ids[where] == ids
            matched = where[listed]
            median[listed] = self._medians[matched]
            iqr[listed] = self._iqrs[matched]
            fill_zero_mask[listed] = self._missing_means_zero[matched] & (
                self._medians[matched] != 0.0
            )
        matrix = features.to_csr()
        events = getattr(features, "_events", None)
        n_rows, n_cols = matrix.shape
        if not bool(np.any(listed)):
            return features
        fill_cols = (
            np.flatnonzero(fill_zero_mask).astype(np.int64, copy=False)
            if n_rows > 0 and bool(np.any(fill_zero_mask))
            else np.empty(0, dtype=np.int64)
        )
        native = native_module()
        if native is not None and (fill_cols.size == 0 or matrix.has_sorted_indices):
            if fill_cols.size:
                z0 = -median[fill_cols] / iqr[fill_cols]
                fill_vals = np.asarray(z0 / np.sqrt(1.0 + (z0 / 3.0) ** 2), dtype=np.float64)
            else:
                fill_vals = np.empty(0, dtype=np.float64)
            out_indptr, out_indices, out_data = native.robust_scale_csr(
                matrix.indptr,
                matrix.indices,
                matrix.data,
                listed,
                median,
                iqr,
                fill_cols,
                fill_vals,
                n_cols,
            )
            scaled = canonical_csr(
                matrix.indptr if out_indptr is None else out_indptr,
                matrix.indices if out_indices is None else out_indices,
                out_data,
                matrix.shape,
            )
            return Features._from_canonical_csr(
                scaled,
                features.reference,
                row_ids=features.row_ids,
                events=None if events is None else events.robust_scale_values(listed, median, iqr),
            )
        columns = matrix.indices
        z = (matrix.data - median[columns]) / iqr[columns]
        data = np.where(listed[columns], z / np.sqrt(1.0 + (z / 3.0) ** 2), matrix.data)
        data.flags.writeable = False
        scaled = csr_matrix((data, matrix.indices, matrix.indptr), shape=matrix.shape, copy=False)
        if n_rows > 0 and fill_cols.size:
            by_column = _filter_csr_columns(matrix, fill_cols).tocsc()
            fill_rows: list[NDArray[np.int64]] = []
            fill_columns: list[NDArray[np.int64]] = []
            fill_values: list[NDArray[np.float64]] = []
            for col_pos, j in enumerate(fill_cols.tolist()):
                start = int(by_column.indptr[col_pos])
                end = int(by_column.indptr[col_pos + 1])
                if end - start == n_rows:
                    continue
                mask = np.ones(n_rows, dtype=np.bool_)
                mask[by_column.indices[start:end]] = False
                missing = np.flatnonzero(mask).astype(np.int64, copy=False)
                z0 = -median[j] / iqr[j]
                v0 = float(z0 / math.sqrt(1.0 + (z0 / 3.0) ** 2))
                fill_rows.append(missing)
                fill_columns.append(np.full(missing.size, j, dtype=np.int64))
                fill_values.append(np.full(missing.size, v0, dtype=np.float64))
            if fill_rows:
                stored = scaled.tocoo()
                scaled = coo_matrix(
                    (
                        np.concatenate([stored.data, *fill_values]),
                        (
                            np.concatenate([stored.row, *fill_rows]),
                            np.concatenate([stored.col, *fill_columns]),
                        ),
                    ),
                    shape=matrix.shape,
                ).tocsr()
        return Features.from_csr(
            scaled,
            features.reference,
            row_ids=features.row_ids,
            events=None if events is None else events.robust_scale_values(listed, median, iqr),
        )

    def state(self) -> Mapping[str, Any]:
        """Return the JSON-compatible state of this fitted robust scaling step."""
        return {
            "covariate_ids": [int(i) for i in self._ids],
            "medians": [float(m) for m in self._medians],
            "iqrs": [float(q) for q in self._iqrs],
            "missing_means_zero": [bool(flag) for flag in self._missing_means_zero],
        }


def fit_normalize_robust(features: Features) -> FittedRobustScaling:
    """Learn the median and interquartile range of each non-binary covariate.

    For covariates whose absence means zero (``missing_means_zero`` true or omitted),
    implicit zeros in unstored rows are included in the median and interquartile range.
    For covariates whose absence is unknown (``missing_means_zero`` false), quantiles
    are taken over stored values only. An interquartile range of 0 counts as 1. Binary
    covariates are left alone. Without an ``is_binary`` column in the reference, a
    covariate counts as binary when every stored value is 1.
    """
    matrix = features.to_csr()
    n_rows, n_cols = matrix.shape
    if n_rows == 0 or n_cols == 0:
        return FittedRobustScaling((), (), (), ())
    ids = _covariate_ids(features)
    reference = features.reference
    binary: list[bool] | None = None
    if "is_binary" in reference.column_names:
        binary = [bool(b) for b in reference.column("is_binary").to_pylist()]
        candidate_cols = np.array([j for j in range(n_cols) if not binary[j]], dtype=np.intp)
        if candidate_cols.size == 0:
            return FittedRobustScaling((), (), (), ())
        by_column = _filter_csr_columns(matrix, candidate_cols).tocsc()
    else:
        candidate_cols = np.arange(n_cols, dtype=np.intp)
        by_column = matrix.tocsc()
    unknown = _absence_is_unknown(features)
    chosen: list[int] = []
    medians: list[float] = []
    iqrs: list[float] = []
    means_zero: list[bool] = []
    for col_pos, column in enumerate(candidate_cols.tolist()):
        values = by_column.data[by_column.indptr[col_pos] : by_column.indptr[col_pos + 1]]
        if values.size == 0:
            continue
        if binary is None and bool(np.all(values == 1.0)):
            continue
        vals_f64 = values.astype(np.float64, copy=False)
        mmz = not bool(unknown[column])
        if mmz:
            q25, q50, q75 = _percentiles_with_zeros(vals_f64, n_rows)
        else:
            q25, q50, q75 = (float(q) for q in np.percentile(vals_f64, [25.0, 50.0, 75.0]))
        chosen.append(int(ids[column]))
        medians.append(float(q50))
        iqrs.append(float(q75 - q25) or 1.0)
        means_zero.append(mmz)
    return FittedRobustScaling(chosen, medians, iqrs, means_zero)


def load_robust_scaling(state: Mapping[str, Any]) -> FittedRobustScaling:
    """Rebuild a `FittedRobustScaling` from its state."""
    ids = _int_list(state, "covariate_ids")
    medians, iqrs = state.get("medians"), state.get("iqrs")

    def numbers(values: object) -> bool:
        return (
            isinstance(values, list)
            and len(values) == len(ids)
            and all(isinstance(v, int | float) and not isinstance(v, bool) for v in values)
        )

    if (
        not numbers(medians)
        or not numbers(iqrs)
        or not all(q > 0 for q in cast("list[float]", iqrs))
    ):
        raise DataError(
            message(
                "The fitted step's medians and ranges are not one number per covariate.",
                "Each listed covariate is centred on its median and divided by its "
                "interquartile range, which must be positive.",
                "Load a model file written by prognos, without editing it.",
                (type(medians).__name__, type(iqrs).__name__),
            )
        )
    raw_mmz = state.get("missing_means_zero")
    if raw_mmz is None:
        mmz: list[bool] = [False] * len(ids)
    elif (
        isinstance(raw_mmz, list)
        and len(raw_mmz) == len(ids)
        and all(isinstance(v, bool) for v in raw_mmz)
    ):
        mmz = list(raw_mmz)
    else:
        raise DataError(
            message(
                "The fitted step's missing_means_zero flags are not one boolean per covariate.",
                "Each listed covariate records whether absence means zero or missing.",
                "Load a model file written by prognos, without editing it.",
                type(raw_mmz).__name__,
            )
        )
    return FittedRobustScaling(
        ids,
        [float(m) for m in cast("list[float]", medians)],
        [float(q) for q in cast("list[float]", iqrs)],
        mmz,
    )


_MEASUREMENT_AGG_RANK: dict[str, int] = {
    "last": 0,
    "mean": 1,
    "min": 2,
    "max": 3,
    "count": 4,
    "std": 5,
}


def _parse_measurement_analysis(ident: object) -> tuple[str, str, bool] | None:
    """Return ``(domain, aggregate, as_range_groups)`` for a MeasurementValues analysis id."""
    if not isinstance(ident, str) or not ident.startswith("MeasurementValues{"):
        return None
    try:
        spec = json.loads(ident[len("MeasurementValues") :])
    except (ValueError, TypeError):
        return None
    if not isinstance(spec, Mapping):
        return None
    return (
        str(spec.get("domain", "measurement")),
        str(spec.get("aggregate", "")),
        bool(spec.get("as_range_groups", False)),
    )


def _analysis_family(ident: object) -> str:
    """Return a coarse analysis family label for scoping cross-window concept support."""
    if not isinstance(ident, str) or not ident:
        return ""
    if ident.startswith("Concepts{"):
        try:
            spec = json.loads(ident[len("Concepts") :])
            if isinstance(spec, Mapping):
                return f"Concepts:{spec.get('domain', '')}"
        except (ValueError, TypeError):
            pass
        return "Concepts"
    if ident.startswith("MeasurementValues{"):
        parsed = _parse_measurement_analysis(ident)
        if parsed is not None:
            return f"MeasurementValues:{parsed[0]}"
        return "MeasurementValues"
    return ident.split("{", 1)[0]


def _duplicate_column_ranks(
    features: Features,
    ids: NDArray[np.int64],
    counts: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Return dense leaf-first integer ranks (smaller wins) for duplicate-column tie-breaking.

    Prioritises ``Demographics`` ahead of clinical features and raw features ahead of
    derived ``PresenceIndicators``, uses family-scoped cross-window set inclusion
    (``leaf <= parent <= grandparent``) to prefer specific concepts and narrow windows,
    and breaks ties among ``MeasurementValues`` summaries deterministically
    (``last < mean < min < max < count < std < other``).
    """
    n_cols = ids.size
    if n_cols == 0:
        return np.empty(0, dtype=np.int64)
    reference = features.reference
    cols_present = set(reference.column_names)
    analyses = (
        reference.column("analysis").to_pylist() if "analysis" in cols_present else [None] * n_cols
    )
    concept_ids = (
        reference.column("concept_id").to_pylist()
        if "concept_id" in cols_present
        else [None] * n_cols
    )
    window_starts = (
        reference.column("window_start").to_pylist()
        if "window_start" in cols_present
        else [None] * n_cols
    )

    family_cache: dict[str, str] = {}
    mv_cache: dict[str, tuple[str, str, bool] | None] = {}
    col_families: list[str] = [""] * n_cols
    max_nnz_by_concept: dict[tuple[str, int], int] = {}
    for j in range(n_cols):
        ident = str(analyses[j] or "")
        fam = family_cache.get(ident)
        if fam is None:
            fam = _analysis_family(ident)
            family_cache[ident] = fam
        col_families[j] = fam
        cid = concept_ids[j]
        if isinstance(cid, int) and not isinstance(cid, bool) and cid > 0:
            ckey = (fam, cid)
            cnt = int(counts[j])
            prev = max_nnz_by_concept.get(ckey, -1)
            if cnt > prev:
                max_nnz_by_concept[ckey] = cnt

    keys: list[tuple[int, int, int, int, int, int, int, int, int]] = []
    for j in range(n_cols):
        ident = str(analyses[j] or "")
        is_demo = 0 if ident == "Demographics" else 1
        is_derived = 1 if ident == "PresenceIndicators" else 0
        cid = concept_ids[j]
        max_nnz = (
            max_nnz_by_concept[(col_families[j], cid)]
            if isinstance(cid, int) and not isinstance(cid, bool) and cid > 0
            else int(counts[j])
        )
        ws = window_starts[j]
        win_w = abs(int(ws)) if isinstance(ws, int) and not isinstance(ws, bool) else 10**9
        if ident.startswith("MeasurementValues{"):
            if ident not in mv_cache:
                mv_cache[ident] = _parse_measurement_analysis(ident)
            mv_parsed = mv_cache[ident]
            mv_agg_rank = _MEASUREMENT_AGG_RANK.get(mv_parsed[1], 6) if mv_parsed is not None else 6
        else:
            mv_agg_rank = 0
        is_rec = 1 if '"value":"recency"' in ident else 0
        is_anc = 1 if '"ancestors":true' in ident else 0
        keys.append(
            (is_demo, is_derived, max_nnz, win_w, mv_agg_rank, is_rec, is_anc, int(ids[j]), j)
        )
    keys.sort()
    ranks = np.empty(n_cols, dtype=np.int64)
    for rank, item in enumerate(keys):
        ranks[item[-1]] = rank
    return ranks


def _find_duplicate_columns_python(
    matrix: csr_matrix,
    col_rank: NDArray[np.int64],
    unknown: NDArray[np.bool_] | None,
) -> NDArray[np.bool_]:
    """Exact Python CSC fallback matching ``native.find_duplicate_columns_csr``."""
    n_rows, n_cols = matrix.shape
    is_dup = np.zeros(n_cols, dtype=np.bool_)
    if n_rows == 0 or n_cols <= 1 or matrix.nnz == 0:
        return is_dup
    csc = matrix.tocsc()
    if not csc.has_canonical_format:
        csc = csc.copy()
        csc.sum_duplicates()
    buckets: dict[tuple[bool, int], list[int]] = {}
    col_entries: dict[int, tuple[NDArray[Any], NDArray[np.float64]]] = {}
    for j in range(n_cols):
        s, e = int(csc.indptr[j]), int(csc.indptr[j + 1])
        if s == e:
            continue
        is_unk = bool(unknown[j]) if unknown is not None else False
        idx_j = csc.indices[s:e]
        dat_j = csc.data[s:e].astype(np.float64, copy=False)
        if not is_unk:
            nz = dat_j != 0.0
            if not bool(np.all(nz)):
                idx_j = idx_j[nz]
                dat_j = dat_j[nz]
        if idx_j.size == 0:
            continue
        # Canonicalize -0.0 -> +0.0 and NaN payloads so hashing matches Rust canonical_f64_bits
        dat_c = np.where(dat_j == 0.0, 0.0, dat_j)
        if bool(np.any(np.isnan(dat_c))):
            dat_c = np.where(np.isnan(dat_c), np.nan, dat_c)
        col_entries[j] = (idx_j, dat_c)
        buckets.setdefault((is_unk, int(idx_j.size)), []).append(j)

    for cols in buckets.values():
        if len(cols) < 2:
            continue
        by_hash: dict[bytes, list[int]] = {}
        for j in cols:
            idx_j, dat_j = col_entries[j]
            h = hashlib.blake2b(digest_size=16)
            h.update(idx_j.astype(np.int64, copy=False).tobytes())
            h.update(dat_j.tobytes())
            by_hash.setdefault(h.digest(), []).append(j)
        for group in by_hash.values():
            if len(group) < 2:
                continue
            clusters: list[list[int]] = []
            for j in group:
                idx_j, dat_j = col_entries[j]
                placed = False
                for cl in clusters:
                    idx_k, dat_k = col_entries[cl[0]]
                    if np.array_equal(idx_j, idx_k) and np.array_equal(
                        dat_j, dat_k, equal_nan=True
                    ):
                        cl.append(j)
                        placed = True
                        break
                if not placed:
                    clusters.append([j])
            for cl in clusters:
                if len(cl) < 2:
                    continue
                cl.sort(key=lambda c: (int(col_rank[c]), c))
                for dropped_j in cl[1:]:
                    is_dup[dropped_j] = True
    return is_dup


def fit_remove_redundant(
    features: Features,
    *,
    one_hot: bool = True,
    duplicates: bool = False,
) -> FittedRemoval:
    """Learn which covariates carry no information given the others.

    First, covariates with the same value in every training row (including those that
    are zero everywhere). When ``duplicates=True``, also drops exact bit-for-bit
    duplicate columns (preferring the most specific concept and narrowest window). When
    ``one_hot=True``, also drops the most frequent level of each mutually exclusive
    binary analysis group.

    For a covariate whose absence is unknown, a stored 0 is a value: such a covariate is
    constant only when it is absent everywhere or recorded in every row with one value.
    """
    matrix = features.to_csr()
    n_rows, n_cols = matrix.shape
    ids = _covariate_ids(features)
    reference = features.reference
    has_unknown = "missing_means_zero" in reference.column_names
    unk = _absence_is_unknown(features) if has_unknown else None
    if unk is not None and not bool(np.any(unk)):
        unk = None

    native = native_module()
    if native is not None:
        col_group: NDArray[np.int32] | None = None
        n_groups = 0
        if one_hot and n_rows and {"analysis", "is_binary"} <= set(reference.column_names):
            import pyarrow as pa

            analysis_col = reference.column("analysis")
            bin_col = reference.column("is_binary").combine_chunks()
            bin_arr = np.asarray(
                bin_col.fill_null(False).to_numpy(zero_copy_only=False),
                dtype=np.bool_,
            )
            enc = analysis_col.combine_chunks().dictionary_encode()
            n_groups = len(enc.dictionary)
            if n_groups > 0 and bool(np.any(bin_arr)):
                grp_idx = np.asarray(
                    enc.indices.fill_null(pa.scalar(-1, type=enc.indices.type)).to_numpy(
                        zero_copy_only=False
                    ),
                    dtype=np.int32,
                )
                col_group = np.where(bin_arr, grp_idx, -1).astype(np.int32, copy=False)
                if not bool(np.any(col_group >= 0)):
                    col_group = None
                    n_groups = 0
            else:
                n_groups = 0
        run_post_one_hot = one_hot and duplicates and col_group is not None
        constant, counts, group_all_one = native.remove_redundant_csr(
            matrix.indptr,
            matrix.indices,
            matrix.data,
            unk,
            None if run_post_one_hot else col_group,
            n_rows,
            n_cols,
            0 if run_post_one_hot else n_groups,
        )
        removed = set(ids[constant].tolist())
        dup_mask = np.zeros(n_cols, dtype=np.bool_)
        if duplicates and n_rows > 0 and n_cols > 1 and matrix.nnz > 0:
            col_rank = _duplicate_column_ranks(features, ids, counts)
            if matrix.has_canonical_format and hasattr(native, "find_duplicate_columns_csr"):
                dup_mask = native.find_duplicate_columns_csr(
                    matrix.indptr, matrix.indices, matrix.data, n_cols, col_rank, unk
                )
            else:
                dup_mask = _find_duplicate_columns_python(matrix, col_rank, unk)
            removed.update(ids[dup_mask & ~constant].tolist())
        effective_col_group = col_group
        if run_post_one_hot and col_group is not None:
            post_col_group = np.where(constant | dup_mask, -1, col_group).astype(
                np.int32, copy=False
            )
            if bool(np.any(post_col_group >= 0)):
                _, _, group_all_one = native.remove_redundant_csr(
                    matrix.indptr,
                    matrix.indices,
                    matrix.data,
                    unk,
                    post_col_group,
                    n_rows,
                    n_cols,
                    n_groups,
                )
                effective_col_group = post_col_group
            else:
                group_all_one = np.zeros(0, dtype=np.bool_)
        if one_hot and effective_col_group is not None and bool(np.any(group_all_one)):
            for g_idx in np.flatnonzero(group_all_one).tolist():
                cols_g = np.flatnonzero((effective_col_group == g_idx) & ~constant)
                cols_g = np.array([j for j in cols_g.tolist() if int(ids[j]) not in removed])
                if cols_g.size:
                    best = max(cols_g.tolist(), key=lambda j: (int(counts[j]), -int(ids[j])))
                    removed.add(int(ids[best]))
        return FittedRemoval(sorted(removed))

    counts = _present_counts(features)
    stored = np.bincount(matrix.indices, minlength=n_cols)
    low = np.full(n_cols, np.inf)
    high = np.full(n_cols, -np.inf)
    np.minimum.at(low, matrix.indices, matrix.data)
    np.maximum.at(high, matrix.indices, matrix.data)
    # A column is constant when it is zero everywhere, or stored in every row with one value.
    constant = (counts == 0) | ((stored == n_rows) & (low == high))
    removed = set(ids[constant].tolist())

    if duplicates and n_rows > 0 and n_cols > 1 and matrix.nnz > 0:
        col_rank = _duplicate_column_ranks(features, ids, counts)
        dup_mask = _find_duplicate_columns_python(matrix, col_rank, unk)
        removed.update(ids[dup_mask & ~constant].tolist())

    if one_hot and n_rows and {"analysis", "is_binary"} <= set(reference.column_names):
        analysis = reference.column("analysis").to_pylist()
        binary = [bool(b) for b in reference.column("is_binary").to_pylist()]
        groups: dict[object, list[int]] = {}
        for j in range(n_cols):
            if (
                binary[j]
                and not constant[j]
                and int(ids[j]) not in removed
                and analysis[j] is not None
            ):
                groups.setdefault(analysis[j], []).append(j)
        csc = matrix.tocsc()
        for columns in groups.values():
            sub = csc[:, columns].tocsr()
            rows = np.repeat(np.arange(n_rows), np.diff(sub.indptr))
            per_row = np.bincount(rows[sub.data != 0], minlength=n_rows)
            if bool(np.all(per_row == 1)):
                best = max(columns, key=lambda j: (int(counts[j]), -int(ids[j])))
                removed.add(int(ids[best]))
    return FittedRemoval(sorted(removed))


class FittedImputation(FittedStep):
    """A fitted step that fills in absent values of numeric covariates.

    Only covariates whose absence does not mean zero are filled. A filled covariate
    becomes a dense column; the other columns stay sparse. An indicator covariate, where
    one was learned, is 1 for the rows that were filled.
    """

    __slots__ = ("_ids", "_indicators", "_method", "_values")

    def __init__(
        self,
        method: str,
        covariate_ids: Sequence[int],
        values: Sequence[float],
        indicators: Sequence[Mapping[str, Any]],
    ) -> None:
        self._method = method
        self._ids = np.asarray(covariate_ids, dtype=np.int64)
        self._values = np.asarray(values, dtype=np.float64)
        self._indicators = tuple(dict(row) for row in indicators)
        self._ids.flags.writeable = False
        self._values.flags.writeable = False

    def transform(self, features: Features) -> Features:
        """Return the features with absent values filled in and indicators appended."""
        if not self._ids.size:
            return features
        import pyarrow as pa
        from scipy.sparse import coo_matrix, csr_matrix, hstack

        ids = _covariate_ids(features)
        position = {int(i): j for j, i in enumerate(ids.tolist())}
        matrix = features.to_csr()
        n_rows, n_cols = matrix.shape
        pairs: list[tuple[int, int, float]] = []
        present_source_ids: set[int] = set()
        for raw_cid, value in zip(self._ids.tolist(), self._values.tolist(), strict=True):
            covariate_id = int(raw_cid)
            j = position.get(covariate_id)
            if j is None:
                continue
            pairs.append((j, covariate_id, float(value)))
            present_source_ids.add(covariate_id)
        if not pairs:
            return features
        reference = features.reference
        added = [
            row
            for row in self._indicators
            if int(row["source_covariate_id"]) in present_source_ids
            and int(row["covariate_id"]) not in position
        ]
        ind_by_source = {
            int(row["source_covariate_id"]): n_cols + offset for offset, row in enumerate(added)
        }
        native = native_module()
        if (
            native is not None
            and matrix.has_sorted_indices
            and len(present_source_ids) == len(pairs)
            and len(ind_by_source) == len(added)
        ):
            pairs.sort(key=lambda item: item[0])
            fill_cols = np.array([j for j, _, _ in pairs], dtype=np.int64)
            fill_vals = np.array([v for _, _, v in pairs], dtype=np.float64)
            ind_cols = np.array([ind_by_source.get(cid, -1) for _, cid, _ in pairs], dtype=np.int64)
            n_out_cols = n_cols + len(added)
            out_indptr, out_indices, out_data = native.impute_csr(
                matrix.indptr,
                matrix.indices,
                matrix.data,
                fill_cols,
                fill_vals,
                ind_cols,
                n_cols,
                n_out_cols,
            )
            filled = canonical_csr(out_indptr, out_indices, out_data, (n_rows, n_out_cols))
            if added:
                rows = [
                    {k: v for k, v in row.items() if k != "source_covariate_id"} for row in added
                ]
                reference = pa.concat_tables(
                    [reference, pa.Table.from_pylist(rows, reference.schema)]
                )
            events = getattr(features, "_events", None)
            if events is not None and added:
                events = events.append_static_columns(len(added))
            return Features._from_canonical_csr(
                filled, reference, row_ids=features.row_ids, events=events
            )
        by_column = matrix.tocsc()
        fill_rows: list[NDArray[np.int64]] = []
        fill_columns: list[NDArray[np.int64]] = []
        fill_values: list[NDArray[np.float64]] = []
        missing_by_source: dict[int, NDArray[np.int64]] = {}
        for j, covariate_id, value in pairs:
            start, end = by_column.indptr[j], by_column.indptr[j + 1]
            # Every stored entry is a recorded value, also an exact 0.
            present = by_column.indices[start:end].astype(np.int64, copy=False)
            missing = np.setdiff1d(np.arange(n_rows, dtype=np.int64), present).astype(
                np.int64, copy=False
            )
            missing_by_source[covariate_id] = missing
            fill_rows.append(missing)
            fill_columns.append(np.full(missing.size, j, dtype=np.int64))
            fill_values.append(np.full(missing.size, value, dtype=np.float64))
        # The filled cells are absent from the matrix, so the entries are joined rather than
        # added: adding sparse matrices would drop the stored zeros.
        stored = matrix.tocoo()
        filled = coo_matrix(
            (
                np.concatenate([stored.data, *fill_values]),
                (
                    np.concatenate([stored.row, *fill_rows]),
                    np.concatenate([stored.col, *fill_columns]),
                ),
            ),
            shape=matrix.shape,
        ).tocsr()
        if added:
            blocks = []
            for row in added:
                missing = missing_by_source[int(row["source_covariate_id"])]
                blocks.append(
                    coo_matrix(
                        (np.ones(missing.size), (missing, np.zeros(missing.size, dtype=np.int64))),
                        shape=(n_rows, 1),
                    )
                )
            filled = hstack([filled, *blocks], format="csr")
            rows = [{k: v for k, v in row.items() if k != "source_covariate_id"} for row in added]
            reference = pa.concat_tables([reference, pa.Table.from_pylist(rows, reference.schema)])
        events = getattr(features, "_events", None)
        if events is not None and added:
            events = events.append_static_columns(len(added))
        return Features.from_csr(
            csr_matrix(filled), reference, row_ids=features.row_ids, events=events
        )

    def state(self) -> Mapping[str, Any]:
        """Return the method, the filled covariates with their values, and the indicators."""
        return {
            "method": self._method,
            "covariate_ids": [int(i) for i in self._ids],
            "values": [float(v) for v in self._values],
            "indicators": [dict(row) for row in self._indicators],
        }


def fit_impute(features: Features, method: str, add_indicator: bool) -> FittedImputation:
    """Learn the value to fill in for each numeric covariate whose absence is not a zero.

    A covariate is present in a row where it is stored, even when the recorded value is
    exactly 0; only rows where it is not stored are filled. Covariates that are never
    present in the training rows are left alone: there is nothing to learn a value from.
    """
    from prognos._db.covariates import covariate_id as hashed_id

    unknown = _absence_is_unknown(features)
    if not bool(np.any(unknown)):
        return FittedImputation(method, (), (), ())
    reference = features.reference
    rows = reference.to_pylist()
    unknown_idx = np.flatnonzero(unknown)
    by_column = _filter_csr_columns(features.to_csr(), unknown_idx).tocsc()
    n_rows = features.n_rows
    ids: list[int] = []
    values: list[float] = []
    indicators: list[dict[str, Any]] = []
    for col_pos, j in enumerate(unknown_idx.tolist()):
        row = rows[j]
        start, end = by_column.indptr[col_pos], by_column.indptr[col_pos + 1]
        # stored entries, a recorded 0 included
        present = by_column.data[start:end].astype(np.float64, copy=False)
        if not present.size:
            continue
        ids.append(int(row["covariate_id"]))
        values.append(float(np.median(present) if method == "median" else np.mean(present)))
        if add_indicator and present.size < n_rows:
            indicators.append(
                {
                    **row,
                    "covariate_id": hashed_id(["Impute.indicator", int(row["covariate_id"])]),
                    "name": f"missing: {row['name']}",
                    "analysis": "Impute",
                    "is_binary": True,
                    "missing_means_zero": True,
                    "source_covariate_id": int(row["covariate_id"]),
                }
            )
    return FittedImputation(method, ids, values, indicators)


def load_imputation(state: Mapping[str, Any]) -> FittedImputation:
    """Rebuild a `FittedImputation` from its state."""
    ids = _int_list(state, "covariate_ids")
    values = state.get("values")
    indicators = state.get("indicators")
    if (
        not isinstance(values, list)
        or len(values) != len(ids)
        or not isinstance(indicators, list)
        or not all(isinstance(row, Mapping) for row in indicators)
    ):
        raise DataError(
            message(
                "The fitted imputation's state is not one value per covariate with a list "
                "of indicators.",
                "The state is written by FittedStep.state and read back unchanged.",
                "Load a model file written by prognos, without editing it.",
                type(values).__name__,
            )
        )
    return FittedImputation(
        str(state.get("method", "median")), ids, [float(v) for v in values], indicators
    )


def _int_list(state: Mapping[str, Any], key: str) -> list[int]:
    value = state.get(key) if isinstance(state, Mapping) else None
    if not isinstance(value, list) or not all(
        isinstance(v, int) and not isinstance(v, bool) for v in value
    ):
        raise DataError(
            message(
                f"The fitted step's state has no list of integers under {key!r}.",
                "The state is written by FittedStep.state and read back unchanged.",
                "Load a model file written by prognos, without editing it.",
                type(value).__name__,
            )
        )
    return value


def load_removal(state: Mapping[str, Any]) -> FittedRemoval:
    """Rebuild a `FittedRemoval` from its state."""
    return FittedRemoval(_int_list(state, "removed_covariate_ids"))


def load_scaling(state: Mapping[str, Any]) -> FittedScaling:
    """Rebuild a `FittedScaling` from its state."""
    ids = _int_list(state, "covariate_ids")
    factors = state.get("factors")
    if (
        not isinstance(factors, list)
        or len(factors) != len(ids)
        or not all(isinstance(f, int | float) and not isinstance(f, bool) for f in factors)
        or not all(f > 0 for f in factors)
    ):
        raise DataError(
            message(
                "The fitted step's factors are not one positive number per covariate.",
                "Each listed covariate is divided by its factor.",
                "Load a model file written by prognos, without editing it.",
                type(factors).__name__,
            )
        )
    return FittedScaling(ids, [float(f) for f in factors])


def _is_binary_flags(features: Features) -> NDArray[np.bool_]:
    """Return per-column binary flags from reference metadata or matrix values."""
    reference = features.reference
    n_cols = features.shape[1]
    if "is_binary" in reference.column_names:
        return np.array(
            [bool(flag) for flag in reference.column("is_binary").to_pylist()],
            dtype=np.bool_,
        )
    matrix = features.to_csr()
    is_binary = np.ones(n_cols, dtype=np.bool_)
    if matrix.nnz:
        non_one = matrix.data != 1.0
        if bool(np.any(non_one)):
            is_binary[matrix.indices[non_one]] = False
    return is_binary


class FittedPresenceIndicators(FittedStep):
    """A fitted step that appends sparse binary presence/recorded indicator columns.

    For count covariates (``kind == "present"``), emits ``1`` wherever the source value
    is non-zero (and not NaN). For unknown-absence covariates (``kind == "recorded"``),
    emits ``1`` wherever a value is stored, including an explicit recorded ``0``.
    """

    __slots__ = ("_indicators",)

    def __init__(self, indicators: Sequence[Mapping[str, Any]]) -> None:
        self._indicators = tuple(dict(row) for row in indicators)

    def transform(self, features: Features) -> Features:
        """Return features with sparse binary presence/recorded indicators appended."""
        if not self._indicators:
            return features
        import pyarrow as pa
        from scipy.sparse import coo_matrix, csr_matrix, hstack

        ids = _covariate_ids(features)
        position = {int(i): j for j, i in enumerate(ids.tolist())}
        added = [
            row
            for row in self._indicators
            if int(row["source_covariate_id"]) in position
            and int(row["covariate_id"]) not in position
        ]
        if not added:
            return features

        matrix = features.to_csr()
        n_rows, n_cols = matrix.shape
        n_out_cols = n_cols + len(added)
        reference = features.reference
        schema_cols = set(reference.column_names)
        ref_rows = [{k: v for k, v in row.items() if k in schema_cols} for row in added]
        new_reference = pa.concat_tables(
            [reference, pa.Table.from_pylist(ref_rows, reference.schema)]
        )
        events = getattr(features, "_events", None)
        if events is not None:
            events = events.append_static_columns(len(added))

        if n_rows == 0 or matrix.nnz == 0:
            empty = csr_matrix(
                (matrix.data.copy(), matrix.indices.copy(), matrix.indptr.copy()),
                shape=(n_rows, n_out_cols),
            )
            empty.has_sorted_indices = True
            empty.has_canonical_format = True
            return Features._from_canonical_csr(
                empty, new_reference, row_ids=features.row_ids, events=events
            )

        src_cols_list = [position[int(row["source_covariate_id"])] for row in added]
        native = native_module()
        if (
            native is not None
            and matrix.has_sorted_indices
            and len(set(src_cols_list)) == len(src_cols_list)
        ):
            src_cols = np.asarray(src_cols_list, dtype=np.int64)
            ind_cols = np.arange(n_cols, n_out_cols, dtype=np.int64)
            emit_on_zero = np.asarray([row["kind"] == "recorded" for row in added], dtype=np.bool_)
            out_indptr, out_indices, out_data = native.apply_presence_indicators_csr(
                matrix.indptr,
                matrix.indices,
                matrix.data,
                src_cols,
                ind_cols,
                emit_on_zero,
                n_cols,
                n_out_cols,
            )
            extended = canonical_csr(out_indptr, out_indices, out_data, (n_rows, n_out_cols))
            return Features._from_canonical_csr(
                extended, new_reference, row_ids=features.row_ids, events=events
            )

        by_column = matrix.tocsc()
        dtype = matrix.data.dtype
        blocks = []
        for row, src_j in zip(added, src_cols_list, strict=True):
            start = int(by_column.indptr[src_j])
            end = int(by_column.indptr[src_j + 1])
            col_rows = by_column.indices[start:end]
            if row["kind"] != "recorded":
                vals = by_column.data[start:end]
                mask = (~np.isnan(vals)) & (vals != 0.0)
                col_rows = col_rows[mask]
            col_rows_i64 = col_rows.astype(np.int64, copy=False)
            blocks.append(
                coo_matrix(
                    (
                        np.ones(col_rows_i64.size, dtype=dtype),
                        (col_rows_i64, np.zeros(col_rows_i64.size, dtype=np.int64)),
                    ),
                    shape=(n_rows, 1),
                    dtype=dtype,
                )
            )
        combined = csr_matrix(hstack([matrix, *blocks], format="csr", dtype=dtype))
        combined.sort_indices()
        combined = canonical_csr(combined.indptr, combined.indices, combined.data, combined.shape)
        return Features._from_canonical_csr(
            combined, new_reference, row_ids=features.row_ids, events=events
        )

    def state(self) -> Mapping[str, Any]:
        """Return the JSON-compatible state of this fitted presence-indicators step."""
        return {"indicators": [dict(row) for row in self._indicators]}


def fit_presence_indicators(features: Features, columns: str = "all") -> FittedPresenceIndicators:
    """Select covariates that warrant sparse binary presence or recorded indicators."""
    from prognos._db.covariates import covariate_id as hashed_id

    matrix = features.to_csr()
    n_rows, n_cols = matrix.shape
    if n_rows == 0 or n_cols == 0:
        return FittedPresenceIndicators(())

    reference = features.reference
    is_binary = _is_binary_flags(features)
    unknown = _absence_is_unknown(features)
    if "analysis" in reference.column_names:
        is_demo = np.array(
            [a == "Demographics" for a in reference.column("analysis").to_pylist()],
            dtype=np.bool_,
        )
    else:
        is_demo = np.zeros(n_cols, dtype=np.bool_)

    candidate_kind = np.zeros(n_cols, dtype=np.uint8)
    if columns in ("all", "counts"):
        redundant_recency = _redundant_recency_flags(features)
        candidate_kind[(~is_binary) & (~unknown) & (~is_demo) & (~redundant_recency)] = 1
    if columns in ("all", "measurements"):
        candidate_kind[unknown] = 2
    if not bool(np.any(candidate_kind)):
        return FittedPresenceIndicators(())

    native = native_module()
    if native is not None:
        selected = native.fit_presence_indicators_csr(
            matrix.indices, matrix.data, n_rows, n_cols, candidate_kind
        )
    else:
        selected = np.zeros(n_cols, dtype=np.uint8)
        cand_idx = np.flatnonzero(candidate_kind)
        by_column = _filter_csr_columns(matrix, cand_idx).tocsc()
        for pos, j in enumerate(cand_idx.tolist()):
            start = int(by_column.indptr[pos])
            end = int(by_column.indptr[pos + 1])
            stored = end - start
            if stored == 0:
                continue
            kind = int(candidate_kind[j])
            if kind == 2:
                if 0 < stored < n_rows:
                    selected[j] = 2
            else:
                vals = by_column.data[start:end].astype(np.float64, copy=False)
                nz = vals[np.isfinite(vals) & (vals != 0.0)]
                if 0 < nz.size < n_rows and float(nz.min()) < float(nz.max()):
                    selected[j] = 1

    chosen_idx = np.flatnonzero(selected)
    if chosen_idx.size == 0:
        return FittedPresenceIndicators(())

    rows = reference.to_pylist()
    # Emit at most one indicator across MeasurementValues summary columns sharing the same
    # (domain, concept_id, unit_concept_id, window_start, window_end), preferring
    # last < mean < min < max < count < std < others.
    mv_parse_cache: dict[str, tuple[str, str, bool] | None] = {}
    mv_best: dict[tuple[Any, ...], tuple[tuple[int, int, int, int], int]] = {}
    mv_group_of: dict[int, tuple[Any, ...]] = {}
    for j in chosen_idx.tolist():
        row = rows[j]
        ident = row.get("analysis")
        if not isinstance(ident, str) or not ident.startswith("MeasurementValues{"):
            continue
        if ident not in mv_parse_cache:
            mv_parse_cache[ident] = _parse_measurement_analysis(ident)
        parsed = mv_parse_cache[ident]
        if parsed is None:
            continue
        domain, agg, as_range = parsed
        if as_range:
            continue
        cid = row.get("concept_id")
        if not (isinstance(cid, int) and not isinstance(cid, bool) and cid > 0):
            continue
        group_key = (
            domain,
            cid,
            row.get("unit_concept_id"),
            row.get("window_start"),
            row.get("window_end"),
        )
        mv_group_of[j] = group_key
        rank_key = (
            _MEASUREMENT_AGG_RANK.get(agg, 6),
            0 if int(selected[j]) == 2 else 1,
            int(row["covariate_id"]),
            j,
        )
        prev = mv_best.get(group_key)
        if prev is None or rank_key < prev[0]:
            mv_best[group_key] = (rank_key, j)

    indicators: list[dict[str, Any]] = []
    for j in chosen_idx.tolist():
        gkey = mv_group_of.get(j)
        if gkey is not None and mv_best[gkey][1] != j:
            continue
        row = rows[j]
        source_id = int(row["covariate_id"])
        if int(selected[j]) == 2:
            kind_str = "recorded"
            ind_id = hashed_id(["PresenceIndicators.recorded", source_id])
            ind_name = f"recorded: {row['name']}"
        else:
            kind_str = "present"
            ind_id = hashed_id(["PresenceIndicators.present", source_id])
            ind_name = f"present: {row['name']}"
        indicators.append(
            {
                **row,
                "covariate_id": ind_id,
                "name": ind_name,
                "analysis": "PresenceIndicators",
                "is_binary": True,
                "missing_means_zero": True,
                "source_covariate_id": source_id,
                "kind": kind_str,
            }
        )
    return FittedPresenceIndicators(indicators)


def load_presence_indicators(state: Mapping[str, Any]) -> FittedPresenceIndicators:
    """Rebuild a `FittedPresenceIndicators` from its state."""
    indicators = state.get("indicators")
    if not isinstance(indicators, list) or not all(
        isinstance(row, Mapping)
        and isinstance(row.get("covariate_id"), int)
        and not isinstance(row.get("covariate_id"), bool)
        and isinstance(row.get("source_covariate_id"), int)
        and not isinstance(row.get("source_covariate_id"), bool)
        and row.get("kind") in ("present", "recorded")
        for row in indicators
    ):
        raise DataError(
            message(
                "The fitted presence-indicators state is not a valid list of indicator rows.",
                "The state is written by FittedStep.state and read back unchanged.",
                "Load a model file written by prognos, without editing it.",
                type(indicators).__name__,
            )
        )
    return FittedPresenceIndicators(indicators)


_PLE_EPS = 1e-7


def _quantile_sorted(sorted_vals: NDArray[np.float64], p: float) -> float:
    """Linear-interpolated quantile on a sorted 1D float64 array (matches Rust kernel)."""
    n = int(sorted_vals.size)
    pos = p * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo]))


def _dedup_edges(raw_edges: Sequence[float]) -> list[float]:
    """Deduplicate monotonically non-decreasing knot edges with relative tolerance."""
    uniq: list[float] = []
    for e in raw_edges:
        if uniq:
            prev = uniq[-1]
            scale = max(abs(e), abs(prev), 1e-30)
            if e - prev > 1e-12 * scale:
                uniq.append(float(e))
        else:
            uniq.append(float(e))
    return uniq


def _eval_ple_bin(x: float, lo: float, hi: float, inv_w: float, med_b: float) -> float:
    """Evaluate one centred piecewise-linear bin at scalar ``x``."""
    if x <= lo:
        p = 0.0
    elif x >= hi:
        p = 1.0
    else:
        p = (x - lo) * inv_w
    return p - med_b


class FittedQuantileSplines(FittedStep):
    """A fitted step expanding selected continuous covariates into centred PLE spline bins."""

    __slots__ = ("_bin_rows", "_keep_linear", "_splines")

    def __init__(
        self,
        splines: Sequence[Mapping[str, Any]],
        *,
        keep_linear: bool = True,
    ) -> None:
        normalized: list[dict[str, Any]] = []
        all_bins: list[dict[str, Any]] = []
        for entry in splines:
            bins_tuple = tuple(dict(b) for b in entry["bins"])
            normalized.append(
                {
                    "covariate_id": int(entry["covariate_id"]),
                    "edges": tuple(float(e) for e in entry["edges"]),
                    "center": float(entry["center"]),
                    "missing_means_zero": bool(entry.get("missing_means_zero", False)),
                    "bins": bins_tuple,
                }
            )
            all_bins.extend(bins_tuple)
        self._keep_linear = bool(keep_linear)
        self._splines = tuple(normalized)
        self._bin_rows = tuple(all_bins)

    def transform(self, features: Features) -> Features:
        """Return features with centred piecewise-linear spline bins appended."""
        if not self._splines:
            return features
        import pyarrow as pa
        from scipy.sparse import coo_matrix, csr_matrix, hstack

        ids = _covariate_ids(features)
        position = {int(i): j for j, i in enumerate(ids.tolist())}
        matched: list[tuple[int, dict[str, Any]]] = []
        seen_src: set[int] = set()
        for entry in self._splines:
            src_id = int(entry["covariate_id"])
            src_j = position.get(src_id)
            if src_j is None or src_id in seen_src:
                continue
            if any(int(b["covariate_id"]) in position for b in entry["bins"]):
                continue
            seen_src.add(src_id)
            matched.append((src_j, entry))
        if not matched:
            return features

        matrix = features.to_csr()
        n_rows, n_cols = matrix.shape
        reference = features.reference
        schema_cols = set(reference.column_names)

        if self._keep_linear:
            keep_orig = np.arange(n_cols, dtype=np.intp)
            old_to_new = np.arange(n_cols, dtype=np.int64)
            kept_ref = reference
            n_kept_orig = n_cols
        else:
            dropped_cols = {src_j for src_j, _ in matched}
            keep_orig = np.array([j for j in range(n_cols) if j not in dropped_cols], dtype=np.intp)
            old_to_new = np.full(n_cols, -1, dtype=np.int64)
            old_to_new[keep_orig] = np.arange(keep_orig.size, dtype=np.int64)
            kept_ref = reference.take(keep_orig)
            n_kept_orig = int(keep_orig.size)

        added_rows: list[dict[str, Any]] = []
        out_starts: list[int] = []
        edge_offsets: list[int] = [0]
        all_edges: list[float] = []
        centers: list[float] = []
        mmz_flags: list[bool] = []
        src_cols_list: list[int] = []
        cursor = n_kept_orig
        for src_j, entry in matched:
            edges = entry["edges"]
            n_bins = len(edges) - 1
            src_cols_list.append(src_j)
            out_starts.append(cursor)
            cursor += n_bins
            all_edges.extend(edges)
            edge_offsets.append(len(all_edges))
            centers.append(float(entry["center"]))
            mmz_flags.append(bool(entry["missing_means_zero"]))
            for b_row in entry["bins"]:
                added_rows.append({k: v for k, v in b_row.items() if k in schema_cols})

        n_added = len(added_rows)
        n_out_cols = n_kept_orig + n_added
        new_reference = pa.concat_tables(
            [kept_ref, pa.Table.from_pylist(added_rows, reference.schema)]
        )
        events = getattr(features, "_events", None)
        if events is not None:
            if not self._keep_linear:
                events = events.filter_columns(keep_orig)
            events = events.append_static_columns(n_added)

        if n_rows == 0:
            empty = csr_matrix((0, n_out_cols), dtype=matrix.data.dtype)
            empty.has_sorted_indices = True
            empty.has_canonical_format = True
            return Features._from_canonical_csr(
                empty, new_reference, row_ids=features.row_ids, events=events
            )

        native = native_module()
        if native is not None and matrix.has_sorted_indices:
            out_indptr, out_indices, out_data = native.apply_quantile_splines_csr(
                matrix.indptr,
                matrix.indices,
                matrix.data,
                np.asarray(src_cols_list, dtype=np.int64),
                np.asarray(edge_offsets, dtype=np.int64),
                np.asarray(all_edges, dtype=np.float64),
                np.asarray(centers, dtype=np.float64),
                np.asarray(out_starts, dtype=np.int64),
                old_to_new,
                np.asarray(mmz_flags, dtype=np.bool_),
                n_cols,
                n_out_cols,
            )
            expanded = canonical_csr(out_indptr, out_indices, out_data, (n_rows, n_out_cols))
            return Features._from_canonical_csr(
                expanded, new_reference, row_ids=features.row_ids, events=events
            )

        dtype = matrix.data.dtype
        base = matrix if self._keep_linear else _filter_csr_columns(matrix, keep_orig)
        by_column = _filter_csr_columns(matrix, np.asarray(src_cols_list, dtype=np.intp)).tocsc()
        block_rows: list[NDArray[np.int64]] = []
        block_cols: list[NDArray[np.int64]] = []
        block_vals: list[NDArray[Any]] = []
        bin_offset = 0
        for pos, (_, entry) in enumerate(matched):
            edges = entry["edges"]
            center = float(entry["center"])
            mmz = bool(entry["missing_means_zero"])
            n_bins = len(edges) - 1
            start = int(by_column.indptr[pos])
            end = int(by_column.indptr[pos + 1])
            stored_rows = by_column.indices[start:end].astype(np.int64, copy=False)
            stored_vals = by_column.data[start:end].astype(np.float64, copy=False)
            valid = ~np.isnan(stored_vals)
            obs_rows = stored_rows[valid]
            obs_vals = stored_vals[valid]
            absent_rows: NDArray[np.int64] | None = None
            for b in range(n_bins):
                lo = edges[b]
                hi = edges[b + 1]
                inv_w = 1.0 / (hi - lo)
                med_p = _eval_ple_bin(center, lo, hi, inv_w, 0.0)
                if obs_vals.size:
                    p_obs = np.where(
                        obs_vals <= lo,
                        0.0,
                        np.where(obs_vals >= hi, 1.0, (obs_vals - lo) * inv_w),
                    )
                    z_obs = p_obs - med_p
                    keep_z = np.abs(z_obs) > _PLE_EPS
                    if bool(np.any(keep_z)):
                        r_keep = obs_rows[keep_z]
                        block_rows.append(r_keep)
                        block_cols.append(np.full(r_keep.size, bin_offset + b, dtype=np.int64))
                        block_vals.append(z_obs[keep_z].astype(dtype, copy=False))
                if mmz and stored_rows.size < n_rows:
                    z0 = _eval_ple_bin(0.0, lo, hi, inv_w, med_p)
                    if abs(z0) > _PLE_EPS:
                        if absent_rows is None:
                            present_mask = np.zeros(n_rows, dtype=np.bool_)
                            present_mask[stored_rows] = True
                            absent_rows = np.flatnonzero(~present_mask).astype(np.int64, copy=False)
                        if absent_rows.size:
                            block_rows.append(absent_rows)
                            block_cols.append(
                                np.full(absent_rows.size, bin_offset + b, dtype=np.int64)
                            )
                            block_vals.append(np.full(absent_rows.size, z0, dtype=dtype))
            bin_offset += n_bins

        if block_rows:
            spline_block = coo_matrix(
                (
                    np.concatenate(block_vals),
                    (np.concatenate(block_rows), np.concatenate(block_cols)),
                ),
                shape=(n_rows, n_added),
                dtype=dtype,
            ).tocsr()
        else:
            spline_block = csr_matrix((n_rows, n_added), dtype=dtype)
        combined = csr_matrix(hstack([base, spline_block], format="csr", dtype=dtype))
        combined.sort_indices()
        combined = canonical_csr(combined.indptr, combined.indices, combined.data, combined.shape)
        return Features._from_canonical_csr(
            combined, new_reference, row_ids=features.row_ids, events=events
        )

    def state(self) -> Mapping[str, Any]:
        """Return the JSON-compatible state of this fitted quantile-splines step."""
        return {
            "keep_linear": self._keep_linear,
            "splines": [
                {
                    "covariate_id": int(entry["covariate_id"]),
                    "edges": [float(e) for e in entry["edges"]],
                    "center": float(entry["center"]),
                    "missing_means_zero": bool(entry["missing_means_zero"]),
                    "bins": [dict(b) for b in entry["bins"]],
                }
                for entry in self._splines
            ],
        }


def fit_quantile_splines(
    features: Features,
    *,
    bins: int = 8,
    columns: str = "continuous",
    keep_linear: bool = True,
    min_observations: int = 50,
    quantile_range: tuple[float, float] = (0.01, 0.99),
) -> FittedQuantileSplines:
    """Learn centred piecewise-linear quantile knots on selected training covariates."""
    from prognos._db.covariates import covariate_id as hashed_id

    matrix = features.to_csr()
    n_rows, n_cols = matrix.shape
    if n_rows == 0 or n_cols == 0 or matrix.nnz == 0:
        return FittedQuantileSplines((), keep_linear=keep_linear)

    reference = features.reference
    is_binary = _is_binary_flags(features)
    unknown = _absence_is_unknown(features)
    if columns == "continuous":
        if "analysis" in reference.column_names:
            is_demo = np.array(
                [a == "Demographics" for a in reference.column("analysis").to_pylist()],
                dtype=np.bool_,
            )
        else:
            is_demo = np.zeros(n_cols, dtype=np.bool_)
        cand_mask = (~is_binary) & (unknown | is_demo)
    else:
        cand_mask = ~is_binary

    cand_idx = np.flatnonzero(cand_mask).astype(np.int64, copy=False)
    if cand_idx.size == 0:
        return FittedQuantileSplines((), keep_linear=keep_linear)
    cand_mmz = (~unknown[cand_idx]).astype(np.bool_, copy=False)
    q_low, q_high = float(quantile_range[0]), float(quantile_range[1])

    native = native_module()
    fitted_specs: list[tuple[int, list[float], float]] = []
    if native is not None:
        fitted_cols, edge_offsets, flat_edges, centers = native.fit_quantile_splines_csr(
            matrix.indices,
            matrix.data,
            n_rows,
            n_cols,
            cand_idx,
            cand_mmz,
            int(bins),
            int(min_observations),
            q_low,
            q_high,
        )
        for s in range(int(fitted_cols.size)):
            e0 = int(edge_offsets[s])
            e1 = int(edge_offsets[s + 1])
            fitted_specs.append(
                (
                    int(fitted_cols[s]),
                    [float(e) for e in flat_edges[e0:e1].tolist()],
                    float(centers[s]),
                )
            )
    else:
        by_column = _filter_csr_columns(matrix, cand_idx.astype(np.intp, copy=False)).tocsc()
        for pos, j in enumerate(cand_idx.tolist()):
            start = int(by_column.indptr[pos])
            end = int(by_column.indptr[pos + 1])
            stored = end - start
            if stored == 0:
                continue
            raw_vals = by_column.data[start:end].astype(np.float64, copy=False)
            mmz = bool(cand_mmz[pos])
            sparse_mmz = mmz and stored < n_rows
            if sparse_mmz:
                vals = raw_vals[np.isfinite(raw_vals) & (raw_vals != 0.0)]
            else:
                vals = raw_vals[np.isfinite(raw_vals)]
            if vals.size < min_observations:
                continue
            vals_sorted = np.sort(vals)
            raw_edges: list[float] = []
            if sparse_mmz:
                center = 0.0
                min_v = float(vals_sorted[0])
                max_v = float(vals_sorted[-1])
                if min_v > 0.0:
                    raw_edges.append(0.0)
                    denom = float(bins - 1)
                    for i in range(bins):
                        p = q_low + (q_high - q_low) * i / denom
                        raw_edges.append(_quantile_sorted(vals_sorted, p))
                elif max_v < 0.0:
                    denom = float(bins - 1)
                    for i in range(bins):
                        p = q_low + (q_high - q_low) * i / denom
                        raw_edges.append(_quantile_sorted(vals_sorted, p))
                    raw_edges.append(0.0)
                else:
                    denom = float(bins)
                    for i in range(bins + 1):
                        p = q_low + (q_high - q_low) * i / denom
                        raw_edges.append(_quantile_sorted(vals_sorted, p))
            else:
                center = _quantile_sorted(vals_sorted, 0.5)
                denom = float(bins)
                for i in range(bins + 1):
                    p = q_low + (q_high - q_low) * i / denom
                    raw_edges.append(_quantile_sorted(vals_sorted, p))
            uniq = _dedup_edges(raw_edges)
            if len(uniq) >= 3:
                fitted_specs.append((j, uniq, center))

    if not fitted_specs:
        return FittedQuantileSplines((), keep_linear=keep_linear)

    rows = reference.to_pylist()
    splines: list[dict[str, Any]] = []
    for col_j, edges, center in fitted_specs:
        row = rows[col_j]
        source_id = int(row["covariate_id"])
        n_bins = len(edges) - 1
        bin_rows = [
            {
                **row,
                "covariate_id": hashed_id(["QuantileSplines.bin", source_id, b]),
                "name": f"{row['name']} [spline {b + 1}/{n_bins}]",
                "analysis": "QuantileSplines",
                "is_binary": False,
                "missing_means_zero": True,
                "source_covariate_id": source_id,
            }
            for b in range(n_bins)
        ]
        splines.append(
            {
                "covariate_id": source_id,
                "edges": edges,
                "center": center,
                "missing_means_zero": not bool(unknown[col_j]),
                "bins": bin_rows,
            }
        )
    return FittedQuantileSplines(splines, keep_linear=keep_linear)


def load_quantile_splines(state: Mapping[str, Any]) -> FittedQuantileSplines:
    """Rebuild a `FittedQuantileSplines` from its state."""
    keep_linear = state.get("keep_linear", True)
    splines = state.get("splines")
    if not isinstance(keep_linear, bool) or not isinstance(splines, list):
        raise DataError(
            message(
                "The fitted quantile-splines state has invalid keep_linear or splines fields.",
                "The state is written by FittedStep.state and read back unchanged.",
                "Load a model file written by prognos, without editing it.",
                (type(keep_linear).__name__, type(splines).__name__),
            )
        )
    for entry in splines:
        if not isinstance(entry, Mapping):
            raise DataError(
                message(
                    "Each fitted spline entry must be a mapping.",
                    "The state is written by FittedStep.state and read back unchanged.",
                    "Load a model file written by prognos, without editing it.",
                    type(entry).__name__,
                )
            )
        cid = entry.get("covariate_id")
        edges = entry.get("edges")
        center = entry.get("center")
        bins = entry.get("bins")
        mmz = entry.get("missing_means_zero", False)
        if (
            not isinstance(cid, int)
            or isinstance(cid, bool)
            or not isinstance(mmz, bool)
            or not isinstance(center, int | float)
            or isinstance(center, bool)
            or not math.isfinite(center)
            or not isinstance(edges, list)
            or len(edges) < 3
            or not all(
                isinstance(e, int | float) and not isinstance(e, bool) and math.isfinite(e)
                for e in edges
            )
            or not all(float(edges[i + 1]) > float(edges[i]) for i in range(len(edges) - 1))
            or not isinstance(bins, list)
            or len(bins) != len(edges) - 1
            or not all(
                isinstance(b, Mapping)
                and isinstance(b.get("covariate_id"), int)
                and not isinstance(b.get("covariate_id"), bool)
                and isinstance(b.get("source_covariate_id"), int)
                and not isinstance(b.get("source_covariate_id"), bool)
                for b in bins
            )
        ):
            raise DataError(
                message(
                    "A fitted quantile-spline entry is malformed.",
                    "Each entry needs strictly increasing finite edges (>= 3), a finite "
                    "centre, and one bin row per interval.",
                    "Load a model file written by prognos, without editing it.",
                    cid,
                )
            )
    return FittedQuantileSplines(splines, keep_linear=keep_linear)


class FittedScreenedInteractions(FittedStep):
    """A fitted step that appends sparse elementwise product columns ``scale * x_a * x_b``."""

    __slots__ = ("_pairs", "_scale")

    def __init__(self, pairs: Sequence[Mapping[str, Any]], *, scale: float = 1.0) -> None:
        self._pairs = tuple(dict(p) for p in pairs)
        self._scale = float(scale)

    def transform(self, features: Features) -> Features:
        """Return features with the learned pairwise interaction columns appended."""
        if not self._pairs:
            return features
        import pyarrow as pa
        from scipy.sparse import coo_matrix, csr_matrix, hstack

        ids = _covariate_ids(features)
        pos = {int(c): j for j, c in enumerate(ids.tolist())}
        matched = [
            p
            for p in self._pairs
            if int(p["source_a_covariate_id"]) in pos
            and int(p["source_b_covariate_id"]) in pos
            and int(p["covariate_id"]) not in pos
        ]
        if not matched:
            return features

        matrix = features.to_csr()
        n_rows, n_cols = matrix.shape
        n_add = len(matched)
        n_out_cols = n_cols + n_add
        reference = features.reference
        schema_cols = reference.column_names
        ref_rows = [{k: p.get(k) for k in schema_cols} for p in matched]
        new_reference = pa.concat_tables(
            [reference, pa.Table.from_pylist(ref_rows, reference.schema)]
        )
        events = getattr(features, "_events", None)
        if events is not None:
            events = events.append_static_columns(n_add)

        if n_rows == 0 or matrix.nnz == 0:
            empty = csr_matrix(
                (matrix.data.copy(), matrix.indices.copy(), matrix.indptr.copy()),
                shape=(n_rows, n_out_cols),
            )
            empty.has_sorted_indices = True
            empty.has_canonical_format = True
            return Features._from_canonical_csr(
                empty, new_reference, row_ids=features.row_ids, events=events
            )

        native = native_module()
        if (
            native is not None
            and matrix.has_sorted_indices
            and hasattr(native, "apply_pairwise_products_csr")
        ):
            pa_arr = np.asarray(
                [pos[int(p["source_a_covariate_id"])] for p in matched], dtype=np.int64
            )
            pb_arr = np.asarray(
                [pos[int(p["source_b_covariate_id"])] for p in matched], dtype=np.int64
            )
            out_ip, out_idx, out_data = native.apply_pairwise_products_csr(
                matrix.indptr, matrix.indices, matrix.data, n_cols, pa_arr, pb_arr, self._scale
            )
            combined = canonical_csr(out_ip, out_idx, out_data, (n_rows, n_out_cols))
            return Features._from_canonical_csr(
                combined, new_reference, row_ids=features.row_ids, events=events
            )

        needed_cols = sorted(
            {pos[int(p["source_a_covariate_id"])] for p in matched}
            | {pos[int(p["source_b_covariate_id"])] for p in matched}
        )
        col_remap = {orig_j: k for k, orig_j in enumerate(needed_cols)}
        sub_csc = _filter_csr_columns(matrix, np.asarray(needed_cols, dtype=np.intp)).tocsc()
        dtype = matrix.data.dtype
        rows_l: list[NDArray[np.int64]] = []
        cols_l: list[NDArray[np.int64]] = []
        vals_l: list[NDArray[Any]] = []
        for out_k, p in enumerate(matched):
            ja = col_remap[pos[int(p["source_a_covariate_id"])]]
            jb = col_remap[pos[int(p["source_b_covariate_id"])]]
            ra = sub_csc.indices[sub_csc.indptr[ja] : sub_csc.indptr[ja + 1]]
            va = sub_csc.data[sub_csc.indptr[ja] : sub_csc.indptr[ja + 1]]
            rb = sub_csc.indices[sub_csc.indptr[jb] : sub_csc.indptr[jb + 1]]
            vb = sub_csc.data[sub_csc.indptr[jb] : sub_csc.indptr[jb + 1]]
            if ra.size == 0 or rb.size == 0:
                continue
            common, ia, ib = np.intersect1d(ra, rb, assume_unique=True, return_indices=True)
            if common.size == 0:
                continue
            prod_f64 = va[ia].astype(np.float64) * vb[ib].astype(np.float64) * self._scale
            prod = prod_f64.astype(dtype, copy=False)
            nz = (prod != 0.0) & np.isfinite(prod)
            if bool(np.any(nz)):
                rows_l.append(common[nz].astype(np.int64, copy=False))
                cols_l.append(np.full(int(np.count_nonzero(nz)), out_k, dtype=np.int64))
                vals_l.append(prod[nz])
        if rows_l:
            inter_block = coo_matrix(
                (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                shape=(n_rows, n_add),
                dtype=dtype,
            ).tocsr()
        else:
            inter_block = csr_matrix((n_rows, n_add), dtype=dtype)
        combined = csr_matrix(hstack([matrix, inter_block], format="csr", dtype=dtype))
        combined.sort_indices()
        combined = canonical_csr(combined.indptr, combined.indices, combined.data, combined.shape)
        return Features._from_canonical_csr(
            combined, new_reference, row_ids=features.row_ids, events=events
        )

    def state(self) -> Mapping[str, Any]:
        """Return the JSON-compatible state of this fitted interactions step."""
        return {"scale": self._scale, "pairs": [dict(p) for p in self._pairs]}


def _select_demographic_columns(rows: Sequence[Mapping[str, Any]]) -> list[int]:
    """Select continuous age and at most one binary sex indicator for demographic pairs.

    Multi-level categorical demographics (such as five-year age groups, race, ethnicity,
    or index year/month) are intentionally excluded from unconditional demographic pairing
    to avoid collinear fan-out; they still participate in residual Rao-score screening.
    """
    demo_cols: list[int] = []
    sex_candidates: list[tuple[int, int]] = []
    for j, r in enumerate(rows):
        if str(r.get("analysis")) != "Demographics":
            continue
        is_bin = r.get("is_binary") is not False
        if not is_bin:
            demo_cols.append(j)
            continue
        cid = r.get("concept_id")
        name = str(r.get("name", "")).lower()
        if cid == 8532:
            sex_candidates.append((0, j))
        elif cid == 8507 or "sex" in name or "gender" in name:
            sex_candidates.append((1, j))
    if sex_candidates:
        sex_candidates.sort()
        demo_cols.append(sex_candidates[0][1])
    return demo_cols


def _is_demographic_or_derived(row: Mapping[str, Any]) -> bool:
    """Return whether a feature is a demographic or derived directly from one."""
    analysis = str(row.get("analysis") or "")
    if analysis == "Demographics":
        return True
    if analysis in ("QuantileSplines", "PresenceIndicators", "Impute"):
        cid = row.get("concept_id")
        if isinstance(cid, int) and not isinstance(cid, bool) and (cid < 0 or cid in (8507, 8532)):
            return True
        vcid = row.get("value_concept_id")
        if isinstance(vcid, int) and not isinstance(vcid, bool) and vcid in (-4, -5):
            return True
        name = str(row.get("name") or "").lower()
        if (
            name == "age in years"
            or name.startswith("age in years ")
            or name.startswith("present: age")
            or name.startswith("recorded: age")
            or name.startswith("missing: age")
        ):
            return True
    return False


def _strip_derived_name(name: str) -> str:
    """Strip derived indicator prefixes and spline suffixes to recover the base feature name."""
    out = name
    while out.endswith("]"):
        idx = out.rfind(" [spline ")
        if idx < 0:
            break
        out = out[:idx]
    for prefix in ("present: ", "recorded: ", "missing: "):
        if out.startswith(prefix):
            out = out[len(prefix) :]
            break
    return out


def _interaction_exclude_groups(rows: Sequence[Mapping[str, Any]]) -> NDArray[np.int64]:
    """Assign shared non-negative group ids to columns from the same concept or source.

    Columns sharing a group id (``>= 0``) are never paired together during interaction
    screening, preventing degenerate self-interactions such as ``lab * lab [spline]``,
    ``count * present: count``, and ``age * age [spline]``. Singletons stay ``-1``.
    """
    n_cols = len(rows)
    keys: list[tuple[Any, ...] | None] = [None] * n_cols
    counts: dict[tuple[Any, ...], int] = {}
    for j, r in enumerate(rows):
        analysis = str(r.get("analysis") or "")
        cid = r.get("concept_id")
        has_cid = isinstance(cid, int) and not isinstance(cid, bool)
        unit = r.get("unit_concept_id")
        unit_k = int(unit) if isinstance(unit, int) and not isinstance(unit, bool) else None
        vcid = r.get("value_concept_id")
        has_vcid = isinstance(vcid, int) and not isinstance(vcid, bool)
        key: tuple[Any, ...] | None = None
        if has_cid and cid > 0:
            if analysis == "CohortPresence":
                key = ("cohort", cid)
            elif has_vcid and vcid in (-4, -5):
                key = ("attr", cid, vcid)
            else:
                key = ("concept", cid, unit_k)
        elif has_cid and cid == -1:
            key = ("age_years",)
        else:
            raw_name = str(r.get("name") or "")
            base = (
                _strip_derived_name(raw_name)
                if analysis in ("QuantileSplines", "PresenceIndicators", "Impute")
                else raw_name
            )
            if base:
                key = ("age_years",) if base.lower() == "age in years" else ("name", base)
        if key is not None:
            keys[j] = key
            counts[key] = counts.get(key, 0) + 1

    group_ids: dict[tuple[Any, ...], int] = {}
    out = np.full(n_cols, -1, dtype=np.int64)
    for j, key in enumerate(keys):
        if key is not None and counts[key] >= 2:
            gid = group_ids.get(key)
            if gid is None:
                gid = len(group_ids)
                group_ids[key] = gid
            out[j] = gid
    return out


def fit_screened_interactions(
    training: TrainingData,
    *,
    demographic_predictors: int = 40,
    candidate_predictors: int = 60,
    max_pairs: int = 60,
    min_z: float = 2.8,
    min_joint_count: int = 30,
    scale: float = 1.0,
    stage1_variance: float = 0.05,
    stage1_tolerance: float = 1e-3,
    stage1_max_iterations: int = 300,
    outcome_type: Literal["auto", "binary", "survival"] = "auto",
) -> FittedScreenedInteractions:
    """Screen demographic and residual-correlated pairwise interactions on training rows."""
    from prognos._backends.cyclops import _cyclops, _load_cyclops_data, _scan_csr_for_cyclops
    from prognos._db.covariates import covariate_id as hashed_id

    cyclops = _cyclops()

    feats = training.features
    mat = feats.to_csr()
    n_rows, n_cols = mat.shape
    if (
        n_rows == 0
        or n_cols == 0
        or mat.nnz == 0
        or n_rows < min_joint_count
        or (demographic_predictors == 0 and (candidate_predictors < 2 or max_pairs == 0))
    ):
        return FittedScreenedInteractions((), scale=scale)

    resolved_mode: Literal["binary", "survival"] = (
        training.outcome_type if outcome_type == "auto" else outcome_type
    )
    is_survival = resolved_mode == "survival"

    outcome_bool = np.asarray(training.outcome, dtype=np.bool_)
    n_pos = int(np.count_nonzero(outcome_bool))
    if n_pos < 5 or (not is_survival and (n_rows - n_pos) < 5):
        return FittedScreenedInteractions((), scale=scale)

    days: NDArray[np.int64] | None = None
    if is_survival:
        if training.days_at_risk is None:
            return FittedScreenedInteractions((), scale=scale)
        days_raw = np.asarray(training.days_at_risk)
        if days_raw.ndim != 1 or days_raw.size != n_rows:
            return FittedScreenedInteractions((), scale=scale)
        if np.issubdtype(days_raw.dtype, np.floating) and not bool(np.all(np.isfinite(days_raw))):
            return FittedScreenedInteractions((), scale=scale)
        days = np.asarray(days_raw, dtype=np.int64)
        if bool(np.any(days < 1)):
            return FittedScreenedInteractions((), scale=scale)

    ref = feats.reference
    rows = ref.to_pylist()
    ids = _covariate_ids(feats)
    pos = {int(c): j for j, c in enumerate(ids.tolist())}

    all_finite, all_ones, is_ind = _scan_csr_for_cyclops(mat, n_cols, None)
    if not all_finite:
        return FittedScreenedInteractions((), scale=scale)
    try:
        cd, _ = _load_cyclops_data(
            cyclops,
            mat,
            outcome_bool,
            model="cox" if is_survival else "lr",
            days_at_risk=days if is_survival else None,
            is_indicator=is_ind,
            all_ones=all_ones,
        )
        prior = cyclops.Prior(
            kind="laplace",
            variance=float(stage1_variance),
            exclude=None if is_survival else [0],
        )
        ctrl = cyclops.Control(
            cv_search="auto",
            convergence="gap",
            tolerance=float(stage1_tolerance),
            max_iterations=int(stage1_max_iterations),
            threads=max(1, int(training.threads)),
            seed=int(training.seed) & 0x7FFFFFFF,
            noise="silent",
        )
        res = cyclops.CyclopsModel(cd, prior=prior, control=ctrl).fit()
    except cyclops.CyclopsError as exc:
        logging.getLogger("prognos").warning(
            "ScreenedInteractions Stage-1 Cyclops fit failed (%s); skipping interactions.",
            exc,
        )
        return FittedScreenedInteractions((), scale=scale)

    flag = str(res.return_flag)
    if not flag.endswith(("SUCCESS", "MAX_ITERATIONS", "POOR_BLR_STEP")):
        logging.getLogger("prognos").warning(
            "ScreenedInteractions Stage-1 Cyclops stopped with %s; skipping interactions.",
            flag,
        )
        return FittedScreenedInteractions((), scale=scale)

    intercept = 0.0
    coefs: dict[int, float] = {}
    for cid_raw, beta_raw in zip(
        res.covariate_ids.tolist(), res.coefficients.tolist(), strict=True
    ):
        cid_i = int(cid_raw)
        beta_f = float(beta_raw)
        if not is_survival and cid_i == int(cyclops.INTERCEPT_ID):
            if math.isfinite(beta_f):
                intercept = beta_f
        elif 1 <= cid_i <= ids.size and beta_f != 0.0 and math.isfinite(beta_f):
            coefs[int(ids[cid_i - 1])] = beta_f
    if not coefs:
        return FittedScreenedInteractions((), scale=scale)

    demo_cols = _select_demographic_columns(rows) if demographic_predictors > 0 else []
    excluded_demo_cids = {int(ids[j]) for j in demo_cols} | {
        int(ids[j]) for j, r in enumerate(rows) if _is_demographic_or_derived(r)
    }
    demo_targets: list[int] = []
    if demo_cols and demographic_predictors > 0:
        ranked_demo = sorted(
            (
                (abs(v), cid)
                for cid, v in coefs.items()
                if cid not in excluded_demo_cids and cid in pos
            ),
            reverse=True,
        )[:demographic_predictors]
        demo_targets = [pos[cid] for _, cid in ranked_demo]

    resid_targets: list[int] = []
    if candidate_predictors >= 2 and max_pairs > 0:
        ranked_res = sorted(
            ((abs(v), cid) for cid, v in coefs.items() if cid in pos), reverse=True
        )[:candidate_predictors]
        resid_targets = [pos[cid] for _, cid in ranked_res]

    if not (demo_cols and demo_targets) and len(resid_targets) < 2:
        return FittedScreenedInteractions((), scale=scale)

    if len(resid_targets) >= 2 and max_pairs > 0:
        w = np.zeros(ids.size, dtype=np.float64)
        for cid, val in coefs.items():
            j = pos.get(cid)
            if j is not None:
                w[j] = val
        native = native_module()
        if native is not None and hasattr(native, "csr_matvec_f64"):
            raw_eta = native.csr_matvec_f64(
                mat.indptr,
                mat.indices,
                mat.data,
                w,
                0.0 if is_survival else intercept,
            )
        else:
            raw_eta = (0.0 if is_survival else intercept) + np.asarray(mat.dot(w), dtype=np.float64)
        if not bool(np.all(np.isfinite(raw_eta))):
            resid_targets = []
            resid = np.empty(0, dtype=np.float64)
            var_weights = np.empty(0, dtype=np.float64)
            if not (demo_cols and demo_targets):
                return FittedScreenedInteractions((), scale=scale)
        elif is_survival:
            from prognos._backends.survival import breslow

            assert days is not None
            eta_c = raw_eta - float(np.median(raw_eta))
            eta_clipped = np.clip(eta_c, -20.0, 20.0)
            bh = breslow(days, outcome_bool, eta_clipped)
            idx_t = np.searchsorted(bh._days, days, side="right") - 1
            h0_t = np.where(idx_t >= 0, bh._cumulative[np.maximum(idx_t, 0)], 0.0)
            expected = np.clip(h0_t * np.exp(eta_clipped), 0.0, 1e6)
            resid = np.ascontiguousarray(
                outcome_bool.astype(np.float64) - expected, dtype=np.float64
            )
            var_weights = np.ascontiguousarray(expected, dtype=np.float64)
        else:
            y_f64 = outcome_bool.astype(np.float64)
            eta = np.clip(raw_eta, -500.0, 500.0)
            p_hat = 1.0 / (1.0 + np.exp(-eta))
            resid = np.ascontiguousarray(y_f64 - p_hat, dtype=np.float64)
            var_weights = np.ascontiguousarray(p_hat * (1.0 - p_hat), dtype=np.float64)
    else:
        resid = np.empty(0, dtype=np.float64)
        var_weights = np.empty(0, dtype=np.float64)

    exclude_group = _interaction_exclude_groups(rows)

    native = native_module()
    if native is not None and hasattr(native, "screen_interactions_csr"):
        demo_a, demo_b, resid_a, resid_b, _ = native.screen_interactions_csr(
            mat.indptr,
            mat.indices,
            mat.data,
            n_cols,
            np.asarray(demo_cols, dtype=np.int64),
            np.asarray(demo_targets, dtype=np.int64),
            np.asarray(resid_targets, dtype=np.int64),
            resid,
            int(min_joint_count),
            float(min_z),
            int(max_pairs),
            var_weights if var_weights.size else None,
            exclude_group,
        )
        all_pair_cols = [
            *zip(demo_a.tolist(), demo_b.tolist(), strict=True),
            *zip(resid_a.tolist(), resid_b.tolist(), strict=True),
        ]
    else:
        all_needed = sorted(set(demo_cols) | set(demo_targets) | set(resid_targets))
        remap = {c: k for k, c in enumerate(all_needed)}
        sub_csc = _filter_csr_columns(mat, np.asarray(all_needed, dtype=np.intp)).tocsc()
        post_rows: dict[int, NDArray[Any]] = {}
        post_vals: dict[int, NDArray[np.float64]] = {}
        post_ones: dict[int, bool] = {}
        for c in all_needed:
            k = remap[c]
            r_raw = sub_csc.indices[sub_csc.indptr[k] : sub_csc.indptr[k + 1]]
            v_raw = sub_csc.data[sub_csc.indptr[k] : sub_csc.indptr[k + 1]].astype(
                np.float64, copy=False
            )
            m_ok = (v_raw != 0.0) & np.isfinite(v_raw)
            r_ok = r_raw[m_ok]
            v_ok = v_raw[m_ok]
            post_rows[c] = r_ok
            post_vals[c] = v_ok
            post_ones[c] = bool(v_ok.size > 0 and np.all(v_ok == 1.0))

        min_j = max(1, int(min_joint_count))
        seen_keys: set[tuple[int, int]] = set()
        demo_pair_cols: list[tuple[int, int]] = []
        for dj in demo_cols:
            ra = post_rows[dj]
            if ra.size < min_j:
                continue
            ones_a = post_ones[dj]
            eg_a = int(exclude_group[dj])
            for tj in demo_targets:
                if dj == tj:
                    continue
                if eg_a >= 0 and eg_a == int(exclude_group[tj]):
                    continue
                key = (min(dj, tj), max(dj, tj))
                if key in seen_keys:
                    continue
                rb = post_rows[tj]
                if rb.size < min_j:
                    continue
                joint = int(np.intersect1d(ra, rb, assume_unique=True).size)
                if joint < min_j:
                    continue
                if (ones_a and joint == rb.size) or (post_ones[tj] and joint == ra.size):
                    continue
                seen_keys.add(key)
                demo_pair_cols.append((dj, tj))
        scored: list[tuple[float, int, int]] = []
        if resid.size > 0 and len(resid_targets) >= 2 and max_pairs > 0:
            m = len(resid_targets)
            for ai in range(m):
                ja = resid_targets[ai]
                ra = post_rows[ja]
                if ra.size < min_j:
                    continue
                va = post_vals[ja]
                ones_a = post_ones[ja]
                eg_a = int(exclude_group[ja])
                for bi in range(ai + 1, m):
                    jb = resid_targets[bi]
                    if ja == jb:
                        continue
                    if eg_a >= 0 and eg_a == int(exclude_group[jb]):
                        continue
                    key = (min(ja, jb), max(ja, jb))
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    rb = post_rows[jb]
                    if rb.size < min_j:
                        continue
                    common, ia, ib = np.intersect1d(ra, rb, assume_unique=True, return_indices=True)
                    joint = int(common.size)
                    if joint < min_j:
                        continue
                    if (ones_a and joint == rb.size) or (post_ones[jb] and joint == ra.size):
                        continue
                    vb = post_vals[jb]
                    prod = va[ia] * vb[ib]
                    num = float(np.dot(resid[common], prod))
                    den_sq = float(np.dot(var_weights[common], prod * prod))
                    if not math.isfinite(den_sq) or den_sq <= 1e-18:
                        continue
                    z = abs(num) / math.sqrt(den_sq)
                    if math.isfinite(z) and z >= min_z:
                        scored.append((z, ja, jb))
            scored.sort(key=lambda item: (-item[0], item[1], item[2]))
            resid_pair_cols = [(ja, jb) for _, ja, jb in scored[:max_pairs]]
        else:
            resid_pair_cols = []
        all_pair_cols = [*demo_pair_cols, *resid_pair_cols]

    pairs: list[dict[str, Any]] = []
    seen_cids: set[int] = set()
    for ja, jb in all_pair_cols:
        cid_a, cid_b = int(ids[ja]), int(ids[jb])
        lo_id, hi_id = (cid_a, cid_b) if cid_a <= cid_b else (cid_b, cid_a)
        pair_cid = hashed_id(["ScreenedInteractions.pair", lo_id, hi_id])
        if pair_cid in seen_cids or pair_cid in pos:
            continue
        seen_cids.add(pair_cid)
        row_a, row_b = rows[ja], rows[jb]
        is_bin = bool(
            row_a.get("is_binary", False) and row_b.get("is_binary", False) and scale == 1.0
        )
        pairs.append(
            {
                "covariate_id": pair_cid,
                "name": f"{row_a.get('name', cid_a)} * {row_b.get('name', cid_b)}",
                "analysis": "ScreenedInteractions",
                "concept_id": 0,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": None,
                "window_end": None,
                "is_binary": is_bin,
                "missing_means_zero": True,
                "source_a_covariate_id": cid_a,
                "source_b_covariate_id": cid_b,
            }
        )
    return FittedScreenedInteractions(pairs, scale=scale)


def load_screened_interactions(state: Mapping[str, Any]) -> FittedScreenedInteractions:
    """Rebuild a `FittedScreenedInteractions` from its state."""
    scale = state.get("scale", 1.0)
    pairs = state.get("pairs")
    if (
        isinstance(scale, bool)
        or not isinstance(scale, int | float)
        or not math.isfinite(scale)
        or float(scale) <= 0.0
        or not isinstance(pairs, list)
        or not all(
            isinstance(row, Mapping)
            and isinstance(row.get("covariate_id"), int)
            and not isinstance(row.get("covariate_id"), bool)
            and isinstance(row.get("source_a_covariate_id"), int)
            and not isinstance(row.get("source_a_covariate_id"), bool)
            and isinstance(row.get("source_b_covariate_id"), int)
            and not isinstance(row.get("source_b_covariate_id"), bool)
            for row in pairs
        )
    ):
        raise DataError(
            message(
                "The fitted screened-interactions state is malformed.",
                "Expected a positive finite scale and a list of pair mappings with integer "
                "covariate_id, source_a_covariate_id, and source_b_covariate_id.",
                "Load a model file written by prognos, without editing it.",
                (type(scale).__name__, type(pairs).__name__),
            )
        )
    return FittedScreenedInteractions(pairs, scale=float(scale))
