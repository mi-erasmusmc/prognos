"""Optional compiled Rust native extension loader (``prognos._native``)."""

from __future__ import annotations

import importlib
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
    from scipy.sparse import csr_matrix

__all__ = ["canonical_csr", "csr_matvec", "csr_rmatvec", "native_module"]


def canonical_csr(
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
    shape: tuple[int, int],
) -> csr_matrix:
    """Wrap read-only canonical CSR buffers without copying or sorting."""
    from scipy.sparse import csr_matrix

    for arr in (data, indices, indptr):
        arr.flags.writeable = False
    matrix = csr_matrix((data, indices, indptr), shape=shape, copy=False)
    for arr in (matrix.data, matrix.indices, matrix.indptr):
        arr.flags.writeable = False
    matrix.has_sorted_indices = True
    matrix.has_canonical_format = True
    return matrix


_SENTINEL = object()
_CACHED: Any = _SENTINEL


def native_module() -> Any | None:  # noqa: ANN401
    """Return the compiled ``prognos._native`` module, or ``None`` if unavailable/disabled."""
    global _CACHED
    if os.environ.get("PROGNOS_DISABLE_NATIVE") == "1":
        return None
    if _CACHED is not _SENTINEL:
        return _CACHED
    try:
        _native = importlib.import_module("prognos._native")
    except ImportError:
        _CACHED = None
        return None
    _CACHED = _native
    return _CACHED


def csr_matvec(
    matrix: csr_matrix,
    x: NDArray[Any],
    *,
    intercept: float = 0.0,
    present_offset: NDArray[Any] | None = None,
) -> NDArray[np.float64]:
    """Compute ``intercept + matrix @ x`` in float64 without promoting float32 CSR data.

    When ``present_offset`` is provided, adds ``present_offset[j]`` for every explicitly stored
    entry ``(i, j)`` in ``matrix`` in the same fused pass (avoiding temporary copies).
    """
    import numpy as np

    x_f64 = np.ascontiguousarray(x, dtype=np.float64)
    off_f64 = (
        None if present_offset is None else np.ascontiguousarray(present_offset, dtype=np.float64)
    )
    native = native_module()
    if (
        native is not None
        and matrix.indptr.dtype in (np.int32, np.int64)
        and matrix.indices.dtype in (np.int32, np.int64)
        and matrix.data.dtype in (np.float32, np.float64)
    ):
        out: NDArray[np.float64] = native.csr_matvec_f64(
            matrix.indptr,
            matrix.indices,
            matrix.data,
            x_f64,
            float(intercept),
            off_f64,
        )
        return out

    eta = np.asarray(float(intercept) + matrix @ x_f64, dtype=np.float64)
    if off_f64 is not None and matrix.nnz > 0:
        nz_off = off_f64[matrix.indices]
        hit = nz_off != 0.0
        if bool(np.any(hit)):
            n_rows = int(matrix.shape[0])
            row_idx = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(matrix.indptr))
            np.add.at(eta, row_idx[hit], nz_off[hit])
    return eta


def csr_rmatvec(matrix: csr_matrix, r: NDArray[Any]) -> NDArray[np.float64]:
    """Compute ``matrix.T @ r`` in float64 without promoting float32 CSR data."""
    import numpy as np

    r_f64 = np.ascontiguousarray(r, dtype=np.float64)
    native = native_module()
    if (
        native is not None
        and matrix.indptr.dtype in (np.int32, np.int64)
        and matrix.indices.dtype in (np.int32, np.int64)
        and matrix.data.dtype in (np.float32, np.float64)
    ):
        out: NDArray[np.float64] = native.csr_rmatvec_f64(
            matrix.indptr,
            matrix.indices,
            matrix.data,
            r_f64,
            int(matrix.shape[1]),
        )
        return out
    return np.asarray(matrix.T @ r_f64, dtype=np.float64)
