"""Optional compiled Rust native extension loader (``prognos._native``)."""

from __future__ import annotations

import importlib
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from scipy.sparse import csr_matrix

__all__ = ["canonical_csr", "native_module"]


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
