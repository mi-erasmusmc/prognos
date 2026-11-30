"""Seeds: one per run, with a separate stream for each step."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

__all__ = ["derive_seed", "hash_ids", "hash_uniform"]


def derive_seed(seed: int, step: str) -> int:
    """Return the seed for one named step of a run.

    Each step that needs randomness derives its own seed from the run's seed and the
    step's name, so adding or reordering steps does not change the others.

    Args:
        seed: The seed the run was started with.
        step: A stable name for the step, such as ``"split"`` or ``"fit.fold_2"``.

    Returns:
        A non-negative integer below 2**63 that depends only on ``seed`` and ``step``.

    Example:
        >>> derive_seed(0, "split") == derive_seed(0, "split")
        True
        >>> derive_seed(0, "split") != derive_seed(1, "split")
        True
    """
    digest = hashlib.sha256(f"{seed}:{step}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def hash_ids(ids: NDArray[np.int64], seed: int) -> NDArray[np.uint64]:
    """Return the SplitMix64 hash of each id mixed with a seed.

    The result depends only on the id and the seed, not on the order of ``ids``, the
    platform or a random number generator, so the same person gets the same number in
    every run, at every site and on every database. Used to sample persons in
    ``extract`` and to assign persons in an unstratified ``split``.

    Args:
        ids: Whole numbers, usually ``person_id`` values.
        seed: The step's seed (from `derive_seed`).

    Returns:
        One unsigned 64-bit number per id.

    Example:
        >>> import numpy as np
        >>> a = hash_ids(np.array([1, 2], dtype=np.int64), 7)
        >>> b = hash_ids(np.array([2, 1], dtype=np.int64), 7)
        >>> bool(a[0] == b[1])
        True
    """
    import numpy as np

    with np.errstate(over="ignore"):
        x = np.asarray(ids, dtype=np.int64).astype(np.uint64)
        x = x ^ np.uint64(seed & 0xFFFFFFFFFFFFFFFF)
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    out: NDArray[np.uint64] = x
    return out


def hash_uniform(ids: NDArray[np.int64], seed: int) -> NDArray[np.float64]:
    """Map each id to a number in [0, 1) from its `hash_ids` value.

    Example:
        >>> import numpy as np
        >>> u = hash_uniform(np.arange(1000, dtype=np.int64), 0)
        >>> bool(((u >= 0) & (u < 1)).all())
        True
    """
    import numpy as np

    out: NDArray[np.float64] = (hash_ids(ids, seed) >> np.uint64(11)).astype(np.float64) / float(
        2**53
    )
    return out
