"""Differential equivalence verification helpers for ``prognos._sqlopt``."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from prognos._sqlopt.errors import VerificationError

__all__ = ["verify_row_equivalence"]


def verify_row_equivalence(
    baseline_rows: Sequence[tuple[object, ...]],
    optimized_rows: Sequence[tuple[object, ...]],
    *,
    label: str = "query",
) -> None:
    """Assert order-insensitive multiset equality between baseline and optimized results.

    Raises:
        VerificationError: If row counts or row multisets differ.
    """
    base_norm = [tuple(str(v) if v is not None else None for v in row) for row in baseline_rows]
    opt_norm = [tuple(str(v) if v is not None else None for v in row) for row in optimized_rows]
    if len(base_norm) != len(opt_norm):
        raise VerificationError(
            f"Row-count mismatch in {label}.",
            (
                f"Baseline produced {len(base_norm)} row(s), "
                f"optimized produced {len(opt_norm)} row(s)."
            ),
            "Disable the failing pass or run with optimize=False.",
            {"baseline": len(base_norm), "optimized": len(opt_norm)},
        )
    base_counts = Counter(base_norm)
    opt_counts = Counter(opt_norm)
    if base_counts != opt_counts:
        only_base = list((base_counts - opt_counts).elements())[:5]
        only_opt = list((opt_counts - base_counts).elements())[:5]
        raise VerificationError(
            f"Row-set mismatch in {label}.",
            "Optimized plan returned different cohort/query rows than baseline.",
            "Disable the failing pass or inspect the diff.",
            {"only_baseline": only_base, "only_optimized": only_opt},
        )
