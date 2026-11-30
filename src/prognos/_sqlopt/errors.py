"""Structured exception hierarchy for ``prognos._sqlopt``."""

from __future__ import annotations

__all__ = [
    "DialectError",
    "PlanError",
    "ScratchError",
    "SqlOptError",
    "VerificationError",
]


class SqlOptError(Exception):
    """Base error raised by the query and execution optimization layer.

    Attributes:
        what: What failed.
        why: Why the failure occurred.
        fix: How a caller or user can address it.
        got: Optional offending value or SQL snippet.
    """

    def __init__(self, what: str, why: str, fix: str, got: object = None) -> None:
        self.what = what
        self.why = why
        self.fix = fix
        self.got = got
        detail = f"{what}\n{why}\n{fix}"
        if got is not None:
            detail += f"\nGot: {got!r}"
        super().__init__(detail)


class DialectError(SqlOptError):
    """Raised on unsupported SQL dialects or unsafe identifiers."""


class ScratchError(SqlOptError):
    """Raised when scratch table creation, upload, or cleanup fails."""


class PlanError(SqlOptError):
    """Raised when an execution plan is invalid or cannot be compiled."""


class VerificationError(SqlOptError):
    """Raised when differential equivalence verification detects a mismatch."""
