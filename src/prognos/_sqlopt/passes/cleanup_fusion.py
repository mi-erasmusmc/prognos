"""Redundant statement fusion pass (eliding ``TRUNCATE`` immediately before ``DROP``)."""

from __future__ import annotations

from collections.abc import Sequence

from prognos._sqlopt.dialects import dialect_spec
from prognos._sqlopt.lexer import classify_statement

__all__ = ["fuse_truncate_drop"]


def fuse_truncate_drop(statements: Sequence[str], dialect: str) -> tuple[list[str], int]:
    """Remove ``TRUNCATE TABLE X`` when immediately followed by ``DROP TABLE [IF EXISTS] X``."""
    spec = dialect_spec(dialect)
    out: list[str] = []
    elided = 0
    n = len(statements)
    i = 0
    while i < n:
        stmt = statements[i]
        if i + 1 < n:
            cur_info = classify_statement(stmt)
            nxt_info = classify_statement(statements[i + 1])
            if (
                cur_info.kind == "truncate"
                and nxt_info.kind == "drop"
                and cur_info.target_ref is not None
                and nxt_info.target_ref is not None
                and spec.unquote_ref(cur_info.target_ref) == spec.unquote_ref(nxt_info.target_ref)
            ):
                elided += 1
                i += 1
                continue
        out.append(stmt)
        i += 1
    return out, elided
