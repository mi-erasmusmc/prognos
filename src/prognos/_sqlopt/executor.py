"""Minimal transport protocols and pure-stdlib executor adapters."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, cast

from prognos._sqlopt.dialects import normalize_dialect

__all__ = [
    "BulkLoader",
    "CallableExecutor",
    "DbApiExecutor",
    "ScratchTarget",
    "SqlExecutor",
]


@dataclass(frozen=True, slots=True)
class ScratchTarget:
    """Resolved physical destination for a temporary or work-schema scratch table."""

    logical_name: str
    physical_name: str
    schema: str | None
    kind: Literal["temp", "unlogged", "table"]
    quoted_ref: str


class SqlExecutor(Protocol):
    """Minimal database transport interface decoupled from schema and storage policy."""

    @property
    def dialect(self) -> str:
        """Canonical dialect name (``postgresql``, ``duckdb``, ``sqlserver``, ``databricks``)."""
        ...

    def execute(self, sql: str) -> None:
        """Execute a SQL statement that produces no result set."""
        ...

    def fetch_rows(self, sql: str) -> Sequence[tuple[object, ...]]:
        """Execute a small metadata/verification query and return tuple rows."""
        ...


class BulkLoader(Protocol):
    """Optional fast bulk-upload transport (for example ADBC/DuckDB Arrow ingest)."""

    def ingest_into_target(self, target: ScratchTarget, payload: object) -> bool:
        """Load ``payload`` into ``target`` if supported; return ``False`` to fall back."""
        ...


class _DbApiCursor(Protocol):
    def execute(self, operation: str, /) -> object: ...
    def fetchall(self) -> Sequence[Sequence[object]]: ...
    def close(self) -> object: ...


class _DbApiConnection(Protocol):
    def cursor(self) -> _DbApiCursor: ...


class DbApiExecutor:
    """Wrap any PEP 249 DB-API connection into a `SqlExecutor`."""

    def __init__(self, connection: object, dialect: str) -> None:
        self._connection = connection
        self._dialect = normalize_dialect(dialect)

    @property
    def dialect(self) -> str:
        """Canonical SQL dialect name."""
        return self._dialect

    def execute(self, sql: str) -> None:
        """Execute ``sql`` on a fresh DB-API cursor."""
        cursor = cast(_DbApiConnection, self._connection).cursor()
        try:
            cursor.execute(sql)
        finally:
            cursor.close()

    def fetch_rows(self, sql: str) -> Sequence[tuple[object, ...]]:
        """Run ``sql`` and return all fetched rows as tuples."""
        cursor = cast(_DbApiConnection, self._connection).cursor()
        try:
            cursor.execute(sql)
            rows = cursor.fetchall()
        finally:
            cursor.close()
        return [tuple(row) for row in rows]


class CallableExecutor:
    """Wrap plain callables (e.g., SQLAlchemy driver hooks or R callbacks) as a SqlExecutor."""

    def __init__(
        self,
        dialect: str,
        execute_fn: Callable[[str], None],
        fetch_rows_fn: Callable[[str], Sequence[tuple[object, ...]]],
    ) -> None:
        self._dialect = normalize_dialect(dialect)
        self._execute_fn = execute_fn
        self._fetch_rows_fn = fetch_rows_fn

    @property
    def dialect(self) -> str:
        """Canonical SQL dialect name."""
        return self._dialect

    def execute(self, sql: str) -> None:
        """Delegate statement execution."""
        self._execute_fn(sql)

    def fetch_rows(self, sql: str) -> Sequence[tuple[object, ...]]:
        """Delegate row fetching."""
        return [tuple(row) for row in self._fetch_rows_fn(sql)]
