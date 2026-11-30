"""Dialect lookup and normalization for ``prognos._sqlopt``."""

from __future__ import annotations

from prognos._sqlopt.dialects.base import DialectSpec, validate_ident, validate_schema
from prognos._sqlopt.dialects.databricks import DatabricksSpec
from prognos._sqlopt.dialects.duckdb import DuckDBSpec
from prognos._sqlopt.dialects.postgresql import PostgresSpec
from prognos._sqlopt.dialects.sqlserver import SqlServerSpec
from prognos._sqlopt.errors import DialectError

__all__ = [
    "DatabricksSpec",
    "DialectSpec",
    "DuckDBSpec",
    "PostgresSpec",
    "SqlServerSpec",
    "dialect_spec",
    "normalize_dialect",
    "validate_ident",
    "validate_schema",
]

_ALIASES: dict[str, str] = {
    "postgresql": "postgresql",
    "postgres": "postgresql",
    "duckdb": "duckdb",
    "sqlserver": "sqlserver",
    "sql server": "sqlserver",
    "mssql": "sqlserver",
    "databricks": "databricks",
    "spark": "databricks",
}

_SPECS: dict[str, type[DialectSpec]] = {
    "postgresql": PostgresSpec,
    "duckdb": DuckDBSpec,
    "sqlserver": SqlServerSpec,
    "databricks": DatabricksSpec,
}


def normalize_dialect(name: str) -> str:
    """Normalize a dialect alias to one of the four supported canonical names."""
    key = name.strip().lower()
    canonical = _ALIASES.get(key)
    if canonical is not None:
        return canonical
    raise DialectError(
        f"Unknown SQL dialect: {name!r}.",
        "sqlopt supports PostgreSQL, DuckDB, SQL Server, and Databricks.",
        "Pass one of 'postgresql', 'duckdb', 'sqlserver', or 'databricks'.",
        name,
    )


def dialect_spec(name: str) -> DialectSpec:
    """Return the `DialectSpec` instance for ``name`` (or alias)."""
    canonical = normalize_dialect(name)
    return _SPECS[canonical]()
