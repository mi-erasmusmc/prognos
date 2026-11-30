"""Base SQL dialect specification, identifier validation, and quoting primitives."""

from __future__ import annotations

import re
from collections.abc import Sequence

from prognos._sqlopt.errors import DialectError

__all__ = [
    "DialectSpec",
    "validate_ident",
    "validate_schema",
]

_UNSAFE_IDENT_RE = re.compile(r'[\x00-\x1f;"\'`\[\]@]|\-\-|/\*|\*/')


def validate_ident(identifier: str, *, field_name: str = "identifier") -> str:
    """Validate that ``identifier`` is a single safe SQL identifier segment."""
    if (
        not isinstance(identifier, str)
        or not identifier
        or not identifier.strip()
        or "." in identifier
        or _UNSAFE_IDENT_RE.search(identifier)
    ):
        raise DialectError(
            f"Invalid SQL identifier for {field_name}: {identifier!r}.",
            "Table and column identifiers must be single-segment names without quotes, "
            "semicolons, dots, @parameters, control characters, or comment markers.",
            "Pass a clean identifier.",
            identifier,
        )
    return identifier


def validate_schema(schema: str, *, field_name: str = "schema") -> list[str]:
    """Validate a possibly dotted schema reference and return its raw segments."""
    if not isinstance(schema, str) or not schema or not schema.strip():
        raise DialectError(
            f"Invalid SQL schema name for {field_name}: {schema!r}.",
            "Schema names must be non-empty strings.",
            "Pass a valid schema name such as 'main' or 'catalog.schema'.",
            schema,
        )
    parts = [part for part in schema.split(".")]
    if any(not part or not part.strip() or _UNSAFE_IDENT_RE.search(part) for part in parts):
        raise DialectError(
            f"Invalid SQL schema name for {field_name}: {schema!r}.",
            "Schema segments must not be empty or contain quotes, semicolons, @parameters, "
            "control characters, or comment markers.",
            "Pass clean schema segments separated by '.'.",
            schema,
        )
    return parts


class DialectSpec:
    """Dialect primitives and scratch-table DDL owned by ``prognos._sqlopt``."""

    name: str = ""
    circe_dialect: str = ""
    has_temporary_tables: bool = True
    supports_unlogged: bool = False
    supports_indexes: bool = False
    supports_date_literal: bool = True
    supports_vacuum_analyze: bool = False
    temp_schema_names: tuple[str, ...] = ()

    def quote(self, identifier: str) -> str:
        """Quote one SQL identifier."""
        return '"' + identifier.replace('"', '""') + '"'

    def validate_and_quote_ident(self, identifier: str, *, field_name: str = "identifier") -> str:
        """Validate ``identifier`` and return its quoted form."""
        return self.quote(validate_ident(identifier, field_name=field_name))

    def validate_and_quote_schema(self, schema: str, *, field_name: str = "schema") -> str:
        """Validate ``schema`` (allowing dot-separated parts) and return its quoted form."""
        parts = validate_schema(schema, field_name=field_name)
        return ".".join(self.quote(part) for part in parts)

    def qualify(self, schema: str | None, table: str) -> str:
        """Return a schema-qualified, quoted table reference."""
        if schema is None:
            return self.quote(table)
        parts = [part for part in schema.split(".") if part]
        return ".".join(self.quote(part) for part in (*parts, table))

    def split_schema(self, schema: str) -> tuple[str | None, str]:
        """Split a possibly dotted schema name into ``(catalog, schema_name)``."""
        parts = [part for part in schema.split(".") if part]
        if len(parts) >= 2:
            return parts[-2], parts[-1]
        if parts:
            return None, parts[0]
        return None, schema

    def literal(self, value: str) -> str:
        """Return a SQL string literal."""
        return "'" + value.replace("'", "''") + "'"

    def unquote_ref(self, ref: str) -> tuple[str, ...]:
        """Split a dotted SQL table reference into unquoted identifier segments."""
        parts: list[str] = []
        for part in ref.split("."):
            if len(part) >= 2 and (
                (part[0] == '"' and part[-1] == '"')
                or (part[0] == "`" and part[-1] == "`")
                or (part[0] == "[" and part[-1] == "]")
            ):
                if part[0] == '"':
                    parts.append(part[1:-1].replace('""', '"'))
                elif part[0] == "`":
                    parts.append(part[1:-1].replace("``", "`"))
                else:
                    parts.append(part[1:-1].replace("]]", "]"))
            else:
                parts.append(part)
        return tuple(parts)

    def is_temp_schema(self, work_schema: str | None) -> bool:
        """Return whether ``work_schema`` refers to session temporary storage."""
        if work_schema is None:
            return self.has_temporary_tables
        return work_schema.strip().lower() in self.temp_schema_names

    def temp_table_ref(self, name: str, *, work_schema: str | None = None) -> str:
        """Return the SQL reference for a session temporary or work-schema scratch table."""
        if self.has_temporary_tables:
            return self.quote(name)
        if work_schema is None:
            raise DialectError(
                f"The {self.name or 'database'} dialect requires a work_schema for temporary data.",
                "This platform has no session-scoped temporary tables, so intermediate tables "
                "are created in a writable schema and dropped afterwards.",
                "Pass work_schema=... to connect().",
                self.name,
            )
        return self.qualify(work_schema, name)

    def _use_unlogged_schema(self, work_schema: str | None, unlogged: bool) -> bool:
        return (
            unlogged
            and self.supports_unlogged
            and work_schema is not None
            and not self.is_temp_schema(work_schema)
        )

    def scratch_table_ref(
        self, name: str, *, work_schema: str | None = None, unlogged: bool = False
    ) -> str:
        """Return the SQL table reference for a temp, unlogged, or work-schema table."""
        if self._use_unlogged_schema(work_schema, unlogged):
            return self.qualify(work_schema, name)
        return self.temp_table_ref(name, work_schema=work_schema)

    def create_temp_table_sql(self, name: str, select_sql: str) -> str:
        """Return a statement creating a native session temporary table from ``select_sql``."""
        raise NotImplementedError

    def create_scratch_table_sql(
        self,
        name: str,
        select_sql: str,
        *,
        work_schema: str | None = None,
        unlogged: bool = False,
        order_by: Sequence[str] | None = None,
        ttl_epoch: int | None = None,
    ) -> str:
        """Return a statement creating a temporary, unlogged, or work-schema table."""
        del order_by, ttl_epoch
        if self.has_temporary_tables and not unlogged:
            return self.create_temp_table_sql(name, select_sql)
        ref = self.scratch_table_ref(name, work_schema=work_schema, unlogged=unlogged)
        return f"CREATE TABLE {ref} AS\n{select_sql}"

    def create_empty_scratch_table_sql(
        self,
        name: str,
        columns: Sequence[tuple[str, str]],
        *,
        work_schema: str | None = None,
        unlogged: bool = False,
    ) -> str:
        """Return DDL creating an empty temporary, unlogged, or work-schema table."""
        ref = self.scratch_table_ref(name, work_schema=work_schema, unlogged=unlogged)
        defs = ",\n  ".join(f"{self.quote(col)} {sql_type}" for col, sql_type in columns)
        if self._use_unlogged_schema(work_schema, unlogged):
            return f"CREATE UNLOGGED TABLE {ref} (\n  {defs}\n)"
        kind = "TEMPORARY TABLE" if self.has_temporary_tables else "TABLE"
        return f"CREATE {kind} {ref} (\n  {defs}\n)"

    def drop_temp_table_sql(self, name: str) -> str:
        """Return a safe ``DROP TABLE IF EXISTS`` statement for a native temporary table."""
        return f"DROP TABLE IF EXISTS {self.quote(name)}"

    def drop_scratch_table_sql(
        self, name: str, *, work_schema: str | None = None, unlogged: bool = False
    ) -> str:
        """Return a safe ``DROP TABLE IF EXISTS`` for a temporary, unlogged, or work table."""
        if self._use_unlogged_schema(work_schema, unlogged):
            return f"DROP TABLE IF EXISTS {self.qualify(work_schema, name)}"
        if self.has_temporary_tables:
            return self.drop_temp_table_sql(name)
        ref = self.temp_table_ref(name, work_schema=work_schema)
        return f"DROP TABLE IF EXISTS {ref}"

    def drop_table_ref_sql(self, ref: str) -> str:
        """Return a safe ``DROP TABLE IF EXISTS`` for an existing SQL table reference."""
        return f"DROP TABLE IF EXISTS {ref}"

    def drop_view_ref_sql(self, ref: str) -> str:
        """Return a safe ``DROP VIEW IF EXISTS`` for an existing SQL view reference."""
        return f"DROP VIEW IF EXISTS {ref}"

    def create_index_sql(
        self, index_name: str, table_ref: str, columns: Sequence[str]
    ) -> str | None:
        """Return a ``CREATE INDEX`` statement if this dialect benefits from B-tree indexes."""
        del index_name, table_ref, columns
        return None

    def add_primary_key_sql(self, table_ref: str, columns: Sequence[str]) -> str | None:
        """Return an ``ALTER TABLE ... ADD PRIMARY KEY`` statement if supported."""
        del table_ref, columns
        return None

    def analyze_sql(self, table_ref: str) -> str | None:
        """Return a lightweight statistics-gathering statement if supported."""
        del table_ref
        return None

    def vacuum_analyze_sql(self, table_ref: str) -> str | None:
        """Return a visibility-map + stats maintenance statement if supported."""
        del table_ref
        return None

    def comment_table_sql(self, table_ref: str, comment: str) -> str | None:
        """Return a ``COMMENT ON TABLE`` statement if supported."""
        del table_ref, comment
        return None

    def table_exists_sql(self, schema: str, table: str) -> str | None:
        """Return a metadata query yielding a row when ``schema.table`` exists, or ``None``."""
        catalog, schema_name = self.split_schema(schema)
        cat_clause = f" AND table_catalog = {self.literal(catalog)}" if catalog else ""
        return (
            "SELECT 1 AS ok FROM information_schema.tables "
            f"WHERE table_schema = {self.literal(schema_name)} "
            f"AND table_name = {self.literal(table)}{cat_clause}"
        )
