"""SQL dialects: what differs between database platforms.

Every SQL template in `prognos._db` is written once and calls a dialect object for
the parts that differ between platforms: date arithmetic, casts, string concatenation,
inline values, row limits, temporary or work-schema scratch tables, and identifier
quoting. A new platform is added by writing one dialect here and reusing
`AdbcAdapter` or
`DbApiAdapter`; nothing in ``extract`` changes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar, Literal

from prognos._errors import DatabaseError, message
from prognos._sqlopt.dialects import DialectSpec, dialect_spec
from prognos._sqlopt.errors import DialectError

__all__ = [
    "DatabricksDialect",
    "Dialect",
    "DuckDBDialect",
    "PostgresDialect",
    "SqlServerDialect",
    "SqlType",
    "dialect_for",
]

SqlType = Literal["int", "bigint", "smallint", "real", "double", "date", "text"]


def _as_database_error(error: DialectError) -> DatabaseError:
    return DatabaseError(message(error.what, error.why, error.fix, error.got))


class Dialect:
    """The SQL that differs between platforms. Subclass it for each platform."""

    name: str = ""
    has_temporary_tables: bool = True
    _TYPES: ClassVar[dict[str, str]] = {}

    def _spec(self) -> DialectSpec:
        if not self.name:
            return DialectSpec()
        try:
            return dialect_spec(self.name)
        except DialectError as error:
            raise _as_database_error(error) from error

    def quote(self, identifier: str) -> str:
        """Quote an identifier such as a schema or table name."""
        return self._spec().quote(identifier)

    def qualify(self, schema: str | None, table: str) -> str:
        """Return a schema-qualified, quoted table name.

        Supports multi-part schema names such as ``catalog.schema`` or ``db.dbo`` by
        quoting each dot-separated segment separately.
        """
        return self._spec().qualify(schema, table)

    def split_schema(self, schema: str) -> tuple[str | None, str]:
        """Split a possibly dotted schema name into ``(catalog, schema_name)``."""
        return self._spec().split_schema(schema)

    def literal(self, value: str) -> str:
        """Return a string literal."""
        return self._spec().literal(value)

    def sql_type_name(self, sql_type: SqlType) -> str:
        """Return the dialect's SQL type name for a portable `SqlType`."""
        return self._TYPES[sql_type]

    def cast(self, expression: str, sql_type: SqlType) -> str:
        """Cast an expression to a portable type."""
        raise NotImplementedError

    def concat(self, *expressions: str) -> str:
        """Return an expression that concatenates SQL text expressions."""
        if not expressions:
            return self.literal("")
        if len(expressions) == 1:
            return expressions[0]
        return "(" + " || ".join(expressions) + ")"

    def string_length(self, expression: str) -> str:
        """Return the character length of a SQL string expression."""
        return f"LENGTH({expression})"

    def stddev_samp(self, expression: str) -> str:
        """Return the sample standard deviation aggregate of a numeric expression."""
        return f"STDDEV_SAMP({expression})"

    def ln(self, expression: str) -> str:
        """Return the natural logarithm of a positive numeric expression."""
        return f"LN({expression})"

    def regr_slope(self, y: str, x: str) -> str:
        """Return the OLS slope of ``y`` on ``x``, or ``NULL`` when undefined."""
        return (
            f"CASE WHEN COUNT({x}) >= 2 AND MIN({x}) <> MAX({x}) "
            f"THEN REGR_SLOPE({y}, {x}) ELSE NULL END"
        )

    def select_limit(self, projection: str, rest: str, n: int) -> str:
        """Return a ``SELECT`` statement capped at at most ``n`` rows."""
        return f"SELECT {projection} {rest} LIMIT {int(n)}"

    def inline_values(
        self, alias: str, columns: Sequence[str], rows: Sequence[Sequence[str]]
    ) -> str:
        """Return an inline table expression ``(VALUES ...) AS alias(col1, ...)``."""
        body = ",\n    ".join("(" + ", ".join(row) + ")" for row in rows)
        cols = ", ".join(columns)
        return f"(VALUES\n    {body}\n    ) AS {alias}({cols})"

    def date_diff(self, start: str, end: str) -> str:
        """Return the number of days from ``start`` to ``end`` (negative if before)."""
        raise NotImplementedError

    def add_days(self, date: str, days: str) -> str:
        """Return ``date`` plus ``days`` days, as a date."""
        raise NotImplementedError

    def year(self, date: str) -> str:
        """Return the calendar year of a date as an integer."""
        raise NotImplementedError

    def month(self, date: str) -> str:
        """Return the calendar month of a date as an integer."""
        raise NotImplementedError

    def temp_table_ref(self, name: str, *, work_schema: str | None = None) -> str:
        """Return the SQL table reference for a session temporary or work-schema table."""
        if self.has_temporary_tables:
            return self.quote(name)
        if work_schema is None:
            raise DatabaseError(
                message(
                    f"The {self.name or 'database'} dialect requires a work_schema for "
                    "temporary data.",
                    "This platform has no session-scoped temporary tables, so intermediate "
                    "tables are created in a writable schema and dropped afterwards.",
                    "Pass work_schema=... to connect().",
                    self.name,
                )
            )
        return self.qualify(work_schema, name)

    def create_temp_table(self, name: str, select: str) -> str:
        """Return one statement that stores the result of ``select`` in a temporary table.

        Callers drop the table first with `drop_table`: not every platform can
        replace a table in the same statement that creates it.
        """
        raise NotImplementedError

    def create_scratch_table(
        self, name: str, select: str, *, work_schema: str | None = None
    ) -> str:
        """Return one statement that stores ``select`` in a temporary or work-schema table."""
        if self.has_temporary_tables:
            return self.create_temp_table(name, select)
        ref = self.temp_table_ref(name, work_schema=work_schema)
        return f"CREATE TABLE {ref} AS\n{select}"

    def create_empty_scratch_table(
        self,
        name: str,
        columns: Sequence[tuple[str, SqlType]],
        *,
        work_schema: str | None = None,
    ) -> str:
        """Return a DDL statement creating an empty temporary or work-schema table."""
        ref = self.temp_table_ref(name, work_schema=work_schema)
        defs = ",\n  ".join(
            f"{self.quote(col)} {self.sql_type_name(kind)}" for col, kind in columns
        )
        kind = "TEMPORARY TABLE" if self.has_temporary_tables else "TABLE"
        return f"CREATE {kind} {ref} (\n  {defs}\n)"

    def drop_table(self, name: str) -> str:
        """Return a statement that drops a temporary table if it exists."""
        try:
            return self._spec().drop_temp_table_sql(name)
        except DialectError as error:
            raise _as_database_error(error) from error

    def drop_scratch_table(self, name: str, *, work_schema: str | None = None) -> str:
        """Return a statement that drops a temporary or work-schema scratch table."""
        try:
            return self._spec().drop_scratch_table_sql(name, work_schema=work_schema)
        except DialectError as error:
            raise _as_database_error(error) from error

    def after_create_scratch(self, name: str, *, work_schema: str | None = None) -> str | None:
        """Return an optional maintenance statement (such as ``ANALYZE``) after creating."""
        del name, work_schema
        return None

    def table_exists_sql(self, schema: str, table: str) -> str | None:
        """Return a query returning at least one row when ``schema.table`` exists.

        Returns ``None`` when existence is best probed directly with a zero-row query.
        """
        try:
            return self._spec().table_exists_sql(schema, table)
        except DialectError as error:
            raise _as_database_error(error) from error


class DuckDBDialect(Dialect):
    """DuckDB."""

    name = "duckdb"

    _TYPES: ClassVar[dict[str, str]] = {
        "int": "INTEGER",
        "bigint": "BIGINT",
        "smallint": "SMALLINT",
        "real": "REAL",
        "double": "DOUBLE",
        "date": "DATE",
        "text": "VARCHAR",
    }

    def cast(self, expression: str, sql_type: SqlType) -> str:
        return f"CAST({expression} AS {self._TYPES[sql_type]})"

    def date_diff(self, start: str, end: str) -> str:
        return f"CAST(date_diff('day', CAST({start} AS DATE), CAST({end} AS DATE)) AS INTEGER)"

    def add_days(self, date: str, days: str) -> str:
        return f"(CAST({date} AS DATE) + CAST({days} AS INTEGER))"

    def year(self, date: str) -> str:
        return f"CAST(year({date}) AS INTEGER)"

    def month(self, date: str) -> str:
        return f"CAST(month({date}) AS INTEGER)"

    def create_temp_table(self, name: str, select: str) -> str:
        return f"CREATE OR REPLACE TEMPORARY TABLE {self.quote(name)} AS\n{select}"


class PostgresDialect(Dialect):
    """PostgreSQL.

    Subtracting two dates gives whole days and adding an integer to a date gives a date,
    so date arithmetic needs no functions. A temporary table lives in the session's own
    ``pg_temp`` schema, which PostgreSQL searches before any other, so templates refer to
    it by its bare quoted name; `drop_table` names ``pg_temp`` explicitly so that it
    can never drop a permanent table of the same name.
    """

    name = "postgresql"

    _TYPES: ClassVar[dict[str, str]] = {
        "int": "INTEGER",
        "bigint": "BIGINT",
        "smallint": "SMALLINT",
        "real": "REAL",
        "double": "DOUBLE PRECISION",
        "date": "DATE",
        "text": "TEXT",
    }

    def cast(self, expression: str, sql_type: SqlType) -> str:
        return f"CAST({expression} AS {self._TYPES[sql_type]})"

    def date_diff(self, start: str, end: str) -> str:
        return f"(CAST({end} AS DATE) - CAST({start} AS DATE))"

    def add_days(self, date: str, days: str) -> str:
        return f"(CAST({date} AS DATE) + CAST({days} AS INTEGER))"

    def year(self, date: str) -> str:
        return f"CAST(EXTRACT(YEAR FROM CAST({date} AS DATE)) AS INTEGER)"

    def month(self, date: str) -> str:
        return f"CAST(EXTRACT(MONTH FROM CAST({date} AS DATE)) AS INTEGER)"

    def create_temp_table(self, name: str, select: str) -> str:
        return f"CREATE TEMPORARY TABLE {self.quote(name)} AS\n{select}"

    def after_create_scratch(self, name: str, *, work_schema: str | None = None) -> str | None:
        spec = self._spec()
        unlogged = work_schema is not None and not spec.is_temp_schema(work_schema)
        ref = spec.scratch_table_ref(name, work_schema=work_schema, unlogged=unlogged)
        return spec.analyze_sql(ref)


class SqlServerDialect(Dialect):
    """Microsoft SQL Server (T-SQL).

    Uses ``NVARCHAR(4000)`` for text columns so ``UNION``, ``DISTINCT``, ``GROUP BY`` and
    long concept names work cleanly without truncation. Local session temporary tables use
    the ``#`` prefix with ``SELECT ... INTO`` instead of ``CREATE TABLE ... AS SELECT``.
    """

    name = "sqlserver"
    has_temporary_tables = True

    _TYPES: ClassVar[dict[str, str]] = {
        "int": "INT",
        "bigint": "BIGINT",
        "smallint": "SMALLINT",
        "real": "REAL",
        "double": "FLOAT",
        "date": "DATE",
        "text": "NVARCHAR(4000)",
    }

    def cast(self, expression: str, sql_type: SqlType) -> str:
        return f"CAST({expression} AS {self._TYPES[sql_type]})"

    def concat(self, *expressions: str) -> str:
        if not expressions:
            return self.literal("")
        if len(expressions) == 1:
            return expressions[0]
        return "(" + " + ".join(expressions) + ")"

    def string_length(self, expression: str) -> str:
        return f"LEN({expression})"

    def stddev_samp(self, expression: str) -> str:
        return f"STDEV({expression})"

    def ln(self, expression: str) -> str:
        return f"LOG({expression})"

    def regr_slope(self, y: str, x: str) -> str:
        n = self.cast(f"COUNT({x})", "double")
        num = f"({n} * SUM(({x}) * ({y})) - SUM({x}) * SUM({y}))"
        den = f"({n} * SUM(({x}) * ({x})) - SUM({x}) * SUM({x}))"
        return (
            f"CASE WHEN COUNT({x}) >= 2 AND MIN({x}) <> MAX({x}) "
            f"THEN ({num} / NULLIF({den}, 0.0)) ELSE NULL END"
        )

    def select_limit(self, projection: str, rest: str, n: int) -> str:
        return f"SELECT TOP ({int(n)}) {projection} {rest}"

    def date_diff(self, start: str, end: str) -> str:
        return f"CAST(DATEDIFF(day, CAST({start} AS DATE), CAST({end} AS DATE)) AS INT)"

    def add_days(self, date: str, days: str) -> str:
        return f"DATEADD(day, CAST({days} AS INT), CAST({date} AS DATE))"

    def year(self, date: str) -> str:
        return f"CAST(YEAR(CAST({date} AS DATE)) AS INT)"

    def month(self, date: str) -> str:
        return f"CAST(MONTH(CAST({date} AS DATE)) AS INT)"

    def temp_table_ref(self, name: str, *, work_schema: str | None = None) -> str:
        return self.quote(name if name.startswith("#") else f"#{name}")

    def create_temp_table(self, name: str, select: str) -> str:
        return f"SELECT * INTO {self.temp_table_ref(name)} FROM (\n{select}\n) AS _prognos_src"

    def create_empty_scratch_table(
        self,
        name: str,
        columns: Sequence[tuple[str, SqlType]],
        *,
        work_schema: str | None = None,
    ) -> str:
        ref = self.temp_table_ref(name)
        defs = ",\n  ".join(
            f"{self.quote(col)} {self.sql_type_name(kind)}" for col, kind in columns
        )
        return f"CREATE TABLE {ref} (\n  {defs}\n)"


class DatabricksDialect(Dialect):
    """Databricks / Spark SQL.

    Uses backtick-quoted identifiers (supporting 3-part Unity Catalog paths
    ``catalog.schema.table``), ``DATEDIFF(end, start)`` ordering, and real scratch tables
    under ``work_schema`` because Spark/Databricks has no session temporary tables.
    """

    name = "databricks"
    has_temporary_tables = False

    _TYPES: ClassVar[dict[str, str]] = {
        "int": "INT",
        "bigint": "BIGINT",
        "smallint": "SMALLINT",
        "real": "FLOAT",
        "double": "DOUBLE",
        "date": "DATE",
        "text": "STRING",
    }

    def cast(self, expression: str, sql_type: SqlType) -> str:
        return f"CAST({expression} AS {self._TYPES[sql_type]})"

    def date_diff(self, start: str, end: str) -> str:
        return f"CAST(DATEDIFF(CAST({end} AS DATE), CAST({start} AS DATE)) AS INT)"

    def add_days(self, date: str, days: str) -> str:
        return f"DATE_ADD(CAST({date} AS DATE), CAST({days} AS INT))"

    def year(self, date: str) -> str:
        return f"CAST(YEAR(CAST({date} AS DATE)) AS INT)"

    def month(self, date: str) -> str:
        return f"CAST(MONTH(CAST({date} AS DATE)) AS INT)"

    def create_temp_table(self, name: str, select: str) -> str:
        try:
            return self._spec().create_temp_table_sql(name, select)
        except DialectError as error:
            raise _as_database_error(error) from error


_DIALECTS: dict[str, type[Dialect]] = {
    "duckdb": DuckDBDialect,
    "postgresql": PostgresDialect,
    "sqlserver": SqlServerDialect,
    "databricks": DatabricksDialect,
}


def dialect_for(name: str) -> Dialect:
    """Return the dialect object for a dialect name.

    Raises:
        DatabaseError: If the dialect is unknown in this version of prognos.
    """
    cls = _DIALECTS.get(name)
    if cls is not None:
        return cls()
    raise DatabaseError(
        message(
            "Unknown SQL dialect.",
            "prognos writes SQL for a fixed set of platforms.",
            "Pass one of 'duckdb', 'postgresql', 'sqlserver' or 'databricks'.",
            name,
        )
    )
