"""Microsoft SQL Server dialect specification for ``prognos._sqlopt``."""

from __future__ import annotations

from collections.abc import Sequence

from prognos._sqlopt.dialects.base import DialectSpec

__all__ = ["SqlServerSpec"]


class SqlServerSpec(DialectSpec):
    """T-SQL dialect primitives using ``#temp`` tables and bracket quoting."""

    name = "sqlserver"
    circe_dialect = "sql server"
    has_temporary_tables = True
    supports_unlogged = False
    supports_indexes = True
    supports_date_literal = False
    supports_vacuum_analyze = False
    temp_schema_names = ("tempdb",)

    def quote(self, identifier: str) -> str:
        return "[" + identifier.replace("]", "]]") + "]"

    def temp_table_ref(self, name: str, *, work_schema: str | None = None) -> str:
        del work_schema
        return self.quote(name if name.startswith("#") else f"#{name}")

    def create_temp_table_sql(self, name: str, select_sql: str) -> str:
        return f"SELECT * INTO {self.temp_table_ref(name)} FROM (\n{select_sql}\n) AS _prognos_src"

    def create_empty_scratch_table_sql(
        self,
        name: str,
        columns: Sequence[tuple[str, str]],
        *,
        work_schema: str | None = None,
        unlogged: bool = False,
    ) -> str:
        del work_schema, unlogged
        ref = self.temp_table_ref(name)
        defs = ",\n  ".join(f"{self.quote(col)} {sql_type}" for col, sql_type in columns)
        return f"CREATE TABLE {ref} (\n  {defs}\n)"

    def drop_temp_table_sql(self, name: str) -> str:
        return f"DROP TABLE IF EXISTS {self.temp_table_ref(name)}"

    def drop_scratch_table_sql(
        self, name: str, *, work_schema: str | None = None, unlogged: bool = False
    ) -> str:
        del work_schema, unlogged
        return self.drop_temp_table_sql(name)

    def create_index_sql(
        self, index_name: str, table_ref: str, columns: Sequence[str]
    ) -> str | None:
        if not columns:
            return None
        cols = ", ".join(self.quote(col) for col in columns)
        return f"CREATE INDEX {self.quote(index_name)} ON {table_ref} ({cols})"

    def analyze_sql(self, table_ref: str) -> str | None:
        return f"UPDATE STATISTICS {table_ref}"

    def table_exists_sql(self, schema: str, table: str) -> str | None:
        catalog, schema_name = self.split_schema(schema)
        info = (
            f"{self.quote(catalog)}.information_schema.tables"
            if catalog is not None
            else "information_schema.tables"
        )
        return (
            f"SELECT 1 AS ok FROM {info} "
            f"WHERE table_schema = {self.literal(schema_name)} "
            f"AND table_name = {self.literal(table)}"
        )
