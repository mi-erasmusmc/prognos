"""PostgreSQL dialect specification for ``prognos._sqlopt``."""

from __future__ import annotations

from collections.abc import Sequence

from prognos._sqlopt.dialects.base import DialectSpec

__all__ = ["PostgresSpec"]


class PostgresSpec(DialectSpec):
    """PostgreSQL dialect primitives supporting ``pg_temp`` and ``UNLOGGED`` scratch storage."""

    name = "postgresql"
    circe_dialect = "postgresql"
    has_temporary_tables = True
    supports_unlogged = True
    supports_indexes = True
    supports_date_literal = True
    supports_vacuum_analyze = True
    temp_schema_names = ("pg_temp",)

    def create_temp_table_sql(self, name: str, select_sql: str) -> str:
        return f"CREATE TEMPORARY TABLE {self.quote(name)} AS\n{select_sql}"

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
        del order_by, ttl_epoch
        if unlogged and work_schema is not None and not self.is_temp_schema(work_schema):
            ref = self.qualify(work_schema, name)
            return f"CREATE UNLOGGED TABLE {ref} AS\n{select_sql}"
        return self.create_temp_table_sql(name, select_sql)

    def drop_temp_table_sql(self, name: str) -> str:
        return f"DROP TABLE IF EXISTS pg_temp.{self.quote(name)}"

    def drop_table_ref_sql(self, ref: str) -> str:
        if "." not in ref and not ref.startswith("#"):
            return f"DROP TABLE IF EXISTS pg_temp.{ref}"
        return f"DROP TABLE IF EXISTS {ref}"

    def create_index_sql(
        self, index_name: str, table_ref: str, columns: Sequence[str]
    ) -> str | None:
        if not columns:
            return None
        cols = ", ".join(self.quote(col) for col in columns)
        return f"CREATE INDEX IF NOT EXISTS {self.quote(index_name)} ON {table_ref} ({cols})"

    def add_primary_key_sql(self, table_ref: str, columns: Sequence[str]) -> str | None:
        if not columns:
            return None
        cols = ", ".join(self.quote(col) for col in columns)
        return f"ALTER TABLE {table_ref} ADD PRIMARY KEY ({cols})"

    def analyze_sql(self, table_ref: str) -> str | None:
        return f"ANALYZE {table_ref}"

    def vacuum_analyze_sql(self, table_ref: str) -> str | None:
        return f"VACUUM ANALYZE {table_ref}"

    def comment_table_sql(self, table_ref: str, comment: str) -> str | None:
        return f"COMMENT ON TABLE {table_ref} IS {self.literal(comment)}"

    def table_exists_sql(self, schema: str, table: str) -> str | None:
        _, schema_name = self.split_schema(schema)
        if schema_name.lower() == "pg_temp":
            return (
                "SELECT 1 AS ok FROM pg_catalog.pg_class c "
                "WHERE c.relnamespace = pg_catalog.pg_my_temp_schema() "
                f"AND c.relname = {self.literal(table)}"
            )
        return super().table_exists_sql(schema, table)
