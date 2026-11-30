"""DuckDB dialect specification for ``prognos._sqlopt``."""

from __future__ import annotations

from collections.abc import Sequence

from prognos._sqlopt.dialects.base import DialectSpec

__all__ = ["DuckDBSpec"]


class DuckDBSpec(DialectSpec):
    """DuckDB dialect primitives with qualified ``temp.`` drops and zonemap ordering."""

    name = "duckdb"
    circe_dialect = "duckdb"
    has_temporary_tables = True
    supports_unlogged = False
    supports_indexes = False
    supports_date_literal = True
    supports_vacuum_analyze = False
    temp_schema_names = ("temp",)

    def create_temp_table_sql(self, name: str, select_sql: str) -> str:
        return f"CREATE OR REPLACE TEMPORARY TABLE {self.quote(name)} AS\n{select_sql}"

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
        del work_schema, unlogged, ttl_epoch
        body = select_sql.rstrip().rstrip(";")
        if order_by:
            cols = ", ".join(self.quote(col) for col in order_by)
            body = f"SELECT * FROM (\n{body}\n) AS _prognos_ord ORDER BY {cols}"
        return self.create_temp_table_sql(name, body)

    def drop_temp_table_sql(self, name: str) -> str:
        return f"DROP TABLE IF EXISTS temp.{self.quote(name)}"

    def drop_table_ref_sql(self, ref: str) -> str:
        if "." not in ref and not ref.startswith("#"):
            return f"DROP TABLE IF EXISTS temp.{ref}"
        return f"DROP TABLE IF EXISTS {ref}"
