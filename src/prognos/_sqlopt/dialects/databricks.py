"""Databricks / Spark SQL dialect specification for ``prognos._sqlopt``."""

from __future__ import annotations

from collections.abc import Sequence

from prognos._sqlopt.dialects.base import DialectSpec
from prognos._sqlopt.errors import DialectError

__all__ = ["DatabricksSpec"]


class DatabricksSpec(DialectSpec):
    """Databricks SQL / Spark dialect primitives using backticks and ``work_schema`` tables."""

    name = "databricks"
    circe_dialect = "spark"
    has_temporary_tables = False
    supports_unlogged = False
    supports_indexes = False
    supports_date_literal = True
    supports_vacuum_analyze = False
    temp_schema_names = ()

    def quote(self, identifier: str) -> str:
        return "`" + identifier.replace("`", "``") + "`"

    def literal(self, value: str) -> str:
        return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"

    def create_temp_table_sql(self, name: str, select_sql: str) -> str:
        del select_sql
        raise DialectError(
            "Databricks has no session-scoped temporary tables.",
            "Intermediate tables must be created as named scratch tables inside work_schema.",
            "Pass work_schema=... to connect() and use create_scratch_table().",
            name,
        )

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
        del unlogged, order_by
        ref = self.temp_table_ref(name, work_schema=work_schema)
        if ttl_epoch is not None:
            return (
                f"CREATE OR REPLACE TABLE {ref} USING DELTA "
                f"TBLPROPERTIES ('sqlopt.expires_at' = '{int(ttl_epoch)}') AS\n{select_sql}"
            )
        return f"CREATE OR REPLACE TABLE {ref} AS\n{select_sql}"

    def create_empty_scratch_table_sql(
        self,
        name: str,
        columns: Sequence[tuple[str, str]],
        *,
        work_schema: str | None = None,
        unlogged: bool = False,
    ) -> str:
        del unlogged
        ref = self.temp_table_ref(name, work_schema=work_schema)
        defs = ",\n  ".join(f"{self.quote(col)} {sql_type}" for col, sql_type in columns)
        return f"CREATE OR REPLACE TABLE {ref} (\n  {defs}\n)"

    def table_exists_sql(self, schema: str, table: str) -> str | None:
        del schema, table
        return None
