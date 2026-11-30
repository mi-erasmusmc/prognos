"""Connection adapters: execute, fetch as Arrow, upload, probe tables and manage scratch tables.

The adapter is prognos' own protocol over a driver (ADR 0005). Every statement is logged
at DEBUG and counted; a failing statement raises `DatabaseError` with the dialect,
the statement and the database's message. Transport (`DuckDBAdapter`, generic
`AdbcAdapter` and generic `DbApiAdapter`) is decoupled from SQL syntax
(`Dialect`).
"""

from __future__ import annotations

import logging
import math
import os
import re
import sys
import tempfile
import uuid
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, cast

from prognos._db.dialect import Dialect, DuckDBDialect, PostgresDialect, SqlType
from prognos._errors import DatabaseError, MissingDependencyError, message
from prognos._progress import progress_scope, safe_log_count
from prognos._sqlopt.config import resolve_config
from prognos._sqlopt.dialects import dialect_spec
from prognos._sqlopt.errors import SqlOptError
from prognos._sqlopt.executor import ScratchTarget
from prognos._sqlopt.profile import SessionProfile, probe_session_profile
from prognos._sqlopt.scratch import ScratchManager, pg_session_guardrails

if TYPE_CHECKING:
    import pyarrow as pa

    from prognos._database import DialectName

__all__ = [
    "ENV_DATABRICKS_STAGING_VOLUME",
    "Adapter",
    "AdbcAdapter",
    "DbApiAdapter",
    "DuckDBAdapter",
    "PostgresAdapter",
    "ScratchSpace",
    "detect_adbc_dialect",
    "detect_dbapi_dialect",
    "duckdb_relation_to_arrow",
    "import_adbc_manager",
    "import_databricks_driver",
    "import_duckdb",
    "import_postgresql_driver",
    "is_adbc_connection",
    "is_adbc_postgresql",
    "resolve_databricks_staging_volume",
    "validate_databricks_staging_volume",
]

logger = logging.getLogger("prognos")

ENV_DATABRICKS_STAGING_VOLUME = "PROGNOS_DATABRICKS_STAGING_VOLUME"
_DATABRICKS_SQL_MAX_ROWS = 65_000
_DATABRICKS_SQL_MAX_BYTES = 4_000_000
_DATABRICKS_VOLUME_MIN_ROWS = 10_000
_DATABRICKS_FETCH_ARROW_BATCH = 262_144
_UNSAFE_VOLUME_RE = re.compile(r"""[\x00-\x1f'"`;\n\r]""")


def validate_databricks_staging_volume(volume: str) -> str:
    """Validate and normalize a Databricks Unity Catalog Volume path."""
    cleaned = volume.strip().rstrip("/")
    parts = [p for p in cleaned.split("/") if p]
    if (
        not cleaned.startswith("/Volumes/")
        or len(parts) < 4
        or ".." in parts
        or _UNSAFE_VOLUME_RE.search(cleaned)
    ):
        raise DatabaseError(
            message(
                "Invalid Databricks staging_volume path.",
                "staging_volume must be a Unity Catalog Volume path such as "
                "'/Volumes/catalog/schema/volume' (optionally with a subdirectory) "
                "without quotes, semicolons, control characters, or '..' segments.",
                "Pass ?staging_volume=/Volumes/catalog/schema/volume or set "
                f"{ENV_DATABRICKS_STAGING_VOLUME}.",
                volume,
            )
        )
    return cleaned


def resolve_databricks_staging_volume(url_value: str | None = None) -> str | None:
    """Resolve Databricks Unity Catalog Volume staging path from URL or environment."""
    raw = (
        url_value
        if (url_value is not None and url_value.strip())
        else os.environ.get(ENV_DATABRICKS_STAGING_VOLUME)
    )
    if raw is None or not raw.strip():
        return None
    return validate_databricks_staging_volume(raw)


def import_duckdb() -> Any:  # noqa: ANN401
    """Import DuckDB, or raise MissingDependencyError."""
    try:
        import duckdb
    except ImportError as error:  # pragma: no cover - duckdb is a core dependency
        raise MissingDependencyError(
            message(
                "DuckDB is not installed.",
                "prognos reads DuckDB databases with the duckdb package.",
                "Install it with: pip install duckdb",
                "duckdb",
            )
        ) from error
    return duckdb


def import_adbc_manager() -> Any:  # noqa: ANN401
    """Import ``adbc_driver_manager.dbapi``, or raise MissingDependencyError."""
    try:
        import adbc_driver_manager.dbapi as dbapi
    except ImportError as error:
        raise MissingDependencyError(
            message(
                "The ADBC driver manager is not installed.",
                "Connecting by URL for ADBC Foundry drivers requires adbc-driver-manager.",
                'Install it with: pip install "prognos[adbc]" (and install the driver with '
                "dbc, e.g. dbc install mssql), or pass an open PEP 249 connection with dialect=...",
                "adbc_driver_manager",
            )
        ) from error
    return dbapi


def import_postgresql_driver() -> Any:  # noqa: ANN401
    """Import the ADBC PostgreSQL driver's DB-API module, or raise MissingDependencyError."""
    try:
        import adbc_driver_postgresql.dbapi as driver
    except ImportError as error:
        raise MissingDependencyError(
            message(
                "The PostgreSQL driver is not installed.",
                "prognos reads PostgreSQL through the ADBC driver adbc-driver-postgresql, "
                "an optional dependency.",
                'Install it with: pip install "prognos[postgresql]"',
                "adbc_driver_postgresql",
            )
        ) from error
    return driver


def import_databricks_driver() -> Any:  # noqa: ANN401
    """Import ``databricks.sql``, or raise MissingDependencyError."""
    try:
        import databricks.sql as driver
    except ImportError as error:
        raise MissingDependencyError(
            message(
                "The Databricks SQL connector is not installed.",
                "Opening a databricks:// URL uses databricks-sql-connector, an optional "
                "dependency.",
                'Install it with: pip install "prognos[databricks]", or pass an open '
                "ADBC/PEP 249 connection with dialect='databricks'",
                "databricks-sql-connector",
            )
        ) from error
    return driver


def is_adbc_connection(connection: object) -> bool:
    """Return whether ``connection`` is an open ADBC DB-API connection."""
    dbapi = sys.modules.get("adbc_driver_manager.dbapi")
    conn_type = getattr(dbapi, "Connection", None) if dbapi is not None else None
    return isinstance(conn_type, type) and isinstance(connection, conn_type)


def detect_adbc_dialect(connection: object) -> DialectName | None:
    """Identify the SQL dialect of an open ADBC DB-API connection, or ``None`` if unknown."""
    if not is_adbc_connection(connection):
        return None
    try:
        info = cast("Any", connection).adbc_get_info()
    except Exception:  # a closed or broken connection cannot be identified
        return None
    vendor = info.get("vendor_name") if isinstance(info, dict) else None
    if not isinstance(vendor, str):
        return None
    normalized = vendor.strip().lower()
    if normalized == "postgresql" or normalized.startswith("postgres"):
        return "postgresql"
    if normalized in ("microsoft sql server", "mssql", "sql server", "sqlserver") or (
        "sql server" in normalized
    ):
        return "sqlserver"
    if normalized.startswith(("databricks", "spark")):
        return "databricks"
    if normalized == "duckdb":
        return "duckdb"
    return None


def is_adbc_postgresql(connection: object) -> bool:
    """Return whether ``connection`` is an open ADBC DB-API connection to PostgreSQL."""
    return detect_adbc_dialect(connection) == "postgresql"


def detect_dbapi_dialect(connection: object) -> DialectName | None:
    """Identify the SQL dialect of an open PEP 249 connection from its class module."""
    module = str(getattr(type(connection), "__module__", "")).lower()
    if module.startswith(("duckdb", "_duckdb")):
        return "duckdb"
    if module.startswith(("psycopg", "psycopg2", "pg8000")):
        return "postgresql"
    if module.startswith(("databricks.", "databricks_")):
        return "databricks"
    if module.startswith(("pymssql", "mssql_python")):
        return "sqlserver"
    return None


def duckdb_relation_to_arrow(relation: Any) -> pa.Table:  # noqa: ANN401
    """Return a DuckDB relation as an Arrow table, on DuckDB 1.x and 2.x.

    DuckDB 2.x names the method ``to_arrow_table``; DuckDB 1.x calls it ``arrow`` (which
    in some 1.x releases returns a record batch reader instead of a table).
    """
    import pyarrow as pa

    to_table: Callable[[], Any] | None = getattr(relation, "to_arrow_table", None)
    if to_table is None:
        to_table = relation.arrow
    result = to_table()
    if isinstance(result, pa.RecordBatchReader):
        result = result.read_all()
    table: pa.Table = result
    return table


def _arrow_to_sql_type(arrow_type: pa.DataType) -> SqlType:
    """Map an Arrow field type to a portable `SqlType`."""
    import pyarrow.types as pat

    if pat.is_int8(arrow_type) or pat.is_int16(arrow_type) or pat.is_boolean(arrow_type):
        return "smallint"
    if pat.is_int32(arrow_type) or pat.is_uint8(arrow_type) or pat.is_uint16(arrow_type):
        return "int"
    if pat.is_integer(arrow_type):
        return "bigint"
    if pat.is_float32(arrow_type) or pat.is_float16(arrow_type):
        return "real"
    if pat.is_floating(arrow_type) or pat.is_decimal(arrow_type):
        return "double"
    if pat.is_date(arrow_type) or pat.is_timestamp(arrow_type):
        return "date"
    return "text"


def _sql_literal(dialect: Dialect, value: object) -> str:
    """Format one Python scalar as a SQL literal in ``dialect``."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float | Decimal):
        num = float(value)
        return repr(num) if math.isfinite(num) else "NULL"
    if isinstance(value, datetime):
        return dialect.cast(dialect.literal(value.date().isoformat()), "date")
    if isinstance(value, date):
        return dialect.cast(dialect.literal(value.isoformat()), "date")
    return dialect.literal(str(value))


def _sql_upload(
    adapter: Adapter,
    name: str,
    table: pa.Table,
    *,
    work_schema: str | None = None,
    chunk_size: int = 500,
    unlogged: bool = False,
    drop_existing: bool = True,
    run_after: bool = True,
) -> str:
    """Create a scratch table and insert rows via batched ``INSERT ... VALUES`` statements."""
    d = adapter.dialect
    columns = [(field.name, _arrow_to_sql_type(field.type)) for field in table.schema]
    if unlogged:
        spec = dialect_spec(d.name)
        ref = spec.scratch_table_ref(name, work_schema=work_schema, unlogged=True)
        drop_sql = spec.drop_scratch_table_sql(name, work_schema=work_schema, unlogged=True)
        sql_cols = [(col, d.sql_type_name(kind)) for col, kind in columns]
        create_sql = spec.create_empty_scratch_table_sql(
            name, sql_cols, work_schema=work_schema, unlogged=True
        )
    else:
        ref = d.temp_table_ref(name, work_schema=work_schema)
        drop_sql = d.drop_scratch_table(name, work_schema=work_schema)
        create_sql = d.create_empty_scratch_table(name, columns, work_schema=work_schema)
    if drop_existing:
        adapter.execute(drop_sql)
    adapter.execute(create_sql)
    if table.num_rows > 0:
        quoted_cols = ", ".join(d.quote(col) for col, _ in columns)
        col_values = [table.column(i).to_pylist() for i in range(len(columns))]
        n_chunks = (table.num_rows + chunk_size - 1) // chunk_size
        with progress_scope(f"Uploading {safe_log_count(table.num_rows)} rows") as prog:
            for chunk_i, start in enumerate(range(0, table.num_rows, chunk_size), start=1):
                end = min(start + chunk_size, table.num_rows)
                if n_chunks > 1:
                    prog.update(
                        f"Uploading rows [{chunk_i}/{n_chunks}] ({end:,}/{table.num_rows:,})"
                    )
                row_sqls = [
                    "("
                    + ", ".join(
                        _sql_literal(d, col_values[col_i][row_i]) for col_i in range(len(columns))
                    )
                    + ")"
                    for row_i in range(start, end)
                ]
                sql = f"INSERT INTO {ref} ({quoted_cols}) VALUES\n" + ",\n".join(row_sqls)
                summary = (
                    f"INSERT INTO {ref} ({quoted_cols}) VALUES /* {len(row_sqls)} rows omitted */"
                )
                adapter.execute(sql, log_sql=summary)
        if run_after:
            after = d.after_create_scratch(name, work_schema=work_schema)
            if after is not None:
                adapter.execute(after)
    return ref


def _databricks_sql_literal(dialect: Dialect, value: object) -> str:
    """Format one Python scalar as a compact Databricks SQL literal.

    Uses ``DATE 'YYYY-MM-DD'`` instead of ``CAST('YYYY-MM-DD' AS DATE)`` so large inline
    ``VALUES`` clauses emit pure literal AST nodes with ~20% fewer bytes per date row.
    """
    if isinstance(value, datetime):
        return f"DATE '{value.date().isoformat()}'"
    if isinstance(value, date):
        return f"DATE '{value.isoformat()}'"
    return _sql_literal(dialect, value)


def _databricks_sql_upload(
    adapter: Adapter,
    name: str,
    table: pa.Table,
    *,
    work_schema: str | None = None,
    max_rows: int = _DATABRICKS_SQL_MAX_ROWS,
    max_bytes: int = _DATABRICKS_SQL_MAX_BYTES,
) -> str:
    """Upload an Arrow table to Databricks Delta via atomic CTAS ``VALUES`` + large chunks.

    A single ``CREATE OR REPLACE TABLE ... AS SELECT CAST(...) FROM VALUES (...) AS _t(...)``
    replaces ``DROP`` + ``CREATE`` + sequential Delta ``INSERT`` commits with one commit
    for tables up to ``max_rows`` (default 65,000 rows) and ``max_bytes`` (~4 MB SQL).
    """
    d = adapter.dialect
    columns = [(field.name, _arrow_to_sql_type(field.type)) for field in table.schema]
    ref = d.temp_table_ref(name, work_schema=work_schema)
    if table.num_rows == 0:
        defs = ",\n  ".join(f"{d.quote(col)} {d.sql_type_name(kind)}" for col, kind in columns)
        adapter.execute(f"CREATE OR REPLACE TABLE {ref} (\n  {defs}\n)")
        return ref

    quoted_cols = ", ".join(d.quote(col) for col, _ in columns)
    cast_select = ", ".join(
        f"CAST(_t.{d.quote(col)} AS {d.sql_type_name(kind)}) AS {d.quote(col)}"
        for col, kind in columns
    )
    col_values = [table.column(i).to_pylist() for i in range(len(columns))]
    n_cols = len(columns)
    row_i = 0
    chunk_idx = 0
    est_chunks = max(1, (table.num_rows + max_rows - 1) // max_rows)
    with progress_scope(f"Uploading {safe_log_count(table.num_rows)} rows to Databricks") as prog:
        while row_i < table.num_rows:
            row_sqls: list[str] = []
            chunk_bytes = 0
            while row_i < table.num_rows and len(row_sqls) < max_rows:
                row_sql = (
                    "("
                    + ", ".join(
                        _databricks_sql_literal(d, col_values[col_i][row_i])
                        for col_i in range(n_cols)
                    )
                    + ")"
                )
                if row_sqls and chunk_bytes + len(row_sql) + 2 > max_bytes:
                    break
                row_sqls.append(row_sql)
                chunk_bytes += len(row_sql) + 2
                row_i += 1
            if est_chunks > 1 or chunk_idx > 0:
                prog.update(
                    f"Uploading rows [{chunk_idx + 1}/{max(est_chunks, chunk_idx + 1)}] "
                    f"({row_i:,}/{table.num_rows:,})"
                )
            values_body = ",\n".join(row_sqls)
            if chunk_idx == 0:
                sql = (
                    f"CREATE OR REPLACE TABLE {ref} AS\n"
                    f"SELECT {cast_select}\n"
                    f"FROM VALUES\n{values_body}\n"
                    f"AS _t({quoted_cols})"
                )
                summary = (
                    f"CREATE OR REPLACE TABLE {ref} AS\n"
                    f"SELECT {cast_select}\n"
                    f"FROM VALUES /* {len(row_sqls)} rows omitted */\n"
                    f"AS _t({quoted_cols})"
                )
                adapter.execute(sql, log_sql=summary)
            else:
                sql = f"INSERT INTO {ref} ({quoted_cols}) VALUES\n{values_body}"
                summary = (
                    f"INSERT INTO {ref} ({quoted_cols}) VALUES /* {len(row_sqls)} rows omitted */"
                )
                adapter.execute(sql, log_sql=summary)
            chunk_idx += 1
    return ref


def _databricks_volume_upload(
    adapter: Adapter,
    name: str,
    table: pa.Table,
    *,
    staging_volume: str,
    work_schema: str | None = None,
) -> str | None:
    """Stage ``table`` as Parquet into a Unity Catalog Volume and load via ``read_files``.

    Returns the table SQL ref on success, or ``None`` (after best-effort cleanup) when the
    session cannot stage files so the caller can fall back to `_databricks_sql_upload`.
    """
    import pyarrow.parquet as pq

    d = adapter.dialect
    columns = [(field.name, _arrow_to_sql_type(field.type)) for field in table.schema]
    ref = d.temp_table_ref(name, work_schema=work_schema)
    cast_select = ", ".join(
        f"CAST({d.quote(col)} AS {d.sql_type_name(kind)}) AS {d.quote(col)}"
        for col, kind in columns
    )
    file_name = f"prognos_{uuid.uuid4().hex}.parquet"
    remote_path = f"{staging_volume.rstrip('/')}/{file_name}"
    tmp_path = Path(tempfile.gettempdir()) / file_name
    local_posix = tmp_path.as_posix()
    put_succeeded = False
    try:
        with progress_scope(f"Staging {safe_log_count(table.num_rows)} rows to Databricks Volume"):
            pq.write_table(table, tmp_path, compression="snappy")
            adapter.execute(f"PUT {d.literal(local_posix)} INTO {d.literal(remote_path)} OVERWRITE")
            put_succeeded = True
            adapter.execute(
                f"CREATE OR REPLACE TABLE {ref} AS\n"
                f"SELECT {cast_select}\n"
                f"FROM read_files({d.literal(remote_path)}, format => 'parquet')"
            )
        return ref
    except DatabaseError as error:
        logger.warning(
            "Databricks UC Volume staging to %s failed (%s); "
            "falling back to batched SQL VALUES upload.",
            staging_volume,
            error,
        )
        return None
    finally:
        tmp_path.unlink(missing_ok=True)
        if put_succeeded:
            try:
                adapter.execute(f"REMOVE {d.literal(remote_path)}")
            except Exception as cleanup_error:
                logger.debug(
                    "Ignoring Databricks staged Parquet cleanup error for %s: %s",
                    remote_path,
                    cleanup_error,
                )


def _databricks_upload(
    adapter: Adapter,
    name: str,
    table: pa.Table,
    *,
    work_schema: str | None = None,
    staging_volume: str | None = None,
) -> str:
    """Upload an Arrow table to Databricks using UC Volume Parquet staging or fast CTAS VALUES."""
    if staging_volume is not None and table.num_rows > _DATABRICKS_VOLUME_MIN_ROWS:
        staged_ref = _databricks_volume_upload(
            adapter, name, table, staging_volume=staging_volume, work_schema=work_schema
        )
        if staged_ref is not None:
            return staged_ref
    return _databricks_sql_upload(adapter, name, table, work_schema=work_schema)


def _column_array(values: list[Any]) -> pa.Array[Any]:
    """Convert a Python column list from PEP 249 rows into an Arrow array."""
    import pyarrow as pa

    normalized = [float(v) if isinstance(v, Decimal) else v for v in values]
    try:
        return pa.array(normalized)
    except (pa.ArrowInvalid, pa.ArrowTypeError):
        try:
            floats = [
                float(v) if isinstance(v, int | float) and not isinstance(v, bool) else v
                for v in normalized
            ]
            return pa.array(floats)
        except (pa.ArrowInvalid, pa.ArrowTypeError):
            return pa.array([None if v is None else str(v) for v in normalized], type=pa.string())


def _rows_to_table(names: Sequence[str], rows: Sequence[Sequence[Any]]) -> pa.Table:
    """Convert PEP 249 rows and column names into an Arrow table."""
    import pyarrow as pa

    if not rows:
        return pa.table([pa.nulls(0) for _ in names], names=list(names))
    columns = [_column_array([row[i] for row in rows]) for i in range(len(names))]
    return pa.table(columns, names=list(names))


class Adapter:
    """What prognos needs from a database connection."""

    dialect: Dialect
    work_schema: str | None

    def __init__(self, *, work_schema: str | None = None) -> None:
        self.work_schema = work_schema
        self.statements: list[str] = []

    def auto_analyzed_create(self, sql: str) -> bool:
        """Whether ``execute(sql)`` already ran maintenance statistics on the created table."""
        return False

    def execute(self, sql: str, *, log_sql: str | None = None) -> None:
        """Run a statement that returns no rows."""
        raise NotImplementedError

    def fetch_arrow(self, sql: str) -> pa.Table:
        """Run a query and return its result as an Arrow table."""
        raise NotImplementedError

    def fetch_batches(self, sql: str, *, batch_size: int = 65_536) -> Iterator[pa.RecordBatch]:
        """Run a query and stream its result as Arrow record batches."""
        yield from self.fetch_arrow(sql).to_batches(max_chunksize=batch_size)

    def table_exists(self, schema: str, table: str) -> bool:
        """Return whether ``schema.table`` exists without relying on failing SQL when possible."""
        probe = self.dialect.table_exists_sql(schema, table)
        if probe is not None:
            try:
                return self.fetch_arrow(probe).num_rows > 0
            except DatabaseError:
                pass
        qualified = self.dialect.qualify(schema, table)
        try:
            self.fetch_arrow(f"SELECT 1 AS ok FROM {qualified} WHERE 1 = 0")
        except DatabaseError:
            return False
        return True

    def upload_scratch(self, name: str, table: pa.Table, *, work_schema: str | None = None) -> str:
        """Store a small Arrow table as a scratch table and return its SQL reference."""
        raise NotImplementedError

    def can_fast_upload(self, n_rows: int) -> bool:
        """Return whether uploading ``n_rows`` rows to a scratch table is fast on this adapter."""
        return n_rows <= 10_000

    def ingest_into_target(self, target: ScratchTarget, payload: object) -> bool:
        """Bulk-load ``payload`` directly into a resolved `ScratchTarget` if supported."""
        del target, payload
        return False

    def upload(self, name: str, table: pa.Table) -> None:
        """Store a small Arrow table as a temporary table called ``name``."""
        self.upload_scratch(name, table, work_schema=self.work_schema)

    def close(self) -> None:
        """Close the connection."""
        raise NotImplementedError

    def _log(self, sql: str) -> None:
        self.statements.append(sql)
        logger.debug("SQL (%s):\n%s", self.dialect.name, sql)

    def _error(self, sql: str, error: Exception) -> DatabaseError:
        shown = sql if len(sql) <= 2_000 else f"{sql[:2_000]}\n... [truncated]"
        return DatabaseError(
            message(
                f"The {self.dialect.name} database rejected a statement.",
                f"The database said: {error}",
                "Check that the schemas and tables named in connect() exist and that the "
                "CDM follows OMOP CDM 5.3 or 5.4.",
                shown,
            )
        )


def _sqlopt_error(error: SqlOptError) -> DatabaseError:
    return DatabaseError(message(error.what, error.why, error.fix, error.got))


class AdapterExecutor:
    """Bridge an `Adapter` to `prognos._sqlopt` executor protocols."""

    def __init__(self, adapter: Adapter) -> None:
        self._adapter = adapter

    @property
    def dialect(self) -> str:
        """Canonical SQL dialect name."""
        return self._adapter.dialect.name

    def execute(self, sql: str) -> None:
        """Execute a SQL statement with no result set."""
        self._adapter.execute(sql)

    def execute_redacted(self, sql: str, log_sql: str) -> None:
        """Execute ``sql`` while logging and reporting ``log_sql`` instead of row literals."""
        self._adapter.execute(sql, log_sql=log_sql)

    def fetch_rows(self, sql: str) -> Sequence[tuple[object, ...]]:
        """Execute a metadata query and return tuple rows."""
        table = self._adapter.fetch_arrow(sql)
        if table.num_rows == 0 or table.num_columns == 0:
            return ()
        cols = [table.column(i).to_pylist() for i in range(table.num_columns)]
        return [tuple(col[row_i] for col in cols) for row_i in range(table.num_rows)]

    def auto_analyzed_create(self, sql: str) -> bool:
        """Return whether ``execute(sql)`` already analyzed the created table."""
        return self._adapter.auto_analyzed_create(sql)

    def ingest_into_target(self, target: ScratchTarget, payload: object) -> bool:
        """Forward bulk ingestion into a resolved target to the underlying adapter."""
        return self._adapter.ingest_into_target(target, payload)


class ScratchSpace:
    """Manages session temporary tables or work-schema scratch tables for one extraction.

    When ``optimize=False`` (or ``PROGNOS_SQLOPT=off``), logical names map directly to
    native session temporary tables or prefixed ``work_schema`` tables. When
    ``optimize=True``, delegates storage layout (including PostgreSQL ``UNLOGGED`` tables
    with advisory-lock orphan cleanup, indexes, and ``VACUUM ANALYZE``) and conservative
    session guardrails to `ScratchManager`.
    """

    def __init__(
        self,
        adapter: Adapter,
        *,
        work_schema: str | None = None,
        optimize: bool = False,
        owns_connection: bool = True,
        profile: SessionProfile | None = None,
    ) -> None:
        self._adapter = adapter
        self._dialect = adapter.dialect
        ws = work_schema if work_schema is not None else adapter.work_schema
        if not self._dialect.has_temporary_tables and ws is None:
            raise DatabaseError(
                message(
                    f"The {self._dialect.name} dialect requires a work_schema.",
                    "This platform has no session-scoped temporary tables, so extraction "
                    "creates scratch tables in a writable schema and drops them afterwards.",
                    "Pass work_schema=... to connect().",
                    self._dialect.name,
                )
            )
        self._work_schema = ws
        self._prefix = "" if self._dialect.has_temporary_tables else f"p{uuid.uuid4().hex[:8]}_"
        self._created: list[str] = []
        self._config = resolve_config(optimize=optimize)
        self._executor: AdapterExecutor | None = None
        self._profile: SessionProfile | None = profile
        self._manager: ScratchManager | None = None
        self._guardrail_cm: Any = None
        if self._config.enabled:
            self._executor = AdapterExecutor(adapter)
            if self._profile is None:
                self._profile = probe_session_profile(
                    self._executor,
                    work_schema=ws,
                    owns_connection=owns_connection,
                    config=self._config,
                )
            try:
                self._manager = ScratchManager(
                    self._executor,
                    self._profile,
                    config=self._config,
                    bulk_loader=self._executor,
                )
            except SqlOptError as error:
                raise _sqlopt_error(error) from error

    @property
    def session_profile(self) -> SessionProfile | None:
        """Resolved sqlopt session profile, or ``None`` when optimization is disabled."""
        return self._profile

    def physical(self, logical: str) -> str:
        """Return the physical table name for a logical scratch table name."""
        if self._manager is not None:
            return self._manager.allocate(logical).physical_name
        return f"{self._prefix}{logical}"

    def ref(self, logical: str) -> str:
        """Return the SQL table reference for a logical scratch table name."""
        if self._manager is not None:
            return self._manager.ref(logical)
        return self._dialect.temp_table_ref(self.physical(logical), work_schema=self._work_schema)

    def create(
        self,
        logical: str,
        select_sql: str,
        *,
        indexes: Sequence[tuple[str, ...]] = (),
        primary_key: Sequence[str] = (),
        order_by: Sequence[str] | None = None,
    ) -> str:
        """Create or replace a scratch table from ``select_sql`` and return its SQL ref."""
        if self._manager is not None:
            try:
                ref = self._manager.create(
                    logical,
                    select_sql,
                    indexes=indexes,
                    primary_key=primary_key,
                    order_by=order_by,
                )
            except SqlOptError as error:
                raise _sqlopt_error(error) from error
            if logical not in self._created:
                self._created.append(logical)
            return ref

        del indexes, primary_key, order_by
        phys = self.physical(logical)
        self._adapter.execute(self._dialect.drop_scratch_table(phys, work_schema=self._work_schema))
        create_sql = self._dialect.create_scratch_table(
            phys, select_sql, work_schema=self._work_schema
        )
        self._adapter.execute(create_sql)
        after = self._dialect.after_create_scratch(phys, work_schema=self._work_schema)
        if after is not None and not self._adapter.auto_analyzed_create(create_sql):
            self._adapter.execute(after)
        if logical not in self._created:
            self._created.append(logical)
        return self.ref(logical)

    def upload(
        self,
        logical: str,
        table: pa.Table,
        *,
        indexes: Sequence[tuple[str, ...]] = (),
        primary_key: Sequence[str] = (),
    ) -> str:
        """Upload an Arrow table into a scratch table and return its SQL reference."""
        if self._manager is not None:
            if type(self._adapter).ingest_into_target is Adapter.ingest_into_target:
                cols_fb = tuple(
                    (field.name, self._dialect.sql_type_name(_arrow_to_sql_type(field.type)))
                    for field in table.schema
                )
                py_cols = [table.column(i).to_pylist() for i in range(table.num_columns)]
                rows_fb: list[tuple[object, ...]] = [
                    tuple(col[row_i] for col in py_cols) for row_i in range(table.num_rows)
                ]
            else:
                cols_fb = ()
                rows_fb = []
            try:
                ref = self._manager.upload_bulk(
                    logical,
                    table,
                    columns_for_fallback=cols_fb,
                    rows_for_fallback=rows_fb,
                    indexes=indexes,
                    primary_key=primary_key,
                )
            except SqlOptError as error:
                raise _sqlopt_error(error) from error
            if logical not in self._created:
                self._created.append(logical)
            return ref

        del indexes, primary_key
        phys = self.physical(logical)
        ref = self._adapter.upload_scratch(phys, table, work_schema=self._work_schema)
        if logical not in self._created:
            self._created.append(logical)
        return ref

    def drop(self, logical: str) -> None:
        """Drop a scratch table if present and stop tracking it."""
        if self._manager is not None:
            try:
                self._manager.drop(logical)
            except SqlOptError as error:
                raise _sqlopt_error(error) from error
            finally:
                if logical in self._created:
                    self._created.remove(logical)
            return

        phys = self.physical(logical)
        try:
            self._adapter.execute(
                self._dialect.drop_scratch_table(phys, work_schema=self._work_schema)
            )
        finally:
            if logical in self._created:
                self._created.remove(logical)

    def __enter__(self) -> ScratchSpace:
        if self._manager is not None and self._executor is not None and self._profile is not None:
            try:
                self._manager.__enter__()
            except SqlOptError as error:
                raise _sqlopt_error(error) from error
            cm = pg_session_guardrails(self._executor, self._profile, self._config)
            try:
                cm.__enter__()
            except BaseException:
                self._manager.__exit__(None, None, None)
                raise
            self._guardrail_cm = cm
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._manager is not None:
            try:
                self._manager.__exit__(exc_type, exc, traceback)
            finally:
                self._created.clear()
                if self._guardrail_cm is not None:
                    cm = self._guardrail_cm
                    self._guardrail_cm = None
                    cm.__exit__(exc_type, exc, traceback)
            return

        for logical in reversed(list(self._created)):
            try:
                self.drop(logical)
            except Exception as cleanup_error:
                if exc is not None:
                    logger.debug("Ignoring scratch cleanup error: %s", cleanup_error)
                else:
                    raise


class DuckDBAdapter(Adapter):
    """A DuckDB connection, opened by prognos or passed in by the user."""

    def __init__(self, connection: Any, *, work_schema: str | None = None) -> None:  # noqa: ANN401
        super().__init__(work_schema=work_schema)
        self.dialect = DuckDBDialect()
        self._connection = connection
        self._duckdb = import_duckdb()

    def execute(self, sql: str, *, log_sql: str | None = None) -> None:
        shown = sql if log_sql is None else log_sql
        self._log(shown)
        try:
            self._connection.execute(sql)
        except self._duckdb.Error as error:
            raise self._error(shown, error) from error

    def fetch_arrow(self, sql: str) -> pa.Table:
        self._log(sql)
        try:
            relation = self._connection.sql(sql)
            if relation is None:
                raise self._error(sql, ValueError("the statement returned no result"))
            return duckdb_relation_to_arrow(relation)
        except self._duckdb.Error as error:
            raise self._error(sql, error) from error

    def fetch_batches(self, sql: str, *, batch_size: int = 65_536) -> Iterator[pa.RecordBatch]:
        import pyarrow as pa

        self._log(sql)
        try:
            relation = self._connection.sql(sql)
            if relation is None:
                raise self._error(sql, ValueError("the statement returned no result"))
            to_reader: Callable[[int], Any] | None = getattr(relation, "to_arrow_reader", None)
            reader = to_reader(batch_size) if to_reader is not None else relation.arrow()
            if isinstance(reader, pa.RecordBatchReader):
                yield from reader
            else:
                yield from duckdb_relation_to_arrow(relation).to_batches(max_chunksize=batch_size)
        except self._duckdb.Error as error:
            raise self._error(sql, error) from error

    def upload_scratch(self, name: str, table: pa.Table, *, work_schema: str | None = None) -> str:
        view = f"__prognos_upload_{name}"
        sql = self.dialect.create_temp_table(name, f"SELECT * FROM {self.dialect.quote(view)}")
        registered = False
        try:
            self._connection.register(view, table)
            registered = True
            self.execute(sql)
        except self._duckdb.Error as error:
            raise self._error(sql, error) from error
        finally:
            if registered:
                try:
                    self._connection.unregister(view)
                except self._duckdb.Error:
                    pass
        return self.dialect.temp_table_ref(name)

    def can_fast_upload(self, n_rows: int) -> bool:
        del n_rows
        return True

    def ingest_into_target(self, target: ScratchTarget, payload: object) -> bool:
        """Load an Arrow table directly into DuckDB via a registered temporary view."""
        import pyarrow as pa

        if not isinstance(payload, pa.Table):
            return False
        view = f"__prognos_upload_{target.physical_name}"
        spec = dialect_spec(self.dialect.name)
        sql = spec.create_temp_table_sql(
            target.physical_name, f"SELECT * FROM {self.dialect.quote(view)}"
        )
        registered = False
        try:
            self._connection.register(view, payload)
            registered = True
            self.execute(sql)
        except self._duckdb.Error as error:
            raise self._error(sql, error) from error
        finally:
            if registered:
                try:
                    self._connection.unregister(view)
                except self._duckdb.Error:
                    pass
        return True

    def close(self) -> None:
        self._connection.close()


_PROBE = "prognos_autocommit_probe"
_CREATES_TEMPORARY_TABLE = re.compile(r'CREATE TEMPORARY TABLE ("(?:[^"]|"")+")\s+AS\b')


class AdbcAdapter(Adapter):
    """Generic adapter for any ADBC DB-API connection and SQL `Dialect`."""

    def __init__(
        self,
        connection: Any,  # noqa: ANN401
        dialect: Dialect,
        *,
        work_schema: str | None = None,
    ) -> None:
        super().__init__(work_schema=work_schema)
        self.dialect = dialect
        self._connection = connection
        import adbc_driver_manager

        self._driver_error: type[Exception] = adbc_driver_manager.Error
        if dialect.name == "postgresql" and self._in_transaction():
            raise DatabaseError(
                message(
                    "The PostgreSQL connection is not in autocommit mode.",
                    "prognos runs queries that may fail (for example counting an optional "
                    "CDM table), and in an open transaction the first failure would abort "
                    "every statement after it.",
                    "Open the connection with "
                    "adbc_driver_postgresql.dbapi.connect(url, autocommit=True), or pass "
                    "the URL to connect().",
                    "autocommit=False",
                )
            )

    def _in_transaction(self) -> bool:
        """Return whether the PostgreSQL connection has a transaction open (autocommit is off)."""
        cursor: Any = None
        try:
            cursor = self._connection.cursor()
            cursor.execute(f"SAVEPOINT {_PROBE}")
        except self._driver_error:
            return False
        else:
            cursor.execute(f"RELEASE SAVEPOINT {_PROBE}")
            return True
        finally:
            if cursor is not None:
                cursor.close()

    def auto_analyzed_create(self, sql: str) -> bool:
        return self.dialect.name == "postgresql" and _CREATES_TEMPORARY_TABLE.match(sql) is not None

    @contextmanager
    def _statement(self, sql: str, *, log_sql: str | None = None) -> Generator[Any, None, None]:
        """Log ``sql`` and yield a cursor; turn a driver error into DatabaseError."""
        shown = sql if log_sql is None else log_sql
        self._log(shown)
        cursor: Any = None
        try:
            cursor = self._connection.cursor()
            yield cursor
        except self._driver_error as error:
            raise self._error(shown, error) from error
        finally:
            if cursor is not None:
                cursor.close()

    def execute(self, sql: str, *, log_sql: str | None = None) -> None:
        with self._statement(sql, log_sql=log_sql) as cursor:
            cursor.execute(sql)
        if self.dialect.name == "postgresql":
            created = _CREATES_TEMPORARY_TABLE.match(sql)
            if created is not None:
                self.execute(f"ANALYZE {created.group(1)}")

    def fetch_arrow(self, sql: str) -> pa.Table:
        with self._statement(sql) as cursor:
            cursor.execute(sql)
            table: pa.Table = cursor.fetch_arrow_table()
        return table

    def fetch_batches(self, sql: str, *, batch_size: int = 65_536) -> Iterator[pa.RecordBatch]:
        with self._statement(sql) as cursor:
            cursor.execute(sql)
            fetch_reader = getattr(cursor, "fetch_record_batch", None)
            if fetch_reader is not None:
                yield from fetch_reader()
            else:
                table: pa.Table = cursor.fetch_arrow_table()
                yield from table.to_batches(max_chunksize=batch_size)

    def upload_scratch(self, name: str, table: pa.Table, *, work_schema: str | None = None) -> str:
        ws = work_schema if work_schema is not None else self.work_schema
        if self.dialect.has_temporary_tables and self.dialect.name == "postgresql":
            self.execute(self.dialect.drop_table(name))
            ref = self.dialect.temp_table_ref(name)
            description = (
                f"CREATE TEMPORARY TABLE {ref} "
                f"-- ADBC bulk ingestion of {table.num_rows} rows, columns {table.schema.names}"
            )
            with self._statement(description) as cursor:
                cursor.adbc_ingest(name, table, mode="create", temporary=True)
            self.execute(f"ANALYZE {ref}")
            return ref

        ref = self.dialect.temp_table_ref(name, work_schema=ws)
        self.execute(self.dialect.drop_scratch_table(name, work_schema=ws))
        kwargs: dict[str, Any] = {"mode": "create"}
        ingest_name = name
        if self.dialect.has_temporary_tables:
            if self.dialect.name == "sqlserver" and not name.startswith("#"):
                ingest_name = f"#{name}"
            kwargs["temporary"] = True
        else:
            assert ws is not None
            catalog, schema_name = self.dialect.split_schema(ws)
            if catalog is not None:
                kwargs["catalog_name"] = catalog
            kwargs["db_schema_name"] = schema_name
        description = (
            f"CREATE {'TEMPORARY ' if self.dialect.has_temporary_tables else ''}TABLE {ref} "
            f"-- ADBC bulk ingestion of {table.num_rows} rows, columns {table.schema.names}"
        )
        try:
            self._log(description)
            cursor = self._connection.cursor()
            try:
                cursor.adbc_ingest(ingest_name, table, **kwargs)
            finally:
                cursor.close()
        except (AttributeError, NotImplementedError, TypeError, self._driver_error):
            if self.dialect.name == "databricks":
                return _databricks_sql_upload(self, name, table, work_schema=ws)
            return _sql_upload(self, name, table, work_schema=ws)
        after = self.dialect.after_create_scratch(name, work_schema=ws)
        if after is not None:
            self.execute(after)
        return ref

    def can_fast_upload(self, n_rows: int) -> bool:
        del n_rows
        return True

    def ingest_into_target(self, target: ScratchTarget, payload: object) -> bool:
        """Load an Arrow table directly into PostgreSQL UNLOGGED or scratch storage."""
        import pyarrow as pa

        if not isinstance(payload, pa.Table):
            return False
        if target.kind == "unlogged":
            if target.schema is None:
                return False
            spec = dialect_spec(self.dialect.name)
            columns = [
                (field.name, self.dialect.sql_type_name(_arrow_to_sql_type(field.type)))
                for field in payload.schema
            ]
            self.execute(
                spec.create_empty_scratch_table_sql(
                    target.physical_name,
                    columns,
                    work_schema=target.schema,
                    unlogged=True,
                )
            )
            if payload.num_rows == 0:
                return True
            kwargs: dict[str, Any] = {"mode": "append"}
            catalog, schema_name = self.dialect.split_schema(target.schema)
            if catalog is not None:
                kwargs["catalog_name"] = catalog
            kwargs["db_schema_name"] = schema_name
            description = (
                f"INSERT INTO {target.quoted_ref} "
                f"-- ADBC bulk append of {payload.num_rows} rows, "
                f"columns {payload.schema.names}"
            )
            try:
                self._log(description)
                cursor = self._connection.cursor()
                try:
                    cursor.adbc_ingest(target.physical_name, payload, **kwargs)
                finally:
                    cursor.close()
            except (AttributeError, NotImplementedError, TypeError, self._driver_error):
                self.execute(
                    spec.drop_scratch_table_sql(
                        target.physical_name, work_schema=target.schema, unlogged=True
                    )
                )
                _sql_upload(
                    self,
                    target.physical_name,
                    payload,
                    work_schema=target.schema,
                    unlogged=True,
                    drop_existing=False,
                    run_after=False,
                )
            return True

        kwargs = {"mode": "create"}
        ingest_name = target.physical_name
        if self.dialect.has_temporary_tables:
            if self.dialect.name == "sqlserver" and not target.physical_name.startswith("#"):
                ingest_name = f"#{target.physical_name}"
            kwargs["temporary"] = True
        else:
            if target.schema is None:
                return False
            catalog, schema_name = self.dialect.split_schema(target.schema)
            if catalog is not None:
                kwargs["catalog_name"] = catalog
            kwargs["db_schema_name"] = schema_name
        description = (
            f"CREATE {'TEMPORARY ' if self.dialect.has_temporary_tables else ''}TABLE "
            f"{target.quoted_ref} "
            f"-- ADBC bulk ingestion of {payload.num_rows} rows, "
            f"columns {payload.schema.names}"
        )
        try:
            self._log(description)
            cursor = self._connection.cursor()
            try:
                cursor.adbc_ingest(ingest_name, payload, **kwargs)
            finally:
                cursor.close()
        except (AttributeError, NotImplementedError, TypeError, self._driver_error):
            if self.dialect.name == "databricks":
                _databricks_sql_upload(
                    self, target.physical_name, payload, work_schema=target.schema
                )
            else:
                _sql_upload(
                    self,
                    target.physical_name,
                    payload,
                    work_schema=target.schema,
                    unlogged=False,
                    drop_existing=False,
                    run_after=False,
                )
        return True

    def close(self) -> None:
        self._connection.close()


class PostgresAdapter(AdbcAdapter):
    """A PostgreSQL connection through ADBC (``adbc-driver-postgresql``), in autocommit mode."""

    def __init__(self, connection: Any, *, work_schema: str | None = None) -> None:  # noqa: ANN401
        super().__init__(connection, PostgresDialect(), work_schema=work_schema)


class DbApiAdapter(Adapter):
    """Generic PEP 249 adapter, using native Arrow cursor methods when available."""

    def __init__(
        self,
        connection: Any,  # noqa: ANN401
        dialect: Dialect,
        *,
        work_schema: str | None = None,
        staging_volume: str | None = None,
    ) -> None:
        super().__init__(work_schema=work_schema)
        self.dialect = dialect
        self._connection = connection
        self._staging_volume = staging_volume

    @contextmanager
    def _statement(self, sql: str, *, log_sql: str | None = None) -> Generator[Any, None, None]:
        shown = sql if log_sql is None else log_sql
        self._log(shown)
        cursor: Any = None
        try:
            cursor = self._connection.cursor()
            yield cursor
        except DatabaseError:
            raise
        except Exception as error:
            raise self._error(shown, error) from error
        finally:
            if cursor is not None:
                cursor.close()

    def execute(self, sql: str, *, log_sql: str | None = None) -> None:
        with self._statement(sql, log_sql=log_sql) as cursor:
            cursor.execute(sql)

    def fetch_arrow(self, sql: str) -> pa.Table:
        import pyarrow as pa

        with self._statement(sql) as cursor:
            cursor.execute(sql)
            if hasattr(cursor, "fetch_arrow_table"):
                out = cursor.fetch_arrow_table()
                return (
                    out.read_all()
                    if isinstance(out, pa.RecordBatchReader)
                    else cast("pa.Table", out)
                )
            if hasattr(cursor, "fetchall_arrow"):
                return cast("pa.Table", cursor.fetchall_arrow())
            if hasattr(cursor, "fetchmany_arrow"):
                tables: list[pa.Table] = []
                while True:
                    part = cursor.fetchmany_arrow(_DATABRICKS_FETCH_ARROW_BATCH)
                    if part is None:
                        break
                    part_table = cast("pa.Table", part)
                    if part_table.num_rows == 0:
                        if not tables:
                            return part_table
                        break
                    tables.append(part_table)
                if not tables:
                    return pa.table({})
                return (
                    tables[0]
                    if len(tables) == 1
                    else pa.concat_tables(tables, promote_options="permissive")
                )
            description = cursor.description
            if description is None:
                return pa.table({})
            names = [str(col[0]) for col in description]
            tables = []
            while True:
                rows = cursor.fetchmany(65_536)
                if not rows:
                    break
                tables.append(_rows_to_table(names, rows))
            if not tables:
                return _rows_to_table(names, ())
            return (
                tables[0]
                if len(tables) == 1
                else pa.concat_tables(tables, promote_options="permissive")
            )

    def fetch_batches(self, sql: str, *, batch_size: int = 65_536) -> Iterator[pa.RecordBatch]:
        import pyarrow as pa

        with self._statement(sql) as cursor:
            cursor.execute(sql)
            if hasattr(cursor, "fetch_record_batch"):
                yield from cursor.fetch_record_batch()
                return
            if hasattr(cursor, "fetchmany_arrow"):
                while True:
                    part = cursor.fetchmany_arrow(batch_size)
                    if part is None:
                        break
                    part_table = cast("pa.Table", part)
                    if part_table.num_rows == 0:
                        break
                    yield from part_table.to_batches()
                return
            if hasattr(cursor, "fetch_arrow_table"):
                out = cursor.fetch_arrow_table()
                table = (
                    out.read_all()
                    if isinstance(out, pa.RecordBatchReader)
                    else cast("pa.Table", out)
                )
                yield from table.to_batches(max_chunksize=batch_size)
                return
            if hasattr(cursor, "fetchall_arrow"):
                yield from cast("pa.Table", cursor.fetchall_arrow()).to_batches(
                    max_chunksize=batch_size
                )
                return
            description = cursor.description
            if description is None:
                return
            names = [str(col[0]) for col in description]
            while True:
                rows = cursor.fetchmany(batch_size)
                if not rows:
                    break
                yield from _rows_to_table(names, rows).to_batches()

    def can_fast_upload(self, n_rows: int) -> bool:
        if self.dialect.name == "databricks":
            return self._staging_volume is not None or n_rows <= 250_000
        return n_rows <= 10_000

    def upload_scratch(self, name: str, table: pa.Table, *, work_schema: str | None = None) -> str:
        ws = work_schema if work_schema is not None else self.work_schema
        if self.dialect.name == "databricks":
            return _databricks_upload(
                self, name, table, work_schema=ws, staging_volume=self._staging_volume
            )
        return _sql_upload(self, name, table, work_schema=ws)

    def ingest_into_target(self, target: ScratchTarget, payload: object) -> bool:
        """Load an Arrow table via fast Databricks CTAS/Volume upload or SQL ``INSERT``."""
        import pyarrow as pa

        if not isinstance(payload, pa.Table):
            return False
        if self.dialect.name == "databricks":
            _databricks_upload(
                self,
                target.physical_name,
                payload,
                work_schema=target.schema,
                staging_volume=self._staging_volume,
            )
            return True
        _sql_upload(
            self,
            target.physical_name,
            payload,
            work_schema=target.schema,
            unlogged=(target.kind == "unlogged"),
            drop_existing=False,
            run_after=False,
        )
        return True

    def close(self) -> None:
        self._connection.close()
