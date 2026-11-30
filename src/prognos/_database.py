"""Connecting to an OMOP CDM database."""

from __future__ import annotations

import hashlib
import html
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager
from datetime import date
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self

from prognos._db.connection import (
    Adapter,
    AdbcAdapter,
    DbApiAdapter,
    DuckDBAdapter,
    PostgresAdapter,
    detect_adbc_dialect,
    detect_dbapi_dialect,
    import_adbc_manager,
    import_databricks_driver,
    import_duckdb,
    import_postgresql_driver,
    is_adbc_connection,
    resolve_databricks_staging_volume,
)
from prognos._db.dialect import DatabricksDialect, SqlServerDialect, dialect_for
from prognos._errors import (
    CohortError,
    DatabaseError,
    MissingDependencyError,
    SpecError,
    expect,
    message,
)
from prognos._problem import Cohort
from prognos._progress import is_sql_optimization_enabled
from prognos._provenance import DataSource

if TYPE_CHECKING:
    from prognos._sqlopt.profile import SessionProfile

__all__ = ["CdmDatabase", "Connection", "DataSource", "DialectName", "connect", "eunomia"]

DialectName = Literal["duckdb", "postgresql", "sqlserver", "databricks"]
"""The SQL dialects that prognos supports."""

_SECRET_PARAMS = frozenset(
    {
        "password",
        "pwd",
        "passwd",
        "pass",
        "access_token",
        "token",
        "secret",
        "client_secret",
        "oauth_token",
        "auth_token",
        "api_key",
        "sslkey",
    }
)


class Connection(Protocol):
    """The part of a Python database connection (PEP 249) that prognos uses."""

    def cursor(self) -> Any:
        """Return a new cursor."""
        ...

    def commit(self) -> None:
        """Commit the current transaction."""
        ...

    def close(self) -> None:
        """Close the connection."""
        ...


class CdmDatabase:
    """An open OMOP CDM database, with the schemas prognos reads and writes.

    Create one with `connect` or `eunomia`. It can be used as a context
    manager, which closes the connection on exit if prognos opened it.
    """

    _adapter: Adapter
    _source: DataSource
    _cdm_schema: str
    _cohort_schema: str
    _cohort_table: str
    _work_schema: str | None
    _owns: bool
    _on_close: Callable[[], None] | None
    _closed: bool
    _generated_cohorts: dict[int, str]
    _cdm_table_counts_cache: dict[str, dict[str, int | None]] | None
    _optimize: bool
    _sqlopt_profile: SessionProfile | None

    @classmethod
    def _create(
        cls,
        adapter: Adapter,
        *,
        cdm_schema: str,
        cohort_schema: str,
        cohort_table: str,
        work_schema: str | None,
        name: str | None,
        owns: bool,
        on_close: Callable[[], None] | None = None,
        optimize: bool = True,
    ) -> CdmDatabase:
        self = cls.__new__(cls)
        self._adapter = adapter
        self._cdm_schema = cdm_schema
        self._cohort_schema = cohort_schema
        self._cohort_table = cohort_table
        self._work_schema = work_schema
        self._owns = owns
        self._on_close = on_close
        self._closed = False
        self._generated_cohorts = {}
        self._cdm_table_counts_cache = None
        self._optimize = bool(optimize)
        self._sqlopt_profile = None
        try:
            if not adapter.dialect.has_temporary_tables and work_schema is None:
                raise DatabaseError(
                    message(
                        f"Connecting to {adapter.dialect.name} requires a work_schema.",
                        "This platform has no session-scoped temporary tables, so extracting "
                        "cohort rows and concept groups creates scratch tables in a writable "
                        "schema and drops them afterwards.",
                        "Pass work_schema=... to connect().",
                        adapter.dialect.name,
                    )
                )
            self._source = _read_source(adapter, cdm_schema, name)
            if work_schema is None:
                _check_cohort_table(adapter, cohort_schema, cohort_table)
        except BaseException:
            self.close()
            raise
        return self

    @property
    def source(self) -> DataSource:
        """What the database says about itself."""
        return self._source

    @property
    def cdm_schema(self) -> str:
        """The schema that holds the CDM tables."""
        return self._cdm_schema

    @property
    def cohort_schema(self) -> str:
        """The schema that holds the cohort table."""
        return self._cohort_schema

    @property
    def cohort_table(self) -> str:
        """The name of the cohort table that existing cohorts are read from."""
        return self._cohort_table

    @property
    def work_schema(self) -> str | None:
        """The schema prognos may create tables in, or ``None`` if it has none.

        See `connect` for when it is needed.
        """
        return self._work_schema

    @property
    def optimize(self) -> bool:
        """Whether the SQL/execution optimization layer is enabled for this database."""
        return self._optimize

    def _count_cohorts_in_table(self, table: str, cohort_ids: Sequence[int]) -> dict[int, int]:
        """Return entry counts per ``cohort_definition_id`` from a qualified cohort table."""
        unique = sorted({int(i) for i in cohort_ids})
        counts = dict.fromkeys(unique, 0)
        if not unique:
            return counts
        dialect = self._adapter.dialect
        id_list = ", ".join(str(i) for i in unique)
        result = self._adapter.fetch_arrow(
            f"SELECT {dialect.cast('cohort_definition_id', 'bigint')} AS cohort_id, "
            f"{dialect.cast('COUNT(*)', 'bigint')} AS n\n"
            f"FROM {table}\nWHERE cohort_definition_id IN ({id_list})\n"
            "GROUP BY cohort_definition_id"
        )
        for cohort_id, n in zip(
            result.column("cohort_id").to_pylist(), result.column("n").to_pylist(), strict=True
        ):
            if cohort_id is not None and n is not None:
                counts[int(cohort_id)] = int(n)
        return counts

    @staticmethod
    def _definition_sha256(definition: str) -> str:
        try:
            parsed = json.loads(definition)
        except (json.JSONDecodeError, TypeError) as error:
            raise CohortError(
                message(
                    "The cohort definition is not valid JSON.",
                    f"Circe cohort definitions must be JSON objects ({error}).",
                    "Export the cohort definition from ATLAS as valid JSON.",
                    definition[:120],
                )
            ) from error
        canonical = json.dumps(parsed, sort_keys=True).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def _require_open(self) -> None:
        """Raise `DatabaseError` if this database connection has been closed."""
        if getattr(self, "_closed", False):
            source = getattr(self, "_source", None)
            raise DatabaseError(
                message(
                    "This CdmDatabase connection is closed.",
                    "Queries cannot run on a database after close() or exiting its with-block.",
                    "Open a new connection with connect() or keep using cdm inside the with-block.",
                    source.name if source is not None else "CdmDatabase",
                )
            )

    def cohort_counts(self, cohorts: Sequence[Cohort]) -> Mapping[int, int]:
        """Return the number of entries in the cohort table for each cohort id.

        Cohorts generated from definitions in this session are counted in
        ``work_schema.prognos_cohort`` only when the session has already generated that
        exact definition for the id; ungenerated or changed definitions count as ``0`` and
        never fall back to ``cohort_schema.cohort_table``.

        Raises:
            CohortError: If a cohort has no id.
            DatabaseError: If this database connection is closed.
            SpecError: If ``cohorts`` is not a sequence of `Cohort` objects.
        """
        self._require_open()
        if isinstance(cohorts, (str, bytes)) or not isinstance(cohorts, Sequence):
            raise SpecError(
                message(
                    "cohorts must be a sequence of Cohort objects.",
                    "cohort_counts() counts each cohort in the sequence.",
                    "Pass a list such as cdm.cohort_counts([Cohort(1), Cohort(3)]).",
                    type(cohorts).__name__,
                )
            )
        for cohort in cohorts:
            expect(cohort, Cohort, function="cohort_counts", argument="cohorts")
        existing_ids: list[int] = []
        generated_ids: list[int] = []
        ungenerated_ids: list[int] = []
        for cohort in cohorts:
            if cohort.id is None:
                raise CohortError(
                    message(
                        "A cohort has no id.",
                        "Entries are counted by cohort_definition_id in the cohort table.",
                        "Give the cohort an id, or generate it from its definition first.",
                        cohort,
                    )
                )
            cid = int(cohort.id)
            if cohort.definition is not None:
                def_sha = self._definition_sha256(cohort.definition)
                if self._work_schema is not None and self._generated_cohorts.get(cid) == def_sha:
                    generated_ids.append(cid)
                else:
                    ungenerated_ids.append(cid)
            else:
                existing_ids.append(cid)
        dialect = self._adapter.dialect
        counts: dict[int, int] = dict.fromkeys(ungenerated_ids, 0)
        if existing_ids:
            table = dialect.qualify(self._cohort_schema, self._cohort_table)
            counts.update(self._count_cohorts_in_table(table, existing_ids))
        if generated_ids and self._work_schema is not None:
            gen_table = dialect.qualify(self._work_schema, "prognos_cohort")
            counts.update(self._count_cohorts_in_table(gen_table, generated_ids))
        for cid in ungenerated_ids:
            counts.setdefault(cid, 0)
        return counts

    def _scoped_table_counts_cache(self) -> AbstractContextManager[None]:
        """Cache clinical CDM table counts for the duration of a single batch run."""
        from contextlib import contextmanager

        @contextmanager
        def _scope() -> Generator[None, None, None]:
            prev = self._cdm_table_counts_cache
            if prev is None:
                self._cdm_table_counts_cache = {}
            try:
                yield
            finally:
                self._cdm_table_counts_cache = prev

        return _scope()

    def close(self) -> None:
        """Close the connection if prognos opened it."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._owns:
                self._adapter.close()
        finally:
            if self._on_close is not None:
                self._on_close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"CdmDatabase(name={self._source.name!r}, dialect={self._source.dialect!r}, "
            f"cdm_schema={self._cdm_schema!r})"
        )

    def _summary_items(self) -> list[tuple[str, str]]:
        status = "closed" if getattr(self, "_closed", False) else "open"
        items: list[tuple[str, str]] = [
            ("Database", self._source.name),
            ("Dialect", self._source.dialect),
            ("Status", status),
            ("CDM schema", self._cdm_schema),
            ("Cohort table", f"{self._cohort_schema}.{self._cohort_table}"),
        ]
        if self._work_schema is not None:
            items.append(("Work schema", self._work_schema))
        if self._source.cdm_version:
            items.append(("CDM version", self._source.cdm_version))
        return items

    def __str__(self) -> str:
        """Return a concise plain-text summary of the database connection."""
        return "\n".join(f"{key}: {value}" for key, value in self._summary_items())

    def _repr_html_(self) -> str:
        rows = "".join(
            f"<tr><th style='text-align:left'>{html.escape(key)}</th>"
            f"<td>{html.escape(value)}</td></tr>"
            for key, value in self._summary_items()
        )
        return f"<table>{rows}</table>"


def connect(
    database: str | os.PathLike[str] | Connection,
    *,
    cdm_schema: str = "main",
    cohort_schema: str | None = None,
    cohort_table: str = "cohort",
    work_schema: str | None = None,
    dialect: DialectName | None = None,
    name: str | None = None,
) -> CdmDatabase:
    """Open an OMOP CDM database.

    Args:
        database: A path to a DuckDB file, a connection URL (`postgresql://...`,
            `sqlserver://...` / `mssql://...`, or `databricks://...`), or an open
            connection (a DuckDB connection, an ADBC DB-API connection, or any PEP 249
            connection such as `psycopg`, `pyodbc`, `mssql_python`, or
            `databricks.sql`). prognos closes only the connections it opens itself.
            A DuckDB file is opened read-only unless `work_schema` is given.
            For Databricks URLs, pass `http_path` (either as the URL path or
            `?http_path=/sql/1.0/warehouses/...`) and optional query parameters
            `auth_type` (for example `auth_type=databricks-oauth`), `access_token`
            (or `DATABRICKS_TOKEN` env var), `catalog`, and `staging_volume` (Unity
            Catalog volume path for fast Parquet staging, or
            `PROGNOS_DATABRICKS_STAGING_VOLUME`).
        cdm_schema: The schema that holds the CDM tables (supports multi-part names such
            as ``"catalog.schema"``).
        cohort_schema: The schema that holds the cohort table. Defaults to
            ``work_schema``, then to ``cdm_schema``.
        cohort_table: The cohort table to read existing cohorts from.
        work_schema: A schema prognos may create tables in. Required for platforms without
            session temporary tables (such as Databricks), and for generating cohorts
            from definitions.
        dialect: The SQL dialect (``"duckdb"``, ``"postgresql"``, ``"sqlserver"`` or
            ``"databricks"``). When ``database`` identifies its platform, ``dialect`` is
            optional and must agree if given. For generic PEP 249 connections whose driver
            is not identified automatically (such as ``pyodbc``), pass ``dialect=...``.
        name: A short name for this database in results. It is written into every
            export, so it leaves the site. Defaults to the CDM source name
            (``cdm_source.cdm_source_name``), and to ``"database"`` when there is none;
            never the schema name, which is the site's own. The name ``"database"``
            never makes two databases the same
            (``ValidationResult.same_source_as_development``).

    Returns:
        The open database.

    Raises:
        DatabaseError: If the database cannot be reached or has no CDM in ``cdm_schema``.
        MissingDependencyError: If the driver for the URL scheme is not installed.

    Example:
        >>> import prognos as pg
        >>> cdm = pg.connect("postgresql://localhost/ohdsi", cdm_schema="cdm",
        ...                  work_schema="scratch")  # doctest: +SKIP
    """
    if dialect is not None:
        dialect_for(dialect)
    for arg_name, value, allow_none in (
        ("cdm_schema", cdm_schema, False),
        ("cohort_schema", cohort_schema, True),
        ("cohort_table", cohort_table, False),
        ("work_schema", work_schema, True),
        ("name", name, True),
    ):
        if value is None and allow_none:
            continue
        if not isinstance(value, str) or not value.strip():
            raise SpecError(
                message(
                    f"Argument {arg_name} of connect() must be a non-empty string.",
                    f"{arg_name} names a database schema, table, or source label.",
                    f"Pass a string for {arg_name}" + (", or omit it." if allow_none else "."),
                    value,
                )
            )
    if cohort_schema is None:
        cohort_schema = work_schema if work_schema is not None else cdm_schema
    settings: dict[str, Any] = {
        "cdm_schema": cdm_schema,
        "cohort_schema": cohort_schema,
        "cohort_table": cohort_table,
        "work_schema": work_schema,
        "name": name,
        "optimize": is_sql_optimization_enabled(),
    }
    duckdb = import_duckdb()
    if isinstance(database, duckdb.DuckDBPyConnection):
        if dialect not in (None, "duckdb"):
            raise DatabaseError(
                message(
                    "The connection does not match the dialect.",
                    "The connection is a DuckDB connection.",
                    "Pass dialect='duckdb' or leave it out.",
                    dialect,
                )
            )
        return CdmDatabase._create(
            DuckDBAdapter(database, work_schema=work_schema), owns=False, **settings
        )
    if is_adbc_connection(database):
        detected = detect_adbc_dialect(database)
        if dialect is not None and detected is not None and dialect != detected:
            raise DatabaseError(
                message(
                    "The connection does not match the dialect.",
                    f"The connection is an ADBC connection to {detected}.",
                    f"Pass dialect={detected!r} or leave it out.",
                    dialect,
                )
            )
        resolved = dialect or detected
        if resolved is None:
            raise DatabaseError(
                message(
                    "prognos cannot tell which SQL dialect this ADBC connection speaks.",
                    "The driver did not report a recognised database vendor name.",
                    "Pass dialect='postgresql', 'sqlserver', 'databricks' or 'duckdb'.",
                    type(database).__name__,
                )
            )
        adapter: Adapter = (
            PostgresAdapter(database, work_schema=work_schema)
            if resolved == "postgresql"
            else AdbcAdapter(database, dialect_for(resolved), work_schema=work_schema)
        )
        return CdmDatabase._create(adapter, owns=False, **settings)
    if isinstance(database, str | os.PathLike):
        text = os.fspath(database)
        scheme = text.split("://", 1)[0].lower() if "://" in text else None
        if scheme is not None:
            if "+" in scheme:
                raise DatabaseError(
                    message(
                        "The connection URL names a driver.",
                        "prognos chooses the driver itself; a SQLAlchemy-style scheme such "
                        f"as {scheme}:// is not a database URL it can open.",
                        f"Drop the part after the plus sign: {scheme.split('+', 1)[0]}://...",
                        scheme,
                    )
                )
            if scheme not in _URL_SCHEMES:
                raise DatabaseError(
                    message(
                        "prognos cannot open this kind of URL.",
                        "Supported URL schemes are postgresql://, sqlserver:// / mssql://, "
                        "and databricks://; a DuckDB database is opened from its file path.",
                        "Pass a supported URL, or the path of a DuckDB file.",
                        scheme,
                    )
                )
            text = scheme + text[len(scheme) :]
            url_dialect = _URL_SCHEMES[scheme]
            dialect_for(url_dialect)
            if dialect not in (None, url_dialect):
                raise DatabaseError(
                    message(
                        "The connection URL does not match the dialect.",
                        f"A {scheme}:// URL is a {url_dialect} database.",
                        f"Pass dialect={url_dialect!r} or leave it out.",
                        dialect,
                    )
                )
            return _CONNECTORS[url_dialect](text, settings)
        if dialect not in (None, "duckdb"):
            dialect_for(dialect)
            raise DatabaseError(
                message(
                    "A file path was given for a database that is not DuckDB.",
                    f"Only DuckDB databases are files; a {dialect} database is reached "
                    "through a connection URL.",
                    "Pass a connection URL such as 'postgresql://host/db', or leave "
                    "dialect out for a DuckDB file.",
                    text,
                )
            )
        path = Path(text)
        if not path.is_file():
            raise DatabaseError(
                message(
                    "The DuckDB database file does not exist.",
                    "A path given to connect() must be an existing DuckDB file with a CDM.",
                    "Check the path, or pass a connection URL.",
                    text,
                )
            )
        read_only = work_schema is None
        try:
            connection = duckdb.connect(str(path), read_only=read_only)
        except duckdb.Error as error:
            raise DatabaseError(
                message(
                    "The DuckDB database could not be opened.",
                    f"DuckDB said: {error}",
                    "Check that the file is a DuckDB database and that no other process "
                    "holds a write lock on it"
                    + (
                        "."
                        if read_only
                        else "; with work_schema the file is opened for writing, so it "
                        "must be writable and not open elsewhere."
                    ),
                    text,
                )
            ) from error
        return CdmDatabase._create(
            DuckDBAdapter(connection, work_schema=work_schema), owns=True, **settings
        )
    if callable(getattr(database, "cursor", None)):
        detected = detect_dbapi_dialect(database)
        if dialect is not None and detected is not None and dialect != detected:
            raise DatabaseError(
                message(
                    "The connection does not match the dialect.",
                    f"The connection appears to be a {detected} connection.",
                    f"Pass dialect={detected!r} or leave it out.",
                    dialect,
                )
            )
        resolved = dialect or detected
        if resolved is None:
            raise DatabaseError(
                message(
                    "prognos cannot tell which SQL dialect the connection speaks.",
                    "Generic PEP 249 connections (such as pyodbc or SQLAlchemy raw connections) "
                    "do not always identify their database dialect automatically.",
                    "Pass dialect='postgresql', 'sqlserver', 'databricks' or 'duckdb'.",
                    type(database).__name__,
                )
            )
        staging_volume = (
            resolve_databricks_staging_volume(None) if resolved == "databricks" else None
        )
        return CdmDatabase._create(
            DbApiAdapter(
                database,
                dialect_for(resolved),
                work_schema=work_schema,
                staging_volume=staging_volume,
            ),
            owns=False,
            **settings,
        )
    raise DatabaseError(
        message(
            "connect() expected a database path, connection URL or open connection.",
            "The object passed cannot be used to run SQL queries.",
            "Pass a DuckDB file path, a URL (postgresql://, sqlserver://, databricks://), "
            "or a PEP 249 / ADBC connection object.",
            type(database).__name__,
        )
    )


_URL_SCHEMES: dict[str, DialectName] = {
    "postgresql": "postgresql",
    "postgres": "postgresql",
    "sqlserver": "sqlserver",
    "mssql": "sqlserver",
    "databricks": "databricks",
}


def _connect_postgresql(url: str, settings: dict[str, Any]) -> CdmDatabase:
    """Open a PostgreSQL database from a URL, in autocommit mode."""
    driver = import_postgresql_driver()
    import adbc_driver_manager

    try:
        connection = driver.connect(url, autocommit=True)
    except adbc_driver_manager.Error as error:
        raise DatabaseError(
            message(
                "The PostgreSQL database could not be reached.",
                f"The driver said: {_without_password(str(error), url)}",
                "Check the host, port, database name, user and password in the URL, and "
                "that the server accepts connections from this machine.",
                _url_without_password(url),
            )
        ) from error
    return CdmDatabase._create(
        PostgresAdapter(connection, work_schema=settings["work_schema"]), owns=True, **settings
    )


def _connect_sqlserver(url: str, settings: dict[str, Any]) -> CdmDatabase:
    """Open a SQL Server database from a URL through the ADBC Foundry mssql driver."""
    dbapi = import_adbc_manager()
    import adbc_driver_manager

    try:
        connection = dbapi.connect(driver="mssql", db_kwargs={"uri": url})
    except adbc_driver_manager.Error as error:
        said = _without_password(str(error), url)
        lowered = said.lower()
        if any(
            marker in lowered
            for marker in (
                "not_found",
                "not found",
                "cannot find",
                "could not load",
                "cannot open shared object",
            )
        ):
            raise MissingDependencyError(
                message(
                    "The ADBC SQL Server driver is not installed.",
                    f"The ADBC driver manager could not load the 'mssql' driver ({said}).",
                    "Install it with `dbc install mssql`, or open a connection with pyodbc / "
                    "mssql-python and pass pg.connect(conn, dialect='sqlserver', ...).",
                    _url_without_password(url),
                )
            ) from error
        raise DatabaseError(
            message(
                "The SQL Server database could not be reached.",
                f"The driver said: {said}",
                "Check the host, port, database, credentials, and driver configuration.",
                _url_without_password(url),
            )
        ) from error
    return CdmDatabase._create(
        AdbcAdapter(connection, SqlServerDialect(), work_schema=settings["work_schema"]),
        owns=True,
        **settings,
    )


def _connect_databricks(url: str, settings: dict[str, Any]) -> CdmDatabase:
    """Open a Databricks SQL warehouse from ``databricks://`` via ``databricks-sql-connector``."""
    from urllib.parse import parse_qs, unquote, urlsplit

    driver = import_databricks_driver()
    if settings["work_schema"] is None:
        raise DatabaseError(
            message(
                "Connecting to databricks requires a work_schema.",
                "Databricks has no session-scoped temporary tables, so extracting cohort rows "
                "and concept groups creates scratch tables in work_schema and drops them "
                "afterwards.",
                "Pass work_schema='catalog.scratch' (or 'scratch') to connect().",
                _url_without_password(url),
            )
        )
    try:
        parts = urlsplit(url)
    except ValueError as error:
        raise DatabaseError(
            message(
                "The Databricks URL could not be parsed.",
                f"The URL parser said: {error}",
                "Pass databricks://host?http_path=/sql/1.0/warehouses/... or an open "
                "databricks.sql.connect(...) connection.",
                _url_without_password(url),
            )
        ) from error
    host = parts.hostname
    if not host:
        raise DatabaseError(
            message(
                "The Databricks URL is missing a server hostname.",
                "A databricks:// URL must name the workspace SQL endpoint hostname.",
                "Pass databricks://host?http_path=/sql/1.0/warehouses/... or with token "
                "credentials.",
                _url_without_password(url),
            )
        )
    query = parse_qs(parts.query)
    http_path = (query.get("http_path") or [None])[0] or (
        parts.path if parts.path and parts.path != "/" else None
    )
    if not http_path:
        raise DatabaseError(
            message(
                "The Databricks URL is missing http_path.",
                "Databricks SQL warehouses need the warehouse HTTP path alongside the hostname.",
                "Add ?http_path=/sql/1.0/warehouses/<id> to the URL, or put the path after "
                "the host.",
                _url_without_password(url),
            )
        )
    kwargs: dict[str, Any] = {"server_hostname": host, "http_path": http_path}
    token = (
        (unquote(parts.password) if parts.password is not None else None)
        or (query.get("access_token") or query.get("token") or query.get("password") or [None])[0]
        or os.environ.get("DATABRICKS_TOKEN")
    )
    if token:
        kwargs["access_token"] = token
    auth_type = (query.get("auth_type") or [None])[0]
    if auth_type:
        kwargs["auth_type"] = auth_type
    catalog = (query.get("catalog") or [None])[0]
    if catalog:
        kwargs["catalog"] = catalog
    staging_volume = resolve_databricks_staging_volume((query.get("staging_volume") or [None])[0])
    if staging_volume is not None:
        kwargs["staging_allowed_local_path"] = [tempfile.gettempdir()]
    try:
        connection = driver.connect(**kwargs)
    except Exception as error:
        extra = (token,) if token else ()
        raise DatabaseError(
            message(
                "The Databricks SQL warehouse could not be reached.",
                f"The driver said: {_without_password(str(error), url, extra_secrets=extra)}",
                "Check the hostname, http_path, token or OAuth configuration, or pass an open "
                "databricks.sql.connect(...) connection to pg.connect().",
                _url_without_password(url),
            )
        ) from error
    return CdmDatabase._create(
        DbApiAdapter(
            connection,
            DatabricksDialect(),
            work_schema=settings["work_schema"],
            staging_volume=staging_volume,
        ),
        owns=True,
        **settings,
    )


_CONNECTORS: dict[DialectName, Callable[[str, dict[str, Any]], CdmDatabase]] = {
    "postgresql": _connect_postgresql,
    "sqlserver": _connect_sqlserver,
    "databricks": _connect_databricks,
}


def _url_without_password(url: str) -> str:
    """Return ``url`` rebuilt with every password or token replaced by ``***``.

    The URL is taken apart and put together again, not searched for the password's
    text, so a secret is left out however it is written in the URL: in the user
    information (``user:secret@host``) or as a secret query parameter (``password``,
    ``access_token``, ``token``, in any case), percent- or plus-encoded or not. A URL that
    cannot be taken apart is not shown at all.
    """
    from urllib.parse import urlsplit, urlunsplit

    try:
        parts = urlsplit(url)
        netloc = parts.netloc
        user, at, host = netloc.rpartition("@")
        if at and ":" in user:
            netloc = f"{user.partition(':')[0]}:***@{host}"
        query = "&".join(
            f"{item.partition('=')[0]}=***"
            if item.partition("=")[0].lower() in _SECRET_PARAMS
            else item
            for item in parts.query.split("&")
        )
        return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))
    except ValueError:
        return "(a connection URL that cannot be read)"


def _secrets(url: str) -> list[str]:
    """Return every spelling of the passwords/tokens in ``url``, longest first."""
    from urllib.parse import quote, quote_plus, unquote, unquote_plus, urlsplit

    try:
        parts = urlsplit(url)
    except ValueError:
        return []
    written = []
    user, at, _ = parts.netloc.rpartition("@")
    if at and ":" in user:
        written.append(user.partition(":")[2])
    written += [
        item.partition("=")[2]
        for item in parts.query.split("&")
        if item.partition("=")[0].lower() in _SECRET_PARAMS
    ]
    forms: set[str] = set()
    for raw in written:
        for plain in (raw, unquote(raw), unquote_plus(raw)):
            forms |= {plain, quote(plain), quote_plus(plain), quote(plain, safe="")}
    return sorted((form for form in forms if form), key=len, reverse=True)


def _without_password(text: str, url: str, *, extra_secrets: Sequence[str] = ()) -> str:
    """Return ``text`` with the passwords and tokens of ``url`` (and ``extra_secrets``) replaced."""
    text = text.replace(url, _url_without_password(url))
    secrets = list(_secrets(url))
    for secret in extra_secrets:
        if secret and secret not in secrets:
            secrets.append(secret)
    secrets.sort(key=len, reverse=True)
    for secret in secrets:
        text = text.replace(secret, "***")
    return text


def eunomia(dataset: Literal["GiBleed"] = "GiBleed") -> CdmDatabase:
    """Open a private copy of a small synthetic CDM for tutorials and tests.

    The data is downloaded once and cached. Each call works on its own copy, so cohorts
    can be generated without affecting other sessions.

    The ``GiBleed`` copy comes with four cohorts already in its cohort table: 1 celecoxib
    new users, 2 diclofenac new users, 3 gastrointestinal bleeding, 4 new users of either
    drug. They are the ones R's ``Eunomia::createCohorts`` makes.

    Args:
        dataset: Which Eunomia dataset.

    Example:
        >>> import prognos as pg
        >>> cdm = pg.eunomia()  # doctest: +SKIP
    """
    from prognos._db.eunomia import eunomia_database

    built = eunomia_database(dataset)
    directory = Path(tempfile.mkdtemp(prefix="prognos-eunomia-"))
    copy = directory / built.name
    shutil.copyfile(built, copy)

    def remove_copy() -> None:
        shutil.rmtree(directory, ignore_errors=True)

    duckdb = import_duckdb()
    try:
        connection = duckdb.connect(str(copy))
    except BaseException:
        remove_copy()
        raise
    return CdmDatabase._create(
        DuckDBAdapter(connection, work_schema="main"),
        cdm_schema="main",
        cohort_schema="main",
        cohort_table="cohort",
        work_schema="main",
        name=None,
        owns=True,
        on_close=remove_copy,
        optimize=is_sql_optimization_enabled(),
    )


def _spellings(adapter: Adapter, schema: str, table: str | None = None) -> list[str]:
    """Return how the database spells a schema, or a table in it, ignoring case.

    Each result is a schema name, or ``schema.table``. Names are compared without case,
    because prognos quotes every name, so a name the database holds in another case is
    not found. Returns nothing if the catalogue cannot be read.
    """
    d = adapter.dialect
    catalog, schema_name = d.split_schema(schema)
    if table is None:
        info = (
            f"{d.quote(catalog)}.information_schema.schemata"
            if d.name == "sqlserver" and catalog is not None
            else "information_schema.schemata"
        )
        cat_clause = (
            f" AND LOWER(catalog_name) = LOWER({d.literal(catalog)})"
            if d.name != "sqlserver" and catalog is not None
            else ""
        )
        sql = (
            f"SELECT DISTINCT {d.cast('schema_name', 'text')} AS name "
            f"FROM {info} "
            f"WHERE LOWER(schema_name) = LOWER({d.literal(schema_name)}){cat_clause}"
        )
    else:
        full_name = d.concat(
            d.cast("table_schema", "text"), d.literal("."), d.cast("table_name", "text")
        )
        info = (
            f"{d.quote(catalog)}.information_schema.tables"
            if d.name == "sqlserver" and catalog is not None
            else "information_schema.tables"
        )
        cat_clause = (
            f" AND LOWER(table_catalog) = LOWER({d.literal(catalog)})"
            if d.name != "sqlserver" and catalog is not None
            else ""
        )
        sql = (
            f"SELECT DISTINCT {full_name} AS name "
            f"FROM {info} "
            f"WHERE LOWER(table_schema) = LOWER({d.literal(schema_name)}) "
            f"AND LOWER(table_name) = LOWER({d.literal(table)}){cat_clause}"
        )
    try:
        found = adapter.fetch_arrow(sql).column("name").to_pylist()
    except DatabaseError:
        return []
    return sorted(str(item) for item in found if item is not None)


def _check_cohort_table(adapter: Adapter, cohort_schema: str, cohort_table: str) -> None:
    """Raise if the cohort table cannot be read: without a work schema it is the only source."""
    d = adapter.dialect
    try:
        adapter.fetch_arrow(
            f"SELECT cohort_definition_id FROM {d.qualify(cohort_schema, cohort_table)} WHERE 1 = 0"
        )
    except DatabaseError as error:
        spelt = _spellings(adapter, cohort_schema, cohort_table)
        schemas = _spellings(adapter, cohort_schema)
        if spelt:
            hint = (
                f" The database has {', '.join(spelt)}: names are case-sensitive, so pass "
                "cohort_schema and cohort_table spelt that way."
            )
        elif schemas and cohort_schema not in schemas:
            hint = (
                f" The database has the schema {', '.join(schemas)}: names are "
                "case-sensitive, so pass cohort_schema spelt that way."
            )
        else:
            hint = ""
        said = str(error.__cause__) if error.__cause__ is not None else str(error)
        raise DatabaseError(
            message(
                f"The cohort table {cohort_schema}.{cohort_table} cannot be read.",
                "Existing cohorts are read from it by their id, and without a work_schema "
                "prognos has nowhere to create cohorts, so every extraction needs it. The "
                f"database said: {said}",
                "Pass cohort_schema and cohort_table naming the table that holds the "
                "cohorts (ATLAS writes them to its results schema), or pass a "
                f"work_schema.{hint}",
                f"{cohort_schema}.{cohort_table}",
            )
        ) from error


def _read_source(adapter: Adapter, cdm_schema: str, name: str | None) -> DataSource:
    """Read cdm_source, and check that the schema holds a CDM."""
    dialect = adapter.dialect
    try:
        adapter.fetch_arrow(
            dialect.select_limit("person_id", f"FROM {dialect.qualify(cdm_schema, 'person')}", 1)
        )
    except DatabaseError as error:
        schemas = [s for s in _spellings(adapter, cdm_schema) if s != cdm_schema]
        tables = [
            t for t in _spellings(adapter, cdm_schema, "person") if t.split(".")[-1] != "person"
        ]
        if tables:
            fix = (
                f"The database has the table {', '.join(tables)}, in another case than "
                "OMOP's lower-case names, and prognos quotes names as written. Rename the "
                "CDM tables to lower case, or give prognos a schema of lower-case views."
            )
        elif schemas:
            fix = (
                f"The database has the schema {', '.join(schemas)}: pass cdm_schema={schemas[0]!r}."
            )
        else:
            fix = (
                "Pass the schema that holds the CDM tables as cdm_schema, spelt as the "
                "database lists it."
            )
        raise DatabaseError(
            message(
                "The schema holds no OMOP CDM.",
                "prognos found no person table in it. Schema names are case-sensitive "
                "(a schema created as cdm is not CDM), and cdm_schema defaults to "
                "'main', which is right for DuckDB only.",
                fix,
                cdm_schema,
            )
        ) from error
    columns = ["cdm_source_name", "cdm_version", "vocabulary_version", "source_release_date"]
    row: dict[str, Any] = dict.fromkeys(columns)
    table = None
    if adapter.table_exists(cdm_schema, "cdm_source"):
        projection = ", ".join(
            dialect.cast(column, "date" if column.endswith("_date") else "text") + f" AS {column}"
            for column in columns
        )
        try:
            table = adapter.fetch_arrow(
                dialect.select_limit(
                    projection, f"FROM {dialect.qualify(cdm_schema, 'cdm_source')}", 1
                )
            )
        except DatabaseError:
            table = None
    if table is not None and table.num_rows > 0:
        row = table.to_pylist()[0]
    release = row["source_release_date"]
    source_name = row["cdm_source_name"]
    return DataSource(
        # Never the schema name: the name is written into every file that leaves the
        # site, and a schema name is the site's own.
        name=name or source_name or "database",
        cdm_source_name=source_name,
        cdm_version=row["cdm_version"],
        vocabulary_version=row["vocabulary_version"],
        source_release_date=release if isinstance(release, date) else None,
        dialect=dialect.name,
    )
