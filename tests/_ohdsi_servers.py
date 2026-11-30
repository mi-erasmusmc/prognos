"""OHDSI test-server configuration, driver resolution, and dynamic cohort helpers.

Follows the shared HADES ``CDM5_*`` environment variable conventions used by
``DatabaseConnector``, ``FeatureExtraction``, and ``CohortGenerator`` so integration tests
can run against the OHDSI test databases both locally and in CI.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Literal, Protocol
from urllib.parse import parse_qs, quote, unquote, urlsplit, urlunsplit

import pytest

import prognos as pg
from prognos._errors import MissingDependencyError

PlatformName = Literal["postgresql", "sqlserver", "databricks"]


class _Closable(Protocol):
    def close(self) -> None: ...


@dataclass(frozen=True)
class OhdsiServerConfig:
    """Discovered connection settings for one OHDSI test server."""

    platform: PlatformName
    cdm_schema: str
    ohdsi_schema: str
    uri: str | None = field(default=None, repr=False)
    host: str | None = None
    port: int | None = None
    database: str | None = None
    user: str | None = None
    password: str | None = field(default=None, repr=False)
    odbc_driver: str | None = None


def _first_env(env: Mapping[str, str], *names: str) -> str | None:
    for name in names:
        value = env.get(name, "").strip()
        if value:
            return value
    return None


def parse_sqlserver_server(raw: str, *, default_port: int = 1433) -> tuple[str, int, str | None]:
    """Parse ``CDM5_SQL_SERVER_SERVER`` into ``(host, port, database)``.

    Accepts OHDSI formats including ``host``, ``host:port``, ``host,port``, ``host/db``,
    and trailing JDBC attributes such as ``host;databaseName=cdm_db;encrypt=true``.
    """
    parts = [part.strip() for part in raw.split(";") if part.strip()]
    if not parts:
        raise ValueError("CDM5_SQL_SERVER_SERVER cannot be empty")
    server_part = parts[0]
    database: str | None = None
    for attr in parts[1:]:
        key, sep, val = attr.partition("=")
        if not sep:
            continue
        lowered = key.strip().lower()
        if lowered in ("databasename", "database") and val.strip():
            database = val.strip()
    if "/" in server_part:
        host_part, _, db_part = server_part.partition("/")
        if database is None and db_part.strip():
            database = db_part.strip()
    else:
        host_part = server_part
    host_part = host_part.strip()
    port = default_port
    if "," in host_part:
        host, _, port_text = host_part.partition(",")
        port = int(port_text.strip())
    elif ":" in host_part:
        maybe_host, _, maybe_port = host_part.rpartition(":")
        if maybe_port.isdigit():
            host = maybe_host
            port = int(maybe_port)
        else:
            host = host_part
    else:
        host = host_part
    if not host.strip():
        raise ValueError("CDM5_SQL_SERVER_SERVER is missing a hostname")
    return host.strip(), port, database


def parse_databricks_jdbc(
    connection_string: str,
    *,
    user: str = "",
    password: str = "",
    env: Mapping[str, str] | None = None,
) -> str:
    """Convert a Databricks JDBC or ``databricks://`` string into a ``databricks://`` URI."""
    environ = os.environ if env is None else env
    raw = connection_string.strip()
    decoded_pw = unquote(password) if password else ""

    if raw.lower().startswith("databricks://"):
        parsed = urlsplit(raw)
        query = parse_qs(parsed.query)
        has_secret = parsed.password is not None or "access_token" in query or "token" in query
        token = decoded_pw or environ.get("DATABRICKS_TOKEN", "")
        if has_secret or not token:
            return raw
        host = parsed.hostname or ""
        if not host:
            raise ValueError("Databricks URI is missing a hostname")
        port_part = f":{parsed.port}" if parsed.port else ""
        resolved_user = unquote(parsed.username) if parsed.username else (user or "token")
        netloc = f"{quote(resolved_user, safe='')}:{quote(token, safe='')}@{host}{port_part}"
        return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))

    lowered = raw.lower()
    if lowered.startswith("jdbc:"):
        raw = raw[5:]
    segments = [seg.strip() for seg in raw.split(";") if seg.strip()]
    if not segments:
        raise ValueError("Databricks connection string cannot be empty")
    parsed_base = urlsplit(segments[0])
    host = parsed_base.hostname or ""
    if not host:
        raise ValueError("Databricks connection string is missing a server hostname")

    params: dict[str, str] = {}
    for seg in segments[1:]:
        key, sep, val = seg.partition("=")
        if sep:
            params[key.strip().lower()] = val.strip()
    if parsed_base.query:
        for key, vals in parse_qs(parsed_base.query).items():
            if vals:
                params.setdefault(key.lower(), vals[0])

    http_path = params.get("httppath") or params.get("http_path")
    if not http_path:
        raise ValueError("Databricks JDBC connection string is missing httpPath")

    catalog = params.get("conncatalog") or params.get("catalog")
    resolved_user = user.strip() or params.get("uid", "")
    raw_pwd = params.get("pwd", "")
    resolved_token = (
        decoded_pw or (unquote(raw_pwd) if raw_pwd else "") or environ.get("DATABRICKS_TOKEN", "")
    )

    if resolved_user and resolved_token:
        netloc = f"{quote(resolved_user, safe='')}:{quote(resolved_token, safe='')}@{host}"
    elif resolved_token:
        netloc = f"token:{quote(resolved_token, safe='')}@{host}"
    elif resolved_user:
        netloc = f"{quote(resolved_user, safe='')}@{host}"
    else:
        netloc = host

    query_parts = [f"http_path={quote(http_path, safe='/')}"]
    if catalog:
        query_parts.append(f"catalog={quote(catalog, safe='')}")
    return f"databricks://{netloc}?{'&'.join(query_parts)}"


def discover_postgresql(env: Mapping[str, str] | None = None) -> OhdsiServerConfig | None:
    """Read OHDSI PostgreSQL test server configuration from ``CDM5_POSTGRESQL_*``."""
    environ = os.environ if env is None else env
    server = _first_env(environ, "CDM5_POSTGRESQL_SERVER")
    user = _first_env(environ, "CDM5_POSTGRESQL_USER")
    raw_password = _first_env(environ, "CDM5_POSTGRESQL_PASSWORD")
    cdm_schema = _first_env(environ, "CDM5_POSTGRESQL_CDM54_SCHEMA", "CDM5_POSTGRESQL_CDM_SCHEMA")
    ohdsi_schema = _first_env(environ, "CDM5_POSTGRESQL_OHDSI_SCHEMA")
    if not all((server, user, raw_password, cdm_schema, ohdsi_schema)):
        return None
    assert server and user and raw_password and cdm_schema and ohdsi_schema
    if "/" not in server:
        raise ValueError("CDM5_POSTGRESQL_SERVER must have the form 'host/database'")
    host_part, _, database = server.partition("/")
    host_part = host_part.strip()
    database = database.strip()
    if not host_part or not database:
        raise ValueError("CDM5_POSTGRESQL_SERVER must name both host and database")
    if ":" in host_part:
        host, _, port_text = host_part.rpartition(":")
        port = int(port_text)
    else:
        host = host_part
        port = int(_first_env(environ, "CDM5_POSTGRESQL_PORT") or "5432")
    password = unquote(raw_password)
    uri = (
        f"postgresql://{quote(user, safe='')}:{quote(password, safe='')}"
        f"@{host}:{port}/{quote(database, safe='')}"
    )
    return OhdsiServerConfig(
        platform="postgresql",
        cdm_schema=cdm_schema,
        ohdsi_schema=ohdsi_schema,
        uri=uri,
        host=host,
        port=port,
        database=database,
        user=user,
        password=password,
    )


def discover_sqlserver(env: Mapping[str, str] | None = None) -> OhdsiServerConfig | None:
    """Read OHDSI SQL Server test configuration from ``CDM5_SQL_SERVER_*``."""
    environ = os.environ if env is None else env
    server = _first_env(environ, "CDM5_SQL_SERVER_SERVER")
    user = _first_env(environ, "CDM5_SQL_SERVER_USER")
    raw_password = _first_env(environ, "CDM5_SQL_SERVER_PASSWORD")
    cdm_schema = _first_env(environ, "CDM5_SQL_SERVER_CDM54_SCHEMA", "CDM5_SQL_SERVER_CDM_SCHEMA")
    ohdsi_schema = _first_env(environ, "CDM5_SQL_SERVER_OHDSI_SCHEMA")
    if not all((server, user, raw_password, cdm_schema, ohdsi_schema)):
        return None
    assert server and user and raw_password and cdm_schema and ohdsi_schema
    default_port = int(_first_env(environ, "CDM5_SQL_SERVER_PORT") or "1433")
    host, port, database = parse_sqlserver_server(server, default_port=default_port)
    password = unquote(raw_password)
    db_suffix = f"/{quote(database, safe='')}" if database else ""
    uri = f"sqlserver://{quote(user, safe='')}:{quote(password, safe='')}@{host}:{port}{db_suffix}"
    return OhdsiServerConfig(
        platform="sqlserver",
        cdm_schema=cdm_schema,
        ohdsi_schema=ohdsi_schema,
        uri=uri,
        host=host,
        port=port,
        database=database,
        user=user,
        password=password,
        odbc_driver=_first_env(environ, "CDM5_SQL_SERVER_ODBC_DRIVER"),
    )


def discover_databricks(env: Mapping[str, str] | None = None) -> OhdsiServerConfig | None:
    """Read OHDSI Databricks/Spark test configuration from ``CDM5_SPARK_*``."""
    environ = os.environ if env is None else env
    conn_str = _first_env(environ, "CDM5_SPARK_CONNECTION_STRING")
    cdm_schema = _first_env(environ, "CDM5_SPARK_CDM_SCHEMA")
    ohdsi_schema = _first_env(environ, "CDM5_SPARK_OHDSI_SCHEMA")
    if not all((conn_str, cdm_schema, ohdsi_schema)):
        return None
    assert conn_str and cdm_schema and ohdsi_schema
    user = _first_env(environ, "CDM5_SPARK_USER") or ""
    raw_password = _first_env(environ, "CDM5_SPARK_PASSWORD") or ""
    uri = parse_databricks_jdbc(conn_str, user=user, password=raw_password, env=environ)
    host = urlsplit(uri).hostname
    return OhdsiServerConfig(
        platform="databricks",
        cdm_schema=cdm_schema,
        ohdsi_schema=ohdsi_schema,
        uri=uri,
        host=host,
        user=user or None,
        password=unquote(raw_password) if raw_password else None,
    )


def discover_ohdsi_server(
    platform: PlatformName, env: Mapping[str, str] | None = None
) -> OhdsiServerConfig | None:
    """Return discovered configuration for ``platform``, or ``None`` if unset."""
    if platform == "postgresql":
        return discover_postgresql(env)
    if platform == "sqlserver":
        return discover_sqlserver(env)
    if platform == "databricks":
        return discover_databricks(env)
    raise ValueError(f"Unsupported OHDSI test platform: {platform!r}")


def missing_env_message(platform: PlatformName) -> str:
    """Return an informative skip reason naming the missing ``CDM5_*`` env vars."""
    expected: dict[PlatformName, str] = {
        "postgresql": (
            "CDM5_POSTGRESQL_SERVER, CDM5_POSTGRESQL_USER, CDM5_POSTGRESQL_PASSWORD, "
            "CDM5_POSTGRESQL_CDM54_SCHEMA (or CDM5_POSTGRESQL_CDM_SCHEMA), "
            "CDM5_POSTGRESQL_OHDSI_SCHEMA"
        ),
        "sqlserver": (
            "CDM5_SQL_SERVER_SERVER, CDM5_SQL_SERVER_USER, CDM5_SQL_SERVER_PASSWORD, "
            "CDM5_SQL_SERVER_CDM54_SCHEMA (or CDM5_SQL_SERVER_CDM_SCHEMA), "
            "CDM5_SQL_SERVER_OHDSI_SCHEMA"
        ),
        "databricks": (
            "CDM5_SPARK_CONNECTION_STRING, CDM5_SPARK_CDM_SCHEMA, CDM5_SPARK_OHDSI_SCHEMA"
        ),
    }
    return f"OHDSI {platform} test server env vars not set (need {expected[platform]})"


def _odbc_connection_string(config: OhdsiServerConfig, driver: str) -> str:
    parts = [
        f"DRIVER={{{driver}}}",
        f"SERVER={config.host},{config.port or 1433}",
        f"UID={config.user or ''}",
        f"PWD={config.password or ''}",
        "Encrypt=yes",
        "TrustServerCertificate=yes",
    ]
    if config.database:
        parts.append(f"DATABASE={config.database}")
    return ";".join(parts)


def _mask_github_secret(secret: str | None) -> None:
    """Register decoded/encoded variants of a secret with GitHub Actions log masking."""
    if not secret or os.environ.get("GITHUB_ACTIONS") != "true":
        return
    for variant in {secret, quote(secret, safe="")}:
        if variant:
            print(f"::add-mask::{variant}", flush=True)


def _scrub_secret(text: str, secret: str | None) -> str:
    """Replace any plain or URL-encoded form of ``secret`` in ``text``."""
    if not secret:
        return text
    for variant in sorted({secret, quote(secret, safe="")}, key=len, reverse=True):
        if variant:
            text = text.replace(variant, "***")
    return text


@contextmanager
def open_ohdsi_server(config: OhdsiServerConfig, *, cohort_table: str) -> Iterator[pg.CdmDatabase]:
    """Open a :class:`pg.CdmDatabase` from an :class:`OhdsiServerConfig` and close on exit."""
    _mask_github_secret(config.password)
    common = {
        "cdm_schema": config.cdm_schema,
        "cohort_schema": config.ohdsi_schema,
        "cohort_table": cohort_table,
        "work_schema": config.ohdsi_schema,
    }
    raw_conn: _Closable | None = None
    cdm: pg.CdmDatabase | None = None
    try:
        if config.platform == "postgresql":
            assert config.uri is not None
            if importlib.util.find_spec("adbc_driver_postgresql") is not None:
                cdm = pg.connect(config.uri, **common)
            elif importlib.util.find_spec("psycopg") is not None:
                psycopg = importlib.import_module("psycopg")
                try:
                    raw_conn = psycopg.connect(config.uri, autocommit=True)
                except Exception as error:
                    raise RuntimeError(
                        f"PostgreSQL connect failed: {_scrub_secret(str(error), config.password)}"
                    ) from None
                cdm = pg.connect(raw_conn, dialect="postgresql", **common)
            else:
                pytest.skip("PostgreSQL driver not installed (uv sync --extra postgresql)")
        elif config.platform == "databricks":
            assert config.uri is not None
            if importlib.util.find_spec("databricks.sql") is None:
                pytest.skip("Databricks driver not installed (uv sync --extra databricks)")
            cdm = pg.connect(config.uri, **common)
        elif config.platform == "sqlserver":
            assert config.uri is not None
            if importlib.util.find_spec("adbc_driver_manager") is not None:
                try:
                    cdm = pg.connect(config.uri, **common)
                except MissingDependencyError:
                    cdm = None
            if cdm is None and importlib.util.find_spec("mssql_python") is not None:
                mssql_python = importlib.import_module("mssql_python")
                db_part = f"DATABASE={config.database};" if config.database else ""
                conn_str = (
                    f"SERVER={config.host},{config.port or 1433};"
                    f"UID={config.user or ''};PWD={config.password or ''};"
                    f"{db_part}Encrypt=yes;TrustServerCertificate=yes;"
                )
                try:
                    raw_conn = mssql_python.connect(conn_str, autocommit=True)
                except Exception as error:
                    raise RuntimeError(
                        f"mssql-python connect failed: {_scrub_secret(str(error), config.password)}"
                    ) from None
                cdm = pg.connect(raw_conn, dialect="sqlserver", **common)
            if cdm is None and importlib.util.find_spec("pyodbc") is not None:
                pyodbc = importlib.import_module("pyodbc")
                available = set(pyodbc.drivers())
                chosen = config.odbc_driver
                if chosen is None:
                    for candidate in (
                        "ODBC Driver 18 for SQL Server",
                        "ODBC Driver 17 for SQL Server",
                        "FreeTDS",
                    ):
                        if candidate in available:
                            chosen = candidate
                            break
                if chosen is not None:
                    try:
                        raw_conn = pyodbc.connect(
                            _odbc_connection_string(config, chosen), autocommit=True
                        )
                    except Exception as error:
                        raise RuntimeError(
                            f"pyodbc connect failed: {_scrub_secret(str(error), config.password)}"
                        ) from None
                    cdm = pg.connect(raw_conn, dialect="sqlserver", **common)
            if cdm is None and importlib.util.find_spec("pymssql") is not None:
                pymssql = importlib.import_module("pymssql")
                try:
                    raw_conn = pymssql.connect(
                        server=config.host,
                        port=str(config.port or 1433),
                        user=config.user,
                        password=config.password,
                        database=config.database or "",
                        autocommit=True,
                    )
                except Exception as error:
                    raise RuntimeError(
                        f"pymssql connect failed: {_scrub_secret(str(error), config.password)}"
                    ) from None
                cdm = pg.connect(raw_conn, dialect="sqlserver", **common)
            if cdm is None:
                pytest.skip(
                    "SQL Server driver not installed (install ADBC mssql via `dbc install mssql`, "
                    "or install mssql-python / pyodbc / pymssql)"
                )
        assert cdm is not None
        yield cdm
    finally:
        if cdm is not None:
            cdm.close()
        if raw_conn is not None:
            raw_conn.close()


def make_cohort_table_name() -> str:
    """Return a unique cohort table name to avoid collisions on shared OHDSI servers."""
    return f"prognos_test_{os.getpid()}_{uuid.uuid4().hex[:8]}"


def _to_date(value: date | datetime) -> date:
    return value.date() if isinstance(value, datetime) else value


def populate_test_cohorts(
    cdm: pg.CdmDatabase,
    *,
    max_persons: int = 30,
    min_observation_days: int = 365,
    prior_days: int = 120,
    chunk_size: int = 200,
) -> tuple[int, int, int]:
    """Create and populate a disposable cohort table from ``observation_period``.

    Works against any CDM dataset (Eunomia, Synthea, SynPUF) without relying on pre-built
    cohorts: creates target cohort ``1``, outcome cohort ``2``, and covariate cohort ``3``.
    Uses a capped early-exit scan without ``GROUP BY`` or ``ORDER BY`` so shared test
    servers are never subjected to full-table sorts or scans. Returns
    ``(n_target, n_outcome, n_cov_cohort)``.
    """
    adapter = cdm._adapter
    d = adapter.dialect
    table_ref = d.qualify(cdm.cohort_schema, cdm.cohort_table)
    adapter.execute(f"DROP TABLE IF EXISTS {table_ref}")
    adapter.execute(
        f"CREATE TABLE {table_ref} (\n"
        f"  cohort_definition_id {d.sql_type_name('bigint')},\n"
        f"  subject_id {d.sql_type_name('bigint')},\n"
        f"  cohort_start_date {d.sql_type_name('date')},\n"
        f"  cohort_end_date {d.sql_type_name('date')}\n"
        ")"
    )
    sql = d.select_limit(
        f"{d.cast('person_id', 'bigint')} AS subject_id, "
        f"{d.cast('observation_period_start_date', 'date')} AS op_start, "
        f"{d.cast('observation_period_end_date', 'date')} AS op_end",
        f"FROM {d.qualify(cdm.cdm_schema, 'observation_period')} "
        f"WHERE {d.date_diff('observation_period_start_date', 'observation_period_end_date')} "
        f">= {int(min_observation_days)}",
        max(max_persons * 2, 60),
    )
    people = adapter.fetch_arrow(sql).to_pylist()

    rows: list[tuple[int, int, date, date]] = []
    seen_subjects: set[int] = set()
    n_target = 0
    n_outcome = 0
    n_cov = 0
    for person in people:
        subject_id = int(person["subject_id"])
        if subject_id in seen_subjects:
            continue
        op_start = _to_date(person["op_start"])
        op_end = _to_date(person["op_end"])
        target_start = op_start + timedelta(days=prior_days)
        if target_start > op_end:
            continue
        idx = len(seen_subjects)
        seen_subjects.add(subject_id)
        rows.append((1, subject_id, target_start, op_end))
        n_target += 1
        # Correlate outcome (cohort 2) with covariate cohort (cohort 3) so regularized models retain
        # at least one predictive feature on any synthetic or real CDM dataset.
        in_cov_cohort = idx % 3 == 0
        has_outcome = (in_cov_cohort and idx % 2 == 0) or (idx % 12 == 1)
        if has_outcome:
            outcome_date = min(op_end, target_start + timedelta(days=30))
            rows.append((2, subject_id, outcome_date, outcome_date))
            n_outcome += 1
        if in_cov_cohort:
            cov_start = max(op_start, target_start - timedelta(days=30))
            cov_end = target_start - timedelta(days=1)
            if cov_start <= cov_end:
                rows.append((3, subject_id, cov_start, cov_end))
                n_cov += 1
        if len(seen_subjects) >= max_persons:
            break

    for start in range(0, len(rows), chunk_size):
        batch = rows[start : start + chunk_size]
        values_sql = ",\n".join(
            "("
            f"{cid}, "
            f"{sid}, "
            f"{d.cast(d.literal(sdate.isoformat()), 'date')}, "
            f"{d.cast(d.literal(edate.isoformat()), 'date')}"
            ")"
            for cid, sid, sdate, edate in batch
        )
        adapter.execute(
            f"INSERT INTO {table_ref} "
            "(cohort_definition_id, subject_id, cohort_start_date, cohort_end_date) VALUES\n"
            f"{values_sql}"
        )
    return n_target, n_outcome, n_cov


def drop_test_cohorts(cdm: pg.CdmDatabase) -> None:
    """Drop the disposable test cohort table created by :func:`populate_test_cohorts`."""
    d = cdm._adapter.dialect
    table_ref = d.qualify(cdm.cohort_schema, cdm.cohort_table)
    cdm._adapter.execute(f"DROP TABLE IF EXISTS {table_ref}")
