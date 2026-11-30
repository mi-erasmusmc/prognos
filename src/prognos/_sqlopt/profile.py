"""Lazy two-tier session and capability probing for ``prognos._sqlopt``."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from prognos._sqlopt.config import OptimizeConfig
from prognos._sqlopt.dialects import dialect_spec, normalize_dialect
from prognos._sqlopt.executor import SqlExecutor

__all__ = [
    "SessionProfile",
    "probe_session_profile",
]

logger = logging.getLogger("prognos.sqlopt")


@dataclass(frozen=True, slots=True)
class SessionProfile:
    """Captured database capabilities and session configuration for one connection."""

    dialect: str
    server_version_num: int | None = None
    in_recovery: bool = False
    work_schema: str | None = None
    work_schema_writable: bool = False
    autocommit: bool = True
    owns_connection: bool = True
    current_user: str | None = None
    jit: str | None = None
    work_mem_kb: int | None = None
    temp_buffers_kb: int | None = None
    max_parallel_workers_per_gather: int | None = None
    effective_io_concurrency: int | None = None
    enable_incremental_sort: str | None = None
    pg_temp_touched: bool = False
    can_use_unlogged: bool = False
    unlogged_skip_reason: str | None = None
    probed: bool = False

    def to_dict(self) -> dict[str, object]:
        """Serialize this session profile to a JSON-compatible dictionary."""
        return {
            "dialect": self.dialect,
            "server_version_num": self.server_version_num,
            "in_recovery": self.in_recovery,
            "work_schema": self.work_schema,
            "work_schema_writable": self.work_schema_writable,
            "autocommit": self.autocommit,
            "owns_connection": self.owns_connection,
            "current_user": self.current_user,
            "jit": self.jit,
            "work_mem_kb": self.work_mem_kb,
            "temp_buffers_kb": self.temp_buffers_kb,
            "max_parallel_workers_per_gather": self.max_parallel_workers_per_gather,
            "effective_io_concurrency": self.effective_io_concurrency,
            "enable_incremental_sort": self.enable_incremental_sort,
            "pg_temp_touched": self.pg_temp_touched,
            "can_use_unlogged": self.can_use_unlogged,
            "unlogged_skip_reason": self.unlogged_skip_reason,
            "probed": self.probed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> SessionProfile:
        """Reconstruct a `SessionProfile` from `to_dict` output."""

        def _opt_int(key: str) -> int | None:
            v = data.get(key)
            return None if v is None else int(str(v))

        def _opt_str(key: str) -> str | None:
            v = data.get(key)
            return None if v is None else str(v)

        return cls(
            dialect=normalize_dialect(str(data["dialect"])),
            server_version_num=_opt_int("server_version_num"),
            in_recovery=bool(data.get("in_recovery", False)),
            work_schema=_opt_str("work_schema"),
            work_schema_writable=bool(data.get("work_schema_writable", False)),
            autocommit=bool(data.get("autocommit", True)),
            owns_connection=bool(data.get("owns_connection", True)),
            current_user=_opt_str("current_user"),
            jit=_opt_str("jit"),
            work_mem_kb=_opt_int("work_mem_kb"),
            temp_buffers_kb=_opt_int("temp_buffers_kb"),
            max_parallel_workers_per_gather=_opt_int("max_parallel_workers_per_gather"),
            effective_io_concurrency=_opt_int("effective_io_concurrency"),
            enable_incremental_sort=_opt_str("enable_incremental_sort"),
            pg_temp_touched=bool(data.get("pg_temp_touched", False)),
            can_use_unlogged=bool(data.get("can_use_unlogged", False)),
            unlogged_skip_reason=_opt_str("unlogged_skip_reason"),
            probed=bool(data.get("probed", False)),
        )


def _check_unlogged_probe(
    executor: SqlExecutor,
    work_schema: str,
) -> tuple[bool, str | None]:
    spec = dialect_spec(executor.dialect)
    probe_name = f"pso_probe_{uuid.uuid4().hex[:8]}"
    ref = spec.qualify(work_schema, probe_name)
    try:
        executor.execute(f"CREATE UNLOGGED TABLE {ref} (x INTEGER)")
        executor.execute(f"DROP TABLE IF EXISTS {ref}")
        return True, None
    except Exception as error:
        try:
            executor.execute(f"DROP TABLE IF EXISTS {ref}")
        except Exception:
            pass
        return False, f"CREATE UNLOGGED probe failed: {error}"


def probe_session_profile(
    executor: SqlExecutor,
    *,
    work_schema: str | None = None,
    autocommit: bool = True,
    owns_connection: bool = True,
    config: OptimizeConfig | None = None,
    pg_temp_touched: bool = False,
) -> SessionProfile:
    """Collect minimal session capabilities without touching ``pg_temp`` or issuing failing SQL.

    DuckDB, SQL Server, and Databricks require zero catalog round-trips. PostgreSQL executes
    one read-only ``pg_catalog`` query and, when a non-``pg_temp`` ``work_schema`` has ``CREATE``
    privilege on a primary server, performs a clean ``CREATE UNLOGGED TABLE`` check.
    """
    canonical = normalize_dialect(executor.dialect)
    spec = dialect_spec(canonical)
    cfg = config or OptimizeConfig()

    if canonical != "postgresql":
        return SessionProfile(
            dialect=canonical,
            work_schema=work_schema,
            work_schema_writable=work_schema is not None and not spec.is_temp_schema(work_schema),
            autocommit=autocommit,
            owns_connection=owns_connection,
            pg_temp_touched=pg_temp_touched,
            can_use_unlogged=False,
            unlogged_skip_reason=(
                None if canonical == "postgresql" else f"{canonical} does not support UNLOGGED"
            ),
            probed=False,
        )

    fetch_fn = getattr(executor, "fetch_rows", None)
    if not callable(fetch_fn):
        return SessionProfile(
            dialect=canonical,
            work_schema=work_schema,
            autocommit=autocommit,
            owns_connection=owns_connection,
            pg_temp_touched=pg_temp_touched,
            can_use_unlogged=False,
            unlogged_skip_reason="executor does not support capability queries",
            probed=False,
        )

    is_temp_ws = work_schema is None or spec.is_temp_schema(work_schema)
    if is_temp_ws:
        priv_sql = "FALSE"
    else:
        assert work_schema is not None
        _, schema_name = spec.split_schema(work_schema)
        lit_schema = spec.literal(schema_name)
        priv_sql = (
            f"COALESCE((SELECT has_schema_privilege(current_user, n.oid, 'CREATE') "
            f"FROM pg_catalog.pg_namespace n WHERE n.nspname = {lit_schema}), FALSE)"
        )

    probe_sql = (
        "SELECT\n"
        "  CAST(current_setting('server_version_num') AS INTEGER) AS server_version_num,\n"
        "  pg_is_in_recovery() AS in_recovery,\n"
        "  CAST(current_user AS TEXT) AS current_user_name,\n"
        "  CAST(current_setting('jit') AS TEXT) AS jit,\n"
        "  CAST(pg_size_bytes(current_setting('work_mem')) / 1024 AS BIGINT) AS work_mem_kb,\n"
        "  CAST(pg_size_bytes(current_setting('temp_buffers')) / 1024 AS BIGINT) "
        "AS temp_buffers_kb,\n"
        "  CAST(current_setting('max_parallel_workers_per_gather') AS INTEGER) AS max_parallel,\n"
        f"  {priv_sql} AS ws_writable,\n"
        "  EXISTS (\n"
        "    SELECT 1 FROM pg_catalog.pg_class c\n"
        "    WHERE c.relnamespace = pg_catalog.pg_my_temp_schema() AND c.relkind IN ('r', 't')\n"
        "  ) AS temp_accessed,\n"
        "  CAST(current_setting('enable_incremental_sort', true) AS TEXT) "
        "AS enable_incremental_sort,\n"
        "  CAST(current_setting('effective_io_concurrency', true) AS INTEGER) "
        "AS effective_io_concurrency"
    )
    try:
        rows = executor.fetch_rows(probe_sql)
    except Exception as error:
        logger.debug("PostgreSQL capability probe failed cleanly (%s); using safe defaults", error)
        return SessionProfile(
            dialect=canonical,
            work_schema=work_schema,
            autocommit=autocommit,
            owns_connection=owns_connection,
            pg_temp_touched=True,
            can_use_unlogged=False,
            unlogged_skip_reason=f"capability probe failed: {error}",
            probed=False,
        )

    if not rows:
        return SessionProfile(
            dialect=canonical,
            work_schema=work_schema,
            autocommit=autocommit,
            owns_connection=owns_connection,
            pg_temp_touched=pg_temp_touched,
            can_use_unlogged=False,
            unlogged_skip_reason="empty capability probe result",
            probed=False,
        )

    r = rows[0]
    ver_num = int(str(r[0])) if r[0] is not None else None
    in_recovery = bool(r[1])
    current_user = None if r[2] is None else str(r[2])
    jit = None if r[3] is None else str(r[3])
    work_mem_kb = int(str(r[4])) if r[4] is not None else None
    temp_buffers_kb = int(str(r[5])) if r[5] is not None else None
    max_parallel = int(str(r[6])) if r[6] is not None else None
    ws_writable = bool(r[7])
    temp_accessed = pg_temp_touched or bool(r[8])
    enable_inc_sort = None if len(r) <= 9 or r[9] is None else str(r[9])
    eff_io_conc = None if len(r) <= 10 or r[10] is None else int(str(r[10]))

    can_unlogged = False
    skip_reason: str | None = None
    if not cfg.enabled:
        skip_reason = "optimization disabled"
    elif not cfg.enable_unlogged:
        skip_reason = "enable_unlogged=False"
    elif is_temp_ws:
        skip_reason = f"work_schema={work_schema!r} is session temp only"
    elif in_recovery:
        skip_reason = "PostgreSQL server is in recovery (read-only standby)"
    elif not ws_writable:
        skip_reason = f"work_schema={work_schema!r} does not exist or lacks CREATE privilege"
    else:
        assert work_schema is not None
        can_unlogged, skip_reason = _check_unlogged_probe(executor, work_schema)

    return SessionProfile(
        dialect=canonical,
        server_version_num=ver_num,
        in_recovery=in_recovery,
        work_schema=work_schema,
        work_schema_writable=ws_writable,
        autocommit=autocommit,
        owns_connection=owns_connection,
        current_user=current_user,
        jit=jit,
        work_mem_kb=work_mem_kb,
        temp_buffers_kb=temp_buffers_kb,
        max_parallel_workers_per_gather=max_parallel,
        effective_io_concurrency=eff_io_conc,
        enable_incremental_sort=enable_inc_sort,
        pg_temp_touched=temp_accessed,
        can_use_unlogged=can_unlogged,
        unlogged_skip_reason=skip_reason,
        probed=True,
    )
