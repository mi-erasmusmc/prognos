"""Dialect-aware scratch lifecycle, PG guardrails, and advisory-lock orphan cleanup."""

from __future__ import annotations

import hashlib
import logging
import re
import time
import uuid
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal
from types import TracebackType

from prognos._sqlopt.config import OptimizeConfig
from prognos._sqlopt.dialects import dialect_spec
from prognos._sqlopt.errors import ScratchError
from prognos._sqlopt.executor import BulkLoader, ScratchTarget, SqlExecutor
from prognos._sqlopt.profile import SessionProfile

__all__ = [
    "PG_ADVISORY_LOCK_NS",
    "ScratchManager",
    "acquire_pg_session_lock",
    "cleanup_orphans",
    "make_scratch_name",
    "pg_session_guardrails",
    "release_pg_session_lock",
    "session_lock_key",
]

logger = logging.getLogger("prognos.sqlopt")

PG_ADVISORY_LOCK_NS = 7340219
_MAX_PG_TABLE_LEN = 58
_COMMENT_RE = re.compile(r"^sqlopt:v1:session=([0-9a-f]+):created=(\d+)$")


def session_lock_key(session_hex: str) -> int:
    """Derive a non-negative signed 32-bit advisory lock key from ``session_hex``."""
    raw = int(session_hex[:8], 16)
    return raw & 0x7FFF_FFFF


def make_scratch_name(
    session_hex: str,
    logical: str,
    *,
    dialect: str,
    unlogged: bool,
) -> str:
    """Return a safe physical scratch table name respecting identifier length limits."""
    if dialect == "postgresql" and unlogged:
        slug = re.sub(r"[^a-z0-9_]+", "_", logical.lower()).strip("_") or "tbl"
        digest = hashlib.sha256(logical.encode("utf-8")).hexdigest()[:4]
        prefix = f"pso_{session_hex[:8]}_"
        suffix = f"_{digest}"
        max_slug = _MAX_PG_TABLE_LEN - len(prefix) - len(suffix)
        return f"{prefix}{slug[:max_slug]}{suffix}"
    if dialect == "databricks":
        return f"p{session_hex[:8]}_{logical}"
    return logical


def make_pg_comment(session_hex: str, *, created_epoch: int | None = None) -> str:
    """Return canonical orphan-tracking comment text stamped on PostgreSQL UNLOGGED tables."""
    ts = int(time.time()) if created_epoch is None else int(created_epoch)
    return f"sqlopt:v1:session={session_hex[:8]}:created={ts}"


def _format_literal(dialect: str, value: object) -> str:
    spec = dialect_spec(dialect)
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float | Decimal):
        import math

        num = float(value)
        return repr(num) if math.isfinite(num) else "NULL"
    if isinstance(value, datetime):
        return f"CAST({spec.literal(value.date().isoformat())} AS DATE)"
    if isinstance(value, date):
        return f"CAST({spec.literal(value.isoformat())} AS DATE)"
    return spec.literal(str(value))


def acquire_pg_session_lock(executor: SqlExecutor, lock_key: int) -> bool:
    """Try to acquire PostgreSQL's session advisory lock for ``lock_key``."""
    try:
        rows = executor.fetch_rows(
            f"SELECT pg_try_advisory_lock({PG_ADVISORY_LOCK_NS}, {int(lock_key)})"
        )
        return bool(rows and rows[0] and rows[0][0])
    except Exception:
        return False


def release_pg_session_lock(executor: SqlExecutor, lock_key: int) -> None:
    """Release PostgreSQL's session advisory lock for ``lock_key`` on best-effort basis."""
    try:
        executor.fetch_rows(f"SELECT pg_advisory_unlock({PG_ADVISORY_LOCK_NS}, {int(lock_key)})")
    except Exception:
        pass


@contextmanager
def pg_session_guardrails(
    executor: SqlExecutor,
    profile: SessionProfile,
    config: OptimizeConfig,
) -> Generator[None]:
    """Apply conservative PG execution GUCs (``jit=off``, ``work_mem``, early ``temp_buffers``).

    Original settings are restored on exit when ``not profile.owns_connection``.
    """
    if (
        profile.dialect != "postgresql"
        or not profile.probed
        or not config.enabled
        or not config.enable_pg_guardrails
    ):
        yield
        return

    restore_sqls: list[str] = []
    spec = dialect_spec("postgresql")

    try:
        if profile.jit is not None and profile.jit.lower() == "on":
            try:
                executor.execute("SET jit = off")
                if not profile.owns_connection:
                    restore_sqls.append(f"SET jit = {spec.literal(profile.jit)}")
            except Exception as error:
                logger.debug("Skipping SET jit = off: %s", error)

        if (
            config.pg_disable_incremental_sort
            and profile.enable_incremental_sort is not None
            and profile.enable_incremental_sort.lower() == "on"
        ):
            try:
                executor.execute("SET enable_incremental_sort = off")
                if not profile.owns_connection:
                    restore_sqls.append(
                        "SET enable_incremental_sort = "
                        f"{spec.literal(profile.enable_incremental_sort)}"
                    )
            except Exception as error:
                logger.debug("Skipping SET enable_incremental_sort = off: %s", error)

        target_wm_kb = max(4 * 1024, int(config.pg_target_work_mem_mb) * 1024)
        if profile.work_mem_kb is not None and profile.work_mem_kb < target_wm_kb:
            try:
                executor.execute(f"SET work_mem = '{int(config.pg_target_work_mem_mb)}MB'")
                if not profile.owns_connection:
                    restore_sqls.append(f"SET work_mem = '{int(profile.work_mem_kb)}kB'")
            except Exception as error:
                logger.debug("Skipping SET work_mem guardrail: %s", error)

        # PostgreSQL allocates temp_buffers lazily on first pg_temp access (0 bytes when
        # unused), so raise it early even when UNLOGGED scratch is available: trivial Circe
        # cohorts, raw SQL cohorts, or fallbacks still touch pg_temp and can exhaust an 8MB
        # local-buffer ring ("no empty local buffer available").
        target_tb_kb = max(8 * 1024, int(config.pg_target_temp_buffers_mb) * 1024)
        effective_tb_kb = profile.temp_buffers_kb
        if (
            not profile.pg_temp_touched
            and profile.temp_buffers_kb is not None
            and profile.temp_buffers_kb < target_tb_kb
        ):
            try:
                executor.execute(f"SET temp_buffers = '{int(config.pg_target_temp_buffers_mb)}MB'")
                effective_tb_kb = target_tb_kb
            except Exception as error:
                logger.debug("Skipping SET temp_buffers guardrail: %s", error)

        # On PG 17+, ReadStream look-ahead with high effective_io_concurrency can pin every
        # slot of a small temp_buffers ring (e.g. 8MB when pg_temp was already touched before
        # guardrails ran). Cap effective_io_concurrency conservatively only in that case.
        if (
            profile.server_version_num is not None
            and profile.server_version_num >= 170000
            and effective_tb_kb is not None
            and effective_tb_kb <= 32 * 1024
            and profile.effective_io_concurrency is not None
            and profile.effective_io_concurrency > 16
        ):
            try:
                executor.execute("SET effective_io_concurrency = 16")
                if not profile.owns_connection:
                    restore_sqls.append(
                        f"SET effective_io_concurrency = {int(profile.effective_io_concurrency)}"
                    )
            except Exception as error:
                logger.debug("Skipping SET effective_io_concurrency guardrail: %s", error)

        yield
    finally:
        for stmt in reversed(restore_sqls):
            try:
                executor.execute(stmt)
            except Exception as error:
                logger.debug("Ignoring PG GUC restore error (%s): %s", stmt, error)


def cleanup_orphans(
    executor: SqlExecutor,
    work_schema: str,
    *,
    min_age_seconds: int = 60,
    now_epoch: int | None = None,
) -> list[str]:
    """Safely drop orphaned ``sqlopt`` UNLOGGED scratch tables owned by the current user.

    Never drops tables whose creator session still holds its PostgreSQL advisory lock
    or any active table lock, nor tables younger than ``min_age_seconds``.
    """
    if executor.dialect != "postgresql":
        return []
    spec = dialect_spec("postgresql")
    if spec.is_temp_schema(work_schema):
        return []
    _, schema_name = spec.split_schema(work_schema)
    lit_schema = spec.literal(schema_name)

    try:
        candidates = executor.fetch_rows(
            "SELECT CAST(c.relname AS TEXT), CAST(d.description AS TEXT)\n"
            "FROM pg_catalog.pg_class c\n"
            "JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace\n"
            "LEFT JOIN pg_catalog.pg_description d\n"
            "  ON d.objoid = c.oid\n"
            " AND d.classoid = 'pg_catalog.pg_class'::regclass\n"
            " AND d.objsubid = 0\n"
            f"WHERE n.nspname = {lit_schema}\n"
            "  AND c.relpersistence = 'u'\n"
            "  AND c.relkind = 'r'\n"
            "  AND c.relname LIKE 'pso\\_%' ESCAPE '\\'\n"
            "  AND c.relowner = "
            "(SELECT oid FROM pg_catalog.pg_roles WHERE rolname = current_user)\n"
            "  AND NOT EXISTS (SELECT 1 FROM pg_catalog.pg_locks l WHERE l.relation = c.oid)"
        )
        lock_rows = executor.fetch_rows(
            "SELECT CAST(l.objid AS BIGINT)\n"
            "FROM pg_catalog.pg_locks l\n"
            "WHERE l.locktype = 'advisory'\n"
            f"  AND l.classid = {PG_ADVISORY_LOCK_NS}\n"
            "  AND l.objsubid = 2\n"
            "  AND l.granted"
        )
    except Exception as error:
        logger.debug("Skipping PostgreSQL orphan scan: %s", error)
        return []

    active_keys = {int(str(row[0])) for row in lock_rows if row and row[0] is not None}
    now_ts = int(time.time()) if now_epoch is None else int(now_epoch)
    dropped: list[str] = []

    for row in candidates:
        if not row or row[0] is None or row[1] is None:
            continue
        relname = str(row[0])
        desc = str(row[1])
        m = _COMMENT_RE.match(desc.strip())
        if m is None:
            continue
        sess_hex = m.group(1)
        created = int(m.group(2))
        if session_lock_key(sess_hex) in active_keys:
            continue
        if now_ts - created < min_age_seconds:
            continue
        ref = spec.qualify(work_schema, relname)
        try:
            executor.execute(f"DROP TABLE IF EXISTS {ref}")
            dropped.append(ref)
        except Exception as error:
            logger.debug("Ignoring orphan drop failure for %s: %s", ref, error)

    if dropped:
        logger.debug(
            "Cleaned %d orphaned sqlopt UNLOGGED table(s) in %s", len(dropped), work_schema
        )
    return dropped


class ScratchManager:
    """Unified dialect-aware manager for temporary, PG UNLOGGED, or work-schema scratch tables."""

    def __init__(
        self,
        executor: SqlExecutor,
        profile: SessionProfile,
        *,
        config: OptimizeConfig | None = None,
        bulk_loader: BulkLoader | None = None,
        session_hex: str | None = None,
    ) -> None:
        self._executor = executor
        self._profile = profile
        self._spec = dialect_spec(executor.dialect)
        self._config = config or OptimizeConfig()
        self._bulk_loader = bulk_loader
        self._session_hex = (session_hex or uuid.uuid4().hex)[:8]
        self._lock_key = session_lock_key(self._session_hex)
        self._lock_held = False
        self._targets: dict[str, ScratchTarget] = {}
        self._created_order: list[str] = []

        if not self._spec.has_temporary_tables and profile.work_schema is None:
            raise ScratchError(
                f"The {self._spec.name} dialect requires a work_schema.",
                "This platform has no session-scoped temporary tables, so intermediate "
                "tables are created in a writable schema and dropped afterwards.",
                "Pass work_schema=... to connect().",
                self._spec.name,
            )

    @property
    def uses_unlogged(self) -> bool:
        """Return whether this session uses PostgreSQL UNLOGGED scratch tables."""
        return (
            self._spec.name == "postgresql"
            and self._config.enabled
            and self._config.enable_unlogged
            and self._profile.can_use_unlogged
            and self._profile.work_schema is not None
            and not self._spec.is_temp_schema(self._profile.work_schema)
        )

    @property
    def session_hex(self) -> str:
        """Eight-character unique session tag."""
        return self._session_hex

    def allocate(self, logical: str) -> ScratchTarget:
        """Resolve or create a `ScratchTarget` descriptor for ``logical``."""
        existing = self._targets.get(logical)
        if existing is not None:
            return existing
        unlogged = self.uses_unlogged
        phys = make_scratch_name(
            self._session_hex,
            logical,
            dialect=self._spec.name,
            unlogged=unlogged,
        )
        ws = self._profile.work_schema
        if unlogged:
            assert ws is not None
            kind = "unlogged"
            ref = self._spec.qualify(ws, phys)
            schema = ws
        elif self._spec.has_temporary_tables:
            kind = "temp"
            ref = self._spec.temp_table_ref(phys, work_schema=ws)
            schema = None
        else:
            kind = "table"
            ref = self._spec.temp_table_ref(phys, work_schema=ws)
            schema = ws
        target = ScratchTarget(
            logical_name=logical,
            physical_name=phys,
            schema=schema,
            kind=kind,
            quoted_ref=ref,
        )
        self._targets[logical] = target
        return target

    def ref(self, logical: str) -> str:
        """Return the quoted SQL table reference for ``logical``."""
        return self.allocate(logical).quoted_ref

    def _run_maintenance(
        self,
        target: ScratchTarget,
        *,
        indexes: Sequence[tuple[str, ...]] = (),
        primary_key: Sequence[str] = (),
        already_analyzed: bool = False,
    ) -> None:
        if target.kind == "unlogged":
            comment_sql = self._spec.comment_table_sql(
                target.quoted_ref, make_pg_comment(self._session_hex)
            )
            if comment_sql is not None:
                try:
                    self._executor.execute(comment_sql)
                except Exception as error:
                    logger.debug("Skipping table comment on %s: %s", target.quoted_ref, error)

        if self._config.enabled and self._config.enable_indexes and self._spec.supports_indexes:
            if primary_key:
                pk_sql = self._spec.add_primary_key_sql(target.quoted_ref, primary_key)
                if pk_sql is not None:
                    self._executor.execute(pk_sql)
            for idx_i, cols in enumerate(indexes):
                idx_name = f"ix_{target.physical_name[:42]}_{idx_i}"
                idx_sql = self._spec.create_index_sql(idx_name, target.quoted_ref, cols)
                if idx_sql is not None:
                    self._executor.execute(idx_sql)

        did_vacuum = False
        if (
            self._spec.name == "postgresql"
            and self._spec.supports_vacuum_analyze
            and self._config.enabled
            and self._config.enable_vacuum_analyze
            and self._profile.autocommit
        ):
            vac_sql = self._spec.vacuum_analyze_sql(target.quoted_ref)
            if vac_sql is not None:
                try:
                    self._executor.execute(vac_sql)
                    did_vacuum = True
                except Exception as error:
                    logger.debug(
                        "VACUUM ANALYZE failed cleanly on %s: %s", target.quoted_ref, error
                    )

        if not did_vacuum and not already_analyzed:
            an_sql = self._spec.analyze_sql(target.quoted_ref)
            if an_sql is not None:
                self._executor.execute(an_sql)

    def create(
        self,
        logical: str,
        select_sql: str,
        *,
        indexes: Sequence[tuple[str, ...]] = (),
        primary_key: Sequence[str] = (),
        order_by: Sequence[str] | None = None,
    ) -> str:
        """Create a scratch table from ``select_sql``, index/maintain it, and return its ref."""
        target = self.allocate(logical)
        unlogged = target.kind == "unlogged"
        if self._spec.name != "databricks":
            self._executor.execute(
                self._spec.drop_scratch_table_sql(
                    target.physical_name,
                    work_schema=self._profile.work_schema,
                    unlogged=unlogged,
                )
            )
        eff_order = (
            order_by if (self._config.enabled and self._config.enable_duckdb_order_by) else None
        )
        ttl = int(time.time()) + 86400 if self._spec.name == "databricks" else None
        create_sql = self._spec.create_scratch_table_sql(
            target.physical_name,
            select_sql,
            work_schema=self._profile.work_schema,
            unlogged=unlogged,
            order_by=eff_order,
            ttl_epoch=ttl,
        )
        self._executor.execute(create_sql)
        if logical not in self._created_order:
            self._created_order.append(logical)
        auto_fn = getattr(self._executor, "auto_analyzed_create", None)
        already = (
            not indexes and not primary_key and callable(auto_fn) and bool(auto_fn(create_sql))
        )
        self._run_maintenance(
            target, indexes=indexes, primary_key=primary_key, already_analyzed=already
        )
        return target.quoted_ref

    def upload_bulk(
        self,
        logical: str,
        payload: object,
        *,
        columns_for_fallback: Sequence[tuple[str, str]] = (),
        rows_for_fallback: Sequence[Sequence[object]] = (),
        indexes: Sequence[tuple[str, ...]] = (),
        primary_key: Sequence[str] = (),
    ) -> str:
        """Upload in-memory table data using `BulkLoader` when available, else SQL."""
        target = self.allocate(logical)
        unlogged = target.kind == "unlogged"
        if self._spec.name != "databricks":
            self._executor.execute(
                self._spec.drop_scratch_table_sql(
                    target.physical_name,
                    work_schema=self._profile.work_schema,
                    unlogged=unlogged,
                )
            )
        handled = False
        if self._bulk_loader is not None:
            handled = bool(self._bulk_loader.ingest_into_target(target, payload))
        if not handled:
            return self.upload_rows(
                logical,
                columns_for_fallback,
                rows_for_fallback,
                indexes=indexes,
                primary_key=primary_key,
            )
        if logical not in self._created_order:
            self._created_order.append(logical)
        self._run_maintenance(target, indexes=indexes, primary_key=primary_key)
        return target.quoted_ref

    def upload_rows(
        self,
        logical: str,
        columns: Sequence[tuple[str, str]],
        rows: Sequence[Sequence[object]],
        *,
        chunk_size: int = 500,
        indexes: Sequence[tuple[str, ...]] = (),
        primary_key: Sequence[str] = (),
    ) -> str:
        """Create and populate a scratch table via pure-stdlib batched ``INSERT ... VALUES``."""
        target = self.allocate(logical)
        unlogged = target.kind == "unlogged"
        if self._spec.name != "databricks":
            self._executor.execute(
                self._spec.drop_scratch_table_sql(
                    target.physical_name,
                    work_schema=self._profile.work_schema,
                    unlogged=unlogged,
                )
            )
        self._executor.execute(
            self._spec.create_empty_scratch_table_sql(
                target.physical_name,
                columns,
                work_schema=self._profile.work_schema,
                unlogged=unlogged,
            )
        )
        if logical not in self._created_order:
            self._created_order.append(logical)
        if rows:
            quoted_cols = ", ".join(self._spec.quote(col) for col, _ in columns)
            for start in range(0, len(rows), chunk_size):
                chunk = rows[start : start + chunk_size]
                vals_sql = ",\n".join(
                    "(" + ", ".join(_format_literal(self._spec.name, v) for v in row) + ")"
                    for row in chunk
                )
                sql = f"INSERT INTO {target.quoted_ref} ({quoted_cols}) VALUES\n{vals_sql}"
                summary = (
                    f"INSERT INTO {target.quoted_ref} ({quoted_cols}) VALUES "
                    f"/* {len(chunk)} rows omitted */"
                )
                execute_redacted = getattr(self._executor, "execute_redacted", None)
                if callable(execute_redacted):
                    execute_redacted(sql, summary)
                else:
                    self._executor.execute(sql)
        self._run_maintenance(target, indexes=indexes, primary_key=primary_key)
        return target.quoted_ref

    def drop(self, logical: str) -> None:
        """Drop a scratch table and remove it from active tracking."""
        target = self.allocate(logical)
        unlogged = target.kind == "unlogged"
        try:
            self._executor.execute(
                self._spec.drop_scratch_table_sql(
                    target.physical_name,
                    work_schema=self._profile.work_schema,
                    unlogged=unlogged,
                )
            )
        finally:
            if logical in self._created_order:
                self._created_order.remove(logical)

    def __enter__(self) -> ScratchManager:
        if self.uses_unlogged and self._profile.probed:
            if self._profile.work_schema is not None:
                cleanup_orphans(
                    self._executor,
                    self._profile.work_schema,
                    min_age_seconds=self._config.orphan_min_age_seconds,
                )
            if not acquire_pg_session_lock(self._executor, self._lock_key):
                self._session_hex = uuid.uuid4().hex[:8]
                self._lock_key = session_lock_key(self._session_hex)
                self._lock_held = acquire_pg_session_lock(self._executor, self._lock_key)
            else:
                self._lock_held = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, traceback
        try:
            for logical in reversed(list(self._created_order)):
                try:
                    self.drop(logical)
                except Exception as cleanup_error:
                    if exc is not None:
                        logger.debug("Ignoring scratch cleanup error: %s", cleanup_error)
                    else:
                        raise
        finally:
            if self._lock_held:
                release_pg_session_lock(self._executor, self._lock_key)
                self._lock_held = False
