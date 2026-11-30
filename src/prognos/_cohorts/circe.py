"""Optional OHDSI CircePy cohort-generation adapter.

CircePy is imported lazily inside functions because importing ``circe`` pulls in Ibis
and dozens of modules (ADR 0006). Six public CircePy callables form the core contract:

- ``circe.api.cohort_expression_from_json``
- ``circe.api.build_cohort_query``
- ``circe.cohortdefinition.BuildExpressionQueryOptions``
- ``circe.sqlrender.render``
- ``circe.sqlrender.translate``
- ``circe.sqlrender.split_sql``

On ``ohdsi-circepy`` 0.3.0, ``import_circe()`` wraps ``translate`` with the temporary
accelerator in ``prognos._cohorts._fast_sqlrender`` (which reads CircePy's pattern
table and automatically delegates back to ``circe.sqlrender.translate`` once upstream
ships pre-tokenized ``search(..., tokens=...)`` or if any internal attribute changes).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from prognos._errors import CohortError, MissingDependencyError, message
from prognos._progress import progress_scope
from prognos._sqlopt.circe import execute_plan
from prognos._sqlopt.config import resolve_config
from prognos._sqlopt.dialects import dialect_spec
from prognos._sqlopt.errors import DialectError, SqlOptError
from prognos._sqlopt.executor import CallableExecutor
from prognos._sqlopt.lexer import (
    classify_statement,
    extract_created_tables,
    strip_comments,
    strip_comments_and_strings,
)
from prognos._sqlopt.pipeline import compile_circe_plan
from prognos._sqlopt.profile import probe_session_profile

if TYPE_CHECKING:
    from prognos._database import CdmDatabase

__all__ = [
    "CIRCE_DIALECTS",
    "GENERATED_COHORT_TABLE",
    "cohort_statements",
    "cohort_table_ddl",
    "definition_cohort_id",
    "definition_sha256",
    "ensure_generated_cohorts",
    "import_circe",
    "scoped_generated_cohorts",
    "validate_definition_cohorts",
]

logger = logging.getLogger("prognos")

GENERATED_COHORT_TABLE = "prognos_cohort"
"""The table name inside ``work_schema`` where prognos stores generated cohorts."""

CIRCE_DIALECTS: dict[str, str] = {
    "duckdb": "duckdb",
    "postgresql": "postgresql",
    "sqlserver": "sql server",
    "databricks": "spark",
}
"""Map from prognos dialect names to CircePy SqlRender dialect names."""

_COHORT_DDL = (
    "CREATE TABLE @target_database_schema.@target_cohort_table (\n"
    "  cohort_definition_id BIGINT NOT NULL,\n"
    "  subject_id BIGINT NOT NULL,\n"
    "  cohort_start_date DATE NOT NULL,\n"
    "  cohort_end_date DATE NOT NULL\n"
    ");"
)

_LEFTOVER_PARAM = re.compile(r"@[A-Za-z_]\w*")
_SESSION_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


class _BuildOptions(Protocol):
    generate_stats: bool


class _RenderFn(Protocol):
    def __call__(self, sql: str, **kwargs: object) -> str: ...


class _TranslateFn(Protocol):
    def __call__(
        self,
        sql: str,
        target_dialect: str,
        *,
        session_id: str | None = None,
        temp_emulation_schema: str | None = None,
    ) -> str: ...


@dataclass(frozen=True, slots=True)
class _CirceApi:
    """The six CircePy symbols prognos uses (ADR 0006)."""

    cohort_expression_from_json: Callable[[str], object]
    build_cohort_query: Callable[..., str]
    build_expression_query_options: Callable[[], _BuildOptions]
    render: _RenderFn
    translate: _TranslateFn
    split_sql: Callable[[str], Sequence[str]]


def import_circe() -> _CirceApi:
    """Lazily import the six CircePy callables, or raise `MissingDependencyError`.

    Raises:
        MissingDependencyError: If ``ohdsi-circepy`` is not installed.
    """
    try:
        from circe.api import build_cohort_query, cohort_expression_from_json
        from circe.cohortdefinition import BuildExpressionQueryOptions
        from circe.sqlrender import render, split_sql, translate
    except ImportError as error:
        raise MissingDependencyError(
            message(
                "Generating cohorts from definitions requires ohdsi-circepy.",
                f"The optional cohorts extra is not installed ({error}).",
                'Install it with: pip install "prognos[cohorts]"',
                "ohdsi-circepy",
            )
        ) from error
    from prognos._cohorts._fast_sqlrender import make_fast_translator

    return _CirceApi(
        cohort_expression_from_json=cohort_expression_from_json,
        build_cohort_query=build_cohort_query,
        build_expression_query_options=BuildExpressionQueryOptions,
        render=render,
        translate=make_fast_translator(translate, split_sql=split_sql),
        split_sql=split_sql,
    )


def _canonical_definition_bytes(definition: str) -> bytes:
    """Parse ``definition`` as a JSON object and return canonical UTF-8 bytes."""
    try:
        parsed = json.loads(definition)
    except (json.JSONDecodeError, TypeError) as error:
        raise CohortError(
            message(
                "The cohort definition is not valid JSON.",
                f"Circe cohort definitions must be JSON objects ({error}).",
                "Export the cohort definition from ATLAS as valid JSON.",
                str(definition)[:120],
            )
        ) from error
    if not isinstance(parsed, dict):
        raise CohortError(
            message(
                "The cohort definition must be a JSON object.",
                "A Circe cohort definition is a JSON object with criteria and concept sets.",
                "Export the cohort definition from ATLAS as JSON.",
                str(definition)[:120],
            )
        )
    return json.dumps(parsed, sort_keys=True).encode("utf-8")


def definition_sha256(definition: str) -> str:
    """Return the canonical SHA-256 hex digest of a Circe JSON cohort definition.

    Raises:
        CohortError: If ``definition`` is not a valid JSON object.
    """
    return hashlib.sha256(_canonical_definition_bytes(definition)).hexdigest()


def definition_cohort_id(definition: str) -> int:
    """Return a deterministic positive 31-bit integer id for a Circe JSON definition.

    Matches `prognos.Cohort.from_file`, mapping a zero hash to ``1``.

    Raises:
        CohortError: If ``definition`` is not a valid JSON object.
    """
    digest = hashlib.sha256(_canonical_definition_bytes(definition)).digest()
    value = int.from_bytes(digest[:4], "big") >> 1
    return value if value != 0 else 1


def _as_cohort_error(error: SqlOptError) -> CohortError:
    return CohortError(message(error.what, error.why, error.fix, error.got))


def _quote_ident_for_dialect(dialect: str, identifier: str) -> str:
    try:
        return dialect_spec(dialect).quote(identifier)
    except DialectError as error:
        raise _as_cohort_error(error) from error


def _validate_cohort_id(cohort_id: int) -> int:
    if isinstance(cohort_id, bool) or not isinstance(cohort_id, int) or cohort_id < 0:
        raise CohortError(
            message(
                f"Invalid cohort_id: {cohort_id!r}.",
                "cohort_definition_id must be a non-negative integer (not bool).",
                "Pass a non-negative integer cohort id.",
                cohort_id,
            )
        )
    return int(cohort_id)


def _validate_session_id(session_id: str | None) -> str | None:
    if session_id is None:
        return None
    if not isinstance(session_id, str) or not _SESSION_ID_RE.fullmatch(session_id):
        raise CohortError(
            message(
                f"Invalid session_id for cohort generation: {session_id!r}.",
                "Emulated temp-table prefixes must start with a letter and contain only ASCII "
                "letters, digits and underscores.",
                "Pass an alphanumeric session_id or omit it.",
                session_id,
            )
        )
    return session_id


def _quote_ident(dialect: str, identifier: str, *, field_name: str) -> str:
    _circe_dialect(dialect)
    try:
        return dialect_spec(dialect).validate_and_quote_ident(identifier, field_name=field_name)
    except DialectError as error:
        raise _as_cohort_error(error) from error


def _quote_schema(dialect: str, schema: str, *, field_name: str) -> str:
    _circe_dialect(dialect)
    try:
        return dialect_spec(dialect).validate_and_quote_schema(schema, field_name=field_name)
    except DialectError as error:
        raise _as_cohort_error(error) from error


def _strip_sql_comments_and_strings(sql: str) -> str:
    return strip_comments_and_strings(sql)


def _unquote_ref(ref: str) -> tuple[str, ...]:
    return dialect_spec("postgresql").unquote_ref(ref)


def _circe_dialect(dialect: str) -> str:
    mapped = CIRCE_DIALECTS.get(dialect)
    if mapped is not None:
        return mapped
    raise CohortError(
        message(
            f"Unsupported SQL dialect for cohort generation: {dialect!r}.",
            "Circe cohort SQL can only be translated for prognos' supported dialects.",
            f"Use one of: {', '.join(sorted(CIRCE_DIALECTS))}.",
            dialect,
        )
    )


def _finish_sql(
    circe: _CirceApi,
    sql: str,
    dialect: str,
    params: Mapping[str, object],
    *,
    temp_emulation_schema: str | None = None,
    session_id: str | None = None,
) -> list[str]:
    target_dialect = _circe_dialect(dialect)
    try:
        rendered = circe.render(sql, **params)
    except Exception as error:
        raise CohortError(
            message(
                "Circe failed to render the cohort SQL template.",
                f"SqlRender reported: {error}",
                "Check the schema names, cohort table name and cohort definition.",
                dict(params),
            )
        ) from error
    leftover = sorted(set(_LEFTOVER_PARAM.findall(_strip_sql_comments_and_strings(rendered))))
    if leftover:
        raise CohortError(
            message(
                "The rendered cohort SQL still has unrendered parameters.",
                f"Circe emitted template parameters that were not supplied: {', '.join(leftover)}.",
                "Check that the cohort definition does not require unsupported template options.",
                leftover,
            )
        )
    try:
        translated = circe.translate(
            rendered,
            target_dialect,
            session_id=session_id,
            temp_emulation_schema=temp_emulation_schema,
        )
        statements = circe.split_sql(translated)
    except Exception as error:
        raise CohortError(
            message(
                f"Circe failed to translate cohort SQL for dialect {dialect!r}.",
                f"SqlRender reported: {error}",
                "Check that the dialect and schema settings are valid for this database.",
                dialect,
            )
        ) from error
    cleaned: list[str] = []
    for statement in statements:
        stripped = statement.strip().rstrip(";").strip()
        if stripped:
            cleaned.append(stripped)
    return cleaned


def cohort_table_ddl(
    dialect: str,
    target_schema: str,
    cohort_table: str = GENERATED_COHORT_TABLE,
) -> list[str]:
    """Return translated DDL statements creating the four-column OMOP cohort table.

    Args:
        dialect: The prognos dialect name (``"duckdb"``, ``"postgresql"``, ``"sqlserver"``,
            or ``"databricks"``).
        target_schema: The schema where the cohort table is created (``work_schema``).
        cohort_table: The table name (default ``"prognos_cohort"``).

    Returns:
        SQL statements without trailing semicolons.

    Raises:
        MissingDependencyError: If ``ohdsi-circepy`` is not installed.
        CohortError: If identifiers are invalid or SQL rendering/translation fails.
    """
    quoted_schema = _quote_schema(dialect, target_schema, field_name="target_schema")
    quoted_table = _quote_ident(dialect, cohort_table, field_name="cohort_table")
    circe = import_circe()
    return _finish_sql(
        circe,
        _COHORT_DDL,
        dialect,
        {
            "target_database_schema": quoted_schema,
            "target_cohort_table": quoted_table,
        },
    )


def cohort_statements(
    definition: str,
    dialect: str,
    cdm_schema: str,
    target_schema: str,
    cohort_table: str,
    cohort_id: int,
    *,
    vocabulary_schema: str | None = None,
    temp_emulation_schema: str | None = None,
    session_id: str | None = None,
) -> list[str]:
    """Compile a Circe cohort JSON definition into translated SQL statements.

    Args:
        definition: OHDSI Circe cohort definition JSON text.
        dialect: The prognos dialect name.
        cdm_schema: The schema containing the CDM tables.
        target_schema: The writable schema containing ``cohort_table``.
        cohort_table: The target cohort table name.
        cohort_id: The ``cohort_definition_id`` to write.
        vocabulary_schema: Vocabulary schema; defaults to ``cdm_schema``.
        temp_emulation_schema: Schema for emulated temp tables on platforms without
            session temporary tables (such as Databricks).
        session_id: Unique per-run prefix for emulated temp tables.

    Returns:
        Ordered SQL statements without trailing semicolons.

    Raises:
        MissingDependencyError: If ``ohdsi-circepy`` is not installed.
        CohortError: If the definition or identifiers are invalid, has unrendered
            parameters, or fails translation.
    """
    validated_id = _validate_cohort_id(cohort_id)
    quoted_cdm = _quote_schema(dialect, cdm_schema, field_name="cdm_schema")
    quoted_vocab = (
        _quote_schema(dialect, vocabulary_schema, field_name="vocabulary_schema")
        if vocabulary_schema is not None
        else quoted_cdm
    )
    quoted_target = _quote_schema(dialect, target_schema, field_name="target_schema")
    quoted_table = _quote_ident(dialect, cohort_table, field_name="cohort_table")
    quoted_temp = (
        _quote_schema(dialect, temp_emulation_schema, field_name="temp_emulation_schema")
        if temp_emulation_schema is not None
        else None
    )
    validated_session = _validate_session_id(session_id)

    circe = import_circe()
    _canonical_definition_bytes(definition)
    try:
        expression = circe.cohort_expression_from_json(definition)
        options = circe.build_expression_query_options()
        options.generate_stats = False
        template_sql = circe.build_cohort_query(expression, options)
    except Exception as error:
        raise CohortError(
            message(
                "The cohort definition could not be compiled by Circe.",
                f"Circe failed to parse or build SQL from the JSON definition: {error}",
                "Export a valid Circe cohort definition JSON from ATLAS and check its criteria.",
                definition[:120],
            )
        ) from error
    params: dict[str, object] = {
        "cdm_database_schema": quoted_cdm,
        "vocabulary_database_schema": quoted_vocab,
        "target_database_schema": quoted_target,
        "results_database_schema": quoted_target,
        "target_cohort_table": quoted_table,
        "target_cohort_id": validated_id,
    }
    return _finish_sql(
        circe,
        template_sql,
        dialect,
        params,
        temp_emulation_schema=quoted_temp,
        session_id=validated_session,
    )


def _strip_sql_comments(sql: str) -> str:
    """Strip ``--`` line and ``/* ... */`` block comments while preserving string literals."""
    return strip_comments(sql)


def _statement_temp_tables(
    statement: str,
    *,
    temp_emulation_schema: str | None,
    session_id: str | None,
    target_table: str,
) -> list[str]:
    """Return temp or emulated table references created by ``statement``."""
    return extract_created_tables(
        statement,
        dialect="postgresql",
        temp_emulation_schema=temp_emulation_schema,
        session_id=session_id,
        target_table=target_table,
    )


def _drop_temp_sql(ref: str, dialect: str) -> str:
    """Return a safe ``DROP TABLE IF EXISTS`` statement for a temp/emulated table."""
    return dialect_spec(dialect).drop_table_ref_sql(ref)


def validate_definition_cohorts(
    cdm: CdmDatabase,
    cohorts: Sequence[tuple[int, str]],
) -> tuple[str, dict[int, tuple[str, str]]]:
    """Validate ``work_schema``, cohort ids, definition uniqueness, and CircePy availability.

    Returns ``(work_schema, requested)`` where ``requested`` maps ``cohort_id`` to
    ``(definition_json, sha256_hex)``.
    """
    work_schema = cdm.work_schema
    if work_schema is None:
        raise CohortError(
            message(
                "Generating cohorts from definitions requires a work_schema.",
                "prognos writes generated cohorts into work_schema so it "
                "never modifies the site's existing cohort table.",
                "Pass work_schema=... to connect(), or map the cohort to an existing local "
                "cohort id.",
                cdm,
            )
        )
    requested: dict[int, tuple[str, str]] = {}
    for cohort_id, definition in cohorts:
        cid = _validate_cohort_id(cohort_id)
        def_sha = definition_sha256(definition)
        previous = requested.get(cid)
        if previous is not None and previous[1] != def_sha:
            raise CohortError(
                message(
                    f"Two different cohort definitions share cohort id {cid}.",
                    "Each generated cohort is stored under its cohort_definition_id, "
                    "so two different definitions cannot use the same id at once.",
                    "Assign each definition cohort a distinct id, or omit id so prognos "
                    "derives one from each definition.",
                    cid,
                )
            )
        requested[cid] = (definition, def_sha)
    # Import CircePy up front so missing optional dependencies fail before touching the DB.
    import_circe()
    return work_schema, requested


_PSO_PREFIX_RE = re.compile(r"^pso_[0-9a-f]{8}_", re.IGNORECASE)
_EPHEM_COHORT_RE = re.compile(r"^pgsc_[0-9a-f]{8}_cohort$", re.IGNORECASE)


def _clean_step_target(ref: str, *, dialect: str, session_id: str | None) -> str:
    """Extract a concise human-readable table name from a SQL table reference."""
    parts = dialect_spec(dialect).unquote_ref(ref)
    name = parts[-1] if parts else ref
    name = name.lstrip("#")
    if session_id and name.lower().startswith(session_id.lower()):
        name = name[len(session_id) :]
    name = _PSO_PREFIX_RE.sub("", name)
    if _EPHEM_COHORT_RE.match(name):
        return "cohort"
    return name.lower()


def _progress_step_label(
    sql: str,
    raw_label: str,
    *,
    dialect: str,
    session_id: str | None,
) -> str:
    """Format a Circe plan step into a concise human-readable progress label."""
    info = classify_statement(sql)
    target = (
        _clean_step_target(info.target_ref, dialect=dialect, session_id=session_id)
        if info.target_ref is not None
        else ""
    )
    kind = info.kind
    if kind in (
        "create_temp",
        "create_table",
        "create_unlogged",
        "create_temp_view",
        "create_view",
    ):
        return target or "create table"
    if kind == "insert":
        return f"insert {target}" if target else "insert"
    if kind == "delete":
        return f"delete {target}" if target else "delete"
    if kind in ("drop", "drop_view", "truncate"):
        return f"cleanup {target}" if target else "cleanup"
    if kind in ("analyze", "vacuum_analyze"):
        return f"analyze {target}" if target else "analyze"
    if raw_label.startswith(("index:", "pk:")):
        return f"index {target}" if target else "index"
    if raw_label.startswith(("raw:", "stmt:")):
        return ""
    return raw_label


def _execute_circe_cohorts(
    cdm: CdmDatabase,
    pending: Sequence[tuple[int, str, str]],
    *,
    work_schema: str,
    target_table: str,
    person_scope_table: str | None = None,
    person_scope_rows: int | None = None,
    record_cache: bool,
) -> None:
    """Compile and execute Circe cohort definitions into ``work_schema.target_table``."""
    adapter = cdm._adapter
    dialect = adapter.dialect
    optimize_flag = bool(getattr(cdm, "_optimize", True))
    owns_flag = bool(getattr(cdm, "_owns", True))
    cfg = resolve_config(optimize=optimize_flag)

    def _fetch_rows(sql: str) -> Sequence[tuple[object, ...]]:
        table = adapter.fetch_arrow(sql)
        if table.num_rows == 0 or table.num_columns == 0:
            return ()
        cols = [table.column(i).to_pylist() for i in range(table.num_columns)]
        return [tuple(col[row_i] for col in cols) for row_i in range(table.num_rows)]

    executor = CallableExecutor(dialect.name, adapter.execute, _fetch_rows)
    profile = getattr(cdm, "_sqlopt_profile", None)
    if profile is None and cfg.enabled:
        profile = probe_session_profile(
            executor,
            work_schema=work_schema,
            owns_connection=owns_flag,
            config=cfg,
        )
        if hasattr(cdm, "_sqlopt_profile"):
            cdm._sqlopt_profile = profile

    scope_desc = " (person-scoped)" if person_scope_table is not None else ""
    for cid, definition, def_sha in pending:
        if dialect.has_temporary_tables:
            temp_emulation_schema: str | None = None
            session_id: str | None = None
        else:
            temp_emulation_schema = work_schema
            session_id = f"pg{uuid.uuid4().hex[:6]}"
        statements = cohort_statements(
            definition,
            dialect.name,
            cdm.cdm_schema,
            work_schema,
            target_table,
            cid,
            vocabulary_schema=cdm.cdm_schema,
            temp_emulation_schema=temp_emulation_schema,
            session_id=session_id,
        )
        try:
            plan = compile_circe_plan(
                statements,
                dialect=dialect.name,
                cdm_schema=cdm.cdm_schema,
                vocabulary_schema=cdm.cdm_schema,
                target_schema=work_schema,
                cohort_table=target_table,
                definition_json=definition,
                profile=profile,
                config=cfg,
                databricks_session_id=session_id,
                person_scope_table=person_scope_table,
                person_scope_rows=person_scope_rows,
            )
        except SqlOptError as error:
            raise _as_cohort_error(error) from error
        n_steps = len(plan.steps)
        logger.info(
            "Generating cohort %d%s on %s (%d steps)", cid, scope_desc, dialect.name, n_steps
        )
        with progress_scope(f"Generating cohort {cid} [1/{max(n_steps, 1)}]") as prog:

            def _on_step(
                step_idx: int,
                total_steps: int,
                label: str,
                phase: str,
                _wall_s: float | None,
                *,
                _cid: int = cid,
                _sid: str | None = session_id,
                _steps: Sequence[object] = plan.steps,
                _dialect: str = dialect.name,
            ) -> None:
                if phase != "start":
                    return
                step_sql = str(getattr(_steps[step_idx], "sql", ""))
                short = _progress_step_label(
                    step_sql,
                    label,
                    dialect=_dialect,
                    session_id=_sid,
                )
                suffix = f" {short}" if short else ""
                prog.update(f"Cohort {_cid} [{step_idx + 1}/{total_steps}]{suffix}")

            report = execute_plan(executor, plan, profile=profile, config=cfg, on_step=_on_step)
        logger.info("Generated cohort %d in %.1fs", cid, report.total_wall_s)
        if report.applied_passes:
            logger.debug(
                "sqlopt cohort_id=%d dialect=%s mode=%s passes=%s wall=%.3fs",
                cid,
                report.dialect,
                report.storage_mode,
                ",".join(report.applied_passes),
                report.total_wall_s,
            )
        if record_cache:
            cdm._generated_cohorts[cid] = def_sha


def ensure_generated_cohorts(
    cdm: CdmDatabase,
    cohorts: Sequence[tuple[int, str]],
) -> str:
    """Generate definition cohorts into ``cdm.work_schema.prognos_cohort`` if needed.

    Generated cohorts are always written into ``work_schema.prognos_cohort`` and never
    into the site's existing ``cdm.cohort_table`` (ADR 0006). Results are tracked on
    ``cdm._generated_cohorts`` for the lifetime of the database session so identical
    definitions are not regenerated twice, while a new definition for the same cohort id
    triggers regeneration. If any statement fails, temporary or emulated tables created
    during the run are cleaned up on a best-effort basis.

    Args:
        cdm: The open CDM database.
        cohorts: Pairs of ``(cohort_id, definition_json)`` to ensure exist.

    Returns:
        The dialect-qualified SQL reference for ``work_schema.prognos_cohort``, or ``""``
        when ``cohorts`` is empty.

    Raises:
        CohortError: If ``cdm.work_schema`` is ``None``, two conflicting definitions share
            one id, or a cohort definition or identifier is invalid.
        MissingDependencyError: If ``ohdsi-circepy`` is not installed.
        DatabaseError: If a generated SQL statement fails on the database.
    """
    if not cohorts:
        return ""
    work_schema, requested = validate_definition_cohorts(cdm, cohorts)
    adapter = cdm._adapter
    dialect = adapter.dialect
    qualified_target = dialect.qualify(work_schema, GENERATED_COHORT_TABLE)
    pending = [
        (cid, definition, def_sha)
        for cid, (definition, def_sha) in requested.items()
        if cdm._generated_cohorts.get(cid) != def_sha
    ]
    if not pending:
        return qualified_target

    if not adapter.table_exists(work_schema, GENERATED_COHORT_TABLE):
        for stmt in cohort_table_ddl(dialect.name, work_schema, GENERATED_COHORT_TABLE):
            adapter.execute(stmt)

    _execute_circe_cohorts(
        cdm,
        pending,
        work_schema=work_schema,
        target_table=GENERATED_COHORT_TABLE,
        record_cache=True,
    )
    return qualified_target


@contextmanager
def scoped_generated_cohorts(
    cdm: CdmDatabase,
    cohorts: Sequence[tuple[int, str]],
    *,
    person_scope_table: str,
    person_scope_rows: int | None = None,
) -> Generator[str, None, None]:
    """Generate definition cohorts restricted to ``person_scope_table`` into an ephemeral table.

    Unlike `ensure_generated_cohorts`, rows are written to a fresh per-call table in
    ``cdm.work_schema`` and dropped when the context exits, leaving
    ``work_schema.prognos_cohort`` and ``cdm._generated_cohorts`` untouched so scoped
    results can never leak across analyses with different target cohorts.

    Args:
        cdm: The open CDM database.
        cohorts: Pairs of ``(cohort_id, definition_json)`` to generate.
        person_scope_table: Dialect-qualified SQL reference of a table/view with unique
            ``person_id`` values.
        person_scope_rows: Optional cardinality hint for ``person_scope_table``.

    Yields:
        The dialect-qualified SQL reference of the ephemeral cohort table, or ``""`` when
        ``cohorts`` is empty.
    """
    if not cohorts:
        yield ""
        return
    work_schema, requested = validate_definition_cohorts(cdm, cohorts)
    adapter = cdm._adapter
    dialect = adapter.dialect
    ephem_table = f"pgsc_{uuid.uuid4().hex[:8]}_cohort"
    qualified_ephem = dialect.qualify(work_schema, ephem_table)
    drop_sql = dialect_spec(dialect.name).drop_table_ref_sql(qualified_ephem)
    pending = [(cid, definition, def_sha) for cid, (definition, def_sha) in requested.items()]

    created = False
    try:
        for stmt in cohort_table_ddl(dialect.name, work_schema, ephem_table):
            adapter.execute(stmt)
        created = True
        _execute_circe_cohorts(
            cdm,
            pending,
            work_schema=work_schema,
            target_table=ephem_table,
            person_scope_table=person_scope_table,
            person_scope_rows=person_scope_rows,
            record_cache=False,
        )
        yield qualified_ephem
    finally:
        if created:
            try:
                adapter.execute(drop_sql)
            except Exception as cleanup_error:
                logger.debug(
                    "Ignoring ephemeral scoped cohort table drop error for %s: %s",
                    qualified_ephem,
                    cleanup_error,
                )
