"""Eunomia: a small synthetic CDM, built once into a DuckDB file in the user cache.

The data is the Eunomia GiBleed dataset (CSV files in a zip). Like R's Eunomia, the
environment variable ``EUNOMIA_DATA_FOLDER`` names the folder where the zip is looked for
and stored, so offline machines need no download. The built database has the four
cohorts of R's ``Eunomia::createCohorts`` in ``main.cohort``.
"""

from __future__ import annotations

import csv
import logging
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Literal, Protocol

from prognos._db.connection import import_duckdb
from prognos._engine.cache import user_cache_dir
from prognos._errors import DatabaseError, message

__all__ = ["COHORT_SQL", "CdmType", "cdm_column_type", "copy_to_postgresql", "eunomia_database"]

logger = logging.getLogger("prognos")

_BUILD_VERSION = 1
_URLS = {
    "GiBleed": "https://raw.githubusercontent.com/OHDSI/EunomiaDatasets/main/datasets/GiBleed/"
    "GiBleed_5.3.zip",
}
_TEXT_COLUMNS = ("concept_code", "concept_name", "concept_synonym_name")
_TEXT_SUFFIXES = ("_source_value", "_reason", "_value_as_string", "_name")

COHORT_SQL = """DROP TABLE IF EXISTS main.cohort;

CREATE TABLE main.cohort (
  cohort_definition_id INTEGER,
  subject_id BIGINT,
  cohort_start_date DATE,
  cohort_end_date DATE
);

-- celecoxib
INSERT INTO main.cohort
SELECT CAST(1 AS INTEGER), person_id, drug_era_start_date, drug_era_end_date
FROM main.drug_era
WHERE drug_concept_id = 1118084;

-- diclofenac
INSERT INTO main.cohort
SELECT CAST(2 AS INTEGER), person_id, drug_era_start_date, drug_era_end_date
FROM main.drug_era
WHERE drug_concept_id = 1124300;

-- gastrointestinal haemorrhage
INSERT INTO main.cohort
SELECT CAST(3 AS INTEGER),
  condition_occurrence.person_id,
  condition_start_date,
  COALESCE(condition_end_date, CAST(condition_start_date AS DATE) + 1)
FROM main.condition_occurrence
WHERE condition_concept_id IN (
  SELECT descendant_concept_id
  FROM main.concept_ancestor
  WHERE ancestor_concept_id = 192671
);

-- NSAIDs
INSERT INTO main.cohort
SELECT CAST(4 AS INTEGER),
  person_id,
  MIN(drug_exposure_start_date),
  MIN(drug_exposure_end_date)
FROM main.drug_exposure
INNER JOIN main.concept_ancestor
  ON drug_concept_id = descendant_concept_id
WHERE ancestor_concept_id IN (1118084, 1124300)
GROUP BY person_id;
"""
"""R Eunomia's ``CreateCohortTable.sql`` (version 2.1.0; OHDSI/Eunomia, Copyright Observational
Health Data Sciences and Informatics, Apache License 2.0), ported from SQLite to DuckDB."""


def _data_folder() -> Path:
    folder = os.environ.get("EUNOMIA_DATA_FOLDER")
    if folder:
        return Path(folder).expanduser()
    return user_cache_dir() / "eunomia"


def _zip_file(dataset: str) -> Path:
    if dataset not in _URLS:
        raise DatabaseError(
            message(
                "Unknown Eunomia dataset.",
                "prognos builds the GiBleed dataset only.",
                "Pass dataset='GiBleed'.",
                dataset,
            )
        )
    folder = _data_folder()
    path = folder / f"{dataset}_5.3.zip"
    if path.is_file():
        return path
    url = _URLS[dataset]
    logger.info("Downloading Eunomia %s from %s", dataset, url)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        handle, partial = tempfile.mkstemp(suffix=".partial", dir=folder)
        os.close(handle)
        try:
            with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as out:
                shutil.copyfileobj(response, out)
            try:
                os.replace(partial, path)
            except OSError:
                if not path.is_file():
                    raise
        finally:
            if os.path.exists(partial):
                os.remove(partial)
    except OSError as error:
        raise DatabaseError(
            message(
                f"The Eunomia {dataset} data could not be downloaded.",
                f"The download failed: {error}",
                f"Download {url} by hand and set EUNOMIA_DATA_FOLDER to its folder.",
                url,
            )
        ) from error
    return path


def _column_sql(column: str) -> str:
    name = column.lower()
    quoted = '"' + column.replace('"', '""') + '"'
    if name.endswith("_date"):
        expression = f"TRY_CAST({quoted} AS DATE)"
    elif name.endswith("_datetime"):
        expression = f"TRY_CAST({quoted} AS TIMESTAMP)"
    elif name.endswith("_concept_id") or name == "person_id":
        expression = f"TRY_CAST({quoted} AS BIGINT)"
    else:
        expression = quoted
    return f'{expression} AS "{name}"'


def _is_text(column: str) -> bool:
    name = column.lower()
    return name in _TEXT_COLUMNS or name.endswith(_TEXT_SUFFIXES)


class _Executable(Protocol):
    def execute(self, sql: str) -> object: ...


def _load(connection: _Executable, csv_path: Path) -> None:
    with open(csv_path, newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle), [])
    if not header:
        return
    table = csv_path.stem.lower()
    types = ", ".join(f"'{c}': 'VARCHAR'" for c in header if _is_text(c))
    path = str(csv_path).replace("'", "''")
    select = ", ".join(_column_sql(c) for c in header)
    types_arg = f", types = {{{types}}}" if types else ""
    sql = (
        f"CREATE TABLE main.\"{table}\" AS SELECT {select} FROM read_csv('{path}', "
        f"header = true, sample_size = -1{types_arg})"
    )
    logger.debug("SQL (duckdb):\n%s", sql)
    connection.execute(sql)


def _build(zip_path: Path, target: Path) -> None:
    duckdb = import_duckdb()
    with tempfile.TemporaryDirectory(prefix="prognos-eunomia-csv-") as work:
        work_path = Path(work)
        with zipfile.ZipFile(zip_path) as archive:
            members = [
                m
                for m in archive.namelist()
                if m.lower().endswith(".csv") and not m.startswith("__MACOSX")
            ]
            csv_files: list[Path] = []
            for member in members:
                out = work_path / Path(member).name
                with archive.open(member) as source, open(out, "wb") as sink:
                    shutil.copyfileobj(source, sink)
                csv_files.append(out)
        connection = duckdb.connect(str(target))
        try:
            for csv_path in sorted(csv_files):
                _load(connection, csv_path)
            for statement in COHORT_SQL.split(";"):
                if statement.strip():
                    logger.debug("SQL (duckdb):\n%s", statement.strip())
                    connection.execute(statement)
            connection.execute("CHECKPOINT")
        finally:
            connection.close()


def eunomia_database(dataset: str) -> Path:
    """Return the path of the built Eunomia database, building it on first use.

    Raises:
        DatabaseError: If the data cannot be found or downloaded.
    """
    folder = user_cache_dir() / "eunomia"
    target = folder / f"{dataset}_5.3_prognos{_BUILD_VERSION}.duckdb"
    if target.is_file():
        return target
    zip_path = _zip_file(dataset)
    folder.mkdir(parents=True, exist_ok=True)
    handle, partial = tempfile.mkstemp(suffix=".duckdb", dir=folder)
    os.close(handle)
    os.remove(partial)
    try:
        _build(zip_path, Path(partial))
        try:
            os.replace(partial, target)
        except OSError:
            if not target.is_file():
                raise
    finally:
        for leftover in (partial, partial + ".wal"):
            if os.path.exists(leftover):
                os.remove(leftover)
    return target


CdmType = Literal["integer", "bigint", "numeric", "date", "timestamp", "text"]

_CDM_NUMERIC = frozenset(
    {
        ("drug_exposure", "quantity"),
        ("measurement", "value_as_number"),
        ("measurement", "range_low"),
        ("measurement", "range_high"),
        ("observation", "value_as_number"),
        ("specimen", "quantity"),
        ("dose_era", "dose_value"),
        ("drug_strength", "amount_value"),
        ("drug_strength", "numerator_value"),
        ("drug_strength", "denominator_value"),
        ("metadata", "value_as_number"),
        ("cohort_attribute", "value_as_number"),
    }
)
_CDM_TEXT_IDS = frozenset(
    {
        "vocabulary_id",
        "domain_id",
        "concept_class_id",
        "relationship_id",
        "reverse_relationship_id",
        "source_vocabulary_id",
        "target_vocabulary_id",
        "cost_domain_id",
        "unique_device_id",
        "specimen_source_id",
    }
)
_CDM_INTEGERS = frozenset(
    {
        "year_of_birth",
        "month_of_birth",
        "day_of_birth",
        "refills",
        "days_supply",
        "quantity",
        "gap_days",
        "condition_occurrence_count",
        "drug_exposure_count",
        "dose_era_count",
        "min_levels_of_separation",
        "max_levels_of_separation",
        "box_size",
    }
)
_COHORT_TYPES: dict[str, CdmType] = {
    "cohort_definition_id": "bigint",
    "subject_id": "bigint",
    "cohort_start_date": "date",
    "cohort_end_date": "date",
}


def cdm_column_type(table: str, column: str) -> CdmType:
    """Return the type that the OMOP CDM 5.3 PostgreSQL DDL gives a column.

    Checked against ``OMOPCDM_postgresql_5.3_ddl.sql`` of the CommonDataModel package:
    every column of its 37 tables gets the DDL's type.

    The DDL's ``float`` columns are ``NUMERIC``, identifiers are 32-bit integers, and
    the cohort table follows OHDSI's CohortGenerator (64-bit ids). Columns the DDL does
    not name are text.
    """
    table, column = table.lower(), column.lower()
    if table == "cohort":
        return _COHORT_TYPES.get(column, "text")
    if (table, column) in _CDM_NUMERIC or (
        table == "cost" and column.startswith(("total_", "paid_", "amount_"))
    ):
        return "numeric"
    if column.endswith("_datetime"):
        return "timestamp"
    if column.endswith("_date"):
        return "date"
    if column in _CDM_TEXT_IDS:
        return "text"
    if column.endswith(("_id", "_id_1", "_id_2")) or column in _CDM_INTEGERS:
        return "integer"
    return "text"


_LOAD_LOCK = 0x70726F676E6F73  # pg_advisory_lock key: "prognos" in ASCII
_STAGING = "prognos_eunomia_load"


def copy_to_postgresql(
    connection: Any,  # noqa: ANN401
    *,
    cdm_schema: str = "cdm",
    cohort_schema: str = "results",
    source: Path | None = None,
    force: bool = False,
) -> bool:
    """Copy prognos' Eunomia database into PostgreSQL, for tests and tutorials.

    The CDM tables go to ``cdm_schema`` and the cohort table to ``cohort_schema``, each
    created with the column types of the CDM's PostgreSQL DDL (dates as ``DATE``,
    measurement values as ``NUMERIC``), analysed, and indexed on ``person_id`` (on
    ``subject_id``, ``descendant_concept_id`` or ``concept_id`` where it has none). Only the
    tables of Eunomia are replaced; other tables in the schemas are left alone. The copy
    is skipped when both schemas already hold this build of Eunomia (recorded as a
    schema comment), so calling it again is cheap.

    Args:
        connection: An ADBC DB-API connection to PostgreSQL in autocommit mode.
        cdm_schema: The schema for the CDM tables.
        cohort_schema: The schema for the cohort table with the four Eunomia cohorts.
        source: The DuckDB file to copy; defaults to the built GiBleed database.
        force: Copy even if the schemas already hold this build.

    Returns:
        ``True`` if the tables were copied, ``False`` if they were already there.
    """
    from prognos._db.connection import duckdb_relation_to_arrow
    from prognos._db.dialect import PostgresDialect

    if source is None:
        source = eunomia_database("GiBleed")
    d = PostgresDialect()
    marker = f"prognos Eunomia {source.name}"
    schemas = list(dict.fromkeys([cdm_schema, cohort_schema]))

    def run(sql: str) -> list[tuple[Any, ...]]:
        logger.debug("SQL (postgresql):\n%s", sql)
        cursor = connection.cursor()
        try:
            cursor.execute(sql)
            rows: list[tuple[Any, ...]] = cursor.fetchall() if cursor.description else []
        finally:
            cursor.close()
        return rows

    def loaded() -> bool:
        for schema in schemas:
            rows = run(
                "SELECT obj_description(oid, 'pg_namespace') FROM pg_namespace "
                f"WHERE nspname = {d.literal(schema)}"
            )
            if not rows or rows[0][0] != marker:
                return False
        return True

    if not force and loaded():
        return False
    run(f"SELECT pg_advisory_lock({_LOAD_LOCK})")
    try:
        if not force and loaded():
            return False
        duckdb = import_duckdb()
        source_connection = duckdb.connect(str(source), read_only=True)
        try:
            tables = [
                row[0]
                for row in source_connection.execute(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'main' ORDER BY table_name"
                ).fetchall()
            ]
            for schema in schemas:
                run(f"CREATE SCHEMA IF NOT EXISTS {d.quote(schema)}")
            for table in tables:
                schema = cohort_schema if table == "cohort" else cdm_schema
                data = duckdb_relation_to_arrow(
                    source_connection.sql(f'SELECT * FROM main."{table}"')
                )
                _copy_table(run, connection, d, schema, table, data)
        finally:
            source_connection.close()
        for schema in schemas:
            run(f"COMMENT ON SCHEMA {d.quote(schema)} IS {d.literal(marker)}")
    finally:
        run(f"SELECT pg_advisory_unlock({_LOAD_LOCK})")
    return True


def _copy_table(
    run: Any,  # noqa: ANN401
    connection: Any,  # noqa: ANN401
    d: Any,  # noqa: ANN401
    schema: str,
    table: str,
    data: Any,  # noqa: ANN401
) -> None:
    """Create one CDM table with its DDL types and fill it from an Arrow table."""
    target = d.qualify(schema, table)
    columns = [(name, cdm_column_type(table, name)) for name in data.schema.names]
    run(f"DROP TABLE IF EXISTS {target}")
    run(
        f"CREATE TABLE {target} (\n  "
        + ",\n  ".join(f"{d.quote(name)} {kind.upper()}" for name, kind in columns)
        + "\n)"
    )
    run(d.drop_table(_STAGING))
    cursor = connection.cursor()
    try:
        cursor.adbc_ingest(_STAGING, data, mode="create", temporary=True)
    finally:
        cursor.close()
    run(
        f"INSERT INTO {target}\nSELECT "
        + ", ".join(f"CAST({d.quote(name)} AS {kind.upper()})" for name, kind in columns)
        + f"\nFROM pg_temp.{d.quote(_STAGING)}"
    )
    run(d.drop_table(_STAGING))
    names = {name for name, _ in columns}
    for column in ("person_id", "subject_id", "descendant_concept_id", "concept_id"):
        if column in names:
            run(f"CREATE INDEX ON {target} ({d.quote(column)})")
            break
    run(f"ANALYZE {target}")
