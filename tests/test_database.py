"""connect, CdmDatabase, the DuckDB adapter and eunomia."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import prognos as pg
from prognos._db.connection import DuckDBAdapter, duckdb_relation_to_arrow
from prognos._db.dialect import DuckDBDialect, PostgresDialect, dialect_for
from prognos._errors import CohortError, DatabaseError, MissingDependencyError

from .conftest import FIXTURES


def test_eunomia_has_the_cohorts_of_r_eunomia(cdm: pg.CdmDatabase) -> None:
    ours = cdm._adapter.fetch_arrow(
        "SELECT cohort_definition_id, subject_id, cohort_start_date, cohort_end_date FROM cohort"
    )
    r = pq.read_table(FIXTURES / "cohort_table.parquet")
    expected = sorted(
        (
            int(row["cohortDefinitionId"]),
            int(row["subjectId"]),
            row["cohortStartDate"],
            row["cohortEndDate"],
        )
        for row in r.to_pylist()
    )
    assert sorted(tuple(row.values()) for row in ours.to_pylist()) == expected


def test_eunomia_reads_its_source_from_cdm_source(cdm: pg.CdmDatabase) -> None:
    source = cdm.source
    assert source.dialect == "duckdb"
    assert source.cdm_source_name == "Synthea synthetic health database"
    assert source.name == source.cdm_source_name
    assert source.cdm_version is not None
    assert (cdm.cdm_schema, cdm.cohort_schema, cdm.cohort_table) == ("main", "main", "cohort")


def test_eunomia_copies_are_private(eunomia_file: Path) -> None:
    with pg.eunomia() as first, pg.eunomia() as second:
        first._adapter.execute("CREATE TABLE main.scratch AS SELECT 1 AS x")
        with pytest.raises(DatabaseError):
            second._adapter.fetch_arrow("SELECT * FROM main.scratch")


def test_eunomia_copy_is_removed_on_close(eunomia_file: Path) -> None:
    database = pg.eunomia()
    path = Path(database._adapter._connection.execute("PRAGMA database_list").fetchall()[0][2])  # type: ignore[attr-defined]
    assert path.is_file()
    database.close()
    assert not path.exists()


def test_cohort_counts_counts_entries_and_reports_zero_for_missing(cdm: pg.CdmDatabase) -> None:
    counts = cdm.cohort_counts([pg.Cohort(1), pg.Cohort(3), pg.Cohort(99)])
    assert counts == {1: 1844, 3: 479, 99: 0}


def test_cohort_counts_raises_for_cohort_without_id(cdm: pg.CdmDatabase) -> None:
    with pytest.raises(CohortError):
        cdm.cohort_counts([pg.Cohort(name="x", definition="{}")])


def test_connect_opens_a_duckdb_file_and_closes_it(eunomia_file: Path, tmp_path: Path) -> None:
    path = tmp_path / "cdm.duckdb"
    shutil.copyfile(eunomia_file, path)
    with pg.connect(path, name="local") as database:
        assert database.source.name == "local"
        assert database.work_schema is None
        assert database.cohort_counts([pg.Cohort(4)])[4] == 2694
    with pytest.raises(DatabaseError):
        database._adapter.fetch_arrow("SELECT 1")


def test_connect_wraps_an_open_connection_without_closing_it(
    eunomia_file: Path, tmp_path: Path
) -> None:
    path = tmp_path / "cdm.duckdb"
    shutil.copyfile(eunomia_file, path)
    connection = duckdb.connect(str(path))
    with pg.connect(connection, cohort_schema="main", work_schema="main") as database:
        assert database.cohort_schema == "main"
        assert database.work_schema == "main"
    assert connection.execute("SELECT COUNT(*) FROM person").fetchone() == (2694,)
    connection.close()


def test_cohort_schema_defaults_to_work_schema_then_cdm_schema(
    eunomia_file: Path, tmp_path: Path
) -> None:
    connection = duckdb.connect(str(eunomia_file), read_only=True)
    try:
        assert pg.connect(connection).cohort_schema == "main"
        assert pg.connect(connection, work_schema="scratch").cohort_schema == "scratch"
    finally:
        connection.close()


def test_connect_raises_for_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DatabaseError, match="does not exist"):
        pg.connect(tmp_path / "nothing.duckdb")


def test_connect_raises_when_the_schema_holds_no_cdm() -> None:
    connection = duckdb.connect()
    with pytest.raises(DatabaseError, match="no OMOP CDM"):
        pg.connect(connection)


def test_a_read_only_duckdb_file_can_be_extracted_from(eunomia_file: Path, tmp_path: Path) -> None:
    # Found by the milestone 2 review: connect(path) opened the file for writing, so a
    # read-only file, or one another process had open, could not be used.
    path = tmp_path / "cdm.duckdb"
    shutil.copyfile(eunomia_file, path)
    path.chmod(0o444)
    try:
        with pg.connect(path) as first, pg.connect(path) as second:
            problem = pg.Problem(
                target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
            )
            covariates = pg.Covariates([pg.covariates.Demographics()])
            data = pg.extract(problem, first, covariates=covariates)
            assert data.population.num_rows > 0
            assert second.cohort_counts([pg.Cohort(1)])[1] == 1844
            with pytest.raises(DatabaseError, match="read-only"):
                first._adapter.execute("CREATE TABLE written (x INTEGER)")
    finally:
        path.chmod(0o644)


def test_a_duckdb_file_is_opened_for_writing_with_a_work_schema(
    eunomia_file: Path, tmp_path: Path
) -> None:
    path = tmp_path / "cdm.duckdb"
    shutil.copyfile(eunomia_file, path)
    with pg.connect(path, work_schema="main") as database:
        database._adapter.execute("CREATE TABLE main.written (x INTEGER)")


def _cdm_with_cohorts_named(tmp_path: Path, eunomia_file: Path, sql: str) -> Path:
    path = tmp_path / "cdm.duckdb"
    shutil.copyfile(eunomia_file, path)
    connection = duckdb.connect(str(path))
    try:
        connection.execute(sql)
    finally:
        connection.close()
    return path


def test_a_missing_cohort_table_is_reported_at_connect(eunomia_file: Path, tmp_path: Path) -> None:
    path = _cdm_with_cohorts_named(tmp_path, eunomia_file, "DROP TABLE cohort")
    with pytest.raises(DatabaseError, match=r"cohort table main\.cohort cannot be read"):
        pg.connect(path)
    # With a work schema prognos may create cohorts itself, so the table may come later.
    with pg.connect(path, work_schema="main") as database:
        assert database.cohort_table == "cohort"


def test_databricks_raises_without_driver_or_work_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def no_databricks(name: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if name.startswith("databricks"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_databricks)
    with pytest.raises(MissingDependencyError, match=r"prognos\[databricks\]"):
        pg.connect("databricks://workspace")


def test_a_file_with_another_dialect_raises() -> None:
    with pytest.raises(DatabaseError, match="not DuckDB"):
        pg.connect("cdm.duckdb", dialect="postgresql")


def test_a_url_with_another_dialect_raises() -> None:
    with pytest.raises(DatabaseError, match="does not match"):
        pg.connect("postgresql://localhost/ohdsi", dialect="duckdb")


def test_postgresql_without_the_driver_names_the_install_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    real_import = builtins.__import__

    def no_adbc(name: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if name.startswith("adbc_driver_postgresql"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_adbc)
    with pytest.raises(MissingDependencyError, match=r"prognos\[postgresql\]"):
        pg.connect("postgresql://localhost/ohdsi")


def test_a_pep_249_connection_works_with_explicit_postgresql_dialect() -> None:
    from prognos._db.connection import DbApiAdapter

    closed = False

    class FakeCursor:
        def __init__(self) -> None:
            self.description: list[tuple[str, ...]] | None = None
            self._rows: list[tuple[Any, ...]] = []
            self._idx = 0

        def execute(self, sql: str) -> None:
            self._idx = 0
            if "information_schema.tables" in sql:
                self.description = [("ok",)]
                self._rows = [(1,)] if "cdm_source" in sql else []
            elif "FROM" in sql and '"person"' in sql:
                self.description = [("person_id",)]
                self._rows = [(1,)]
            elif "cdm_source" in sql:
                self.description = [
                    ("cdm_source_name",),
                    ("cdm_version",),
                    ("vocabulary_version",),
                    ("source_release_date",),
                ]
                self._rows = [("fake-pg", "5.4", "v5", None)]
            elif '"cohort"' in sql:
                self.description = [("cohort_definition_id",)]
                self._rows = []
            else:
                self.description = None
                self._rows = []

        def fetchmany(self, size: int = 100) -> list[tuple[Any, ...]]:
            chunk = self._rows[self._idx : self._idx + size]
            self._idx += len(chunk)
            return chunk

        def close(self) -> None:
            pass

    class FakePgConn:
        def cursor(self) -> FakeCursor:
            return FakeCursor()

        def commit(self) -> None:
            pass

        def close(self) -> None:
            nonlocal closed
            closed = True

    with pg.connect(FakePgConn(), cdm_schema="cdm", dialect="postgresql") as cdm:
        assert isinstance(cdm._adapter, DbApiAdapter)
        assert cdm.source.dialect == "postgresql"
        assert cdm.source.name == "fake-pg"
    assert not closed


def test_postgresql_dialect_writes_portable_sql() -> None:
    d = PostgresDialect()
    assert d.cast("x", "double") == "CAST(x AS DOUBLE PRECISION)"
    assert d.date_diff("a", "b") == "(CAST(b AS DATE) - CAST(a AS DATE))"
    assert d.drop_table("t") == 'DROP TABLE IF EXISTS pg_temp."t"'
    assert d.create_temp_table("t", "SELECT 1").startswith('CREATE TEMPORARY TABLE "t" AS')
    assert dialect_for("postgresql").name == "postgresql"


def test_an_unidentified_connection_without_dialect_raises() -> None:
    class Unknown:
        def cursor(self) -> None: ...
        def commit(self) -> None: ...
        def close(self) -> None: ...

    with pytest.raises(DatabaseError, match="dialect"):
        pg.connect(Unknown())


def test_unknown_dialect_name_raises() -> None:
    with pytest.raises(DatabaseError, match="Unknown SQL dialect"):
        dialect_for("oracle")


def test_failing_statement_raises_database_error_with_dialect_statement_and_message() -> None:
    adapter = DuckDBAdapter(duckdb.connect())
    with pytest.raises(DatabaseError) as raised:
        adapter.fetch_arrow("SELECT * FROM no_such_table")
    text = str(raised.value)
    assert "duckdb" in text
    assert "SELECT * FROM no_such_table" in text
    assert "no_such_table" in text.split("The database said:")[1]
    with pytest.raises(DatabaseError):
        adapter.execute("DROP TABLE no_such_table")


def test_every_statement_is_logged_at_debug(caplog: pytest.LogCaptureFixture) -> None:
    adapter = DuckDBAdapter(duckdb.connect())
    with caplog.at_level(logging.DEBUG, logger="prognos"):
        adapter.execute("CREATE TABLE t AS SELECT 1 AS x")
        adapter.fetch_arrow("SELECT x FROM t")
    logged = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert any("CREATE TABLE t" in m for m in logged)
    assert any("SELECT x FROM t" in m for m in logged)
    assert adapter.statements == ["CREATE TABLE t AS SELECT 1 AS x", "SELECT x FROM t"]


def test_upload_stores_an_arrow_table_as_a_temporary_table() -> None:
    adapter = DuckDBAdapter(duckdb.connect())
    adapter.upload("people", pa.table({"person_id": [3, 1, 2]}))
    result = adapter.fetch_arrow("SELECT SUM(person_id) AS s FROM people")
    assert result.column("s").to_pylist() == [6]


class _Relation1x:
    def arrow(self) -> pa.RecordBatchReader:
        table = pa.table({"x": [1, 2]})
        return pa.RecordBatchReader.from_batches(table.schema, table.to_batches())


class _Relation2x:
    def to_arrow_table(self) -> pa.Table:
        return pa.table({"x": [1, 2]})


@pytest.mark.parametrize("relation", [_Relation1x(), _Relation2x()])
def test_relation_to_arrow_handles_duckdb_1_and_2(relation: object) -> None:
    assert duckdb_relation_to_arrow(relation).column("x").to_pylist() == [1, 2]


def test_duckdb_dialect_date_arithmetic_runs_on_duckdb() -> None:
    d = DuckDBDialect()
    adapter = DuckDBAdapter(duckdb.connect())
    jan1, mar1, jan31, may2 = (
        "DATE '2020-01-01'",
        "DATE '2020-03-01'",
        "DATE '2020-01-31'",
        "DATE '2020-05-02'",
    )
    sql = (
        f"SELECT {d.date_diff(jan1, mar1)} AS diff, {d.add_days(jan31, '-31')} AS earlier, "
        f"{d.year(may2)} AS y, {d.month(may2)} AS m"
    )
    row = adapter.fetch_arrow(sql).to_pylist()[0]
    assert row["diff"] == 60
    assert str(row["earlier"]) == "2019-12-31"
    assert (row["y"], row["m"]) == (2020, 5)


@pytest.mark.parametrize(
    ("table", "column", "expected"),
    [
        ("measurement", "value_as_number", "numeric"),
        ("drug_exposure", "quantity", "numeric"),
        ("procedure_occurrence", "quantity", "integer"),
        ("person", "person_id", "integer"),
        ("concept", "vocabulary_id", "text"),
        ("concept_relationship", "concept_id_2", "integer"),
        ("condition_occurrence", "condition_start_datetime", "timestamp"),
        ("observation_period", "observation_period_end_date", "date"),
        ("cost", "paid_by_payer", "numeric"),
        ("cohort", "subject_id", "bigint"),
        ("person", "person_source_value", "text"),
    ],
)
def test_cdm_column_types_follow_the_postgresql_ddl(table: str, column: str, expected: str) -> None:
    from prognos._db.eunomia import cdm_column_type

    assert cdm_column_type(table, column) == expected


def test_urls_that_cannot_be_opened_say_why() -> None:
    # Found by the milestone 2 review: these went to the PostgreSQL driver and came back
    # with its syntax errors.
    with pytest.raises(DatabaseError, match="Drop the part after the plus sign"):
        pg.connect("postgresql+psycopg2://user@host/db")
    with pytest.raises(DatabaseError, match="opened from its file path"):
        pg.connect("duckdb:///tmp/x.duckdb")


def test_a_password_given_as_a_url_parameter_is_not_echoed() -> None:
    from prognos._database import _without_password

    url = "postgresql://postgres@127.0.0.1:1/postgres?user=u&password=qsecret"
    assert "qsecret" not in _without_password(f"could not connect to {url}", url)
    url = "postgresql://postgres:psecret@127.0.0.1:1/postgres"
    assert "psecret" not in _without_password(f"could not connect to {url}", url)


def test_without_a_name_or_cdm_source_name_the_database_is_not_named_after_its_schema(
    eunomia_file: Path, tmp_path: Path
) -> None:
    # The name is written into every exported file; a schema name is the site's own
    # (review finding S6).
    copy = tmp_path / "unnamed.duckdb"
    shutil.copyfile(eunomia_file, copy)
    with duckdb.connect(str(copy)) as connection:
        connection.execute("CREATE SCHEMA secretcdm_q9")
        for (table,) in connection.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        ).fetchall():
            connection.execute(f"CREATE TABLE secretcdm_q9.{table} AS SELECT * FROM main.{table}")
        connection.execute("DELETE FROM secretcdm_q9.cdm_source")
    with pg.connect(copy, cdm_schema="secretcdm_q9") as cdm:
        assert cdm.source.name == "database" and cdm.source.cdm_source_name is None
    with pg.connect(copy, cdm_schema="main") as cdm:
        assert cdm.source.name == cdm.source.cdm_source_name
    with pg.connect(copy, cdm_schema="secretcdm_q9", name="site_a") as cdm:
        assert cdm.source.name == "site_a"


@pytest.mark.parametrize("secret", ["S3cret Q9&x=y%z", "Pa+ss/Q9#", "p@ss:wörd?=&"])
def test_a_password_with_any_characters_never_reaches_the_error(secret: str) -> None:
    # The URL carries the password percent- or plus-encoded; the decoded form was
    # replaced and the encoded one echoed (review finding S5).
    pytest.importorskip("adbc_driver_postgresql")
    from urllib.parse import quote, quote_plus, urlencode

    forms = {secret, quote(secret), quote_plus(secret), quote(secret, safe="")}
    for url in (
        "postgresql://postgres@127.0.0.1:1/postgres?" + urlencode({"password": secret}),
        "postgresql://postgres@127.0.0.1:1/postgres?sslmode=disable&"
        + urlencode({"PASSWORD": secret}),
        f"postgresql://postgres:{quote(secret, safe='')}@127.0.0.1:1/postgres",
    ):
        with pytest.raises(DatabaseError) as raised:
            pg.connect(url)
        text = str(raised.value)
        assert "127.0.0.1:1" in text
        for form in forms:
            assert form not in text, (url, form)


def test_eunomia_load_omits_empty_types_and_keeps_text_overrides(tmp_path: Path) -> None:
    from prognos._db.eunomia import _load

    numeric_csv = tmp_path / "drug_era.csv"
    numeric_csv.write_text(
        "drug_era_id,person_id,drug_concept_id,drug_era_start_date\n1,42,1118084,2020-01-15\n",
        encoding="utf-8",
    )
    concept_csv = tmp_path / "concept.csv"
    concept_csv.write_text(
        "concept_id,concept_code,concept_name\n1,00123,Example\n",
        encoding="utf-8",
    )

    executed: list[str] = []

    class RecordingConnection:
        def __init__(self, inner: duckdb.DuckDBPyConnection) -> None:
            self._inner = inner

        def execute(self, sql: str) -> object:
            executed.append(sql)
            return self._inner.execute(sql)

    with duckdb.connect(":memory:") as connection:
        wrapped = RecordingConnection(connection)
        _load(wrapped, numeric_csv)
        _load(wrapped, concept_csv)

        assert "types =" not in executed[0]
        assert "types = {'concept_code': 'VARCHAR', 'concept_name': 'VARCHAR'}" in executed[1]

        assert connection.execute("SELECT person_id FROM main.drug_era").fetchall() == [(42,)]
        assert connection.execute("SELECT concept_code FROM main.concept").fetchall() == [
            ("00123",)
        ]
