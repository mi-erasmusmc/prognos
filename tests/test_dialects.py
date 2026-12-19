"""SQL dialects, ScratchSpace, generic ADBC and PEP 249 DbApiAdapter connectivity tests."""

from __future__ import annotations

import sys
import types
from datetime import date
from pathlib import Path
from typing import ClassVar

import duckdb
import pyarrow as pa
import pytest

import prognos as pg
from prognos._db.connection import (
    AdbcAdapter,
    DbApiAdapter,
    ScratchSpace,
    detect_adbc_dialect,
    detect_dbapi_dialect,
    is_adbc_connection,
)
from prognos._db.covariates import (
    cohort_presence_sql,
    concept_counts_sql,
    concept_groups_for_descendants_sql,
    concept_groups_sql,
    concepts_base_sql,
    concepts_multi_window_sql,
    concepts_sql,
    demographics_sql,
    measurement_values_sql,
)
from prognos._db.dialect import (
    DatabricksDialect,
    Dialect,
    DuckDBDialect,
    PostgresDialect,
    SqlServerDialect,
    dialect_for,
)
from prognos._db.events import events_sql
from prognos._db.population import cohort_rows_sql, outcomes_sql, prior_outcomes_sql
from prognos._db.risk_scores import risk_score_sql
from prognos._errors import DatabaseError, MissingDependencyError
from prognos.covariates import (
    CohortPresence,
    ConceptCounts,
    Concepts,
    CovariateAnalysis,
    Covariates,
    Demographics,
    Events,
    MeasurementValues,
    RiskScore,
    Window,
)
from prognos.extend import ExtractionContext


def test_dialects_primitives_and_multi_part_qualification() -> None:
    duck = DuckDBDialect()
    pgd = PostgresDialect()
    mssql = SqlServerDialect()
    dbx = DatabricksDialect()

    assert dialect_for("sqlserver").name == "sqlserver"
    assert dialect_for("databricks").name == "databricks"

    assert duck.qualify("main", "person") == '"main"."person"'
    assert pgd.qualify("cdm", "person") == '"cdm"."person"'
    assert mssql.qualify("Analytics.dbo", "person") == "[Analytics].[dbo].[person]"
    assert dbx.qualify("prod_cat.omop_cdm", "person") == "`prod_cat`.`omop_cdm`.`person`"
    assert dbx.split_schema("prod_cat.omop_cdm") == ("prod_cat", "omop_cdm")
    assert duck.split_schema("main") == (None, "main")

    assert mssql.concat("'a'", "b") == "('a' + b)"
    assert dbx.concat("'a'", "b") == "('a' || b)"
    assert mssql.string_length("g.concept_code") == "LEN(g.concept_code)"
    assert dbx.string_length("g.concept_code") == "LENGTH(g.concept_code)"

    assert mssql.select_limit("person_id", "FROM [dbo].[person]", 1) == (
        "SELECT TOP (1) person_id FROM [dbo].[person]"
    )
    assert dbx.select_limit("person_id", "FROM `cdm`.`person`", 1) == (
        "SELECT person_id FROM `cdm`.`person` LIMIT 1"
    )

    assert mssql.date_diff("c.index_date", "o.cohort_start_date") == (
        "CAST(DATEDIFF(day, CAST(c.index_date AS DATE), CAST(o.cohort_start_date AS DATE)) AS INT)"
    )
    # Spark/Databricks DATEDIFF takes (end, start), opposite of DuckDB and SQL Server.
    assert dbx.date_diff("c.index_date", "o.cohort_start_date") == (
        "CAST(DATEDIFF(CAST(o.cohort_start_date AS DATE), CAST(c.index_date AS DATE)) AS INT)"
    )
    assert mssql.add_days("c.index_date", "-30") == (
        "DATEADD(day, CAST(-30 AS INT), CAST(c.index_date AS DATE))"
    )
    assert dbx.add_days("c.index_date", "-30") == (
        "DATE_ADD(CAST(c.index_date AS DATE), CAST(-30 AS INT))"
    )
    assert mssql.year("c.index_date") == "CAST(YEAR(CAST(c.index_date AS DATE)) AS INT)"
    assert dbx.month("c.index_date") == "CAST(MONTH(CAST(c.index_date AS DATE)) AS INT)"

    assert mssql.temp_table_ref("rows") == "[#rows]"
    assert "SELECT * INTO [#rows] FROM" in mssql.create_scratch_table("rows", "SELECT 1 AS x")
    assert mssql.drop_scratch_table("rows") == "DROP TABLE IF EXISTS [#rows]"
    assert "CREATE TABLE [#rows]" in mssql.create_empty_scratch_table("rows", [("x", "int")])

    assert dbx.has_temporary_tables is False
    with pytest.raises(DatabaseError, match="work_schema"):
        dbx.temp_table_ref("rows")
    with pytest.raises(DatabaseError, match="session-scoped temporary tables"):
        dbx.create_temp_table("rows", "SELECT 1")
    assert dbx.temp_table_ref("p1_rows", work_schema="cat.scratch") == "`cat`.`scratch`.`p1_rows`"
    assert dbx.table_exists_sql("cat.cdm", "person") is None
    assert "information_schema.tables" in (mssql.table_exists_sql("db.dbo", "person") or "")
    pg_temp_probe = pgd.table_exists_sql("pg_temp", "prognos_cohort") or ""
    assert "pg_catalog.pg_my_temp_schema()" in pg_temp_probe
    assert "prognos_cohort" in pg_temp_probe
    pg_regular_probe = pgd.table_exists_sql("scratch", "prognos_cohort") or ""
    assert "information_schema.tables" in pg_regular_probe


@pytest.mark.parametrize("dialect_name", ["sqlserver", "databricks"])
def test_all_sql_templates_render_cleanly_for_sqlserver_and_databricks(dialect_name: str) -> None:
    d = dialect_for(dialect_name)
    cdm_schema = "db.dbo" if dialect_name == "sqlserver" else "prod.cdm"
    work_schema = None if dialect_name == "sqlserver" else "prod.scratch"
    cohort_ref = d.qualify(
        "db.results" if dialect_name == "sqlserver" else "prod.results", "cohort"
    )
    rows_ref = d.temp_table_ref("prognos_rows", work_schema=work_schema)
    ctx = ExtractionContext(
        dialect=dialect_name,
        cdm_schema=cdm_schema,
        cohort_table=rows_ref,
        generated_cohorts=cohort_ref,
    )
    analyses: list[CovariateAnalysis] = [
        Demographics(
            age="five_year_groups",
            sex=True,
            race=True,
            ethnicity=True,
            index_year=True,
            index_month=True,
        ),
        Demographics(age="years"),
        Concepts(domain="condition", window=Window(-365, -1), ancestors=True),
        Concepts(domain="condition", window=Window(-365, -1), ancestors=True, value="recency"),
        Concepts(domain="drug", window=Window(None, -1), eras=True, ancestors=True),
        Concepts(
            domain="drug", window=Window(None, -1), eras=True, ancestors=True, value="recency"
        ),
        ConceptCounts(domain="drug", window=Window(-365, 0)),
        MeasurementValues(aggregate="last"),
        MeasurementValues(aggregate="delta"),
        MeasurementValues(aggregate="trend"),
        MeasurementValues(aggregate="range"),
        MeasurementValues(aggregate="slope"),
        MeasurementValues(aggregate="mean", as_range_groups=True),
        CohortPresence(cohorts=[pg.Cohort(4, name="nsaid")], window=Window(-30, 0)),
        Events(domains=["condition", "visit"], window=Window(-90, -1)),
        *[RiskScore(score=s) for s in ("charlson", "chads2", "cha2ds2_vasc", "dcsi")],
    ]
    sample_ref = d.temp_table_ref("sample", work_schema=work_schema)
    queries = [
        cohort_rows_sql(d, cdm_schema, cohort_ref, 1, sample_table=sample_ref),
        outcomes_sql(d, rows_ref, cohort_ref, 3),
        prior_outcomes_sql(d, rows_ref, cohort_ref, 3),
        concept_groups_sql(d, cdm_schema, "drug", eras=True),
        concept_groups_sql(d, cdm_schema, "condition", eras=False),
        *(demographics_sql(a, ctx) for a in analyses if isinstance(a, Demographics)),
        *(concepts_sql(a, ctx, names=False) for a in analyses if isinstance(a, Concepts)),
        *(concepts_sql(a, ctx, names=True) for a in analyses if isinstance(a, Concepts)),
        concepts_multi_window_sql(
            [
                Concepts(domain="condition", window=Window(-365, -1), ancestors=True),
                Concepts(domain="condition", window=Window(-30, -1), ancestors=True),
            ],
            ctx,
        )[0],
        concepts_multi_window_sql(
            [
                Concepts(domain="drug", window=Window(-365, -31), eras=True, ancestors=False),
                Concepts(domain="drug", window=Window(-30, -1), eras=True, ancestors=False),
            ],
            ctx,
        )[0],
        *(concept_counts_sql(a, ctx) for a in analyses if isinstance(a, ConceptCounts)),
        *(measurement_values_sql(a, ctx) for a in analyses if isinstance(a, MeasurementValues)),
        *(cohort_presence_sql(a, ctx) for a in analyses if isinstance(a, CohortPresence)),
        *(events_sql(a, ctx, names=True) for a in analyses if isinstance(a, Events)),
        *(risk_score_sql(a, ctx) for a in analyses if isinstance(a, RiskScore)),
    ]
    for sql in queries:
        if dialect_name == "sqlserver":
            assert " || " not in sql, sql
            assert "LENGTH(" not in sql, sql
            assert " LIMIT " not in sql, sql
            assert "LN(" not in sql, sql
            assert "REGR_SLOPE(" not in sql, sql
            assert "[" in sql
        else:
            assert "`prod`." in sql, sql
            assert "[" not in sql, sql


class _StrictDuckCursor:
    """Strict PEP 249 tuple-only cursor sharing the DuckDB connection's temp session."""

    def __init__(self, inner: duckdb.DuckDBPyConnection) -> None:
        self._inner = inner

    @property
    def description(self) -> object:
        return self._inner.description

    def execute(self, sql: str) -> None:
        self._inner.execute(sql)

    def fetchmany(self, size: int = 100) -> list[tuple[object, ...]]:
        return list(self._inner.fetchmany(size))

    def close(self) -> None:
        pass


class _StrictDuckConn:
    """Strict PEP 249 connection exposing only ``cursor()``, ``commit()`` and ``close()``."""

    def __init__(self, inner: duckdb.DuckDBPyConnection) -> None:
        self._inner = inner

    def cursor(self) -> _StrictDuckCursor:
        return _StrictDuckCursor(self._inner)

    def commit(self) -> None:
        self._inner.commit()

    def close(self) -> None:
        self._inner.close()


def test_dbapi_adapter_pep249_end_to_end_extraction_and_features(eunomia_file: Path) -> None:
    """Wrap DuckDB behind a strict PEP 249 tuple-only cursor and run full pg.extract."""
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    covariates = Covariates(
        [
            Demographics(age="five_year_groups", sex=True),
            Concepts(domain="condition", window=Window(-365, -1)),
            RiskScore(score="charlson"),
            CohortPresence(cohorts=[pg.Cohort(2)], window=Window(-365, 0)),
        ]
    )

    with pg.connect(eunomia_file) as native:
        expected = pg.extract(problem, native, covariates=covariates, max_persons=250, seed=7)

    raw = duckdb.connect(str(eunomia_file), read_only=True)
    try:
        # Unknown wrapper without module hint asks for dialect= explicitly.
        with pytest.raises(DatabaseError, match="dialect='postgresql'"):
            pg.connect(_StrictDuckConn(raw))
        with pg.connect(_StrictDuckConn(raw), dialect="duckdb") as wrapped:
            assert isinstance(wrapped._adapter, DbApiAdapter)
            got = pg.extract(problem, wrapped, covariates=covariates, max_persons=250, seed=7)
            assert got.population.equals(expected.population)
            assert got.covariate_data.to_arrow().equals(expected.covariate_data.to_arrow())
            assert got.covariate_data.reference.equals(expected.covariate_data.reference)

            adapter = wrapped._adapter
            assert adapter.table_exists("main", "person")
            assert not adapter.table_exists("main", "missing_table")
            # Decimal coercion + empty query + streaming batches
            dec_tbl = adapter.fetch_arrow("SELECT CAST(1.25 AS DECIMAL(10, 2)) AS val")
            assert dec_tbl.column("val").to_pylist() == [pytest.approx(1.25)]
            empty_tbl = adapter.fetch_arrow("SELECT person_id FROM main.person WHERE 1 = 0")
            assert empty_tbl.column_names == ["person_id"] and empty_tbl.num_rows == 0
            batches = list(
                adapter.fetch_batches("SELECT person_id FROM main.person", batch_size=500)
            )
            assert sum(b.num_rows for b in batches) == 2694
    finally:
        raw.close()


def test_dbapi_adapter_arrow_fast_paths_and_chunked_sql_upload() -> None:
    """Exercise Arrow cursor fast paths and chunked SQL-literal upload (0, small, >500 rows)."""
    duck = duckdb.connect()

    class ArrowCursor:
        description: ClassVar[list[tuple[str]]] = [("a",)]

        def execute(self, sql: str) -> None:
            pass

        def fetchmany_arrow(self, size: int) -> pa.Table:
            return pa.table({"a": pa.array([], pa.int64())})

        def fetchall_arrow(self) -> pa.Table:
            return pa.table({"a": [10, 20]})

        def close(self) -> None:
            pass

    class ArrowConn:
        def cursor(self) -> ArrowCursor:
            return ArrowCursor()

        def commit(self) -> None:
            pass

        def close(self) -> None:
            pass

    arrow_adapter = DbApiAdapter(ArrowConn(), PostgresDialect())
    assert arrow_adapter.fetch_arrow("SELECT 1").column("a").to_pylist() == [10, 20]

    # Cursor offering only fetchmany_arrow streams cleanly.
    class OnlyManyCursor:
        description: ClassVar[list[tuple[str]]] = [("a",)]

        def __init__(self) -> None:
            self._step = 0

        def execute(self, sql: str) -> None:
            pass

        def fetchmany_arrow(self, size: int) -> pa.Table:
            self._step += 1
            if self._step == 1:
                return pa.table({"a": [4, 5]})
            return pa.table({"a": pa.array([], pa.int64())})

        def close(self) -> None:
            pass

    class OnlyManyConn:
        def cursor(self) -> OnlyManyCursor:
            return OnlyManyCursor()

        def commit(self) -> None:
            pass

        def close(self) -> None:
            pass

    many_adapter = DbApiAdapter(OnlyManyConn(), PostgresDialect())
    assert many_adapter.fetch_arrow("SELECT 1").column("a").to_pylist() == [4, 5]
    assert [b.num_rows for b in many_adapter.fetch_batches("SELECT 1")] == [2]

    plain = DbApiAdapter(_StrictDuckConn(duck), DuckDBDialect())
    # 0 rows
    empty = pa.table({"id": pa.array([], pa.int64()), "label": pa.array([], pa.string())})
    ref0 = plain.upload_scratch("empty_tbl", empty)
    assert plain.fetch_arrow(f"SELECT COUNT(*) AS n FROM {ref0}").column("n").to_pylist() == [0]

    # Small table with quotes, None, date, non-finite float, bool
    mixed = pa.table(
        {
            "id": pa.array([1, 2], pa.int64()),
            "flag": pa.array([True, None], pa.bool_()),
            "score": pa.array([1.5, float("nan")], pa.float64()),
            "dt": pa.array([date(2020, 1, 2), None], pa.date32()),
            "name": pa.array(["O'Brien", None], pa.string()),
        }
    )
    ref_m = plain.upload_scratch("mixed_tbl", mixed)
    got_m = plain.fetch_arrow(f"SELECT * FROM {ref_m} ORDER BY id").to_pylist()
    assert got_m[0]["name"] == "O'Brien" and str(got_m[0]["dt"]) == "2020-01-02"
    assert got_m[1]["score"] is None and got_m[1]["flag"] is None

    # Large table (> chunk_size=500) requires multiple INSERT batches
    large = pa.table({"id": pa.array(list(range(1200)), pa.int64())})
    before = len(plain.statements)
    ref_l = plain.upload_scratch("large_tbl", large)
    inserts = [s for s in plain.statements[before:] if s.startswith("INSERT INTO")]
    assert len(inserts) == 3
    assert plain.fetch_arrow(f"SELECT COUNT(*) AS n FROM {ref_l}").column("n").to_pylist() == [1200]
    duck.close()


def test_scratch_space_cleanup_and_session_prefixes() -> None:
    duck = duckdb.connect()

    # Databricks dialect without work_schema fails immediately.
    no_ws = DbApiAdapter(duck, DatabricksDialect(), work_schema=None)
    with pytest.raises(DatabaseError, match="work_schema"):
        ScratchSpace(no_ws)

    class RecordingAdapter:
        def __init__(self, dialect: Dialect, work_schema: str | None) -> None:
            self.dialect = dialect
            self.work_schema = work_schema
            self.executed: list[str] = []

        def auto_analyzed_create(self, sql: str) -> bool:
            return False

        def execute(self, sql: str) -> None:
            self.executed.append(sql)

        def upload_scratch(
            self, name: str, table: pa.Table, *, work_schema: str | None = None
        ) -> str:
            ref = self.dialect.temp_table_ref(name, work_schema=work_schema)
            self.executed.append(f"UPLOAD {ref}")
            return ref

    rec = RecordingAdapter(DatabricksDialect(), "prod.scratch")
    with ScratchSpace(rec) as s1, ScratchSpace(rec) as s2:  # type: ignore[arg-type]
        assert s1.physical("rows") != s2.physical("rows")
        ref = s1.create("rows", "SELECT 1 AS x")
        assert ref.startswith("`prod`.`scratch`.`p")
        s1.upload("keys", pa.table({"id": [1]}))
    # Both created tables were dropped on exit in reverse order.
    drops = [s for s in rec.executed if s.startswith("DROP TABLE IF EXISTS")]
    assert any("keys" in d for d in drops) and any("rows" in d for d in drops)

    # Cleanup runs even when an exception propagates out of the with-block.
    rec2 = RecordingAdapter(DatabricksDialect(), "prod.scratch")
    with pytest.raises(RuntimeError, match="boom"):
        with ScratchSpace(rec2) as sp:  # type: ignore[arg-type]
            sp.create("rows", "SELECT 1")
            raise RuntimeError("boom")
    assert any("DROP TABLE IF EXISTS `prod`.`scratch`.`p" in s for s in rec2.executed)
    duck.close()


def test_generic_adbc_detection_and_upload_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeAdbcError(Exception):
        pass

    batches_captured: list[str] = []

    class FakeAdbcCursor:
        def execute(self, sql: str) -> None:
            batches_captured.append(sql)

        def fetch_record_batch(self) -> list[pa.RecordBatch]:
            return pa.table({"x": [1, 2, 3]}).to_batches(max_chunksize=2)

        def fetch_arrow_table(self) -> pa.Table:
            return pa.table({"x": [1]})

        def adbc_ingest(self, name: str, table: pa.Table, **kwargs: object) -> None:
            raise FakeAdbcError("adbc_ingest temporary not supported")

        def close(self) -> None:
            pass

    class FakeAdbcConn:
        def __init__(self, vendor: str | None) -> None:
            self._vendor = vendor
            self.closed = False

        def adbc_get_info(self) -> dict[str, str | None]:
            return {"vendor_name": self._vendor}

        def cursor(self) -> FakeAdbcCursor:
            return FakeAdbcCursor()

        def commit(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    fake_mgr = types.ModuleType("adbc_driver_manager")
    fake_mgr.Error = FakeAdbcError  # type: ignore[attr-defined]
    fake_dbapi = types.ModuleType("adbc_driver_manager.dbapi")
    fake_dbapi.Connection = FakeAdbcConn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "adbc_driver_manager", fake_mgr)
    monkeypatch.setitem(sys.modules, "adbc_driver_manager.dbapi", fake_dbapi)

    mssql_conn = FakeAdbcConn("Microsoft SQL Server")
    dbx_conn = FakeAdbcConn("Databricks")
    unknown_conn = FakeAdbcConn(None)
    assert is_adbc_connection(mssql_conn)
    assert detect_adbc_dialect(mssql_conn) == "sqlserver"
    assert detect_adbc_dialect(dbx_conn) == "databricks"
    assert detect_adbc_dialect(unknown_conn) is None

    # Mismatch dialect refused cleanly.
    with pytest.raises(DatabaseError, match="does not match"):
        pg.connect(mssql_conn, dialect="postgresql")
    with pytest.raises(DatabaseError, match="cannot tell"):
        pg.connect(unknown_conn)

    # Generic AdbcAdapter streams batches and falls back to _sql_upload when adbc_ingest fails.
    adapter = AdbcAdapter(mssql_conn, SqlServerDialect())
    assert [b.num_rows for b in adapter.fetch_batches("SELECT 1")] == [2, 1]
    batches_captured.clear()
    ref = adapter.upload_scratch("rows", pa.table({"id": [1, 2]}))
    assert ref == "[#rows]"
    assert any("DROP TABLE IF EXISTS [#rows]" in s for s in batches_captured)
    assert any("CREATE TABLE [#rows]" in s for s in batches_captured)
    assert any("INSERT INTO [#rows]" in s for s in batches_captured)

    # Detect PEP 249 dialect modules cleanly.
    PsycopgFake = type("FakePsycopg", (), {"__module__": "psycopg.connection"})
    DbxFake = type("FakeDbx", (), {"__module__": "databricks.sql.client"})
    MssqlFake = type("FakeMssql", (), {"__module__": "mssql_python.connection"})
    assert detect_dbapi_dialect(PsycopgFake()) == "postgresql"
    assert detect_dbapi_dialect(DbxFake()) == "databricks"
    assert detect_dbapi_dialect(MssqlFake()) == "sqlserver"


def test_databricks_and_sqlserver_urls_and_secret_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_kwargs: list[dict[str, object]] = []

    class FakeDbxCursor:
        def execute(self, sql: str) -> None:
            pass

        def fetchall_arrow(self) -> pa.Table:
            if captured_kwargs:
                return pa.table(
                    {
                        "person_id": [1],
                        "cdm_source_name": ["dbx-cdm"],
                        "cdm_version": ["5.4"],
                        "vocabulary_version": ["v5"],
                        "source_release_date": pa.array([None], pa.date32()),
                    }
                )
            return pa.table({})

        def close(self) -> None:
            pass

    class FakeDbxConnection:
        def cursor(self) -> FakeDbxCursor:
            return FakeDbxCursor()

        def commit(self) -> None:
            pass

        def close(self) -> None:
            pass

    def fake_dbx_connect(**kwargs: object) -> FakeDbxConnection:
        captured_kwargs.append(kwargs)
        if kwargs.get("access_token") == "boom_secret":
            raise RuntimeError(f"auth failed with token {kwargs['access_token']}")
        return FakeDbxConnection()

    fake_dbx_pkg = types.ModuleType("databricks")
    fake_dbx_sql = types.ModuleType("databricks.sql")
    fake_dbx_sql.connect = fake_dbx_connect  # type: ignore[attr-defined]
    fake_dbx_pkg.sql = fake_dbx_sql  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "databricks", fake_dbx_pkg)
    monkeypatch.setitem(sys.modules, "databricks.sql", fake_dbx_sql)

    with pytest.raises(DatabaseError, match="requires a work_schema"):
        pg.connect("databricks://adb.example.com?http_path=/sql/1.0/warehouses/x")
    with pytest.raises(DatabaseError, match="http_path"):
        pg.connect("databricks://adb.example.com", work_schema="prod.scratch")
    with pytest.raises(DatabaseError) as raised:
        pg.connect(
            "databricks://token:boom_secret@adb.example.com?http_path=/sql/1.0/warehouses/x",
            work_schema="prod.scratch",
        )
    assert "boom_secret" not in str(raised.value)

    with pg.connect(
        "databricks://token:dapi_ok@adb.example.com/sql/1.0/warehouses/w1?catalog=prod",
        cdm_schema="prod.cdm",
        work_schema="prod.scratch",
    ) as dbx:
        assert dbx.source.dialect == "databricks"
        assert dbx.work_schema == "prod.scratch"
    assert captured_kwargs[-1]["server_hostname"] == "adb.example.com"
    assert captured_kwargs[-1]["http_path"] == "/sql/1.0/warehouses/w1"
    assert captured_kwargs[-1]["access_token"] == "dapi_ok"
    assert captured_kwargs[-1]["catalog"] == "prod"

    # SQL Server URL without adbc-driver-manager / mssql driver raises MissingDependencyError
    # without leaking the password.
    class FakeMgrErr(Exception):
        pass

    fake_mgr = types.ModuleType("adbc_driver_manager")
    fake_mgr.Error = FakeMgrErr  # type: ignore[attr-defined]
    fake_mgr_dbapi = types.ModuleType("adbc_driver_manager.dbapi")

    def fake_mgr_connect(*args: object, **kwargs: object) -> object:
        opts = kwargs.get("db_kwargs")
        uri = str(opts.get("uri", "")) if isinstance(opts, dict) else ""
        if "missing_driver" in uri:
            raise FakeMgrErr(f"cannot find driver mssql for {uri}")
        if "not_found_driver" in uri:
            raise FakeMgrErr(f"NOT_FOUND: [Driver Manager] Could not load 'mssql' for {uri}")
        raise FakeMgrErr(f"login failed for {uri}")

    fake_mgr_dbapi.connect = fake_mgr_connect  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "adbc_driver_manager", fake_mgr)
    monkeypatch.setitem(sys.modules, "adbc_driver_manager.dbapi", fake_mgr_dbapi)

    with pytest.raises(MissingDependencyError, match="dbc install mssql"):
        pg.connect("mssql://sa:S3cret@missing_driver/cdm")
    with pytest.raises(MissingDependencyError, match="dbc install mssql"):
        pg.connect("mssql://sa:S3cret@not_found_driver/cdm")
    with pytest.raises(DatabaseError) as sql_err:
        pg.connect("sqlserver://sa:TopS3cret!@dbhost:1433/cdm")
    assert "TopS3cret!" not in str(sql_err.value)


def test_databricks_literal_backslash_escaping() -> None:
    assert DatabricksDialect().literal("item's\\path") == "'item\\'s\\\\path'"
    assert PostgresDialect().literal("item's") == "'item''s'"
    assert SqlServerDialect().literal("item's") == "'item''s'"


def test_spellings_uses_cross_database_schemata_on_sqlserver() -> None:
    from prognos._database import _spellings

    seen: list[str] = []

    class FakeAdapter:
        dialect = SqlServerDialect()

        def fetch_arrow(self, sql: str) -> pa.Table:
            seen.append(sql)
            return pa.table({"name": ["dbo"]})

    assert _spellings(FakeAdapter(), "mydb.dbo") == ["dbo"]  # type: ignore[arg-type]
    assert len(seen) == 1
    assert "FROM [mydb].information_schema.schemata" in seen[0]
    assert "catalog_name" not in seen[0]


def test_concept_groups_descendants_and_base_sql_all_dialects() -> None:
    """Client-side ancestor base and filtered group SQL render across all 4 dialects."""
    desc_table = "obs_cids"
    for dialect_name in ("duckdb", "postgresql", "sqlserver", "databricks"):
        d = dialect_for(dialect_name)
        cdm_schema = (
            "db.dbo"
            if dialect_name == "sqlserver"
            else ("prod.cdm" if dialect_name == "databricks" else "cdm")
        )
        cohort_ref = d.qualify(
            "db.results" if dialect_name == "sqlserver" else "prod.results", "cohort"
        )
        rows_ref = d.temp_table_ref(
            "prognos_rows",
            work_schema="prod.scratch" if dialect_name == "databricks" else None,
        )
        ctx = ExtractionContext(
            dialect=dialect_name,
            cdm_schema=cdm_schema,
            cohort_table=rows_ref,
            generated_cohorts=cohort_ref,
        )
        single_sql, enc_single, flags_single = concepts_base_sql(
            [Concepts(domain="condition", ancestors=True, window=Window(-365, -1))],
            ctx,
            exclude_concepts=(123,),
        )
        assert enc_single == 0
        assert flags_single == []
        assert "SELECT DISTINCT" in single_sql
        assert "123" in single_sql
        assert "concept_ancestor" in single_sql

        multi_sql, enc_multi, flags_multi = concepts_base_sql(
            [
                Concepts(domain="condition", ancestors=True, window=Window(-365, -1)),
                Concepts(domain="condition", ancestors=True, window=Window(-30, -1)),
                Concepts(domain="condition", ancestors=True, window=Window(-90, 0)),
            ],
            ctx,
        )
        assert enc_multi is None
        assert flags_multi == [0, 1, 2]
        assert "_w0" in multi_sql and "_w1" in multi_sql and "_w2" in multi_sql
        assert "GROUP BY c.row_id" in multi_sql

        drug_sql = concept_groups_for_descendants_sql(
            d, cdm_schema, "drug", eras=False, descendants_table=desc_table
        )
        drug_era_sql = concept_groups_for_descendants_sql(
            d, cdm_schema, "drug", eras=True, descendants_table=desc_table
        )
        cond_sql = concept_groups_for_descendants_sql(
            d, cdm_schema, "condition", eras=False, descendants_table=desc_table
        )
        for sql in (drug_sql, drug_era_sql, cond_sql):
            assert f"INNER JOIN {desc_table} d ON d.concept_id = ca.descendant_concept_id" in sql
            assert "SELECT DISTINCT" in sql
        assert "Ingredient" not in drug_sql
        assert "Ingredient" in drug_era_sql
        assert "Clinical finding" not in cond_sql
        assert "441840" in cond_sql
