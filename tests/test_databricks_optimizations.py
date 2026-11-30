"""Tests for Databricks SQL, upload, UC Volume staging, and sqlopt optimizations."""

from __future__ import annotations

import sys
import tempfile
import types
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pyarrow as pa
import pytest

import prognos as pg
from prognos._cohorts.circe import GENERATED_COHORT_TABLE, cohort_statements
from prognos._db.connection import (
    ENV_DATABRICKS_STAGING_VOLUME,
    DbApiAdapter,
    DuckDBAdapter,
    ScratchSpace,
    _databricks_sql_upload,
    resolve_databricks_staging_volume,
    validate_databricks_staging_volume,
)
from prognos._db.covariates import (
    DATABRICKS_BROADCAST_MAX_ROWS,
    _concept_names,
    cohort_presence_sql,
    cohort_select_hint,
    concept_counts_sql,
    concept_groups_for_descendants_sql,
    concepts_base_sql,
    concepts_multi_window_sql,
    concepts_sql,
    demographics_sql,
    measurement_values_sql,
    run_analyses,
)
from prognos._db.dialect import DatabricksDialect, PostgresDialect
from prognos._db.events import events_sql
from prognos._db.risk_scores import risk_score_sql
from prognos._errors import DatabaseError
from prognos._sqlopt.config import OptimizeConfig
from prognos._sqlopt.dialects import dialect_spec
from prognos._sqlopt.lexer import classify_statement
from prognos._sqlopt.passes.databricks_views import apply_databricks_temp_views
from prognos._sqlopt.pipeline import compile_circe_plan
from prognos._sqlopt.profile import SessionProfile
from prognos.covariates import (
    CohortPresence,
    ConceptCounts,
    Concepts,
    Demographics,
    Events,
    MeasurementValues,
    RiskScore,
    Window,
)
from prognos.extend import ExtractionContext

FIXTURES = Path(__file__).parent / "fixtures" / "cohorts"


class _RecordingDbxCursor:
    def __init__(self, log: list[str], *, fail_on: str | None = None) -> None:
        self._log = log
        self._fail_on = fail_on

    def execute(self, sql: str) -> None:
        self._log.append(sql)
        if self._fail_on is not None and self._fail_on in sql:
            raise RuntimeError(f"simulated failure on {self._fail_on}")

    def fetchall_arrow(self) -> pa.Table:
        return pa.table({})

    def close(self) -> None:
        pass


class _RecordingDbxConn:
    def __init__(self, *, fail_on: str | None = None) -> None:
        self.executed: list[str] = []
        self._fail_on = fail_on

    def cursor(self) -> _RecordingDbxCursor:
        return _RecordingDbxCursor(self.executed, fail_on=self._fail_on)

    def commit(self) -> None:
        pass

    def close(self) -> None:
        pass


def test_databricks_fast_ctas_values_upload_and_chunking() -> None:
    """Databricks uploads use atomic CREATE OR REPLACE TABLE ... FROM VALUES with byte budgeting."""
    conn = _RecordingDbxConn()
    adapter = DbApiAdapter(conn, DatabricksDialect(), work_schema="prod.scratch")

    # Empty table: single atomic CREATE OR REPLACE TABLE with typed columns (no pre-DROP).
    empty = pa.table({"row_id": pa.array([], pa.int64()), "label": pa.array([], pa.string())})
    ref0 = adapter.upload_scratch("empty_rows", empty)
    assert ref0 == "`prod`.`scratch`.`empty_rows`"
    assert len(conn.executed) == 1
    assert conn.executed[0].startswith("CREATE OR REPLACE TABLE `prod`.`scratch`.`empty_rows` (")
    assert "`row_id` BIGINT" in conn.executed[0]
    assert "`label` STRING" in conn.executed[0]

    # Mixed types including NULLs, dates, non-finite float, quotes, backslashes: 1 single statement!
    conn.executed.clear()
    mixed = pa.table(
        {
            "row_id": pa.array([0, 1], pa.int64()),
            "index_date": pa.array([date(2020, 1, 2), None], pa.date32()),
            "score": pa.array([1.25, float("nan")], pa.float64()),
            "note": pa.array(["O'Brien\\x", None], pa.string()),
        }
    )
    ref_m = adapter.upload_scratch("mixed_rows", mixed)
    assert ref_m == "`prod`.`scratch`.`mixed_rows`"
    assert len(conn.executed) == 1
    sql = conn.executed[0]
    assert sql.startswith("CREATE OR REPLACE TABLE `prod`.`scratch`.`mixed_rows` AS\n")
    assert "CAST(_t.`row_id` AS BIGINT) AS `row_id`" in sql
    assert "CAST(_t.`index_date` AS DATE) AS `index_date`" in sql
    assert "FROM VALUES\n" in sql
    assert "AS _t(`row_id`, `index_date`, `score`, `note`)" in sql
    assert "DATE '2020-01-02'" in sql
    assert "'O\\'Brien\\\\x'" in sql

    # 62,000 cohort rows (row_id, person_id, index_date) fit in ONE single CTAS commit!
    conn.executed.clear()
    cohort_62k = pa.table(
        {
            "row_id": pa.array(list(range(62_000)), pa.int64()),
            "person_id": pa.array(list(range(100_000, 162_000)), pa.int64()),
            "index_date": pa.array([date(2020, 5, 14)] * 62_000, pa.date32()),
        }
    )
    adapter.upload_scratch("cohort_62k", cohort_62k)
    assert len(conn.executed) == 1
    assert conn.executed[0].startswith("CREATE OR REPLACE TABLE")
    assert len(conn.executed[0]) < 4_000_000

    # Byte-budget and max_rows splitting uses 1 CTAS + subsequent INSERT INTO batches.
    conn.executed.clear()
    big = pa.table(
        {
            "id": pa.array(list(range(25)), pa.int64()),
            "payload": pa.array(["x" * 40] * 25, pa.string()),
        }
    )
    _databricks_sql_upload(adapter, "chunked_rows", big, work_schema="prod.scratch", max_rows=10)
    assert len(conn.executed) == 3
    assert conn.executed[0].startswith("CREATE OR REPLACE TABLE")
    assert conn.executed[1].startswith("INSERT INTO `prod`.`scratch`.`chunked_rows`")
    assert conn.executed[2].startswith("INSERT INTO `prod`.`scratch`.`chunked_rows`")

    # Byte budget triggers splitting even when row count < max_rows.
    conn.executed.clear()
    _databricks_sql_upload(
        adapter, "byte_chunked", big, work_schema="prod.scratch", max_rows=10_000, max_bytes=300
    )
    assert len(conn.executed) > 3
    assert conn.executed[0].startswith("CREATE OR REPLACE TABLE")


def test_databricks_volume_staging_and_fallback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """UC Volume staging uses PUT + read_files + REMOVE above 10k rows and falls back cleanly."""
    assert (
        validate_databricks_staging_volume("/Volumes/main/scratch/stage/")
        == "/Volumes/main/scratch/stage"
    )
    for bad in (
        "/tmp/local",
        "/Volumes/cat/only_two",
        "/Volumes/a/b/c'; DROP TABLE x",
        "/Volumes/a/../b/c",
    ):
        with pytest.raises(DatabaseError, match="staging_volume"):
            validate_databricks_staging_volume(bad)

    monkeypatch.setenv(ENV_DATABRICKS_STAGING_VOLUME, "/Volumes/env_cat/env_sch/vol")
    assert resolve_databricks_staging_volume() == "/Volumes/env_cat/env_sch/vol"
    assert (
        resolve_databricks_staging_volume("/Volumes/url_cat/url_sch/vol")
        == "/Volumes/url_cat/url_sch/vol"
    )
    monkeypatch.delenv(ENV_DATABRICKS_STAGING_VOLUME, raising=False)
    assert resolve_databricks_staging_volume() is None

    # Table <= 10,000 rows uses single-commit CTAS VALUES even when staging_volume is set.
    conn = _RecordingDbxConn()
    adapter = DbApiAdapter(
        conn,
        DatabricksDialect(),
        work_schema="prod.scratch",
        staging_volume="/Volumes/prod/scratch/stage",
    )
    small = pa.table({"id": pa.array(list(range(100)), pa.int64())})
    adapter.upload_scratch("small_tbl", small)
    assert len(conn.executed) == 1
    assert conn.executed[0].startswith("CREATE OR REPLACE TABLE")
    assert "PUT " not in conn.executed[0]

    # Table > 10,000 rows stages Parquet via PUT -> CREATE OR REPLACE read_files -> REMOVE.
    conn.executed.clear()
    large = pa.table(
        {
            "row_id": pa.array(list(range(10_005)), pa.int64()),
            "person_id": pa.array(list(range(10_005)), pa.int64()),
        }
    )
    ref = adapter.upload_scratch("large_tbl", large)
    assert ref == "`prod`.`scratch`.`large_tbl`"
    assert len(conn.executed) == 3
    assert conn.executed[0].startswith("PUT '")
    assert "/Volumes/prod/scratch/stage/prognos_" in conn.executed[0]
    assert conn.executed[0].endswith(".parquet' OVERWRITE")
    # POSIX forward slashes (Windows-safe) in local temp path.
    assert "\\" not in conn.executed[0].split(" INTO ")[0]
    assert "CREATE OR REPLACE TABLE `prod`.`scratch`.`large_tbl` AS" in conn.executed[1]
    assert "CAST(`row_id` AS BIGINT) AS `row_id`" in conn.executed[1]
    assert "FROM read_files('/Volumes/prod/scratch/stage/prognos_" in conn.executed[1]
    assert "format => 'parquet')" in conn.executed[1]
    assert conn.executed[2].startswith("REMOVE '/Volumes/prod/scratch/stage/prognos_")

    # If PUT fails (e.g. unconfigured staging_allowed_local_path), fall back to CTAS VALUES.
    failing_conn = _RecordingDbxConn(fail_on="PUT ")
    failing_adapter = DbApiAdapter(
        failing_conn,
        DatabricksDialect(),
        work_schema="prod.scratch",
        staging_volume="/Volumes/prod/scratch/stage",
    )
    with caplog.at_level("WARNING", logger="prognos"):
        ref_fb = failing_adapter.upload_scratch("fb_tbl", large)
    assert ref_fb == "`prod`.`scratch`.`fb_tbl`"
    assert "falling back to batched SQL VALUES" in caplog.text
    assert failing_conn.executed[0].startswith("PUT ")
    assert any(
        s.startswith("CREATE OR REPLACE TABLE `prod`.`scratch`.`fb_tbl` AS\nSELECT ")
        and "FROM VALUES" in s
        for s in failing_conn.executed[1:]
    )
    # REMOVE is not called when PUT itself failed.
    assert not any(s.startswith("REMOVE ") for s in failing_conn.executed)


def test_databricks_connect_url_and_open_conn_staging_volume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """databricks:// URL passes staging_allowed_local_path only when staging_volume is set."""
    captured_kwargs: list[dict[str, object]] = []

    class FakeDbxCursor:
        def execute(self, sql: str) -> None:
            pass

        def fetchall_arrow(self) -> pa.Table:
            return pa.table(
                {
                    "person_id": [1],
                    "cdm_source_name": ["dbx-cdm"],
                    "cdm_version": ["5.4"],
                    "vocabulary_version": ["v5"],
                    "source_release_date": pa.array([None], pa.date32()),
                }
            )

        def close(self) -> None:
            pass

    class FakeDbxConn:
        __module__ = "databricks.sql.client"

        def cursor(self) -> FakeDbxCursor:
            return FakeDbxCursor()

        def commit(self) -> None:
            pass

        def close(self) -> None:
            pass

    def fake_connect(**kwargs: object) -> FakeDbxConn:
        captured_kwargs.append(kwargs)
        return FakeDbxConn()

    fake_pkg = types.ModuleType("databricks")
    fake_sql = types.ModuleType("databricks.sql")
    fake_sql.connect = fake_connect  # type: ignore[attr-defined]
    fake_pkg.sql = fake_sql  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "databricks", fake_pkg)
    monkeypatch.setitem(sys.modules, "databricks.sql", fake_sql)
    monkeypatch.delenv(ENV_DATABRICKS_STAGING_VOLUME, raising=False)

    # Without staging_volume: staging_allowed_local_path is NOT passed.
    with pg.connect(
        "databricks://token:tok@adb.example.com?http_path=/sql/1.0/warehouses/w1",
        cdm_schema="main.cdm",
        work_schema="main.scratch",
    ) as cdm_no_vol:
        assert "staging_allowed_local_path" not in captured_kwargs[-1]
        assert isinstance(cdm_no_vol._adapter, DbApiAdapter)
        assert cdm_no_vol._adapter.can_fast_upload(100_000) is True
        assert cdm_no_vol._adapter.can_fast_upload(500_000) is False

    # With ?staging_volume=: staging_allowed_local_path=[tempfile.gettempdir()] IS passed.
    with pg.connect(
        "databricks://token:tok@adb.example.com"
        "?http_path=/sql/1.0/warehouses/w1"
        "&staging_volume=/Volumes/main/scratch/stage",
        cdm_schema="main.cdm",
        work_schema="main.scratch",
    ) as cdm_vol:
        assert captured_kwargs[-1]["staging_allowed_local_path"] == [tempfile.gettempdir()]
        assert isinstance(cdm_vol._adapter, DbApiAdapter)
        assert cdm_vol._adapter.can_fast_upload(1_000_000) is True

    # Open PEP 249 databricks.sql connection picks up PROGNOS_DATABRICKS_STAGING_VOLUME.
    monkeypatch.setenv(ENV_DATABRICKS_STAGING_VOLUME, "/Volumes/main/scratch/env_stage")
    with pg.connect(FakeDbxConn(), cdm_schema="main.cdm", work_schema="main.scratch") as cdm_open:
        assert isinstance(cdm_open._adapter, DbApiAdapter)
        assert cdm_open._adapter._staging_volume == "/Volumes/main/scratch/env_stage"
        assert cdm_open._adapter.can_fast_upload(1_000_000) is True


def test_databricks_can_fast_upload_and_fetchmany_batch_size() -> None:
    """Adapter.can_fast_upload distinguishes Databricks, generic DB-API, and DuckDB."""
    import duckdb

    duck = duckdb.connect()
    try:
        assert DuckDBAdapter(duck).can_fast_upload(5_000_000) is True
    finally:
        duck.close()

    generic_pg = DbApiAdapter(_RecordingDbxConn(), PostgresDialect())
    assert generic_pg.can_fast_upload(10_000) is True
    assert generic_pg.can_fast_upload(10_001) is False

    dbx_no_vol = DbApiAdapter(_RecordingDbxConn(), DatabricksDialect(), work_schema="cat.s")
    assert dbx_no_vol.can_fast_upload(250_000) is True
    assert dbx_no_vol.can_fast_upload(250_001) is False

    # fetchmany_arrow uses 262,144 batch size (4x larger Cloud Fetch chunks).
    seen_sizes: list[int] = []

    class ManyOnlyCursor:
        def __init__(self) -> None:
            self._done = False

        def execute(self, sql: str) -> None:
            pass

        def fetchmany_arrow(self, size: int) -> pa.Table:
            seen_sizes.append(size)
            if not self._done:
                self._done = True
                return pa.table({"x": [1, 2]})
            return pa.table({"x": pa.array([], pa.int64())})

        def close(self) -> None:
            pass

    class ManyOnlyConn:
        def cursor(self) -> ManyOnlyCursor:
            return ManyOnlyCursor()

        def commit(self) -> None:
            pass

        def close(self) -> None:
            pass

    many_adapter = DbApiAdapter(ManyOnlyConn(), DatabricksDialect(), work_schema="cat.s")
    assert many_adapter.fetch_arrow("SELECT 1").num_rows == 2
    assert seen_sizes[0] == 262_144


def test_databricks_zero_ddl_concept_lookups_and_broadcast_hints() -> None:
    """Databricks uses chunked IN (...) for concept/ancestor lookups and bounded BROADCAST(c)."""

    # 1. _concept_names executes 0 CREATE/DROP/INSERT statements on Databricks.
    class FakeConceptAdapter(DbApiAdapter):
        def __init__(self) -> None:
            super().__init__(_RecordingDbxConn(), DatabricksDialect(), work_schema="cat.scratch")
            self.queries: list[str] = []

        def fetch_arrow(self, sql: str) -> pa.Table:
            self.queries.append(sql)
            return pa.table(
                {
                    "concept_id": pa.array([101, 202], type=pa.int64()),
                    "concept_name": pa.array(["Aspirin", "Headache"], type=pa.string()),
                }
            )

    fake = FakeConceptAdapter()
    with ScratchSpace(fake, optimize=True) as scratch:
        names = _concept_names(fake, "cat.cdm", {101, 202}, scratch)
    assert names == {101: "Aspirin", 202: "Headache"}
    assert len(fake.queries) == 1
    assert "WHERE k.concept_id IN (101, 202)" in fake.queries[0]
    assert fake._connection.executed == []  # ZERO DDL / scratch uploads!

    # 2. concept_groups_for_descendants_sql renders valid IN (...) for both drug and condition.
    dbx = DatabricksDialect()
    drug_in = concept_groups_for_descendants_sql(
        dbx, "cat.cdm", "drug", eras=False, descendant_ids=[10, 20]
    )
    cond_in = concept_groups_for_descendants_sql(
        dbx, "cat.cdm", "condition", eras=False, descendant_ids=[30, 40]
    )
    assert "SELECT DISTINCT" in drug_in
    assert "WHERE ca.descendant_concept_id IN (10, 20) AND g.concept_id <> 0" in drug_in
    assert "INNER JOIN" in drug_in and "d.concept_id" not in drug_in
    assert "SELECT DISTINCT" in cond_in
    assert cond_in.endswith("\nWHERE ca.descendant_concept_id IN (30, 40)")
    assert "d.concept_id" not in cond_in

    # 3. Full client-side ancestor expansion on Databricks executes ZERO Delta DDL for obs concepts.
    class FakeAncestorAdapter(DbApiAdapter):
        def __init__(self) -> None:
            super().__init__(_RecordingDbxConn(), DatabricksDialect(), work_schema="cat.scratch")
            self.fetched: list[str] = []

        def fetch_batches(self, sql: str, *, batch_size: int = 65_536) -> Iterator[pa.RecordBatch]:
            self.fetched.append(sql)
            tbl = pa.table(
                {
                    "row_id": pa.array([0, 1], type=pa.int32()),
                    "concept_id": pa.array([316866, 201820], type=pa.int64()),
                }
            )
            yield from tbl.to_batches()

        def fetch_arrow(self, sql: str) -> pa.Table:
            self.fetched.append(sql)
            if "concept_ancestor" in sql:
                return pa.table(
                    {
                        "descendant_concept_id": pa.array([316866], type=pa.int64()),
                        "ancestor_concept_id": pa.array([321887], type=pa.int64()),
                    }
                )
            return pa.table(
                {
                    "concept_id": pa.array([316866, 201820, 321887], type=pa.int64()),
                    "concept_name": pa.array(["HTN", "DM", "CV"], type=pa.string()),
                }
            )

    anc_adapter = FakeAncestorAdapter()
    ctx_small = ExtractionContext(
        dialect="databricks",
        cdm_schema="cat.cdm",
        cohort_table="`cat`.`scratch`.`rows`",
        cohort_rows=50_000,
    )
    with ScratchSpace(anc_adapter, optimize=True) as scratch:
        covs, ref = run_analyses(
            anc_adapter,
            [Concepts(domain="condition", window=Window(-365, -1), ancestors=True)],
            ctx_small,
            scratch=scratch,
        )
    assert covs.num_rows == 3  # 2 base concepts + 1 ancestor group
    assert ref.num_rows == 3
    # Zero scratch tables uploaded/created/dropped for _OBS_CONCEPTS_TABLE or _KEYS_TABLE!
    assert anc_adapter._connection.executed == []
    assert any("SELECT /*+ BROADCAST(c) */ DISTINCT" in q for q in anc_adapter.fetched)
    assert any("WHERE ca.descendant_concept_id IN (" in q for q in anc_adapter.fetched)
    assert any("WHERE k.concept_id IN (" in q for q in anc_adapter.fetched)

    # 4. Broadcast hint gating: emitted ONLY for Databricks with 0 < cohort_rows <= 250_000,
    #    placed strictly after SELECT and BEFORE DISTINCT.
    ctx_huge = ExtractionContext(
        dialect="databricks",
        cdm_schema="cat.cdm",
        cohort_table="`cat`.`scratch`.`rows`",
        generated_cohorts="`cat`.`results`.`cohort`",
        cohort_rows=DATABRICKS_BROADCAST_MAX_ROWS + 1,
    )
    ctx_pg = ExtractionContext(
        dialect="postgresql",
        cdm_schema="cdm",
        cohort_table='"rows"',
        generated_cohorts='"results"."cohort"',
        cohort_rows=100,
    )
    ctx_none = ExtractionContext(
        dialect="databricks",
        cdm_schema="cat.cdm",
        cohort_table="`cat`.`scratch`.`rows`",
        generated_cohorts="`cat`.`results`.`cohort`",
        cohort_rows=None,
    )
    ctx_small_full = ExtractionContext(
        dialect="databricks",
        cdm_schema="cat.cdm",
        cohort_table="`cat`.`scratch`.`rows`",
        generated_cohorts="`cat`.`results`.`cohort`",
        cohort_rows=DATABRICKS_BROADCAST_MAX_ROWS,
    )
    assert cohort_select_hint(ctx_small_full) == "/*+ BROADCAST(c) */ "
    assert cohort_select_hint(ctx_huge) == ""
    assert cohort_select_hint(ctx_pg) == ""
    assert cohort_select_hint(ctx_none) == ""

    small_queries = [
        demographics_sql(Demographics(age="years", sex=True), ctx_small_full),
        concepts_sql(
            Concepts(domain="condition", window=Window(-365, -1)), ctx_small_full, names=False
        ),
        concepts_base_sql(
            [Concepts(domain="drug", ancestors=True, window=Window(-30, -1))], ctx_small_full
        )[0],
        concepts_multi_window_sql(
            [
                Concepts(domain="condition", window=Window(-365, -1)),
                Concepts(domain="condition", window=Window(-30, -1)),
            ],
            ctx_small_full,
        )[0],
        concept_counts_sql(ConceptCounts(domain="visit", window=Window(-90, -1)), ctx_small_full),
        measurement_values_sql(MeasurementValues(aggregate="last"), ctx_small_full),
        cohort_presence_sql(
            CohortPresence(cohorts=[pg.Cohort(4, name="x")], window=Window(-30, 0)),
            ctx_small_full,
        ),
        events_sql(Events(domains=["condition"], window=Window(-90, -1)), ctx_small_full),
        risk_score_sql(RiskScore(score="charlson"), ctx_small_full),
    ]
    for q in small_queries:
        assert "/*+ BROADCAST(c) */" in q, q
        # Never placed after DISTINCT (Spark requires hint immediately after SELECT).
        assert "SELECT DISTINCT /*+ BROADCAST(c) */" not in q, q

    for ctx_off in (ctx_huge, ctx_pg, ctx_none):
        assert "BROADCAST" not in concepts_sql(
            Concepts(domain="condition", window=Window(-365, -1)), ctx_off, names=False
        )
        assert "BROADCAST" not in events_sql(
            Events(domains=["condition"], window=Window(-90, -1)), ctx_off
        )
        assert "BROADCAST" not in risk_score_sql(RiskScore(score="charlson"), ctx_off)


def test_databricks_temp_views_unit_invariants() -> None:
    """databricks_temp_views converts single-consumer CTAS and protects multi-consumer/mutated."""
    spec = dialect_spec("databricks")

    # 1. Single-consumer linear chain -> unqualified TEMPORARY VIEWs + DROP VIEW IF EXISTS;
    #    multi-consumer self-joined step -> materialized CREATE OR REPLACE TABLE (pre-DROP fused);
    #    mutated table -> stays Delta table; target table -> untouched.
    stmts = [
        "DROP TABLE IF EXISTS `scratch`.pg1_single",
        "CREATE TABLE `scratch`.pg1_single USING DELTA AS SELECT 1 AS person_id",
        "DROP TABLE IF EXISTS `scratch`.pg1_selfjoin",
        (
            "CREATE TABLE `scratch`.pg1_selfjoin USING DELTA AS "
            "SELECT person_id FROM `scratch`.pg1_single"
        ),
        "DROP TABLE IF EXISTS `scratch`.pg1_mutated",
        "CREATE TABLE `scratch`.pg1_mutated USING DELTA AS SELECT 1 AS person_id",
        "INSERT INTO `scratch`.pg1_mutated SELECT 2 AS person_id",
        "DROP TABLE IF EXISTS `scratch`.pg1_final",
        (
            "CREATE TABLE `scratch`.pg1_final USING DELTA AS "
            "SELECT a.person_id FROM `scratch`.pg1_selfjoin a "
            "JOIN `scratch`.pg1_selfjoin b ON a.person_id = b.person_id "
            "JOIN `scratch`.pg1_mutated m ON m.person_id = a.person_id"
        ),
        "INSERT INTO `scratch`.`prognos_cohort` SELECT person_id FROM `scratch`.pg1_final",
        "TRUNCATE TABLE `scratch`.pg1_single",
        "DROP TABLE IF EXISTS `scratch`.pg1_single",
        "DROP TABLE IF EXISTS `scratch`.pg1_selfjoin",
        "DROP TABLE IF EXISTS `scratch`.pg1_mutated",
        "DROP TABLE IF EXISTS `scratch`.pg1_final",
    ]
    out, n_views, n_rep = apply_databricks_temp_views(
        stmts, spec, target_table="`scratch`.`prognos_cohort`"
    )
    assert n_views == 2  # pg1_single + pg1_final
    assert n_rep == 2  # pg1_selfjoin + pg1_mutated fused pre-DROP -> CREATE OR REPLACE

    assert out[0] == "CREATE OR REPLACE TEMPORARY VIEW `pg1_single` AS\nSELECT 1 AS person_id"
    assert out[1].startswith("CREATE OR REPLACE TABLE `scratch`.pg1_selfjoin USING DELTA AS")
    assert "FROM `pg1_single`" in out[1]
    assert out[2].startswith("CREATE OR REPLACE TABLE `scratch`.pg1_mutated USING DELTA AS")
    assert out[4].startswith("CREATE OR REPLACE TEMPORARY VIEW `pg1_final` AS\n")
    assert "FROM `pg1_final`" in out[5]
    # TRUNCATE on view removed; DROP TABLE converted to DROP VIEW IF EXISTS.
    assert not any("TRUNCATE" in s and "pg1_single" in s for s in out)
    assert "DROP VIEW IF EXISTS `pg1_single`" in out
    assert "DROP VIEW IF EXISTS `pg1_final`" in out
    assert "DROP TABLE IF EXISTS `scratch`.pg1_selfjoin" in out
    assert "DROP TABLE IF EXISTS `scratch`.pg1_mutated" in out
    # No qualified temp view names (Spark rejects TEMP_VIEW_NAME_TOO_MANY_NAME_PARTS).
    for s in out:
        info = classify_statement(s)
        if info.kind == "create_temp_view":
            assert info.target_ref is not None
            assert "." not in info.target_ref

    # 2. View chain depth cap materializes checkpoints to protect Spark Catalyst planning.
    chain_stmts: list[str] = []
    for k in range(6):
        src = "`cdm`.`person`" if k == 0 else f"`scratch`.pg1_s{k - 1}"
        chain_stmts.append(f"DROP TABLE IF EXISTS `scratch`.pg1_s{k}")
        chain_stmts.append(f"CREATE TABLE `scratch`.pg1_s{k} USING DELTA AS SELECT * FROM {src}")
    chain_stmts.append("INSERT INTO `scratch`.`prognos_cohort` SELECT * FROM `scratch`.pg1_s5")
    chain_out, chain_views, chain_rep = apply_databricks_temp_views(
        chain_stmts, spec, target_table="`scratch`.`prognos_cohort`", max_view_chain_depth=4
    )
    # s0..s3 become views (depths 1..4); s4 hits depth=4 checkpoint -> materialized Delta table;
    # s5 resets depth to 1 -> becomes a view!
    assert chain_views == 5
    assert chain_rep == 1
    assert any(
        s.startswith("CREATE OR REPLACE TABLE `scratch`.pg1_s4 USING DELTA AS") for s in chain_out
    )

    # 3. Lazy-view dependency lifetime: DROP TABLE / DROP VIEW of an upstream dependency
    #    must be deferred until AFTER the transitive materialized consumer executes, and
    #    non-adjacent pre-DROP before a view is still elided.
    lazy_stmts = [
        "DROP TABLE IF EXISTS `scratch`.pg1_qe",
        "CREATE OR REPLACE TABLE `scratch`.pg1_fc0 AS SELECT 1 AS person_id",
        (
            "CREATE TABLE `scratch`.pg1_pe USING DELTA AS "
            "SELECT a.person_id FROM `scratch`.pg1_fc0 a "
            "JOIN `scratch`.pg1_fc0 b ON a.person_id = b.person_id"
        ),
        "DROP TABLE IF EXISTS `scratch`.pg1_fc0",
        "CREATE TABLE `scratch`.pg1_qe USING DELTA AS SELECT person_id FROM `scratch`.pg1_pe",
        "DROP TABLE IF EXISTS `scratch`.pg1_pe",
        "CREATE TABLE `scratch`.pg1_ae1 USING DELTA AS SELECT person_id FROM `scratch`.pg1_qe",
        "DROP TABLE IF EXISTS `scratch`.pg1_qe",
        "CREATE TABLE `scratch`.pg1_inc USING DELTA AS SELECT person_id FROM `scratch`.pg1_ae1",
        "DROP TABLE IF EXISTS `scratch`.pg1_ae1",
        (
            "INSERT INTO `scratch`.`prognos_cohort` "
            "SELECT a.person_id FROM `scratch`.pg1_inc a "
            "JOIN `scratch`.pg1_inc b ON a.person_id = b.person_id"
        ),
        "DROP TABLE IF EXISTS `scratch`.pg1_inc",
    ]
    lazy_out, lazy_views, _ = apply_databricks_temp_views(
        lazy_stmts, spec, target_table="`scratch`.`prognos_cohort`"
    )
    assert lazy_views == 3  # pg1_pe, pg1_qe, pg1_ae1 (pg1_fc0 and pg1_inc stay Delta tables)
    # Non-adjacent pre-DROP of pg1_qe was elided.
    assert not any(s.startswith("DROP TABLE IF EXISTS `scratch`.pg1_qe") for s in lazy_out)
    # Materialized consumer pg1_inc executes BEFORE pg1_fc0, pg1_pe, pg1_ae1, pg1_qe are dropped!
    inc_idx = next(
        i for i, s in enumerate(lazy_out) if s.startswith("CREATE TABLE `scratch`.pg1_inc")
    )
    fc0_drop = next(
        i for i, s in enumerate(lazy_out) if s == "DROP TABLE IF EXISTS `scratch`.pg1_fc0"
    )
    pe_drop = next(i for i, s in enumerate(lazy_out) if s == "DROP VIEW IF EXISTS `pg1_pe`")
    ae1_drop = next(i for i, s in enumerate(lazy_out) if s == "DROP VIEW IF EXISTS `pg1_ae1`")
    qe_drop = next(i for i, s in enumerate(lazy_out) if s == "DROP VIEW IF EXISTS `pg1_qe`")
    assert fc0_drop > inc_idx
    assert pe_drop > inc_idx
    assert ae1_drop > inc_idx
    assert qe_drop > inc_idx

    # 4. Non-Databricks dialect is a strict no-op.
    pg_out, pg_v, pg_r = apply_databricks_temp_views(stmts, dialect_spec("postgresql"))
    assert pg_out == stmts and pg_v == 0 and pg_r == 0

    # 5. OptimizeConfig round-trips enable_databricks_temp_views cleanly.
    cfg = OptimizeConfig(enable_databricks_temp_views=False)
    assert OptimizeConfig.from_dict(cfg.to_dict()) == cfg


@pytest.mark.cohorts
def test_databricks_circe_plan_consolidated_codesets_and_temp_views() -> None:
    """Databricks Circe plans activate consolidated_codesets + databricks_temp_views cleanly."""
    pytest.importorskip("circe")
    celecoxib = (FIXTURES / "celecoxib.json").read_text(encoding="utf-8")
    raw = cohort_statements(
        celecoxib,
        "databricks",
        "catalog.cdm",
        "scratch",
        GENERATED_COHORT_TABLE,
        88,
        temp_emulation_schema="scratch",
        session_id="pgtest01",
    )
    prof = SessionProfile(dialect="databricks", work_schema="scratch")
    plan = compile_circe_plan(
        raw,
        dialect="databricks",
        cdm_schema="catalog.cdm",
        vocabulary_schema="catalog.cdm",
        target_schema="scratch",
        cohort_table=GENERATED_COHORT_TABLE,
        definition_json=celecoxib,
        profile=prof,
        databricks_session_id="pgtest01",
    )
    assert "consolidated_codesets" in plan.applied_passes
    assert "databricks_temp_views" in plan.applied_passes
    assert len(plan.steps) < len(raw)

    sqls = [s.sql for s in plan.steps]
    # Native Spark VALUES syntax in consolidated Codesets (no outer parens around VALUES).
    assert any("FROM VALUES\n" in s and "_cs_seed" in s for s in sqls)
    # Single-consumer steps use unqualified TEMPORARY VIEWs + DROP VIEW IF EXISTS.
    temp_views = [s for s in sqls if s.startswith("CREATE OR REPLACE TEMPORARY VIEW ")]
    assert len(temp_views) >= 3
    for tv in temp_views:
        info = classify_statement(tv)
        assert info.kind == "create_temp_view"
        assert info.target_ref is not None and "." not in info.target_ref
    # included_events is referenced twice by cohort_rows so it stays materialized as Delta!
    assert any(
        s.startswith("CREATE OR REPLACE TABLE `scratch`.`pgtest01included_events`") for s in sqls
    )
    # Cleanup steps match views -> DROP VIEW IF EXISTS and Delta tables -> DROP TABLE IF EXISTS.
    assert any(s.sql.startswith("DROP VIEW IF EXISTS `pgtest01") for s in plan.cleanup_steps)
    assert any(
        s.sql == "DROP TABLE IF EXISTS `scratch`.`pgtest01included_events`"
        for s in plan.cleanup_steps
    )
    # No redundant pre-DROP before CREATE OR REPLACE TABLE / TEMPORARY VIEW.
    create_indices = [
        idx
        for idx, s in enumerate(plan.steps)
        if s.sql.startswith(("CREATE OR REPLACE TABLE", "CREATE OR REPLACE TEMPORARY VIEW"))
    ]
    for idx in create_indices:
        if idx > 0:
            assert not plan.steps[idx - 1].sql.startswith("DROP TABLE IF EXISTS")

    # optimize=False preserves unmodified baseline statements (zero temp views).
    baseline = compile_circe_plan(
        raw,
        dialect="databricks",
        cdm_schema="catalog.cdm",
        vocabulary_schema="catalog.cdm",
        target_schema="scratch",
        cohort_table=GENERATED_COHORT_TABLE,
        definition_json=celecoxib,
        profile=prof,
        config=OptimizeConfig(enabled=False),
        databricks_session_id="pgtest01",
    )
    assert baseline.applied_passes == ()
    assert not any("TEMPORARY VIEW" in s.sql for s in baseline.steps)

    # ScratchManager on Databricks skips pre-DROP because CREATE OR REPLACE TABLE is atomic.
    conn = _RecordingDbxConn()
    adapter = DbApiAdapter(conn, DatabricksDialect(), work_schema="prod.scratch")
    with ScratchSpace(adapter, optimize=True) as sp:
        sp.create("rows", "SELECT 1 AS row_id")
        sp.upload("sample", pa.table({"person_id": pa.array([1, 2], pa.int64())}))
    # Before exit drops, neither create nor upload emitted a pre-DROP.
    assert conn.executed[0].startswith("CREATE OR REPLACE TABLE `prod`.`scratch`.`p")
    assert conn.executed[1].startswith("CREATE OR REPLACE TABLE `prod`.`scratch`.`p")
    assert conn.executed[2].startswith("DROP TABLE IF EXISTS `prod`.`scratch`.`p")
    assert conn.executed[3].startswith("DROP TABLE IF EXISTS `prod`.`scratch`.`p")


@pytest.mark.cohorts
def test_databricks_skips_unfiltered_primary_criteria_factoring() -> None:
    """Databricks skips unfiltered full-CDM fc_*_pe_* Delta writes while keeping temp views."""
    import json

    pytest.importorskip("circe")
    pe_nested_defn = json.dumps(
        {
            "ConceptSets": [
                {
                    "id": 0,
                    "name": "Inpatient",
                    "expression": {
                        "items": [{"concept": {"CONCEPT_ID": 9201}, "includeDescendants": False}]
                    },
                }
            ],
            "PrimaryCriteria": {
                "CriteriaList": [
                    {
                        "VisitOccurrence": {
                            "CodesetId": 0,
                            "CorrelatedCriteria": {
                                "Type": "ALL",
                                "CriteriaList": [
                                    {
                                        "Criteria": {"ConditionOccurrence": {"CodesetId": 0}},
                                        "StartWindow": {
                                            "Start": {"Days": 0, "Coeff": -1},
                                            "End": {"Days": 0, "Coeff": 1},
                                        },
                                        "Occurrence": {"Type": 2, "Count": 1},
                                    }
                                ],
                                "DemographicCriteriaList": [],
                                "Groups": [],
                            },
                        }
                    }
                ],
                "ObservationWindow": {"PriorDays": 0, "PostDays": 0},
                "PrimaryCriteriaLimit": {"Type": "All"},
            },
            "QualifiedLimit": {"Type": "First"},
            "ExpressionLimit": {"Type": "First"},
            "InclusionRules": [],
            "CensoringCriteria": [],
            "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
        }
    )
    raw = cohort_statements(
        pe_nested_defn,
        "databricks",
        "cat.cdm",
        "cat.scratch",
        GENERATED_COHORT_TABLE,
        938,
        temp_emulation_schema="cat.scratch",
        session_id="pgtest01",
    )
    plan = compile_circe_plan(
        raw,
        dialect="databricks",
        cdm_schema="cat.cdm",
        vocabulary_schema="cat.cdm",
        target_schema="cat.scratch",
        cohort_table=GENERATED_COHORT_TABLE,
        definition_json=pe_nested_defn,
        profile=SessionProfile(dialect="databricks", work_schema="cat.scratch"),
        databricks_session_id="pgtest01",
    )
    assert "criteria_factoring" not in plan.applied_passes
    assert "databricks_temp_views" in plan.applied_passes
    assert not any("fc_base_pe_" in s.sql or "fc_op_pe_" in s.sql for s in plan.steps)
