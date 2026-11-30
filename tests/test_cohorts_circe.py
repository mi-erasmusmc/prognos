"""Tests for Milestone 8 Part A: optional CircePy cohort generation (prognos[cohorts])."""

from __future__ import annotations

import builtins
import json
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest

import prognos as pg
from prognos._cohorts import (
    CIRCE_DIALECTS,
    GENERATED_COHORT_TABLE,
    cohort_statements,
    cohort_table_ddl,
    definition_cohort_id,
    definition_sha256,
    ensure_generated_cohorts,
    import_circe,
)
from prognos._cohorts.circe import _finish_sql
from prognos._db.dialect import DatabricksDialect, dialect_for
from prognos._errors import CohortError, DatabaseError, MissingDependencyError, SpecError
from prognos.covariates import CohortPresence, Covariates, Demographics, Window

FIXTURES = Path(__file__).parent / "fixtures" / "cohorts"

CELECOXIB_EXPECTED = {
    "celecoxib": 1800,
    "celecoxibAge40": 569,
    "celecoxibAge40Male": 266,
    "celecoxibCensored": 1750,
}


def _fixture_text(name: str) -> str:
    return (FIXTURES / f"{name}.json").read_text(encoding="utf-8")


# --- Unit tests that do NOT require ohdsi-circepy -----------------------------------------


def test_importing_cohorts_module_does_not_import_circe() -> None:
    code = (
        "import sys, prognos._cohorts, prognos._cohorts.circe; "
        "assert not any(m == 'circe' or m.startswith('circe.') for m in sys.modules)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_definition_cohort_id_is_deterministic_and_positive() -> None:
    raw = _fixture_text("celecoxib")
    cid = definition_cohort_id(raw)
    assert isinstance(cid, int)
    assert 0 < cid < (1 << 31)
    # Whitespace / key order differences yield the same id and sha256.
    reformatted = json.dumps(json.loads(raw), indent=4, sort_keys=False)
    assert definition_cohort_id(reformatted) == cid
    assert definition_sha256(reformatted) == definition_sha256(raw)
    # Matches Cohort.from_file.
    cohort = pg.Cohort.from_file(FIXTURES / "celecoxib.json")
    assert cohort.id == cid


def test_definition_helpers_reject_invalid_json() -> None:
    with pytest.raises(CohortError, match="not valid JSON"):
        definition_cohort_id("not json")
    with pytest.raises(CohortError, match="must be a JSON object"):
        definition_cohort_id("[1, 2, 3]")
    with pytest.raises(CohortError, match="not valid JSON"):
        definition_sha256("{bad")


def test_missing_circe_raises_missing_dependency_error(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "circe" or name.startswith("circe."):
            raise ImportError("No module named 'circe'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(MissingDependencyError, match=r'pip install "prognos\[cohorts\]"'):
        import_circe()


def test_ensure_generated_cohorts_requires_work_schema(tmp_path: Path) -> None:
    with pg.eunomia() as source_cdm:
        # Copy the DuckDB file and open read-only without work_schema.
        db_file = tmp_path / "ro.duckdb"
        source_cdm._adapter.execute(f"ATTACH '{db_file}' AS copy_db")
        for tbl in ("person", "observation_period", "cdm_source", "cohort"):
            source_cdm._adapter.execute(f"CREATE TABLE copy_db.{tbl} AS SELECT * FROM main.{tbl}")
        source_cdm._adapter.execute("DETACH copy_db")

    with pg.connect(db_file) as ro_cdm:
        assert ro_cdm.work_schema is None
        with pytest.raises(CohortError, match="work_schema"):
            ensure_generated_cohorts(ro_cdm, [(1, _fixture_text("celecoxib"))])


def test_ensure_generated_cohorts_rejects_conflicting_definitions_with_same_id() -> None:
    with pg.eunomia() as cdm:
        with pytest.raises(CohortError, match="share cohort id 42"):
            ensure_generated_cohorts(
                cdm,
                [
                    (42, _fixture_text("celecoxib")),
                    (42, _fixture_text("celecoxibAge40")),
                ],
            )


# --- CircePy SQL compilation & generation tests ------------------------------------------


@pytest.mark.cohorts
def test_invalid_circe_json_raises_cohort_error() -> None:
    pytest.importorskip("circe")
    with pytest.raises(CohortError, match="could not be compiled by Circe"):
        cohort_statements("{}", "duckdb", "main", "main", GENERATED_COHORT_TABLE, 1)
    with pytest.raises(CohortError, match="could not be compiled by Circe"):
        cohort_statements(
            json.dumps({"PrimaryCriteria": {"CriteriaList": []}}),
            "duckdb",
            "main",
            "main",
            GENERATED_COHORT_TABLE,
            1,
        )


@pytest.mark.cohorts
def test_leftover_template_param_raises_cohort_error() -> None:
    pytest.importorskip("circe")
    circe = import_circe()
    with pytest.raises(CohortError, match="unrendered parameters"):
        _finish_sql(
            circe,
            "SELECT * FROM @cdm_database_schema.person WHERE id = @missing_param;",
            "duckdb",
            {"cdm_database_schema": "main"},
        )


@pytest.mark.cohorts
@pytest.mark.parametrize(
    "dialect",
    sorted(CIRCE_DIALECTS),
    ids=[f"dialect_{d}" for d in sorted(CIRCE_DIALECTS)],
)
def test_multi_dialect_offline_sql_generation(dialect: str) -> None:
    pytest.importorskip("circe")
    ddl = cohort_table_ddl(dialect, "work", GENERATED_COHORT_TABLE)
    assert len(ddl) == 1
    assert "prognos_cohort" in ddl[0]
    assert not ddl[0].endswith(";")
    if dialect == "databricks":
        assert "DELTA" in ddl[0].upper()

    for name in (*CELECOXIB_EXPECTED, "gi_bleed"):
        temp_schema = "work" if dialect == "databricks" else None
        session_id = "pgabc123" if dialect == "databricks" else None
        stmts = cohort_statements(
            _fixture_text(name),
            dialect,
            "cdm",
            "work",
            GENERATED_COHORT_TABLE,
            777,
            vocabulary_schema="vocab",
            temp_emulation_schema=temp_schema,
            session_id=session_id,
        )
        assert len(stmts) >= 10
        assert all(s and not s.endswith(";") for s in stmts)
        joined = "\n".join(stmts)
        assert dialect_for(dialect).qualify("work", GENERATED_COHORT_TABLE) in joined
        assert "777" in joined
        if dialect == "databricks":
            assert "`work`.pgabc123" in joined
        elif dialect == "sqlserver":
            assert "#Codesets" in joined
        else:
            assert "CREATE TEMP TABLE" in joined


@pytest.mark.slow
@pytest.mark.cohorts
def test_generate_all_fixtures_on_eunomia_and_preserve_site_cohort_table() -> None:
    pytest.importorskip("circe")
    with pg.eunomia() as cdm:
        before_cohort = cdm._adapter.fetch_arrow(
            "SELECT cohort_definition_id, subject_id, cohort_start_date, cohort_end_date "
            "FROM main.cohort ORDER BY 1, 2, 3, 4"
        )
        pairs = [
            (idx, _fixture_text(name))
            for idx, name in enumerate((*CELECOXIB_EXPECTED, "gi_bleed"), start=101)
        ]
        table = ensure_generated_cohorts(cdm, pairs)
        assert table == '"main"."prognos_cohort"'
        assert cdm._adapter.table_exists("main", GENERATED_COHORT_TABLE)

        counts = cdm._count_cohorts_in_table(table, [cid for cid, _ in pairs])
        for (cid, _), name in zip(pairs, (*CELECOXIB_EXPECTED, "gi_bleed"), strict=True):
            if name in CELECOXIB_EXPECTED:
                assert counts[cid] == CELECOXIB_EXPECTED[name], name
            else:
                assert counts[cid] > 0

        # Existing main.cohort table was never mutated.
        after_cohort = cdm._adapter.fetch_arrow(
            "SELECT cohort_definition_id, subject_id, cohort_start_date, cohort_end_date "
            "FROM main.cohort ORDER BY 1, 2, 3, 4"
        )
        assert after_cohort.equals(before_cohort)


@pytest.mark.cohorts
def test_session_cache_skips_identical_and_regenerates_changed_definition() -> None:
    pytest.importorskip("circe")
    with pg.eunomia() as cdm:
        celecoxib = _fixture_text("celecoxib")
        age40 = _fixture_text("celecoxibAge40")

        table = ensure_generated_cohorts(cdm, [(500, celecoxib)])
        assert cdm._count_cohorts_in_table(table, [500])[500] == 1800

        # Second call with identical definition (even reformatted) executes no SQL.
        before_stmts = len(cdm._adapter.statements)
        reformatted = json.dumps(json.loads(celecoxib), indent=2)
        ensure_generated_cohorts(cdm, [(500, reformatted)])
        assert len(cdm._adapter.statements) == before_stmts

        # Same cohort id with a different definition triggers regeneration.
        ensure_generated_cohorts(cdm, [(500, age40)])
        assert len(cdm._adapter.statements) > before_stmts
        assert cdm._count_cohorts_in_table(table, [500])[500] == 569


@pytest.mark.cohorts
def test_sql_failure_cleans_up_temp_tables_on_duckdb(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("circe")
    with pg.eunomia() as cdm:
        adapter = cdm._adapter
        real_execute = adapter.execute
        fail_next_insert = {"triggered": False}

        def failing_execute(sql: str) -> None:
            if not fail_next_insert["triggered"] and 'INSERT INTO "main"."prognos_cohort"' in sql:
                fail_next_insert["triggered"] = True
                raise DatabaseError("simulated failure mid-generation")
            real_execute(sql)

        monkeypatch.setattr(adapter, "execute", failing_execute)
        with pytest.raises(DatabaseError, match="simulated failure"):
            ensure_generated_cohorts(cdm, [(901, _fixture_text("celecoxibAge40Male"))])

        assert fail_next_insert["triggered"]
        # Failed cohort is NOT cached.
        assert 901 not in cdm._generated_cohorts
        # Temp tables created before the failure were cleaned up.
        for temp_name in ("Codesets", "qualified_events", "included_events", "final_cohort"):
            with pytest.raises(DatabaseError):
                adapter.fetch_arrow(f"SELECT * FROM {temp_name}")

        # Subsequent generation succeeds cleanly with no lingering temp-table collision.
        monkeypatch.setattr(adapter, "execute", real_execute)
        table = ensure_generated_cohorts(cdm, [(901, _fixture_text("celecoxibAge40Male"))])
        assert cdm._count_cohorts_in_table(table, [901])[901] == 266


@pytest.mark.cohorts
def test_sql_failure_cleans_up_databricks_emulated_tables() -> None:
    pytest.importorskip("circe")

    class _FakeDatabricksAdapter:
        dialect = DatabricksDialect()

        def __init__(self) -> None:
            self.executed: list[str] = []

        def table_exists(self, schema: str, table: str) -> bool:
            return True

        def execute(self, sql: str) -> None:
            self.executed.append(sql)
            if "INSERT INTO `scratch`.`prognos_cohort`" in sql:
                raise DatabaseError("simulated databricks failure")

    class _FakeCdm:
        work_schema = "scratch"
        cdm_schema = "catalog.cdm"

        def __init__(self) -> None:
            self._adapter = _FakeDatabricksAdapter()
            self._generated_cohorts: dict[int, str] = {}

    fake = _FakeCdm()
    with pytest.raises(DatabaseError, match="simulated databricks failure"):
        ensure_generated_cohorts(fake, [(88, _fixture_text("celecoxib"))])  # type: ignore[arg-type]

    assert 88 not in fake._generated_cohorts
    drops = [
        s
        for s in fake._adapter.executed
        if s.startswith(("DROP TABLE IF EXISTS `scratch`.", "DROP VIEW IF EXISTS `pg"))
    ]
    # Cleanup dropped emulated scratch tables and temporary views after the failure.
    assert any("Codesets" in s for s in drops)
    assert any("final_cohort" in s for s in drops)
    assert any(s.startswith("DROP TABLE IF EXISTS `scratch`.") for s in drops)
    assert any(s.startswith("DROP VIEW IF EXISTS `pg") for s in drops)


@pytest.mark.slow
@pytest.mark.cohorts
def test_mixed_existing_and_generated_cohorts_in_extract_and_cache(tmp_path: Path) -> None:
    pytest.importorskip("circe")
    with pg.eunomia() as cdm:
        target_def = pg.Cohort.from_file(FIXTURES / "celecoxib.json")
        outcome_existing = pg.Cohort(3, name="GI bleed existing")
        cov_existing = pg.Cohort(2, name="Diclofenac existing")
        cov_generated_file = pg.Cohort.from_file(FIXTURES / "celecoxibAge40.json")
        cov_generated_noid = pg.Cohort(
            name="Celecoxib 40+ Male", definition=_fixture_text("celecoxibAge40Male")
        )
        covariates = Covariates(
            [
                Demographics(),
                CohortPresence(
                    cohorts=[cov_existing, cov_generated_file, cov_generated_noid],
                    window=Window(-365, 0),
                ),
            ]
        )
        problem = pg.Problem(
            target=target_def,
            outcome=outcome_existing,
            time_at_risk=pg.TimeAtRisk(1, 365),
        )
        data = pg.extract(problem, cdm, covariates=covariates, cache=tmp_path)
        ref_names = set(data.covariate_data.reference.column("name").to_pylist())
        assert any("celecoxibAge40" in n for n in ref_names)
        assert any("Celecoxib 40+ Male" in n for n in ref_names)
        assert data.population.num_rows > 0

        # Cache must distinguish existing Cohort(1) from generated Cohort(1, definition=age40).
        p_existing = pg.Problem(
            target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
        )
        p_generated_same_id = pg.Problem(
            target=pg.Cohort(1, definition=_fixture_text("celecoxibAge40")),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
        )
        d1 = pg.extract(p_existing, cdm, covariates=Covariates([Demographics()]), cache=tmp_path)
        d2 = pg.extract(
            p_generated_same_id, cdm, covariates=Covariates([Demographics()]), cache=tmp_path
        )
        assert d1.attrition.steps[0].entries == 1844
        assert d2.attrition.steps[0].entries == 569


@pytest.mark.slow
@pytest.mark.cohorts
def test_journey_5_develop_predict_validate_study_check_and_run(tmp_path: Path) -> None:
    pytest.importorskip("circe")
    target = pg.Cohort.from_file(FIXTURES / "celecoxib.json")
    outcome = pg.Cohort.from_file(FIXTURES / "gi_bleed.json")
    problem = pg.Problem(
        target=target,
        outcome=outcome,
        time_at_risk=pg.TimeAtRisk(1, 365),
        name="Celecoxib GI bleed from Circe JSON",
    )
    covariates = Covariates([Demographics()])
    estimator = pg.XGBoost(n_trees=10, max_depth=3, learning_rate=0.1)
    study = pg.Study(
        name="circe_journey",
        analyses=[
            pg.Analysis(
                problem=problem,
                covariates=covariates,
                estimator=estimator,
                name="gb_circe",
            )
        ],
    )
    study_dir = tmp_path / "study"
    study.save(study_dir)
    loaded_study = pg.Study.load(study_dir)

    with pg.eunomia() as cdm:
        # check() validates Circe definitions WITHOUT mutating the database.
        diag = pg.check(loaded_study, cdm)
        assert diag.ok
        assert not cdm._adapter.table_exists("main", GENERATED_COHORT_TABLE)
        by_id = {c.id: c for c in diag.checks}
        assert by_id[f"cohort.{target.id}"].status == "pass"
        assert "Circe definition compiled for duckdb" in by_id[f"cohort.{target.id}"].message
        assert "main.prognos_cohort" in by_id[f"cohort.{target.id}"].message

        # check() fails cleanly when work_schema is missing, unless mapped.
        cdm_no_work = pg.CdmDatabase._create(
            cdm._adapter,
            cdm_schema=cdm.cdm_schema,
            cohort_schema=cdm.cohort_schema,
            cohort_table=cdm.cohort_table,
            work_schema=None,
            name="ro",
            owns=False,
        )
        diag_ro = pg.check(loaded_study, cdm_no_work)
        assert not diag_ro.ok
        assert "work_schema" in {c.id: c for c in diag_ro.checks}[f"cohort.{target.id}"].message
        assert pg.check(
            loaded_study,
            cdm_no_work,
            cohorts={int(target.id): pg.Cohort(1), int(outcome.id): pg.Cohort(3)},
        ).ok

        # run() generates cohorts, develops, and saves; rerun resumes cleanly.
        out_dir = tmp_path / "out"
        res1 = pg.run(loaded_study, cdm, output=out_dir)
        assert len(res1.developments) == 1
        assert not res1.failures
        assert cdm._adapter.table_exists("main", GENERATED_COHORT_TABLE)

        res2 = pg.run(loaded_study, cdm, output=out_dir, resume=True)
        assert len(res2.developments) == 1
        assert not res2.failures

        # Direct develop(), predict(), validate() with definition cohorts.
        dev = pg.develop(problem, cdm, covariates=covariates, estimator=estimator, seed=1)
        assert 0.0 < dev.evaluation["test"].metric("auroc").value <= 1.0

        preds = pg.predict(dev.model, cdm)
        assert preds.to_arrow().num_rows > 0
        preds_prior = pg.predict(dev.model, cdm, outcome=outcome)
        assert preds_prior.to_arrow().num_rows > 0

        val = pg.validate(dev.model, cdm)
        assert 0.0 < val.evaluation.metric("auroc").value <= 1.0


@pytest.mark.slow
@pytest.mark.cohorts
def test_differential_against_r_circer_and_sqlrender(tmp_path: Path) -> None:
    pytest.importorskip("circe")
    rscript = shutil.which("Rscript")
    if rscript is None:
        pytest.skip("Rscript not available")
    probe = subprocess.run(
        [
            rscript,
            "-e",
            "stopifnot("
            "requireNamespace('CirceR', quietly=TRUE), "
            "requireNamespace('SqlRender', quietly=TRUE))",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip("R packages CirceR and SqlRender not available")

    cohort_names = [*CELECOXIB_EXPECTED, "gi_bleed"]
    r_code = r"""
args <- commandArgs(trailingOnly = TRUE)
fixture_dir <- args[1]
out_json <- args[2]
names <- args[-(1:2)]
out <- list()
for (i in seq_along(names)) {
  nm <- names[[i]]
  path <- file.path(fixture_dir, paste0(nm, ".json"))
  raw <- paste(readLines(path, warn = FALSE), collapse = "\n")
  expr <- CirceR::cohortExpressionFromJson(raw)
  opts <- CirceR::createGenerateOptions(generateStats = FALSE)
  tmpl <- CirceR::buildCohortQuery(expr, opts)
  rendered <- SqlRender::render(
    tmpl,
    cdm_database_schema = "main",
    vocabulary_database_schema = "main",
    target_database_schema = "main",
    results_database_schema = "main",
    target_cohort_table = "r_cohort",
    target_cohort_id = i
  )
  translated <- SqlRender::translate(rendered, targetDialect = "duckdb")
  stmts <- SqlRender::splitSql(translated)
  out[[nm]] <- as.list(stmts)
}
writeLines(jsonlite::toJSON(out, auto_unbox = TRUE), out_json)
"""
    r_sql_json = tmp_path / "r_sql.json"
    proc = subprocess.run(
        [rscript, "-e", r_code, str(FIXTURES), str(r_sql_json), *cohort_names],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip(f"R CirceR/SqlRender execution failed: {proc.stderr}")

    r_stmts_by_name: dict[str, list[str]] = json.loads(r_sql_json.read_text(encoding="utf-8"))

    with pg.eunomia() as cdm:
        # Generate via prognos CircePy adapter.
        pairs = [(i, _fixture_text(nm)) for i, nm in enumerate(cohort_names, start=1)]
        ensure_generated_cohorts(cdm, pairs)

        # Generate via R CirceR + SqlRender on the exact same DuckDB instance.
        cdm._adapter.execute(
            "CREATE TABLE main.r_cohort ("
            "cohort_definition_id BIGINT NOT NULL, "
            "subject_id BIGINT NOT NULL, "
            "cohort_start_date DATE NOT NULL, "
            "cohort_end_date DATE NOT NULL)"
        )
        for nm in cohort_names:
            for stmt in r_stmts_by_name[nm]:
                cleaned = stmt.strip().rstrip(";").strip()
                if cleaned:
                    cdm._adapter.execute(cleaned)

        # Compare exact sorted (subject_id, cohort_start_date, cohort_end_date) rows.
        for cid, nm in enumerate(cohort_names, start=1):
            py_rows = cdm._adapter.fetch_arrow(
                f"SELECT subject_id, cohort_start_date, cohort_end_date "
                f"FROM main.{GENERATED_COHORT_TABLE} "
                f"WHERE cohort_definition_id = {cid} "
                "ORDER BY subject_id, cohort_start_date, cohort_end_date"
            ).to_pylist()
            r_rows = cdm._adapter.fetch_arrow(
                "SELECT subject_id, cohort_start_date, cohort_end_date "
                f"FROM main.r_cohort WHERE cohort_definition_id = {cid} "
                "ORDER BY subject_id, cohort_start_date, cohort_end_date"
            ).to_pylist()
            assert py_rows == r_rows, f"Row mismatch between CircePy and CirceR for {nm}"
            assert len(py_rows) > 0
            if nm in CELECOXIB_EXPECTED:
                assert len(py_rows) == CELECOXIB_EXPECTED[nm]


@pytest.mark.slow
@pytest.mark.cohorts
def test_extract_on_db_without_existing_cohort_table(tmp_path: Path) -> None:
    pytest.importorskip("circe")
    # Build a DuckDB copy with CDM tables and NO pre-existing cohort table.
    db_file = tmp_path / "no_cohort_tbl.duckdb"
    with pg.eunomia() as src:
        con = duckdb.connect(str(db_file))
        con.close()
        src._adapter.execute(f"ATTACH '{db_file}' AS dst")
        tables = (
            src._adapter.fetch_arrow(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'main' AND table_name <> 'cohort'"
            )
            .column("table_name")
            .to_pylist()
        )
        for tbl in tables:
            src._adapter.execute(f'CREATE TABLE dst."{tbl}" AS SELECT * FROM main."{tbl}"')
        src._adapter.execute("DETACH dst")

    with pg.connect(db_file, cdm_schema="main", work_schema="main") as cdm:
        assert not cdm._adapter.table_exists("main", "cohort")
        problem = pg.Problem(
            target=pg.Cohort.from_file(FIXTURES / "celecoxib.json"),
            outcome=pg.Cohort.from_file(FIXTURES / "gi_bleed.json"),
            time_at_risk=pg.TimeAtRisk(1, 365),
        )
        data = pg.extract(problem, cdm, covariates=Covariates([Demographics()]))
        assert data.population.num_rows > 0


# --- Review remediation regression tests --------------------------------------------------


@pytest.mark.cohorts
def test_circe_identifier_validation_quoting_and_injection_rejection(tmp_path: Path) -> None:
    pytest.importorskip("circe")
    circe = import_circe()
    celecoxib = _fixture_text("celecoxib")

    # Injection / malformed identifiers & invalid cohort_id / session_id rejected
    with pytest.raises(CohortError, match="Invalid SQL schema name"):
        cohort_table_ddl("duckdb", "main; DROP TABLE main.person; --")
    with pytest.raises(CohortError, match="Invalid SQL schema name"):
        cohort_statements(
            celecoxib,
            "databricks",
            "cdm",
            "work",
            GENERATED_COHORT_TABLE,
            1,
            temp_emulation_schema="work; DROP TABLE cdm.person; --",
            session_id="pgabc123",
        )
    with pytest.raises(CohortError, match="Invalid SQL identifier"):
        cohort_table_ddl("duckdb", "main", "bad.table")
    with pytest.raises(CohortError, match="Invalid session_id"):
        cohort_statements(
            celecoxib, "databricks", "cdm", "work", GENERATED_COHORT_TABLE, 1, session_id="bad;1"
        )
    for bad_id in (True, -1):  # type: ignore[assignment]
        with pytest.raises(CohortError, match="Invalid cohort_id"):
            cohort_statements(celecoxib, "duckdb", "main", "main", GENERATED_COHORT_TABLE, bad_id)

    # @ inside single-quoted literal is not treated as leftover template parameter
    sql_lit = _finish_sql(
        circe,
        "SELECT '@not_a_param' AS email FROM @cdm_database_schema.person;",
        "duckdb",
        {"cdm_database_schema": '"main"'},
    )
    assert len(sql_lit) == 1

    # Quoted special-char schema names ("select", "my-work", "my work", "MyWork") execute cleanly
    db_file = tmp_path / "special_schemas.duckdb"
    with pg.eunomia() as src:
        con = duckdb.connect(str(db_file))
        con.close()
        src._adapter.execute(f"ATTACH '{db_file}' AS dst")
        for tbl in (
            src._adapter.fetch_arrow(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            )
            .column("table_name")
            .to_pylist()
        ):
            src._adapter.execute(f'CREATE TABLE dst."{tbl}" AS SELECT * FROM main."{tbl}"')
        src._adapter.execute("DETACH dst")

    for schema_name in ("select", "my-work", "my work", "MyWork"):
        con = duckdb.connect(str(db_file))
        con.execute(f'CREATE SCHEMA "{schema_name}"')
        con.close()
        with pg.connect(db_file, cdm_schema="main", work_schema=schema_name) as cdm:
            tbl_ref = ensure_generated_cohorts(cdm, [(11, celecoxib)])
            assert tbl_ref == f'"{schema_name}"."prognos_cohort"'
            assert cdm._count_cohorts_in_table(tbl_ref, [11])[11] == 1800


@pytest.mark.cohorts
def test_duckdb_failed_create_temp_preserves_permanent_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("circe")
    with pg.eunomia() as cdm:
        adapter = cdm._adapter
        adapter.execute("CREATE TABLE main.qualified_events (sentinel INT)")
        adapter.execute("INSERT INTO main.qualified_events VALUES (42)")
        real_execute = adapter.execute

        def fail_create_qualified(sql: str) -> None:
            if "CREATE TEMP TABLE qualified_events" in sql:
                raise DatabaseError("simulated create temp failure")
            real_execute(sql)

        monkeypatch.setattr(adapter, "execute", fail_create_qualified)
        with pytest.raises(DatabaseError, match="simulated create temp failure"):
            ensure_generated_cohorts(cdm, [(15, _fixture_text("celecoxibAge40Male"))])

        monkeypatch.setattr(adapter, "execute", real_execute)
        kept = adapter.fetch_arrow("SELECT sentinel FROM main.qualified_events").to_pylist()
        assert kept == [{"sentinel": 42}]


@pytest.mark.cohorts
def test_statement_temp_tables_ignores_block_comments() -> None:
    from prognos._cohorts.circe import _drop_temp_sql, _statement_temp_tables

    commented = "/* CREATE TEMP TABLE fake_tbl (x INT); */ SELECT 1"
    assert (
        _statement_temp_tables(
            commented,
            temp_emulation_schema=None,
            session_id=None,
            target_table='"main"."prognos_cohort"',
        )
        == []
    )
    assert (
        _drop_temp_sql("qualified_events", "duckdb") == "DROP TABLE IF EXISTS temp.qualified_events"
    )


@pytest.mark.cohorts
def test_cohort_counts_checks_definition_hash_and_ungenerated_state() -> None:
    pytest.importorskip("circe")
    celecoxib = _fixture_text("celecoxib")
    age40 = _fixture_text("celecoxibAge40")
    with pg.eunomia() as cdm:
        # Ungenerated definition cohort with id=1 must NOT read main.cohort (1844)
        c_age40 = pg.Cohort(1, definition=age40)
        assert cdm.cohort_counts([c_age40])[1] == 0

        # After generating id=1 as celecoxib, counting id=1 under age40 must STILL return 0
        ensure_generated_cohorts(cdm, [(1, celecoxib)])
        assert cdm.cohort_counts([pg.Cohort(1, definition=celecoxib)])[1] == 1800
        assert cdm.cohort_counts([c_age40])[1] == 0
        # Existing cohort id=1 remains intact in main.cohort
        assert cdm.cohort_counts([pg.Cohort(1)])[1] == 1844


@pytest.mark.cohorts
def test_cohort_presence_collisions_and_mixed_same_read_id_isolation() -> None:
    pytest.importorskip("circe")
    age40 = _fixture_text("celecoxibAge40")
    # Duplicate explicit id in CohortPresence fails immediately
    with pytest.raises(SpecError):
        CohortPresence(
            cohorts=[pg.Cohort(1, name="exist"), pg.Cohort(1, name="gen", definition=age40)]
        )

    # Two identical id=None definitions fail immediately
    with pytest.raises(SpecError):
        CohortPresence(
            cohorts=[pg.Cohort(name="A", definition=age40), pg.Cohort(name="B", definition=age40)]
        )

    # Mixed explicit + id=None resolving to same derived id fails in extract check
    derived = definition_cohort_id(age40)
    with pg.eunomia() as cdm:
        cov_collide = Covariates(
            [
                Demographics(),
                CohortPresence(
                    cohorts=[
                        pg.Cohort(derived, name="exist"),
                        pg.Cohort(name="gen", definition=age40),
                    ]
                ),
            ]
        )
        prob = pg.Problem(
            target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
        )
        with pytest.raises(SpecError, match="resolves multiple cohorts to the same id"):
            pg.extract(prob, cdm, covariates=cov_collide)

        # Two separate id=None mappings pointing to same definition must be rejected
        base_model = pg.develop(
            prob,
            cdm,
            covariates=Covariates(
                [
                    Demographics(),
                    CohortPresence(cohorts=[pg.Cohort(10, name="c10"), pg.Cohort(11, name="c11")]),
                ]
            ),
            estimator=pg.XGBoost(n_trees=3, max_depth=2, learning_rate=0.1),
        ).model
        with pytest.raises(SpecError, match="same cohort"):
            pg.validate(
                base_model,
                cdm,
                cohorts={10: pg.Cohort(definition=age40), 11: pg.Cohort(definition=age40)},
            )

        # Distinct spec IDs reading from (existing id=1) and (generated id=1) stay isolated!
        cov_mixed = Covariates(
            [
                Demographics(),
                CohortPresence(
                    cohorts=[pg.Cohort(10, name="exist"), pg.Cohort(11, name="gen")],
                    window=Window(None, 0),
                    allow_index_day=True,
                ),
            ]
        )
        m_mixed = pg.develop(
            prob,
            cdm,
            covariates=cov_mixed,
            estimator=pg.XGBoost(n_trees=3, max_depth=2, learning_rate=0.1),
        ).model
        study = pg.Study(
            name="mixed_validate",
            validations=[pg.ModelValidation(model=m_mixed)],
        )
        v_res = pg.run(study, cdm, cohorts={10: pg.Cohort(1), 11: pg.Cohort(1, definition=age40)})
        assert not v_res.failures and len(v_res.validations) == 1
        assert v_res.validations[0]._data is not None
        val_covs = {
            r["name"]: r["count"]
            for r in v_res.validations[0]._data.covariate_summary().to_pylist()
        }
        c10_n = next(v for k, v in val_covs.items() if "exist" in k)
        c11_n = next(v for k, v in val_covs.items() if "gen" in k)
        assert c10_n > c11_n > 0


@pytest.mark.cohorts
def test_check_detects_conflicting_same_id_definitions_and_mixed_existing() -> None:
    pytest.importorskip("circe")
    celecoxib = _fixture_text("celecoxib")
    gi_bleed = _fixture_text("gi_bleed")
    age40 = _fixture_text("celecoxibAge40")
    cov = Covariates([Demographics()])
    gb = pg.XGBoost(n_trees=3, max_depth=2, learning_rate=0.1)

    with pg.eunomia() as cdm:
        # 1. Single Problem with target and outcome sharing id=99 with different definitions fails
        conflict_problem = pg.Problem(
            target=pg.Cohort(99, definition=celecoxib),
            outcome=pg.Cohort(99, definition=gi_bleed),
            time_at_risk=pg.TimeAtRisk(1, 365),
        )
        diag_conflict = pg.check(
            pg.Study(
                name="c",
                analyses=[pg.Analysis(problem=conflict_problem, covariates=cov, estimator=gb)],
            ),
            cdm,
        )
        assert not diag_conflict.ok
        assert any(
            c.id == "cohort.99.conflict" and c.status == "fail" for c in diag_conflict.checks
        )

        # 2. Study mixing missing existing Cohort(99) and generated Cohort(99, def=age40) must fail
        a_exist = pg.Analysis(
            problem=pg.Problem(
                target=pg.Cohort(99), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
            ),
            covariates=cov,
            estimator=gb,
            name="a_exist",
        )
        a_gen = pg.Analysis(
            problem=pg.Problem(
                target=pg.Cohort(99, definition=age40),
                outcome=pg.Cohort(3),
                time_at_risk=pg.TimeAtRisk(1, 365),
            ),
            covariates=cov,
            estimator=gb,
            name="a_gen",
        )
        diag_mixed = pg.check(pg.Study(name="m", analyses=[a_exist, a_gen]), cdm)
        assert not diag_mixed.ok
        assert any(c.id.startswith("cohort.99") and c.status == "fail" for c in diag_mixed.checks)
