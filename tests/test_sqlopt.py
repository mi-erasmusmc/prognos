"""Tests for ``prognos._sqlopt``: stdlib isolation, optimization passes, and PG/DuckDB parity."""

from __future__ import annotations

import ast
import json
import sys
import time
import uuid
from pathlib import Path

import pytest

import prognos as pg
from prognos._cohorts.circe import (
    GENERATED_COHORT_TABLE,
    cohort_statements,
    cohort_table_ddl,
    ensure_generated_cohorts,
)
from prognos._db.connection import AdapterExecutor, PostgresAdapter, ScratchSpace
from prognos._sqlopt.circe import execute_plan
from prognos._sqlopt.config import OptimizeConfig, resolve_config
from prognos._sqlopt.dialects import (
    dialect_spec,
    normalize_dialect,
    validate_ident,
    validate_schema,
)
from prognos._sqlopt.errors import DialectError
from prognos._sqlopt.executor import DbApiExecutor
from prognos._sqlopt.ir import ExecutionPlan, QueryBatch
from prognos._sqlopt.lexer import (
    extract_created_tables,
    rewrite_table_refs,
    strip_comments,
    strip_comments_and_strings,
    tokenize,
)
from prognos._sqlopt.passes.cleanup_fusion import fuse_truncate_drop
from prognos._sqlopt.passes.codesets import (
    ConceptSetItemSpec,
    ConceptSetSpec,
    build_consolidated_codesets_sql,
)
from prognos._sqlopt.passes.date_fold import fold_constant_dates
from prognos._sqlopt.pipeline import compile_circe_plan
from prognos._sqlopt.profile import SessionProfile, probe_session_profile
from prognos._sqlopt.scratch import (
    acquire_pg_session_lock,
    cleanup_orphans,
    make_pg_comment,
    release_pg_session_lock,
    session_lock_key,
)
from prognos._sqlopt.verify import verify_row_equivalence
from prognos.covariates import ConceptCounts, Concepts, Covariates, Demographics

from .conftest import PG_CDM_SCHEMA, PG_COHORT_SCHEMA

_ROOT = Path(__file__).resolve().parent.parent
_SQLOPT_DIR = _ROOT / "src" / "prognos" / "_sqlopt"
_COHORT_FIXTURES = _ROOT / "tests" / "fixtures" / "cohorts"
_PLPBENCH_DIR = _COHORT_FIXTURES / "plpbenchmarks"
_PLPBENCH_3022 = _PLPBENCH_DIR / "3022.json"

_EUNOMIA_COHORTS = (
    "celecoxib",
    "celecoxibAge40",
    "celecoxibAge40Male",
    "celecoxibCensored",
    "gi_bleed",
)


def _fixture_text(name: str) -> str:
    return (_COHORT_FIXTURES / f"{name}.json").read_text(encoding="utf-8")


def test_sqlopt_zero_third_party_or_prognos_imports() -> None:
    """Every module in ``prognos._sqlopt`` imports only stdlib or ``prognos._sqlopt``."""
    allowed_top = sys.stdlib_module_names
    py_files = sorted(_SQLOPT_DIR.rglob("*.py"))
    assert len(py_files) >= 15

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in allowed_top and not (
                        alias.name == "prognos._sqlopt" or alias.name.startswith("prognos._sqlopt.")
                    ):
                        violations.append(f"{path}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                mod = node.module or ""
                top = mod.split(".")[0]
                if top not in allowed_top and not (
                    mod == "prognos._sqlopt" or mod.startswith("prognos._sqlopt.")
                ):
                    violations.append(f"{path}:{node.lineno}: from {mod} import ...")
    assert not violations, "Disallowed imports in _sqlopt:\n" + "\n".join(violations)


def test_lexer_tokens_comments_dollars_rewrite_and_extract() -> None:
    """Lexer handles comments, quotes, dollar-strings, safe rewrites, and temp detection."""
    sql = (
        "-- Codesets in line comment\n"
        "SELECT /* Codesets in block */ 'Codesets', 'it''s', $$Codesets$$, $tag$Codesets$tag$\n"
        "FROM Codesets c JOIN public.Codesets p ON c.concept_id = p.concept_id"
    )
    toks = tokenize(sql)
    kinds = {t.kind for t in toks}
    assert {"line_comment", "block_comment", "string", "word"} <= kinds

    no_cmt = strip_comments(sql)
    assert "in line comment" not in no_cmt
    assert "in block" not in no_cmt
    assert "'Codesets'" in no_cmt

    no_lit = strip_comments_and_strings(sql)
    assert "'Codesets'" not in no_lit
    assert "$$Codesets$$" not in no_lit

    rewritten = rewrite_table_refs(sql, {"Codesets": '"results"."pso_1234_codesets"'})
    assert 'FROM "results"."pso_1234_codesets" c' in rewritten
    assert "-- Codesets in line comment" in rewritten
    assert "/* Codesets in block */" in rewritten
    assert "'Codesets'" in rewritten
    assert "$$Codesets$$" in rewritten
    assert "$tag$Codesets$tag$" in rewritten
    assert "JOIN public.Codesets p" in rewritten

    assert extract_created_tables(
        "CREATE TEMP TABLE qualified_events AS SELECT 1", dialect="postgresql"
    ) == ["qualified_events"]
    assert extract_created_tables(
        'CREATE UNLOGGED TABLE "results"."pso_1_qe" AS SELECT 1', dialect="postgresql"
    ) == ['"results"."pso_1_qe"']
    assert extract_created_tables(
        "SELECT * INTO #codesets FROM (SELECT 1) t", dialect="sqlserver"
    ) == ["#codesets"]
    assert extract_created_tables(
        "CREATE TABLE `scratch`.pg12ab_codesets AS SELECT 1",
        dialect="databricks",
        temp_emulation_schema="scratch",
        session_id="pg12ab",
        target_table="`scratch`.`prognos_cohort`",
    ) == ["`scratch`.pg12ab_codesets"]


def test_dialects_and_identifier_validation() -> None:
    """Dialect specs quote, qualify, drop, cluster, and reject unsafe identifiers cleanly."""
    assert normalize_dialect("Postgres") == "postgresql"
    assert normalize_dialect("sql server") == "sqlserver"
    assert normalize_dialect("mssql") == "sqlserver"
    assert normalize_dialect("spark") == "databricks"

    pg_spec = dialect_spec("postgresql")
    duck_spec = dialect_spec("duckdb")
    ms_spec = dialect_spec("sqlserver")
    dbx_spec = dialect_spec("databricks")

    assert pg_spec.drop_temp_table_sql("t") == 'DROP TABLE IF EXISTS pg_temp."t"'
    assert duck_spec.drop_temp_table_sql("t") == 'DROP TABLE IF EXISTS temp."t"'
    assert ms_spec.drop_temp_table_sql("t") == "DROP TABLE IF EXISTS [#t]"
    assert pg_spec.drop_table_ref_sql("Codesets") == "DROP TABLE IF EXISTS pg_temp.Codesets"
    assert duck_spec.drop_table_ref_sql("Codesets") == "DROP TABLE IF EXISTS temp.Codesets"
    assert pg_spec.drop_table_ref_sql('"Codesets"') == 'DROP TABLE IF EXISTS pg_temp."Codesets"'

    ord_sql = duck_spec.create_scratch_table_sql(
        "cohort_rows", "SELECT 1 AS person_id", order_by=("person_id",)
    )
    assert 'ORDER BY "person_id"' in ord_sql
    ttl_sql = dbx_spec.create_scratch_table_sql(
        "t", "SELECT 1", work_schema="cat.ws", ttl_epoch=123456
    )
    assert "TBLPROPERTIES ('sqlopt.expires_at' = '123456')" in ttl_sql

    for bad in ("a; DROP TABLE x", "a--b", "a/*b", "x@y", "a.b"):
        with pytest.raises(DialectError):
            validate_ident(bad)
    with pytest.raises(DialectError):
        validate_schema("main; DROP TABLE x --")


def test_date_fold_pass() -> None:
    """Constant date folding rewrites PG/DuckDB and keeps SQL Server and strings intact."""
    expr = "TO_DATE(TO_CHAR(2020,'0000')||'-'||TO_CHAR(1,'00')||'-'||TO_CHAR(5,'00'), 'YYYY-MM-DD')"
    sql = f"SELECT * FROM obs WHERE start_date >= {expr} + 0 * INTERVAL '1 day'"

    folded_pg, n_pg = fold_constant_dates(sql, "postgresql")
    assert n_pg == 2
    assert "DATE '2020-01-05'" in folded_pg
    assert "0 * INTERVAL" not in folded_pg

    folded_duck, n_duck = fold_constant_dates(f"SELECT {expr}", "duckdb")
    assert n_duck == 1
    assert "DATE '2020-01-05'" in folded_duck

    folded_ms, n_ms = fold_constant_dates(sql, "sqlserver")
    assert n_ms == 0
    assert folded_ms == sql

    lit_sql = f"SELECT '{expr.replace(chr(39), chr(39) * 2)}' AS s"
    folded_lit, n_lit = fold_constant_dates(lit_sql, "postgresql")
    assert n_lit == 0
    assert folded_lit == lit_sql

    bad_date = (
        "SELECT TO_DATE(TO_CHAR(2020,'0000')||'-'||TO_CHAR(2,'00')||'-'||TO_CHAR(30,'00'), "
        "'YYYY-MM-DD')"
    )
    _, n_bad = fold_constant_dates(bad_date, "postgresql")
    assert n_bad == 0


def test_cleanup_fusion_and_3022_databricks() -> None:
    """Redundant TRUNCATE immediately before DROP is elided without changing DROP order."""
    stmts = [
        "TRUNCATE TABLE `scratch`.pg1_cs",
        "DROP TABLE IF EXISTS `scratch`.pg1_cs",
        "TRUNCATE TABLE `scratch`.pg1_other",
        "SELECT 1",
    ]
    fused, elided = fuse_truncate_drop(stmts, "databricks")
    assert elided == 1
    assert fused == [
        "DROP TABLE IF EXISTS `scratch`.pg1_cs",
        "TRUNCATE TABLE `scratch`.pg1_other",
        "SELECT 1",
    ]

    if _PLPBENCH_3022.is_file():
        circe = pytest.importorskip("circe")
        assert circe is not None
        raw = cohort_statements(
            _PLPBENCH_3022.read_text(encoding="utf-8"),
            "databricks",
            "cdm",
            "scratch",
            GENERATED_COHORT_TABLE,
            3022,
            temp_emulation_schema="scratch",
            session_id="pgtest01",
        )
        prof = SessionProfile(dialect="databricks", work_schema="scratch")
        plan = compile_circe_plan(
            raw,
            dialect="databricks",
            cdm_schema="cdm",
            vocabulary_schema="cdm",
            target_schema="scratch",
            cohort_table=GENERATED_COHORT_TABLE,
            definition_json=_PLPBENCH_3022.read_text(encoding="utf-8"),
            profile=prof,
            databricks_session_id="pgtest01",
        )
        assert "cleanup_fusion" in plan.applied_passes
        assert "progressive_inclusion" in plan.applied_passes
        assert "criteria_factoring" in plan.applied_passes
        assert "anti_join_rewrite" in plan.applied_passes
        assert len(plan.steps) < len(raw)
        assert any(s.table_ref and "pgtest01" in s.table_ref for s in plan.cleanup_steps)


def test_consolidated_codesets_chunked_seed() -> None:
    """Large codesets (>500 concepts) spill cleanly into chunked UNLOGGED seed inserts."""
    items = tuple(
        ConceptSetItemSpec(
            concept_id=1000 + i,
            is_excluded=False,
            include_descendants=(i % 2 == 0),
            include_mapped=False,
        )
        for i in range(520)
    )
    stmts, ref = build_consolidated_codesets_sql(
        [ConceptSetSpec(codeset_id=0, items=items)],
        dialect_spec("postgresql"),
        vocab_schema="cdm",
        codesets_phys="pso_abcd_codesets",
        work_schema="results",
        unlogged=True,
        seed_scratch_phys="pso_abcd_cs_seed",
        inline_threshold=500,
    )
    assert ref == '"results"."pso_abcd_codesets"'
    assert any('CREATE UNLOGGED TABLE "results"."pso_abcd_cs_seed"' in s for s in stmts)
    inserts = [s for s in stmts if s.startswith('INSERT INTO "results"."pso_abcd_cs_seed"')]
    assert len(inserts) == 2
    assert any('CREATE UNLOGGED TABLE "results"."pso_abcd_codesets" AS' in s for s in stmts)


def test_execution_plan_json_roundtrip() -> None:
    """IR dataclasses (PlanStep, QueryBatch, ExecutionPlan, Profile, Config) round-trip JSON."""
    cfg = OptimizeConfig(
        disabled_passes=frozenset({"date_fold"}),
        pg_disable_incremental_sort=False,
        pg_target_work_mem_mb=96,
        enable_primary_events_materialization=False,
        enable_trivial_pipeline_elision=False,
    )
    assert OptimizeConfig.from_dict(cfg.to_dict()) == cfg
    assert OptimizeConfig().enable_primary_events_materialization is True
    assert OptimizeConfig().enable_trivial_pipeline_elision is True

    prof = SessionProfile(
        dialect="postgresql",
        server_version_num=170000,
        work_schema="results",
        work_schema_writable=True,
        can_use_unlogged=True,
        enable_incremental_sort="on",
        probed=True,
    )
    assert SessionProfile.from_dict(prof.to_dict()) == prof

    batch = QueryBatch(
        statements=("CREATE TEMP TABLE x AS SELECT 1", "SELECT 1"),
        dialect="postgresql",
        cdm_schema="cdm",
        vocabulary_schema="vocab",
        work_schema="results",
        target_table='"results"."prognos_cohort"',
        circe_json='{"ConceptSets": []}',
    )
    assert QueryBatch.from_dict(batch.to_dict()) == batch

    plan = compile_circe_plan(
        [
            "CREATE TEMP TABLE Codesets (codeset_id int, concept_id bigint)",
            "INSERT INTO Codesets SELECT 0, 1",
            "CREATE TEMP TABLE qualified_events AS SELECT * FROM Codesets",
            "DROP TABLE Codesets",
            "DROP TABLE qualified_events",
        ],
        dialect="postgresql",
        cdm_schema="cdm",
        target_schema="results",
        profile=prof,
        config=cfg,
        session_hex="deadbeef",
    )
    roundtrip = ExecutionPlan.from_json(plan.to_json())
    assert roundtrip == plan
    assert json.loads(plan.to_json())["dialect"] == "postgresql"


def test_env_kill_switch_disables_optimization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Setting ``PROGNOS_SQLOPT=off`` disables both ScratchSpace and Circe optimization."""
    monkeypatch.setenv("PROGNOS_SQLOPT", "off")
    assert resolve_config(optimize=True).enabled is False

    with pg.eunomia() as cdm:
        with ScratchSpace(cdm._adapter, work_schema=cdm.work_schema, optimize=True) as scratch:
            assert scratch.session_profile is None

    if _COHORT_FIXTURES.is_dir():
        pytest.importorskip("circe")
        with pg.eunomia() as cdm:
            ensure_generated_cohorts(cdm, [(10, _fixture_text("celecoxib"))])
            assert any("INSERT INTO Codesets" in s for s in cdm._adapter.statements), (
                "Expected raw baseline INSERT INTO Codesets when PROGNOS_SQLOPT=off"
            )


def _fetch_cohort_rows(cdm: pg.CdmDatabase, table_ref: str) -> list[tuple[object, ...]]:
    tbl = cdm._adapter.fetch_arrow(
        "SELECT cohort_definition_id, subject_id, cohort_start_date, cohort_end_date "
        f"FROM {table_ref} "
        "ORDER BY cohort_definition_id, subject_id, cohort_start_date, cohort_end_date"
    )
    cols = [tbl.column(i).to_pylist() for i in range(tbl.num_columns)]
    return [tuple(col[r] for col in cols) for r in range(tbl.num_rows)]


@pytest.mark.cohorts
def test_circe_differential_equivalence_eunomia_duckdb() -> None:
    """Optimized Circe execution matches baseline row-for-row across all Eunomia fixtures."""
    pytest.importorskip("circe")
    pairs = [(cid, _fixture_text(nm)) for cid, nm in enumerate(_EUNOMIA_COHORTS, start=201)]
    pg.configure(optimize_sql=False)
    c_base = pg.eunomia()
    pg.configure(optimize_sql=True)
    c_opt = pg.eunomia()
    pg.configure(optimize_sql="auto")
    with c_base as base_cdm, c_opt as opt_cdm:
        t_base = ensure_generated_cohorts(base_cdm, pairs)
        t_opt = ensure_generated_cohorts(opt_cdm, pairs)
        verify_row_equivalence(
            _fetch_cohort_rows(base_cdm, t_base),
            _fetch_cohort_rows(opt_cdm, t_opt),
            label="eunomia_all_fixtures",
        )


@pytest.mark.cohorts
def test_circe_adversarial_vocabulary_equivalence_duckdb(tmp_path: Path) -> None:
    """Consolidated Codesets + date folding match baseline on edge-case OMOP vocabulary rows."""
    pytest.importorskip("circe")
    import duckdb

    literal_str = (
        "TO_DATE(TO_CHAR(2020,'0000')||'-'||TO_CHAR(1,'00')||'-'||TO_CHAR(1,'00'), 'YYYY-MM-DD')"
    )
    adversarial_json = json.dumps(
        {
            "ConceptSets": [
                {
                    "id": 0,
                    "name": "AdvCondition",
                    "expression": {
                        "items": [
                            {
                                "concept": {"CONCEPT_ID": 1001},
                                "isExcluded": False,
                                "includeDescendants": False,
                                "includeMapped": False,
                            },
                            {
                                "concept": {"CONCEPT_ID": 1003},
                                "isExcluded": False,
                                "includeDescendants": True,
                                "includeMapped": False,
                            },
                            {
                                "concept": {"CONCEPT_ID": 1005},
                                "isExcluded": True,
                                "includeDescendants": False,
                                "includeMapped": False,
                            },
                        ]
                    },
                },
                {
                    "id": 1,
                    "name": "MappedWithFilter",
                    "expression": {
                        "items": [
                            {
                                "concept": {"CONCEPT_ID": 1006},
                                "isExcluded": False,
                                "includeDescendants": False,
                                "includeMapped": True,
                            },
                            {
                                "concept": {"CONCEPT_ID": 9999999},
                                "isExcluded": False,
                                "includeDescendants": True,
                                "includeMapped": True,
                            },
                        ]
                    },
                },
                {"id": 2, "name": "EmptySet", "expression": {"items": []}},
            ],
            "PrimaryCriteria": {
                "CriteriaList": [
                    {"ConditionOccurrence": {"CodesetId": 0}},
                    {"ConditionOccurrence": {"CodesetId": 1}},
                    {"Observation": {"ValueAsString": {"Text": literal_str, "Op": "contains"}}},
                ],
                "ObservationWindow": {"PriorDays": 0, "PostDays": 0},
                "PrimaryCriteriaLimit": {"Type": "All"},
            },
            "QualifiedLimit": {"Type": "All"},
            "ExpressionLimit": {"Type": "All"},
            "InclusionRules": [],
            "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
        }
    )

    def _build_db(path: Path) -> None:
        con = duckdb.connect(str(path))
        try:
            con.execute(
                """
                CREATE TABLE cdm_source (
                    cdm_source_name VARCHAR, cdm_source_abbreviation VARCHAR,
                    cdm_holder VARCHAR, source_description VARCHAR,
                    source_documentation_reference VARCHAR, cdm_etl_reference VARCHAR,
                    source_release_date DATE, cdm_release_date DATE,
                    cdm_version VARCHAR, vocabulary_version VARCHAR
                );
                INSERT INTO cdm_source VALUES (
                    'Adv', 'ADV', 'Test', 'Adv', NULL, NULL,
                    DATE '2024-01-01', DATE '2024-01-01', 'v5.4', 'v5.0'
                );
                CREATE TABLE person (
                    person_id BIGINT, gender_concept_id INT, year_of_birth INT,
                    month_of_birth INT, day_of_birth INT, birth_datetime TIMESTAMP,
                    race_concept_id INT, ethnicity_concept_id INT,
                    location_id BIGINT, provider_id BIGINT, care_site_id BIGINT,
                    person_source_value VARCHAR, gender_source_value VARCHAR,
                    gender_source_concept_id INT, race_source_value VARCHAR,
                    race_source_concept_id INT, ethnicity_source_value VARCHAR,
                    ethnicity_source_concept_id INT
                );
                INSERT INTO person
                SELECT i, 8507, 1980, 1, 1, NULL, 0, 0, NULL, NULL, NULL,
                       'p', 'M', 0, '', 0, '', 0
                FROM range(1, 7) t(i);
                CREATE TABLE observation_period (
                    observation_period_id BIGINT, person_id BIGINT,
                    observation_period_start_date DATE, observation_period_end_date DATE,
                    period_type_concept_id INT
                );
                INSERT INTO observation_period
                SELECT i, i, DATE '2018-01-01', DATE '2024-01-01', 44814724
                FROM range(1, 7) t(i);
                CREATE TABLE condition_occurrence (
                    condition_occurrence_id BIGINT, person_id BIGINT,
                    condition_concept_id INT, condition_start_date DATE,
                    condition_start_datetime TIMESTAMP, condition_end_date DATE,
                    condition_end_datetime TIMESTAMP, condition_type_concept_id INT,
                    condition_status_concept_id INT, stop_reason VARCHAR,
                    provider_id BIGINT, visit_occurrence_id BIGINT, visit_detail_id BIGINT,
                    condition_source_value VARCHAR, condition_source_concept_id INT,
                    condition_status_source_value VARCHAR
                );
                INSERT INTO condition_occurrence VALUES
                    (1, 1, 1001, DATE '2020-02-01', NULL, DATE '2020-02-10',
                     NULL, 0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (2, 2, 1002, DATE '2020-02-01', NULL, DATE '2020-02-10',
                     NULL, 0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (3, 3, 1004, DATE '2020-02-01', NULL, DATE '2020-02-10',
                     NULL, 0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (4, 4, 1005, DATE '2020-02-01', NULL, DATE '2020-02-10',
                     NULL, 0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (5, 5, 1007, DATE '2020-02-01', NULL, DATE '2020-02-10',
                     NULL, 0, 0, NULL, NULL, NULL, NULL, '', 0, NULL);
                CREATE TABLE observation (
                    observation_id BIGINT, person_id BIGINT,
                    observation_concept_id INT, observation_date DATE,
                    observation_datetime TIMESTAMP, observation_type_concept_id INT,
                    value_as_number DOUBLE, value_as_string VARCHAR,
                    value_as_concept_id INT, qualifier_concept_id INT,
                    unit_concept_id INT, provider_id BIGINT,
                    visit_occurrence_id BIGINT, visit_detail_id BIGINT,
                    observation_source_value VARCHAR, observation_source_concept_id INT,
                    unit_source_value VARCHAR, qualifier_source_value VARCHAR,
                    value_source_value VARCHAR, observation_event_id BIGINT,
                    obs_event_field_concept_id INT
                );
                INSERT INTO observation VALUES (
                    1, 6, 0, DATE '2020-03-01', NULL, 0, NULL, ?,
                    0, 0, 0, NULL, NULL, NULL, '', 0, '', '', '', NULL, 0
                );
                """,
                [literal_str],
            )
            con.execute(
                """
                CREATE TABLE concept (
                    concept_id INT, concept_name VARCHAR, domain_id VARCHAR,
                    vocabulary_id VARCHAR, concept_class_id VARCHAR, standard_concept VARCHAR,
                    concept_code VARCHAR, valid_start_date DATE, valid_end_date DATE,
                    invalid_reason VARCHAR
                );
                INSERT INTO concept VALUES
                    (1001, 'DirectUp', 'Condition', 'SNOMED', 'Clinical Finding', NULL,
                     '1001', DATE '1970-01-01', DATE '2099-12-31', 'U'),
                    (1002, 'DescInv', 'Condition', 'SNOMED', 'Clinical Finding', NULL,
                     '1002', DATE '1970-01-01', DATE '2099-12-31', 'U'),
                    (1003, 'Anc', 'Condition', 'SNOMED', 'Clinical Finding', 'S',
                     '1003', DATE '1970-01-01', DATE '2099-12-31', NULL),
                    (1004, 'DescVal', 'Condition', 'SNOMED', 'Clinical Finding', 'S',
                     '1004', DATE '1970-01-01', DATE '2099-12-31', NULL),
                    (1005, 'Excl', 'Condition', 'SNOMED', 'Clinical Finding', 'S',
                     '1005', DATE '1970-01-01', DATE '2099-12-31', NULL),
                    (1006, 'MapTgt', 'Condition', 'SNOMED', 'Clinical Finding', 'S',
                     '1006', DATE '1970-01-01', DATE '2099-12-31', NULL),
                    (1007, 'MapSrc', 'Condition', 'ICD10', 'ICD10 code', NULL,
                     '1007', DATE '1970-01-01', DATE '2099-12-31', 'U');
                CREATE TABLE concept_ancestor (
                    ancestor_concept_id INT, descendant_concept_id INT,
                    min_levels_of_separation INT, max_levels_of_separation INT
                );
                INSERT INTO concept_ancestor VALUES
                    (1003, 1003, 0, 0),
                    (1003, 1002, 1, 1),
                    (1003, 1004, 1, 1),
                    (1003, 1005, 1, 1);
                CREATE TABLE concept_relationship (
                    concept_id_1 INT, concept_id_2 INT, relationship_id VARCHAR,
                    valid_start_date DATE, valid_end_date DATE, invalid_reason VARCHAR
                );
                INSERT INTO concept_relationship VALUES
                    (1007, 1006, 'Maps to', DATE '1970-01-01', DATE '2099-12-31', NULL);
                """
            )
            con.execute(
                "CREATE SCHEMA vocab; "
                "CREATE TABLE vocab.concept AS SELECT * FROM main.concept; "
                "CREATE TABLE vocab.concept_ancestor AS SELECT * FROM main.concept_ancestor; "
                "CREATE TABLE vocab.concept_relationship AS "
                "SELECT * FROM main.concept_relationship;"
            )
        finally:
            con.close()

    base_path = tmp_path / "base.duckdb"
    opt_path = tmp_path / "opt.duckdb"
    _build_db(base_path)
    _build_db(opt_path)

    pg.configure(optimize_sql=False)
    c_base = pg.connect(base_path, cdm_schema="main", work_schema="main")
    pg.configure(optimize_sql=True)
    c_opt = pg.connect(opt_path, cdm_schema="main", work_schema="main")
    pg.configure(optimize_sql="auto")
    with c_base as base_cdm, c_opt as opt_cdm:
        tb = ensure_generated_cohorts(base_cdm, [(77, adversarial_json)])
        to = ensure_generated_cohorts(opt_cdm, [(77, adversarial_json)])
        rows_b = _fetch_cohort_rows(base_cdm, tb)
        rows_o = _fetch_cohort_rows(opt_cdm, to)
        verify_row_equivalence(rows_b, rows_o, label="adversarial_vocab")
        subjects = {int(str(r[1])) for r in rows_o}
        # Person 1 (direct invalid 'U'), 3 (valid desc), 5 (mapped), 6 (literal text) included;
        # Person 2 (invalid 'U' descendant) and 4 (isExcluded=True) excluded.
        assert subjects == {1, 3, 5, 6}

    raw_stmts = cohort_statements(
        adversarial_json,
        "duckdb",
        "main",
        "main",
        "vocab_cohort",
        78,
        vocabulary_schema="vocab",
    )
    vocab_plan = compile_circe_plan(
        raw_stmts,
        dialect="duckdb",
        cdm_schema="main",
        vocabulary_schema="vocab",
        target_schema="main",
        cohort_table="vocab_cohort",
        definition_json=adversarial_json,
    )
    assert any('"vocab"."concept"' in st.sql for st in vocab_plan.steps)


def _pg_leaked_pso_tables(cdm: pg.CdmDatabase, schema: str) -> list[str]:
    tbl = cdm._adapter.fetch_arrow(
        "SELECT CAST(c.relname AS TEXT) AS relname "
        "FROM pg_catalog.pg_class c "
        "JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
        f"WHERE n.nspname = {cdm._adapter.dialect.literal(schema)} "
        "AND c.relname LIKE 'pso\\_%' ESCAPE '\\'"
    )
    return [str(x) for x in tbl.column("relname").to_pylist()]


def _same_data(left: pg.PredictionData, right: pg.PredictionData) -> None:
    assert right.population.equals(left.population)
    assert right.attrition.to_arrow().equals(left.attrition.to_arrow())
    assert right.covariate_data.reference.equals(left.covariate_data.reference)
    assert right.covariate_data.to_arrow().equals(left.covariate_data.to_arrow())


@pytest.mark.postgresql
@pytest.mark.cohorts
def test_pg_circe_unlogged_parity_and_3022_no_leaks(postgresql_uri: str) -> None:
    """PG 17 UNLOGGED Circe execution matches baseline on fixtures & 3022 with zero leaks."""
    pytest.importorskip("circe")
    cohorts: list[tuple[int, str]] = [
        (301, _fixture_text("celecoxib")),
        (302, _fixture_text("celecoxibAge40")),
        (303, _fixture_text("gi_bleed")),
    ]
    if _PLPBENCH_3022.is_file():
        cohorts.append((3022, _PLPBENCH_3022.read_text(encoding="utf-8")))
        raw_3022 = cohort_statements(
            _PLPBENCH_3022.read_text(encoding="utf-8"),
            "postgresql",
            PG_CDM_SCHEMA,
            PG_COHORT_SCHEMA,
            GENERATED_COHORT_TABLE,
            3022,
        )
        plan_3022 = compile_circe_plan(
            raw_3022,
            dialect="postgresql",
            cdm_schema=PG_CDM_SCHEMA,
            vocabulary_schema=PG_CDM_SCHEMA,
            target_schema=PG_COHORT_SCHEMA,
            cohort_table=GENERATED_COHORT_TABLE,
            definition_json=_PLPBENCH_3022.read_text(encoding="utf-8"),
            profile=SessionProfile(
                dialect="postgresql",
                server_version_num=170000,
                work_schema=PG_COHORT_SCHEMA,
                work_schema_writable=True,
                can_use_unlogged=True,
                autocommit=True,
                probed=True,
            ),
        )
        assert {
            "progressive_inclusion",
            "criteria_factoring",
            "anti_join_rewrite",
        } <= set(plan_3022.applied_passes)

    drop_stmt = f'DROP TABLE IF EXISTS "{PG_COHORT_SCHEMA}"."{GENERATED_COHORT_TABLE}"'

    pg.configure(optimize_sql=False)
    c_base = pg.connect(postgresql_uri, cdm_schema=PG_CDM_SCHEMA, work_schema=PG_COHORT_SCHEMA)
    pg.configure(optimize_sql="auto")
    with c_base as base_cdm:
        base_cdm._adapter.execute(drop_stmt)
        t_base = ensure_generated_cohorts(base_cdm, cohorts)
        rows_base = _fetch_cohort_rows(base_cdm, t_base)

    with pg.connect(
        postgresql_uri, cdm_schema=PG_CDM_SCHEMA, work_schema=PG_COHORT_SCHEMA
    ) as opt_cdm:
        opt_cdm._adapter.execute(drop_stmt)
        t_opt = ensure_generated_cohorts(opt_cdm, cohorts)
        rows_opt = _fetch_cohort_rows(opt_cdm, t_opt)
        leaked = _pg_leaked_pso_tables(opt_cdm, PG_COHORT_SCHEMA)

    verify_row_equivalence(rows_base, rows_opt, label="pg17_circe_unlogged")
    assert leaked == []
    assert any("CREATE UNLOGGED TABLE" in s for s in opt_cdm._adapter.statements)
    assert any("VACUUM ANALYZE" in s for s in opt_cdm._adapter.statements)


@pytest.mark.postgresql
def test_pg_guardrails_restore_on_unowned_connection(postgresql_uri: str) -> None:
    """Unowned PG connection preserves pre-existing GUCs such as ``jit`` and ``work_mem``."""
    from prognos._db.connection import import_postgresql_driver

    driver = import_postgresql_driver()
    guc_query = (
        "SELECT CAST(current_setting('jit') AS TEXT), "
        "CAST(current_setting('work_mem') AS TEXT), "
        "CAST(current_setting('enable_incremental_sort', true) AS TEXT)"
    )
    with driver.connect(postgresql_uri, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SET jit = on")
            cur.execute("SET work_mem = '8MB'")
            cur.execute("SELECT CAST(current_setting('enable_incremental_sort', true) AS TEXT)")
            has_inc_sort = cur.fetchone()
            if has_inc_sort and has_inc_sort[0] is not None:
                cur.execute("SET enable_incremental_sort = on")
            cur.execute(guc_query)
            before = cur.fetchone()

        with pg.connect(
            conn,
            dialect="postgresql",
            cdm_schema=PG_CDM_SCHEMA,
            cohort_schema=PG_COHORT_SCHEMA,
            work_schema=PG_COHORT_SCHEMA,
        ) as cdm:
            assert cdm._owns is False
            problem = pg.Problem(
                target=pg.Cohort(1),
                outcome=pg.Cohort(3),
                time_at_risk=pg.TimeAtRisk(1, 365),
            )
            pg.extract(problem, cdm, covariates=Covariates([Demographics()]))

        with conn.cursor() as cur:
            cur.execute(guc_query)
            after = cur.fetchone()
        assert after == before


@pytest.mark.postgresql
@pytest.mark.cohorts
def test_pg_temp_mode_circe_parity(postgresql_uri: str) -> None:
    """When UNLOGGED is disabled, ``pg_temp`` optimization mode still matches baseline."""
    pytest.importorskip("circe")
    celecoxib = _fixture_text("celecoxibAge40Male")
    drop_stmt = f'DROP TABLE IF EXISTS "{PG_COHORT_SCHEMA}"."{GENERATED_COHORT_TABLE}"'

    pg.configure(optimize_sql=False)
    c_raw = pg.connect(postgresql_uri, cdm_schema=PG_CDM_SCHEMA, work_schema=PG_COHORT_SCHEMA)
    pg.configure(optimize_sql="auto")
    with c_raw as cdm:
        cdm._adapter.execute(drop_stmt)
        t_ref = ensure_generated_cohorts(cdm, [(401, celecoxib)])
        rows_base = _fetch_cohort_rows(cdm, t_ref)

        cdm._adapter.execute(drop_stmt)
        for ddl in cohort_table_ddl("postgresql", PG_COHORT_SCHEMA, GENERATED_COHORT_TABLE):
            cdm._adapter.execute(ddl)
        raw = cohort_statements(
            celecoxib,
            "postgresql",
            PG_CDM_SCHEMA,
            PG_COHORT_SCHEMA,
            GENERATED_COHORT_TABLE,
            401,
        )
        cfg = OptimizeConfig(enable_unlogged=False)
        executor = AdapterExecutor(cdm._adapter)
        prof = probe_session_profile(executor, work_schema="pg_temp", config=cfg)
        assert prof.can_use_unlogged is False
        plan = compile_circe_plan(
            raw,
            dialect="postgresql",
            cdm_schema=PG_CDM_SCHEMA,
            vocabulary_schema=PG_CDM_SCHEMA,
            target_schema=PG_COHORT_SCHEMA,
            cohort_table=GENERATED_COHORT_TABLE,
            definition_json=celecoxib,
            profile=prof,
            config=cfg,
        )
        assert plan.uses_unlogged is False
        assert "progressive_inclusion" in plan.applied_passes
        execute_plan(executor, plan, profile=prof, config=cfg)
        rows_opt = _fetch_cohort_rows(cdm, t_ref)
        verify_row_equivalence(rows_base, rows_opt, label="pg_temp_mode")


@pytest.mark.postgresql
def test_pg_cleanup_orphans_respects_advisory_lock(postgresql_uri: str) -> None:
    """Orphan GC drops aged unheld ``pso_*`` tables while preserving locked and fresh tables."""
    from prognos._db.connection import import_postgresql_driver

    driver = import_postgresql_driver()
    tag_dead = uuid.uuid4().hex[:8]
    tag_live = uuid.uuid4().hex[:8]
    tag_new = uuid.uuid4().hex[:8]
    tbl_dead = f"pso_{tag_dead}_dead"
    tbl_live = f"pso_{tag_live}_live"
    tbl_new = f"pso_{tag_new}_fresh"

    def _exists(adapter: PostgresAdapter, name: str) -> bool:
        return adapter.table_exists(PG_COHORT_SCHEMA, name)

    with (
        driver.connect(postgresql_uri, autocommit=True) as conn_holder,
        driver.connect(postgresql_uri, autocommit=True) as conn_cleaner,
    ):
        holder = PostgresAdapter(conn_holder, work_schema=PG_COHORT_SCHEMA)
        cleaner = PostgresAdapter(conn_cleaner, work_schema=PG_COHORT_SCHEMA)
        cleaner_exec = DbApiExecutor(conn_cleaner, "postgresql")
        holder_exec = DbApiExecutor(conn_holder, "postgresql")
        live_key = session_lock_key(tag_live)

        try:
            for tbl, tag, epoch in (
                (tbl_dead, tag_dead, 1000),
                (tbl_live, tag_live, 1000),
                (tbl_new, tag_new, int(time.time()) + 300),
            ):
                holder.execute(f'CREATE UNLOGGED TABLE "{PG_COHORT_SCHEMA}"."{tbl}" (id INT)')
                cmt = make_pg_comment(tag, created_epoch=epoch)
                holder.execute(f'COMMENT ON TABLE "{PG_COHORT_SCHEMA}"."{tbl}" IS \'{cmt}\'')
            assert acquire_pg_session_lock(holder_exec, live_key)

            dropped = cleanup_orphans(cleaner_exec, PG_COHORT_SCHEMA, min_age_seconds=60)
            assert any(tbl_dead in d for d in dropped)
            assert not _exists(cleaner, tbl_dead)
            assert _exists(cleaner, tbl_live)
            assert _exists(cleaner, tbl_new)
        finally:
            release_pg_session_lock(holder_exec, live_key)
            for tbl in (tbl_dead, tbl_live, tbl_new):
                holder.execute(f'DROP TABLE IF EXISTS "{PG_COHORT_SCHEMA}"."{tbl}"')


@pytest.mark.postgresql
def test_pg_extract_parity_unlogged_and_pg_temp(postgresql_uri: str) -> None:
    """``pg.extract`` gives identical tables on PG 17 for optimize=False, UNLOGGED, and pg_temp."""
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    covariates = Covariates(
        [
            Demographics(),
            Concepts(domain="condition", ancestors=True),
            ConceptCounts(domain="drug"),
        ],
        exclude_concepts=[192671],
        exclude_descendants=True,
    )

    pg.configure(optimize_sql=False)
    c_base = pg.connect(
        postgresql_uri,
        cdm_schema=PG_CDM_SCHEMA,
        cohort_schema=PG_COHORT_SCHEMA,
        work_schema=PG_COHORT_SCHEMA,
    )
    pg.configure(optimize_sql="auto")
    with c_base as base_cdm:
        base_data = pg.extract(problem, base_cdm, covariates=covariates)

    with pg.connect(
        postgresql_uri,
        cdm_schema=PG_CDM_SCHEMA,
        cohort_schema=PG_COHORT_SCHEMA,
        work_schema=PG_COHORT_SCHEMA,
    ) as opt_cdm:
        opt_data = pg.extract(problem, opt_cdm, covariates=covariates)
        assert _pg_leaked_pso_tables(opt_cdm, PG_COHORT_SCHEMA) == []

    with pg.connect(
        postgresql_uri,
        cdm_schema=PG_CDM_SCHEMA,
        cohort_schema=PG_COHORT_SCHEMA,
        work_schema=None,
    ) as temp_cdm:
        temp_data = pg.extract(problem, temp_cdm, covariates=covariates)

    _same_data(base_data, opt_data)
    _same_data(base_data, temp_data)
    assert any("CREATE UNLOGGED TABLE" in s for s in opt_cdm._adapter.statements)


def test_phase2_passes_unit_and_multidialect() -> None:
    """Verify Phase 2 rule ordering, skips, factoring, anti-join guards, and SQL Server/DBX."""
    from prognos._sqlopt.passes.progressive_inclusion import apply_progressive_inclusion

    circe = pytest.importorskip("circe")
    assert circe is not None

    bench_dir = _PLPBENCH_DIR
    if not (bench_dir / "3002.json").is_file() or not _PLPBENCH_3022.is_file():
        pytest.skip("PLPBenchmarks cohort fixtures absent")

    # 1. ProgressiveInclusionPass rule ordering on 3002 (positive rules 1,0 before negative 2,3,4)
    defn_3002 = (bench_dir / "3002.json").read_text(encoding="utf-8")
    raw_3002 = cohort_statements(
        defn_3002, "postgresql", "cdm", "results", GENERATED_COHORT_TABLE, 3002
    )
    _, rmap_3002, ok_3002, _ = apply_progressive_inclusion(
        raw_3002, defn_3002, dialect_spec("postgresql")
    )
    assert ok_3002 is True
    order_3002 = [meta.orig_rule_idx for _, meta in sorted(rmap_3002.items())]
    assert order_3002[:2] == [1, 0]
    assert set(order_3002[2:]) == {2, 3, 4}

    # 2. 3022: nested-CC Rule 1 last, CriteriaFactoring + AntiJoinRewrite guards
    defn_3022 = _PLPBENCH_3022.read_text(encoding="utf-8")
    raw_3022 = cohort_statements(
        defn_3022, "postgresql", "cdm", "results", GENERATED_COHORT_TABLE, 3022
    )
    _, rmap_3022, ok_3022, _ = apply_progressive_inclusion(
        raw_3022, defn_3022, dialect_spec("postgresql")
    )
    assert ok_3022 is True
    order_3022 = [meta.orig_rule_idx for _, meta in sorted(rmap_3022.items())]
    assert order_3022[-1] == 1

    prof_pg = SessionProfile(
        dialect="postgresql",
        server_version_num=170000,
        work_schema="results",
        work_schema_writable=True,
        can_use_unlogged=True,
        autocommit=True,
        probed=True,
    )
    plan_3022 = compile_circe_plan(
        raw_3022,
        dialect="postgresql",
        cdm_schema="cdm",
        vocabulary_schema="cdm",
        target_schema="results",
        cohort_table=GENERATED_COHORT_TABLE,
        definition_json=defn_3022,
        profile=prof_pg,
        session_hex="p2unit01",
    )
    assert {
        "progressive_inclusion",
        "criteria_factoring",
        "anti_join_rewrite",
    } <= set(plan_3022.applied_passes)
    sqls = [st.sql for st in plan_3022.steps]
    # fc_base_1_0 / fc_op_1_0 / fc_base_1_1 / fc_op_1_1 created with EXISTS person filter & dropped
    assert (
        sum(
            st.kind == "create_scratch" and (st.logical_name or "").startswith("fc_base_1_")
            for st in plan_3022.steps
        )
        == 2
    )
    assert (
        sum(
            st.kind == "create_scratch" and (st.logical_name or "").startswith("fc_op_1_")
            for st in plan_3022.steps
        )
        == 2
    )
    assert any("_fp.person_id = _fb.person_id" in s for s in sqls)
    assert sum(s.startswith("DROP TABLE IF EXISTS") and "fc_op_1_" in s for s in sqls) == 2
    assert sum(s.startswith("DROP TABLE IF EXISTS") and "fc_base_1_" in s for s in sqls) == 2
    ae14 = next(
        st.sql
        for st in plan_3022.steps
        if st.kind == "create_scratch" and st.logical_name == "active_events_14"
    )
    assert "WHERE NOT EXISTS" in ae14
    assert "_oe.person_id" in ae14
    assert "OBSERVATION_PERIOD" not in ae14.upper()
    # Inner nested fc_op_* checks retain LEFT JOIN ... HAVING COUNT(cc.event_id) = 0
    assert "HAVING COUNT(cc.event_id) = 0" in ae14

    # 3. ExpressionLimit First / Last / All + mismatch skip + <2 rules skip + stats skip
    base_multi = json.loads(_fixture_text("celecoxibAge40"))
    base_multi["InclusionRules"].append(base_multi["InclusionRules"][0])
    for lim, expect_ord, expect_dir in (
        ("First", True, "ASC"),
        ("Last", True, "DESC"),
        ("All", False, None),
    ):
        d = json.loads(json.dumps(base_multi))
        d["ExpressionLimit"] = {"Type": lim}
        d_json = json.dumps(d)
        raw_d = cohort_statements(d_json, "duckdb", "main", "main", GENERATED_COHORT_TABLE, 51)
        p_d = compile_circe_plan(
            raw_d,
            dialect="duckdb",
            cdm_schema="main",
            vocabulary_schema="main",
            target_schema="main",
            definition_json=d_json,
        )
        assert "progressive_inclusion" in p_d.applied_passes
        inc_sql = next(
            st.sql
            for st in p_d.steps
            if st.kind == "create_scratch" and st.logical_name == "included_events"
        )
        assert ("WHERE Results.ordinal = 1" in inc_sql) is expect_ord
        if expect_dir is not None:
            assert f"ORDER BY start_date {expect_dir}" in inc_sql

    # ExpressionLimit mismatch skips progressive_inclusion cleanly
    d_last = json.loads(json.dumps(base_multi))
    d_last["ExpressionLimit"] = {"Type": "Last"}
    d_first_sql = json.loads(json.dumps(base_multi))
    d_first_sql["ExpressionLimit"] = {"Type": "First"}
    raw_first = cohort_statements(
        json.dumps(d_first_sql), "duckdb", "main", "main", GENERATED_COHORT_TABLE, 52
    )
    p_mismatch = compile_circe_plan(
        raw_first,
        dialect="duckdb",
        cdm_schema="main",
        vocabulary_schema="main",
        target_schema="main",
        definition_json=json.dumps(d_last),
    )
    assert "progressive_inclusion" not in p_mismatch.applied_passes
    skip_msg = p_mismatch.skipped_passes["progressive_inclusion"].lower()
    assert "did not match expressionlimit" in skip_msg

    # Stats table detection skips progressive_inclusion cleanly
    raw_stats = [
        *raw_first,
        "CREATE TEMP TABLE cohort_inclusion_result AS SELECT 1 AS inclusion_rule_id",
    ]
    p_stats = compile_circe_plan(
        raw_stats,
        dialect="duckdb",
        cdm_schema="main",
        vocabulary_schema="main",
        target_schema="main",
        definition_json=json.dumps(d_first_sql),
    )
    assert "progressive_inclusion" not in p_stats.applied_passes
    assert "stats" in p_stats.skipped_passes["progressive_inclusion"].lower()

    # < 2 rules skips progressive_inclusion
    defn_3023 = (bench_dir / "3023.json").read_text(encoding="utf-8")
    raw_3023 = cohort_statements(
        defn_3023, "postgresql", "cdm", "results", GENERATED_COHORT_TABLE, 3023
    )
    p_3023 = compile_circe_plan(
        raw_3023,
        dialect="postgresql",
        cdm_schema="cdm",
        target_schema="results",
        definition_json=defn_3023,
        profile=prof_pg,
    )
    assert "progressive_inclusion" not in p_3023.applied_passes
    assert "anti_join_rewrite" in p_3023.applied_passes

    # 4. AntiJoinRewritePass guards: AT_LEAST 0, IsDistinct=True, Count>=2 untouched
    #    PLUS SQL Server partial select_into preserves inclusion_rule_id
    guarded_doc = {
        "ConceptSets": base_multi["ConceptSets"],
        "PrimaryCriteria": base_multi["PrimaryCriteria"],
        "QualifiedLimit": {"Type": "All"},
        "ExpressionLimit": {"Type": "All"},
        "InclusionRules": [
            {
                "name": "mixed_guards",
                "expression": {
                    "Type": "ANY",
                    "CriteriaList": [
                        {
                            "Criteria": {"ConditionOccurrence": {"CodesetId": 0}},
                            "StartWindow": {"Start": {"Coeff": -1}, "End": {"Days": 0, "Coeff": 1}},
                            "Occurrence": {"Type": 0, "Count": 0},
                        },
                        {
                            "Criteria": {"ConditionOccurrence": {"CodesetId": 0}},
                            "StartWindow": {"Start": {"Coeff": -1}, "End": {"Days": 0, "Coeff": 1}},
                            "Occurrence": {"Type": 1, "Count": 0},
                        },
                        {
                            "Criteria": {"ConditionOccurrence": {"CodesetId": 0}},
                            "StartWindow": {"Start": {"Coeff": -1}, "End": {"Days": 0, "Coeff": 1}},
                            "Occurrence": {"Type": 2, "Count": 1},
                        },
                        {
                            "Criteria": {"ConditionOccurrence": {"CodesetId": 0}},
                            "StartWindow": {"Start": {"Coeff": -1}, "End": {"Days": 0, "Coeff": 1}},
                            "Occurrence": {"Type": 2, "Count": 0},
                        },
                        {
                            "Criteria": {"ConditionOccurrence": {}},
                            "StartWindow": {"Start": {"Coeff": -1}, "End": {"Days": 0, "Coeff": 1}},
                            "Occurrence": {"Type": 0, "Count": 0, "IsDistinct": True},
                        },
                        {
                            "Criteria": {"ConditionOccurrence": {"CodesetId": 0}},
                            "StartWindow": {"Start": {"Coeff": -1}, "End": {"Days": 0, "Coeff": 1}},
                            "Occurrence": {"Type": 2, "Count": 2},
                        },
                    ],
                    "DemographicCriteriaList": [],
                    "Groups": [],
                },
            }
        ],
        "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
    }
    guarded_json = json.dumps(guarded_doc)
    raw_ms_1 = cohort_statements(
        guarded_json, "sqlserver", "cdm", "results", GENERATED_COHORT_TABLE, 53
    )
    p_ms_1 = compile_circe_plan(
        raw_ms_1,
        dialect="sqlserver",
        cdm_schema="cdm",
        target_schema="results",
        definition_json=guarded_json,
    )
    assert "anti_join_rewrite" in p_ms_1.applied_passes
    inc0_ms = next(
        st.sql
        for st in p_ms_1.steps
        if st.kind == "create_scratch" and (st.logical_name or "").lower() == "#inclusion_0"
    )
    assert "inclusion_rule_id" in inc0_ms
    assert "NOT EXISTS" in inc0_ms
    assert "FROM #qualified_events _ap2\nWHERE EXISTS" in inc0_ms
    assert "HAVING COUNT(cc.event_id) >= 0" in inc0_ms
    assert "HAVING COUNT(DISTINCT cc.domain_concept_id) = 0" in inc0_ms
    assert "HAVING COUNT(cc.event_id) >= 2" in inc0_ms

    # SQL Server 2-rule progressive plan uses SELECT ... INTO [#active_events_1]
    raw_ms_2 = cohort_statements(
        defn_3002, "sqlserver", "cdm", "results", GENERATED_COHORT_TABLE, 54
    )
    p_ms_2 = compile_circe_plan(
        raw_ms_2,
        dialect="sqlserver",
        cdm_schema="cdm",
        target_schema="results",
        definition_json=defn_3002,
    )
    assert "progressive_inclusion" in p_ms_2.applied_passes
    assert any("INTO [#active_events_1]" in st.sql for st in p_ms_2.steps)


@pytest.mark.cohorts
def test_phase2_adversarial_equivalence_duckdb(tmp_path: Path) -> None:
    """Phase 2 matches baseline row-for-row across overlapping OPs, NULLs, and edge groups."""
    pytest.importorskip("circe")
    import duckdb

    def _build_adv_db(path: Path) -> None:
        con = duckdb.connect(str(path))
        try:
            con.execute(
                """
                CREATE TABLE cdm_source (
                    cdm_source_name VARCHAR, cdm_source_abbreviation VARCHAR,
                    cdm_holder VARCHAR, source_description VARCHAR,
                    source_documentation_reference VARCHAR, cdm_etl_reference VARCHAR,
                    source_release_date DATE, cdm_release_date DATE,
                    cdm_version VARCHAR, vocabulary_version VARCHAR
                );
                INSERT INTO cdm_source VALUES (
                    'Adv2', 'ADV2', 'Test', 'Adv2', NULL, NULL,
                    DATE '2024-01-01', DATE '2024-01-01', 'v5.4', 'v5.0'
                );
                CREATE TABLE person (
                    person_id BIGINT, gender_concept_id INT, year_of_birth INT,
                    month_of_birth INT, day_of_birth INT, birth_datetime TIMESTAMP,
                    race_concept_id INT, ethnicity_concept_id INT,
                    location_id BIGINT, provider_id BIGINT, care_site_id BIGINT,
                    person_source_value VARCHAR, gender_source_value VARCHAR,
                    gender_source_concept_id INT, race_source_value VARCHAR,
                    race_source_concept_id INT, ethnicity_source_value VARCHAR,
                    ethnicity_source_concept_id INT
                );
                INSERT INTO person VALUES
                    (1, 8507, 1960, 1, 1, NULL, 0, 0, NULL, NULL, NULL, 'p', 'M', 0, '', 0, '', 0),
                    (2, 8532, 1970, 1, 1, NULL, 0, 0, NULL, NULL, NULL, 'p', 'F', 0, '', 0, '', 0),
                    (3, 8507, 1980, 1, 1, NULL, 0, 0, NULL, NULL, NULL, 'p', 'M', 0, '', 0, '', 0),
                    (4, 8532, 1990, 1, 1, NULL, 0, 0, NULL, NULL, NULL, 'p', 'F', 0, '', 0, '', 0),
                    (5, 8507, 1965, 1, 1, NULL, 0, 0, NULL, NULL, NULL, 'p', 'M', 0, '', 0, '', 0),
                    (6, 8532, 1975, 1, 1, NULL, 0, 0, NULL, NULL, NULL, 'p', 'F', 0, '', 0, '', 0),
                    (7, 8507, 1985, 1, 1, NULL, 0, 0, NULL, NULL, NULL, 'p', 'M', 0, '', 0, '', 0),
                    (8, 8532, 1995, 1, 1, NULL, 0, 0, NULL, NULL, NULL, 'p', 'F', 0, '', 0, '', 0);

                CREATE TABLE observation_period (
                    observation_period_id BIGINT, person_id BIGINT,
                    observation_period_start_date DATE, observation_period_end_date DATE,
                    period_type_concept_id INT
                );
                -- Person 1 and 2 have intentionally overlapping observation_periods
                INSERT INTO observation_period VALUES
                    (1, 1, DATE '2018-01-01', DATE '2024-01-01', 44814724),
                    (2, 1, DATE '2019-06-01', DATE '2023-06-01', 44814724),
                    (3, 2, DATE '2018-01-01', DATE '2022-01-01', 44814724),
                    (4, 2, DATE '2019-01-01', DATE '2024-01-01', 44814724),
                    (5, 3, DATE '2018-01-01', DATE '2024-01-01', 44814724),
                    (6, 4, DATE '2018-01-01', DATE '2024-01-01', 44814724),
                    (7, 5, DATE '2018-01-01', DATE '2024-01-01', 44814724),
                    (8, 6, DATE '2018-01-01', DATE '2024-01-01', 44814724),
                    (9, 7, DATE '2018-01-01', DATE '2024-01-01', 44814724),
                    (10, 8, DATE '2018-01-01', DATE '2024-01-01', 44814724);

                CREATE TABLE condition_occurrence (
                    condition_occurrence_id BIGINT, person_id BIGINT,
                    condition_concept_id INT, condition_start_date DATE,
                    condition_start_datetime TIMESTAMP, condition_end_date DATE,
                    condition_end_datetime TIMESTAMP, condition_type_concept_id INT,
                    condition_status_concept_id INT, stop_reason VARCHAR,
                    provider_id BIGINT, visit_occurrence_id BIGINT, visit_detail_id BIGINT,
                    condition_source_value VARCHAR, condition_source_concept_id INT,
                    condition_status_source_value VARCHAR
                );
                INSERT INTO condition_occurrence VALUES
                    (101, 1, 10, DATE '2020-02-01', NULL, DATE '2020-02-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (102, 1, 10, DATE '2021-05-01', NULL, DATE '2021-05-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (201, 2, 10, DATE '2020-03-01', NULL, DATE '2020-03-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (202, 2, 10, DATE '2021-06-01', NULL, DATE '2021-06-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (301, 3, 10, DATE '2020-04-01', NULL, DATE '2020-04-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (401, 4, 10, DATE '2020-05-01', NULL, DATE '2020-05-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (501, 5, 10, DATE '2020-06-01', NULL, DATE '2020-06-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (601, 6, 10, DATE '2020-07-01', NULL, DATE '2020-07-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (701, 7, 10, DATE '2020-08-01', NULL, DATE '2020-08-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (801, 8, 10, DATE '2020-09-01', NULL, DATE '2020-09-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (110, 1, 20, DATE '2019-01-10', NULL, DATE '2019-01-11', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 30, NULL),
                    (111, 1, 20, DATE '2020-01-10', NULL, DATE '2020-01-11', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (210, 2, 20, DATE '2019-08-01', NULL, DATE '2019-08-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (211, 2, 20, DATE '2021-01-01', NULL, DATE '2021-01-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 31, NULL),
                    (310, 3, 40, DATE '2020-01-05', NULL, DATE '2020-01-06', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (311, 3, 40, DATE '2020-02-05', NULL, DATE '2020-02-06', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (410, 4, 40, DATE '2020-01-05', NULL, DATE '2020-01-06', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (510, 5, NULL, DATE '2020-01-05', NULL, DATE '2020-01-06', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL);

                CREATE TABLE concept (
                    concept_id INT, concept_name VARCHAR, domain_id VARCHAR,
                    vocabulary_id VARCHAR, concept_class_id VARCHAR, standard_concept VARCHAR,
                    concept_code VARCHAR, valid_start_date DATE, valid_end_date DATE,
                    invalid_reason VARCHAR
                );
                INSERT INTO concept VALUES
                    (10, 'Idx', 'Condition', 'SNOMED', 'Clinical Finding', 'S', '10',
                     DATE '1970-01-01', DATE '2099-12-31', NULL),
                    (20, 'Prior', 'Condition', 'SNOMED', 'Clinical Finding', 'S', '20',
                     DATE '1970-01-01', DATE '2099-12-31', NULL),
                    (30, 'SrcA', 'Condition', 'ICD10', 'ICD10', NULL, '30',
                     DATE '1970-01-01', DATE '2099-12-31', NULL),
                    (31, 'SrcB', 'Condition', 'ICD10', 'ICD10', NULL, '31',
                     DATE '1970-01-01', DATE '2099-12-31', NULL),
                    (40, 'Extra', 'Condition', 'SNOMED', 'Clinical Finding', 'S', '40',
                     DATE '1970-01-01', DATE '2099-12-31', NULL),
                    (99, 'Empty', 'Condition', 'SNOMED', 'Clinical Finding', 'S', '99',
                     DATE '1970-01-01', DATE '2099-12-31', NULL);
                CREATE TABLE concept_ancestor (
                    ancestor_concept_id INT, descendant_concept_id INT,
                    min_levels_of_separation INT, max_levels_of_separation INT
                );
                CREATE TABLE concept_relationship (
                    concept_id_1 INT, concept_id_2 INT, relationship_id VARCHAR,
                    valid_start_date DATE, valid_end_date DATE, invalid_reason VARCHAR
                );
                """
            )
        finally:
            con.close()

    base_path = tmp_path / "adv_base.duckdb"
    opt_path = tmp_path / "adv_opt.duckdb"
    _build_adv_db(base_path)
    _build_adv_db(opt_path)

    csets = [
        {"id": 0, "name": "idx10", "expression": {"items": [{"concept": {"CONCEPT_ID": 10}}]}},
        {"id": 1, "name": "c20", "expression": {"items": [{"concept": {"CONCEPT_ID": 20}}]}},
        {"id": 2, "name": "s30", "expression": {"items": [{"concept": {"CONCEPT_ID": 30}}]}},
        {"id": 3, "name": "s31", "expression": {"items": [{"concept": {"CONCEPT_ID": 31}}]}},
        {"id": 4, "name": "c40", "expression": {"items": [{"concept": {"CONCEPT_ID": 40}}]}},
        {"id": 5, "name": "empty99", "expression": {"items": [{"concept": {"CONCEPT_ID": 99}}]}},
    ]
    primary = {
        "CriteriaList": [{"ConditionOccurrence": {"CodesetId": 0}}],
        "ObservationWindow": {"PriorDays": 0, "PostDays": 0},
        "PrimaryCriteriaLimit": {"Type": "All"},
    }
    w_all_prior = {"Start": {"Coeff": -1}, "End": {"Days": 0, "Coeff": 1}, "UseEventEnd": False}
    w_same_day = {
        "Start": {"Days": 0, "Coeff": -1},
        "End": {"Days": 0, "Coeff": 1},
        "UseEventEnd": False,
    }

    definitions: list[tuple[int, dict[str, object], set[str]]] = []

    # 1. QualifiedLimit=All x ExpressionLimit in (First, Last, All)
    for offset, lim in enumerate(("First", "Last", "All"), start=801):
        definitions.append(
            (
                offset,
                {
                    "ConceptSets": csets,
                    "PrimaryCriteria": primary,
                    "QualifiedLimit": {"Type": "All"},
                    "ExpressionLimit": {"Type": lim},
                    "InclusionRules": [
                        {
                            "name": "r0",
                            "expression": {
                                "Type": "ALL",
                                "CriteriaList": [
                                    {
                                        "Criteria": {"ConditionOccurrence": {"CodesetId": 4}},
                                        "StartWindow": w_all_prior,
                                        "Occurrence": {"Type": 0, "Count": 0},
                                    }
                                ],
                                "DemographicCriteriaList": [],
                                "Groups": [],
                            },
                        },
                        {
                            "name": "r1",
                            "expression": {
                                "Type": "ALL",
                                "CriteriaList": [
                                    {
                                        "Criteria": {"ConditionOccurrence": {"CodesetId": 1}},
                                        "StartWindow": w_all_prior,
                                        "Occurrence": {"Type": 1, "Count": 0},
                                    }
                                ],
                                "DemographicCriteriaList": [],
                                "Groups": [],
                            },
                        },
                    ],
                    "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
                },
                {"progressive_inclusion", "anti_join_rewrite"},
            )
        )

    # 2. Occurrence matrix: AT_LEAST 0, IsDistinct=True on NULL concept_id, Count>=2, Type=0/1/2
    definitions.append(
        (
            810,
            {
                "ConceptSets": csets,
                "PrimaryCriteria": primary,
                "QualifiedLimit": {"Type": "All"},
                "ExpressionLimit": {"Type": "All"},
                "InclusionRules": [
                    {
                        "name": "at_least_zero_and_distinct_null",
                        "expression": {
                            "Type": "ALL",
                            "CriteriaList": [
                                {
                                    "Criteria": {"ConditionOccurrence": {"CodesetId": 4}},
                                    "StartWindow": w_all_prior,
                                    "Occurrence": {"Type": 2, "Count": 0},
                                },
                                {
                                    "Criteria": {"ConditionOccurrence": {}},
                                    "StartWindow": {
                                        "Start": {"Days": 500, "Coeff": -1},
                                        "End": {"Days": 1, "Coeff": -1},
                                        "UseEventEnd": False,
                                    },
                                    "Occurrence": {"Type": 0, "Count": 0, "IsDistinct": True},
                                },
                            ],
                            "DemographicCriteriaList": [],
                            "Groups": [],
                        },
                    },
                    {
                        "name": "any_and_at_least_2",
                        "expression": {
                            "Type": "ANY",
                            "CriteriaList": [
                                {
                                    "Criteria": {"ConditionOccurrence": {"CodesetId": 4}},
                                    "StartWindow": w_all_prior,
                                    "Occurrence": {"Type": 2, "Count": 2},
                                },
                                {
                                    "Criteria": {"ConditionOccurrence": {"CodesetId": 1}},
                                    "StartWindow": w_all_prior,
                                    "Occurrence": {"Type": 0, "Count": 0},
                                },
                            ],
                            "DemographicCriteriaList": [],
                            "Groups": [],
                        },
                    },
                ],
                "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
            },
            {"progressive_inclusion", "anti_join_rewrite"},
        )
    )

    # 3. 2-level nested CorrelatedCriteria + First=True + overlapping observation_periods
    definitions.append(
        (
            811,
            {
                "ConceptSets": csets,
                "PrimaryCriteria": primary,
                "QualifiedLimit": {"Type": "All"},
                "ExpressionLimit": {"Type": "All"},
                "InclusionRules": [
                    {
                        "name": "not_empty99",
                        "expression": {
                            "Type": "ALL",
                            "CriteriaList": [
                                {
                                    "Criteria": {"ConditionOccurrence": {"CodesetId": 5}},
                                    "StartWindow": w_all_prior,
                                    "Occurrence": {"Type": 0, "Count": 0},
                                }
                            ],
                            "DemographicCriteriaList": [],
                            "Groups": [],
                        },
                    },
                    {
                        "name": "nested_first_true_overlapping_op",
                        "expression": {
                            "Type": "ALL",
                            "CriteriaList": [
                                {
                                    "Criteria": {
                                        "ConditionOccurrence": {
                                            "CodesetId": 1,
                                            "First": True,
                                            "CorrelatedCriteria": {
                                                "Type": "ALL",
                                                "CriteriaList": [
                                                    {
                                                        "Criteria": {
                                                            "ConditionOccurrence": {
                                                                "CodesetId": 1,
                                                                "ConditionSourceConcept": 2,
                                                            }
                                                        },
                                                        "StartWindow": w_same_day,
                                                        "Occurrence": {"Type": 0, "Count": 0},
                                                    },
                                                    {
                                                        "Criteria": {
                                                            "ConditionOccurrence": {
                                                                "CodesetId": 1,
                                                                "ConditionSourceConcept": 3,
                                                            }
                                                        },
                                                        "StartWindow": w_same_day,
                                                        "Occurrence": {"Type": 0, "Count": 0},
                                                    },
                                                ],
                                                "DemographicCriteriaList": [],
                                                "Groups": [],
                                            },
                                        }
                                    },
                                    "StartWindow": w_all_prior,
                                    "Occurrence": {"Type": 0, "Count": 0},
                                }
                            ],
                            "DemographicCriteriaList": [],
                            "Groups": [],
                        },
                    },
                ],
                "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
            },
            {"progressive_inclusion", "criteria_factoring", "anti_join_rewrite"},
        )
    )

    # 4. CriteriaGroup AT_LEAST(2), AT_MOST(0), empty group {}, DemographicCriteriaList, 0-row elim
    definitions.append(
        (
            812,
            {
                "ConceptSets": csets,
                "PrimaryCriteria": primary,
                "QualifiedLimit": {"Type": "All"},
                "ExpressionLimit": {"Type": "First"},
                "InclusionRules": [
                    {
                        "name": "mixed_demo_and_at_least_2",
                        "expression": {
                            "Type": "AT_LEAST",
                            "Count": 2,
                            "CriteriaList": [
                                {
                                    "Criteria": {"ConditionOccurrence": {"CodesetId": 4}},
                                    "StartWindow": w_all_prior,
                                    "Occurrence": {"Type": 2, "Count": 1},
                                }
                            ],
                            "DemographicCriteriaList": [{"Age": {"Op": "gt", "Value": 40}}],
                            "Groups": [
                                {
                                    "Type": "AT_MOST",
                                    "Count": 0,
                                    "CriteriaList": [
                                        {
                                            "Criteria": {"ConditionOccurrence": {"CodesetId": 5}},
                                            "StartWindow": w_all_prior,
                                            "Occurrence": {"Type": 2, "Count": 1},
                                        }
                                    ],
                                    "DemographicCriteriaList": [],
                                    "Groups": [],
                                },
                                {
                                    "Type": "ALL",
                                    "CriteriaList": [],
                                    "DemographicCriteriaList": [],
                                    "Groups": [],
                                },
                            ],
                        },
                    },
                    {
                        "name": "require_c40",
                        "expression": {
                            "Type": "ALL",
                            "CriteriaList": [
                                {
                                    "Criteria": {"ConditionOccurrence": {"CodesetId": 4}},
                                    "StartWindow": w_all_prior,
                                    "Occurrence": {"Type": 2, "Count": 1},
                                }
                            ],
                            "DemographicCriteriaList": [],
                            "Groups": [],
                        },
                    },
                ],
                "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
            },
            {"progressive_inclusion", "anti_join_rewrite"},
        )
    )
    definitions.append(
        (
            813,
            {
                "ConceptSets": csets,
                "PrimaryCriteria": primary,
                "QualifiedLimit": {"Type": "All"},
                "ExpressionLimit": {"Type": "First"},
                "InclusionRules": [
                    {
                        "name": "eliminates_all",
                        "expression": {
                            "Type": "ALL",
                            "CriteriaList": [
                                {
                                    "Criteria": {"ConditionOccurrence": {"CodesetId": 5}},
                                    "StartWindow": w_all_prior,
                                    "Occurrence": {"Type": 2, "Count": 1},
                                }
                            ],
                            "DemographicCriteriaList": [],
                            "Groups": [],
                        },
                    },
                    {
                        "name": "second_rule",
                        "expression": {
                            "Type": "ALL",
                            "CriteriaList": [
                                {
                                    "Criteria": {"ConditionOccurrence": {"CodesetId": 1}},
                                    "StartWindow": w_all_prior,
                                    "Occurrence": {"Type": 0, "Count": 0},
                                }
                            ],
                            "DemographicCriteriaList": [],
                            "Groups": [],
                        },
                    },
                ],
                "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
            },
            {"progressive_inclusion", "anti_join_rewrite"},
        )
    )

    pg.configure(optimize_sql=False)
    c_base = pg.connect(base_path, cdm_schema="main", work_schema="main")
    pg.configure(optimize_sql=True)
    c_opt = pg.connect(opt_path, cdm_schema="main", work_schema="main")
    pg.configure(optimize_sql="auto")
    with c_base as base_cdm, c_opt as opt_cdm:
        for cid, defn_obj, expected_passes in definitions:
            defn_str = json.dumps(defn_obj)
            raw_s = cohort_statements(
                defn_str, "duckdb", "main", "main", GENERATED_COHORT_TABLE, cid
            )
            plan = compile_circe_plan(
                raw_s,
                dialect="duckdb",
                cdm_schema="main",
                vocabulary_schema="main",
                target_schema="main",
                cohort_table=GENERATED_COHORT_TABLE,
                definition_json=defn_str,
            )
            assert expected_passes <= set(plan.applied_passes), (cid, plan.skipped_passes)

            tb = ensure_generated_cohorts(base_cdm, [(cid, defn_str)])
            to = ensure_generated_cohorts(opt_cdm, [(cid, defn_str)])
            rows_b = _fetch_cohort_rows(base_cdm, tb)
            rows_o = _fetch_cohort_rows(opt_cdm, to)
            verify_row_equivalence(rows_b, rows_o, label=f"adv_phase2_{cid}")
            if cid == 813:
                assert [r for r in rows_o if int(str(r[0])) == 813] == []
            if cid == 810:
                subjects_810 = {int(str(r[1])) for r in rows_o if int(str(r[0])) == 810}
                # Person 5 has condition_concept_id=NULL with IsDistinct=True, Count=0 -> kept
                assert 5 in subjects_810


@pytest.mark.cohorts
def test_phase25_passes_unit_and_multidialect() -> None:
    """Phase 2.5 passes compile cleanly across all 4 dialects with expected rewrites."""
    pytest.importorskip("circe")
    from prognos._cohorts.circe import cohort_statements

    csets = [
        {"id": 0, "name": "c10", "expression": {"items": [{"concept": {"CONCEPT_ID": 10}}]}},
        {"id": 1, "name": "c20", "expression": {"items": [{"concept": {"CONCEPT_ID": 20}}]}},
        {"id": 2, "name": "c40", "expression": {"items": [{"concept": {"CONCEPT_ID": 40}}]}},
    ]
    w_prior = {"Start": {"Coeff": -1}, "End": {"Days": 0, "Coeff": 1}, "UseEventEnd": False}

    # 1. AdditionalCriteria materialization + SQL Server QE.ordinal = 1 preservation
    ac_defn = json.dumps(
        {
            "ConceptSets": csets,
            "PrimaryCriteria": {
                "CriteriaList": [{"ConditionOccurrence": {"CodesetId": 0}}],
                "ObservationWindow": {"PriorDays": 0, "PostDays": 0},
                "PrimaryCriteriaLimit": {"Type": "All"},
            },
            "AdditionalCriteria": {
                "Type": "ALL",
                "CriteriaList": [
                    {
                        "Criteria": {"ConditionOccurrence": {"CodesetId": 1}},
                        "StartWindow": w_prior,
                        "Occurrence": {"Type": 0, "Count": 0},
                    },
                    {
                        "Criteria": {"ConditionOccurrence": {"CodesetId": 2}},
                        "StartWindow": w_prior,
                        "Occurrence": {"Type": 0, "Count": 0},
                    },
                    {
                        "Criteria": {"ConditionOccurrence": {"CodesetId": 0}},
                        "StartWindow": w_prior,
                        "Occurrence": {"Type": 2, "Count": 1},
                    },
                ],
                "DemographicCriteriaList": [
                    {
                        "Age": {"Op": "gte", "Value": 40},
                        "Gender": [{"CONCEPT_ID": 8507}],
                    }
                ],
                "Groups": [],
            },
            "QualifiedLimit": {"Type": "First"},
            "ExpressionLimit": {"Type": "All"},
            "InclusionRules": [],
            "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
        }
    )

    # 2. PrimaryCriteria nested CorrelatedCriteria factoring + dedup across 2 DrugEra branches
    pe_nested = {
        "Type": "ALL",
        "CriteriaList": [
            {
                "Criteria": {"ConditionOccurrence": {"CodesetId": 1}},
                "StartWindow": w_prior,
                "Occurrence": {"Type": 2, "Count": 1},
            }
        ],
        "DemographicCriteriaList": [],
        "Groups": [],
    }
    pe_factor_defn = json.dumps(
        {
            "ConceptSets": csets,
            "PrimaryCriteria": {
                "CriteriaList": [
                    {"DrugEra": {"CodesetId": 2, "CorrelatedCriteria": pe_nested}},
                    {"DrugEra": {"CodesetId": 2, "CorrelatedCriteria": pe_nested}},
                ],
                "ObservationWindow": {"PriorDays": 0, "PostDays": 0},
                "PrimaryCriteriaLimit": {"Type": "All"},
            },
            "QualifiedLimit": {"Type": "All"},
            "ExpressionLimit": {"Type": "All"},
            "InclusionRules": [],
            "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
        }
    )

    # 3a. Trivial cs=0, inc=0 matching limits -> elided Codesets, aliased included_events
    triv_alias_defn = json.dumps(
        {
            "ConceptSets": [],
            "PrimaryCriteria": {
                "CriteriaList": [{"ObservationPeriod": {}}],
                "ObservationWindow": {"PriorDays": 0, "PostDays": 0},
                "PrimaryCriteriaLimit": {"Type": "All"},
            },
            "QualifiedLimit": {"Type": "All"},
            "ExpressionLimit": {"Type": "All"},
            "InclusionRules": [],
            "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
        }
    )
    # 3b. Trivial cs=0, inc=0 differing ExpressionLimit=First -> ROW_NUMBER over qualified_events
    triv_first_defn = json.dumps(
        {
            "ConceptSets": [],
            "PrimaryCriteria": {
                "CriteriaList": [{"ObservationPeriod": {}}],
                "ObservationWindow": {"PriorDays": 0, "PostDays": 0},
                "PrimaryCriteriaLimit": {"Type": "All"},
            },
            "QualifiedLimit": {"Type": "All"},
            "ExpressionLimit": {"Type": "First"},
            "InclusionRules": [],
            "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
        }
    )
    # 3c. Trivial cs=0, inc=1 collapsed demographic rule
    triv_demo_rule_defn = json.dumps(
        {
            "ConceptSets": [],
            "PrimaryCriteria": {
                "CriteriaList": [{"ObservationPeriod": {}}],
                "ObservationWindow": {"PriorDays": 0, "PostDays": 0},
                "PrimaryCriteriaLimit": {"Type": "All"},
            },
            "QualifiedLimit": {"Type": "All"},
            "ExpressionLimit": {"Type": "All"},
            "InclusionRules": [
                {
                    "name": "male_40",
                    "expression": {
                        "Type": "ALL",
                        "CriteriaList": [],
                        "DemographicCriteriaList": [
                            {
                                "Age": {"Op": "gte", "Value": 40},
                                "Gender": [{"CONCEPT_ID": 8507}],
                            }
                        ],
                        "Groups": [],
                    },
                }
            ],
            "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
        }
    )
    # 3d. Non-trivial cs>0, inc=1 folded clinical rule (exercises PG unlogged + scratch policy)
    nontriv_inc1_defn = json.dumps(
        {
            "ConceptSets": csets,
            "PrimaryCriteria": {
                "CriteriaList": [{"ConditionOccurrence": {"CodesetId": 0}}],
                "ObservationWindow": {"PriorDays": 0, "PostDays": 0},
                "PrimaryCriteriaLimit": {"Type": "All"},
            },
            "QualifiedLimit": {"Type": "All"},
            "ExpressionLimit": {"Type": "All"},
            "InclusionRules": [
                {
                    "name": "no_prior_20",
                    "expression": {
                        "Type": "ALL",
                        "CriteriaList": [
                            {
                                "Criteria": {"ConditionOccurrence": {"CodesetId": 1}},
                                "StartWindow": w_prior,
                                "Occurrence": {"Type": 0, "Count": 0},
                            }
                        ],
                        "DemographicCriteriaList": [],
                        "Groups": [],
                    },
                }
            ],
            "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
        }
    )

    dialects: list[tuple[str, SessionProfile, dict[str, str | None]]] = [
        (
            "postgresql",
            SessionProfile(
                dialect="postgresql",
                work_schema="results",
                work_schema_writable=True,
                can_use_unlogged=True,
            ),
            {"temp_emulation_schema": None, "session_id": None},
        ),
        (
            "duckdb",
            SessionProfile(dialect="duckdb"),
            {"temp_emulation_schema": None, "session_id": None},
        ),
        (
            "sqlserver",
            SessionProfile(dialect="sqlserver"),
            {"temp_emulation_schema": "results", "session_id": None},
        ),
        (
            "databricks",
            SessionProfile(dialect="databricks"),
            {"temp_emulation_schema": "scratch", "session_id": "s1234567"},
        ),
    ]

    def _created_sqls(plan: ExecutionPlan, logical: str) -> list[str]:
        return [
            s.sql for s in plan.steps if s.label.startswith("create:") and s.label.endswith(logical)
        ]

    for dname, prof, dkw in dialects:
        ac_stmts = cohort_statements(
            ac_defn,
            dname,
            "cdm",
            "results",
            "prognos_cohort",
            1,
            vocabulary_schema="cdm",
            temp_emulation_schema=dkw["temp_emulation_schema"],
            session_id=dkw["session_id"],
        )
        ac_plan = compile_circe_plan(
            ac_stmts,
            dialect=dname,
            cdm_schema="cdm",
            vocabulary_schema="cdm",
            target_schema="results",
            cohort_table="prognos_cohort",
            definition_json=ac_defn,
            profile=prof,
            session_hex="a1b2c3d4" if dname == "postgresql" else None,
            databricks_session_id="s1234567" if dname == "databricks" else None,
        )
        assert "primary_events_materialization" in ac_plan.applied_passes, (
            dname,
            ac_plan.skipped_passes,
        )
        pe_creates = _created_sqls(ac_plan, "primary_events")
        assert len(pe_creates) == 1, dname
        qe_sql = _created_sqls(ac_plan, "qualified_events")[0]
        assert "-- Begin Primary Events" not in qe_sql
        assert "NOT EXISTS" in qe_sql and "EXISTS" in qe_sql
        if dname == "sqlserver":
            assert "WHERE QE.ordinal = 1" in qe_sql
        if dname == "postgresql":
            assert any(s.label == "ix:primary_events" for s in ac_plan.steps)
            assert not any("final_cohort" in s.sql and "ANALYZE" in s.sql for s in ac_plan.steps)

        pef_stmts = cohort_statements(
            pe_factor_defn,
            dname,
            "cdm",
            "results",
            "prognos_cohort",
            1,
            vocabulary_schema="cdm",
            temp_emulation_schema=dkw["temp_emulation_schema"],
            session_id=dkw["session_id"],
        )
        pef_plan = compile_circe_plan(
            pef_stmts,
            dialect=dname,
            cdm_schema="cdm",
            vocabulary_schema="cdm",
            target_schema="results",
            cohort_table="prognos_cohort",
            definition_json=pe_factor_defn,
            profile=prof,
            session_hex="a1b2c3d4" if dname == "postgresql" else None,
            databricks_session_id="s1234567" if dname == "databricks" else None,
        )
        joined_pef = "\n".join(s.sql for s in pef_plan.steps)
        if dname == "databricks":
            # Databricks skips unfiltered full-CDM PrimaryCriteria Delta factoring so Photon
            # reuses columnar scans in memory without S3/ADLS Parquet writes.
            assert "criteria_factoring" not in pef_plan.applied_passes
            assert "fc_base_pe_0" not in joined_pef and "fc_op_pe_0" not in joined_pef
        else:
            assert "criteria_factoring" in pef_plan.applied_passes, (
                dname,
                pef_plan.skipped_passes,
            )
            assert "fc_base_pe_0" in joined_pef and "fc_op_pe_0" in joined_pef
            assert "fc_base_pe_1" not in joined_pef

        # Trivial cs=0, inc=0 (matching limits)
        ta_stmts = cohort_statements(
            triv_alias_defn,
            dname,
            "cdm",
            "results",
            "prognos_cohort",
            1,
            vocabulary_schema="cdm",
            temp_emulation_schema=dkw["temp_emulation_schema"],
            session_id=dkw["session_id"],
        )
        ta_plan = compile_circe_plan(
            ta_stmts,
            dialect=dname,
            cdm_schema="cdm",
            vocabulary_schema="cdm",
            target_schema="results",
            cohort_table="prognos_cohort",
            definition_json=triv_alias_defn,
            profile=prof,
            session_hex="a1b2c3d4" if dname == "postgresql" else None,
            databricks_session_id="s1234567" if dname == "databricks" else None,
        )
        assert "trivial_pipeline_elision" in ta_plan.applied_passes, dname
        assert not _created_sqls(ta_plan, "inclusion_events")
        assert not _created_sqls(ta_plan, "included_events")
        if dname != "databricks":
            assert not any("codesets" in s.label for s in ta_plan.steps)
        if dname == "postgresql":
            assert (
                ta_plan.skipped_passes.get("unlogged_scratch") == "trivial cohort (pg_temp faster)"
            )
            assert not any(s.label == "ix:qualified_events" for s in ta_plan.steps)
            assert not any("final_cohort" in s.sql and "ANALYZE" in s.sql for s in ta_plan.steps)

        # Trivial cs=0, inc=0 with ExpressionLimit=First != QualifiedLimit=All
        tf_stmts = cohort_statements(
            triv_first_defn,
            dname,
            "cdm",
            "results",
            "prognos_cohort",
            1,
            vocabulary_schema="cdm",
            temp_emulation_schema=dkw["temp_emulation_schema"],
            session_id=dkw["session_id"],
        )
        tf_plan = compile_circe_plan(
            tf_stmts,
            dialect=dname,
            cdm_schema="cdm",
            vocabulary_schema="cdm",
            target_schema="results",
            cohort_table="prognos_cohort",
            definition_json=triv_first_defn,
            profile=prof,
            session_hex="a1b2c3d4" if dname == "postgresql" else None,
            databricks_session_id="s1234567" if dname == "databricks" else None,
        )
        assert "trivial_pipeline_elision" in tf_plan.applied_passes, dname
        assert not _created_sqls(tf_plan, "inclusion_events")
        inc_sql = _created_sqls(tf_plan, "included_events")[0]
        assert "row_number()" in inc_sql.lower()
        assert "qualified_events" in inc_sql

        # Trivial cs=0, inc=1 demographic rule folded into included_events
        td_stmts = cohort_statements(
            triv_demo_rule_defn,
            dname,
            "cdm",
            "results",
            "prognos_cohort",
            1,
            vocabulary_schema="cdm",
            temp_emulation_schema=dkw["temp_emulation_schema"],
            session_id=dkw["session_id"],
        )
        td_plan = compile_circe_plan(
            td_stmts,
            dialect=dname,
            cdm_schema="cdm",
            vocabulary_schema="cdm",
            target_schema="results",
            cohort_table="prognos_cohort",
            definition_json=triv_demo_rule_defn,
            profile=prof,
            session_hex="a1b2c3d4" if dname == "postgresql" else None,
            databricks_session_id="s1234567" if dname == "databricks" else None,
        )
        assert "trivial_pipeline_elision" in td_plan.applied_passes, dname
        assert "anti_join_rewrite" in td_plan.applied_passes, dname
        assert not _created_sqls(td_plan, "inclusion_events")
        if dname == "postgresql":
            assert (
                td_plan.skipped_passes.get("unlogged_scratch") == "trivial cohort (pg_temp faster)"
            )
            assert not any(s.label == "ix:qualified_events" for s in td_plan.steps)

        # Non-trivial cs>0, inc=1 on PG with UNLOGGED checks scratch_policy invariants
        if dname == "postgresql":
            nt_stmts = cohort_statements(
                nontriv_inc1_defn,
                dname,
                "cdm",
                "results",
                "prognos_cohort",
                1,
                vocabulary_schema="cdm",
            )
            nt_plan = compile_circe_plan(
                nt_stmts,
                dialect=dname,
                cdm_schema="cdm",
                vocabulary_schema="cdm",
                target_schema="results",
                cohort_table="prognos_cohort",
                definition_json=nontriv_inc1_defn,
                profile=prof,
                session_hex="a1b2c3d4",
            )
            assert "unlogged_scratch" in nt_plan.applied_passes
            assert "trivial_pipeline_elision" in nt_plan.applied_passes
            assert not any(s.label == "ix:qualified_events" for s in nt_plan.steps)
            va_inc = [
                s for s in nt_plan.steps if "VACUUM ANALYZE" in s.sql and "included_events" in s.sql
            ]
            assert len(va_inc) <= 1
            assert not any("final_cohort" in s.sql and "ANALYZE" in s.sql for s in nt_plan.steps)


@pytest.mark.cohorts
def test_phase25_adversarial_equivalence_duckdb(tmp_path: Path) -> None:
    """Phase 2.5 matches baseline row-for-row across AC, PE factoring, and trivial elision."""
    pytest.importorskip("circe")
    import duckdb

    from prognos._cohorts.circe import cohort_statements

    def _build_adv25_db(path: Path) -> None:
        con = duckdb.connect(str(path))
        try:
            con.execute(
                """
                CREATE TABLE cdm_source (
                    cdm_source_name VARCHAR, cdm_source_abbreviation VARCHAR,
                    cdm_holder VARCHAR, source_description VARCHAR,
                    source_documentation_reference VARCHAR, cdm_etl_reference VARCHAR,
                    source_release_date DATE, cdm_release_date DATE,
                    cdm_version VARCHAR, vocabulary_version VARCHAR
                );
                INSERT INTO cdm_source VALUES (
                    'Adv25', 'ADV25', 'Test', 'Adv25', NULL, NULL,
                    DATE '2024-01-01', DATE '2024-01-01', 'v5.4', 'v5.0'
                );
                CREATE TABLE person (
                    person_id BIGINT, gender_concept_id INT, year_of_birth INT,
                    month_of_birth INT, day_of_birth INT, birth_datetime TIMESTAMP,
                    race_concept_id INT, ethnicity_concept_id INT,
                    location_id BIGINT, provider_id BIGINT, care_site_id BIGINT,
                    person_source_value VARCHAR, gender_source_value VARCHAR,
                    gender_source_concept_id INT, race_source_value VARCHAR,
                    race_source_concept_id INT, ethnicity_source_value VARCHAR,
                    ethnicity_source_concept_id INT
                );
                INSERT INTO person VALUES
                    (1, 8507, 1960, 1, 1, NULL, 0, 0, NULL, NULL, NULL, 'p', 'M', 0, '', 0, '', 0),
                    (2, 8532, 1970, 1, 1, NULL, 0, 0, NULL, NULL, NULL, 'p', 'F', 0, '', 0, '', 0),
                    (3, 8507, 1995, 1, 1, NULL, 0, 0, NULL, NULL, NULL, 'p', 'M', 0, '', 0, '', 0),
                    (4, 8532, 1955, 1, 1, NULL, 0, 0, NULL, NULL, NULL, 'p', 'F', 0, '', 0, '', 0),
                    (5, 8507, 1975, 1, 1, NULL, 0, 0, NULL, NULL, NULL, 'p', 'M', 0, '', 0, '', 0),
                    (6, 8507, 1968, 1, 1, NULL, 0, 0, NULL, NULL, NULL, 'p', 'M', 0, '', 0, '', 0);

                CREATE TABLE observation_period (
                    observation_period_id BIGINT, person_id BIGINT,
                    observation_period_start_date DATE, observation_period_end_date DATE,
                    period_type_concept_id INT
                );
                INSERT INTO observation_period VALUES
                    (1, 1, DATE '2018-01-01', DATE '2020-12-31', 44814724),
                    (2, 1, DATE '2021-01-01', DATE '2024-01-01', 44814724),
                    (3, 2, DATE '2018-01-01', DATE '2018-12-31', 44814724),
                    (4, 2, DATE '2019-01-01', DATE '2024-01-01', 44814724),
                    (5, 3, DATE '2018-01-01', DATE '2024-01-01', 44814724),
                    (6, 4, DATE '2018-01-01', DATE '2024-01-01', 44814724),
                    (7, 5, DATE '2018-01-01', DATE '2024-01-01', 44814724),
                    (8, 6, DATE '2018-01-01', DATE '2024-01-01', 44814724);

                CREATE TABLE condition_occurrence (
                    condition_occurrence_id BIGINT, person_id BIGINT,
                    condition_concept_id INT, condition_start_date DATE,
                    condition_start_datetime TIMESTAMP, condition_end_date DATE,
                    condition_end_datetime TIMESTAMP, condition_type_concept_id INT,
                    condition_status_concept_id INT, stop_reason VARCHAR,
                    provider_id BIGINT, visit_occurrence_id BIGINT, visit_detail_id BIGINT,
                    condition_source_value VARCHAR, condition_source_concept_id INT,
                    condition_status_source_value VARCHAR
                );
                INSERT INTO condition_occurrence VALUES
                    (101, 1, 10, DATE '2020-02-01', NULL, DATE '2020-02-02', NULL,
                     0, 0, NULL, NULL, 1001, NULL, '', 0, NULL),
                    (102, 1, 10, DATE '2021-05-01', NULL, DATE '2021-05-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (201, 2, 10, DATE '2020-03-01', NULL, DATE '2020-03-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (301, 3, 10, DATE '2020-04-01', NULL, DATE '2020-04-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (401, 4, 10, DATE '2018-06-01', NULL, DATE '2018-06-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (402, 4, 10, DATE '2020-05-01', NULL, DATE '2020-05-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (501, 5, 10, DATE '2020-06-01', NULL, DATE '2020-06-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (601, 6, 10, DATE '2020-07-01', NULL, DATE '2020-07-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    -- Codeset 20 events (Person 3 has 2 distinct dates; Person 5 has 2 on same day)
                    (110, 1, 20, DATE '2019-01-10', NULL, DATE '2019-01-11', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (210, 2, 20, DATE '2019-08-01', NULL, DATE '2019-08-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (310, 3, 20, DATE '2019-05-01', NULL, DATE '2019-05-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (311, 3, 21, DATE '2020-01-05', NULL, DATE '2020-01-06', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (410, 4, 20, DATE '2020-01-05', NULL, DATE '2020-01-06', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (510, 5, 20, DATE '2020-05-10', NULL, DATE '2020-05-11', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (511, 5, 20, DATE '2020-05-10', NULL, DATE '2020-05-11', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    -- Codeset 30 / 40 exclusion events
                    (220, 2, 30, DATE '2019-09-01', NULL, DATE '2019-09-02', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL),
                    (420, 4, 40, DATE '2020-01-10', NULL, DATE '2020-01-11', NULL,
                     0, 0, NULL, NULL, NULL, NULL, '', 0, NULL);

                CREATE TABLE drug_era (
                    drug_era_id BIGINT, person_id BIGINT, drug_concept_id INT,
                    drug_era_start_date DATE, drug_era_end_date DATE,
                    drug_exposure_count INT, gap_days INT
                );
                INSERT INTO drug_era VALUES
                    (1, 1, 50, DATE '2019-07-01', DATE '2019-09-01', 1, 0),
                    (2, 3, 50, DATE '2020-03-01', DATE '2020-04-01', 2, 0),
                    (3, 4, 50, DATE '2020-01-01', DATE '2020-02-01', 1, 0),
                    (4, 5, 50, DATE '2020-06-01', DATE '2020-07-01', 2, 0);

                CREATE TABLE dose_era (
                    dose_era_id BIGINT, person_id BIGINT, drug_concept_id INT,
                    unit_concept_id INT, dose_value DOUBLE,
                    dose_era_start_date DATE, dose_era_end_date DATE
                );
                INSERT INTO dose_era VALUES
                    (1, 3, 50, 8576, 10.0, DATE '2020-03-01', DATE '2020-04-01');

                CREATE TABLE visit_occurrence (
                    visit_occurrence_id BIGINT, person_id BIGINT, visit_concept_id INT,
                    visit_start_date DATE, visit_start_datetime TIMESTAMP,
                    visit_end_date DATE, visit_end_datetime TIMESTAMP,
                    visit_type_concept_id INT, provider_id BIGINT, care_site_id BIGINT,
                    visit_source_value VARCHAR, visit_source_concept_id INT,
                    admitted_from_concept_id INT, admitted_from_source_value VARCHAR,
                    discharged_to_concept_id INT, discharged_to_source_value VARCHAR,
                    preceding_visit_occurrence_id BIGINT
                );
                INSERT INTO visit_occurrence VALUES
                    (1001, 1, 9202, DATE '2020-02-01', NULL, DATE '2020-02-01', NULL,
                     0, NULL, NULL, '', 0, 0, NULL, 0, NULL, NULL);

                CREATE TABLE concept (
                    concept_id INT, concept_name VARCHAR, domain_id VARCHAR,
                    vocabulary_id VARCHAR, concept_class_id VARCHAR, standard_concept VARCHAR,
                    concept_code VARCHAR, valid_start_date DATE, valid_end_date DATE,
                    invalid_reason VARCHAR
                );
                INSERT INTO concept VALUES
                    (10, 'Idx', 'Condition', 'SNOMED', 'Clinical Finding', 'S', '10',
                     DATE '1970-01-01', DATE '2099-12-31', NULL),
                    (20, 'Prior', 'Condition', 'SNOMED', 'Clinical Finding', 'S', '20',
                     DATE '1970-01-01', DATE '2099-12-31', NULL),
                    (21, 'Prior2', 'Condition', 'SNOMED', 'Clinical Finding', 'S', '21',
                     DATE '1970-01-01', DATE '2099-12-31', NULL),
                    (30, 'ExclA', 'Condition', 'SNOMED', 'Clinical Finding', 'S', '30',
                     DATE '1970-01-01', DATE '2099-12-31', NULL),
                    (40, 'ExclB', 'Condition', 'SNOMED', 'Clinical Finding', 'S', '40',
                     DATE '1970-01-01', DATE '2099-12-31', NULL),
                    (50, 'Drug50', 'Drug', 'RxNorm', 'Ingredient', 'S', '50',
                     DATE '1970-01-01', DATE '2099-12-31', NULL);
                CREATE TABLE concept_ancestor (
                    ancestor_concept_id INT, descendant_concept_id INT,
                    min_levels_of_separation INT, max_levels_of_separation INT
                );
                CREATE TABLE concept_relationship (
                    concept_id_1 INT, concept_id_2 INT, relationship_id VARCHAR,
                    valid_start_date DATE, valid_end_date DATE, invalid_reason VARCHAR
                );
                """
            )
        finally:
            con.close()

    base_path = tmp_path / "adv25_base.duckdb"
    opt_path = tmp_path / "adv25_opt.duckdb"
    _build_adv25_db(base_path)
    _build_adv25_db(opt_path)

    csets = [
        {"id": 0, "name": "c10", "expression": {"items": [{"concept": {"CONCEPT_ID": 10}}]}},
        {
            "id": 1,
            "name": "c20",
            "expression": {
                "items": [{"concept": {"CONCEPT_ID": 20}}, {"concept": {"CONCEPT_ID": 21}}]
            },
        },
        {"id": 2, "name": "c30", "expression": {"items": [{"concept": {"CONCEPT_ID": 30}}]}},
        {"id": 3, "name": "c40", "expression": {"items": [{"concept": {"CONCEPT_ID": 40}}]}},
        {"id": 4, "name": "d50", "expression": {"items": [{"concept": {"CONCEPT_ID": 50}}]}},
    ]
    w_prior = {"Start": {"Coeff": -1}, "End": {"Days": 0, "Coeff": 1}, "UseEventEnd": False}
    primary_cond = {
        "CriteriaList": [{"ConditionOccurrence": {"CodesetId": 0}}],
        "ObservationWindow": {"PriorDays": 0, "PostDays": 0},
        "PrimaryCriteriaLimit": {"Type": "All"},
    }

    definitions: list[tuple[int, dict[str, object], set[str]]] = []

    # 1. AdditionalCriteria with 2x Type=0 Count=0 + 1x Type=2 Count=1 + DemographicCriteria
    # tested under QualifiedLimit in (All, First, Last)
    ac_main = {
        "Type": "ALL",
        "CriteriaList": [
            {
                "Criteria": {"ConditionOccurrence": {"CodesetId": 2}},
                "StartWindow": w_prior,
                "Occurrence": {"Type": 0, "Count": 0},
            },
            {
                "Criteria": {"ConditionOccurrence": {"CodesetId": 3}},
                "StartWindow": w_prior,
                "Occurrence": {"Type": 0, "Count": 0},
            },
            {
                "Criteria": {"ConditionOccurrence": {"CodesetId": 1}},
                "StartWindow": w_prior,
                "Occurrence": {"Type": 2, "Count": 1},
            },
        ],
        "DemographicCriteriaList": [
            {
                "Age": {"Op": "gte", "Value": 35},
                "Gender": [{"CONCEPT_ID": 8507}, {"CONCEPT_ID": 8532}],
                "OccurrenceStartDate": {
                    "Op": "bt",
                    "Value": "2019-06-01",
                    "Extent": "2022-06-01",
                },
            }
        ],
        "Groups": [],
    }
    for offset, qlim in enumerate(("All", "First", "Last"), start=901):
        definitions.append(
            (
                offset,
                {
                    "ConceptSets": csets,
                    "PrimaryCriteria": primary_cond,
                    "AdditionalCriteria": ac_main,
                    "QualifiedLimit": {"Type": qlim},
                    "ExpressionLimit": {"Type": "All"},
                    "InclusionRules": [],
                    "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
                },
                {"primary_events_materialization", "trivial_pipeline_elision"},
            )
        )

    # 2. Mixed ANY / AT_MOST(0) AdditionalCriteria + DemographicCriteria
    definitions.append(
        (
            904,
            {
                "ConceptSets": csets,
                "PrimaryCriteria": primary_cond,
                "AdditionalCriteria": {
                    "Type": "ANY",
                    "CriteriaList": [
                        {
                            "Criteria": {"ConditionOccurrence": {"CodesetId": 0}},
                            "StartWindow": w_prior,
                            "Occurrence": {"Type": 2, "Count": 2},
                        }
                    ],
                    "DemographicCriteriaList": [
                        {"Age": {"Op": "gte", "Value": 60}, "Gender": [{"CONCEPT_ID": 8532}]}
                    ],
                    "Groups": [
                        {
                            "Type": "AT_MOST",
                            "Count": 0,
                            "CriteriaList": [
                                {
                                    "Criteria": {"ConditionOccurrence": {"CodesetId": 2}},
                                    "StartWindow": w_prior,
                                    "Occurrence": {"Type": 2, "Count": 1},
                                }
                            ],
                            "DemographicCriteriaList": [],
                            "Groups": [],
                        }
                    ],
                },
                "QualifiedLimit": {"Type": "All"},
                "ExpressionLimit": {"Type": "All"},
                "InclusionRules": [],
                "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
            },
            {"primary_events_materialization", "trivial_pipeline_elision"},
        )
    )

    # 3. PrimaryCriteria with 2 wrapped DrugEra branches sharing Codeset 4 + nested IsDistinct>=2
    # Plus DoseEra branch to verify multi-domain PrimaryCriteria with DoseEra
    corr_distinct_2 = {
        "Type": "ALL",
        "CriteriaList": [
            {
                "Criteria": {"ConditionOccurrence": {"CodesetId": 1}},
                "StartWindow": w_prior,
                "Occurrence": {"Type": 2, "Count": 2, "IsDistinct": True},
            }
        ],
        "DemographicCriteriaList": [],
        "Groups": [],
    }
    definitions.append(
        (
            905,
            {
                "ConceptSets": csets,
                "PrimaryCriteria": {
                    "CriteriaList": [
                        {"DrugEra": {"CodesetId": 4, "CorrelatedCriteria": corr_distinct_2}},
                        {"DrugEra": {"CodesetId": 4, "CorrelatedCriteria": corr_distinct_2}},
                        {"DoseEra": {"CodesetId": 4, "CorrelatedCriteria": corr_distinct_2}},
                    ],
                    "ObservationWindow": {"PriorDays": 0, "PostDays": 0},
                    "PrimaryCriteriaLimit": {"Type": "All"},
                },
                "QualifiedLimit": {"Type": "All"},
                "ExpressionLimit": {"Type": "All"},
                "InclusionRules": [],
                "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
            },
            {"criteria_factoring", "trivial_pipeline_elision"},
        )
    )

    # 4. cs=0, inc=0 across (QualifiedLimit, ExpressionLimit)
    primary_op = {
        "CriteriaList": [{"ObservationPeriod": {}}],
        "ObservationWindow": {"PriorDays": 0, "PostDays": 0},
        "PrimaryCriteriaLimit": {"Type": "All"},
    }
    for offset, (qlim, elim) in enumerate(
        (("All", "All"), ("All", "First"), ("All", "Last"), ("First", "All"), ("First", "First")),
        start=910,
    ):
        definitions.append(
            (
                offset,
                {
                    "ConceptSets": [],
                    "PrimaryCriteria": primary_op,
                    "QualifiedLimit": {"Type": qlim},
                    "ExpressionLimit": {"Type": elim},
                    "InclusionRules": [],
                    "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
                },
                {"trivial_pipeline_elision"},
            )
        )

    # 5. cs=0, inc=1 (DemographicCriteria Age+Gender+OccurrenceStartDate, and empty {})
    definitions.append(
        (
            920,
            {
                "ConceptSets": [],
                "PrimaryCriteria": primary_op,
                "QualifiedLimit": {"Type": "All"},
                "ExpressionLimit": {"Type": "All"},
                "InclusionRules": [
                    {
                        "name": "demo_filter",
                        "expression": {
                            "Type": "ALL",
                            "CriteriaList": [],
                            "DemographicCriteriaList": [
                                {
                                    "Age": {"Op": "gte", "Value": 45},
                                    "Gender": [{"CONCEPT_ID": 8507}],
                                    "OccurrenceStartDate": {
                                        "Op": "bt",
                                        "Value": "2020-06-01",
                                        "Extent": "2022-01-01",
                                    },
                                }
                            ],
                            "Groups": [],
                        },
                    }
                ],
                "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
            },
            {"anti_join_rewrite", "trivial_pipeline_elision"},
        )
    )
    definitions.append(
        (
            921,
            {
                "ConceptSets": [],
                "PrimaryCriteria": primary_op,
                "QualifiedLimit": {"Type": "All"},
                "ExpressionLimit": {"Type": "First"},
                "InclusionRules": [
                    {
                        "name": "empty_rule",
                        "expression": {
                            "Type": "ALL",
                            "CriteriaList": [],
                            "DemographicCriteriaList": [],
                            "Groups": [],
                        },
                    }
                ],
                "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
            },
            {"trivial_pipeline_elision"},
        )
    )

    pg.configure(optimize_sql=False)
    c_base = pg.connect(base_path, cdm_schema="main", work_schema="main")
    pg.configure(optimize_sql=True)
    c_opt = pg.connect(opt_path, cdm_schema="main", work_schema="main")
    pg.configure(optimize_sql="auto")
    with c_base as base_cdm, c_opt as opt_cdm:
        for cid, defn_obj, expected_passes in definitions:
            defn_str = json.dumps(defn_obj)
            stmts = cohort_statements(defn_str, "duckdb", "main", "main", "prognos_cohort", cid)
            plan = compile_circe_plan(
                stmts,
                dialect="duckdb",
                cdm_schema="main",
                vocabulary_schema="main",
                target_schema="main",
                cohort_table="prognos_cohort",
                definition_json=defn_str,
                profile=SessionProfile(dialect="duckdb"),
            )
            assert expected_passes <= set(plan.applied_passes), (
                cid,
                plan.applied_passes,
                plan.skipped_passes,
            )

            tb = ensure_generated_cohorts(base_cdm, [(cid, defn_str)])
            to = ensure_generated_cohorts(opt_cdm, [(cid, defn_str)])
            rows_b = _fetch_cohort_rows(base_cdm, tb)
            rows_o = _fetch_cohort_rows(opt_cdm, to)
            verify_row_equivalence(rows_b, rows_o, label=f"adv_phase25_{cid}")

            if cid == 905:
                # Only Person 3 has >= 2 distinct prior condition_concept_ids in Codeset 1 (20, 21)
                subjects_905 = {int(str(r[1])) for r in rows_o if int(str(r[0])) == 905}
                assert subjects_905 == {3}, rows_o
                # Person 5 has 2 events with concept_id=20 -> IsDistinct=True must exclude 5
                assert 5 not in subjects_905
            if cid == 901:
                # Person 1 and Person 5 meet AC (Person 3 < 35y, Person 4 has c40, Person 2 has c30)
                subjects_901 = {int(str(r[1])) for r in rows_o if int(str(r[0])) == 901}
                assert subjects_901 == {1, 5}, rows_o


def test_pg_session_guardrails_sets_temp_buffers_even_with_unlogged() -> None:
    """temp_buffers is raised lazily even when UNLOGGED scratch is available."""
    from prognos._sqlopt.scratch import pg_session_guardrails

    executed: list[str] = []

    class _FakeExec:
        dialect = "postgresql"

        def execute(self, sql: str) -> None:
            executed.append(sql)

        def fetch_rows(self, sql: str) -> list[tuple[object, ...]]:
            return []

    prof = SessionProfile(
        dialect="postgresql",
        server_version_num=170004,
        work_schema="temp",
        work_schema_writable=True,
        can_use_unlogged=True,
        pg_temp_touched=False,
        temp_buffers_kb=8192,
        effective_io_concurrency=200,
        probed=True,
    )
    with pg_session_guardrails(_FakeExec(), prof, OptimizeConfig()):
        pass

    assert "SET temp_buffers = '256MB'" in executed
    assert not any("effective_io_concurrency" in s for s in executed)


def test_pg_session_guardrails_caps_io_concurrency_when_temp_buffers_stays_small() -> None:
    """When temp_buffers cannot be raised on PG 17+, cap effective_io_concurrency safely."""
    from prognos._sqlopt.scratch import pg_session_guardrails

    executed: list[str] = []

    class _FakeExec:
        dialect = "postgresql"

        def execute(self, sql: str) -> None:
            executed.append(sql)

        def fetch_rows(self, sql: str) -> list[tuple[object, ...]]:
            return []

    prof = SessionProfile(
        dialect="postgresql",
        server_version_num=170004,
        work_schema="temp",
        work_schema_writable=True,
        can_use_unlogged=True,
        owns_connection=False,
        pg_temp_touched=True,
        temp_buffers_kb=8192,
        effective_io_concurrency=200,
        probed=True,
    )
    with pg_session_guardrails(_FakeExec(), prof, OptimizeConfig()):
        assert "SET effective_io_concurrency = 16" in executed
        assert not any("temp_buffers" in s for s in executed)

    assert executed[-1] == "SET effective_io_concurrency = 200"
