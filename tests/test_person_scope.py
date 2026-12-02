"""Tests for _sqlopt person_scope pass and target-scoped Circe outcome/covariate execution."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

import prognos as pg
from prognos._cohorts.circe import GENERATED_COHORT_TABLE, cohort_statements
from prognos._sqlopt.config import OptimizeConfig
from prognos._sqlopt.dialects import dialect_spec
from prognos._sqlopt.passes.person_scope import apply_person_scope
from prognos._sqlopt.pipeline import compile_circe_plan
from prognos._sqlopt.profile import SessionProfile
from prognos.covariates import CohortPresence, Covariates, Demographics, Window

FIXTURES = Path(__file__).parent / "fixtures" / "cohorts"


def _fixture_text(name: str) -> str:
    return (FIXTURES / f"{name}.json").read_text(encoding="utf-8")


# --- Pure _sqlopt unit tests (no circepy needed) -----------------------------------------------


@pytest.mark.parametrize(
    ("dialect", "cdm_schema", "table_sql", "scope_ref", "expect_broadcast"),
    [
        ("duckdb", "main", '"main".CONDITION_OCCURRENCE co', '"prognos_cohort_rows"', False),
        ("postgresql", "cdm", '"cdm".OBSERVATION_PERIOD OP', '"work"."pso_scope"', False),
        ("sqlserver", "cdm.dbo", "[cdm].[dbo].DRUG_EXPOSURE de", "#scope", False),
        (
            "databricks",
            "main.cdm",
            "`main`.`cdm`.CONDITION_OCCURRENCE co",
            "`main`.`work`.`p1234_rows`",
            True,
        ),
    ],
)
def test_apply_person_scope_rewrites_omop_person_tables_across_dialects(
    dialect: str,
    cdm_schema: str,
    table_sql: str,
    scope_ref: str,
    expect_broadcast: bool,
) -> None:
    spec = dialect_spec(dialect)
    sql = (
        f"CREATE TABLE out_tbl AS SELECT co.person_id FROM {table_sql} "
        "JOIN Codesets cs ON cs.concept_id = co.condition_concept_id"
    )
    out, count, skip = apply_person_scope(
        [sql],
        spec,
        cdm_schema=cdm_schema,
        person_scope_table=scope_ref,
        person_scope_rows=50_000,
    )
    assert skip is None
    assert count == 1
    assert f"INNER JOIN {scope_ref} _ps ON _ps.person_id = _t.person_id)" in out[0]
    if expect_broadcast:
        assert "/*+ BROADCAST(_ps) */" in out[0]
    else:
        assert "BROADCAST" not in out[0]


def test_apply_person_scope_respects_broadcast_cap_and_non_person_tables() -> None:
    spec = dialect_spec("databricks")
    stmts = [
        # Vocabulary table: must NOT be scoped.
        "CREATE TABLE c AS SELECT k.concept_id FROM `main`.`cdm`.CONCEPT k",
        # Person table on RIGHT side of LEFT JOIN with AS alias: must wrap inside derived table.
        (
            "CREATE TABLE q AS SELECT e.person_id "
            "FROM `main`.`cdm`.CONDITION_OCCURRENCE e "
            "LEFT JOIN `main`.`cdm`.VISIT_OCCURRENCE AS v "
            "ON v.visit_occurrence_id = e.visit_occurrence_id "
            "LEFT JOIN `main`.`cdm`.PROVIDER pr ON pr.provider_id = e.provider_id"
        ),
        # Unaliased table: skipped safely (no invalid unaliased derived table).
        "SELECT person_id FROM `main`.`cdm`.PERSON WHERE gender_concept_id = 8507",
        # DELETE statement: never rewritten.
        "DELETE FROM `main`.`cdm`.PERSON WHERE person_id = 1",
    ]
    # Above Databricks 250k broadcast cap -> skip person_scope to avoid multi-million shuffle joins.
    skipped_out, skipped_count, skipped_reason = apply_person_scope(
        stmts,
        spec,
        cdm_schema="main.cdm",
        person_scope_table="`main`.`work`.`scope`",
        person_scope_rows=500_000,
    )
    assert skipped_count == 0
    assert skipped_reason is not None and "broadcast cap" in skipped_reason
    assert skipped_out == stmts

    # Within Databricks broadcast cap -> wraps person tables (including LEFT JOIN) with BROADCAST.
    out, count, skip = apply_person_scope(
        stmts,
        spec,
        cdm_schema="main.cdm",
        person_scope_table="`main`.`work`.`scope`",
        person_scope_rows=250_000,
    )
    assert skip is None
    assert count == 2  # CONDITION_OCCURRENCE + VISIT_OCCURRENCE only
    assert out[0] == stmts[0]
    assert "INNER JOIN `main`.`work`.`scope` _ps" in out[1]
    assert (
        "LEFT JOIN (SELECT /*+ BROADCAST(_ps) */ _t.* FROM `main`.`cdm`.VISIT_OCCURRENCE _t"
        in out[1]
    )
    assert "LEFT JOIN `main`.`cdm`.PROVIDER pr" in out[1]
    assert out[2] == stmts[2]
    assert out[3] == stmts[3]

    # Single-node/indexed dialects (e.g. PostgreSQL) still scope above 250k rows without BROADCAST.
    pg_sql = 'CREATE TEMP TABLE q AS SELECT co.person_id FROM "cdm".CONDITION_OCCURRENCE co'
    pg_out, pg_count, pg_skip = apply_person_scope(
        [pg_sql],
        dialect_spec("postgresql"),
        cdm_schema="cdm",
        person_scope_table='"work"."scope"',
        person_scope_rows=500_000,
    )
    assert pg_skip is None
    assert pg_count == 1
    assert 'INNER JOIN "work"."scope" _ps ON _ps.person_id = _t.person_id)' in pg_out[0]
    assert "BROADCAST" not in pg_out[0]


def test_compile_circe_plan_honors_person_scope_config_flags() -> None:
    stmts = [
        "CREATE TABLE `main`.`work`.pg123456q USING DELTA AS "
        "SELECT co.person_id FROM `main`.`cdm`.CONDITION_OCCURRENCE co",
        "DROP TABLE IF EXISTS `main`.`work`.pg123456q",
    ]
    profile = SessionProfile(dialect="databricks", work_schema="main.work")

    # Enabled by default when person_scope_table is passed.
    plan_on = compile_circe_plan(
        stmts,
        dialect="databricks",
        cdm_schema="main.cdm",
        target_schema="main.work",
        cohort_table="ephem",
        profile=profile,
        databricks_session_id="pg123456",
        person_scope_table="`main`.`work`.`scope`",
        person_scope_rows=10_000,
    )
    assert "person_scope" in plan_on.applied_passes
    assert any("/*+ BROADCAST(_ps) */" in s.sql for s in plan_on.steps)
    # Scope table itself must never appear in cleanup steps.
    assert not any("`scope`" in s.sql for s in plan_on.cleanup_steps)

    # Disabled via OptimizeConfig(enable_person_scope=False).
    plan_off = compile_circe_plan(
        stmts,
        dialect="databricks",
        cdm_schema="main.cdm",
        target_schema="main.work",
        cohort_table="ephem",
        profile=profile,
        config=OptimizeConfig(enable_person_scope=False),
        databricks_session_id="pg123456",
        person_scope_table="`main`.`work`.`scope`",
    )
    assert "person_scope" not in plan_off.applied_passes
    assert plan_off.skipped_passes.get("person_scope") == "disabled by config"
    assert not any("`scope`" in s.sql for s in plan_off.steps)

    # Unscoped call leaves skipped_passes clean (no person_scope noise).
    plan_unscoped = compile_circe_plan(
        stmts,
        dialect="databricks",
        cdm_schema="main.cdm",
        target_schema="main.work",
        cohort_table="ephem",
        profile=profile,
        databricks_session_id="pg123456",
    )
    assert "person_scope" not in plan_unscoped.applied_passes
    assert "person_scope" not in plan_unscoped.skipped_passes


@pytest.mark.cohorts
def test_compile_circe_plan_person_scope_composes_with_databricks_temp_views() -> None:
    pytest.importorskip("circe")
    defn = json.dumps(
        {
            "ConceptSets": [
                {
                    "id": 0,
                    "name": "c",
                    "expression": {"items": [{"concept": {"CONCEPT_ID": 192671}}]},
                }
            ],
            "PrimaryCriteria": {
                "CriteriaList": [{"ConditionOccurrence": {"CodesetId": 0}}],
                "ObservationWindow": {"PriorDays": 0, "PostDays": 0},
                "PrimaryCriteriaLimit": {"Type": "First"},
            },
            "QualifiedLimit": {"Type": "First"},
            "ExpressionLimit": {"Type": "First"},
            "InclusionRules": [
                {
                    "name": "rule1",
                    "expression": {
                        "Type": "ALL",
                        "CriteriaList": [
                            {
                                "Criteria": {"ConditionOccurrence": {"CodesetId": 0}},
                                "StartWindow": {
                                    "Start": {"Coeff": -1},
                                    "End": {"Days": 0, "Coeff": 1},
                                },
                                "Occurrence": {"Type": 0, "Count": 0},
                            }
                        ],
                        "DemographicCriteriaList": [],
                        "Groups": [],
                    },
                },
                {
                    "name": "rule2",
                    "expression": {
                        "Type": "ALL",
                        "CriteriaList": [
                            {
                                "Criteria": {"VisitOccurrence": {}},
                                "StartWindow": {
                                    "Start": {"Days": 365, "Coeff": -1},
                                    "End": {"Days": 0, "Coeff": 1},
                                },
                                "Occurrence": {"Type": 2, "Count": 1},
                            }
                        ],
                        "DemographicCriteriaList": [],
                        "Groups": [],
                    },
                },
            ],
            "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
        }
    )
    sid = "pgab12cd"
    raw = cohort_statements(
        defn,
        "databricks",
        "main.cdm",
        "main.work",
        "pgsc_ephem_cohort",
        999,
        temp_emulation_schema="main.work",
        session_id=sid,
    )
    plan = compile_circe_plan(
        raw,
        dialect="databricks",
        cdm_schema="main.cdm",
        target_schema="main.work",
        cohort_table="pgsc_ephem_cohort",
        definition_json=defn,
        profile=SessionProfile(dialect="databricks", work_schema="main.work"),
        databricks_session_id=sid,
        person_scope_table="`main`.`work`.`p999_rows`",
        person_scope_rows=50_000,
    )
    assert "person_scope" in plan.applied_passes
    assert "progressive_inclusion" in plan.applied_passes
    assert "anti_join_rewrite" in plan.applied_passes
    assert "databricks_temp_views" in plan.applied_passes
    assert any("/*+ BROADCAST(_ps) */" in s.sql for s in plan.steps)
    assert any("CREATE OR REPLACE TEMPORARY VIEW" in s.sql for s in plan.steps)
    assert not any("DROP TABLE IF EXISTS `main`.`work`.`p999_rows`" in s.sql for s in plan.steps)


# --- End-to-end Circe parity and isolation tests on Eunomia ------------------------------------


@pytest.mark.cohorts
def test_scoped_outcome_and_covariate_cohorts_exact_parity_and_cleanup(
    eunomia_file: Path, tmp_path: Path
) -> None:
    pytest.importorskip("circe")
    base_db = tmp_path / "base.duckdb"
    opt_db = tmp_path / "opt.duckdb"
    shutil.copy2(eunomia_file, base_db)
    shutil.copy2(eunomia_file, opt_db)

    target = pg.Cohort.from_file(FIXTURES / "celecoxibAge40.json")
    outcome = pg.Cohort.from_file(FIXTURES / "gi_bleed.json")
    cov_existing = pg.Cohort(2, name="Diclofenac existing")
    cov_def = pg.Cohort.from_file(FIXTURES / "celecoxibAge40Male.json")
    problem = pg.Problem(
        target=target,
        outcome=outcome,
        time_at_risk=pg.TimeAtRisk(1, 365),
        prior_outcome="exclude",
    )
    covariates = Covariates(
        [
            Demographics(),
            CohortPresence(cohorts=[cov_existing, cov_def], window=Window(-365, 0)),
        ]
    )

    def _open_pair(db_base: Path, db_opt: Path) -> tuple[pg.CdmDatabase, pg.CdmDatabase]:
        pg.configure(optimize_sql=False)
        c_base = pg.connect(db_base, work_schema="main")
        pg.configure(optimize_sql=True)
        c_opt = pg.connect(db_opt, work_schema="main")
        pg.configure(optimize_sql="auto")
        return c_base, c_opt

    c_base, c_opt = _open_pair(base_db, opt_db)
    with c_base as cdm_base, c_opt as cdm_opt:
        d_base = pg.extract(problem, cdm_base, covariates=covariates)
        d_opt = pg.extract(problem, cdm_opt, covariates=covariates)

        assert d_opt.population.equals(d_base.population)
        assert d_opt.attrition.to_arrow().equals(d_base.attrition.to_arrow())
        assert d_opt.covariate_data.reference.equals(d_base.covariate_data.reference)
        assert d_opt.covariate_data.to_arrow().equals(d_base.covariate_data.to_arrow())

        # Scoped outcome & covariate Circe SQL must have used person_scope.
        assert any(
            "_ps ON _ps.person_id = _t.person_id" in sql for sql in cdm_opt._adapter.statements
        )

        # Target is cached in prognos_cohort; scoped outcome & covariate are NOT stored there.
        assert target.id in cdm_opt._generated_cohorts
        assert outcome.id not in cdm_opt._generated_cohorts
        assert cov_def.id not in cdm_opt._generated_cohorts

        # Ephemeral pgsc_* tables must be dropped cleanly.
        leftover = cdm_opt._adapter.fetch_arrow(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main' AND table_name LIKE 'pgsc_%'"
        )
        assert leftover.num_rows == 0


@pytest.mark.cohorts
def test_scoped_outcome_does_not_poison_wider_target_in_same_session(
    eunomia_file: Path, tmp_path: Path
) -> None:
    pytest.importorskip("circe")
    base_db = tmp_path / "base.duckdb"
    opt_db = tmp_path / "opt.duckdb"
    shutil.copy2(eunomia_file, base_db)
    shutil.copy2(eunomia_file, opt_db)

    narrow_target = pg.Cohort.from_file(FIXTURES / "celecoxibAge40Male.json")
    wide_target = pg.Cohort.from_file(FIXTURES / "celecoxib.json")
    outcome = pg.Cohort.from_file(FIXTURES / "gi_bleed.json")
    covariates = Covariates([Demographics()])

    p_narrow = pg.Problem(target=narrow_target, outcome=outcome, time_at_risk=pg.TimeAtRisk(1, 365))
    p_wide = pg.Problem(target=wide_target, outcome=outcome, time_at_risk=pg.TimeAtRisk(1, 365))

    pg.configure(optimize_sql=True)
    c_opt = pg.connect(opt_db, work_schema="main")
    pg.configure(optimize_sql=False)
    c_base = pg.connect(base_db, work_schema="main")
    pg.configure(optimize_sql="auto")
    with c_opt as cdm_opt, c_base as cdm_base:
        # Run narrow target first, then wide target on the SAME connection.
        _ = pg.extract(p_narrow, cdm_opt, covariates=covariates)
        d_wide_opt = pg.extract(p_wide, cdm_opt, covariates=covariates)
        d_wide_base = pg.extract(p_wide, cdm_base, covariates=covariates)

        assert d_wide_opt.population.equals(d_wide_base.population)
        assert d_wide_opt.attrition.to_arrow().equals(d_wide_base.attrition.to_arrow())
        assert outcome.id not in cdm_opt._generated_cohorts


@pytest.mark.cohorts
def test_scoped_outcome_deduplicates_multi_entry_target_cohorts(
    eunomia_file: Path, tmp_path: Path
) -> None:
    """Multi-entry targets must deduplicate person_id so scoped Circe scans never duplicate rows."""
    pytest.importorskip("circe")
    base_db = tmp_path / "base.duckdb"
    opt_db = tmp_path / "opt.duckdb"
    shutil.copy2(eunomia_file, base_db)
    shutil.copy2(eunomia_file, opt_db)

    outcome = pg.Cohort.from_file(FIXTURES / "gi_bleed.json")
    pg.configure(optimize_sql=True)
    c_opt = pg.connect(opt_db, work_schema="main")
    pg.configure(optimize_sql=False)
    c_base = pg.connect(base_db, work_schema="main")
    pg.configure(optimize_sql="auto")
    with c_opt as cdm_opt, c_base as cdm_base:
        for conn in (cdm_opt, cdm_base):
            conn._adapter.execute(
                "INSERT INTO main.cohort "
                "(cohort_definition_id, subject_id, cohort_start_date, cohort_end_date) "
                "SELECT 9001, subject_id, cohort_start_date, cohort_end_date "
                "FROM main.cohort WHERE cohort_definition_id = 1 "
                "UNION ALL "
                "SELECT 9001, subject_id, cohort_start_date + INTERVAL 30 DAY, "
                "cohort_end_date + INTERVAL 30 DAY "
                "FROM main.cohort WHERE cohort_definition_id = 1"
            )
        problem = pg.Problem(
            target=pg.Cohort(9001),
            outcome=outcome,
            time_at_risk=pg.TimeAtRisk(1, 365),
            first_entry_only=False,
        )
        covariates = Covariates([Demographics()])
        d_opt = pg.extract(problem, cdm_opt, covariates=covariates)
        d_base = pg.extract(problem, cdm_base, covariates=covariates)

        assert d_opt.population.equals(d_base.population)
        assert d_opt.attrition.to_arrow().equals(d_base.attrition.to_arrow())
        assert any("SELECT DISTINCT person_id FROM" in sql for sql in cdm_opt._adapter.statements)


@pytest.mark.cohorts
@pytest.mark.cyclops
def test_scoped_cohorts_with_cache_and_max_outcomes_and_predict_new(
    eunomia_file: Path, tmp_path: Path
) -> None:
    pytest.importorskip("circe")
    base_db = tmp_path / "base.duckdb"
    opt_db = tmp_path / "opt.duckdb"
    shutil.copy2(eunomia_file, base_db)
    shutil.copy2(eunomia_file, opt_db)

    target = pg.Cohort.from_file(FIXTURES / "celecoxib.json")
    outcome = pg.Cohort.from_file(FIXTURES / "gi_bleed.json")
    cov_def = pg.Cohort.from_file(FIXTURES / "celecoxibAge40.json")
    problem = pg.Problem(target=target, outcome=outcome, time_at_risk=pg.TimeAtRisk(1, 365))
    covariates = Covariates(
        [Demographics(), CohortPresence(cohorts=[cov_def], window=Window(-365, 0))]
    )

    cache_dir = tmp_path / "cache"
    pg.configure(optimize_sql=True)
    c_opt = pg.connect(opt_db, work_schema="main")
    pg.configure(optimize_sql=False)
    c_base = pg.connect(base_db, work_schema="main")
    pg.configure(optimize_sql="auto")
    with c_opt as cdm_opt, c_base as cdm_base:
        d1 = pg.extract(
            problem, cdm_opt, covariates=covariates, max_outcomes=50, seed=0, cache=cache_dir
        )
        d_base = pg.extract(problem, cdm_base, covariates=covariates, max_outcomes=50, seed=0)
        assert d1.population.equals(d_base.population)
        assert d1.covariate_data.to_arrow().equals(d_base.covariate_data.to_arrow())

        # Second call hits the outcome-sampled cache cleanly without regenerating scoped cohorts.
        stmts_before = len(cdm_opt._adapter.statements)
        d2 = pg.extract(
            problem, cdm_opt, covariates=covariates, max_outcomes=50, seed=0, cache=cache_dir
        )
        assert d2.population.equals(d1.population)
        assert not any("pgsc_" in s for s in cdm_opt._adapter.statements[stmts_before:])

        # predict(model, cdm, outcome=...) exercises extract_new with scoped Circe outcome & cov.
        partition = pg.split(d1, pg.Split(test_fraction=0.25, folds=2), seed=0)
        model = pg.fit(pg.LogisticRegression(variance=0.1), d1, partition, seed=0)
        preds_opt = pg.predict(model, cdm_opt, target=target, outcome=outcome)
        preds_base = pg.predict(model, cdm_base, target=target, outcome=outcome)
        assert preds_opt.to_arrow().equals(preds_base.to_arrow())
        assert not cdm_opt._adapter.table_exists("main", GENERATED_COHORT_TABLE) or (
            outcome.id not in cdm_opt._generated_cohorts
        )
