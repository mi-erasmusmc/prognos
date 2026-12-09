"""PostgreSQL: the dialect, the ADBC adapter, and parity of every query with DuckDB.

These tests need a PostgreSQL server: set ``PROGNOS_TEST_POSTGRESQL`` to its URI
(for example ``postgresql://prognos:prognos@localhost:5432/prognos``). The
``postgresql_uri`` fixture loads Eunomia into it with the CDM's PostgreSQL column
types, so that NUMERIC and 32-bit ids are exercised.

The parity tests run the same query on Eunomia in DuckDB and in PostgreSQL and require
the same table, row for row and type for type. To cover a new covariate analysis, add it
to ``ANALYSES``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

import prognos as pg
from prognos._db.connection import Adapter, PostgresAdapter
from prognos._db.covariates import concept_groups_for_descendants_sql, concepts_base_sql
from prognos._db.dialect import PostgresDialect
from prognos._db.population import cohort_rows_sql
from prognos._errors import DatabaseError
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

from .conftest import PG_CDM_SCHEMA, PG_COHORT_SCHEMA

pytestmark = pytest.mark.postgresql

PROBLEM = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))

_DOMAINS = ("condition", "drug", "procedure", "measurement", "observation", "device", "visit")

ANALYSES: list[CovariateAnalysis] = [
    Demographics(),
    Demographics(age="years", sex=False),
    Demographics(age="none", sex=False, race=True, ethnicity=True),
    Demographics(age="none", sex=False, index_year=True, index_month=True),
    *[Concepts(domain=domain) for domain in _DOMAINS],
    Concepts(domain="condition", ancestors=True, window=Window(None, -1)),
    Concepts(domain="drug", ancestors=True, window=Window(None, -1)),
    Concepts(domain="condition", eras=True),
    Concepts(domain="drug", eras=True),
    Concepts(domain="condition", eras=True, ancestors=True, window=Window(-30, 0)),
    Concepts(domain="drug", eras=True, ancestors=True, window=Window(None, -1)),
    *[ConceptCounts(domain=domain) for domain in _DOMAINS],
    ConceptCounts(domain="condition", window=Window(None, 0)),
    *[MeasurementValues(aggregate=a) for a in ("last", "min", "max", "mean")],
    MeasurementValues(as_range_groups=True),
    CohortPresence(cohorts=[pg.Cohort(2), pg.Cohort(3), pg.Cohort(4)], window=Window(None, 0)),
    CohortPresence(cohorts=[pg.Cohort(4)], window=Window(-30, 0)),
    Events(),
    Events(domains=["condition", "visit"], window=Window(None, 0)),
    *[RiskScore(score=score) for score in ("charlson", "chads2", "cha2ds2_vasc", "dcsi")],
    RiskScore(score="charlson", window=Window(-365, 0)),
    *[RiskScore(score=score, window=Window(None, 0)) for score in ("chads2", "cha2ds2_vasc")],
]
"""One entry per covariate analysis and option that changes its SQL."""


def _id(analysis: CovariateAnalysis) -> str:
    fields = {
        f.name: getattr(analysis, f.name)
        for f in dataclasses.fields(analysis)
        if getattr(analysis, f.name) != f.default
    }
    return type(analysis).__name__ + "".join(f"-{k}={v}" for k, v in sorted(fields.items()))


_ROWS = "prognos_test_rows"


@pytest.fixture(scope="module")
def databases(
    eunomia_file: Path, postgresql_uri: str
) -> Iterator[tuple[pg.CdmDatabase, pg.CdmDatabase]]:
    """Eunomia in DuckDB and in PostgreSQL, each with the cohort rows of cohort 1."""
    duck = pg.eunomia()
    post = pg.connect(postgresql_uri, cdm_schema=PG_CDM_SCHEMA, cohort_schema=PG_COHORT_SCHEMA)
    try:
        for cdm in (duck, post):
            d = cdm._adapter.dialect
            cohorts = d.qualify(cdm.cohort_schema, cdm.cohort_table)
            cdm._adapter.execute(d.drop_table(_ROWS))
            cdm._adapter.execute(
                d.create_temp_table(_ROWS, cohort_rows_sql(d, cdm.cdm_schema, cohorts, 1))
            )
        yield duck, post
    finally:
        duck.close()
        post.close()


def _same(duck: pa.Table, post: pa.Table, keys: list[str]) -> None:
    """Assert that two tables are equal, with the same types, after sorting by keys."""
    assert post.schema.remove_metadata() == duck.schema.remove_metadata()
    order = [(key, "ascending") for key in keys]
    assert post.sort_by(order).to_pylist() == duck.sort_by(order).to_pylist()


def _context(cdm: pg.CdmDatabase) -> ExtractionContext:
    d = cdm._adapter.dialect
    return ExtractionContext(
        dialect=d.name,
        cdm_schema=cdm.cdm_schema,
        cohort_table=d.quote(_ROWS),
        generated_cohorts=d.qualify(cdm.cohort_schema, cdm.cohort_table),
    )


@pytest.mark.parametrize("analysis", ANALYSES, ids=_id)
def test_covariate_query_gives_the_same_table_on_postgresql(
    databases: tuple[pg.CdmDatabase, pg.CdmDatabase], analysis: CovariateAnalysis
) -> None:
    duck, post = databases
    tables = [cdm._adapter.fetch_arrow(analysis.build_sql(_context(cdm))) for cdm in (duck, post)]
    # Eunomia has no device exposures, no measurement values and nobody who scores on
    # the DCSI; everything else must give rows to compare.
    empty = (
        (isinstance(analysis, Concepts | ConceptCounts) and analysis.domain == "device")
        or isinstance(analysis, MeasurementValues)
        or (isinstance(analysis, RiskScore) and analysis.score == "dcsi")
    )
    assert (tables[0].num_rows == 0) == empty
    keys = [c for c in ("row_id", "covariate_key", "day_offset", "unit_concept_id",
                        "value_concept_id") if c in tables[0].column_names]  # fmt: skip
    _same(tables[0], tables[1], keys)


_MEASUREMENT_ANALYSES = [
    *[
        MeasurementValues(aggregate=a, window=Window(-30, 0))
        for a in ("last", "min", "max", "mean")
    ],
    *[
        MeasurementValues(aggregate=a, as_range_groups=True, window=Window(-30, 0))
        for a in ("last", "min", "max", "mean")
    ],
]


@pytest.mark.parametrize("analysis", _MEASUREMENT_ANALYSES, ids=_id)
def test_measurement_values_give_the_same_table_on_postgresql(
    databases: tuple[pg.CdmDatabase, pg.CdmDatabase], analysis: MeasurementValues
) -> None:
    # Eunomia records no measurement values, so this uses hand-built tables: values
    # (NUMERIC on PostgreSQL, as in the CDM), units, a missing unit, a value of exactly
    # 0, two values on the same day, and normal ranges.
    from datetime import date, timedelta

    index = date(2020, 6, 1)
    rows = pa.table(
        {
            "row_id": pa.array([0, 1, 2], pa.int32()),
            "person_id": pa.array([10, 20, 30], pa.int64()),
            "index_date": pa.array([index] * 3, pa.date32()),
        }
    )
    records = [
        # person, concept, day, value, unit, low, high
        (10, 3000, -40, 9.0, 8840, 4.0, 6.0),  # before the window
        (10, 3000, -30, 7.5, 8840, 4.0, 6.0),
        (10, 3000, -3, 5.0, 8840, 4.0, 6.0),
        (10, 3000, -3, 3.25, 8840, 4.0, 6.0),  # same day: the lower value is the last
        (10, 3000, -2, 1.0, None, None, None),  # no unit, no range
        (10, 3001, 0, 0.0, 8840, 0.0, 1.0),  # a value of exactly 0, on the index date
        (20, 3000, -10, 6.0, 8840, 4.0, 6.0),  # on the range end
        (20, 3000, -9, None, 8840, 4.0, 6.0),  # no value
        (20, 3001, -1, 2.5, 8753, 0.0, 1.0),
    ]
    measurement = pa.table(
        {
            "person_id": pa.array([r[0] for r in records], pa.int64()),
            "measurement_concept_id": pa.array([r[1] for r in records], pa.int32()),
            "measurement_date": pa.array([index + timedelta(days=r[2]) for r in records]),
            "value_as_number": pa.array([r[3] for r in records], pa.float64()),
            "unit_concept_id": pa.array([r[4] for r in records], pa.int32()),
            "range_low": pa.array([r[5] for r in records], pa.float64()),
            "range_high": pa.array([r[6] for r in records], pa.float64()),
        }
    )
    concept = pa.table(
        {
            "concept_id": pa.array([3000, 3001, 8840, 8753], pa.int32()),
            "concept_name": ["Glucose", "Troponin", "mg/dL", "mmol/L"],
        }
    )
    tables = []
    for cdm, temp_schema in zip(databases, ("temp", "pg_temp"), strict=True):
        adapter = cdm._adapter
        d = adapter.dialect
        uploaded = {"prognos_m_rows": rows, "measurement": measurement, "concept": concept}
        try:
            for name, table in uploaded.items():
                adapter.upload(name, table)
            if d.name == "postgresql":
                for column in ("value_as_number", "range_low", "range_high"):
                    adapter.execute(
                        f"ALTER TABLE pg_temp.measurement ALTER COLUMN {column} TYPE NUMERIC"
                    )
            context = ExtractionContext(
                dialect=d.name, cdm_schema=temp_schema, cohort_table=d.quote("prognos_m_rows")
            )
            tables.append(adapter.fetch_arrow(analysis.build_sql(context)))
        finally:
            for name in uploaded:
                adapter.execute(d.drop_table(name))
    assert tables[0].num_rows > 0
    _same(tables[0], tables[1], ["row_id", "covariate_key", "unit_concept_id", "value_concept_id"])


def test_cohort_rows_are_the_same_on_postgresql(
    databases: tuple[pg.CdmDatabase, pg.CdmDatabase],
) -> None:
    duck, post = databases
    duck_rows, post_rows = (
        cdm._adapter.fetch_arrow(f"SELECT * FROM {cdm._adapter.dialect.quote(_ROWS)}")
        for cdm in (duck, post)
    )
    assert duck_rows.num_rows == 1844
    _same(duck_rows, post_rows, ["row_id"])


_SQLOPT_PREFIXES = (
    "DROP TABLE",
    "CREATE TEMPORARY TABLE",
    "CREATE UNLOGGED TABLE",
    "CREATE OR REPLACE",
    "CREATE INDEX",
    "ALTER TABLE",
    "COMMENT ON TABLE",
    "ANALYZE",
    "VACUUM ANALYZE",
    "SET ",
    "SELECT pg_try_advisory_lock",
    "SELECT pg_advisory_unlock",
)


def _queries(cdm: pg.CdmDatabase) -> list[str]:
    """Return the logical extraction queries that match across platforms.

    Drops, scratch uploads, index/vacuum maintenance, and sqlopt session probes/guardrails
    are left out, as is the cohort-table check when connected without a ``work_schema``.
    """
    return [
        s
        for s in cdm._adapter.statements
        if not s.startswith(_SQLOPT_PREFIXES)
        and "pg_catalog.pg_my_temp_schema()" not in s
        and "pg_catalog.pg_locks" not in s
        and not (s.startswith("SELECT cohort_definition_id FROM") and s.endswith("WHERE 1 = 0"))
    ]


def _same_data(duck: pg.PredictionData, post: pg.PredictionData) -> None:
    assert post.population.equals(duck.population)
    assert post.attrition.to_arrow().equals(duck.attrition.to_arrow())
    assert post.covariate_data.reference.equals(duck.covariate_data.reference)
    assert post.covariate_data.to_arrow().equals(duck.covariate_data.to_arrow())


PROBLEMS = [
    PROBLEM,
    dataclasses.replace(PROBLEM, first_entry_only=False, prior_outcome="keep"),
    dataclasses.replace(
        PROBLEM,
        time_at_risk=pg.TimeAtRisk(0, 30, end_anchor="cohort_end"),
        incomplete_follow_up="drop_non_outcomes",
        min_prior_observation=0,
        prior_outcome_lookback=180,
    ),
    pg.Problem(target=pg.Cohort(4), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 730)),
]


@pytest.mark.parametrize("problem", PROBLEMS, ids=range(len(PROBLEMS)))
def test_extract_gives_the_same_population_and_covariates_on_postgresql(
    eunomia_file: Path, pg_cdm: pg.CdmDatabase, problem: pg.Problem
) -> None:
    covariates = Covariates([Demographics(), Concepts(domain="drug", ancestors=True)])
    with pg.eunomia() as duck:
        expected = pg.extract(problem, duck, covariates=covariates)
        duck_queries = len(_queries(duck))
    got = pg.extract(problem, pg_cdm, covariates=covariates)
    _same_data(expected, got)
    assert len(_queries(pg_cdm)) == duck_queries


def test_every_statement_of_extract_runs_on_postgresql(
    eunomia_file: Path, pg_cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    """All analyses at once, with sampling, exclusions and the cache (and its reuse)."""
    covariates = Covariates(ANALYSES[:1] + ANALYSES[5:], exclude_concepts=[1118084])
    options: dict[str, Any] = {"covariates": covariates, "max_persons": 1000, "seed": 7}
    with pg.eunomia() as duck:
        expected = pg.extract(PROBLEM, duck, cache=tmp_path / "duck", **options)
        duck_queries = len(_queries(duck))
    got = pg.extract(PROBLEM, pg_cdm, cache=tmp_path / "pg", **options)
    _same_data(expected, got)
    # DuckDB fuses MeasurementValues(aggregate="last") into the multi-aggregate scan via arg_min(),
    # whereas PostgreSQL runs "last" in its own ROW_NUMBER() query alongside the fused min/max/mean.
    assert len(_queries(pg_cdm)) == duck_queries + 1
    again = pg.extract(PROBLEM, pg_cdm, cache=tmp_path / "pg", **options)
    _same_data(expected, again)


@pytest.mark.cyclops
def test_develop_gives_the_same_predictions_on_postgresql(
    eunomia_file: Path, pg_cdm: pg.CdmDatabase
) -> None:
    pytest.importorskip("cyclops")
    with pg.eunomia() as duck:
        expected = pg.develop(PROBLEM, duck)
    got = pg.develop(PROBLEM, pg_cdm)
    assert got.model.estimator == expected.model.estimator
    for part in ("train", "cv", "test"):
        a = expected.predictions[part].to_arrow().sort_by("row_id")
        b = got.predictions[part].to_arrow().sort_by("row_id")
        assert b.column("row_id").equals(a.column("row_id"))
        np.testing.assert_array_equal(
            np.asarray(b.column("risk").to_numpy()), np.asarray(a.column("risk").to_numpy())
        )


# The adapter, the dialect and connect.


def test_connect_reads_the_source_and_counts_cohorts(pg_cdm: pg.CdmDatabase) -> None:
    assert pg_cdm.source.dialect == "postgresql"
    assert pg_cdm.source.cdm_source_name == "Synthea synthetic health database"
    assert (pg_cdm.cdm_schema, pg_cdm.cohort_schema) == (PG_CDM_SCHEMA, PG_COHORT_SCHEMA)
    assert pg_cdm.cohort_counts([pg.Cohort(1), pg.Cohort(3), pg.Cohort(99)]) == {
        1: 1844,
        3: 479,
        99: 0,
    }
    assert isinstance(pg_cdm._adapter, PostgresAdapter)


def test_the_eunomia_copy_has_the_cdm_column_types(pg_cdm: pg.CdmDatabase) -> None:
    types = pg_cdm._adapter.fetch_arrow(
        "SELECT column_name, data_type FROM information_schema.columns "
        f"WHERE table_schema = '{PG_CDM_SCHEMA}' AND table_name = 'measurement'"
    )
    by_name = dict(zip(*types.to_pydict().values(), strict=True))
    assert by_name["value_as_number"] == "numeric"
    assert by_name["measurement_date"] == "date"
    assert by_name["person_id"] == "integer"


def test_dialect_date_arithmetic_and_casts_run_on_postgresql(pg_cdm: pg.CdmDatabase) -> None:
    d = PostgresDialect()
    jan1, mar1, jan31, may2 = (
        "DATE '2020-01-01'",
        "DATE '2020-03-01'",
        "DATE '2020-01-31'",
        "DATE '2020-05-02'",
    )
    sql = (
        f"SELECT {d.date_diff(jan1, mar1)} AS diff, {d.add_days(jan31, '-31')} AS earlier, "
        f"{d.year(may2)} AS y, {d.month(may2)} AS m, {d.cast('1.5', 'double')} AS x, "
        f"{d.cast('7', 'smallint')} AS s, {d.cast('7', 'text')} AS t"
    )
    table = pg_cdm._adapter.fetch_arrow(sql)
    row = table.to_pylist()[0]
    assert row == {
        "diff": 60,
        "earlier": table.column("earlier")[0].as_py(),
        "y": 2020,
        "m": 5,
        "x": 1.5,
        "s": 7,
        "t": "7",
    }
    assert str(row["earlier"]) == "2019-12-31"
    assert table.schema.field("diff").type == pa.int32()
    assert table.schema.field("s").type == pa.int16()


def test_numeric_comes_back_as_text_unless_cast(pg_cdm: pg.CdmDatabase) -> None:
    """Why every numeric CDM column is cast in SQL (ADR 0005)."""
    adapter = pg_cdm._adapter
    adapter.execute(adapter.dialect.drop_table("prognos_numbers"))
    adapter.execute(
        adapter.dialect.create_temp_table(
            "prognos_numbers", "SELECT CAST(x AS NUMERIC) AS x FROM (VALUES (1.25), (2.5)) v(x)"
        )
    )
    raw = adapter.fetch_arrow('SELECT x FROM "prognos_numbers"')
    assert not pa.types.is_floating(raw.schema.field("x").type)
    real = adapter.dialect.cast("x", "real")
    cast = adapter.fetch_arrow(f'SELECT {real} AS x FROM "prognos_numbers"')
    assert cast.schema.field("x").type == pa.float32()
    assert sorted(cast.column("x").to_pylist()) == [1.25, 2.5]


def test_upload_replaces_a_temporary_table(pg_cdm: pg.CdmDatabase) -> None:
    adapter = pg_cdm._adapter
    adapter.upload("prognos_people", pa.table({"person_id": pa.array([3, 1, 2], pa.int64())}))
    adapter.upload("prognos_people", pa.table({"person_id": pa.array([5, 5], pa.int64())}))
    total = adapter.dialect.cast("SUM(person_id)", "bigint")  # SUM(BIGINT) is NUMERIC
    result = adapter.fetch_arrow(f'SELECT {total} AS s FROM "prognos_people"')
    assert result.column("s").to_pylist() == [10]
    schema = adapter.fetch_arrow(
        "SELECT n.nspname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
        "WHERE c.relname = 'prognos_people'"
    )
    assert schema.column("nspname").to_pylist()[0].startswith("pg_temp")
    analysed = adapter.fetch_arrow(
        "SELECT CAST(reltuples AS BIGINT) AS n FROM pg_class WHERE relname = 'prognos_people'"
    )
    assert analysed.column("n").to_pylist() == [2]


def test_a_created_temporary_table_is_analysed(pg_cdm: pg.CdmDatabase) -> None:
    adapter = pg_cdm._adapter
    d = adapter.dialect
    adapter.execute(d.drop_table("prognos_made"))
    adapter.execute(d.create_temp_table("prognos_made", "SELECT generate_series(1, 7) AS x"))
    analysed = adapter.fetch_arrow(
        "SELECT CAST(reltuples AS BIGINT) AS n FROM pg_class WHERE relname = 'prognos_made'"
    )
    assert analysed.column("n").to_pylist() == [7]


def test_drop_table_never_drops_a_permanent_table(postgresql_uri: str) -> None:
    import adbc_driver_postgresql.dbapi as driver

    with driver.connect(postgresql_uri, autocommit=True) as connection:
        adapter = PostgresAdapter(connection)
        adapter.execute("CREATE TABLE IF NOT EXISTS public.prognos_keep (x INTEGER)")
        try:
            adapter.execute(adapter.dialect.drop_table("prognos_keep"))
            assert adapter.fetch_arrow("SELECT COUNT(*) AS n FROM public.prognos_keep").num_rows
        finally:
            adapter.execute("DROP TABLE public.prognos_keep")


def test_failing_statement_raises_and_the_next_one_runs(pg_cdm: pg.CdmDatabase) -> None:
    adapter = pg_cdm._adapter
    with pytest.raises(DatabaseError) as raised:
        adapter.fetch_arrow("SELECT * FROM no_such_table")
    text = str(raised.value)
    assert "postgresql" in text
    assert "no_such_table" in text.split("The database said:")[1]
    assert adapter.fetch_arrow("SELECT 1 AS x").column("x").to_pylist() == [1]


def test_an_open_adbc_connection_is_used_and_not_closed(postgresql_uri: str) -> None:
    import adbc_driver_postgresql.dbapi as driver

    with driver.connect(postgresql_uri, autocommit=True) as connection:
        with pg.connect(connection, cdm_schema=PG_CDM_SCHEMA, cohort_schema="results") as cdm:
            assert cdm.source.dialect == "postgresql"
        with pg.connect(
            connection, cdm_schema=PG_CDM_SCHEMA, cohort_schema="results", dialect="postgresql"
        ) as cdm:
            assert cdm.cohort_counts([pg.Cohort(2)]) == {2: 850}
        cursor = connection.cursor()
        cursor.execute("SELECT 1")
        assert cursor.fetchone() == (1,)
        cursor.close()


def test_a_connection_with_an_open_transaction_is_refused(postgresql_uri: str) -> None:
    """In a transaction, prognos' probes for optional tables would abort everything after."""
    import adbc_driver_postgresql.dbapi as driver

    with driver.connect(postgresql_uri) as connection:
        with pytest.raises(DatabaseError, match="autocommit"):
            pg.connect(connection, cdm_schema=PG_CDM_SCHEMA, cohort_schema=PG_COHORT_SCHEMA)
        cursor = connection.cursor()
        cursor.execute("SELECT 1")
        assert cursor.fetchone() == (1,)
        cursor.close()


def test_dialect_must_match_the_connection(postgresql_uri: str, eunomia_file: Path) -> None:
    import adbc_driver_postgresql.dbapi as driver

    with pytest.raises(DatabaseError, match="does not match"):
        pg.connect(postgresql_uri, dialect="duckdb")
    with driver.connect(postgresql_uri, autocommit=True) as connection:
        with pytest.raises(DatabaseError, match="does not match"):
            pg.connect(connection, dialect="duckdb")
    with pytest.raises(DatabaseError, match="not DuckDB"):
        pg.connect(eunomia_file, dialect="postgresql")


def test_an_unreachable_server_raises_without_showing_the_password() -> None:
    url = "postgresql://someone:s3cret-word@localhost:1/nothing"
    with pytest.raises(DatabaseError, match="could not be reached") as raised:
        pg.connect(url)
    assert "s3cret-word" not in str(raised.value)


def test_a_schema_without_cdm_raises(postgresql_uri: str) -> None:
    with pytest.raises(DatabaseError, match="no OMOP CDM"):
        pg.connect(postgresql_uri, cdm_schema="no_such_schema")


def test_every_statement_is_logged(pg_cdm: pg.CdmDatabase) -> None:
    adapter: Adapter = pg_cdm._adapter
    before = len(adapter.statements)
    adapter.fetch_arrow("SELECT 3 AS x")
    adapter.upload("prognos_logged", pa.table({"x": [1]}))
    assert adapter.statements[before] == "SELECT 3 AS x"
    assert any("prognos_logged" in s for s in adapter.statements[before + 1 :])


def test_loading_eunomia_again_does_nothing(postgresql_uri: str) -> None:
    import subprocess
    import sys

    tool = Path(__file__).parent.parent / "tools" / "postgres_eunomia.py"
    done = subprocess.run(
        [sys.executable, str(tool), postgresql_uri], capture_output=True, text=True, check=True
    )
    assert "already" in done.stdout


@pytest.fixture
def mixed_case_schema(postgresql_uri: str) -> Iterator[str]:
    """A schema "PrognosMixed" holding a copy of the cohort table as "Cohort"."""
    import adbc_driver_postgresql.dbapi as driver

    name = "PrognosMixed"
    with driver.connect(postgresql_uri, autocommit=True) as connection:
        cursor = connection.cursor()
        cursor.execute(f'DROP SCHEMA IF EXISTS "{name}" CASCADE')
        cursor.execute(f'CREATE SCHEMA "{name}"')
        cursor.execute(f'CREATE TABLE "{name}"."Cohort" AS SELECT * FROM {PG_COHORT_SCHEMA}.cohort')
        cursor.close()
        try:
            yield name
        finally:
            cursor = connection.cursor()
            cursor.execute(f'DROP SCHEMA IF EXISTS "{name}" CASCADE')
            cursor.close()


def test_a_cohort_table_in_another_case_is_named_at_connect(
    postgresql_uri: str, mixed_case_schema: str
) -> None:
    # Found by the milestone 2 review: a mixed-case name failed only at extract, with a
    # message that did not suggest the right spelling.
    with pytest.raises(DatabaseError, match=r"has PrognosMixed\.Cohort: names are case"):
        pg.connect(
            postgresql_uri,
            cdm_schema=PG_CDM_SCHEMA,
            cohort_schema="prognosmixed",
            cohort_table="cohort",
        )
    with pytest.raises(DatabaseError, match="has the schema PrognosMixed"):
        pg.connect(
            postgresql_uri,
            cdm_schema=PG_CDM_SCHEMA,
            cohort_schema="prognosmixed",
            cohort_table="other",
        )
    with pg.connect(
        postgresql_uri,
        cdm_schema=PG_CDM_SCHEMA,
        cohort_schema=mixed_case_schema,
        cohort_table="Cohort",
    ) as cdm:
        assert cdm.cohort_counts([pg.Cohort(2)]) == {2: 850}


def test_a_missing_cohort_table_is_reported_at_connect(postgresql_uri: str) -> None:
    with pytest.raises(DatabaseError, match=r"cohort table cdm\.nothing cannot be read"):
        pg.connect(postgresql_uri, cdm_schema=PG_CDM_SCHEMA, cohort_table="nothing")


def test_a_cdm_schema_in_another_case_is_named_at_connect(postgresql_uri: str) -> None:
    with pytest.raises(DatabaseError, match="has the schema cdm: pass cdm_schema='cdm'"):
        pg.connect(postgresql_uri, cdm_schema="CDM", cohort_schema=PG_COHORT_SCHEMA)


def test_table_exists_and_streaming_batches_and_dbapi_on_postgresql(
    pg_cdm: pg.CdmDatabase, postgresql_uri: str
) -> None:
    import adbc_driver_postgresql.dbapi as driver

    from prognos._db.connection import DbApiAdapter

    adapter = pg_cdm._adapter
    assert adapter.table_exists(PG_CDM_SCHEMA, "person")
    assert adapter.table_exists(PG_CDM_SCHEMA, "cdm_source")
    assert not adapter.table_exists(PG_CDM_SCHEMA, "no_such_table")

    batches = list(
        adapter.fetch_batches(
            f"SELECT person_id FROM {adapter.dialect.qualify(PG_CDM_SCHEMA, 'person')} "
            "ORDER BY person_id",
            batch_size=500,
        )
    )
    assert sum(b.num_rows for b in batches) == 2694

    # Generic DbApiAdapter fallback works end-to-end against real PostgreSQL (standard
    # PEP 249 tuple-only wrapper, exposing no ADBC Arrow methods).
    class Pep249PgCursor:
        def __init__(self, inner: Any) -> None:  # noqa: ANN401
            self._inner = inner

        @property
        def description(self) -> Any:  # noqa: ANN401
            return self._inner.description

        def execute(self, sql: str) -> None:
            self._inner.execute(sql)

        def fetchmany(self, size: int = 100) -> list[tuple[Any, ...]]:
            return list(self._inner.fetchmany(size))

        def close(self) -> None:
            self._inner.close()

    class Pep249PgConn:
        def __init__(self, inner: Any) -> None:  # noqa: ANN401
            self._inner = inner

        def cursor(self) -> Pep249PgCursor:
            return Pep249PgCursor(self._inner.cursor())

        def commit(self) -> None:
            self._inner.commit()

        def close(self) -> None:
            pass

    with driver.connect(postgresql_uri, autocommit=True) as raw_conn:
        with pg.connect(
            Pep249PgConn(raw_conn),
            cdm_schema=PG_CDM_SCHEMA,
            cohort_schema=PG_COHORT_SCHEMA,
            dialect="postgresql",
        ) as wrapped:
            assert isinstance(wrapped._adapter, DbApiAdapter)
            extracted = pg.extract(
                PROBLEM,
                wrapped,
                covariates=Covariates([Demographics()]),
                max_persons=200,
                seed=1,
            )
            assert extracted.population.num_rows > 0


def test_concepts_base_and_descendants_sql_parity_on_postgresql(
    databases: tuple[pg.CdmDatabase, pg.CdmDatabase],
) -> None:
    """Unexpanded base queries and filtered ancestor queries match between DuckDB and PostgreSQL."""
    from prognos._db.connection import ScratchSpace

    duck, post = databases
    single = [Concepts(domain="condition", ancestors=True, window=Window(-365, -1))]
    multi = [
        Concepts(domain="condition", ancestors=True, window=Window(-365, -1)),
        Concepts(domain="condition", ancestors=True, window=Window(-30, -1)),
        Concepts(domain="condition", ancestors=True, window=Window(-90, 0)),
    ]
    duck_single_sql, _, _ = concepts_base_sql(single, _context(duck))
    post_single_sql, _, _ = concepts_base_sql(single, _context(post))
    duck_single = duck._adapter.fetch_arrow(duck_single_sql)
    post_single = post._adapter.fetch_arrow(post_single_sql)
    _same(duck_single, post_single, ["row_id", "concept_id"])

    duck_multi_sql, _, _ = concepts_base_sql(multi, _context(duck))
    post_multi_sql, _, _ = concepts_base_sql(multi, _context(post))
    duck_multi = duck._adapter.fetch_arrow(duck_multi_sql)
    post_multi = post._adapter.fetch_arrow(post_multi_sql)
    _same(duck_multi, post_multi, ["row_id", "concept_id"])

    obs_cids = pa.table({"concept_id": duck_multi.column("concept_id").unique()})
    for domain, eras in (("condition", False), ("drug", True)):
        with ScratchSpace(duck._adapter) as d_scratch, ScratchSpace(post._adapter) as p_scratch:
            d_ref = d_scratch.upload("obs_cids", obs_cids)
            p_ref = p_scratch.upload("obs_cids", obs_cids)
            d_edges = duck._adapter.fetch_arrow(
                concept_groups_for_descendants_sql(
                    duck._adapter.dialect,
                    duck.cdm_schema,
                    domain,
                    eras=eras,
                    descendants_table=d_ref,
                )
            )
            p_edges = post._adapter.fetch_arrow(
                concept_groups_for_descendants_sql(
                    post._adapter.dialect,
                    post.cdm_schema,
                    domain,
                    eras=eras,
                    descendants_table=p_ref,
                )
            )
            _same(d_edges, p_edges, ["descendant_concept_id", "ancestor_concept_id"])


def test_client_side_ancestor_extract_on_postgresql_matches_duckdb(
    eunomia_file: Path, pg_cdm: pg.CdmDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full client-side ancestor extraction on PostgreSQL 17 matches DuckDB and SQL fallback."""
    from prognos._engine.native import native_module

    assert native_module() is not None
    covariates = Covariates(
        [
            Demographics(),
            Concepts(domain="condition", ancestors=True, window=Window(-365, -1)),
            Concepts(domain="condition", ancestors=True, window=Window(-30, -1)),
            Concepts(domain="drug", ancestors=True, eras=True),
        ]
    )
    with pg.eunomia() as duck:
        expected = pg.extract(PROBLEM, duck, covariates=covariates)
    got_native = pg.extract(PROBLEM, pg_cdm, covariates=covariates)
    _same_data(expected, got_native)

    monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
    got_sql = pg.extract(PROBLEM, pg_cdm, covariates=covariates)
    _same_data(got_native, got_sql)


@pytest.mark.cohorts
def test_generated_circe_cohorts_work_in_pg_temp_without_permanent_writes(
    postgresql_uri: str,
) -> None:
    """PostgreSQL ``work_schema='pg_temp'`` generates and reuses Circe cohorts in one session."""
    from prognos._cohorts import ensure_generated_cohorts

    cohorts_dir = Path(__file__).parent / "fixtures" / "cohorts"
    target = pg.Cohort.from_file(cohorts_dir / "celecoxib.json", id=9001)
    outcome = pg.Cohort.from_file(cohorts_dir / "gi_bleed.json", id=9002)
    assert target.definition is not None and outcome.definition is not None

    with pg.connect(
        postgresql_uri,
        cdm_schema=PG_CDM_SCHEMA,
        cohort_schema=PG_COHORT_SCHEMA,
        work_schema="pg_temp",
        name="pg_temp_test",
    ) as cdm:
        assert cdm._adapter.table_exists("pg_temp", "prognos_cohort") is False
        ref1 = ensure_generated_cohorts(cdm, [(target.id, target.definition)])
        assert cdm._adapter.table_exists("pg_temp", "prognos_cohort") is True
        ref2 = ensure_generated_cohorts(cdm, [(outcome.id, outcome.definition)])
        assert ref1 == ref2

        problem = pg.Problem(target=target, outcome=outcome, time_at_risk=pg.TimeAtRisk(1, 365))
        got = pg.extract(problem, cdm, covariates=Covariates([Demographics()]))

    with pg.eunomia() as duck:
        expected = pg.extract(problem, duck, covariates=Covariates([Demographics()]))
    _same_data(expected, got)
