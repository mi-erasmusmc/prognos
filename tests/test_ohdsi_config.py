"""Unit tests for OHDSI CDM5_* discovery, URI parsing, secret redaction, and cohort helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import prognos as pg
from prognos.covariates import CohortPresence, Covariates, Demographics, Window

from ._ohdsi_servers import (
    discover_databricks,
    discover_ohdsi_server,
    discover_postgresql,
    discover_sqlserver,
    drop_test_cohorts,
    make_cohort_table_name,
    missing_env_message,
    parse_databricks_jdbc,
    parse_sqlserver_server,
    populate_test_cohorts,
)


def test_discover_postgresql_formats_and_cdm_schema_fallback() -> None:
    assert discover_postgresql({}) is None
    assert "CDM5_POSTGRESQL_SERVER" in missing_env_message("postgresql")

    cfg = discover_postgresql(
        {
            "CDM5_POSTGRESQL_SERVER": "pg.ohdsi.org/synpuf",
            "CDM5_POSTGRESQL_USER": "alice",
            "CDM5_POSTGRESQL_PASSWORD": "p%40ss%2Fword%251",
            "CDM5_POSTGRESQL_CDM54_SCHEMA": "cdm_synpuf",
            "CDM5_POSTGRESQL_OHDSI_SCHEMA": "results",
        }
    )
    assert cfg is not None
    assert cfg.platform == "postgresql"
    assert cfg.host == "pg.ohdsi.org"
    assert cfg.port == 5432
    assert cfg.database == "synpuf"
    assert cfg.password == "p@ss/word%1"
    assert cfg.uri == "postgresql://alice:p%40ss%2Fword%251@pg.ohdsi.org:5432/synpuf"
    assert cfg.cdm_schema == "cdm_synpuf"
    assert cfg.ohdsi_schema == "results"

    # Supports host:port/db and CDM_SCHEMA fallback as well as explicit port env var.
    cfg_port = discover_postgresql(
        {
            "CDM5_POSTGRESQL_SERVER": "127.0.0.1:55432/postgres",
            "CDM5_POSTGRESQL_USER": "postgres",
            "CDM5_POSTGRESQL_PASSWORD": "secret",
            "CDM5_POSTGRESQL_CDM_SCHEMA": "cdm",
            "CDM5_POSTGRESQL_OHDSI_SCHEMA": "ohdsi",
        }
    )
    assert cfg_port is not None
    assert cfg_port.port == 55432
    assert cfg_port.cdm_schema == "cdm"

    cfg_env_port = discover_postgresql(
        {
            "CDM5_POSTGRESQL_SERVER": "pg.ohdsi.org/db",
            "CDM5_POSTGRESQL_PORT": "5433",
            "CDM5_POSTGRESQL_USER": "u",
            "CDM5_POSTGRESQL_PASSWORD": "p",
            "CDM5_POSTGRESQL_CDM_SCHEMA": "cdm",
            "CDM5_POSTGRESQL_OHDSI_SCHEMA": "ohdsi",
        }
    )
    assert cfg_env_port is not None
    assert cfg_env_port.port == 5433


def test_parse_sqlserver_and_discover_sqlserver() -> None:
    assert discover_sqlserver({}) is None
    assert "CDM5_SQL_SERVER_SERVER" in missing_env_message("sqlserver")

    assert parse_sqlserver_server("mssql.ohdsi.org") == ("mssql.ohdsi.org", 1433, None)
    assert parse_sqlserver_server("mssql.ohdsi.org:1435") == ("mssql.ohdsi.org", 1435, None)
    assert parse_sqlserver_server("mssql.ohdsi.org,1435") == ("mssql.ohdsi.org", 1435, None)
    assert parse_sqlserver_server("mssql.ohdsi.org;databaseName=cdm_db;encrypt=true") == (
        "mssql.ohdsi.org",
        1433,
        "cdm_db",
    )
    assert parse_sqlserver_server("mssql.ohdsi.org/cdm_db") == ("mssql.ohdsi.org", 1433, "cdm_db")

    cfg = discover_sqlserver(
        {
            "CDM5_SQL_SERVER_SERVER": "mssql.ohdsi.org,1435;databaseName=synthea",
            "CDM5_SQL_SERVER_USER": "ohdsi",
            "CDM5_SQL_SERVER_PASSWORD": "Top%21Secret%401",
            "CDM5_SQL_SERVER_CDM54_SCHEMA": "synthea.dbo",
            "CDM5_SQL_SERVER_OHDSI_SCHEMA": "results.dbo",
            "CDM5_SQL_SERVER_ODBC_DRIVER": "ODBC Driver 18 for SQL Server",
        }
    )
    assert cfg is not None
    assert cfg.platform == "sqlserver"
    assert cfg.host == "mssql.ohdsi.org"
    assert cfg.port == 1435
    assert cfg.database == "synthea"
    assert cfg.password == "Top!Secret@1"
    assert cfg.uri == "sqlserver://ohdsi:Top%21Secret%401@mssql.ohdsi.org:1435/synthea"
    assert cfg.cdm_schema == "synthea.dbo"
    assert cfg.ohdsi_schema == "results.dbo"
    assert cfg.odbc_driver == "ODBC Driver 18 for SQL Server"


def test_parse_databricks_jdbc_and_discover_databricks() -> None:
    assert discover_databricks({}) is None
    assert "CDM5_SPARK_CONNECTION_STRING" in missing_env_message("databricks")

    jdbc = (
        "jdbc:databricks://adb-123.azuredatabricks.net:443/default;"
        "transportMode=http;ssl=1;AuthMech=3;httpPath=/sql/1.0/warehouses/abc;ConnCatalog=main"
    )
    uri = parse_databricks_jdbc(jdbc, user="token", password="dapi%2Fsecret%2B1")
    assert uri == (
        "databricks://token:dapi%2Fsecret%2B1@adb-123.azuredatabricks.net"
        "?http_path=/sql/1.0/warehouses/abc&catalog=main"
    )

    spark_jdbc = (
        "jdbc:spark://dbc-999.cloud.databricks.com:443/default;"
        "transportMode=http;httpPath=/sql/1.0/warehouses/xyz;PWD=inline%40tok"
    )
    assert (
        parse_databricks_jdbc(spark_jdbc, user="u")
        == "databricks://u:inline%40tok@dbc-999.cloud.databricks.com?http_path=/sql/1.0/warehouses/xyz"
    )

    direct = "databricks://dbc.example.com?http_path=/sql/1.0/warehouses/w1"
    assert (
        parse_databricks_jdbc(direct, user="token", password="t1")
        == "databricks://token:t1@dbc.example.com?http_path=/sql/1.0/warehouses/w1"
    )

    with pytest.raises(ValueError, match="httpPath"):
        parse_databricks_jdbc("jdbc:databricks://adb.example.com:443/default;ssl=1")

    cfg = discover_databricks(
        {
            "CDM5_SPARK_CONNECTION_STRING": jdbc,
            "CDM5_SPARK_USER": "token",
            "CDM5_SPARK_PASSWORD": "dapi%2Fsecret%2B1",
            "CDM5_SPARK_CDM_SCHEMA": "main.cdm",
            "CDM5_SPARK_OHDSI_SCHEMA": "main.results",
        }
    )
    assert cfg is not None
    assert cfg.platform == "databricks"
    assert cfg.host == "adb-123.azuredatabricks.net"
    assert cfg.password == "dapi/secret+1"
    assert discover_ohdsi_server("databricks", {}) is None


def test_ohdsi_server_config_repr_hides_secrets() -> None:
    secret_enc = "S3cret%2BPass%409"
    secret_plain = "S3cret+Pass@9"
    configs = [
        discover_postgresql(
            {
                "CDM5_POSTGRESQL_SERVER": "pg.example.org/db",
                "CDM5_POSTGRESQL_USER": "alice",
                "CDM5_POSTGRESQL_PASSWORD": secret_enc,
                "CDM5_POSTGRESQL_CDM54_SCHEMA": "cdm",
                "CDM5_POSTGRESQL_OHDSI_SCHEMA": "results",
            }
        ),
        discover_sqlserver(
            {
                "CDM5_SQL_SERVER_SERVER": "ms.example.org",
                "CDM5_SQL_SERVER_USER": "alice",
                "CDM5_SQL_SERVER_PASSWORD": secret_enc,
                "CDM5_SQL_SERVER_CDM54_SCHEMA": "cdm.dbo",
                "CDM5_SQL_SERVER_OHDSI_SCHEMA": "results.dbo",
            }
        ),
        discover_databricks(
            {
                "CDM5_SPARK_CONNECTION_STRING": (
                    "jdbc:databricks://dbx.example.com:443/default;httpPath=/sql/1.0/warehouses/x"
                ),
                "CDM5_SPARK_USER": "token",
                "CDM5_SPARK_PASSWORD": secret_enc,
                "CDM5_SPARK_CDM_SCHEMA": "cdm",
                "CDM5_SPARK_OHDSI_SCHEMA": "results",
            }
        ),
    ]
    for cfg in configs:
        assert cfg is not None
        text = repr(cfg)
        assert secret_plain not in text
        assert secret_enc not in text


def test_dynamic_cohort_round_trip_on_eunomia(tmp_path: Path, no_bootstrap: None) -> None:
    cohort_table = make_cohort_table_name()
    with pg.eunomia() as cdm:
        cdm._cohort_table = cohort_table
        n_target, n_outcome, n_cov = populate_test_cohorts(cdm, max_persons=300)
        assert n_target >= 200
        assert n_outcome >= 50
        assert n_cov >= 50
        assert cdm._adapter.table_exists(cdm.cohort_schema, cohort_table)

        problem = pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(2),
            time_at_risk=pg.TimeAtRisk(1, 180),
            min_prior_observation=90,
        )
        cov = Covariates(
            analyses=[
                Demographics(),
                CohortPresence(cohorts=[pg.Cohort(3)], window=Window(-365, 0)),
            ]
        )
        data = pg.extract(problem, cdm, covariates=cov, cache=tmp_path / "extract")
        assert data.population.num_rows >= 200
        assert sum(1 for o in data.population.column("outcome").to_pylist() if o) >= 50
        analyses = set(data.covariate_data.reference.column("analysis").to_pylist())
        assert any(a.startswith("CohortPresence") for a in analyses)

        if importlib.util.find_spec("cyclops") is not None:
            dev = pg.develop(problem, cdm, covariates=cov, cache=tmp_path / "dev")
            val = pg.validate(dev.model, cdm, problem=problem)
            auroc = val.evaluation.metric("auroc").value
            assert auroc is not None and auroc >= 0.0

        drop_test_cohorts(cdm)
        assert not cdm._adapter.table_exists(cdm.cohort_schema, cohort_table)
