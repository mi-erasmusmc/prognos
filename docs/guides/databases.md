# Databases & cohorts

`prognos` connects to DuckDB, PostgreSQL, SQL Server, and Databricks OMOP CDM databases, and reads
either pre-existing cohorts (`pg.Cohort(id)`) or OHDSI ATLAS Circe JSON definitions
(`pg.Cohort.from_file(...)`).

## Supported databases

| Platform | Extra | Connection URL / input | `work_schema` needed? |
|---|---|---|---|
| **DuckDB** | *(built in)* | `"path/to/cdm.duckdb"` or `pg.eunomia()` | Only for Circe JSON cohorts |
| **PostgreSQL** | `prognos[postgresql]` | `"postgresql://user@host:5432/db"` | Only for Circe JSON (optional for faster scratch tables) |
| **SQL Server** | `prognos[adbc]` + `mssql` driver | `"sqlserver://user@host:1433/db"` | Only for Circe JSON cohorts |
| **Databricks** | `prognos[databricks]` | `"databricks://host?http_path=...&catalog=..."` | **Always required** (no session temp tables) |

## Connecting

=== "DuckDB"

    ```python
    import prognos as pg

    cdm = pg.connect("cdm.duckdb", cdm_schema="main", cohort_schema="main", name="local_cdm")
    # Or use the bundled synthetic Eunomia database:
    eunomia = pg.eunomia()
    cdm.close()
    eunomia.close()
    ```

=== "PostgreSQL"

    Install `pip install "prognos[postgresql]"` (high-throughput Arrow streaming). Passwords can
    come from `~/.pgpass` or `PGPASSWORD` instead of the URL; `prognos` never logs passwords.

    ```python
    import prognos as pg

    cdm = pg.connect(
        "postgresql://analyst@db.example.org:5432/ohdsi",
        cdm_schema="cdm",
        cohort_schema="results",
        work_schema="results",  # optional; enables Circe cohorts & parallel-safe scratch tables
        name="site_a",
    )
    cdm.close()
    ```

    `prognos` needs read-only access to `cdm_schema`, read access to `cohort_table`, and the
    standard PostgreSQL `TEMPORARY` privilege.

=== "SQL Server"

    Install `pip install "prognos[adbc]"` plus the ADBC Foundry `mssql` driver via the
    [`dbc` CLI](https://docs.columnar.tech/dbc/) (`dbc install mssql`), or pass an already-open
    `pyodbc`, `mssql-python`, or `pymssql` connection (see below):

    ```python
    import prognos as pg

    cdm = pg.connect(
        "sqlserver://analyst@db.example.org:1433/ohdsi",
        cdm_schema="cdm.dbo",
        cohort_schema="results.dbo",
        name="site_mssql",
    )
    cdm.close()
    ```

=== "Databricks"

    Install `pip install "prognos[databricks]"`. Pass `work_schema` (required) and authenticate
    via `DATABRICKS_TOKEN` or `auth_type=databricks-oauth`. For large cohorts (`> 10,000` rows),
    optionally add `staging_volume` (or `PROGNOS_DATABRICKS_STAGING_VOLUME`) for faster Parquet
    staging:

    ```python
    import prognos as pg

    cdm = pg.connect(
        "databricks://adb-123.azuredatabricks.net"
        "?http_path=/sql/1.0/warehouses/abc&catalog=main"
        "&staging_volume=/Volumes/main/scratch/prognos_stage",
        cdm_schema="main.cdm",
        cohort_schema="main.results",
        work_schema="main.scratch",
        name="site_dbx",
    )
    cdm.close()
    ```

    !!! note "Support status"
        Databricks SQL execution is community-verified (tested offline, on local Spark/Delta, and
        via lightweight smoke queries on OHDSI Spark test servers).

### Passing an existing connection

You can wrap any already-open database connection (ADBC or standard Python DB-API / `pyodbc` /
`psycopg`) with `pg.connect(conn, dialect="postgresql", cdm_schema="cdm", cohort_schema="results")`.
Open the connection with `autocommit=True` so temporary tables and session settings work across
queries; because you opened `conn`, `cdm.close()` leaves it open.

## ATLAS Circe JSON cohorts

Install `pip install "prognos[cohorts]"` to generate cohorts straight from ATLAS JSON exports
without touching your site's existing `cohort` table:

```python
import prognos as pg
from prognos.covariates import CohortPresence, Covariates, Window

problem = pg.Problem(
    target=pg.Cohort.from_file("celecoxib.json", id=1001),
    outcome=pg.Cohort(3, name="GI bleed"),  # mix generated & pre-existing cohorts freely
    time_at_risk=pg.TimeAtRisk(1, 365),
)
covariates = Covariates(
    [
        *Covariates.default().analyses,
        CohortPresence(
            cohorts=[
                pg.Cohort(2101, name="Ischemic heart disease"),
                pg.Cohort.from_file("heart_failure.json", id=2102),
            ],
            window=Window(None, -1),
            name="history",
        ),
    ]
)
```

- **Safe isolation:** generated cohorts are written exclusively to `<work_schema>.prognos_cohort`,
  never into your site's ATLAS-managed `cohort` table. Pass `work_schema=...` to `pg.connect(...)`
  (or in [`site.toml`](../reference/cli.md#site-file-sitetoml)). `pg.eunomia()` pre-configures
  `work_schema="main"`.
- **Session caching:** unchanged definitions are generated once per `CdmDatabase` session and
  cleaned up automatically if SQL execution fails.
- **Network study overrides:** embedded definitions travel inside `study.json`. A receiving site can
  either generate them into `work_schema` or map any study cohort ID to a local cohort table ID
  via `cohorts={1001: pg.Cohort(12)}` (or `[cohorts]` in
  [`site.toml`](../reference/cli.md#site-file-sitetoml)) without installing `prognos[cohorts]`.

## Progress, logging, and SQL optimization

In interactive terminals, `prognos` displays a live single-line progress bar on `stderr` and
automatically optimizes Circe cohort and covariate SQL for each dialect. Control runtime options
globally via `pg.configure(...)` or
[environment variables](../reference/cli.md#environment-variables):

```python
import prognos as pg

pg.configure(
    log_level="INFO",  # "DEBUG" also logs executed SQL statements (or PROGNOS_LOG=INFO)
    progress=True,  # False disables terminal progress bars (or PROGNOS_PROGRESS=off)
    optimize_sql=True,  # False disables dialect SQL optimizations (or PROGNOS_SQLOPT=off)
)
```

??? info "For DBAs: PostgreSQL & Databricks SQL optimizations"
    - **PostgreSQL (`optimize_sql=True`):** Uses parallel-safe `UNLOGGED` scratch tables in
      `work_schema` with automatic `pg_temp` fallback on standbys/read-only schemas, consolidates
      `Codesets` creation, rewrites correlated `HAVING COUNT = 0` to `NOT EXISTS`, and applies
      conservative session guardrails (`jit = off`, `work_mem >= 64MB`). Numeric columns are cast
      to floating point automatically so ADBC never returns them as strings.
    - **Databricks (`optimize_sql=True`):** Compiles single-consumer Circe steps to `TEMPORARY VIEW`s,
      uses atomic `CREATE OR REPLACE TABLE`, avoids scratch DDL for concept lookups, broadcasts
      small cohorts (`<= 250,000` rows), pushes `person_id` semi-joins into clinical scans for
      Circe outcome/covariate cohorts, and supports Unity Catalog Volume Parquet staging.
