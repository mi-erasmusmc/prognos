# CLI & site configuration

The `prognos` command runs saved studies at participating sites without writing Python, exports sharded Parquet ledgers, and combines site archives at the coordinating center.

## Global options

Every subcommand accepts these flags (before or after the subcommand name):

| Flag | Effect |
|---|---|
| `-V`, `--version` | Print the installed `prognos` version and exit. |
| `-v`, `--verbose` | Enable `DEBUG` logging (includes executed SQL and optimizer details). |
| `-q`, `--quiet` | Emit warnings and errors only. |
| `--no-progress` | Disable the live single-line terminal progress indicator. |

## Commands

### `prognos check`

Validate a saved study against a site's database and count target/outcome cohorts without extracting patient-level covariates.

```bash
prognos check STUDY --site SITE.toml
```

| Argument / flag | Required | Description |
|---|---|---|
| `STUDY` | Yes | Study folder written by `Study.save()`. |
| `--site SITE.toml` | Yes | Site configuration file describing the local database connection. |

Prints one line per check to stdout. Exits `0` if every check passes, `1` if any check fails.

### `prognos run`

Run a saved study on a site's database (or from a pre-extracted cache on HPC compute nodes). Finished analyses and the extraction cache stay in `--output` so rerunning the same command resumes automatically.

```bash
# Standard single-node site execution
prognos run STUDY --site SITE.toml --output DIR

# Two-phase HPC execution (extract once on DB node, fit in sharded jobs on compute nodes)
prognos run STUDY --site SITE.toml --output DIR --extract-only
prognos run STUDY --output DIR --cache-only --shard 1/8 --workers 4
```

| Argument / flag | Required | Description |
|---|---|---|
| `STUDY` | Yes | Study folder written by `Study.save()`. |
| `--site SITE.toml` | Unless `--cache-only` | Local site configuration file. |
| `--output DIR` | Yes | Directory for the extraction cache (patient-level, stays local), run results, and shareable zip. |
| `--no-resume` | No | Re-run every analysis and validation instead of reusing finished results in `DIR`. |
| `--extract-only` | No | Extract and cache cohorts/covariates from the database, then exit without fitting. Mutually exclusive with `--cache-only`. |
| `--cache-only` | No | Fit purely from pre-extracted data in `DIR/cache` without opening a database connection. Mutually exclusive with `--extract-only`. |
| `--shard K/N` | No | Run deterministic 1-indexed shard `K` of `N` into lock-free Parquet ledger shards (implies `--storage ledger`; skips zip creation). |
| `--workers W` | No | Number of `spawn` worker processes for parallel fitting (default: `1`). |
| `--threads-per-worker T` | No | Thread cap per worker process (default: `1`). |
| `--storage {directory,ledger}` | No | Result storage backend: `directory` (default) or `ledger` (lock-free Parquet shards). |
| `--models {compact,full,none}` | No | Model persistence mode under `--storage ledger` (default: `compact`). |
| `--extensions PKG [PKG ...]` | No | Trusted extension packages to import before loading `STUDY` (useful with `--cache-only` when `--site` is omitted). |

When run without `--extract-only` or `--shard`, `prognos run` writes the shareable archive `DIR/<study>_<database>.zip`.

### `prognos export`

Merge Parquet ledger shards written by `prognos run --storage ledger` or `--shard K/N` into a single small-cell-suppressed shareable zip archive.

```bash
prognos export DIR --output ARCHIVE.zip [--min-cell-count N] [--include-models]
```

| Argument / flag | Required | Description |
|---|---|---|
| `DIR` | Yes | Output directory containing a `prognos` Parquet ledger (`study_meta.json` and/or `ledger/`). |
| `--output ARCHIVE.zip` | Yes | Destination zip archive path. |
| `--min-cell-count N` | No | Stricter minimum cell count (must be `>=` the ledger's minimum). |
| `--include-models` | No | Include small-cell-suppressed shareable models in the archive. Refuses local-only `SklearnClassifier` models. |

### `prognos collect`

Combine shareable zip archives returned by participating sites into a single CSV summary table (`DIR/table.csv`).

```bash
prognos collect ZIP [ZIP ...] --output DIR
```

| Argument / flag | Required | Description |
|---|---|---|
| `ZIP ...` | Yes | One or more zip archives written by `prognos run` or `prognos export`. |
| `--output DIR` | Yes | Output folder for `table.csv` (created if it does not exist). |

## Site file (`site.toml`)

A site file describes a local database connection and stays at the site — **never share `site.toml`**. Only the `name` field is written into exported results. Unknown keys are rejected with exit code `2`.

```toml
connection = "postgresql://analyst@dbserver:5432/ehr"
password_env = "EHR_PASSWORD"
cdm_schema = "cdm"
cohort_schema = "results"
cohort_table = "cohort"
work_schema = "scratch"
name = "site_a"
threads = 8
min_cell_count = 10
extensions = ["mylab_ext"]

[cohorts]
"1001" = 12
"1002" = 34
```

| Key | Type | Default | Description |
|---|---|---|---|
| `connection` | `str` | *Required* | DuckDB file path (relative paths resolve from the `site.toml` directory) or database connection URL (`postgresql://...`, `sqlserver://...`, `databricks://...`). |
| `name` | `str` | *Required* | Database label written into result tables and zip file names. The only field from `site.toml` that leaves the site. |
| `dialect` | `str` | Auto-detected | Optional SQL dialect override: `"duckdb"`, `"postgresql"`, `"sqlserver"`, or `"databricks"`. |
| `password_env` | `str` | `None` | Environment variable holding the database password (appended to URL connections so secrets stay out of `site.toml`). |
| `cdm_schema` | `str` | `"main"` | Schema containing the OMOP CDM clinical and vocabulary tables. |
| `cohort_schema` | `str` | `work_schema`, else `cdm_schema` | Schema containing the local cohort table. |
| `cohort_table` | `str` | `"cohort"` | Table name inside `cohort_schema` holding pre-built cohorts. |
| `work_schema` | `str` | `None` | Scratch schema for temporary tables (recommended for Circe JSON cohorts and large covariate queries). |
| `threads` | `int` | `1` | Thread count passed to fitting and preprocessing (`>= 1`). |
| `min_cell_count` | `int` | Study's minimum | Local minimum cell count (`>= 0`). May raise the study's minimum, never lower it. |
| `extensions` | `list[str]` | `[]` | Trusted Python package names to import before loading `study.json`. |
| `[cohorts]` | `dict[str, int]` | `{}` | Mapping from study cohort IDs (quoted strings in TOML) to local `cohort_definition_id` integers. |

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success (all checks passed, or all analyses and validations succeeded). |
| `1` | Runtime failure: one or more checks, analyses, validations, or database/IO operations failed. |
| `2` | Invalid CLI arguments, bad `site.toml`, invalid specification, or missing optional dependency. |
| `130` | Interrupted by `Ctrl-C` (staging directories ensure rerunning the same command resumes cleanly). |

## Environment variables

| Variable | Values | Effect |
|---|---|---|
| `PROGNOS_LOG` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`, `OFF` (or `1` / `0`) | Enables structured logging on the `"prognos"` logger at import time without affecting third-party database drivers. |
| `PROGNOS_PROGRESS` | `1`/`0`, `true`/`false`, `on`/`off` | Forces the single-line terminal progress indicator on or off, overriding automatic TTY/CI detection. |
| `PROGNOS_SQLOPT` | `off`, `0`, `false` | Disables the SQL/execution optimization layer (equivalent to `pg.configure(optimize_sql=False)`). |
| `PROGNOS_DATABRICKS_STAGING_VOLUME` | Unity Catalog Volume path | Staging volume path for large cohort/concept-set uploads on Databricks. |
| `PROGNOS_MAX_FOLD_WORKERS` | Positive integer | Upper bound on parallel cross-validation fold workers. |
| `PROGNOS_DISABLE_NATIVE` | `1` | Forces pure-Python fallbacks instead of the Rust native extension (for debugging). |
| `EUNOMIA_DATA_FOLDER` | Directory path | Overrides the default local cache folder for `pg.eunomia()` (useful for offline/HPC environments). |
| `DATABRICKS_TOKEN` | Token string | Personal access token used by `databricks://` connections when not using OAuth (`auth_type=databricks-oauth`). |
