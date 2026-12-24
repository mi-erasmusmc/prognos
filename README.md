# prognos

[![CI](https://github.com/mi-erasmusmc/prognos/actions/workflows/ci.yml/badge.svg)](https://github.com/mi-erasmusmc/prognos/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-mi--erasmusmc.github.io%2Fprognos-009688)](https://mi-erasmusmc.github.io/prognos/)
[![PyPI](https://img.shields.io/pypi/v/prognos.svg)](https://pypi.org/project/prognos/)
[![Python 3.11–3.14](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://pypi.org/project/prognos/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://github.com/mi-erasmusmc/prognos/blob/main/LICENSE)

Patient-level prediction on the OMOP Common Data Model, in Python.

`prognos` develops, evaluates, validates, recalibrates, and shares clinical prediction models
against OMOP CDM databases (DuckDB, PostgreSQL, SQL Server, and Databricks). Every result carries
the full specification that produced it, and every export is aggregate-only with small-cell
suppression.

```
Problem + CdmDatabase
   └─► extract ──► split ──► diagnose ──► fit ──► predict ──► evaluate
                                                                  │
                        pg.develop(problem, cdm)                  ▼
                                                   report / save / export
                                                                  │
                                                                  ▼
                                                   validate / recalibrate
```

## Quick example

```python
import prognos as pg

pg.configure(log_level="INFO", progress=True)  # optional progress bars and stage logs

cdm = pg.eunomia()  # downloads the synthetic Eunomia OMOP CDM on first use
problem = pg.Problem(
    target=pg.Cohort(1, name="Celecoxib new users"),
    outcome=pg.Cohort(3, name="Gastrointestinal bleeding"),
    time_at_risk=pg.TimeAtRisk(1, 365),
)
result = pg.develop(
    problem, cdm
)  # fits 3-fold CV lasso logistic regression (on Windows: estimator=pg.LightGBM())
print(result.evaluation["test"])
```

Result tables (`evaluation.metrics`, `attrition.to_arrow()`, `StudyResult.table()`, and
`Predictions`) are backed by Apache Arrow (`pyarrow.Table`), so converting to pandas or Polars takes
one line:

```python
import polars as pl
import pyarrow as pa

metrics_pd = result.evaluation["test"].metrics.to_pandas()
metrics_pl = pl.from_arrow(result.evaluation["test"].metrics)
preds_arrow = pa.table(result.predictions["test"])
```

## Installation

`prognos` requires **Python 3.11+** (core dependencies: `numpy`, `scipy`, `pyarrow`, `duckdb`).

Always quote extras in double quotes so commands work in `bash`, `zsh`, PowerShell, and Windows
`cmd.exe`:

```bash
# Linux / macOS: install ohdsi-cyclops from GitHub first (requires CMake, C++17, and `brew install libomp` on macOS)
pip install "ohdsi-cyclops @ git+https://github.com/OHDSI/Cyclops.git@develop#subdirectory=python"
pip install "prognos[plots]"

# Windows (Cyclops does not yet publish Windows wheels — use LightGBM or XGBoost):
pip install "prognos[lightgbm,plots]"
```

> **Note on `prognos[cyclops]`:** `ohdsi-cyclops` is not published on PyPI yet, so
> `pip install "prognos[cyclops]"` will fail with `No matching distribution found` rather than
> installing an outdated wheel. Install `ohdsi-cyclops` directly from `OHDSI/Cyclops@develop` as
> shown above (or skip it and use `LightGBM`, `XGBoost`, PyTorch, or `SklearnClassifier`).

| Extra | Purpose | Notes |
|---|---|---|
| *(core)* | DuckDB, Eunomia, data model, evaluation, reports, exports, R PLP & MEDS bridges | `pip install prognos` |
| `cyclops` | `LogisticRegression` (lasso/ridge) & `CoxRegression` | Linux/macOS — install `ohdsi-cyclops` from `OHDSI/Cyclops@develop` until PyPI wheels publish |
| `xgboost` | `XGBoost` & `SurvivalXGBoost` gradient-boosted trees | Cross-platform (Linux, macOS, Windows) |
| `lightgbm` | `LightGBM` & `SurvivalLightGBM` gradient-boosted trees | Cross-platform (Linux, macOS, Windows) |
| `torch` | `MLP`, `ResNet`, `Transformer` neural networks | CPU and CUDA GPU |
| `sklearn` | `SklearnClassifier` adapter for local scikit-learn classifiers | Local use only (not serialized across sites) |
| `plots` | Standard plots and figures embedded in HTML reports (`matplotlib`) | ROC, PR, calibration, decision curve, subgroups, forest |
| `cohorts` | Generate cohorts from ATLAS Circe JSON (`Cohort.from_file`) | Requires a writable `work_schema` |
| `postgresql` | PostgreSQL via ADBC | High-throughput Arrow streaming |
| `databricks` | Databricks SQL warehouses (`databricks-sql-connector`) | Supports OAuth and Unity Catalog volume staging |
| `adbc` | Generic ADBC driver manager (SQL Server via `dbc`, etc.) | See [Databases & cohorts](https://mi-erasmusmc.github.io/prognos/guides/databases/) |

### Try from a repository clone

Requires **Rust >= 1.85** and [uv](https://docs.astral.sh/uv/) (plus CMake, C++17, and
`brew install libomp` on macOS if including `--extra cyclops`):

```bash
cd prognos
uv sync --extra cyclops --extra plots          # Linux / macOS
# On Windows (no cyclops wheel yet):
# uv sync --extra lightgbm --extra xgboost --extra plots
```

Run the end-to-end Eunomia example from any working folder (takes ~15 seconds on Linux/macOS; on
Windows, edit line 18 of `examples/first_model.py` to pass `estimator=pg.LightGBM()`):

```bash
mkdir prognos-trial
cd prognos-trial
uv run --project /path/to/prognos python /path/to/prognos/examples/first_model.py
```

It prints design diagnostics, test-set performance, attrition, and selected covariates, and writes
`report.html`, `validation.html`, `calibration.png`, a saved model folder (`gi_bleed_model/`), and a
small-cell-suppressed export (`export/`).

## Coming from R `PatientLevelPrediction`

| R `PatientLevelPrediction` | `prognos` |
|---|---|
| `createStudyPopulationSettings(...)` | `pg.Problem(target=..., outcome=..., time_at_risk=...)` |
| `FeatureExtraction::createCovariateSettings(...)` | `pg.Covariates.plp()` (classic PLP), `pg.Covariates.default()` (rich multi-window), or `pg.Covariates([...])` |
| `setLassoLogisticRegression(...)` | `pg.LogisticRegression(penalty="lasso")` (or `interactions=True` for screened pairwise interactions) |
| `setGradientBoostingMachine(...)` | `pg.XGBoost(...)` |
| `setLightGBM(...)` | `pg.LightGBM(...)` |
| `setCoxModel(...)` | `pg.CoxRegression(...)` (or `interactions=True` for survival-native screened interactions) |
| `createDefaultSplitSetting(...)` | `pg.Split(test_fraction=0.25, folds=3)` *(always person-grouped & outcome-stratified)* |
| `runPlp(...)` | `pg.develop(problem, cdm, ...)` |
| `externalValidateDbPlp(...)` | `pg.validate(model, cdm, ...)` |
| `recalibratePlp(...)` | `pg.recalibrate(validation, method="slope")` |
| `createModelDesign(...)` / `runMultiplePlp(...)` | `pg.Study.grid(...)` / `pg.run(study, cdm)` |
| `viewPlp(...)` | `result.report("report.html")` or `plp.export_results(...)` |

See the [R PatientLevelPrediction bridge guide](https://mi-erasmusmc.github.io/prognos/guides/plp-bridge/) for exporting results to
the OHDSI Prediction Viewer and exchanging models, data, partitions, and analysis designs between R
and Python, and the [MEDS bridge guide](https://mi-erasmusmc.github.io/prognos/guides/meds-bridge/) for exporting OMOP data, labels, and
paired splits to `MEDS-Tab` / `MEDS-DEV` and importing MEDS predictions back for evaluation.

## Capabilities at a glance

| Area | Highlights |
|---|---|
| **Databases & cohorts** | DuckDB, PostgreSQL, SQL Server, and Databricks; OMOP SQL optimization; pre-built cohorts and ATLAS Circe JSON (`Cohort.from_file`). |
| **Models & published scores** | `LogisticRegression`, `CoxRegression`, `XGBoost`, `LightGBM`, `SurvivalXGBoost`, `SurvivalLightGBM`, `MLP`, `ResNet`, `Transformer`, `SklearnClassifier`, `Model.from_coefficients`, and `prognos.extend`. |
| **Evaluation & TRIPOD+AI reports** | Binary (including `log_loss`) and survival metrics, person-clustered bootstrap or fast analytical CIs (`ci="analytical"`), Riley/PROBAST design diagnostics, `matplotlib` plots, and self-contained HTML reports (including standalone `Evaluation.report`). |
| **External validation & privacy** | `validate`, cross-fitted `recalibrate` (for `ValidationResult` or bare `Predictions`), zero-pickle shareable models, and small-cell suppression on every export. |
| **Large-scale studies & HPC** | `count_population` screening, `Study.grid(..., seeds=..., validations=...)`, `Study.nested_cv`, `Study.learning_curve`, `pg.prepare` fold sharing, lock-free Parquet `StudyLedger`, parallel `workers=`, two-phase HPC CLI (`--extract-only` / `--cache-only --shard K/N`), and `prognos export`. |
| **Sparse matrices, R PLP & MEDS interop** | Direct SciPy CSR input (`PredictionData.from_csr`, `pg.predict(model, X_csr)`), bidirectional R `PatientLevelPrediction` support (`prognos.bridge.plp`), and full MEDS dataset/label/split/prediction interoperability (`prognos.bridge.meds`). |

## Documentation

- [Overview](https://mi-erasmusmc.github.io/prognos/) & [Quickstart](https://mi-erasmusmc.github.io/prognos/quickstart/) — zero-setup first model on Eunomia
- Tutorials — [Your first model](https://mi-erasmusmc.github.io/prognos/tutorials/01-first-model/),
  [External validation](https://mi-erasmusmc.github.io/prognos/tutorials/02-external-validation/),
  [Survival models](https://mi-erasmusmc.github.io/prognos/tutorials/03-survival/)
- Guides — [Databases & cohorts](https://mi-erasmusmc.github.io/prognos/guides/databases/),
  [Models & published scores](https://mi-erasmusmc.github.io/prognos/guides/models/),
  [Plots & reports](https://mi-erasmusmc.github.io/prognos/guides/plots-and-report/),
  [Studies & large-scale benchmarks](https://mi-erasmusmc.github.io/prognos/guides/studies/),
  [Classic OHDSI PLP studies](https://mi-erasmusmc.github.io/prognos/guides/classic-studies/),
  [Extending prognos](https://mi-erasmusmc.github.io/prognos/guides/extending/),
  [R PLP bridge](https://mi-erasmusmc.github.io/prognos/guides/plp-bridge/),
  [MEDS bridge](https://mi-erasmusmc.github.io/prognos/guides/meds-bridge/)
- [Concepts](https://mi-erasmusmc.github.io/prognos/concepts/follow-up-and-leakage/) — follow-up rules, splitting by person,
  leakage prevention, and small-cell privacy
- [CLI & site configuration](https://mi-erasmusmc.github.io/prognos/reference/cli/) — `prognos check`, `run`, `export`, `collect`,
  `site.toml`, and environment variables
- Serve the full documentation site locally with `uv run --group docs mkdocs serve`

## Development

Building from source requires **Rust >= 1.85** for the native Parquet streaming extension. See
[CONTRIBUTING.md](https://github.com/mi-erasmusmc/prognos/blob/main/CONTRIBUTING.md) for the full
contributor workflow.

```bash
uv sync                              # core + dev tools
uv sync --extra cyclops              # add Cyclops regression backend (Linux/macOS, CMake + C++17)
uv run pytest                        # fast test suite
uv run pytest --runslow              # full suite including end-to-end Eunomia journeys
uv run ty check --error-on-warning
uv run ruff check && uv run ruff format --check
uv run lint-imports
```

## License

Apache-2.0. See [LICENSE](https://github.com/mi-erasmusmc/prognos/blob/main/LICENSE).
