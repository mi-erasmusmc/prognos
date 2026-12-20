# prognos

**Patient-level prediction on the OMOP Common Data Model, in Python.**

Describe a prediction problem (target cohort, outcome cohort, time-at-risk), and `prognos` extracts
covariates, checks the study design, fits and internally validates models, builds TRIPOD+AI HTML
reports, and exports small-cell-suppressed aggregates and shareable models for external validation
across OHDSI network sites.

## First model in 10 lines

```python
import prognos as pg

cdm = pg.eunomia()  # downloads synthetic Eunomia CDM on first use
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

## Installation

`prognos` requires **Python 3.11+**.

=== "Linux / macOS"

    Until `ohdsi-cyclops` publishes PyPI wheels, `pip install "prognos[cyclops]"` will not resolve
    from PyPI. Install `ohdsi-cyclops` from `OHDSI/Cyclops@develop` first (requires CMake, a
    C++17 compiler, and `brew install libomp` on macOS), then install `prognos`:

    ```bash
    pip install "ohdsi-cyclops @ git+https://github.com/OHDSI/Cyclops.git@develop#subdirectory=python"
    pip install "prognos[plots]"
    ```

=== "Windows"

    ```bash
    pip install "prognos[lightgbm,plots]"
    ```

    Cyclops does not yet publish Windows wheels, so pass `estimator=pg.LightGBM()` or
    `estimator=pg.XGBoost()` to `pg.develop(...)`.

### Optional extras

| Extra | Adds |
|---|---|
| `cyclops` | `LogisticRegression` (lasso / ridge) and `CoxRegression` |
| `xgboost` / `lightgbm` | `XGBoost` and `LightGBM` gradient-boosted trees |
| `torch` | `MLP`, `ResNet`, and `Transformer` neural networks (CPU & GPU) |
| `sklearn` | `SklearnClassifier` for local scikit-learn comparison |
| `plots` | Calibration, ROC, PR, decision-curve, subgroup, and forest plots |
| `cohorts` | Cohort generation from ATLAS Circe JSON (`Cohort.from_file`) |
| `postgresql` / `databricks` / `adbc` | Remote OMOP CDM drivers — PostgreSQL, Databricks, and SQL Server (DuckDB is built in) |

Combine extras in double quotes: `pip install "prognos[lightgbm,plots,postgresql,cohorts]"` (for
`cyclops`, install `ohdsi-cyclops` from GitHub first as shown above).

!!! tip "Coming from R `PatientLevelPrediction`?"
    `pg.Problem` replaces `createStudyPopulationSettings`, `pg.develop` replaces `runPlp`,
    `pg.validate` replaces `externalValidateDbPlp`, and `pg.Study.grid` + `pg.run` replace
    `runMultiplePlp`. See the **[R PatientLevelPrediction bridge guide](guides/plp-bridge.md)** for
    the full mapping table and OHDSI Prediction Viewer export.

## Package layout

Everyday workflows only need `import prognos as pg`. Specialized catalogs live in seven submodules:

| Module | Contents |
|---|---|
| `prognos` | Core pipeline (`extract`, `split`, `diagnose`, `fit`, `predict`, `evaluate`, `develop`, `validate`, `recalibrate`, `run`, `prepare`, `count_population`), specifications, built-in models, and `configure` |
| `prognos.covariates` | `Covariates`, `Demographics`, `Concepts`, `ConceptCounts`, `MeasurementValues`, `RiskScore`, `CohortPresence`, `Events`, `Window` |
| `prognos.models` | Built-in estimators (`LogisticRegression`, `CoxRegression`, `XGBoost`, `LightGBM`, `MLP`, `ResNet`, `Transformer`, `SklearnClassifier` — also re-exported on `prognos`) |
| `prognos.preprocessing` | `RemoveRareCovariates`, `RemoveRedundantCovariates`, `PresenceIndicators`, `LogTransform`, `Normalize`, `QuantileSplines`, `ScreenedInteractions`, `Impute`, and presets `linear()`, `linear_max()`, `plp()` |
| `prognos.extend` | Base classes and `@register` for custom estimators, covariates, steps, and metrics |
| `prognos.types` | Large-scale runtime types (`PreparedSplit`, `PreparedTestSet`, `StudyLedger`, `Execution`, `LedgerStorage`) and typing aliases |
| `prognos.bridge.plp` | Bidirectional R `PatientLevelPrediction` bridge (imported separately) |
| `prognos.bridge.meds` | MEDS dataset, task label, split, and prediction bridge (imported separately) |

## Where to go next

- **[Quickstart](quickstart.md)** — one-call development, stage-by-stage control, and ATLAS Circe JSON cohorts.
- **Tutorials** — [Your first model](tutorials/01-first-model.md), [External validation](tutorials/02-external-validation.md), and [Survival models](tutorials/03-survival.md).
- **Guides** — [Databases & cohorts](guides/databases.md), [Models & published scores](guides/models.md), [Plots & reports](guides/plots-and-report.md), [Studies & large-scale benchmarks](guides/studies.md), [Classic OHDSI PLP studies](guides/classic-studies.md), [Extending prognos](guides/extending.md), [R PatientLevelPrediction bridge](guides/plp-bridge.md), and [MEDS bridge](guides/meds-bridge.md).
- **[Concepts](concepts/follow-up-and-leakage.md)** — follow-up rules, person-level splitting, temporal leakage, and small-cell privacy.
- **[Reference](reference/index.md)** — [CLI & `site.toml`](reference/cli.md) and full Python API documentation.
