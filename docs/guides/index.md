# Guides

Task-focused guides for running `prognos` against real OMOP CDM databases, choosing estimators, producing reports, scaling to network studies and multi-thousand-model benchmarks, extending the package, and interoperating with R `PatientLevelPrediction`.

| Guide | What it covers |
|---|---|
| **[Databases & cohorts](databases.md)** | Connecting to DuckDB, PostgreSQL, SQL Server, and Databricks; ATLAS Circe JSON cohorts; permissions, `work_schema`, and `PROGNOS_LOG` / `optimize_sql`. |
| **[Models & published scores](models.md)** | Built-in estimators, hyperparameter tuning, preprocessing pipelines, customizing covariates, sparse CSR matrices, and `Model.from_coefficients`. |
| **[Plots & reports](plots-and-report.md)** | ROC, PR, calibration, demographic, decision-curve, and survival plots; self-contained HTML reports; small-cell suppression. |
| **[Studies & large-scale benchmarks](studies.md)** | Multi-site network studies (`Study`, `prognos run`), task screening (`count_population`), learning curves, `pg.prepare`, `StudyLedger`, and HPC sharding. |
| **[Extending prognos](extending.md)** | Custom metrics, preprocessing steps, covariate analyses, estimators, and `fit_prepared` / `LinearWeights` benchmark hooks. |
| **[R PatientLevelPrediction bridge](plp-bridge.md)** | Reading and writing R PLP models and results, R PLP → `prognos` concept mapping, and metric reconciliation. |
