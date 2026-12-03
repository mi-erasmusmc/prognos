# Guides

Task-focused guides for running `prognos` against real OMOP CDM databases, choosing estimators, producing reports, scaling to network studies and multi-thousand-model benchmarks, extending the package, and interoperating with R `PatientLevelPrediction`.

| Guide | What it covers |
|---|---|
| **[Databases & cohorts](databases.md)** | Connecting to DuckDB, PostgreSQL, SQL Server, and Databricks; ATLAS Circe JSON cohorts; permissions, `work_schema`, and `PROGNOS_LOG` / `optimize_sql`. |
| **[Models & published scores](models.md)** | Built-in estimators, hyperparameter tuning, preprocessing pipelines, customizing covariates, sparse CSR matrices, and `Model.from_coefficients`. |
| **[Plots & reports](plots-and-report.md)** | ROC, PR, calibration, demographic, decision-curve, and survival plots; self-contained HTML reports; small-cell suppression. |
| **[Studies & large-scale benchmarks](studies.md)** | Multi-site network studies (`Study`, `prognos run`), task screening (`count_population`), learning curves, `pg.prepare`, `StudyLedger`, and HPC sharding. |
| **[Classic OHDSI PLP studies](classic-studies.md)** | Concise `prognos` recipes for six published OHDSI PLP studies: Reps 2018 (21 outcomes), Seek COVER, Reps 2020 stroke risk scores, Reps 2021 loss-to-follow-up, John 2022 dementia Cox external validation, John 2022 learning curves, plus R `modelDesign` migration. |
| **[Extending prognos](extending.md)** | Custom metrics, preprocessing steps, covariate analyses, estimators, and `fit_prepared` / `LinearWeights` benchmark hooks. |
| **[R PatientLevelPrediction bridge](plp-bridge.md)** | Reading and writing R PLP models and results, R PLP → `prognos` concept mapping, and metric reconciliation. |
| **[MEDS bridge](meds-bridge.md)** | Exporting MEDS task labels and paired patient splits (`MEDS-Tab` / `MEDS-DEV`), day-0 timestamp alignment, and importing MEDS predictions back for evaluation and recalibration. |
