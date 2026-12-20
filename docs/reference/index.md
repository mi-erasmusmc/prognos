# Reference

Complete API and command-line reference for `prognos`.

| Page | Contents |
|---|---|
| **[CLI & site configuration](cli.md)** | `prognos check`, `run`, `export`, and `collect`; `site.toml` schema; exit codes; `PROGNOS_*` environment variables. |
| **[`prognos`](prognos.md)** | Pipeline functions, problem and study specifications, database connections, result objects, and exceptions. |
| **[`prognos.covariates`](covariates.md)** | Covariate builders (`Demographics`, `Concepts`, `ConceptCounts`, `MeasurementValues`, `RiskScore`, `CohortPresence`, `Events`, and more) and `Window`. |
| **[`prognos.models`](models.md)** | Built-in estimators (`LogisticRegression`, `CoxRegression`, `LightGBM`, `XGBoost`, `MLP`, `ResNet`, `Transformer`, `SklearnClassifier`). |
| **[`prognos.preprocessing`](preprocessing.md)** | Fold-safe preprocessing steps (`RemoveRareCovariates`, `RemoveRedundantCovariates`, `PresenceIndicators`, `LogTransform`, `Normalize`, `QuantileSplines`, `ScreenedInteractions`, `Impute`) and presets (`linear`, `linear_max`, `plp`). |
| **[`prognos.extend`](extend.md)** | Base classes and contracts for custom estimators, covariate analyses, preprocessing steps, metrics, and `fit_prepared` / `LinearWeights`. |
| **[`prognos.types`](types.md)** | Large-scale runtime and ledger types (`PreparedSplit`, `PreparedTestSet`, `StudyLedger`, `Execution`, `LedgerStorage`), structured rows, and type aliases. |
| **[`prognos.bridge.plp`](bridge-plp.md)** | Functions for exchanging models and results with R `PatientLevelPrediction`. |
| **[`prognos.bridge.meds`](bridge-meds.md)** | Functions for exporting MEDS labels/splits and importing MEDS predictions. |
