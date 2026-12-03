# Changelog

All notable changes to `prognos` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-11-30

Initial public `0.1.0` release of `prognos`: patient-level prediction on the OMOP Common Data Model
in Python.

### Added

- **Core workflow & specifications:** `Problem` (including calendar accrual bounds
  `start_date`/`end_date`), `Cohort` (pre-existing IDs or ATLAS Circe JSON via `Cohort.from_file`
  and `prognos[cohorts]`), `TimeAtRisk`, `Covariates` (full OMOP catalogue with fluent `.add()`,
  `.without()`, `.replace()`, `include_concepts`, `allow_index_day`, demographics, concepts,
  concept groups, measurement values with `min_count`, risk scores, cohort presence, and dated
  `Events`), `Split` (person-grouped and outcome-stratified by default, temporal `split_date`,
  optional `max_training_outcomes`, and nested-CV `outer_folds`/`outer_fold`),
  `Partition.nested_cv`, `Predictions.concat`, `Tuning`, `develop` (accepting `CdmDatabase` or
  `PredictionData`), `extract` (with `max_persons` and prevalence-preserving `max_outcomes`),
  `diagnose`, `split`, `fit`, `predict` (database, `PredictionData`, or direct SciPy CSR matrix),
  `evaluate` (with `index_year` subgroup), `validate`, `recalibrate` (supporting both
  `ValidationResult` -> `Recalibration` and standalone `Predictions` ->
  `PredictionRecalibration` with `.apply()`), `Study` / `Study.grid` (including multi-seed
  `seeds=` and external `validations=`) / `Study.nested_cv`, `run`, `check`, `collect`,
  `pg.configure(...)`, and the `prognos` network-study CLI.
- **Database backends & SQL optimizer:** DuckDB, PostgreSQL (`ADBC`), SQL Server, and Databricks
  (`Spark SQL` / `Delta` with OAuth and Unity Catalog Volume staging), plus generic PEP 249 / ADBC
  support, accelerated `ohdsi-circepy` SqlRender translation (30–48× faster with byte-for-byte
  dialect parity), and the pure-stdlib OMOP SQL optimization layer (toggled via
  `pg.configure(optimize_sql=...)` or `PROGNOS_SQLOPT=off`).
- **Models & extensions:**
  - Regularized `LogisticRegression` and proportional-hazards `CoxRegression` via `prognos[cyclops]`
    with direct CSR loading, adaptive unimodal log-variance search, and per-fold warm starts.
  - `XGBoost` (`prognos[xgboost]`) and `LightGBM` (`prognos[lightgbm]`, `max_depth=None` default).
  - PyTorch `MLP`, `ResNet`, and `Transformer` (`prognos[torch]`) with safetensors persistence and
    dated `Events` token streams.
  - Local `SklearnClassifier` comparison (`prognos[sklearn]`, eager `search` validation, `skops`
    serialization, export-guarded).
  - Published risk scores (`Model.from_coefficients`, supporting readable demographic/cohort
    subkeys, fixed fallback `defaults`, and Cox `baseline_hazard`) and user extensions
    (`prognos.extend` with `@register`).
- **Native Rust core & Arrow interop:** `pyo3` + `abi3-py311` native Parquet streaming, CSR
  assembly, zero-PyArrow Parquet CSR builder, zero-transpose preprocessing, radix-sort concept
  hierarchy expansion, and AVX2/AVX-512 SIMD + L2-tiled bootstrap metric kernels (`rust/`),
  RAM-aware out-of-core streaming, pre-CSR rare-feature pruning, float32 CSR construction,
  `PredictionData.from_csr`, and Arrow PyCapsule (`__arrow_c_stream__`) interop across result
  tables.
- **Evaluation, plots, reports & bridges:** Complete binary and survival metric batteries
  (Harrell's & Uno's C-index, time-dependent AUC, IPCW Brier, calibration slope/intercept/ICI),
  standard plots (`Evaluation.plot(..., ax=..., figsize=...)` and `StudyResult.plot(...)` forest
  plots via `prognos[plots]`), self-contained TRIPOD+AI HTML reports (`.report(...)` and
  `.to_html()`, including standalone `Evaluation.report()` and `PredictionRecalibration.report()`),
  local `ValidationResult.save()` / `.load()`, small-cell-suppressed exports (`min_cell_count`),
  bidirectional R `PatientLevelPrediction` interoperability (`prognos.bridge.plp`:
  `export_results`, `import_model`, `export_model`, `import_data`, `import_partition`,
  `import_analysis`, `import_analyses`), and full MEDS interoperability (`prognos.bridge.meds`:
  `extract_population`, `export_labels`, `export_splits`, `export_cv_splits`,
  `import_predictions`, and cohort-scoped / full-CDM multi-dialect `export_dataset`).
- **Large-scale studies, learning curves & HPC sharding:**
  - Read-only batched population screening (`count_population` and `export_population_summaries`).
  - Preprocessed fold & test-set sharing (`prepare`, `PreparedSplit`, `PreparedTestSet`,
    `Estimator.fit_prepared`, `FittedEstimator.linear_weights` / `LinearWeights`, zero-copy linear
    fast-predict with active imputation support, and automatic sharing of extractions, held-out test
    sets, and preprocessed folds across analyses in `run`).
  - Zero-copy covariate subsetting (`PredictionData.select_covariates`) and nested stratified
    learning curves (`Partition.subsample_train`, `Partition.learning_curve`,
    `Split(fixed_test=..., max_training_persons=..., training_ordering_seed=...)`, and factorized
    `Study.learning_curve` serialized as compact `prognos.study/1.1`).
  - Fast evaluation for large sweeps: built-in `log_loss` (also in `Tuning.metric`),
    `evaluate(..., ci="analytical", detail="metrics_only")` with $O(N)$ person-clustered
    Obuchowski–DeLong, ratio-estimator Brier/log-loss, and weighted-centered Huber–White
    calibration sandwich SEs.
  - Lock-free append-only Parquet ledger (`StudyLedger`, `LedgerStorage`, compact deduplicated
    models, zero-refit `upsert_metrics`), lazy `StudyResult` and `collect()` for `prognos.results/1.1`
    Parquet exports (with nested cross-budget small-cell suppression), `spawn`-only `workers=`, and
    two-phase HPC CLI (`prognos run --extract-only` / `--cache-only --shard K/N` / `prognos export`).
- **Documentation & CI:** End-to-end executed quickstart, tutorials, classic OHDSI PLP studies
  guide, MEDS bridge guide, and large-scale benchmark guide (`tests/test_tutorials.py`), how-to
  guides, API reference, follow-up & leakage explanation, and multi-platform release workflow.

### Known Limits

- `ohdsi-cyclops` is not published on PyPI yet (on Linux/macOS with CMake, a C++17 compiler, and
  `brew install libomp` on macOS, install via
  `pip install "ohdsi-cyclops @ git+https://github.com/OHDSI/Cyclops.git@develop#subdirectory=python"`).
  On Windows, use `XGBoost`, `LightGBM`, PyTorch (`MLP`, `ResNet`, `Transformer`), or
  `SklearnClassifier`.
- Building `prognos` from source requires Rust >= 1.85.
- Databricks SQL execution is community-verified (verified offline and on local Spark/Delta).
- Competing risks are not modelled for survival outcomes (death censors follow-up).
