# Validating a model at your site

This tutorial is for a site analyst who has received a saved model folder from another site and wants
to validate it on their own OMOP CDM database, recalibrate it locally if needed, export
small-cell-suppressed results, and score new patients prospectively.

Install `pip install "prognos[postgresql]"` for PostgreSQL (or see
[Databases & cohorts](../guides/databases.md) for DuckDB, SQL Server, and Databricks). Validating
linear, Cox, or published-coefficient models needs **no estimator extra** (`cyclops` is only needed
to fit them, not to apply them); tree and neural models require their matching `xgboost`,
`lightgbm`, or `torch` extra.
Cohorts can be pre-existing (`pg.Cohort(id)`) or ATLAS Circe JSON files (`pg.Cohort.from_file(...)`).

## Setup on example data

If you do not have a model folder yet, create one on Eunomia first (requires `ohdsi-cyclops` on
Linux/macOS, or pass `estimator=pg.LightGBM()` on Windows):

```python
import prognos as pg

with pg.eunomia() as development_site:
    problem = pg.Problem(
        target=pg.Cohort(1),  # celecoxib new users
        outcome=pg.Cohort(3),  # gastrointestinal bleeding
        time_at_risk=pg.TimeAtRisk(1, 365),
    )
    result = pg.develop(problem, development_site)
    result.model.save("gi_bleed_model", min_cell_count=5)
```

To follow the rest of this page on Eunomia, substitute `cdm = pg.eunomia()` for `pg.connect(...)` and
cohorts `1`, `3`, and `2` for `101`, `202`, and `303`.

## Load and inspect the model

A model folder holds pure data files (`JSON` and `Parquet` — never pickle, never executable code, and
no patient-level data). It carries the full specification, fitted preprocessing, coefficients, and
suppressed development summaries so `prognos` replays the exact recipe at your site:

```python
import prognos as pg

model = pg.Model.load("gi_bleed_model")
print(model)  # model family, development site, size, and active covariate count

model.problem  # target, outcome, time-at-risk, and population rules
model.problem.time_at_risk
model.covariates  # covariate analyses and lookback windows
model.preprocessing  # ordered preprocessing steps (fitted values live in the folder)
model.estimator  # estimator family and selected hyperparameters
model.outcome_type  # "binary"
model.importance  # non-zero predictors and their coefficients
model.development.source  # development database metadata
model.development.covariate_summary  # development covariate prevalence (small counts suppressed)
```

## Connect and validate

Connect to your OMOP CDM and pass your site's target and outcome cohort IDs. Time-at-risk, population
rules, covariate windows, and preprocessing are replayed verbatim from the model:

<!-- continues -->
```python
cdm = pg.connect(
    "postgresql://dbserver/ehr",
    cdm_schema="cdm",
    cohort_schema="results",
    name="site_a",
)
validation = pg.validate(model, cdm, target=pg.Cohort(101), outcome=pg.Cohort(202))
```

`pg.validate` extracts every eligible entry in your target cohort (never sampling), predicts risks,
evaluates performance with person-level bootstrap CIs, runs design diagnostics, and compares covariate
prevalence against development. If you omit `target` or `outcome`, the model's cohort IDs are used.

### Optional: site-specific eligibility rules or covariate cohorts

- **Different eligibility rules:** pass `problem=` (mutually exclusive with `target=`/`outcome=`). Its
  `time_at_risk` must match the model's; `prognos` warns and logs any differing eligibility rules in
  the HTML report.
- **Cohort-based covariates:** if `model.covariates` includes `CohortPresence` items (such as a
  published clinical score), map the model's cohort IDs to your local IDs with `cohorts=`:

<!-- continues -->
```python
site_problem = pg.Problem(
    target=pg.Cohort(101),
    outcome=pg.Cohort(202),
    time_at_risk=model.problem.time_at_risk,
    min_prior_observation=0,
)
validation = pg.validate(model, cdm, problem=site_problem)
```

<!-- continues -->
```python
items_here = {1101: pg.Cohort(41), 1102: pg.Cohort(42)}  # model's id: your local cohort
validation = pg.validate(
    model, cdm, target=pg.Cohort(101), outcome=pg.Cohort(202), cohorts=items_here
)
```

## Check external status, attrition, and covariate coverage

<!-- continues -->
```python
validation.same_source_as_development
print(validation.attrition)
print(model.development.attrition)
print(validation)  # metrics + coverage counts (suppressed below 5 for safe email pasting)
for row in validation.coverage.to_pylist():
    if row["status"] != "present":
        print(
            row["status"],
            row["name"],
            row["importance"],
            row["development_mean"],
            row["validation_mean"],
        )
```

- **External vs. internal (`same_source_as_development`)**: `True` when your database's
  `cdm_source_name` matches development (ignoring case/whitespace) or when validating a model already
  recalibrated on your database. `pg.collect` excludes non-external validations from cross-site
  summaries by default.
- **Attrition**: compare row by row against `model.development.attrition` to spot differences in
  observation length or prior outcome rates.
- **Covariate coverage (`validation.coverage`)**: an Arrow table listing every predictor used by the
  model, its coefficient (`importance`), `development_mean`, `validation_mean`, and `status`:
  - `"absent"` — never recorded in your database (binary features become 0; missing numeric labs are
    filled with the development imputation value).
  - `"shifted"` — standardized mean difference (SMD) > `0.1` versus development.
  - `"present"` — recorded without major shift.

  Inspect `"absent"` predictors with large `importance` first: they usually point to local vocabulary
  mapping differences rather than clinical differences.

## Check performance and diagnostics

<!-- continues -->
```python
evaluation = validation.evaluation
print(evaluation.label, evaluation.n, evaluation.n_outcomes)  # "validation", entries, outcomes
evaluation.metric("auroc")
evaluation.metric("observed_expected_ratio")
evaluation.metric("calibration_in_the_large")
evaluation.metric("calibration_slope")

print(validation.diagnostics)
for check in validation.diagnostics.checks:
    if check.status != "pass":
        print(check.id, check.status, check.message)
```

Discrimination (`auroc`) often transports better across sites than calibration. An O:E ratio above `1`
indicates the model predicts too low for your site (for example, higher baseline incidence); a slope
below `1` indicates overly extreme risks. In `validation.diagnostics`, `sample_size.validation_outcomes`
fails below 100 outcomes and warns below 200 (Collins et al. 2016).

## Recalibrate to your site

**Recalibration** updates the risk level (and optionally spread) to match your site without refitting
the underlying covariate weights:

<!-- continues -->
```python
recalibration = pg.recalibrate(validation, method="slope")
print(recalibration)
recalibration.parameters  # {"intercept": ..., "slope": ...}
recalibration.evaluation.metric("calibration_slope")
recalibration.evaluation.metric("observed_expected_ratio")
recalibration.model.save("gi_bleed_model_site_a")
```

- `method="intercept"` adjusts the overall risk level with slope fixed at `1` (recommended when you
  have fewer than 100 outcomes; `recalibrate` warns if `"slope"` is used with few outcomes).
- `method="slope"` *(default)* fits both intercept and slope on the logit scale (or on the
  complementary log-log scale anchored at `horizon=` for `CoxRegression` models).
- `recalibration.model` wraps the original model plus `recalibration.json`; with a positive slope its
  ranking (AUROC) on new patients is identical to the original model.

??? info "How cross-fitted recalibration performance is estimated"
    Fitting and evaluating recalibration on the same patients makes calibration look artificially
    perfect. `pg.recalibrate` splits patients into 5 outcome-stratified person-grouped folds, fits the
    recalibration on 4 folds, and scores the held-out fold (`recalibration.evaluation`, labeled
    `"recalibrated"`). Confidence intervals resample people from those cross-fitted predictions so
    intervals reflect true out-of-sample uncertainty rather than collapsing toward 1.0.

## Export results and write reports

<!-- continues -->
```python
validation.export("results/gi_bleed_site_a", min_cell_count=5)
recalibration.export("results/gi_bleed_site_a_recalibrated", min_cell_count=5)
```

`export()` writes a shareable folder (or `.zip` if the path ends in `.zip`) containing only
small-cell-suppressed aggregate CSVs (`validation.csv`, `attrition.csv`, `coverage.csv`,
`diagnostic.csv`, `database.csv`, `metric.csv`, `calibration.csv`, `threshold.csv`, `subgroup.csv`),
the model, `manifest.json` with SHA-256 checksums, and `resultsDataModelSpecification.csv`. No
patient-level rows, IDs, dates, or individual risks are ever written.

- Write a standalone HTML report for local review with `validation.report("validation.html")` or
  `recalibration.report("recalibration.html")`.
- For local work across sessions, `validation.save(...)` and `pg.ValidationResult.load(...)` keep
  patient-level predictions on disk (**never share `save()` output** — only share `export()`).
- In multi-site network studies, the coordinator sends a `pg.Study` and sites run `prognos run`
  (see **[Studies & large-scale benchmarks](../guides/studies.md)**).

??? info "Small-cell suppression details on validation & recalibration exports"
    Counts from `1` to `min_cell_count - 1` (and complements that could reconstruct them) are
    suppressed across attrition, coverage, metrics, and subgroups. Whenever validation outcome counts
    must be withheld, recalibration parameters are withheld as well (`validation.csv` records
    `recalibration = "withheld"`), because the fitted intercept could otherwise back-calculate the
    outcome count. For survival models, recalibration is also withheld if counts or cross-horizon
    differences at `reference_horizon` fall below `min_cell_count`. See
    **[Follow-up, splitting & privacy](../concepts/follow-up-and-leakage.md#small-cell-suppression-and-safe-sharing)**.

## Predict for new patients

Score a prospective cohort whose outcomes are not yet known (for example, patients starting celecoxib
this month in cohort `303`):

<!-- continues -->
```python
site_model = pg.Model.load("gi_bleed_model_site_a")
risks = pg.predict(site_model, cdm, target=pg.Cohort(303), outcome=pg.Cohort(202))
print(risks.attrition)
risks.has_outcomes  # False
risks.to_arrow()  # row_id, person_id, index_date, outcome, days_at_risk, age, sex, race, ethnicity, risk
```

`pg.predict` replays covariate extraction, eligibility rules (reading `outcome` strictly *before* the
index date to exclude prior outcomes, if provided), preprocessing, and recalibration. Follow-up rules
that require post-index data are marked `"Not applied"` in `risks.attrition`. The resulting
`Predictions` (labeled `"new"`) are patient-level data that stay at your site and cannot be passed to
`pg.evaluate` or exported.

## Next steps

- **[Studies & large-scale benchmarks](../guides/studies.md)** — automate multi-site validation across an OHDSI network with `pg.Study` and `prognos run`.
- **[Plots & reports](../guides/plots-and-report.md)** — generate publication-ready calibration, ROC, and decision-curve figures.
