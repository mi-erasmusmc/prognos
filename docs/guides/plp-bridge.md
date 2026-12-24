# R PatientLevelPrediction bridge

`prognos.bridge.plp` connects `prognos` with R `PatientLevelPrediction` (PLP): it exports `prognos`
results to SQLite for the OHDSI Prediction Viewer, moves compatible regression models in both
directions, reads Parquet data and split partitions exported from R, and translates R
`modelDesign` / `savePlpAnalysesJson` files into `pg.Analysis` objects.

Import the module on its own (`from prognos.bridge import plp`). It requires no optional extra
(`export_results` uses Python's built-in `sqlite3`).

## Quick concept mapping

| R `PatientLevelPrediction` | `prognos` |
|---|---|
| `createStudyPopulationSettings(...)` | `pg.Problem(target=..., outcome=..., time_at_risk=...)` |
| `FeatureExtraction::createCovariateSettings(...)` | `pg.Covariates.plp()` (classic PLP), `pg.Covariates.default()` (rich multi-window), or `pg.Covariates([...])` |
| `setLassoLogisticRegression(...)` | `pg.LogisticRegression(penalty="lasso")` |
| `setGradientBoostingMachine(...)` | `pg.XGBoost(...)` |
| `setLightGBM(...)` | `pg.LightGBM(...)` |
| `setCoxModel(...)` | `pg.CoxRegression(...)` |
| `createDefaultSplitSetting(...)` | `pg.Split(test_fraction=0.25, folds=3)` *(always person-grouped & outcome-stratified; replaces separate `"subject"` vs. `"stratified"` splitters)* |
| `runPlp(...)` | `pg.develop(problem, cdm, ...)` |
| `externalValidateDbPlp(...)` | `pg.validate(model, cdm, ...)` |
| `recalibratePlp(...)` | `pg.recalibrate(validation, method="slope")` |
| `createModelDesign(...)` / `runMultiplePlp(...)` | `pg.Study.grid(...)` / `pg.run(study, cdm)` |
| `viewPlp(...)` | `result.report("report.html")` or `plp.export_results(...)` |

## `BridgeReport`: what crossed and what was dropped

`prognos` never silently drops or approximates concepts that have no counterpart on the other side.
Every bridge function returns a `BridgeReport` (either directly or as the second element of
`(result, report)`) with two sequences of human-readable lines:

- `report.transferred`: tables, covariates, or settings carried across;
- `report.dropped`: items omitted because the target format has no equivalent.

Always check `print(report)` so nothing is lost unnoticed.

## Export results for the OHDSI viewer

`plp.export_results` writes a `DevelopmentResult`, `ValidationResult`, `StudyResult`, or sequence of
results into a new SQLite database using PLP's `plp_`-prefixed results schema:

```python
import prognos as pg
from prognos.bridge import plp

cdm = pg.eunomia()
problem = pg.Problem(
    target=pg.Cohort(1),
    outcome=pg.Cohort(3),
    time_at_risk=pg.TimeAtRisk(1, 365),
)
result = pg.develop(problem, cdm)

report = plp.export_results(result, "plp_results.sqlite", min_cell_count=5)
print(report)
```

- **Fresh file only:** `export_results` always creates a new SQLite file and refuses to overwrite or
  append to an existing one (R PLP deduplicates settings by comparing R-serialized JSON strings).
- **Suppression:** `min_cell_count` (default `5`) applies small-cell suppression before writing into
  SQLite.
- **Custom table prefix:** pass `table_prefix="plp_"` (the default) or change it to match your
  viewer schema.
- **Multiple results:** pass a `StudyResult` or `[dev_result, val_result]` to place multiple
  developments and validations into a single viewer database.
- **Recalibrations:** pass `recalibration.validation` (not a `Recalibration` object directly);
  passing a `Recalibration` raises `SpecError` with that hint.

## Import and export regression models

### Import an R PLP model folder (`plp.import_model`)

`plp.import_model` reads a folder written by R `PatientLevelPrediction::savePlpModel` (if you used
`savePlpResult`, pass its `model/` subfolder) for Cyclops logistic or Cox regression models and
`createGlmModel` scores, and validates them on any OMOP CDM:

```python
import prognos as pg
from prognos.bridge import plp

cdm = pg.eunomia()
model, model_report = plp.import_model("RCRIvalidation/inst/models/original_rcri")
print(model_report)

validation = pg.validate(model, cdm, target=pg.Cohort(10), outcome=pg.Cohort(11))
print(validation.evaluation.metric("auroc"))
```

Supported R FeatureExtraction covariate analyses on import include `Demographics`, `Concepts`,
`ConceptCounts`, `MeasurementValues`, all four `RiskScore`s (`charlson`, `chads2`, `cha2ds2_vasc`,
`dcsi`), and `CohortPresence`. Any covariate without a `prognos` equivalent is listed in
`model_report.dropped`.

### Export a `prognos` regression model (`plp.export_model`)

`plp.export_model` writes a fitted `LogisticRegression`, `CoxRegression`, linear
(`link="identity"`), logistic, or Cox `Model.from_coefficients`, or folded logistic recalibrated
model as an R PLP model folder when every covariate and preprocessing step has a FeatureExtraction /
PLP equivalent (use `Covariates.plp()` and `pg.preprocessing.plp()` for R PLP export):

```python
import prognos as pg
from prognos.bridge import plp

cdm = pg.eunomia()
problem = pg.Problem(
    target=pg.Cohort(1),
    outcome=pg.Cohort(3),
    time_at_risk=pg.TimeAtRisk(1, 365),
)
result = pg.develop(
    problem,
    cdm,
    covariates=pg.Covariates.plp(),
    preprocessing=pg.preprocessing.plp(),
)
export_report = plp.export_model(result.model, "model_for_r")
print(export_report)
```

Supported covariates on export: `Demographics`, `Concepts`, `ConceptCounts` (all domains except
`device`), `MeasurementValues(aggregate="last")`, and all four `RiskScore`s (`charlson`, `chads2`,
`cha2ds2_vasc`, `dcsi`).

## Run an R PLP parity check (`import_data` and `import_partition`)

To verify that `prognos` and R PLP agree on the exact same extracted rows and train/test/fold split:

### 1. Export from R

In R, write the `plpData` tables and split assignment to Parquet with the `arrow` package:

```r
library(arrow)
library(dplyr)

out_dir <- "exported_from_r"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

write_parquet(plpData$cohorts, file.path(out_dir, "plpdata_cohorts.parquet"))
write_parquet(plpData$outcomes, file.path(out_dir, "plpdata_outcomes.parquet"))
write_parquet(collect(plpData$covariateData$covariates), file.path(out_dir, "covariates.parquet"))
write_parquet(collect(plpData$covariateData$covariateRef), file.path(out_dir, "covariate_ref.parquet"))
write_parquet(collect(plpData$covariateData$analysisRef), file.path(out_dir, "analysis_ref.parquet"))

# Include subjectId alongside rowId and index so prognos can verify person-level splitting:
split_df <- dataSplit %>%
  left_join(plpData$cohorts %>% select(rowId, subjectId), by = "rowId")
write_parquet(split_df, file.path(out_dir, "lasso_split.parquet"))
```

### 2. Import and fit in Python

Build a `pg.Problem` with PLP's population rules (`first_entry_only=False`,
`min_prior_observation=0`, `incomplete_follow_up="drop_non_outcomes"`), load the Parquet tables
with `plp.import_data`, and load the split with `plp.import_partition` (mapping `-1` to `"test"`,
`0` to `"unused"`, and `1..k` to `"fold_0".."fold_<k-1>"`):

```python
import prognos as pg
from prognos.bridge import plp

plp_problem = pg.Problem(
    target=pg.Cohort(1),
    outcome=pg.Cohort(3),
    time_at_risk=pg.TimeAtRisk(1, 365),
    first_entry_only=False,
    min_prior_observation=0,
    incomplete_follow_up="drop_non_outcomes",
)
data, data_report = plp.import_data("exported_from_r", plp_problem)
print(data_report)

# Pass data= if the split Parquet omits subjectId (and is stored outside exported_from_r):
partition = plp.import_partition("exported_from_r/lasso_split.parquet", data=data)

r_model = pg.fit(
    pg.LogisticRegression(variance=0.1246),  # variance selected by R
    data,
    partition,
    preprocessing=[
        pg.preprocessing.RemoveRareCovariates(),
        pg.preprocessing.RemoveRedundantCovariates(),
        pg.preprocessing.Normalize(),
    ],
)
r_test = pg.predict(r_model, data, rows=partition.test)
print(pg.evaluate(r_test).metric("auroc"))
plp.export_model(r_model, "model_for_r")
```

If a split Parquet file lacks a `subjectId` column and neither `data=` nor a sibling
`plpdata_cohorts.parquet` is present, `import_partition` emits a `UserWarning` before falling back
to `rowId` as `person_id`.

!!! note "Lookback boundary (`prior_outcome_lookback`)"
    R PLP's `priorOutcomeLookback = 30` excludes day `-30` (covering days `-29` to `-1`), whereas
    `prognos`'s `prior_outcome_lookback=30` is inclusive (covering days `-30` to `-1`). Set
    `prior_outcome_lookback=29` in `prognos` to match R PLP's `30`.

## Import R `modelDesign` JSON (`import_analysis` and `import_analyses`)

In R, export one or more model designs with `PatientLevelPrediction::savePlpAnalysesJson`:

```r
PatientLevelPrediction::savePlpAnalysesJson(
  modelDesignList = list(design1, design2),
  saveDirectory = "exported_from_r"
)
```

In Python, translate a single design with `plp.import_analysis` or every design in a multi-design
file with `plp.import_analyses`:

```python
from prognos.bridge import plp

# Single design (or pick one entry from a multi-design file with index=0):
analysis, design_report = plp.import_analysis("modelDesign.json", strict=True)
print(design_report)

# Relaxed mode records unmapped population-changing settings in report.dropped:
relaxed, relaxed_report = plp.import_analysis("modelDesign.json", strict=False)

# Multi-design savePlpAnalysesJson file:
analyses, multi_report = plp.import_analyses("exported_from_r/modelDesignList.json", strict=False)
print(multi_report)
```

Supported R estimator settings include `setLassoLogisticRegression`, `setCoxModel`,
`setGradientBoostingMachine` (`XGBoost`), and `setLightGBM` (`LightGBM`, mapping `maxDepth <= 0`
to `max_depth=None`). Calendar date restrictions (`studyStartDate` / `studyEndDate`) map into
`Problem(start_date=..., end_date=...)`. Non-population settings with no `prognos` equivalent are
listed in `report.dropped` and left at `prognos` defaults.

## Metric reconciliation with R PLP

Some metrics carry names that R PLP also uses with a different definition. The table below compares
each `prognos` metric against R PLP's `evaluationStatistics` (measured on PLP's own test-set
predictions for Eunomia celecoxib → GI bleed):

| `prognos` | R PLP | How they compare | Example on PLP predictions |
|---|---|---|---|
| `auroc` | `AUROC` | Same definition | `0.685` both |
| CI of `auroc` | `95% lower/upper AUROC` | `prognos`: person bootstrap (or Obuchowski–DeLong with `ci="analytical"`); PLP: DeLong | Agree within `0.015` |
| `auprc` | `Average Precision` | Same definition (average precision); PLP's `AUPRC` uses a different estimator | `0.359` both; PLP `AUPRC` `0.364` |
| `brier`, `brier_scaled` | `brier score`, `brier score scaled` | Same definition | `0.147` and `0.077` both |
| `observed_minus_expected` | `observed risk - mean prediction` | Same probability-scale difference; PLP stores the two components | `0.005` |
| `observed_expected_ratio` | `observed risk / mean prediction` | Same ratio | `1.028` |
| `calibration_in_the_large` | *(none)* | Calibration intercept with slope fixed at 1 (Van Calster et al. 2019; Steyerberg 2019). PLP's `calibrationInLarge intercept` and `weak calibration intercept` use a free slope | `prognos` `0.037`; PLP `0.125` |
| `calibration_slope` | `weak calibration gradient` | Same definition (PLP's Hosmer–Lemeshow gradient is a line across risk deciles) | `1.066` both; PLP HL `1.079` |
| `ici`, `e50`, `e90` | `Eavg`, *(none)*, `E90` | Same idea, different smoother (`prognos`: degree-2 loess span 0.75; PLP: degree-1 lowess span 2/3) | `ici` `0.017` vs. `Eavg` `0.010`; `e90` `0.054` vs. `E90` `0.023` |
| *(none)* | `Emax`, `Hosmer-Lemeshow calibration intercept` | Not reported by `prognos` | — |
| `thresholds` | `thresholdSummary` | `prognos`: fixed 0.01–0.99 grid; PLP: predicted risks (identical counts at any shared threshold) | — |
| `calibration` | `calibrationSummary` | `prognos`: up to 10 decile groups; PLP: up to 100 quantile groups (identical totals and mean risk) | — |
| Subgroup `observed_minus_expected` & O:E | `demographicSummary` | `prognos`: sex and 10-year age band; PLP: gender and 5-year band (identical when pooled) | — |

When exporting to SQLite with `plp.export_results()`, `prognos` populates the viewer's fixed
`AUPRC` and `calibrationInLarge intercept` columns from `auprc` and `calibration_in_the_large` so
every summary card renders, and lists unmapped metrics in `report.dropped`.

## What cannot cross

| Function | Unsupported items | Behavior |
|---|---|---|
| `export_results` | Survival horizon metrics, decision curves, smoothed calibration curves, `observed_minus_expected`, `observed_expected_ratio`, `e50`, custom metrics | Listed in `report.dropped` (passing a `Recalibration` directly raises `SpecError` — pass `recalibration.validation`) |
| `export_model` | `XGBoost`, `LightGBM`, `SurvivalXGBoost`, `SurvivalLightGBM`, `MLP`, `ResNet`, `Transformer`, `SklearnClassifier`, points-score published models, `from_coefficients(..., defaults=...)`, active `Impute()`, `Normalize(method="robust")`, `LogTransform`, `PresenceIndicators`, `QuantileSplines`, `ScreenedInteractions` (i.e. default `linear()` / `linear_max()` pipelines), `Events`, `CohortPresence`, `ConceptCounts(domain="device")`, custom `prognos.extend` components | Raises `DataError` |
| `import_model` | Models referencing R/Python code hooks; R scikit-learn or deep learning models | Raises `DataError` |
| `import_data` | FeatureExtraction analyses with no `prognos` equivalent | Omitted from `CovariateData` and listed in `report.dropped` |
| CSV import | PLP CSV export format (requires R-valid settings objects) | Unsupported — use Parquet (`import_data`) or SQLite (`export_results`) |

See also the [`prognos.bridge.plp` API reference](../reference/bridge-plp.md).
