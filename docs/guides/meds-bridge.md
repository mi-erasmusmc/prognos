# MEDS bridge

`prognos.bridge.meds` connects `prognos` with the [Medical Event Data Standard (MEDS)](https://medical-event-data-standard.github.io/) ecosystem — including `MEDS-Tab` (`MEDS_Tabular_AutoML`), `MEDS-DEV`, and MEDS foundation models — so external MEDS models can be trained and evaluated on the **exact same** OMOP cohorts, eligibility rules, and patient splits as `prognos` estimators.

Import the module on its own (`from prognos.bridge import meds`). It requires no optional extra beyond `prognos` itself (uses `pyarrow` directly).

## Quick workflow (paired OMOP + MEDS-Tab benchmark)

If you are only exporting labels for a MEDS model (which builds its own features from a MEDS dataset), call `meds.extract_population` instead of `pg.extract` — it runs zero OMOP covariate SQL while applying every `pg.Problem` eligibility rule and capturing demographics (`age`, `sex`) for subgroup evaluation:

```python
import prognos as pg
from prognos.bridge import meds

cdm = pg.eunomia()
problem = pg.Problem(
    target=pg.Cohort(1, name="Celecoxib"),
    outcome=pg.Cohort(3, name="GI bleed"),
    time_at_risk=pg.TimeAtRisk(1, 365),
)

# 1. Extract only the labelled population and demographics (no OMOP covariate SQL)
pop_data = meds.extract_population(problem, cdm)
partition = pg.split(pop_data, pg.Split(test_fraction=0.25, folds=3), seed=42)

# 2. Export exact paired MEDS subject splits and task labels
split_report = meds.export_splits(partition, "meds_dir/metadata/subject_splits.parquet")
label_report = meds.export_labels(pop_data, "meds_labels", partition=partition)
print(label_report)
```

After training a MEDS model (for example `MEDS-Tab` or a fine-tuned MEDS foundation model) and writing its predictions (`subject_id`, `prediction_time`, `predicted_boolean_probability`) to Parquet, import them back into `pg.Predictions` for identical evaluation, subgroup audits, recalibration, and HTML reports:

<!-- continues -->
```python
# 3. Import MEDS predictions back into prognos.Predictions
meds_preds, import_report = meds.import_predictions(
    "meds_tab_outputs/held_out",
    pop_data,
    rows=partition.test,
)
print(import_report)

# 4. Evaluate, write a standalone HTML report, and recalibrate identically to prognos models
evaluation = pg.evaluate(meds_preds, subgroups=("sex", "age_group", "index_year"))
evaluation.report("meds_tab_report.html", title="MEDS-Tab on Celecoxib -> GI bleed")

recal = pg.recalibrate(meds_preds, method="slope")
recal.report("meds_tab_recalibrated.html", title="MEDS-Tab recalibrated")
```

If you also developed a `prognos` model via `result = pg.develop(problem, cdm)`, you can pass `result` directly to `meds.export_labels(result, ...)`, `meds.export_splits(result, ...)`, and `meds.import_predictions(path, result)` (which automatically matches `result.partition.test` when `label="test"`).

## Day-0 timestamp alignment (`prediction_time`)

OMOP `cohort_start_date` is `DATE` granularity, whereas MEDS models filter features inclusively by `event.time <= prediction_time` (`timestamp[us]`, timezone-naive). `prognos.bridge.meds` makes this boundary explicit to prevent silent day-0 leakage:

| `prediction_time` | Exported timestamp | When to use |
|---|---|---|
| `"auto"` *(default)* | `"prior_day_end"` if covariate windows end on or before day `-1` (or no covariates were extracted); `"index_day_end"` if covariates include day `0` and `time_at_risk` starts on day `>= 1`; raises `SpecError` if both covariates and `time_at_risk` include day `0` | Safe default for every standard OMOP task |
| `"prior_day_end"` | `(index_date - 1 day) 23:59:59.999999` | Leak-free under both `00:00:00` and `23:59:59` OMOP-to-MEDS ETLs when day-0 events are excluded |
| `"index_day_start"` | `index_date 00:00:00` | Includes day-0 events written at midnight, excludes intraday day-0 events |
| `"index_day_end"` | `index_date 23:59:59.999999` | Includes all day-0 events (only safe when `time_at_risk` starts on day `>= 1` or outcomes are timestamped later) |
| `datetime.time(...)` | `index_date` at that naive time of day | Custom site-specific ETL timestamp convention |

`export_labels` records the chosen policy in Parquet schema metadata. If an external MEDS tool strips custom metadata when writing prediction Parquet files, `import_predictions(..., prediction_time="auto")` infers the same default policy from `reference` and verifies timestamp agreement rather than guessing silently.

## Label layouts and MEDS-Tab sharding

`export_labels` supports three layouts (`layout="auto"` picks automatically):

- **`meds_dir=...` (`layout="match_meds"`):** Mirrors every `*.parquet` shard path under `meds_dir/data/` (or `meds_dir`), routing each `subject_id` to the exact same relative shard path as its data shard (including 0-row schema-valid Parquet files for shards with no cohort subjects). This matches `MEDS_Tabular_AutoML`'s shard-by-shard contract directly and rejects split mismatches between `meds_dir` and `partition`.
- **`partition=...` without `meds_dir` (`layout="by_split"`):** Writes `<path>/{train,tuning,held_out}/0.parquet` (or multiple subject-contiguous shards per split when `n_shards` is passed).
- **Single file or custom shard count (`layout="single"`):** Writes one `.parquet` file (or `<path>/{0..n-1}.parquet` when `n_shards` is set, keeping all rows of each `subject_id` in the same shard).

```python
import prognos as pg
from prognos.bridge import meds

cdm = pg.eunomia()
problem = pg.Problem(
    target=pg.Cohort(1),
    outcome=pg.Cohort(3),
    time_at_risk=pg.TimeAtRisk(1, 365),
)
pop_data = meds.extract_population(problem, cdm)
partition = pg.split(pop_data, pg.Split(test_fraction=0.25, folds=5), seed=0)

# Mirror an existing MEDS dataset's exact shard layout for MEDS-Tab:
meds.export_labels(pop_data, "labels_for_meds_tab", partition=partition, meds_dir="meds_dir")

# Or export 5 rotating CV subject_splits.parquet files (fold_0..fold_4):
meds.export_cv_splits(partition, "meds_cv_splits")
```

## Export an OMOP CDM directly to MEDS (`meds.export_dataset`)

If you do not already maintain a site-wide `OMOP_MEDS` extract — or you want a fast, cohort-scoped MEDS dataset straight from DuckDB, PostgreSQL, SQL Server, or Databricks without dumping an entire database to CSV/Parquet first — `meds.export_dataset` writes a complete MEDS v0.3/v0.4 dataset (`data/`, `metadata/dataset.json`, `metadata/codes.parquet`, and `metadata/subject_splits.parquet`) streaming one subject-contiguous shard at a time.

Passing `labels_dir=` writes matching `meds.LabelSchema` shards mirrored to `data/` in the same call so `MEDS-Tab` / `MEDS-DEV` can run immediately with zero split, shard, or timestamp mismatch:

```python
import prognos as pg
from prognos.bridge import meds

cdm = pg.eunomia()
problem = pg.Problem(
    target=pg.Cohort(1, name="Celecoxib"),
    outcome=pg.Cohort(3, name="GI bleed"),
    time_at_risk=pg.TimeAtRisk(1, 365),
)

pop_data = meds.extract_population(problem, cdm)
partition = pg.split(pop_data, pg.Split(test_fraction=0.25, folds=3), seed=42)

# Export cohort-scoped MEDS data + metadata + matching MEDS-Tab labels in one call
dataset_report = meds.export_dataset(
    cdm,
    "meds_study",
    source=pop_data,
    partition=partition,
    labels_dir="meds_labels",
)
print(dataset_report)
```

Key options on `meds.export_dataset`:

- **Scope (`source=`):** Pass `PredictionData`, `DevelopmentResult`, `ValidationResult`, a sequence of integer `person_id`s, or `None` (default) to export every person in `cdm.person`.
- **Code encoding (`code_format=`):** `"vocabulary"` *(default)* writes `<vocabulary_id>/<concept_code>` (e.g. `SNOMED/44054006`, `LOINC/2345-7`, matching `OMOP_MEDS` / `meds_etl`) with `OMOP/<concept_id>` fallback; `"concept_id"` writes `OMOP/<concept_id>`. Sentinel codes `MEDS_BIRTH` and `MEDS_DEATH` always follow the MEDS standard, and static demographics (`gender`, `race`, `ethnicity`) are emitted with `time=NULL` sorted before timed events.
- **Units, categorical results, and hierarchy:** Numeric measurements/observations with a `unit_concept_id` are qualified as `<base_code>//<unit_code>` (`include_units=True`), categorical `value_as_concept_id` results as `<base_code>//<value_code>`, optional `//END` events with `include_end_events=True`, optional `text_value` with `include_text_values=True`, and direct `concept_ancestor` parents in `metadata/codes.parquet` (`include_parent_codes=True`).
- **Memory-bounded sharding (`shard_size=` / `n_shards=`):** Processes one subject-contiguous shard at a time (default `shard_size=50_000` subjects) using `ScratchSpace`, keeping peak memory bounded on large databases.

## Schema and data integrity checks

- **Exact MEDS Arrow schemas:**
  - Labels (`meds.LabelSchema`): `subject_id: int64`, `prediction_time: timestamp[us]` (timezone-naive), `boolean_value: bool`, all non-null, sorted by `(subject_id, prediction_time)`.
  - Splits (`meds.SubjectSplitSchema`): `subject_id: int64`, `split: string` (`"train"`, `"tuning"`, `"held_out"`), all non-null, sorted by `subject_id`.
- **Unused partition rows:** Rows labelled `"unused"` (from temporal `gap_days` buffers or `max_training_outcomes` subsampling) are excluded by default and reported in `BridgeReport.dropped`.
- **Duplicate `(subject_id, prediction_time)`:** Rejected with `DataError` (multi-entry cohorts with distinct `index_date`s per person are fully supported).
- **Outcome consistency:** If prediction Parquet files include `boolean_value`, `import_predictions` checks exact row-by-row agreement with `reference` outcomes and raises `DataError` on any mismatch.
- **External validation splits:** Passing a `PredictionData` or `ValidationResult` without a `Partition` to `export_splits` assigns every unique subject to `default_split="held_out"`.
