# Studies & large-scale benchmarks

A `pg.Study` packages development analyses and external validations into a single, reproducible
artifact that can run across multiple OMOP CDM sites or scale to tens of thousands of models on a
workstation or HPC cluster.

| Workflow | When to use | Primary entry points |
|---|---|---|
| **Declarative `pg.Study`** | Network studies across sites, repeated splits, nested CV, learning-curve sweeps, CLI / Slurm execution | `Study.grid(..., seeds=...)`, `Study.nested_cv`, `Study.learning_curve`, `pg.check`, `pg.run`, `prognos run`, `prognos export`, `pg.collect` |
| **Imperative benchmark loop** | Custom research loops, pooled nested-CV predictions, adaptive sweeps, bespoke metadata, zero-refit metric repair | `PredictionData.select_covariates`, `Partition.nested_cv`, `Predictions.concat`, `Partition.learning_curve`, `PreparedTestSet`, `pg.prepare`, `StudyLedger` |

## Multi-site network studies

In a network study, a coordinator defines a `Study` with study-level cohort IDs, sends the saved
folder to participating sites, and collects the returned small-cell-suppressed zip archives.

### Define and test a study

```python
import prognos as pg

problem = pg.Problem(
    target=pg.Cohort(1001, name="Celecoxib new users"),
    outcome=pg.Cohort(1002, name="GI bleed"),
    time_at_risk=pg.TimeAtRisk(1, 365),
    name="gi_bleed_1y",
)
study = pg.Study.grid(
    name="gi-bleed-network",
    problems=[problem],
    estimators={
        "lasso": pg.LogisticRegression(),
        "ridge": pg.LogisticRegression(penalty="ridge"),
    },
    min_cell_count=5,
)
study.save("gi_bleed_network")

# Dry-run on Eunomia before sending to sites:
with pg.eunomia() as cdm:
    local = {1001: pg.Cohort(1), 1002: pg.Cohort(3)}
    print(pg.check(study, cdm, cohorts=local))
    trial = pg.run(study, cdm, cohorts=local)
    print(trial)
```

`study.save(...)` writes only `study.json` (and `models/` when validating existing models) — no
connection details and no patient-level data. You can also benchmark existing models or published
scores inside the same `Study.grid(...)` call by passing `validations=[pg.ModelValidation(...)]`
(grid-level evaluation options such as `subgroups` and `bootstrap_samples` are forwarded to
attached validations automatically).

### Run at a site (`site.toml` + CLI)

Each site keeps a private `site.toml` file (never shared) describing its database connection and
optional local cohort ID mapping (see the full
[CLI & `site.toml` reference](../reference/cli.md#site-file-sitetoml)):

```toml
connection = "postgresql://analyst@dbserver:5432/ehr"
password_env = "EHR_PASSWORD"
cdm_schema = "cdm"
cohort_schema = "results"
name = "site_a"
threads = 8

[cohorts]
"1001" = 12
"1002" = 37
```

??? info "Quick `site.toml` & exit code summary"
    | Key | Purpose | Default |
    |---|---|---|
    | `connection` *(required)* | DuckDB path or URL (`postgresql://`, `sqlserver://`, `databricks://`) | — |
    | `name` *(required)* | Site label written to shared results (only shared field in `site.toml`) | — |
    | `dialect` | Explicit dialect override (`duckdb`, `postgresql`, `sqlserver`, `databricks`) | inferred |
    | `password_env` | Env var holding the DB password (never logged) | none |
    | `cdm_schema` / `cohort_schema` / `cohort_table` | CDM and cohort schema/table names | `"main"` / `work_schema` (else `cdm_schema`) / `"cohort"` |
    | `work_schema` | Writable scratch schema (required for Databricks and Circe JSON cohorts) | none |
    | `cohorts` | Map from study cohort IDs (quoted) to local cohort IDs | none |
    | `extensions` | Trusted extension packages to import before loading the study | `[]` |
    | `threads` | Threads per analysis | `1` |
    | `min_cell_count` | Raise (never lower) the study's minimum cell count | study's |

    **CLI exit codes:** `0` success, `1` analysis/check/DB failure, `2` invalid CLI/spec/missing extra,
    `130` interrupted (rerun the exact command to resume).

Validate the connection and cohorts without extracting data, then run:

```bash
prognos check gi_bleed_network --site site.toml
prognos run gi_bleed_network --site site.toml --output results
```

`prognos run` caches extractions in `results/cache/`, skips finished analyses on restart, continues
past individual failures, and writes `results/<study>_<database>.zip` containing only suppressed
aggregates and shareable models. **Everything else in `results/` holds patient-level data and stays
at the site.**

### Combine results and run a validation round

```python
import prognos as pg

combined = pg.collect(
    [
        "returned/gi-bleed-network_site_a.zip",
        "returned/gi-bleed-network_site_b.zip",
    ]
)
print(combined)
combined.table()  # Arrow table: one row per analysis, database, metric
combined.compare("auroc")  # side-by-side comparison (includes failed runs with reasons)
combined.plot("auroc")  # forest plot (requires prognos[plots])
combined.report("network.html")

# Send one site's winning model back out for external validation + recalibration:
site_a_model = (
    combined.select(database="site_a", analysis="gi_bleed_1y/lasso").developments[0].model
)
round2 = pg.Study(
    name="gi-bleed-validation",
    validations=[pg.ModelValidation(model=site_a_model, recalibrate=True, name="site_a_lasso")],
)
round2.save("gi_bleed_validation")
```

From the shell, `prognos collect returned/*.zip --output combined` writes `combined/table.csv`.
For large Parquet archives (such as tens of thousands of ledger runs), `pg.collect(...)` and
ledger-backed `pg.run(...)` stay lazy over Parquet and cap `print(results)` at 25 rows — use
`.table()` or `.compare(...)` to query the full Arrow tables.

## Large-scale learning curves & Parquet ledger

When developing hundreds or tens of thousands of models across tasks, training budgets, orderings,
and comparators, combine five features that eliminate redundant work automatically:

1. **`pg.count_population`** — batched read-only feasibility screening before extracting covariates
   (you can also cap very large cohorts via `max_persons` or prevalence-preserving `max_outcomes` on
   `pg.extract`, `pg.develop`, and `pg.Analysis`).
2. **`pg.Study.learning_curve`** — factorized compact `study.json` sharing one fixed held-out test
   set per task and one preprocessed `PreparedSplit` across all comparators at each `(budget, ordering)`.
3. **`ci="analytical"` + `detail="metrics_only"`** — O(N) person-clustered Obuchowski–DeLong and
   Huber–White confidence intervals plus `log_loss` without 1,000-rep bootstrap or curve overhead.
4. **`LedgerStorage`** — streams results into lock-free append-only Parquet shards queried via
   DuckDB (safe on NFS/Lustre/GPFS) and deduplicates covariate references once per task (`models="compact"`).
5. **`Execution(workers=...)`** — parallel `spawn` worker processes with thread caps and exact
   reproducibility against serial runs.

!!! note "Limits of `ci="analytical"` and `detail="metrics_only"`"
    - `ci="analytical"` computes closed-form person-clustered intervals for **binary** evaluations
      (AUROC, Brier, `log_loss`, `observed_minus_expected`, `observed_expected_ratio`,
      `calibration_in_the_large`, and `calibration_slope`). Survival evaluations still require
      `ci="bootstrap"` or `ci="none"`.
    - `detail="metrics_only"` skips calibration-bin, loess-curve, and threshold tables for maximum
      throughput — `Evaluation.plot(...)` is unavailable on metrics-only evaluations unless you
      re-evaluate a saved model later with `detail="full"`.

This complete example runs end to end on Eunomia:

```python
import prognos as pg
from prognos.covariates import Concepts, Covariates, Demographics, Window
from prognos.types import Execution, LedgerStorage, export_population_summaries

cdm = pg.eunomia()

# 1. Screen candidate problems in one batched read-only pass (no covariate extraction).
candidates = [
    pg.Problem(
        target=pg.Cohort(1, name="Celecoxib"),
        outcome=pg.Cohort(3, name="GI bleed"),
        time_at_risk=pg.TimeAtRisk(1, 365),
        name="gi_bleed_365d",
    ),
    pg.Problem(
        target=pg.Cohort(1, name="Celecoxib"),
        outcome=pg.Cohort(3, name="GI bleed"),
        time_at_risk=pg.TimeAtRisk(1, 180),
        name="gi_bleed_180d",
    ),
]
summaries = pg.count_population(candidates, cdm)
export_population_summaries(summaries, "screening.csv", min_cell_count=5)

viable = [
    prob
    for prob, summary in zip(candidates, summaries, strict=True)
    if summary.error is None and summary.n_outcome_persons >= 200
]

# 2. Define a factorized learning-curve study.
study = pg.Study.learning_curve(
    name="gi_bleed_learning_curve",
    problems=viable,
    estimators={
        "lasso": pg.LogisticRegression(penalty="lasso", variance=0.5),
        "ridge": pg.LogisticRegression(penalty="ridge", variance=0.1),
    },
    covariates=[
        Covariates([Demographics(), Concepts("condition", window=Window(-365, -1))]),
    ],
    outcome_budgets=[80, 140],
    orderings=2,
    split=pg.Split(test_fraction=0.25, folds=3),
    ci="analytical",
    detail="metrics_only",
    seed=7,
)
study.save("lc_study")

# 3. Run across spawn workers into lock-free Parquet shards with compact models.
results = pg.run(
    study,
    cdm,
    output="lc_output",
    storage=LedgerStorage(models="compact", evaluate_labels=("test",)),
    execution=Execution(workers=2, threads_per_worker=1),
)
print(results)
print("Completed:", results.n_developments)
print(results.compare("auroc").to_pylist()[:4])
print(results.compare("log_loss").to_pylist()[:4])

# 4. Export a small-cell-suppressed Parquet archive and collect lazily.
results.export("site_a.zip", min_cell_count=5)
collected = pg.collect(["site_a.zip"])
assert collected.n_developments == results.n_developments
cdm.close()
```

## Repeated splits & nested cross-validation

Run multiple split seeds or full nested cross-validation in one `pg.run(...)` call — extracting
the database **once** and sharing each split's `PreparedSplit` across all estimators — or pool
imperative outer-fold test predictions with `pg.Predictions.concat(...)`:

```python
import prognos as pg
from prognos.covariates import Covariates, Demographics

cdm = pg.eunomia()
problem = pg.Problem(
    target=pg.Cohort(1, name="Celecoxib"),
    outcome=pg.Cohort(3, name="GI bleed"),
    time_at_risk=pg.TimeAtRisk(1, 365),
    name="gi_bleed",
)
cov = Covariates([Demographics()])

# 1. Three repeated train/test splits in one Study.grid call.
repeats = pg.Study.grid(
    name="three-repeats",
    problems=[problem],
    estimators={"lasso": pg.LogisticRegression(variance=0.5)},
    covariates=[cov],
    seeds=[0, 1, 2],
    ci="analytical",
    detail="metrics_only",
)
repeat_res = pg.run(repeats, cdm)
print(repeat_res.compare("auroc"))

# 2. Declarative 3x2 nested CV (pass seeds=[0, 1, 2] for repeated nested CV).
ncv = pg.Study.nested_cv(
    name="nested-cv",
    problems=[problem],
    estimators={"lasso": pg.LogisticRegression(variance=0.5)},
    covariates=[cov],
    outer_folds=3,
    inner_folds=2,
    ci="analytical",
    detail="metrics_only",
)
ncv_res = pg.run(ncv, cdm)
print(ncv_res.compare("auroc"))

# 3. Imperative nested CV with pooled out-of-sample predictions across 100% of patients.
data = pg.extract(problem, cdm, covariates=cov)
outer_preds = []
for k, part in enumerate(pg.Partition.nested_cv(data, outer_folds=3, inner_folds=2, seed=0)):
    model = pg.fit(pg.LogisticRegression(variance=0.5), data, part, seed=k)
    outer_preds.append(pg.predict(model, data, rows=part.test))
pooled_eval = pg.evaluate(pg.Predictions.concat(outer_preds), ci="analytical")
print(pooled_eval.metric("auroc"))
cdm.close()
```

## Imperative benchmarks with `pg.prepare` & `StudyLedger`

For custom research loops (adaptive sweeps, custom metadata columns, or zero-refit metric updates),
drive `PredictionData.select_covariates`, `Partition.learning_curve`, `PreparedTestSet`,
`pg.prepare`, and `StudyLedger` directly. To share fold caches and zero-copy linear fast-predict
inside your own custom estimator, see **[Extending prognos](extending.md#fast-estimators-for-preparedsplit)**.

A few guardrails to keep in mind:

- **`select_covariates(smaller)`** subsets an extracted superset in memory without touching the
  database, and refuses any change that cannot be answered soundly from the superset (such as
  un-excluding concepts, narrowing `Concepts(ancestors=True)`, or changing `Demographics.age`
  encoding).
- **Preprocessing alignment on `pg.prepare(...)`**: pass either `for_estimator=...` or explicit
  `preprocessing=[...]`. If you later fit an estimator whose `default_preprocessing()` differs from
  what was prepared, `prognos` emits a warning so you can prepare a separate `PreparedSplit` (for
  example one for linear models and one for tree models).
- **Resume safety (`is_done`)**: pass `fingerprint=...` to `ledger.record(...)` and
  `ledger.is_done(run_id, fingerprint=..., on_changed="stop" | "rerun" | "archive")` to detect
  changed specifications or inputs across restarts (`"stop"` raises `DataError`; `"rerun"` and
  `"archive"` supersede the earlier row when reading back).

This example also runs end to end on Eunomia:

```python
import prognos as pg
from prognos.covariates import Concepts, Covariates, Demographics, Window
from prognos.types import PreparedTestSet, StudyLedger

cdm = pg.eunomia()
problem = pg.Problem(
    target=pg.Cohort(1, name="Celecoxib"),
    outcome=pg.Cohort(3, name="GI bleed"),
    time_at_risk=pg.TimeAtRisk(1, 365),
    name="gi_bleed",
)

# Extract a rich covariate superset once, then subset zero-copy in memory.
full_cov = Covariates(
    [
        Demographics(),
        Concepts("condition", window=Window(-365, -1)),
        Concepts("drug", window=Window(-365, -1)),
    ]
)
full_data = pg.extract(problem, cdm, covariates=full_cov)
cond_only = full_data.select_covariates(
    Covariates([Demographics(), Concepts("condition", window=Window(-365, -1))])
)

# One fixed held-out test set + nested stratified learning-curve training subsets.
base_part = pg.split(cond_only, pg.Split(test_fraction=0.25, folds=3), seed=42)
curve = base_part.learning_curve(cond_only, outcome_budgets=[80, 140], orderings=2, seed=42)

comparators = {
    "lasso": pg.LogisticRegression(penalty="lasso", variance=0.5),
    "ridge": pg.LogisticRegression(penalty="ridge", variance=0.1),
}

with (
    StudyLedger("benchmark_ledger", study_name="custom_bench", database="eunomia") as ledger,
    PreparedTestSet.from_data(cond_only, base_part.test) as test_set,
):
    ledger.save_partition("base_test", base_part)
    for (budget, ordering), part in curve.items():
        # Preprocess CV folds once per (budget, ordering) and reuse across all comparators.
        with pg.prepare(
            cond_only,
            part,
            for_estimator=pg.LogisticRegression(),
            test_set=test_set,
            seed=42,
        ) as prepared:
            for method_name, est in comparators.items():
                run_id = f"gi_bleed/o{budget}/ord{ordering}/{method_name}"
                if ledger.is_done(run_id):
                    continue
                model = pg.fit(est, prepared, seed=42)
                preds = pg.predict(model, test_set)
                ev = pg.evaluate(preds, ci="none", detail="metrics_only", subgroups=("sex",))
                ledger.record(
                    run_id,
                    analysis_name=run_id,
                    model=model,
                    evaluation=ev,
                    attrition=cond_only.attrition,
                    metadata={
                        "task_id": "gi_bleed",
                        "budget": budget,
                        "ordering": ordering,
                        "method": method_name,
                    },
                    save_model="compact",
                    split_hash="base_test",
                )

    # Zero-refit metric repair: reload a compact model and add analytical CIs without refitting.
    repair_id = "gi_bleed/o140/ord0/ridge"
    reloaded = ledger.load_model(repair_id)
    re_eval = pg.evaluate(
        pg.predict(reloaded, test_set), ci="analytical", detail="metrics_only", subgroups=("sex",)
    )
    ledger.upsert_metrics(repair_id, re_eval, label="test")

    # Query unpacked metadata columns and export with small-cell & cross-budget suppression.
    print("Runs recorded:", ledger.n_runs, "Columns:", ledger.runs().column_names)
    ledger.export("benchmark_export.zip", min_cell_count=5)

cdm.close()
```

## Two-phase HPC / Slurm sharding

On shared clusters (NFS, Lustre, GPFS) where compute nodes have no database credentials, split a
study into three lock-free CLI stages (pass `--extensions mylab` on `--cache-only` shards if your
study uses registered custom extensions, and `--include-models` on `prognos export` if you want
shareable models included in the zip):

```bash
# 1. Extract once on a node with DB access (populates lc_out/cache/).
prognos run lc_study --site site.toml --output lc_out --extract-only

# 2. Fan out N parallel compute jobs — no --site / DB credentials needed.
# Each shard writes to its own Parquet directory under lc_out/ledger/shards/ and emits no zip.
prognos run lc_study --output lc_out --cache-only --shard 1/8 --workers 4 --threads-per-worker 1
# ...
prognos run lc_study --output lc_out --cache-only --shard 8/8 --workers 4 --threads-per-worker 1

# 3. Merge all shards via DuckDB into one small-cell-suppressed Parquet archive.
prognos export lc_out --output lc_out/site_a.zip --min-cell-count 5
```
