# Quickstart

Go from zero to an internally validated model on **Eunomia**, a small synthetic OMOP CDM database
downloaded automatically on first use (~6.5 MB). The first two snippets run out of the box once an
estimator is installed (see [Installation](index.md#installation); on Windows, pass
`estimator=pg.LightGBM()` to `pg.develop` or `pg.LightGBM()` as the first argument to `pg.fit`);
the ATLAS JSON snippet uses your own exported cohort files.

!!! tip "Caching extractions"
    Nothing is written to disk unless you ask. Pass `cache="cache"` to `pg.develop` or `pg.extract`
    so repeated runs skip database queries (keep the cache folder out of version control — it holds
    patient-level data).

## One call

Eunomia ships with four pre-built cohorts: `1` (celecoxib new users), `2` (diclofenac new users),
`3` (gastrointestinal bleeding), and `4` (either drug).

```python
import prognos as pg

cdm = pg.eunomia()
problem = pg.Problem(
    target=pg.Cohort(1, name="Celecoxib new users"),
    outcome=pg.Cohort(3, name="Gastrointestinal bleeding"),
    time_at_risk=pg.TimeAtRisk(1, 365),
)
result = pg.develop(problem, cdm)

auroc = result.evaluation["test"].metric("auroc")
print(auroc.value, auroc.lower, auroc.upper)
result.model.save("gi_bleed_model")
```

`pg.develop` applies the population rules (first entry per person, 365 days prior observation,
excluding prior outcomes), extracts covariates, checks study-design diagnostics, splits 75/25 by
person, fits a 3-fold cross-validated lasso logistic regression, and evaluates on the held-out test
set. `result.model.save("gi_bleed_model")` then writes a shareable model folder (`JSON` + `Parquet`
weights — no pickle, no patient data).

## Stage by stage

`pg.develop` is simply six composable functions called in order. Run them individually to inspect
or reuse intermediate objects (`pg.develop(problem, data)` also accepts pre-extracted
`PredictionData` directly):

```python
import prognos as pg

cdm = pg.eunomia()
problem = pg.Problem(
    target=pg.Cohort(1, name="Celecoxib new users"),
    outcome=pg.Cohort(3, name="Gastrointestinal bleeding"),
    time_at_risk=pg.TimeAtRisk(1, 365),
)

data = pg.extract(problem, cdm)  # labeled population, covariates, attrition
partition = pg.split(data)  # 75/25 by person, 3 CV folds
diagnostics = pg.diagnose(data, partition)  # design checks before fitting
model = pg.fit(pg.LogisticRegression(), data, partition)
predictions = pg.predict(model, data, rows=partition.test)
evaluation = pg.evaluate(predictions)

evaluation.metric("auroc")
model.save("gi_bleed_model")
```

## ATLAS Circe JSON cohorts

With `pip install "prognos[cohorts]"`, swap `pg.Cohort(id)` for `pg.Cohort.from_file(...)` using
your exported ATLAS cohort JSON files:

```python
import prognos as pg

cdm = pg.eunomia()
problem = pg.Problem(
    target=pg.Cohort.from_file("celecoxib.json"),
    outcome=pg.Cohort.from_file("gi_bleed.json"),
    time_at_risk=pg.TimeAtRisk(1, 365),
)
result = pg.develop(problem, cdm)
result.model.save("gi_bleed_model")
```

See **[Databases & cohorts](guides/databases.md#atlas-circe-json-cohorts)** for `work_schema`
requirements and mixing generated and pre-existing cohorts.

## Next steps

- **[Your first model](tutorials/01-first-model.md)** — interpret attrition, metrics, calibration, and diagnostics.
- **[External validation](tutorials/02-external-validation.md)** — validate and recalibrate a saved model at another site.
- **[Databases & cohorts](guides/databases.md)** — connect to PostgreSQL, SQL Server, Databricks, or DuckDB.
