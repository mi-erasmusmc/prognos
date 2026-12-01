# Your first prediction model

This tutorial is for an epidemiologist who has not built a machine-learning model before. It develops a
model on Eunomia, a small synthetic OMOP CDM database downloaded automatically on first use (~6.5 MB),
and explains how to read what comes out. For the code alone, see the [quickstart](../quickstart.md).

Install `ohdsi-cyclops` from GitHub followed by `pip install "prognos[plots]"` on Linux/macOS
(see [Installation](../index.md#installation)), or install `pip install "prognos[lightgbm,plots]"`
and pass `estimator=pg.LightGBM()` on Windows. Every code block below
uses Eunomia's built-in cohorts (`1` for celecoxib new users, `3` for gastrointestinal bleeding) so it
runs out of the box with no external files. To generate cohorts from ATLAS Circe JSON exports instead,
swap `pg.Cohort(id)` for `pg.Cohort.from_file("celecoxib.json")` with `prognos[cohorts]` (see
[Databases & cohorts](../guides/databases.md#atlas-circe-json-cohorts)).

## The prediction problem

A prediction problem has three parts:

- The **target cohort**: the people you predict for. Each person's cohort entry date is their **index
  date**, the day on which the prediction is made. Here: new users of celecoxib.
- The **outcome cohort**: the event you predict. Only its entry dates are used. Here: gastrointestinal
  bleeding.
- The **time-at-risk**: the window after the index date in which an outcome counts. Windows are whole
  days and both ends are included; day 0 is the index date.

Starting the time-at-risk on day 1 leaves out outcomes on the index date, which are often recorded at
the same visit as the prescription. Written out with every population rule at its default:

```python
import prognos as pg

problem = pg.Problem(
    target=pg.Cohort(1, name="Celecoxib new users"),
    outcome=pg.Cohort(3, name="Gastrointestinal bleeding"),
    time_at_risk=pg.TimeAtRisk(1, 365),
    first_entry_only=True,  # keep only each person's first entry into the target cohort
    min_prior_observation=365,  # days of observation required before the index date
    prior_outcome="exclude",  # remove entries with the outcome before the first day at risk
    prior_outcome_lookback=None,  # look for a prior outcome in all available history
    incomplete_follow_up="keep",  # keep people who leave observation early
)
```

Only the first three arguments are required. A `Problem` is a specification: it records what you want
and validates the values, without touching a database. The rules run in the order listed. A year of
prior observation means the 365-day covariate windows see a full year of each person's history; without
it, a person who just joined the database would look falsely healthy. Keeping only first entries means
one bleed is not counted multiple times for the same person.

On the last rule: some people leave the database before day 365, for example because they change
insurer. By default they are kept, and an unobserved outcome counts as no outcome. This biases
predicted risk downward when many people leave early (Reps et al., *BMC Med Inform Decis Mak*
2021;21:43), so `develop` warns whenever more than 5% of the population has incomplete follow-up.
The alternative `"drop"` keeps only people observed for the whole year, which introduces selection
bias when leaving is related to health (while R PLP's `"drop_non_outcomes"` biases risk upward).
The [survival tutorial](03-survival.md) handles incomplete follow-up with censoring instead.

## Developing the model and its defaults

`pg.develop(problem, cdm)` is enough. Every option has a default; this call spells them out:

<!-- continues -->
```python
cdm = pg.eunomia()
result = pg.develop(
    problem,
    cdm,
    covariates=pg.Covariates.default(),
    estimator=pg.LogisticRegression(penalty="lasso"),
    split=pg.Split(test_fraction=0.25, folds=3),
    tuning=pg.Tuning(),
    seed=0,
)
```

`pg.eunomia()` opens a private copy of the synthetic database. `pg.develop` reads the cohorts,
extracts covariates, runs study-design diagnostics, splits, fits, and evaluates. Everything it produced
lives on `result`, and `result.analysis` records the full specification.

- **Covariates**: sex, five-year age groups, conditions, drugs, procedures, measurements, and
  observations in the prior 365 and 30 days (with drug classes and broader condition groups), plus the
  Charlson comorbidity index. Every window ends on day `-1` (the day before the index date), and
  `prognos` refuses any covariate window that overlaps the time-at-risk.
- **Split**: 25% of people are held out as a **test set** that the model never sees during fitting,
  and the other 75% form three training **folds**. By default, splits are **both person-grouped and
  outcome-stratified** (`stratify=True`): every entry of a person stays together while outcome
  prevalence stays balanced across train, test, and every fold.
- **Model**: lasso logistic regression, which shrinks coefficients toward zero and sets most of them
  exactly to zero, leaving a readable set of active predictors. Its default preprocessing removes rare
  covariates, scales numeric covariates, and imputes missing measurement values (pass
  `preprocessing=[...]` to override).
- **Tuning**: regularization strength is chosen by cross-validation, with preprocessing fitted strictly
  inside each training fold so held-out fold rows never leak into scaling or imputation.

## Reading the attrition

The attrition table shows how the population shrank from the target cohort, one row per rule, in the
order the rules ran. Every rule appears even if it removed nobody:

<!-- continues -->
```python
print(result.attrition)
for step in result.attrition.steps:
    print(step.description, step.removed_entries, step.removed_persons, step.outcomes)
```

Each row reports remaining cohort entries, distinct people, and outcomes, plus how many entries and
people that step removed. A large drop at `prior_outcome` means many people had a bleed before the
time-at-risk; `first_entry_only` removes entries without removing people, showing repeat entries.

| Step | What it removes | Controlled by |
|---|---|---|
| `target_cohort` | Nothing: starting entries of the target cohort | `target` |
| `in_observation` | Entries whose index date falls outside an observation period | always applied |
| `study_period` *(optional)* | Entries outside the configured calendar accrual window | `start_date`, `end_date` |
| `first_entry_only` | Repeat entries of the same person | `first_entry_only` |
| `min_prior_observation` | Entries with too little prior observation before index | `min_prior_observation` |
| `prior_outcome` | Entries with the outcome before the index date | `prior_outcome`, `prior_outcome_lookback` |
| `outcome_before_risk` | Entries with the outcome between index date and day before risk starts | `prior_outcome` |
| `time_at_risk` | Entries with zero observed days at risk | always applied |
| `incomplete_follow_up` | Entries leaving observation before the end of time-at-risk | `incomplete_follow_up` |

!!! note "Comparing attrition with R `PatientLevelPrediction`"
    R PLP merges `prior_outcome` and `outcome_before_risk` into a single "No prior outcome" step, and
    its `priorOutcomeLookback = 30` covers days `-29` to `-1` (equivalent to
    `prior_outcome_lookback=29` in `prognos`).

## Reading discrimination

`result.evaluation` holds three splits: `"train"` (optimistic), `"cv"` (cross-validated, slightly
optimistic after hyperparameter selection), and `"test"` (held-out people who played no part in
fitting or tuning). Report the test evaluation:

<!-- continues -->
```python
test = result.evaluation["test"]
print(test)  # main metrics as a table
test.metrics  # every metric with CI as an Arrow table (overall rows first, then subgroups)
print(test.n, test.n_outcomes)
auroc = test.metric("auroc")
print(auroc.value, auroc.lower, auroc.upper)
test.metric("auprc")
test.metric("auroc", subgroup="sex=female")
test.plot("roc")
```

**Discrimination** measures how well the model ranks people. `auroc` is the probability that a random
person with the outcome gets a higher predicted risk than one without it (`0.5` is chance, `1.0` is
perfect). Every metric includes a 95% confidence interval from person-level bootstrapping (wide
intervals indicate few outcomes). `auprc` is average precision; compare it against the outcome
prevalence. Metrics are also computed by sex and ten-year age band by default (pass
`subgroups=("sex", "age_group", "index_year")` to audit calendar-year drift as well).

## Reading calibration

**Calibration** asks whether predicted probabilities match observed event rates: among people given a
10% risk, roughly 10% should experience the outcome. A model can discriminate well while still being
badly calibrated.

<!-- continues -->
```python
test.metric("observed_expected_ratio")
test.metric("observed_minus_expected")
test.metric("calibration_in_the_large")
test.metric("calibration_slope")
test.metric("ici")
test.metric("brier")
test.calibration
test.plot("calibration")
```

- **`observed_expected_ratio` (O:E)**: total observed outcomes divided by summed predicted risks (`1.0`
  is ideal; above `1.0` means predicted risks are systematically too low).
- **`observed_minus_expected`**: observed risk minus mean predicted risk on the probability scale
  (`0.0` is ideal).
- **`calibration_in_the_large`**: calibration intercept from a logistic regression of the outcome on
  the logit of the predicted risk with the slope fixed at `1.0` (`0.0` is ideal; above `0.0` means
  predicted risks are too low — following Cox 1958, Steyerberg 2019, and Van Calster et al. 2019).
- **`calibration_slope`**: `1.0` is ideal; below `1.0` means predicted risks are too extreme (a classic
  sign of overfitting), and above `1.0` means predictions are too narrow.
- **`ici` / `e50` / `e90`**: integrated calibration index (mean absolute error between predicted and
  smoothed observed risk), plus its median and 90th percentile.
- **`brier`**: mean squared error between predicted risk and outcome (lower is better).

As a rule of thumb, look for `observed_expected_ratio` close to `1.0`, `calibration_in_the_large`
close to `0.0`, and `calibration_slope` close to `1.0` alongside a calibration plot whose risk groups
lie near the diagonal. `test.calibration` holds up to ten decile risk groups and
`test.calibration_curve` holds a smoothed loess curve (omitted with a note when a model predicts only
a handful of distinct risks). If a metric cannot be estimated, its `value` is `None` and `reason`
explains why.

!!! tip "Coming from R `PatientLevelPrediction`?"
    Some metric names differ subtly from R PLP (`auprc` vs. `AUPRC`, fixed-slope
    `calibration_in_the_large` vs. R PLP's free-slope `weak calibration intercept`, loess `ici`/`e90`
    vs. lowess `Eavg`/`E90`). See the full
    **[metric reconciliation table](../guides/plp-bridge.md#metric-reconciliation-with-r-plp)**.

## Reading the model

<!-- continues -->
```python
print(result.model.intercept)
result.model.importance
```

`importance` lists every non-zero predictor kept by the lasso, with its log-odds coefficient in
`value`. Coefficients apply after preprocessing: because default `Normalize` divides numeric
covariates by their maximum training value (for example `2` for Charlson here), the coefficient is
per scaled unit. Item 22 of the HTML report lists both the preprocessing parameters and the coefficient
per recorded unit so a reader can compute risk by hand.

## Design diagnostics

Diagnostics inspect the problem and split for common methodological risks — sample size (Riley/PROBAST
events per candidate predictor), incomplete follow-up share, covariate windows reaching beyond observed
history, outcomes on day 1, and outcomes between index and time-at-risk start:

<!-- continues -->
```python
print(result.diagnostics)
for check in result.diagnostics.checks:
    if check.status != "pass":
        print(check.id, check.status, check.message)
```

Each check returns `"pass"`, `"warn"`, or `"fail"` with an actionable explanation. `diagnostics.ok` is
`False` if any check failed, and `pg.develop` emits a warning without halting the run.

## Save the report, model, and export

<!-- continues -->
```python
result.report("gi_bleed_report.html", min_cell_count=5)
result.model.save("gi_bleed_model", min_cell_count=5)
result.export("gi_bleed_results", min_cell_count=5)
```

- **`report(...)`** writes a self-contained TRIPOD+AI HTML file with embedded plots and suppressed
  small counts.
- **`model.save(...)`** writes JSON and portable weight files (never pickle, no patient data) ready to
  send to collaborating sites.
- **`export(...)`** writes aggregate tables and the model with counts below `min_cell_count` suppressed.

## Next steps

- **[External validation](02-external-validation.md)** — validate and recalibrate `gi_bleed_model` at another site.
- **[Survival models](03-survival.md)** — handle long follow-up and censoring with `CoxRegression`.
- **[Models & published scores](../guides/models.md)** — try XGBoost, LightGBM, PyTorch, or published clinical scores.
