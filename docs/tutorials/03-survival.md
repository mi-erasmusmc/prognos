# Time-to-event models with Cox regression

This tutorial develops a time-to-event model with `CoxRegression` on Eunomia and evaluates it across
multiple horizons. It assumes you have worked through
[Your first prediction model](01-first-model.md).

!!! note "Platform requirement"
    `CoxRegression` uses `ohdsi-cyclops`, which is available on **Linux and macOS**. Install
    `ohdsi-cyclops` from GitHub followed by `pip install "prognos[plots]"` (see
    [Installation](../index.md#installation)).

Every snippet uses Eunomia's built-in cohorts (`1` and `3`); you can equally pass ATLAS Circe JSON
files via `pg.Cohort.from_file(...)` with `prognos[cohorts]`.

## Why use a survival model?

A binary model asks whether the outcome occurred anywhere inside the time-at-risk, ignoring when it
occurred and how long each person was observed. On long windows (such as 5 years), many people leave
the database early before the window ends:

- Keeping them as non-outcomes (`incomplete_follow_up="keep"`) biases risk downward.
- Dropping them (`"drop"`) or dropping only non-outcomes (`"drop_non_outcomes"`, R PLP's default)
  introduces selection or upward-risk bias.

A **time-to-event** model uses each person's observed follow-up duration: someone leaving observation
on day 400 without the outcome contributes 400 days of follow-up and is **censored**. `CoxRegression`
fits a regularized proportional hazards model and estimates a Breslow baseline hazard, yielding
predicted risks at any **horizon** (days at risk, starting at day 1 of the time-at-risk).

!!! note "Competing risks"
    Death ends observation like any other censoring event, so `CoxRegression` estimates event risk in
    the absence of death. Competing risks (Fine–Gray) are not modeled.

## Check follow-up before fitting

Define a 5-year problem, extract once, and inspect how much follow-up is incomplete:

```python
import prognos as pg

problem = pg.Problem(
    target=pg.Cohort(1),
    outcome=pg.Cohort(3),
    time_at_risk=pg.TimeAtRisk(1, 1825),
)
cdm = pg.eunomia()
data = pg.extract(problem, cdm)
diagnostics = pg.diagnose(data)
for check in diagnostics.checks:
    if check.id == "follow_up.incomplete_share":
        print(check.status, check.value, check.message)
```

`data.population` carries `follow_up_complete`, `days_at_risk`, and (for events) `days_to_outcome`.

## Fit the Cox model

Reuse the already-extracted `data` directly in `pg.develop(...)` and specify the evaluation horizons:

<!-- continues -->
```python
horizons = [365, 1095, 1825]
result = pg.develop(problem, data, estimator=pg.CoxRegression(), horizons=horizons)
result.diagnostics
```

- Every horizon must fall inside `time_at_risk` (and is saved on `model.horizons`). On fixed windows
  without explicit `horizons`, `prognos` defaults to the end of `time_at_risk` clamped to training
  follow-up; variable windows (`end_anchor="cohort_end"`) require explicit `horizons`.
- Survival models require `incomplete_follow_up="keep"` (refusing `"drop"` and `"drop_non_outcomes"`
  with `SpecError`) and do not emit the binary incomplete-follow-up warning.

## Read survival metrics

<!-- continues -->
```python
test = result.evaluation["test"]
test.metric("c_index")
test.metric("c_index_uno")
test.metric("integrated_brier")
for horizon in horizons:
    test.metric("auc_at_horizon", horizon=horizon)
    test.metric("brier", horizon=horizon)
```

| Metric | Horizon-specific? | What it measures |
|---|---|---|
| `c_index` | Overall *(last horizon)* | Harrell's concordance across comparable pairs (`0.5` = chance, `1.0` = perfect). |
| `c_index_uno` | Overall *(truncated at last horizon)* | Inverse-probability-of-censoring weighted concordance (less sensitive to censoring; weights estimated on the evaluated set). |
| `auc_at_horizon` | Yes (`horizon=`) | Time-dependent discrimination between events by `horizon` and event-free people after `horizon`. |
| `brier` | Yes (`horizon=`) | Censoring-weighted Brier score at `horizon` (lower is better). |
| `integrated_brier` | Overall | Brier score averaged over up to 20 evenly spaced days up to the last evaluated horizon (lower is better). |

Omitting `horizon=` on a horizon-specific metric defaults to the last evaluated horizon.

## Calibration across horizons

Calibration can be strong at 1 year and drift by year 5 — inspect each horizon you plan to report:

<!-- continues -->
```python
for horizon in horizons:
    test.metric("calibration_slope", horizon=horizon)
    test.metric("calibration_in_the_large", horizon=horizon)
    test.metric("observed_minus_expected", horizon=horizon)
    test.metric("ici", horizon=horizon)
    test.metric("e90", horizon=horizon)
    test.plot("calibration", horizon=horizon)
```

Observed risk is estimated via Kaplan–Meier to account for censoring. Every standard plot except
`"precision_recall"` (which is binary-only) supports `horizon=`.

## Predict at new horizons

A fitted `CoxRegression` model can predict risks at any day inside training follow-up, not only the
horizons used during development:

<!-- continues -->
```python
predictions = pg.predict(result.model, result.data, rows=result.partition.test, horizons=[730])
two_years = pg.evaluate(predictions)
two_years.metric("auc_at_horizon", horizon=730)
```

## Comparing with a binary model

<!-- continues -->
```python
binary = pg.develop(problem, data)
binary.evaluation["test"].metric("auroc")
binary.evaluation["test"].metric("observed_expected_ratio")
```

Both models reuse the same extracted `data`, but they estimate **different targets** whenever censoring
is present: `CoxRegression` estimates cumulative incidence accounting for censoring, while binary
logistic regression under `"keep"` estimates observed-outcome probability treating censored people as
non-outcomes. When incomplete follow-up is substantial, prefer `CoxRegression` (or a shorter window
most people complete).

External survival models can also be recalibrated locally via `pg.recalibrate(validation, horizon=...)`,
which updates risks on the complementary log-log scale while keeping predictions monotone across
horizons.

!!! info "Privacy note on saved survival models"
    Exports and reports suppress small counts and small cross-horizon differences per horizon and per
    `(subgroup, horizon)`, and withhold recalibration if `reference_horizon` is suppressed. Note that
    `Model.save` writes `baseline_hazard.parquet` (the Breslow step function) so saved Cox models can
    predict at arbitrary horizons; because step times correspond to training event days, sharing a
    saved Cox model discloses training event-day timing (an explicit stated limit).

## Next steps

- **[External validation](02-external-validation.md)** — validate and recalibrate a saved model at another site.
- **[Concepts](../concepts/follow-up-and-leakage.md)** — deep dive into follow-up rules, person-level splitting, and privacy.
- **[Studies & large-scale benchmarks](../guides/studies.md)** — compare binary and survival models across sites.
