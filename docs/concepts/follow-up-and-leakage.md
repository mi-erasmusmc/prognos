# Follow-up, splitting & privacy

Several defaults in `prognos` exist to prevent common sources of epidemiological bias, data
leakage, and small-cell re-identification on observational health data. This page explains why
those defaults work the way they do.

## Incomplete follow-up and outcome rules

In an OMOP CDM database, a person's observation period can end before the end of the time-at-risk
(for example because they changed insurer, moved away, or died). Binary models decide how to handle
those entries via `incomplete_follow_up` on `pg.Problem`:

| Rule | Who is kept | Effect on estimated risk |
|---|---|---|
| `"keep"` *(default)* | Everyone with at least one observed day at risk | Treats unobserved outcomes after loss to follow-up as non-outcomes. Conservative when censoring is low; biases risk downward when many people leave early (Reps et al., *BMC Med Inform Decis Mak* 2021;21:43). `pg.develop` warns when >5% of entries have incomplete follow-up. |
| `"drop"` | Only entries observed for the whole time-at-risk | Removes early exits regardless of outcome. Can introduce selection bias when leaving observation correlates with health or mortality. |
| `"drop_non_outcomes"` | Entries observed for the whole time-at-risk **plus** anyone who had the outcome before leaving | Matches R `PatientLevelPrediction`'s default (`requireTimeAtRisk=TRUE, includeAllOutcomes=TRUE`). Conditioning inclusion on future outcome occurrence biases observed and predicted risk **upward** (Reps et al. 2021). |

For long prediction horizons or databases with substantial censoring, prefer `pg.CoxRegression`,
which requires `incomplete_follow_up="keep"` and censors each person at the end of their
observation period. See the [survival tutorial](../tutorials/03-survival.md).

## Splitting by person and stratifying by outcome

When `first_entry_only=False`, one person can appear in the target cohort multiple times. Splitting
by cohort row would place the same person in both training and test sets, inflating test
performance.

`pg.split` **always** partitions by `person_id` and, by default (`method="random"`,
`stratify=True`), **also stratifies by outcome** — making R `PatientLevelPrediction`'s separate
`"subject"` vs. `"stratified"` splitters unnecessary:

- All entries of a person go together into either training or test.
- Within training, all entries of a person stay in the same cross-validation fold while keeping
  outcome prevalence balanced across folds.
- Early-stopping validation subsets (`XGBoost`, `LightGBM`, `MLP`, `ResNet`, `Transformer`) are
  sampled by `person_id`, never touching the scored CV fold or test set.
- Nested CV (`Partition.nested_cv`, `Study.nested_cv`) and learning-curve subsamples
  (`Partition.learning_curve`) maintain the same person-level grouping and outcome stratification.
- **Temporal splitting (`Split(method="temporal", ...)`)** assigns people with later index dates
  to the test set (either by `test_fraction` or at a fixed calendar cutoff `split_date="YYYY-MM-DD"`).
  By default, `gap_days` equals `time_at_risk.end`, marking pre-cutoff training entries whose
  time-at-risk reaches into the test period as `"unused"` to prevent temporal outcome leakage.

## Index-day covariates and temporal leakage

By default, every covariate window in `pg.Covariates.default()` ends on day `-1` (the day before
the index date), whereas `TimeAtRisk(1, ...)` begins on day `1`:

```
  Covariate history               Index date          Time-at-risk (outcomes)
 ◄────────────────────────────────►   │    ◄──────────────────────────────────►
  Day -365                  Day -1   Day 0  Day 1                      Day 365
  Window(-365, -1)                          TimeAtRisk(1, 365)
```

- **Why `end_day = -1` by default?** In EHR and claims databases, diagnoses, procedures, and drug
  dispensings recorded on day `0` are not reliably timestamped relative to the index decision —
  they often include findings discovered *after* the prescribing decision or even the outcome.
- **Overlap refusal:** `pg.extract` refuses any covariate window whose end day overlaps the
  time-at-risk (`window.end >= time_at_risk.start`).
- **Explicit index-day opt-in:** When a study legitimately needs day-0 predictors (for example a
  surgery type known at index time when `TimeAtRisk(0, 30)` starts on day `0`), pass
  `window=Window(..., 0)` with `allow_index_day=True` on that specific analysis. `prognos` records
  a `covariates.index_day` diagnostic warning in every report and still forbids `CohortPresence`
  from reading the outcome cohort on day `0`.

## Preprocessing and tuning inside folds

Every preprocessing step (`RemoveRareCovariates`, `RemoveRedundantCovariates`, `Normalize`,
`Impute`, and custom `PreprocessingStep` extensions) is fitted exclusively on each fold's training
rows during cross-validation and applied to that fold's held-out rows without refitting. The final
preprocessing pipeline is fitted on all training rows and saved inside the model folder so external
validation (`pg.validate`) and prospective prediction (`pg.predict`) replay the exact training
transformation without touching validation distributions.

## Small-cell suppression and safe sharing

Every shared artifact — `.export(...)`, `.report(...)`, `Model.save(...)`, and
`export_population_summaries(...)` — enforces `min_cell_count` (default `5`) so no individual
count between `1` and `min_cell_count - 1` can be read directly or reconstructed by arithmetic:

- **Patient-level firewall:** Raw predictions, extracted `PredictionData`, caches, and local
  database error messages never leave the site.
- **Complement protection:** Both small counts (`1 .. min_cell_count - 1`) and their complements
  (`n - count`) are suppressed across population attrition, subgroups, train/CV/test splits,
  survival horizons (events, censored, and uncensored controls), and consecutive nested
  learning-curve training sizes.
- **All-or-nothing outcome withholding:** Whenever a split's outcome count cannot be safely shown,
  outcome-dependent performance metrics, calibration tables, and recalibrations are withheld
  together so outcome counts cannot be back-calculated from prevalence or calibration ratios.
- **Never lower a site's minimum:** Participating sites may raise `min_cell_count` above a study's
  default, never lower it.
