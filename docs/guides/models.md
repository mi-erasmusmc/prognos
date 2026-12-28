# Models & published scores

`prognos` ships with linear, survival, gradient-boosted tree, and deep learning estimators — plus
`Model.from_coefficients` for validating published clinical scores without refitting. Every fitted
estimator shares the same cross-validation, preprocessing, evaluation, and reporting pipeline.

## Built-in models at a glance

| Estimator | Outcome | Extra | Default preprocessing | Shareable across sites? |
|---|---|---|---|---|
| `pg.LogisticRegression` | Binary | `cyclops` | `pg.preprocessing.linear()` *(optional `interactions=True`)* | Yes |
| `pg.CoxRegression` | Survival | `cyclops` | `pg.preprocessing.linear()` *(optional `interactions=True`)* | Yes |
| `pg.XGBoost` | Binary | `xgboost` | Rare + duplicate removal *(native `NaN`, 5-fold bagged + Platt)* | Yes |
| `pg.LightGBM` | Binary | `lightgbm` | Rare + duplicate removal *(zero-`NaN` labs, 5-fold bagged + Platt)* | Yes |
| `pg.SurvivalXGBoost` | Survival | `xgboost` | Rare + duplicate removal *(default exact Breslow Cox; optional `method="dct"` NPH)* | Yes |
| `pg.SurvivalLightGBM` | Survival | `lightgbm` | Rare + duplicate removal *(default exact Breslow Cox; zero-`NaN` labs)* | Yes |
| `pg.MLP` / `pg.ResNet` | Binary | `torch` | Rare removal, Normalize, Impute | Yes |
| `pg.Transformer` | Binary | `torch` | Rare removal, Normalize, Impute | Yes |
| `pg.SklearnClassifier` | Binary | `sklearn` | None *(pass `preprocessing=...` if needed)* | **Local only** |
| `pg.Model.from_coefficients` | Binary / Survival | *(core)* | None *(uses published units)* | Yes |

## Choosing an estimator

=== "Linear & Cox"

    `LogisticRegression` (lasso / ridge) and `CoxRegression` default to
    `variance=pg.LogUniform(0.001, 10.0)` with `Tuning(strategy="auto")` (adaptive log-variance
    search), or you can fix a single variance or pass `pg.Choice([...])`. Pass
    `interactions=True` on either model to add fold-safe `ScreenedInteractions` (Pearson
    residuals for binary models, Breslow Martingale residuals for Cox models):

    ```python
    import prognos as pg

    cdm = pg.eunomia()
    problem = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
    lasso = pg.develop(problem, cdm, estimator=pg.LogisticRegression(penalty="lasso"))
    ridge = pg.develop(problem, cdm, estimator=pg.LogisticRegression(penalty="ridge"))
    cox = pg.develop(problem, cdm, estimator=pg.CoxRegression(), horizons=[180, 365])
    cox_inter = pg.develop(
        problem, cdm, estimator=pg.CoxRegression(interactions=True), horizons=[180, 365]
    )
    ```

=== "XGBoost & LightGBM"

    Both tree backends hold out 10% of each fold's training people (strictly by `person_id`) for
    early stopping, keep binary covariates sparse, preserve missing measurement values natively,
    and save pure JSON/text models without pickle. By default, binary `XGBoost` and `LightGBM`
    use prevalence-scaled `min_child_weight="auto"`, `max_bin=64/63`, and `reg_lambda` tuning:
    CV tuning folds fit a single early-stopped booster for speed, while the final model refit
    (`validation=None`) runs a `bagging_folds`-fold person-grouped bagged ensemble with
    out-of-fold Platt calibration (`bagging_folds=5`, `calibrate="platt"`). For time-to-event
    survival outcomes, use `pg.SurvivalXGBoost` (`method="cox"` default, or `"dct"` for
    unexpanded non-proportional hazards, `"discrete"`, `"poisson"`) or `pg.SurvivalLightGBM`
    (`method="cox"` default, `"discrete"`, `"poisson"`). With `method="cox"`, validation slope
    and O/E baseline recalibration apply when a validation set is supplied (e.g., CV folds),
    while the final full-data refit uses the training Breslow baseline (and can be recalibrated
    with `pg.recalibrate(...)`):

    ```python
    import prognos as pg

    cdm = pg.eunomia()
    problem = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
    xgb = pg.develop(
        problem,
        cdm,
        estimator=pg.XGBoost(
            n_trees=300,
            max_depth=pg.Choice([4, 6]),
            learning_rate=pg.Choice([0.05, 0.1]),
            early_stopping_rounds=25,
        ),
    )
    lgb = pg.develop(
        problem,
        cdm,
        estimator=pg.LightGBM(
            n_trees=300,
            num_leaves=pg.Choice([15, 31]),
            learning_rate=pg.Choice([0.05, 0.1]),
            early_stopping_rounds=25,
        ),
    )
    ```

=== "Deep learning (PyTorch)"

    `pg.MLP`, `pg.ResNet`, and `pg.Transformer` (`pip install "prognos[torch]"`) support automatic
    learning-rate range testing (`learning_rate="auto"`), person-level early stopping, CPU/CUDA/MPS
    (`device="auto"`), and zero-pickle weight files. Pair `Demographics` with `Events` to feed
    chronologically ordered dated events to `pg.Transformer`:

    ```python
    import prognos as pg
    from prognos.covariates import Demographics, Events, Window

    cdm = pg.eunomia()
    problem = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 1095))
    cov = pg.Covariates([Demographics(age="years"), Events(window=Window(-730, -1))])
    study = pg.Study.grid(
        name="neural-vs-lasso",
        problems=[problem],
        estimators={
            "transformer": pg.Transformer(blocks=pg.Choice([2, 4]), max_events=512, device="auto"),
            "mlp": pg.MLP(layers=2, hidden_size=128),
            "resnet": pg.ResNet(blocks=2, hidden_size=128, embedding_size=64),
            "lasso": pg.LogisticRegression(),
        },
        covariates=[cov],
        tuning=pg.Tuning(strategy="random", candidates=4),
    )
    results = pg.run(study, cdm)
    results.compare("auroc")
    ```

    When `Events` are present, static demographics are never truncated by `max_events`, and
    `Transformer` embeds each event's day offset relative to the index date while `MLP`, `ResNet`,
    and `LogisticRegression` read the same events as binary features — letting you isolate the
    value of event timing on the exact same split.

=== "Local scikit-learn"

    Wrap any scikit-learn binary classifier with `pg.SklearnClassifier` (`pip install "prognos[sklearn]"`)
    for local benchmarking. Search keys are validated eagerly against the wrapped estimator's
    parameters, and `SklearnClassifier` applies no default preprocessing (pass `preprocessing=...`
    explicitly if your classifier needs scaling or imputation):

    ```python
    import prognos as pg
    from sklearn.ensemble import RandomForestClassifier

    cdm = pg.eunomia()
    problem = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
    result = pg.develop(
        problem,
        cdm,
        estimator=pg.SklearnClassifier(
            RandomForestClassifier(n_estimators=200),
            search={"min_samples_leaf": pg.Choice([10, 20, 50])},
        ),
    )
    ```

    !!! warning "Local use only"
        `SklearnClassifier` models stay local and are marked unshareable — `Study.save`,
        `StudyLedger.export(..., include_models=True)`, and `collect` refuse them so arbitrary
        Python objects never travel across sites.

## Tuning & preprocessing

Any estimator parameter can take a search space — `pg.Choice([...])`, `pg.Uniform(low, high)`, or
`pg.LogUniform(low, high)` — and `pg.Tuning` controls how candidates are explored and scored on the
cross-validation folds. Override an estimator's default preprocessing pipeline by passing
`preprocessing=[...]` (every step is fitted strictly inside each training fold to prevent leakage):

```python
import prognos as pg
from prognos.preprocessing import Impute, Normalize, RemoveRareCovariates, RemoveRedundantCovariates

cdm = pg.eunomia()
problem = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
result = pg.develop(
    problem,
    cdm,
    estimator=pg.XGBoost(
        n_trees=300,
        max_depth=pg.Choice([3, 5, 7]),
        learning_rate=pg.LogUniform(0.01, 0.2),
        subsample=pg.Uniform(0.6, 1.0),
    ),
    tuning=pg.Tuning(strategy="random", candidates=12, metric="log_loss"),
    preprocessing=[
        RemoveRareCovariates(min_fraction=0.005),
        RemoveRedundantCovariates(),
        Normalize(method="max"),
        Impute(method="median", add_indicator=True),
    ],
)
```

`Tuning.metric` accepts `"auto"` (log-likelihood), `"auroc"`, `"auprc"`, `"brier"`, `"log_loss"`,
`"c_index"`, `"c_index_uno"`, and `"integrated_brier"`. `RemoveRareCovariates` also accepts an absolute patient-count
threshold via `min_count=` (for example `RemoveRareCovariates(min_count=10)`, which defaults
`min_fraction=0.0`). Pass `preprocessing=[]` to disable preprocessing completely.

## Composing covariate sets

Start from `pg.Covariates.default()` (rich multi-window counts, recency, and numeric
summaries), `pg.Covariates.plp()` (classic fast binary OHDSI FeatureExtraction), or
`pg.Covariates.meds_tab()` and adjust fluently with `.without()`, `.add()`, and
`.replace()`, or filter to specific concept IDs with `include_concepts=`. Inspect what is inside
any set with `print(pg.Covariates.default())`.

```python
from prognos.covariates import Covariates, MeasurementValues, RiskScore, Window

cov = (
    Covariates.plp()
    .without(RiskScore)  # match by class, instance (RiskScore("charlson")), or explicit name=
    .add(MeasurementValues(window=Window(-180, -1), include_concepts=[3004249, 3012888]))
)
```

!!! note "Matching targets in `.without()` and `.replace()`"
    Passing a string matches only analyses given an explicit `name=...`. Built-in analyses in
    `Covariates.default()` and `Covariates.plp()` leave `name=None`, so remove them by class
    (`RiskScore`) or by value (`RiskScore("charlson")`).

## Sparse CSR arrays

If your features are already in a SciPy sparse array (for example, from an external pipeline or a
synthetic simulation), skip database extraction with `PredictionData.from_csr(...)` and score new
arrays directly with `pg.predict(model, X_csr)`:

```python
import numpy as np
from scipy.sparse import csr_array
import prognos as pg

rng = np.random.default_rng(42)
X = csr_array(rng.binomial(1, 0.15, size=(400, 12)).astype(np.float64))
y = (X[:, 0].toarray().ravel() + rng.normal(0, 1.2, size=400)) > 0.8

data = pg.PredictionData.from_csr(X, outcome=y)
result = pg.develop(data.problem, data, estimator=pg.LogisticRegression(variance=0.1))
new_preds = pg.predict(result.model, X[:10])
print(new_preds.risk[:5])
```

## Published scores (`Model.from_coefficients`)

Turn a published regression equation or clinical points table into a standard `pg.Model` without
fitting or connecting to a database — ready to save, send to sites, validate, and recalibrate.

### Logistic, identity-link, or Cox models

```python
import prognos as pg
from prognos.covariates import Concepts, Covariates, Demographics, Window

problem = pg.Problem(
    target=pg.Cohort(1, name="Celecoxib new users"),
    outcome=pg.Cohort(3, name="GI bleed"),
    time_at_risk=pg.TimeAtRisk(1, 365),
)
covariates = Covariates(
    [
        Demographics(age="years", sex=True, name="demographics"),
        Concepts(domain="condition", window=Window(-365, -1), name="conditions"),
    ]
)

# Binary logistic regression score
logistic_score = pg.Model.from_coefficients(
    problem,
    covariates,
    coefficients={
        ("demographics", "age"): 0.02,
        ("demographics", "sex:female"): -0.3,
        ("conditions", 4027663): 0.9,  # peptic ulcer
        ("conditions", 30753): 0.5,  # esophagitis
    },
    intercept=-3.1,
)
logistic_score.save("published_model")

# Survival Cox score with cumulative baseline hazard H0(t) and MeasurementValues + defaults
from prognos.covariates import MeasurementValues

cox_covariates = covariates.add(
    MeasurementValues(window=Window(-365, -1), include_concepts=[3038553], name="bmi")
)
cox_score = pg.Model.from_coefficients(
    problem,
    cox_covariates,
    coefficients={
        ("demographics", "age"): 0.04,
        ("conditions", 4027663): 0.7,
        ("bmi", 3038553, 9531): -0.06,  # BMI in kg/m^2
    },
    defaults={("bmi", 3038553, 9531): 25.0},  # fallback when BMI is unrecorded
    link="cox",
    baseline_hazard={180: 0.008, 365: 0.018},
    horizons=[180, 365],
)
```

For `MeasurementValues`, pass a 3-tuple `(analysis_name, concept_id, unit_concept_id)` (or a
4-tuple with `"below" | "within" | "above"` when `as_range_groups=True`, using `0` for unitless
measurements) and optionally pass `defaults={...}` to substitute published reference values when
a patient has no recorded measurement. Use `link="identity"` for additive risk scores where the
weighted sum is already a probability (out-of-range risks raise `DataError`).

### Points tables (e.g., RCRI)

For scores that sum points and look up a risk table, pass `risk_by_score=`. When a score uses a
fact known on the index day itself (such as high-risk surgery when `TimeAtRisk(0, 30)` starts on day
`0`), opt in explicitly on that analysis with `allow_index_day=True`:

```python
import prognos as pg
from prognos.covariates import CohortPresence, Covariates, Window

surgery = pg.Problem(
    target=pg.Cohort(2001, name="Major non-cardiac surgery"),
    outcome=pg.Cohort(2002, name="Major cardiac event"),
    time_at_risk=pg.TimeAtRisk(0, 30),
)
covariates = Covariates(
    [
        CohortPresence(
            cohorts=[pg.Cohort(2100 + k, name=f"item {k}") for k in range(1, 6)],
            window=Window(None, -1),  # history before surgery day
            name="history",
        ),
        CohortPresence(
            cohorts=[pg.Cohort(2106, name="high-risk surgery")],
            window=Window(None, 0),  # property of the index surgery itself
            name="surgery",
            allow_index_day=True,
        ),
    ]
)
rcri = pg.Model.from_coefficients(
    surgery,
    covariates,
    coefficients={**{("history", 2100 + k): 1 for k in range(1, 6)}, "surgery": 1},
    risk_by_score={0: 0.004, 1: 0.009, 2: 0.07, 3: 0.11},
)
rcri.save("rcri_model")
```

### Coefficient key reference

Name every covariate analysis (`name=...`) so keys are unambiguous.

| Analysis type | Key format | Example |
|---|---|---|
| Single-column (`RiskScore`, `ConceptCounts`, 1-cohort `CohortPresence`) | `"<name>"` | `"surgery"` |
| `Concepts` / `Events` | `("<name>", concept_id)` | `("conditions", 4027663)` |
| Multi-cohort `CohortPresence` | `("<name>", cohort_id_or_name)` | `("history", 2101)` |
| `Demographics` | `("<name>", key)` | `("demographics", "age")`, `("demographics", "age:65-69")`, `("demographics", "sex:female")`, `("demographics", "sex:male")`, `("demographics", "month:1")`, `("demographics", "year:2020")`, `("demographics", "race:<id>")`, `("demographics", "ethnicity:<id>")` |
| `MeasurementValues` (numeric) | `("<name>", concept_id, unit_concept_id)` | `("bmi", 3038553, 9531)` (use `0` for unitless measurements; supports `defaults=`) |
| `MeasurementValues(as_range_groups=True)` | `("<name>", concept_id, unit_concept_id, range_label)` | `("labs", 3000963, 8718, "below")` (`"below"`, `"within"`, or `"above"`) |
