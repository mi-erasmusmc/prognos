# Classic OHDSI PLP studies in `prognos`

Most published OHDSI `PatientLevelPrediction` studies follow a small set of recurring designs:
multi-outcome benchmarks, disease-proxy scores, external validation of clinical risk scores,
long-horizon survival analyses, event-driven learning curves, and network migrations of existing R
study packages.

This guide translates six landmark OHDSI prediction studies (plus migrating an existing R
`modelDesign` JSON) into concise, self-contained `prognos` code matched as closely as possible to
each published protocol—explicitly flagging where legacy R `PatientLevelPrediction` settings differ
from `prognos`'s safer defaults.

!!! tip "Ready-to-run cohorts via `PredictionTaskCatalogue`"
    Studies 1–5 load the **verbatim published OHDSI Circe JSON cohorts** directly from
    [`PredictionTaskCatalogue`](https://egillax.github.io/PredictionTaskCatalogue/)
    (`classic_studies` namespace), so `prognos[cohorts]` generates them automatically on any OMOP
    CDM without manual ATLAS exports or a pre-populated `cohort` table:

    ```bash
    pip install "prognos[cohorts]" git+https://github.com/egillax/PredictionTaskCatalogue.git
    ```

    If your site already materialized these cohorts in its `cohort` table (or exported Circe JSON
    files locally), simply swap `.to_prognos()` for `pg.Cohort(cohort_id, name=...)` or
    `pg.Cohort.from_file("cohorts/...")`.

    Note that `classic_studies` preserves verbatim historical definitions for replication—including
    post-index target look-ahead criteria where the original publication had them (audited via
    `study.has_lookahead` on Reps 2018/2021 depression `#2788` and Reps 2020 AFib `#7540`/`#7996`;
    Seek COVER and Walters Dementia have `has_lookahead=False`). For zero-lookahead benchmarks, use
    `prediction_task_catalogue.get_tasks(...)`.

| Study | Pattern | Key `prognos` building blocks |
|---|---|---|
| **1. [Reps et al. (2018)](#1-multi-outcome-network-development-reps-et-al-2018)** | 1 target, 21 outcomes, LASSO across 4 databases (84 models) | `Study.grid`, `RemoveRareCovariates(min_count=...)`, target covariate cache reuse |
| **2. [Williams et al. (2022) — Seek COVER](#2-disease-proxy-and-clinical-scores-seek-cover-williams-et-al-2022)** | Flu-proxy development, 9-feature `COVER` scores, COVID-19 validation & recalibration | `Problem(end_date=...)`, `CohortPresence`, `Model.from_coefficients`, `ModelValidation(start_date=...)` |
| **3. [Reps et al. (2020) — Stroke in AFib](#3-validating-and-benchmarking-risk-scores-reps-et-al-2020)** | Network external validation of `CHADS₂` & `CHA₂DS₂-VASc` + paired comparison vs LASSO | `RiskScore`, `Model.from_coefficients(risk_by_score=...)`, `ModelValidation(recalibrate=...)`, `select_covariates` |
| **4. [Reps et al. (2021) — Loss to follow-up](#4-loss-to-follow-up-binary-vs-cox-reps-et-al-2021)** | 4-way loss-to-follow-up benchmark: binary rules vs. Cox survival | `incomplete_follow_up`, `CoxRegression`, `Split(split_date=...)`, `subgroups=("index_year", ...)` |
| **5. [John et al. (2022) — Dementia external validation](#5-external-validation-of-published-cox-scores-john-et-al-2022)** | Network external validation of published 5-year Cox scores (Walters' DRS) with BMI | `Model.from_coefficients(link="cox", ...)`, `MeasurementValues` keys + `defaults=` |
| **6. [John et al. (2022) — Learning curves](#6-event-driven-learning-curves-john-et-al-2022)** | "Do we need all data?" — LASSO outcome-budget learning curves | `Study.learning_curve(outcome_budgets=...)`, `ci="analytical"`, `detail="metrics_only"` |
| **7. [Migrating an R `modelDesign` JSON](#7-migrating-an-existing-r-modeldesign-json)** | Importing a published R `savePlpAnalysesJson` study into `prognos` | `prognos.bridge.plp.import_analyses`, `Problem(start_date=..., end_date=...)`, `BridgeReport` |

---

## 1. Multi-outcome network development (Reps et al., 2018)

**Paper:** Reps JM, Schuemie MJ, Suchard MA, Ryan PB, Rijnbeek PR. *Design and implementation of a
standardized framework to generate and evaluate patient-level prediction models using observational
healthcare data.* JAMIA, 2018; 25(8): 969–975.

**Design:** Among patients newly treated with antidepressants for major depressive disorder, predict
**21 clinical outcomes** over a 1-year time-at-risk (`1..365` days), requiring at least 365 days of
prior observation, excluding prior outcomes, dropping covariates recorded in fewer than 10 patients,
and fitting L1-regularized logistic regression (75/25 split, 3-fold CV) across four databases
(CCAE, Optum, MDCR, MDCD)—84 models in total—with external validation across sites.

```python
import prognos as pg
from prediction_task_catalogue import classic_studies as cs  # ty: ignore[import-not-found]
from prognos.preprocessing import Normalize, RemoveRareCovariates, RemoveRedundantCovariates

# Load verbatim OHDSI Circe JSON cohorts (target #2788 + all 21 outcomes);
# if pre-materialized in your cohort table, pass pg.Cohort(id, name=...) instead:
reps_2018 = cs.get_study("reps_2018_depression")
depression = reps_2018.target.to_prognos()
outcomes = [c.to_prognos() for c in reps_2018.outcomes.values()]

problems = [
    pg.Problem(
        target=depression,
        outcome=outcome,
        time_at_risk=pg.TimeAtRisk(1, 365),
        min_prior_observation=365,
        prior_outcome="exclude",
        incomplete_follow_up="drop_non_outcomes",  # exact Reps 2018 R PLP rule; prognos defaults to "keep"
        name=outcome.name,
    )
    for outcome in outcomes
]

# R FeatureExtraction defaults include day 0 when TAR starts at day 1:
covariates = pg.Covariates.default(end_day=0)

# Match the paper's "present in at least 10 patients" rare-feature filter
# (min_count=10 defaults min_fraction=0.0) plus R PLP redundancy removal and normalization:
min10_preprocess = [RemoveRareCovariates(min_count=10), RemoveRedundantCovariates(), Normalize()]

study = pg.Study.grid(
    name="reps_2018_depression",
    problems=problems,
    covariates={"fe_default": covariates},
    # Proof-of-concept 21 outcomes x 4 databases used L1 logistic regression;
    # add e.g. "gbm": pg.XGBoost() to replicate the paper's classifier comparison:
    estimators={"lasso": pg.LogisticRegression(penalty="lasso")},
    preprocessing=min10_preprocess,
    split=pg.Split(test_fraction=0.25, folds=3),
    min_cell_count=5,
)
print(f"Configured {len(study.analyses)} analyses across {len(problems)} outcomes.")
```

Run locally against an OMOP CDM (or save `study.save("reps_2018_study")` to send to sites via
`prognos run reps_2018_study --site site.toml --output out` — Circe JSON definitions travel inside
`study.json` automatically):

<!-- continues -->

```python
with pg.connect(
    "postgresql://analyst@dbserver:5432/cdm",
    cdm_schema="cdm",
    work_schema="scratch",
) as cdm:
    results = pg.run(study, cdm, output="reps_2018_out")
    print(results.compare("auroc"))
    results.export("reps_2018_site_a.zip")  # small-cell-suppressed shareable archive
```

Passing `output=` enables the on-disk extraction cache so `prognos` extracts the shared target
cohort's covariates once and reuses them across all 21 outcomes.

!!! note "Follow-up rule vs. legacy R PLP"
    Reps et al. (2018) used R `PatientLevelPrediction`'s original `includeAllOutcomes = TRUE,
    requireTimeAtRisk = TRUE` rule (`incomplete_follow_up="drop_non_outcomes"`), which drops
    non-outcomes lost to follow-up while keeping early outcomes and therefore biases predicted risk
    upward (shown later in Reps et al., 2021). For new studies, prefer `prognos`'s default
    `incomplete_follow_up="keep"` (or `CoxRegression` for long horizons).

---

## 2. Disease-proxy and clinical scores — Seek COVER (Williams et al., 2022)

**Paper & code:** Williams RD, Markus AF, Yang C, et al. *Seek COVER: using a disease proxy to
rapidly develop and validate a personalized risk calculator for COVID-19 outcomes in an
international network.* BMC Medical Research Methodology, 2022; 22: 35. Code:
`ohdsi-studies/Covid19PredictionStudies/CovidSimpleModels`.

**Design:** Early in the COVID-19 pandemic, historical patients presenting with influenza or
flu-like symptoms (`end_date="2019-12-31"`) served as a proxy cohort (`TimeAtRisk(0, 30)`,
`min_prior_observation=365`, `prior_outcome="keep"`, `incomplete_follow_up="keep"`) to develop
three 30-day risk models—hospitalization with pneumonia (`COVER-H`), ICU/death (`COVER-I`), and
fatality (`COVER-F`). The paper trained L1-regularized logistic regression (75/25 split, 3-fold CV)
comparing (1) a full 31,917-feature conditions/drugs model, (2) an age/sex baseline, and (3) a
parsimonious 9-feature score (`age` in 5-year groups, `sex`, and 7 prior comorbidity cohorts) whose
integer points scale directly to log-odds (`points / 10`), then externally validated and
recalibrated those scores on 2020 COVID-19 cohorts.

In R this required custom SQL and manual covariate ID offsets (`5456`, `13003`, …). In `prognos`,
`to_prognos_presence()` builds the named 7-cohort `CohortPresence` analysis directly from the
verbatim `CovidSimpleModels` Circe JSONs:

```python
import dataclasses
import prognos as pg
from prediction_task_catalogue import classic_studies as cs  # ty: ignore[import-not-found]
from prognos.covariates import Concepts, Covariates, Demographics, Window

cover = cs.get_study("seek_cover_2022")
flu_proxy = cover.targets["flu_proxy"].to_prognos()
covid_target = cover.targets["covid_outpatient"].to_prognos()
hosp_pneumonia = cover.outcomes["hosp_pneumonia"].to_prognos()
# 7 comorbidity Circe JSON cohorts (Hypertension..Cancer), Window(None, -1), name="comorbidities":
comorbidities = cover.predictor_groups["comorbidities"].to_prognos_presence()

cover_covariates = Covariates(
    [Demographics(age="five_year_groups", sex=True, name="demo"), comorbidities]
)

# Undated base clinical problem; restrict calendar accrual only on the pre-pandemic proxy:
cover_problem = pg.Problem(
    target=flu_proxy,
    outcome=hosp_pneumonia,
    time_at_risk=pg.TimeAtRisk(0, 30),
    first_entry_only=False,  # CovidSimpleModels allows repeat visits (>=60d symptom-free in cohort)
    min_prior_observation=365,
    prior_outcome="keep",
    incomplete_follow_up="keep",
    name="cover_h",
)
proxy_problem = dataclasses.replace(
    cover_problem,
    end_date="2019-12-31",  # historical pre-pandemic influenza proxy
    name="cover_h_proxy",
)

# 1. Proxy development study comparing full LASSO, age/sex, and 9-feature COVER:
dev_study = pg.Study.grid(
    name="seek_cover_development",
    problems=[proxy_problem],
    covariates={
        "full_conditions_drugs": Covariates(
            [
                Demographics(age="five_year_groups", sex=True),
                Concepts("condition", window=Window(None, -1)),
                Concepts("drug", window=Window(None, -1)),
            ]
        ),
        "age_sex": Covariates([Demographics(age="five_year_groups", sex=True)]),
        "cover_9": cover_covariates,
    },
    estimators={"lasso": pg.LogisticRegression(penalty="lasso")},
    split=pg.Split(test_fraction=0.25, folds=3),
)

# 2. Exact published COVER-H score (SevereAtOutpatientVisit.csv; log-odds = points / 10).
# Ages outside 15-94 receive 0 age points unless restricted by the target cohort definition:
cover_h_points = {
    ("comorbidities", "Hypertension"): 3,
    ("comorbidities", "Heart disease"): 4,
    ("comorbidities", "Kidney disease"): 2,
    ("comorbidities", "Diabetes"): 3,
    ("comorbidities", "Hyperlipidemia"): -3,
    ("comorbidities", "COPD"): 6,
    ("comorbidities", "Cancer"): 2,
    ("demo", "sex:male"): 3,
    ("demo", "age:15-19"): -7,
    ("demo", "age:20-24"): -4,
    ("demo", "age:25-29"): -2,
    ("demo", "age:30-34"): -2,
    ("demo", "age:35-39"): 0,  # reference bin (filtered out of non-zero importance)
    ("demo", "age:40-44"): 3,
    ("demo", "age:45-49"): 6,
    ("demo", "age:50-54"): 9,
    ("demo", "age:55-59"): 13,
    ("demo", "age:60-64"): 15,
    ("demo", "age:65-69"): 19,
    ("demo", "age:70-74"): 20,
    ("demo", "age:75-79"): 23,
    ("demo", "age:80-84"): 24,
    ("demo", "age:85-89"): 27,
    ("demo", "age:90-94"): 25,
}
cover_h = pg.Model.from_coefficients(
    cover_problem,
    cover_covariates,
    coefficients={k: v / 10.0 for k, v in cover_h_points.items()},
    intercept=-50 / 10.0,
    link="logistic",
)

# 3. External validation & recalibration on 2020 COVID-19 across sites:
covid_validation = pg.Study(
    name="seek_cover_covid_validation",
    validations=[
        pg.ModelValidation(
            model=cover_h,
            target=covid_target,
            outcome=hosp_pneumonia,
            start_date="2020-01-01",
            recalibrate="slope",
            name="COVER-H on COVID-19",
        )
    ],
    min_cell_count=10,
)
assert cover_h.importance is not None
print(f"COVER-H has {cover_h.importance.num_rows} non-zero terms; ready to validate.")
```

Execute proxy development on a historical CDM and validate `COVER-H` on 2020 COVID-19 (sites with
pre-materialized local cohorts can override any cohort ID via `cohorts=` or `site.toml` — `prognos`
keeps the model's covariate identities intact automatically):

<!-- continues -->

```python
with pg.connect(
    "postgresql://analyst@dbserver:5432/cdm", cdm_schema="cdm", work_schema="scratch"
) as cdm:
    # Run the 3-way proxy comparison (full LASSO vs age/sex vs 9-feature COVER):
    dev_results = pg.run(dev_study, cdm, output="seek_cover_dev")
    print(dev_results.compare("auroc"))

    # Externally validate and recalibrate the published COVER-H score on 2020 COVID-19:
    val_results = pg.run(covid_validation, cdm, output="seek_cover_covid")
    print(val_results.compare("auroc"))
    print(val_results.compare("calibration_slope", label="recalibrated"))
```

`pg.validate`, `pg.predict`, and `ModelValidation` never inherit a model's historical development
`start_date` / `end_date` automatically, so models trained on pre-2020 proxy data can be validated
directly on 2020+ cohorts (pass `start_date=` / `end_date=` on `ModelValidation` or `problem=` on
`pg.validate` whenever you want to bound a site's evaluation period).

---

## 3. Validating and benchmarking risk scores (Reps et al., 2020)

**Paper & code:** Reps JM, Williams RD, You SC, et al. *Feasibility and evaluation of a
large-scale external validation approach for patient-level prediction in an international data
network: validation of models predicting stroke in female patients newly diagnosed with atrial
fibrillation.* BMC Medical Research Methodology, 2020; 20: 102. Code:
`ohdsi-studies/ExistingStrokeRiskExternalValidation`.

**Design:** Externally validate five published stroke risk models—including `CHADS₂` (Gage et al.,
*JAMA* 2001) and `CHA₂DS₂-VASc` (Lip et al., *Chest* 2010)—in female patients newly diagnosed with
atrial fibrillation (`TimeAtRisk(1, 365)`, `min_prior_observation=365`, `prior_outcome="exclude"`)
across international OMOP databases, with linear recalibration (`recalibrate="slope"`).

### Network external validation of `CHADS₂` and `CHA₂DS₂-VASc`

Both `CHADS₂` and `CHA₂DS₂-VASc` are built into `prognos.covariates.RiskScore` and package directly
into one network validation `Study`:

```python
import prognos as pg
from prediction_task_catalogue import classic_studies as cs  # ty: ignore[import-not-found]
from prognos.covariates import Covariates, RiskScore

afib = cs.get_study("reps_2020_afib_stroke")
afib_stroke = pg.Problem(
    target=afib.targets["female_afib"].to_prognos(),  # #7540 (or female_afib_65plus #7996)
    outcome=afib.outcome.to_prognos(),  # #7464 ischemic/hemorrhagic stroke
    time_at_risk=pg.TimeAtRisk(1, 365),
    first_entry_only=False,  # target cohort 7540 already enforces initial AFib diagnosis
    min_prior_observation=365,
    prior_outcome="exclude",
    incomplete_follow_up="drop_non_outcomes",  # exact R study setting; prognos defaults to "keep"
    name="afib_stroke_1y",
)

# Gage et al. (2001) 1-year stroke risk by CHADS2 score.
# (R PredictionComparison fit glm(y ~ score) directly; risk_by_score + recalibrate="slope"
# evaluates both published uncalibrated 1-year risks and site-recalibrated risks.)
chads2 = pg.Model.from_coefficients(
    afib_stroke,
    Covariates([RiskScore("chads2", name="chads2")]),
    coefficients={"chads2": 1.0},
    risk_by_score={0: 0.019, 1: 0.028, 2: 0.040, 3: 0.059, 4: 0.085, 5: 0.125, 6: 0.182},
)

# Published 1-year stroke risk by CHA2DS2-VASc score:
cha2ds2_vasc = pg.Model.from_coefficients(
    afib_stroke,
    Covariates([RiskScore("cha2ds2_vasc", name="cha2ds2_vasc")]),
    coefficients={"cha2ds2_vasc": 1.0},
    risk_by_score={
        0: 0.002,
        1: 0.006,
        2: 0.022,
        3: 0.032,
        4: 0.048,
        5: 0.072,
        6: 0.097,
        7: 0.112,
        8: 0.108,
        9: 0.122,
    },
)

study = pg.Study(
    name="reps_2020_stroke_validation",
    validations=[
        pg.ModelValidation(model=chads2, recalibrate="slope", name="CHADS2"),
        pg.ModelValidation(model=cha2ds2_vasc, recalibrate="slope", name="CHA2DS2-VASc"),
    ],
    min_cell_count=10,
)
print(f"Configured {len(study.validations)} published stroke score validations.")
```

Save the study to ship to international sites, or execute locally and inspect both uncalibrated and
recalibrated performance:

<!-- continues -->

```python
study.save("reps_2020_stroke_study")  # send to sites; each site runs `prognos run`

with pg.connect(
    "postgresql://analyst@dbserver:5432/cdm", cdm_schema="cdm", work_schema="scratch"
) as cdm:
    results = pg.run(study, cdm, output="reps_2020_out")
    print(results.compare("auroc"))
    print(results.compare("calibration_slope", label="recalibrated"))
    results.report("reps_2020_stroke_report.html")
```

### Benchmarking against a newly developed LASSO model on the exact same test split (Eunomia)

To run new development analyses alongside published-score validations in one network study, pass
`validations=[...]` directly to `pg.Study.grid(...)`. When instead you want a strictly **paired
head-to-head comparison on the exact same held-out test rows** (without leaking the competing risk
score into the data-driven model), extract once with a superset of covariates and project each
comparator down zero-copy with `PredictionData.select_covariates`. Below is a runnable Eunomia
stand-in (using Celecoxib → GI bleed and an illustrative `risk_by_score` lookup):

```python
import prognos as pg
from prognos.covariates import Covariates, RiskScore

with pg.eunomia() as cdm:
    # Runnable Eunomia stand-in for the AFib -> stroke cohorts above:
    problem = pg.Problem(
        target=pg.Cohort(1, name="Celecoxib"),
        outcome=pg.Cohort(3, name="GI bleed"),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )
    default_covs = Covariates.default()
    score_covs = Covariates([RiskScore("cha2ds2_vasc", name="cha2ds2_vasc")])
    superset = default_covs.add(RiskScore("cha2ds2_vasc", name="cha2ds2_vasc"))

    data = pg.extract(problem, cdm, covariates=superset)
    part = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=0)

    # 1. Project out the competing risk score, then fit LASSO on the training folds:
    lasso_data = data.select_covariates(default_covs)
    lasso = pg.fit(pg.LogisticRegression(), lasso_data, part, seed=0)
    lasso_eval = pg.evaluate(
        pg.predict(lasso, lasso_data, rows=part.test, label="test"), bootstrap_samples=0
    )

    # 2. Evaluate the published score on the exact same test rows (zero re-extraction):
    score_model = pg.Model.from_coefficients(
        problem,
        score_covs,
        coefficients={"cha2ds2_vasc": 1.0},
        risk_by_score={
            0: 0.01,
            1: 0.02,
            2: 0.05,
            3: 0.10,
            4: 0.15,
            5: 0.20,
            6: 0.25,
            7: 0.30,
            8: 0.35,
            9: 0.40,
        },
    )
    score_data = data.select_covariates(score_model.covariates)
    score_eval = pg.evaluate(
        pg.predict(score_model, score_data, rows=part.test, label="test"), bootstrap_samples=0
    )

    print(
        f"Paired test AUROC — LASSO: {lasso_eval.metric('auroc').value:.3f}, "
        f"score: {score_eval.metric('auroc').value:.3f}"
    )
```

---

## 4. Loss to follow-up: binary vs. Cox (Reps et al., 2021)

**Paper:** Reps JM, Rijnbeek P, Cuthbert A, Ryan PB, Pratt N, Schuemie M. *An empirical analysis
of dealing with patients who are lost to follow-up when developing prognostic models using a cohort
design.* BMC Medical Informatics and Decision Making, 2021; 21: 43.

**Design:** In pharmaceutically treated depression predicting **nausea** over a 3-year
time-at-risk (`1..1095` days, `min_prior_observation=365`, `prior_outcome="exclude"`, 75/25 random
split, 3-fold CV), compare four strategies directly:

1. LASSO logistic regression keeping everyone lost to follow-up (`incomplete_follow_up="keep"`).
2. LASSO logistic regression dropping everyone lost to follow-up (`incomplete_follow_up="drop"`).
3. LASSO logistic regression dropping only lost-to-follow-up non-outcomes (`"drop_non_outcomes"`).
4. LASSO Cox proportional hazards (`CoxRegression`, which requires `incomplete_follow_up="keep"`).

Because `CoxRegression` intentionally rejects non-`"keep"` follow-up rules (and binary models
reject multi-horizon `horizons=`), build the 4-way comparison as an explicit `Study(analyses=[...])`:

```python
import prognos as pg
from prediction_task_catalogue import classic_studies as cs  # ty: ignore[import-not-found]
from prognos.types import FollowUpRule

ltfu = cs.get_study("reps_2021_ltfu_nausea")
target, outcome = ltfu.target.to_prognos(), ltfu.outcome.to_prognos()  # #2788 -> #2823


def problem_with(rule: FollowUpRule) -> pg.Problem:
    return pg.Problem(
        target=target,
        outcome=outcome,
        time_at_risk=pg.TimeAtRisk(1, 1095),
        min_prior_observation=365,
        prior_outcome="exclude",
        incomplete_follow_up=rule,
        name=f"nausea_3y_{rule}",
    )


covariates = pg.Covariates.default(end_day=0)  # matches R PLP endDays=0; default is -1
split = pg.Split(test_fraction=0.25, folds=3)
binary_rules: tuple[FollowUpRule, ...] = ("keep", "drop", "drop_non_outcomes")

ltfu_study = pg.Study(
    name="reps_2021_loss_to_followup",
    analyses=[
        *[
            pg.Analysis(
                problem=problem_with(rule),
                covariates=covariates,
                estimator=pg.LogisticRegression(penalty="lasso"),
                split=split,
                name=f"lasso_logistic_{rule}",
            )
            for rule in binary_rules
        ],
        pg.Analysis(
            problem=problem_with("keep"),
            covariates=covariates,
            estimator=pg.CoxRegression(penalty="lasso"),
            horizons=[1095],
            split=split,
            name="lasso_cox_keep",
        ),
    ],
)
print([a.name for a in ltfu_study.analyses])
```

Execute all four strategies in one call (extracting the target cohort covariates once and reusing
them across all four analyses) and compare discrimination and calibration across rules:

<!-- continues -->

```python
with pg.connect(
    "postgresql://analyst@dbserver:5432/cdm", cdm_schema="cdm", work_schema="scratch"
) as cdm:
    results = pg.run(ltfu_study, cdm, output="reps_2021_out")
    print(results.compare("auroc"))  # binary models
    print(results.compare("c_index_uno", horizon=1095))  # Cox survival model at 3 years
    print(results.compare("observed_expected_ratio"))
```

!!! tip "Adding temporal validation and calendar-drift auditing"
    To evaluate temporal stability across calendar years on any `Analysis` or `Study.grid`, pass
    `split=pg.Split(method="temporal", split_date="2020-01-01", folds=3)` and
    `subgroups=("sex", "age_group", "index_year")`. Note that `gap_days` defaults to
    `time_at_risk.end` (preventing temporal outcome leakage across `split_date`), so ensure your
    CDM has enough pre-gap history before `split_date` (or pass an explicit `gap_days=`).

---

## 5. External validation of published Cox scores (John et al., 2022)

**Papers & code:** John LH, Kors JA, Fridgeirsson EA, Reps JM, Rijnbeek PR. *External validation
of existing dementia prediction models on observational health data.* BMC Medical Research
Methodology, 2022; 22: 311 (`mi-erasmusmc/EmcDementiaModelValidation`), externally validating
published dementia scores including Walters K, Hardoon S, Petersen I, et al. *Predicting dementia
risk in primary care: development and validation of the Dementia Risk Score using routinely
collected data.* BMC Medicine, 2016; 14: 6 (`EmcWaltersDementiaModel`).

**Design:** Replicate and externally validate published 5-year Cox survival models across
administrative claims and EHR databases—handling continuous measurements such as BMI
(`measurement_concept_id = 3038553`, `unit_concept_id = 9531` kg/m²), missing predictors across
heterogeneous observational sites, and a 5-year baseline survival `S₀(1825) = 0.9969` (cumulative
baseline hazard `H₀(1825) = -ln(0.9969)`).

Pass a 3-tuple `(analysis_name, concept_id, unit_concept_id)` for numeric `MeasurementValues`
(or a 4-tuple with `"below" | "within" | "above"` when `as_range_groups=True`), and supply
published reference values in `defaults=` so patients with no recorded measurement receive the
reference value instead of `0` while recorded zeros stay intact. Below is the complete linear part
of `EmcWaltersDementiaModel` (`WaltersJsonCreation.R`), with all 11 Circe JSON cohorts (target
`#18210`, outcome `#7414`, and 9 predictors across `history_any`, `history_1y`, and `smoking_5y`)
loaded directly from `PredictionTaskCatalogue`; only the two quadratic terms (`age²`, `BMI²`) need
a custom `CovariateAnalysis`:

```python
import math
import prognos as pg
from prediction_task_catalogue import classic_studies as cs  # ty: ignore[import-not-found]
from prognos.covariates import Covariates, Demographics, MeasurementValues, Window

walters = cs.get_study("john_2022_walters_dementia")
dementia_5y = pg.Problem(
    target=walters.target.to_prognos(),  # #18210 primary care patients aged 60-79
    outcome=walters.outcome.to_prognos(),  # #7414 incident dementia
    time_at_risk=pg.TimeAtRisk(1, 1825),
    first_entry_only=False,
    min_prior_observation=365,
    prior_outcome="keep",  # prior dementia is excluded inside target cohort 18210
    incomplete_follow_up="keep",
)

# predictor_groups yields [history_any (None..0), history_1y (-365..0), smoking_5y (-1825..0)]:
covariates = Covariates(
    [
        Demographics(age="years", sex=True, name="demo"),
        MeasurementValues(window=Window(-365, 0), include_concepts=[3038553], name="bmi"),
        *(g.to_prognos_presence() for g in walters.predictor_groups.values()),
    ]
)

# All 12 linear predictors of EmcWaltersDementiaModel (WaltersJsonCreation.R), centered around
# mean age (65.608 y) and mean BMI (27.501 kg/m^2) via intercept=. Defaulting unrecorded BMI to
# 27.501 makes missing BMI contribute 0 to the centered term, matching the R package:
walters_cox = pg.Model.from_coefficients(
    dementia_5y,
    covariates,
    intercept=-(0.20921 * 65.608 - 0.0616 * 27.501),
    coefficients={
        ("demo", "age"): 0.20921,
        ("demo", "sex:female"): 0.12854,
        ("bmi", 3038553, 9531): -0.0616,  # BMI in kg/m^2 (use unit 0 if ETL stores BMI unitless)
        ("history_any", "History of alcohol problems"): 0.443535,
        ("history_any", "History of diabetes"): 0.286701,
        ("history_any", "Stroke"): 0.577207,
        ("history_any", "Atrial fibrillation"): 0.220728,
        ("history_1y", "Depression"): 0.833612,
        ("history_1y", "Current aspirin use"): 0.252833,
        ("history_1y", "Social deprivation"): 0.225529,
        ("smoking_5y", "Smoking status past"): -0.06792,
        ("smoking_5y", "Smoking status current"): -0.08657,
    },
    defaults={("bmi", 3038553, 9531): 27.501},
    link="cox",
    baseline_hazard={1825: -math.log(0.9969)},
    horizons=[1825],
)
assert walters_cox.importance is not None
print(f"Walters Cox model built with {walters_cox.importance.num_rows} linear predictors.")
```

Validate directly against an OMOP CDM, inspect covariate coverage (to verify BMI unit matching and
missingness across sites), recalibrate, and generate a TRIPOD+AI validation report:

<!-- continues -->

```python
with pg.connect(
    "postgresql://analyst@dbserver:5432/cdm", cdm_schema="cdm", work_schema="scratch"
) as cdm:
    val = pg.validate(walters_cox, cdm, horizons=[1825])
    print(val.evaluation)
    print(val.coverage)  # verify BMI coverage & check for missing predictors
    recal = pg.recalibrate(val, method="slope")
    val.report("walters_validation.html")
```

!!! note "Check `unit_concept_id` in your OMOP ETL"
    Many OMOP CDMs store BMI (`3038553`) with `unit_concept_id = 0` (or `NULL`, which `prognos`
    normalizes to `0`) rather than `9531` (`kg/m²`). Verify the unit concept used in your site's
    `measurement` table before validating—a mismatched unit treats every patient's BMI as
    unrecorded and silently falls back to `defaults`.

!!! tip "Polynomials and interaction terms"
    Scores that require nonlinear transforms (such as Walters' `age² = -0.00339 * (age - 65.608)²`
    and `BMI² = 0.002508 * (BMI - 27.501)²`) or explicit age interactions (such as `COPD × Age` in
    the COVID Vulnerability Index) can define a small custom `prognos.extend.CovariateAnalysis`
    subclass computing those derived columns in SQL and reference them by `(analysis_name, key)` in
    `Model.from_coefficients`—see [Extending prognos](extending.md).

---

## 6. Event-driven learning curves (John et al., 2022)

**Paper & code:** John LH, Kors JA, Reps JM, Ryan PB, Rijnbeek PR. *Logistic regression models for
patient-level prediction based on massive observational data: Do we need all data?* International
Journal of Medical Informatics, 2022; 163: 104762. See also `PatientLevelPrediction`'s
`CreatingLearningCurves` vignette and `mi-erasmusmc/LearningCurvesIndividualInstability`.

**Design:** Measure how L1-regularized (LASSO) logistic regression discrimination plateaus as
training **outcome events** grow, keeping one fixed held-out test set and true outcome prevalence
intact across budgets and repeated random subsampling orderings.

```python
import prognos as pg

with pg.eunomia() as cdm:
    problem = pg.Problem(
        target=pg.Cohort(1, name="Celecoxib"),
        outcome=pg.Cohort(3, name="GI bleed"),
        time_at_risk=pg.TimeAtRisk(1, 365),
        name="gi_bleed_1y",
    )

    # On large CDMs use e.g. outcome_budgets=[100, 250, 500, 1000, 2500, 5000, 10000], orderings=5:
    lc_study = pg.Study.learning_curve(
        name="john_2022_learning_curve",
        problems=[problem],
        estimators={"lasso": pg.LogisticRegression(penalty="lasso")},
        outcome_budgets=[50, 100, 200],
        orderings=2,
        split=pg.Split(test_fraction=0.25, folds=3),
        ci="analytical",
        detail="metrics_only",
    )
    results = pg.run(lc_study, cdm)
    print(results.compare("auroc").select(["analysis", "value", "lower", "upper"]))
```

`Study.learning_curve` extracts the database once, shares a single fixed `PreparedTestSet` across
all budgets and orderings, and (when comparing multiple estimators) reuses one `PreparedSplit` per
`(budget, ordering)` slice across estimators. See
[Studies & large-scale benchmarks](studies.md#large-scale-learning-curves-parquet-ledger) for
Parquet `LedgerStorage` and Slurm sharding.

---

## 7. Migrating an existing R `modelDesign` JSON

When migrating an existing OHDSI StudyPackage or `PlpBenchmarks` study exported via
`PatientLevelPrediction::savePlpAnalysesJson`, `plp.import_analyses` translates the R designs into
`pg.Analysis` objects—including `studyStartDate` / `studyEndDate` calendar bounds—and reports
every mapped and unmapped setting in a `BridgeReport`:

```python
import json
import tempfile
from pathlib import Path
import prognos as pg
from prognos.bridge import plp

r_design = [
    {
        "targetId": 1,
        "outcomeId": 3,
        "restrictPlpDataSettings": {
            "studyStartDate": "20100101",
            "studyEndDate": "20191231",
            "firstExposureOnly": True,
            "washoutPeriod": 365,
            "sampleSize": None,
        },
        "populationSettings": {
            "binary": True,
            "includeAllOutcomes": True,
            "firstExposureOnly": True,
            "washoutPeriod": 365,
            "removeSubjectsWithPriorOutcome": True,
            "priorOutcomeLookback": 99999,
            "requireTimeAtRisk": True,
            "minTimeAtRisk": 364,
            "riskWindowStart": 1,
            "startAnchor": "cohort start",
            "riskWindowEnd": 365,
            "endAnchor": "cohort start",
        },
        "covariateSettings": {
            "DemographicsGender": True,
            "DemographicsAgeGroup": True,
            "ConditionGroupEraLongTerm": True,
            "DrugGroupEraLongTerm": True,
            "CharlsonIndex": True,
            "longTermStartDays": -365,
            "endDays": 0,
        },
        "splitSettings": {
            "test": 0.25,
            "nfold": 3,
            "seed": 42,
            "attr_fun": "randomSplitter",
        },
        "preprocessSettings": {
            "minFraction": 0.001,
            "normalize": True,
            "removeRedundancy": True,
        },
        "modelSettings": {
            "fitFunction": "fitCyclopsModel",
            "param": {"priorParams": {"priorType": "laplace"}},
            "settings": {"cyclopsModelType": "logistic"},
        },
    }
]

with tempfile.TemporaryDirectory() as tmp:
    design_file = Path(tmp) / "modelDesignList.json"
    design_file.write_text(json.dumps(r_design), encoding="utf-8")

    analyses, report = plp.import_analyses(design_file, strict=True)
    print(report)

    migrated = pg.Study(name="migrated_ohdsi_study", analyses=analyses)
    print(
        f"Imported {len(migrated.analyses)} analysis "
        f"(seed={analyses[0].seed}, "
        f"dates={analyses[0].problem.start_date}..{analyses[0].problem.end_date})."
    )
```

Once imported, execute `migrated` identically to any native `prognos` study:

<!-- continues -->

```python
with pg.connect(
    "postgresql://analyst@dbserver:5432/cdm", cdm_schema="cdm", cohort_schema="results"
) as cdm:
    results = pg.run(migrated, cdm, output="migrated_out")
    print(results.compare("auroc"))
```

See the [R PatientLevelPrediction bridge guide](plp-bridge.md) for importing/exporting fitted
models, running parity checks on shared R Parquet exports, and writing results back to the OHDSI
Prediction Viewer SQLite schema.
