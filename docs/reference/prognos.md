# `prognos`

Top-level specifications, pipeline functions, database connections, result artifacts, and exceptions.

Built-in estimators (`LogisticRegression`, `CoxRegression`, `LightGBM`, `XGBoost`, `MLP`, `ResNet`, `Transformer`, `SklearnClassifier`) and `Covariates` are also re-exported directly on `prognos` and documented in [`prognos.models`](models.md) and [`prognos.covariates`](covariates.md).

## Pipeline functions

::: prognos
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - develop
        - validate
        - recalibrate
        - extract
        - count_population
        - split
        - prepare
        - fit
        - predict
        - evaluate
        - diagnose

## Study & network functions

::: prognos
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - check
        - run
        - collect

## Database & configuration

::: prognos
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - connect
        - eunomia
        - configure
        - CdmDatabase
        - DataSource

## Problem & pipeline specifications

::: prognos
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - Cohort
        - TimeAtRisk
        - Problem
        - Split
        - Tuning
        - Uniform
        - LogUniform
        - Choice

## Study specifications

::: prognos
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - Analysis
        - ModelValidation
        - Study

## Data & results

::: prognos
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - Attrition
        - CovariateData
        - PredictionData
        - Partition
        - Model
        - Predictions
        - Evaluation
        - Diagnostics
        - DevelopmentResult
        - ValidationResult
        - Recalibration
        - PredictionRecalibration
        - StudyResult
        - Provenance

## Exceptions

::: prognos
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - PrognosError
        - SpecError
        - DatabaseError
        - CohortError
        - DataError
        - MissingDependencyError
