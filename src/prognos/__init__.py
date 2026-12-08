"""prognos: patient-level prediction on the OMOP Common Data Model.

Specifications say what to do, functions do it, and `develop` is those functions
called in order:

>>> import prognos as pg
>>> cdm = pg.eunomia()  # doctest: +SKIP
>>> problem = pg.Problem(
...     target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
... )
>>> result = pg.develop(problem, cdm)  # doctest: +SKIP

What a typical analysis needs is importable from ``prognos``: the specifications, the
functions, the artifacts and the built-in models. Five submodules are imported with the
package and hold the catalogues, extension points and typing definitions:
``prognos.covariates`` (covariate analyses), ``prognos.preprocessing`` (preprocessing
steps), ``prognos.models`` (the built-in models, also available here), ``prognos.extend``
(base classes for adding to them) and ``prognos.types`` (type aliases and secondary
types used in signatures). ``prognos.bridge.plp`` (R PatientLevelPrediction) and
``prognos.bridge.meds`` (Medical Event Data Standard, MEDS) are imported on their own.
"""

from __future__ import annotations

from prognos import covariates as covariates
from prognos import extend as extend
from prognos import models as models
from prognos import preprocessing as preprocessing
from prognos import types as types
from prognos._analysis import (
    Analysis,
    DevelopmentResult,
    ModelValidation,
    Study,
    StudyResult,
    check,
    collect,
    develop,
    run,
)
from prognos._data import Attrition, CovariateData, PredictionData, count_population, extract
from prognos._database import CdmDatabase, DataSource, connect, eunomia
from prognos._diagnostics import Diagnostics, diagnose
from prognos._errors import (
    CohortError,
    DatabaseError,
    DataError,
    MissingDependencyError,
    PrognosError,
    SpecError,
)
from prognos._evaluation import Evaluation, evaluate
from prognos._model import Model, Predictions, fit, predict
from prognos._prepared import prepare
from prognos._problem import Cohort, Problem, TimeAtRisk
from prognos._progress import _configure_package_logging, configure
from prognos._provenance import Provenance
from prognos._split import Partition, Split, split
from prognos._tuning import Choice, LogUniform, Tuning, Uniform
from prognos._validation import (
    PredictionRecalibration,
    Recalibration,
    ValidationResult,
    recalibrate,
    validate,
)
from prognos.covariates import Covariates
from prognos.models import (
    MLP,
    CoxRegression,
    LightGBM,
    LogisticRegression,
    ResNet,
    SklearnClassifier,
    SurvivalLightGBM,
    SurvivalXGBoost,
    Transformer,
    XGBoost,
)

_configure_package_logging()
del _configure_package_logging

__version__ = "0.1.0"

__all__ = [
    "MLP",
    "Analysis",
    "Attrition",
    "CdmDatabase",
    "Choice",
    "Cohort",
    "CohortError",
    "CovariateData",
    "Covariates",
    "CoxRegression",
    "DataError",
    "DataSource",
    "DatabaseError",
    "DevelopmentResult",
    "Diagnostics",
    "Evaluation",
    "LightGBM",
    "LogUniform",
    "LogisticRegression",
    "MissingDependencyError",
    "Model",
    "ModelValidation",
    "Partition",
    "PredictionData",
    "PredictionRecalibration",
    "Predictions",
    "Problem",
    "PrognosError",
    "Provenance",
    "Recalibration",
    "ResNet",
    "SklearnClassifier",
    "SpecError",
    "Split",
    "Study",
    "StudyResult",
    "SurvivalLightGBM",
    "SurvivalXGBoost",
    "TimeAtRisk",
    "Transformer",
    "Tuning",
    "Uniform",
    "ValidationResult",
    "XGBoost",
    "__version__",
    "check",
    "collect",
    "configure",
    "connect",
    "count_population",
    "develop",
    "diagnose",
    "eunomia",
    "evaluate",
    "extract",
    "fit",
    "predict",
    "prepare",
    "recalibrate",
    "run",
    "split",
    "validate",
]
