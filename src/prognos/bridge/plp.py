"""Bridge to R PatientLevelPrediction: results for its viewers, and models where feasible.

This module is one-way in spirit: prognos is not shaped by R PatientLevelPrediction, and
what cannot be expressed on the other side is reported, not approximated. It needs no
extra beyond prognos itself; `export_results` uses Python's own `sqlite3`.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

from prognos._analysis import Analysis, DevelopmentResult, StudyResult
from prognos._data import PredictionData
from prognos._model import Model
from prognos._problem import Problem
from prognos._split import Partition
from prognos._validation import ValidationResult
from prognos.bridge._data import (
    import_plp_analyses,
    import_plp_analysis,
    import_plp_data,
    import_plp_partition,
)
from prognos.bridge._models import export_plp_model, import_plp_model
from prognos.bridge._sqlite import export_results_sqlite

__all__ = [
    "BridgeReport",
    "export_model",
    "export_results",
    "import_analyses",
    "import_analysis",
    "import_data",
    "import_model",
    "import_partition",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class BridgeReport:
    """What a bridge operation carried across and what it could not.

    Attributes:
        transferred: What was written or read, one line each.
        dropped: What has no place on the other side, one line each. For example,
            survival metrics and decision curves have no table in the R results schema.
    """

    transferred: Sequence[str]
    dropped: Sequence[str]

    def __str__(self) -> str:
        """Return a readable summary of transferred and dropped items."""
        lines = [f"BridgeReport: {len(self.transferred)} transferred, {len(self.dropped)} dropped"]
        if self.transferred:
            lines.append("Transferred:")
            lines.extend(f"  + {item}" for item in self.transferred)
        if self.dropped:
            lines.append("Dropped:")
            lines.extend(f"  - {item}" for item in self.dropped)
        return "\n".join(lines)


def export_results(
    results: DevelopmentResult
    | ValidationResult
    | StudyResult
    | Sequence[DevelopmentResult | ValidationResult],
    path: str | os.PathLike[str],
    *,
    min_cell_count: int = 5,
    table_prefix: str = "plp_",
) -> BridgeReport:
    """Write results as a SQLite database in the R PatientLevelPrediction results schema.

    The file can be opened by the OHDSI prediction viewer. prognos writes its own
    database and does not add to one written by R. For a `Recalibration`, pass
    `recalibration.validation` (recalibration adjustments have no table in R's results
    schema and are noted in `report.dropped`).

    Args:
        results: One result, a study result, or a sequence of results to write
            together.
        path: The SQLite file to create.
        min_cell_count: Counts below this are suppressed.
        table_prefix: The table name prefix the viewer expects.

    Returns:
        A report of what was written and what was dropped.
    """
    transferred, dropped = export_results_sqlite(
        results, path, min_cell_count=min_cell_count, table_prefix=table_prefix
    )
    return BridgeReport(transferred=transferred, dropped=dropped)


def import_model(path: str | os.PathLike[str]) -> tuple[Model, BridgeReport]:
    """Read a model folder written by R PatientLevelPrediction's `savePlpModel`.

    Works for regression models fitted by Cyclops (logistic and Cox) and for models
    made with `createGlmModel`. Models that name R or Python code cannot be imported.
    The model's covariates are translated to prognos analyses where an equivalent
    exists (`Demographics`, `Concepts`, `ConceptCounts`, `MeasurementValues`,
    `RiskScore` for `charlson`/`chads2`/`cha2ds2_vasc`/`dcsi`, and `CohortPresence`);
    covariates without one are listed in the report.

    Args:
        path: The folder written by `savePlpModel` (not by `savePlpResult`).

    Returns:
        The model and a report.

    Raises:
        DataError: If the model type cannot be represented.
    """
    model, transferred, dropped = import_plp_model(path)
    return model, BridgeReport(transferred=transferred, dropped=dropped)


def export_model(model: Model, path: str | os.PathLike[str]) -> BridgeReport:
    """Write a regression model as an R PatientLevelPrediction model folder.

    Supports `LogisticRegression`, `CoxRegression`, and linear/logistic/Cox models built
    with `Model.from_coefficients` (logistic recalibration adjustments are folded into
    the intercept and coefficients). R FeatureExtraction can produce `Demographics`,
    `Concepts`, `ConceptCounts` (except `device`), `MeasurementValues(aggregate="last")`,
    and `RiskScore` (`charlson`, `chads2`, `cha2ds2_vasc`, `dcsi`), which covers
    `Covariates.default()`. It cannot produce `Events`, `CohortPresence`, active
    `Impute()` or `Normalize(method="robust")` preprocessing, points-score models, or
    custom analyses.

    Args:
        model: A logistic or Cox regression model.
        path: The folder to create.

    Returns:
        A report of what was written and what was dropped.

    Raises:
        DataError: If the model is not a regression model, uses unsupported
            preprocessing, or uses covariates that R FeatureExtraction cannot produce.
    """
    transferred, dropped = export_plp_model(model, path)
    return BridgeReport(transferred=transferred, dropped=dropped)


def import_data(
    path: str | os.PathLike[str], problem: Problem
) -> tuple[PredictionData, BridgeReport]:
    """Read covariates and cohorts exported from R as Parquet, and label them.

    The directory holds these Parquet files, with R's column names:

    - `plpdata_cohorts.parquet`: `rowId`, `subjectId`, `cohortStartDate`,
      `daysFromObsStart`, `daysToCohortEnd`, `daysToObsEnd`, and age and gender.
    - `plpdata_outcomes.parquet`: `rowId`, `outcomeId`, `daysToEvent`.
    - `covariates.parquet`: `rowId`, `covariateId`, `covariateValue`.
    - `covariate_ref.parquet`: `covariateId`, `covariateName`, `analysisId`,
      `conceptId`.
    - `analysis_ref.parquet`: `analysisId`, `analysisName`, `domainId`, `startDay`,
      `endDay`, `isBinary`, `missingMeansZero`.

    R's `rowId` becomes `row_id` unchanged, and `subjectId` becomes `person_id`. The
    population rules of `problem` are applied in prognos.

    The data's covariate specification is a `Covariates` whose analyses match the
    FeatureExtraction analyses found in `analysis_ref` where an equivalent exists (so
    data exported with FeatureExtraction's defaults has `Covariates.default(end_day=0)`);
    analyses without one are listed in the report, and a model that uses them cannot
    predict on this data.

    Args:
        path: The directory with the Parquet files.
        problem: The problem to label the population for.

    Returns:
        The labelled data and a report.

    Raises:
        DataError: If a file or a column is missing.
    """
    data, transferred, dropped = import_plp_data(path, problem)
    return data, BridgeReport(transferred=transferred, dropped=dropped)


def import_partition(
    path: str | os.PathLike[str],
    *,
    data: PredictionData | None = None,
) -> Partition:
    """Read a test and fold assignment made by R PatientLevelPrediction.

    Args:
        path: A Parquet file with one row per `rowId` and R's `index` column:
            `-1` for the test set, `1` to `k` for the training folds, `0` for unused
            rows. They become `"test"`, `"fold_0"` to `"fold_<k-1>"` and `"unused"`.
            Include `subjectId` in the file, place `plpdata_cohorts.parquet` in the
            same directory, or pass `data=` so person-level split integrity can be
            verified.
        data: Optional `PredictionData` (from `import_data`) providing the `row_id` to
            `person_id` mapping when the Parquet file lacks `subjectId`.

    Returns:
        The partition, to pass to `prognos.fit` for a parity check.

    Raises:
        DataError: If a column is missing or a person appears in more than one part.
    """
    return import_plp_partition(path, data=data)


def import_analysis(
    path: str | os.PathLike[str],
    *,
    strict: bool = True,
    index: int | None = None,
) -> tuple[Analysis, BridgeReport]:
    """Translate an R `modelDesign` JSON file into an analysis, as far as it maps.

    Args:
        path: A JSON file written by R's `savePlpAnalysesJson` or `ParallelLogger`.
        strict: Raise for settings that change the population and have no equivalent.
            When false they are listed in the report and left at prognos defaults.
        index: Zero-based design index when `path` contains multiple designs from
            `savePlpAnalysesJson`. Required when a file holds more than one design
            (or use `import_analyses` to import all designs at once).

    Returns:
        The analysis and a report. Settings with no equivalent that do not change the
        population are listed in the report and left at prognos defaults.

    Raises:
        DataError: If the file cannot be read or holds multiple designs without `index`.
        SpecError: If `strict` is true and a population setting has no equivalent, or
            `index` is out of range.
    """
    analysis, transferred, dropped = import_plp_analysis(path, strict=strict, index=index)
    return analysis, BridgeReport(transferred=transferred, dropped=dropped)


def import_analyses(
    path: str | os.PathLike[str], *, strict: bool = True
) -> tuple[list[Analysis], BridgeReport]:
    """Translate every design in an R `savePlpAnalysesJson` file into `Analysis` objects.

    Args:
        path: A JSON file written by R's `savePlpAnalysesJson` or `ParallelLogger`
            holding one or more model designs.
        strict: Raise for settings that change the population and have no equivalent.
            When false they are listed in the report and left at prognos defaults.

    Returns:
        A list of `Analysis` objects (in file order) and a combined `BridgeReport`.

    Raises:
        DataError: If the file cannot be read or contains no model designs.
        SpecError: If `strict` is true and a population setting has no equivalent.
    """
    analyses, transferred, dropped = import_plp_analyses(path, strict=strict)
    return analyses, BridgeReport(transferred=transferred, dropped=dropped)
