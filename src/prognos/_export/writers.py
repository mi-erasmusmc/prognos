"""CSV, manifest and zip export writers for shareable prognos results."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import shutil
import tempfile
import zipfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prognos._errors import DataError, SpecError, expect_path, message
from prognos._export.suppression import check_minimum
from prognos._export.views import (
    _PROVENANCE_SCHEMA,
    _RECALIBRATION_SCHEMA,
    _RESULTS_SCHEMA,
    Row,
    ShareableEvaluation,
    shareable_development,
    shareable_evaluation,
    shareable_validation,
)
from prognos._provenance import prognos_version, provenance_to_dict, source_to_dict

if TYPE_CHECKING:
    import pyarrow as pa

    from prognos._analysis import DevelopmentResult
    from prognos._engine.ledger import ParquetShardStore
    from prognos._evaluation import Evaluation
    from prognos._validation import ValidationResult


@dataclass(frozen=True, slots=True)
class _Column:
    """One column of an exported table.

    ``role`` is ``"key"`` for a column that identifies the row, ``"count"`` for a count
    of entries or people, ``"dependent"`` for a value computed from counts that would
    give one back, and ``"value"`` for anything else.
    """

    name: str
    type: str
    role: str
    description: str
    required: bool = False


def _key(name: str, type_: str, description: str, *, required: bool = True) -> _Column:
    return _Column(name, type_, "key", description, required)


def _count(name: str, description: str) -> _Column:
    return _Column(name, "integer", "count", description)


def _dependent(name: str, description: str) -> _Column:
    return _Column(name, "float", "dependent", description)


def _value(name: str, type_: str, description: str) -> _Column:
    return _Column(name, type_, "value", description)


_IDS = (
    _key("analysis_id", "string", "The specification hash of the analysis."),
    _key("database_id", "string", "The name of the data source."),
)


_LABEL = _key(
    "label", "string", "Which rows were evaluated: train, cv, test, validation or recalibrated."
)


_HORIZON = _key("horizon", "integer", "Days at risk, for survival models.", required=False)


_EVALUATION_TABLES: dict[str, tuple[_Column, ...]] = {
    "evaluation": (
        _LABEL,
        _value("outcome_type", "string", "binary or survival."),
        _count("n", "Entries evaluated."),
        _count("n_outcomes", "Entries with the outcome."),
        _value("confidence_level", "float", "Coverage of the confidence intervals."),
        _value("bootstrap_samples", "integer", "Bootstrap samples behind the intervals."),
        _value("ci_method", "string", "CI method: bootstrap, analytical, or none."),
        _value("detail", "string", "Evaluation detail: full or metrics_only."),
    ),
    "metric": (
        _LABEL,
        _key("metric", "string", "The metric's name."),
        _dependent("value", "The estimate."),
        _dependent("lower", "Lower confidence limit."),
        _dependent("upper", "Upper confidence limit."),
        _HORIZON,
        _key("subgroup", "string", "<variable>=<level>, empty for everyone.", required=False),
        _value("reason", "string", "Why the value is missing; 'suppressed' if suppressed."),
    ),
    "calibration": (
        _LABEL,
        _HORIZON,
        _key("risk_group", "integer", "Group of predicted risk, from 1 (lowest)."),
        _count("n", "Entries in the group."),
        _count("n_outcomes", "Entries with the outcome in the group."),
        _count("n_censored", "Entries censored before the horizon (survival)."),
        _dependent("mean_risk", "Mean predicted risk."),
        _dependent("observed_risk", "Observed risk."),
        _dependent("lower", "Lower confidence limit of the observed risk."),
        _dependent("upper", "Upper confidence limit of the observed risk."),
    ),
    "calibration_curve": (
        _LABEL,
        _HORIZON,
        _key("risk", "float", "Predicted risk, on the fixed grid 0 to 1 by 0.01."),
        _dependent("observed_risk", "Smoothed observed risk."),
        _dependent("lower", "Lower confidence limit."),
        _dependent("upper", "Upper confidence limit."),
    ),
    "threshold": (
        _LABEL,
        _HORIZON,
        _key("threshold", "float", "Risk threshold, on the fixed grid 0.01 to 0.99."),
        _count("true_positives", "Entries with the outcome at or above the threshold."),
        _count("false_positives", "Entries without the outcome at or above the threshold."),
        _count("true_negatives", "Entries without the outcome below the threshold."),
        _count("false_negatives", "Entries with the outcome below the threshold."),
        _dependent("sensitivity", "true_positives / entries with the outcome."),
        _dependent("specificity", "true_negatives / entries without the outcome."),
        _dependent("positive_predictive_value", "true_positives / entries flagged."),
        _dependent("negative_predictive_value", "true_negatives / entries not flagged."),
        _dependent("net_benefit", "TP / n - FP / n * t / (1 - t)."),
    ),
    "subgroup": (
        _LABEL,
        _key("subgroup", "string", "<variable>=<level>, as in metric.csv."),
        _count("n", "Entries in the subgroup."),
        _count("n_outcomes", "Entries with the outcome in the subgroup."),
    ),
}


_DEVELOPMENT_TABLES: dict[str, tuple[_Column, ...]] = {
    "analysis": (
        _value("name", "string", "The analysis name."),
        _value("problem", "string", "The problem name."),
        _value("estimator", "string", "The estimator's type."),
        _value("specification", "string", "The analysis as JSON (also in analysis.json)."),
    ),
    "database": (
        _value("name", "string", "The name given to connect, or the CDM source name."),
        _value("cdm_source_name", "string", "cdm_source.cdm_source_name."),
        _value("cdm_version", "string", "cdm_source.cdm_version."),
        _value("vocabulary_version", "string", "cdm_source.vocabulary_version."),
        _value("source_release_date", "string", "cdm_source.source_release_date."),
        _value("dialect", "string", "The SQL dialect."),
    ),
    "attrition": (
        _key("step", "string", "The population step."),
        _value("description", "string", "The step in words."),
        _count("entries", "Entries remaining after the step."),
        _count("persons", "People remaining after the step."),
        _count("outcomes", "Remaining entries with the outcome."),
        _count("removed_entries", "Entries the step removed."),
        _count("removed_persons", "People the step removed."),
    ),
    **_EVALUATION_TABLES,
    "covariate_summary": (
        _key("covariate_id", "integer", "The covariate's stable id."),
        _value("name", "string", "The covariate's name."),
        _value("analysis", "string", "The covariate analysis."),
        _value("importance", "float", "The model's coefficient, empty if not in the model."),
        _count("count", "Entries with the covariate."),
        _dependent("mean", "Mean value."),
        _dependent("sd", "Standard deviation."),
        _count("count_outcome", "Entries with the outcome and the covariate."),
        _dependent("mean_outcome", "Mean among entries with the outcome."),
        _dependent("sd_outcome", "Standard deviation among entries with the outcome."),
        _count("count_no_outcome", "Entries without the outcome with the covariate."),
        _dependent("mean_no_outcome", "Mean among entries without the outcome."),
        _dependent("sd_no_outcome", "Standard deviation among entries without the outcome."),
    ),
    "diagnostic": (
        _key("check_id", "string", "The check's identifier."),
        _value("status", "string", "pass, warn or fail."),
        _dependent("value", "The number the check is based on."),
        _value("message", "string", "What was found; empty when it quotes a suppressed count."),
    ),
    "tuning": (
        _key("candidate", "integer", "The candidate's number."),
        _value("hyperparameters", "string", "The candidate's values as JSON."),
        _dependent("score", "The cross-validated score."),
        _value("selected", "boolean", "Whether the candidate was selected."),
    ),
}


_VALIDATION_TABLES: dict[str, tuple[_Column, ...]] = {
    "validation": (
        _value("name", "string", "The validation's name, empty if it has none."),
        _value("model_id", "string", "The specification hash of the model validated."),
        _value("problem", "string", "The problem as applied here, as JSON (also in problem.json)."),
        _value(
            "same_source_as_development",
            "boolean",
            "Whether the model was developed on this database (not an external validation).",
        ),
        _value(
            "recalibration",
            "string",
            "The recalibration's method; 'withheld' when the outcome counts are; empty "
            "without one.",
        ),
    ),
    "database": _DEVELOPMENT_TABLES["database"],
    "attrition": _DEVELOPMENT_TABLES["attrition"],
    **_EVALUATION_TABLES,
    "diagnostic": _DEVELOPMENT_TABLES["diagnostic"],
    "coverage": (
        _key("covariate_id", "integer", "The covariate's stable id."),
        _value("name", "string", "The covariate's name."),
        _value("analysis", "string", "The covariate analysis."),
        _value("concept_id", "integer", "The covariate's concept, if it has one."),
        _value("importance", "float", "The model's coefficient or importance."),
        _dependent("development_mean", "Mean in development, as the model directory gives it."),
        _dependent("validation_mean", "Mean here."),
        _Column(
            "status",
            "string",
            "dependent",
            "absent, shifted or present; empty when validation_mean is.",
        ),
    ),
    "recalibration": (
        _value("method", "string", "intercept or slope."),
        _dependent(
            "intercept",
            "The fitted intercept on the logit (binary) or complementary log-log (survival) scale.",
        ),
        _dependent("slope", "The fitted slope; empty for the method intercept."),
        _value(
            "reference_horizon",
            "integer",
            "Horizon in days at risk that anchored a survival recalibration; empty for binary.",
        ),
    ),
}
"""The tables of a validation export, in the order written."""


_TABLES: dict[str, tuple[_Column, ...]] = {**_DEVELOPMENT_TABLES, **_VALIDATION_TABLES}
"""Every table an export can write, by file name without ``.csv``, without the id columns.

In a development or validation export every table except ``analysis`` and ``database``
starts with ``analysis_id`` and ``database_id``; ``analysis`` starts with
``analysis_id`` and ``database`` with ``database_id``. In a validation export
``analysis_id`` is the validation's id (its specification hash).
"""


def _columns(table: str, *, with_ids: bool) -> tuple[_Column, ...]:
    columns = _TABLES[table]
    if not with_ids:
        return columns
    if table == "analysis":
        return (_IDS[0], *columns)
    if table == "database":
        return (_IDS[1], *columns)
    return (*_IDS, *columns)


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else ""
    return str(value)


def _write_csv(path: Path, columns: Sequence[_Column], rows: Iterable[Row]) -> None:
    names = [c.name for c in columns]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(names)
        for row in rows:
            writer.writerow([_cell(row.get(name)) for name in names])


def _write_specification(path: Path, tables: Sequence[str], *, with_ids: bool) -> None:
    """Write ``resultsDataModelSpecification.csv`` in the Strategus layout."""
    types = {"string": "varchar", "integer": "bigint", "float": "float", "boolean": "boolean"}
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "table_name",
                "column_name",
                "data_type",
                "is_required",
                "primary_key",
                "min_cell_count",
                "description",
            ]
        )
        for table in tables:
            for column in _columns(table, with_ids=with_ids):
                writer.writerow(
                    [
                        table,
                        column.name,
                        types[column.type],
                        "Yes" if column.required else "No",
                        "Yes" if column.role == "key" else "No",
                        "Yes" if column.role in ("count", "dependent") else "No",
                        column.description,
                    ]
                )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_schema(directory: Path, relative: Path) -> str:
    """Return the schema a file follows.

    A file inside a model directory follows the model's schema; a JSON file that
    declares a schema follows its own; everything else the results schema.
    """
    for parent in reversed(relative.parents):
        if parent != Path(".") and (directory / parent / "model.json").is_file():
            doc = json.loads((directory / parent / "model.json").read_text(encoding="utf-8"))
            declared = doc.get("schema") if isinstance(doc, dict) else None
            if isinstance(declared, str) and declared.startswith("prognos.model/"):
                return declared
    if relative.suffix == ".json":
        doc = json.loads((directory / relative).read_text(encoding="utf-8"))
        declared = doc.get("schema") if isinstance(doc, dict) else None
        if isinstance(declared, str):
            return declared
    return _RESULTS_SCHEMA


def _write_manifest(directory: Path, header: Mapping[str, Any], tables: Sequence[str]) -> None:
    files = sorted(p.relative_to(directory) for p in directory.rglob("*") if p.is_file())
    manifest = {
        "schema": _RESULTS_SCHEMA,
        **header,
        "tables": list(tables),
        "files": [
            {
                "path": relative.as_posix(),
                "schema": _file_schema(directory, relative),
                "sha256": _sha256(directory / relative),
            }
            for relative in files
        ],
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def _is_export(path: Path) -> bool:
    try:
        schema = json.loads((path / "manifest.json").read_text(encoding="utf-8")).get("schema", "")
    except (OSError, ValueError, AttributeError):
        return False
    return isinstance(schema, str) and schema.startswith("prognos.results/")


def _is_export_zip(path: Path) -> bool:
    """Return whether ``path`` is a zip whose ``manifest.json`` declares the results schema."""
    try:
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("manifest.json")
            if info.file_size > 1 << 26:
                return False
            schema = json.loads(archive.read(info)).get("schema", "")
    except (OSError, ValueError, KeyError, AttributeError, zipfile.BadZipFile):
        return False
    return isinstance(schema, str) and schema.startswith("prognos.results/")


def _write_to(
    path: str | os.PathLike[str], fill: Callable[[Path], None], *, zipped: bool | None = None
) -> None:
    """Fill a fresh directory and move it to ``path``, zipped if ``path`` ends in .zip.

    ``zipped`` set to ``True`` writes a zip whatever the suffix. An existing export at
    ``path`` is replaced: a directory whose ``manifest.json`` declares the results
    schema, or a zip file holding such a ``manifest.json``. Any other non-empty path is
    refused before anything is written, and so is a directory where a zip is to be
    written.
    """
    target = Path(path)
    if zipped is None:
        zipped = target.suffix.lower() == ".zip"
    if zipped and target.is_dir():
        raise DataError(
            message(
                "The path is a directory, and a zip file is to be written there.",
                "Writing the zip would replace the directory and everything in it.",
                "Give the path of a file, such as results/site_a.zip.",
                str(target),
            )
        )
    if zipped and target.exists() and not _is_export_zip(target):
        raise DataError(
            message(
                "The path exists and is not an export.",
                "Writing the zip would replace a file that prognos did not write.",
                "Give a new path, or the path of an earlier export to replace.",
                str(target),
            )
        )
    if target.exists() and not zipped:
        if not target.is_dir() or (any(target.iterdir()) and not _is_export(target)):
            raise DataError(
                message(
                    "The path exists and is not an export.",
                    "Exporting would mix the export's files with what is already there.",
                    "Give a new path, an empty directory, or the directory of an export to "
                    "replace.",
                    str(target),
                )
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".prognos-export-") as work:
        staging = Path(work) / "export"
        staging.mkdir()
        fill(staging)
        if zipped:
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for file in sorted(p for p in staging.rglob("*") if p.is_file()):
                    archive.write(file, file.relative_to(staging).as_posix())
            # Written beside the target and moved over it, so that an interrupted
            # export never leaves a truncated zip (which a rerun would refuse to replace).
            partial = Path(work) / "export.zip"
            partial.write_bytes(buffer.getvalue())
            os.replace(partial, target)
            return
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(staging), str(target))


def _created() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _evaluation_rows(shared: ShareableEvaluation) -> dict[str, list[Row]]:
    """Return the rows of every evaluation table, labelled, as `_write_csv` takes them."""
    label = shared.label
    tables: dict[str, list[Row]] = {
        "evaluation": [
            {
                "label": label,
                "outcome_type": shared.outcome_type,
                "n": shared.n,
                "n_outcomes": shared.n_outcomes,
                "confidence_level": shared.confidence_level,
                "bootstrap_samples": shared.bootstrap_samples,
                "ci_method": shared.ci_method,
                "detail": shared.detail,
            }
        ]
    }
    for name, source in _EVALUATION_SOURCES.items():
        wanted = [c.name for c in _EVALUATION_TABLES[name]][1:]
        table = getattr(shared, source)
        tables[name] = [
            {"label": label} | {c: row.get(c) for c in wanted} for row in table.to_pylist()
        ]
    return tables


_EVALUATION_SOURCES = {
    "metric": "metrics",
    "calibration": "calibration",
    "calibration_curve": "calibration_curve",
    "threshold": "thresholds",
    "subgroup": "subgroups",
}
"""The exported table that each table of a `ShareableEvaluation` is written to."""


def export_evaluation(
    evaluation: Evaluation, path: str | os.PathLike[str], *, min_cell_count: int = 5
) -> None:
    """Write an evaluation as CSV files that are safe to share (ADR 0011).

    The directory holds ``evaluation.csv``, ``metric.csv``, ``calibration.csv``,
    ``calibration_curve.csv``, ``threshold.csv``, ``subgroup.csv``,
    ``resultsDataModelSpecification.csv`` and ``manifest.json``. The columns are those of
    ``_TABLES`` (and of the same files in `export_development`, without
    ``analysis_id`` and ``database_id``). The smallest and largest risk of each
    calibration group are not written: each is one person's risk.

    What is written is `shareable_evaluation`, whose docstring gives the rules.

    Args:
        evaluation: The evaluation.
        path: The directory to write, or a file ending in ``.zip``. An earlier export
            there is replaced.
        min_cell_count: The smallest count that may be shown. ``0`` or ``1`` shows
            everything.

    Raises:
        SpecError: If ``min_cell_count`` is negative.
        DataError: If ``path`` exists and is neither empty nor an export.
    """
    tables = _evaluation_rows(shareable_evaluation(evaluation, min_cell_count=min_cell_count))
    names = list(_EVALUATION_TABLES)

    def fill(directory: Path) -> None:
        for name in names:
            _write_csv(directory / f"{name}.csv", _columns(name, with_ids=False), tables[name])
        _write_specification(directory / "resultsDataModelSpecification.csv", names, with_ids=False)
        _write_manifest(
            directory,
            {
                "kind": "evaluation",
                "prognos_version": prognos_version(),
                "created": _created(),
                "min_cell_count": min_cell_count,
                "label": evaluation.label,
            },
            names,
        )

    _write_to(path, fill)


def export_validation(
    result: ValidationResult, path: str | os.PathLike[str], *, min_cell_count: int = 5
) -> None:
    """Write what is safe to share of a validation: a directory or a zip file.

    Called by ``ValidationResult.export`` and ``Recalibration.export``. The export holds:

    - ``model/``: the model that was validated, as ``Model.save`` writes it with the
      same ``min_cell_count``;
    - ``problem.json``: the problem as applied here; ``provenance.json``: what produced
      the validation;
    - ``validation.csv``: the validation's name, the model's specification hash, the
      problem as JSON, ``same_source_as_development`` and the recalibration's method
      (``withheld`` when it is);
    - ``database.csv``, ``attrition.csv``, ``diagnostic.csv``, ``coverage.csv``;
    - ``evaluation.csv``, ``metric.csv``, ``calibration.csv``, ``calibration_curve.csv``,
      ``threshold.csv`` and ``subgroup.csv`` with the rows of the ``validation``
      evaluation and, with a recalibration that is shown, the ``recalibrated`` one
      (without threshold or calibration rows);
    - ``recalibration.csv``: the method, intercept and slope of a recalibration that is
      shown; the method alone of one that is withheld; no row without one;
    - with a recalibration that is shown: ``recalibration.json`` (the same with its
      provenance) and ``recalibrated_model/``, the recalibrated model as ``Model.save``
      writes it;
    - ``resultsDataModelSpecification.csv`` and ``manifest.json`` listing every file
      with its schema version and SHA-256, as in a development export.

    In every table ``analysis_id`` is the validation's id (its specification hash) and
    ``database_id`` the database's name. No patient-level data is written: no row or
    person ids, no dates of individuals, no risk of any one person. What is written is
    `shareable_validation`, whose docstring gives the rules.

    Args:
        result: The validation result.
        path: The directory to write, or a file ending in ``.zip``. An earlier export
            there is replaced.
        min_cell_count: The smallest count that may be shown. ``0`` or ``1`` shows
            everything.

    Raises:
        SpecError: If ``min_cell_count`` is negative.
        DataError: If ``path`` exists and is neither empty nor an export.
    """
    check_minimum(min_cell_count)
    _write_to(path, _validation_filler(result, min_cell_count))


def _refuse_unshareable(model: Any, *, what: str) -> None:  # noqa: ANN401
    """Refuse to export a model whose estimator cannot leave the site safely."""
    from prognos.models import SklearnClassifier

    if isinstance(model.estimator, SklearnClassifier):
        raise SpecError(
            message(
                f"{what} cannot export a model fitted with SklearnClassifier.",
                "SklearnClassifier models are saved with skops for local comparison only and "
                "cannot leave the site.",
                "Use a built-in estimator or a registered extension, or save locally with "
                "Model.save / DevelopmentResult.save.",
                type(model.estimator).__name__,
            )
        )


def _validation_filler(result: ValidationResult, min_cell_count: int) -> Callable[[Path], None]:
    """Return the function that writes the files of `export_validation` into a folder."""
    from prognos._codec import to_json

    _refuse_unshareable(result.model, what="export_validation")
    shared = shareable_validation(result, min_cell_count=min_cell_count)
    provenance = result.provenance
    validation_id = provenance.spec_hash
    source = result._source or provenance.source
    database_id = source.name if source is not None else "unknown"
    ids = {"analysis_id": validation_id, "database_id": database_id}
    recalibration = result.recalibration
    parameters = shared.recalibration_parameters
    shown = recalibration is not None and parameters is not None
    problem_json = to_json(result.problem, kind="problem")

    tables: dict[str, list[Row]] = {name: [] for name in _EVALUATION_TABLES}
    for evaluation in shared.evaluations.values():
        for name, rows in _evaluation_rows(evaluation).items():
            tables[name].extend(rows)
    tables["attrition"] = shared.attrition.to_pylist()
    tables["diagnostic"] = shared.diagnostics.to_pylist()
    tables["coverage"] = shared.coverage.to_pylist()
    tables["database"] = [source_to_dict(source) or {"name": database_id}]
    asked = shared.recalibration_method
    if asked is None:
        method = None
    else:
        method = asked if shown else "withheld"
    tables["validation"] = [
        {
            "name": result._name,
            "model_id": result.model.provenance.spec_hash,
            "problem": problem_json,
            "same_source_as_development": result.same_source_as_development,
            "recalibration": method,
        }
    ]
    # A withheld recalibration keeps its method, which holds no count, so that what
    # is read back can say there was one and exports to the same files.
    tables["recalibration"] = []
    if asked is not None:
        tables["recalibration"] = [
            {
                "method": asked,
                "intercept": None if parameters is None else parameters.get("intercept"),
                "slope": None if parameters is None else parameters.get("slope"),
                "reference_horizon": shared.recalibration_reference_horizon,
            }
        ]
    names = list(_VALIDATION_TABLES)

    def fill(directory: Path) -> None:
        result.model._save(
            directory / "model", min_cell_count=min_cell_count, withhold_outcomes=False
        )
        if recalibration is not None and parameters is not None:
            recalibration.model._save(
                directory / "recalibrated_model",
                min_cell_count=min_cell_count,
                withhold_outcomes=False,
            )
            document: dict[str, Any] = {
                "schema": _RECALIBRATION_SCHEMA,
                "method": recalibration.method,
                "parameters": parameters,
                "provenance": provenance_to_dict(recalibration.provenance),
            }
            if shared.recalibration_reference_horizon is not None:
                document["reference_horizon"] = shared.recalibration_reference_horizon
            (directory / "recalibration.json").write_text(
                json.dumps(document, indent=2) + "\n", encoding="utf-8"
            )
        (directory / "problem.json").write_text(problem_json + "\n", encoding="utf-8")
        (directory / "provenance.json").write_text(
            json.dumps({"schema": _PROVENANCE_SCHEMA, **provenance_to_dict(provenance)}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        for name in names:
            rows = (ids | row for row in tables[name])
            _write_csv(directory / f"{name}.csv", _columns(name, with_ids=True), rows)
        _write_specification(directory / "resultsDataModelSpecification.csv", names, with_ids=True)
        _write_manifest(
            directory,
            {
                "kind": "validation",
                "prognos_version": prognos_version(),
                "created": _created(),
                "min_cell_count": min_cell_count,
                "analysis_id": validation_id,
                "database_id": database_id,
                "data_source": source_to_dict(source),
            },
            names,
        )

    return fill


_FAILURE_COLUMNS = (
    _value("analysis", "string", "The analysis or validation that did not finish."),
    _value("database", "string", "The database it ran on."),
    _value("kind", "string", "Whether it was a development or a validation."),
    _value("stage", "string", "Where it failed, such as extract or fit."),
    _value("error", "string", "The class of the error."),
)
"""The columns of ``failure.csv`` in a study export: no message."""


def _folder(name: str, taken: set[str]) -> str:
    """Return ``name``, or ``name-2``, ``name-3`` ... if it is taken; mark it taken."""
    folder, k = name, 1
    while folder in taken:
        k += 1
        folder = f"{name}-{k}"
    taken.add(folder)
    return folder


def _item_minimum(exported: int | None, min_cell_count: int) -> int:
    """Return the minimum an item of a study zip is written with.

    A result read back from an export is written with the minimum it was exported with:
    its tables were suppressed at that minimum and are shown as they were (a larger
    minimum cannot be applied to them, `_read_back`). Every other result is
    written with the study's minimum.
    """
    return min_cell_count if exported is None else exported


def export_study(
    path: str | os.PathLike[str],
    *,
    name: str,
    identity: str,
    min_cell_count: int,
    developments: Sequence[DevelopmentResult],
    validations: Sequence[ValidationResult],
    failures: pa.Table,
) -> None:
    """Write the results of a study on one database as one zip for the coordinator.

    Called by ``StudyResult.export``. The zip holds:

    - ``manifest.json``: ``"kind": "study"``, the study's name and ``identity``
      (``prognos._analysis._study_identity``, so that ``collect`` can tell whether zips
      belong to one study), the smallest minimum cell count of its items (the study's
      minimum when there are none), the database as a development export records it,
      the prognos version, the list of items (kind, id, name, folder and the minimum
      cell count each was written with), and every other file in the zip with its
      schema and SHA-256;
    - ``development/<id>/``: the export of each finished development
      (`export_development`), named by its analysis id;
    - ``validation/<id>/``: the export of each finished validation
      (`export_validation`), named by its id; two items with one id get ``-2``,
      ``-3`` ... after the second and later;
    - ``failure.csv``: one row per item that did not finish, with the analysis, the
      database, the stage and the class of the error, and no message: a message can
      hold schema names or values from the database.

    Nothing else from the site goes in: no ``run.json``, no cache, no paths. The zip is
    written whatever the suffix of ``path``.

    A result read back from an export (a collected study exported again) is written
    with the minimum it was exported with, whatever ``min_cell_count`` says: its tables
    are shown as that export showed them, and a larger minimum cannot be applied to them
    because the counts it would need are not in the export.

    Args:
        path: The zip file to write. An existing prognos export there is replaced; any
            other existing file is refused.
        name: The study's name.
        identity: The study's identity.
        min_cell_count: The study's minimum cell count, applied to every item that was
            not read back from an export.
        developments: The finished developments.
        validations: The finished validations.
        failures: ``StudyResult.failures``, a table with the columns ``analysis``,
            ``database``, ``stage``, ``error`` and ``message``.

    Raises:
        SpecError: If ``min_cell_count`` is negative.
        DataError: If ``path`` is a directory, or a file that is not a prognos export.
    """
    check_minimum(min_cell_count)
    sources = [d.provenance.source or d.model.development.source for d in developments]
    sources += [v._source or v.provenance.source for v in validations]
    source = next((s for s in sources if s is not None), None)
    failure_rows = failures.select(["analysis", "database", "kind", "stage", "error"]).to_pylist()
    if source is not None:
        database_id = source.name
    else:
        database_id = next((str(r["database"]) for r in failure_rows if r["database"]), "unknown")
    taken: set[str] = set()
    items: list[dict[str, Any]] = []
    fillers: list[tuple[str, Callable[[Path], None]]] = []
    for development in developments:
        folder = "development/" + _folder(development.provenance.spec_hash, taken)
        items.append(
            {
                "kind": "development",
                "id": development.provenance.spec_hash,
                "name": development.analysis.name,
                "path": folder,
            }
        )
        minimum = _item_minimum(development._exported_minimum, min_cell_count)
        items[-1]["min_cell_count"] = minimum
        fillers.append((folder, _development_filler(development, minimum)))
    for validation in validations:
        folder = "validation/" + _folder(validation.provenance.spec_hash, taken)
        items.append(
            {
                "kind": "validation",
                "id": validation.provenance.spec_hash,
                "name": validation._name,
                "path": folder,
            }
        )
        minimum = _item_minimum(validation._exported_minimum, min_cell_count)
        items[-1]["min_cell_count"] = minimum
        fillers.append((folder, _validation_filler(validation, minimum)))

    def fill(directory: Path) -> None:
        for folder, filler in fillers:
            (directory / folder).mkdir(parents=True)
            filler(directory / folder)
        _write_csv(directory / "failure.csv", _FAILURE_COLUMNS, failure_rows)
        _write_manifest(
            directory,
            {
                "kind": "study",
                "name": name,
                "identity": identity,
                "min_cell_count": min(
                    (int(item["min_cell_count"]) for item in items), default=min_cell_count
                ),
                "database_id": database_id,
                "data_source": source_to_dict(source),
                "prognos_version": prognos_version(),
                "created": _created(),
                "items": items,
            },
            ["failure"],
        )

    _write_to(path, fill, zipped=True)


def export_development(
    result: DevelopmentResult, path: str | os.PathLike[str], *, min_cell_count: int = 5
) -> None:
    """Write what is safe to share of a development result: a directory or a zip file.

    The export holds:

    - ``model/``: the model directory, as ``Model.save`` writes it with the same
      ``min_cell_count``;
    - ``analysis.json``: the analysis specification (``Analysis.to_json``), and
      ``analysis.csv`` with its id, names and the same JSON;
    - ``provenance.json``: what produced the result;
    - ``database.csv``, ``attrition.csv``, ``diagnostic.csv``, ``tuning.csv``,
      ``covariate_summary.csv``;
    - ``evaluation.csv``, ``metric.csv``, ``calibration.csv``,
      ``calibration_curve.csv``, ``threshold.csv`` and ``subgroup.csv`` with the rows of
      every evaluation (``train``, ``cv``, ``test``) told apart by ``label``;
    - ``resultsDataModelSpecification.csv``, and ``manifest.json`` listing every file
      with its schema version and SHA-256.

    No patient-level data is written: no row or person ids, no dates of individuals, no
    risk of any one person. What is written is `shareable_development`, whose
    docstring gives the rules. When it withholds the outcome counts, the model
    directory leaves out everything that depends on outcomes too (its outcome counts,
    covariate summary by outcome, test performance and tuning scores), so the model
    directory and the tables agree.

    Args:
        result: The development result.
        path: The directory to write, or a file ending in ``.zip``. An earlier export
            there is replaced.
        min_cell_count: The smallest count that may be shown. ``0`` or ``1`` shows
            everything.

    Raises:
        SpecError: If ``min_cell_count`` is negative.
        DataError: If ``path`` exists and is neither empty nor an export.
    """
    check_minimum(min_cell_count)
    _write_to(path, _development_filler(result, min_cell_count))


def _development_filler(result: DevelopmentResult, min_cell_count: int) -> Callable[[Path], None]:
    """Return the function that writes the files of `export_development` into a folder."""
    _refuse_unshareable(result.model, what="export_development")
    shared = shareable_development(result, min_cell_count=min_cell_count)
    model = result.model
    development = model.development
    provenance = result.provenance
    analysis_id = provenance.spec_hash
    source = provenance.source or development.source
    database_id = source.name if source is not None else "unknown"
    ids = {"analysis_id": analysis_id, "database_id": database_id}

    tables: dict[str, list[Row]] = {name: [] for name in _EVALUATION_TABLES}
    for evaluation in shared.evaluations.values():
        for name, rows in _evaluation_rows(evaluation).items():
            tables[name].extend(rows)
    tables["attrition"] = shared.attrition.to_pylist()
    tables["diagnostic"] = shared.diagnostics.to_pylist()
    tables["tuning"] = [] if shared.tuning is None else shared.tuning.to_pylist()
    analysis = result.analysis
    estimator = analysis.estimator
    tables["analysis"] = [
        {
            "name": analysis.name,
            "problem": analysis.problem.name,
            "estimator": None if estimator is None else type(estimator).__name__,
            "specification": analysis.to_json(),
        }
    ]
    tables["database"] = [source_to_dict(source) or {"name": database_id}]
    importance = model.importance
    coefficients = (
        {}
        if importance is None
        else dict(
            zip(
                importance.column("covariate_id").to_pylist(),
                importance.column("value").to_pylist(),
                strict=True,
            )
        )
    )
    summary = shared.covariate_summary.to_pylist()
    for row in summary:
        row["importance"] = coefficients.get(row["covariate_id"])
    tables["covariate_summary"] = summary
    names = list(_DEVELOPMENT_TABLES)

    def fill(directory: Path) -> None:
        test_shared = shared.evaluations.get("test")
        model._save(
            directory / "model",
            min_cell_count=min_cell_count,
            withhold_outcomes=min_cell_count > 1 and shared.n_outcomes is None,
            covariate_summary=shared.covariate_summary,
            performance=None if test_shared is None else test_shared.metrics,
        )
        (directory / "analysis.json").write_text(analysis.to_json() + "\n", encoding="utf-8")
        (directory / "provenance.json").write_text(
            json.dumps({"schema": _PROVENANCE_SCHEMA, **provenance_to_dict(provenance)}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        for name in names:
            rows = (ids | row for row in tables[name])
            _write_csv(directory / f"{name}.csv", _columns(name, with_ids=True), rows)
        _write_specification(directory / "resultsDataModelSpecification.csv", names, with_ids=True)
        _write_manifest(
            directory,
            {
                "kind": "development",
                "prognos_version": prognos_version(),
                "created": _created(),
                "min_cell_count": min_cell_count,
                "analysis_id": analysis_id,
                "database_id": database_id,
                "data_source": source_to_dict(source),
            },
            names,
        )

    return fill


def export_population_summaries(
    summaries: Sequence[Any],
    path: str | os.PathLike[str],
    *,
    min_cell_count: int = 5,
) -> Path:
    """Write small-cell-suppressed `PopulationSummary` rows to CSV or Parquet.

    Suppresses every count between 1 and ``min_cell_count - 1`` as well as any count whose
    complement (``n - n_outcomes``, ``n_persons - n_outcome_persons``,
    ``n - n_incomplete_follow_up``) falls between 1 and ``min_cell_count - 1``.
    """
    import pyarrow as pa

    from prognos._data import PopulationSummary
    from prognos._engine.parquet import write_parquet

    check_minimum(min_cell_count)
    target = expect_path(path, function="export_population_summaries", argument="path")
    if isinstance(summaries, PopulationSummary):
        items: list[PopulationSummary] = [summaries]
    else:
        if isinstance(summaries, (str, bytes)) or not isinstance(summaries, Sequence):
            raise SpecError(
                message(
                    "summaries must be a sequence of PopulationSummary objects.",
                    "Pass the list returned by prognos.count_population.",
                    "Pass a list of PopulationSummary instances.",
                    type(summaries).__name__,
                )
            )
        items = list(summaries)
        for item in items:
            if not isinstance(item, PopulationSummary):
                raise SpecError(
                    message(
                        f"Expected PopulationSummary, got {type(item).__name__}.",
                        "export_population_summaries only exports count_population results.",
                        "Pass PopulationSummary instances from prognos.count_population.",
                        type(item).__name__,
                    )
                )

    def _ok(val: int, total: int | None = None) -> int | None:
        if min_cell_count <= 1:
            return val
        if 0 < val < min_cell_count:
            return None
        if total is not None and (0 < total < min_cell_count or 0 < (total - val) < min_cell_count):
            return None
        return val

    rows: list[dict[str, Any]] = []
    for s in items:
        raw_row = s.to_arrow().to_pylist()[0]
        if s.error is not None:
            # Redact raw message text on export, keeping only error class name.
            err_type = s.error.split(":", 1)[0].strip() or "Error"
            rows.append(
                {
                    "problem_name": raw_row["problem_name"],
                    "target_id": raw_row["target_id"],
                    "outcome_id": raw_row["outcome_id"],
                    "source": raw_row["source"],
                    "n": None,
                    "n_outcomes": None,
                    "n_persons": None,
                    "n_outcome_persons": None,
                    "n_incomplete_follow_up": None,
                    "max_days_at_risk": None,
                    "error": err_type,
                }
            )
            continue
        n_out = _ok(s.n_outcomes, s.n)
        n_out_p = _ok(s.n_outcome_persons, s.n_persons)
        n_inc = _ok(s.n_incomplete_follow_up, s.n)
        # If either entries-outcomes or persons-outcomes is suppressed, suppress both to block
        # cross-column subtraction when entries ~= persons.
        if n_out is None or n_out_p is None:
            n_out = None
            n_out_p = None
        rows.append(
            {
                "problem_name": raw_row["problem_name"],
                "target_id": raw_row["target_id"],
                "outcome_id": raw_row["outcome_id"],
                "source": raw_row["source"],
                "n": _ok(s.n),
                "n_outcomes": n_out,
                "n_persons": _ok(s.n_persons),
                "n_outcome_persons": n_out_p,
                "n_incomplete_follow_up": n_inc,
                "max_days_at_risk": s.max_days_at_risk if _ok(s.n) is not None else None,
                "error": None,
            }
        )

    schema = pa.schema(
        [
            ("problem_name", pa.string()),
            ("target_id", pa.int64()),
            ("outcome_id", pa.int64()),
            ("source", pa.string()),
            ("n", pa.int64()),
            ("n_outcomes", pa.int64()),
            ("n_persons", pa.int64()),
            ("n_outcome_persons", pa.int64()),
            ("n_incomplete_follow_up", pa.int64()),
            ("max_days_at_risk", pa.int64()),
            ("error", pa.string()),
        ]
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".parquet":
        write_parquet(table, target)
    else:
        cols = tuple(_value(f.name, "string", "") for f in schema)
        tmp = target.with_name(target.name + ".partial")
        try:
            _write_csv(tmp, cols, rows)
            os.replace(tmp, target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    return target


def _nesting_group_key(run: Mapping[str, Any]) -> tuple[str, str, str] | None:
    """Return ``(database, task, ordering)`` when a run belongs to a nested learning curve."""
    meta_raw = run.get("metadata_json")
    meta: dict[str, Any] = {}
    if isinstance(meta_raw, str) and meta_raw:
        try:
            parsed = json.loads(meta_raw)
            if isinstance(parsed, dict):
                meta = parsed
        except ValueError:
            meta = {}
    ordering = meta.get("ordering")
    if ordering is None:
        ordering = meta.get("training_ordering_seed")
    task = meta.get("task_id") or meta.get("problem") or run.get("problem_name") or ""
    if ordering is not None:
        return (str(run.get("database") or ""), str(task), str(ordering))
    name = str(run.get("analysis_name") or "")
    # Study.learning_curve names analyses "<problem>/<o|n><budget>/ord<k>/<estimator>[/<cov>]".
    parts = name.split("/")
    for i, part in enumerate(parts):
        if part.startswith("ord") and part[3:].isdigit() and i >= 1:
            budget_part = parts[i - 1]
            if (budget_part.startswith("o") or budget_part.startswith("n")) and budget_part[
                1:
            ].isdigit():
                prefix_task = "/".join(parts[: i - 1]) or str(task)
                return (str(run.get("database") or ""), prefix_task, part)
    return None


def export_ledger(
    store: ParquetShardStore,
    path: str | os.PathLike[str],
    *,
    min_cell_count: int = 5,
    include_models: bool = False,
    model_saver: Callable[[str, Path, int, bool], None] | None = None,
) -> Path:
    """Export a lock-free Parquet ledger to a small-cell-suppressed Parquet zip archive.

    Single-source suppression enforces:
    - per-run cross-label outcome and complement suppression (`_withhold_across_labels`),
    - per-subgroup small-cell and complement suppression (`suppress_levels`),
    - survival 4-atom and cross-horizon suppression (`_suppressed_horizons_from_totals`),
    - nested learning-curve cross-budget spacing suppression (`0 < delta < min_cell_count`),
    - attrition and diagnostic suppression,
    - full redaction of failure messages, cohort fingerprints, and local paths.

    Writes schema ``prognos.results/1.1`` (``format: "parquet"``), read lazily by
    `prognos.collect`.
    """
    from collections import defaultdict

    import pyarrow as pa

    from prognos._engine.ledger import canonical_table_schema
    from prognos._engine.parquet import write_parquet
    from prognos._export.suppression import suppress_attrition
    from prognos._export.views import (
        _OUTCOME_CHECKS,
        _shareable_subgroups,
        _suppressed_horizons_from_totals,
        _Withheld,
        _withhold_across_labels,
    )

    check_minimum(min_cell_count)
    target = expect_path(path, function="export_ledger", argument="path")

    runs_tbl = store.latest_runs()
    evals_tbl = store.latest_evaluations()
    metrics_tbl = store.latest_metrics()
    subgroups_tbl = store.latest_subgroups()
    hcounts_tbl = store.latest_horizon_counts()
    sub_hcounts_tbl = store.latest_subgroup_horizon_counts()
    attrition_tbl = store.latest_attrition()
    diagnostics_tbl = store.latest_diagnostics()
    failures_tbl = store.active_failures()
    meta = store.read_meta()

    runs_rows = runs_tbl.to_pylist()
    evals_rows = evals_tbl.to_pylist()
    metrics_rows = metrics_tbl.to_pylist()
    subgroups_rows = subgroups_tbl.to_pylist()
    hcounts_rows = hcounts_tbl.to_pylist()
    sub_hcounts_rows = sub_hcounts_tbl.to_pylist()
    attrition_rows = attrition_tbl.to_pylist()
    diagnostics_rows = diagnostics_tbl.to_pylist()
    failures_rows = failures_tbl.to_pylist()

    # Group child rows by run_id
    evals_by_run: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in evals_rows:
        evals_by_run[str(row["run_id"])][str(row["label"])] = dict(row)

    attr_by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in attrition_rows:
        attr_by_run[str(row["run_id"])].append(dict(row))

    # 1. Per-run cross-label withholding (ADR 0011)
    withheld_by_run: dict[str, dict[str, _Withheld]] = {}
    for run in runs_rows:
        rid = str(run["run_id"])
        run_evals = evals_by_run.get(rid, {})
        sizes: dict[str, tuple[int | None, int | None]] = {
            lbl: (
                None if ev["n"] is None else int(ev["n"]),
                None if ev["n_outcomes"] is None else int(ev["n_outcomes"]),
            )
            for lbl, ev in run_evals.items()
        }
        run_attr = attr_by_run.get(rid, [])
        if run_attr:
            last_step = run_attr[-1]
            pop = (
                int(last_step["entries"] or 0),
                None if last_step["outcomes"] is None else int(last_step["outcomes"]),
            )
        elif sizes:
            # No attrition recorded: use the sum of disjoint train+test when both exist,
            # else the largest evaluation size as population baseline.
            if "train" in sizes and "test" in sizes:
                n_tr, e_tr = sizes["train"]
                n_te, e_te = sizes["test"]
                pop = (
                    (n_tr or 0) + (n_te or 0),
                    None if (e_tr is None or e_te is None) else e_tr + e_te,
                )
            else:
                biggest = max(sizes.values(), key=lambda pair: pair[0] or 0)
                pop = (biggest[0] or 0, biggest[1])
        else:
            pop = (0, 0)
        if min_cell_count <= 1:
            withheld_by_run[rid] = {lbl: _Withheld() for lbl in sizes}
        else:
            withheld_by_run[rid] = _withhold_across_labels(sizes, pop, min_cell_count)

    # 2. Cross-budget nested learning-curve spacing check (ADR 0011)
    if min_cell_count > 1:
        nested_groups: dict[tuple[str, str, str], list[tuple[str, int, int]]] = defaultdict(list)
        for run in runs_rows:
            gkey = _nesting_group_key(run)
            if gkey is None:
                continue
            rid = str(run["run_id"])
            run_evals = evals_by_run.get(rid, {})
            # Pick train (or cv) counts that scale with nested training budget.
            ev = run_evals.get("train") or run_evals.get("cv")
            if ev is not None and ev["n"] is not None and ev["n_outcomes"] is not None:
                nested_groups[gkey].append((rid, int(ev["n"]), int(ev["n_outcomes"])))
        for entries in nested_groups.values():
            by_size: dict[tuple[int, int], list[str]] = defaultdict(list)
            for rid, n_val, e_val in entries:
                by_size[(n_val, e_val)].append(rid)
            ordered_sizes = sorted(by_size, reverse=True)
            last_kept = ordered_sizes[0]
            for n_cur, e_cur in ordered_sizes[1:]:
                n_prev, e_prev = last_kept
                dn = n_prev - n_cur
                de = e_prev - e_cur
                dnon = (n_prev - e_prev) - (n_cur - e_cur)
                if (
                    (0 < abs(dn) < min_cell_count)
                    or (0 < abs(de) < min_cell_count)
                    or (0 < abs(dnon) < min_cell_count)
                ):
                    # Differencing consecutive nested budgets would expose 1..min_cell_count-1
                    # individuals -> withhold outcomes and sizes on the smaller budget.
                    for rid in by_size[(n_cur, e_cur)]:
                        for lbl in list(withheld_by_run.get(rid, ())):
                            withheld_by_run[rid][lbl] = _Withheld(n=True, outcomes=True)
                else:
                    last_kept = (n_cur, e_cur)

    run_outcomes_withheld: dict[str, bool] = {
        rid: any(w.outcomes or w.n for w in lbl_map.values())
        for rid, lbl_map in withheld_by_run.items()
    }

    # 3. Suppress evaluations
    out_evals: list[dict[str, Any]] = []
    eval_meta_map: dict[tuple[str, str], tuple[str, int | None, int | None]] = {}
    for row in evals_rows:
        rid = str(row["run_id"])
        lbl = str(row["label"])
        w = withheld_by_run.get(rid, {}).get(lbl, _Withheld())
        ev_n = None if row["n"] is None else int(row["n"])
        ev_e = None if row["n_outcomes"] is None else int(row["n_outcomes"])
        eval_meta_map[(rid, lbl)] = (str(row["outcome_type"]), ev_n, ev_e)
        out_row = dict(row)
        if w.n:
            out_row["n"] = None
            out_row["n_outcomes"] = None
        elif w.outcomes:
            out_row["n_outcomes"] = None
        out_evals.append(out_row)

    # 4. Suppress subgroups via single-source _shareable_subgroups (ADR 0011)
    sub_by_eval: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in subgroups_rows:
        sub_by_eval[(str(row["run_id"]), str(row["label"]))].append(dict(row))

    suppressed_subgroups: dict[tuple[str, str], set[str]] = defaultdict(set)
    out_subgroups: list[dict[str, Any]] = []
    for (rid, lbl), srows in sub_by_eval.items():
        w = withheld_by_run.get(rid, {}).get(lbl, _Withheld())
        _, ev_n, ev_e = eval_meta_map.get((rid, lbl), ("binary", None, None))
        if w.n or w.outcomes:
            for r in srows:
                suppressed_subgroups[(rid, lbl)].add(str(r["subgroup"]))
                out_subgroups.append({**r, "n": None, "n_outcomes": None})
            continue
        if min_cell_count <= 1:
            out_subgroups.extend(srows)
            continue
        sub_tbl = pa.table(
            {
                "subgroup": pa.array([str(r["subgroup"]) for r in srows], pa.string()),
                "n": pa.array([None if r["n"] is None else int(r["n"]) for r in srows], pa.int64()),
                "n_outcomes": pa.array(
                    [None if r["n_outcomes"] is None else int(r["n_outcomes"]) for r in srows],
                    pa.int64(),
                ),
            }
        )
        sup_sub_tbl = _shareable_subgroups(
            sub_tbl,
            total=(ev_n or 0, ev_e or 0),
            withheld=w,
            rest=None,
            min_cell_count=min_cell_count,
        )
        for orig_r, sup_r in zip(srows, sup_sub_tbl.to_pylist(), strict=True):
            if sup_r["n"] is None or sup_r["n_outcomes"] is None:
                suppressed_subgroups[(rid, lbl)].add(str(orig_r["subgroup"]))
            out_subgroups.append({**orig_r, "n": sup_r["n"], "n_outcomes": sup_r["n_outcomes"]})

    # 5. Survival 4-atom & cross-horizon suppression
    hcounts_map: dict[tuple[str, str], dict[int, tuple[int, int, int]]] = defaultdict(dict)
    for row in hcounts_rows:
        hcounts_map[(str(row["run_id"]), str(row["label"]))][int(row["horizon"])] = (
            int(row["n"]),
            int(row["events_by_h"]),
            int(row["censored_before_h"]),
        )
    sub_hcounts_map: dict[tuple[str, str, str], dict[int, tuple[int, int, int]]] = defaultdict(dict)
    for row in sub_hcounts_rows:
        key = (str(row["run_id"]), str(row["label"]), str(row["subgroup"]))
        sub_hcounts_map[key][int(row["horizon"])] = (
            int(row["n"]),
            int(row["events_by_h"]),
            int(row["censored_before_h"]),
        )
    sup_horizons_overall: dict[tuple[str, str], tuple[frozenset[int], int | None]] = {}
    sup_horizons_sub: dict[tuple[str, str, str], tuple[frozenset[int], int | None]] = {}
    if min_cell_count > 1:
        for (rid, lbl), (otype, _, ev_e) in eval_meta_map.items():
            if otype != "survival":
                continue
            h_totals = hcounts_map.get((rid, lbl), {})
            if h_totals:
                hs = set(h_totals)
                sup_h = _suppressed_horizons_from_totals(hs, h_totals, ev_e, min_cell_count)
                sup_horizons_overall[(rid, lbl)] = (sup_h, max(hs))
        for (rid, lbl, sname), sh_totals in sub_hcounts_map.items():
            if sh_totals:
                hs = set(sh_totals)
                sub_e: int | None = None
                for sr in sub_by_eval.get((rid, lbl), ()):
                    if str(sr["subgroup"]) == sname and sr["n_outcomes"] is not None:
                        sub_e = int(sr["n_outcomes"])
                        break
                sup_h = _suppressed_horizons_from_totals(hs, sh_totals, sub_e, min_cell_count)
                sup_horizons_sub[(rid, lbl, sname)] = (sup_h, max(hs))

    # 6. Suppress metrics
    out_metrics: list[dict[str, Any]] = []
    for row in metrics_rows:
        rid = str(row["run_id"])
        lbl = str(row["label"])
        w = withheld_by_run.get(rid, {}).get(lbl, _Withheld())
        sname = row["subgroup"]
        h_val = row["horizon"]
        otype = eval_meta_map.get((rid, lbl), ("binary", None, None))[0]
        suppress_row = bool(w.n or w.outcomes)
        if (
            not suppress_row
            and sname is not None
            and str(sname) in suppressed_subgroups[(rid, lbl)]
        ):
            suppress_row = True
        if not suppress_row and otype == "survival" and min_cell_count > 1:
            if sname is None:
                sup_h, last_h = sup_horizons_overall.get((rid, lbl), (frozenset(), None))
            else:
                sup_h, last_h = sup_horizons_sub.get((rid, lbl, str(sname)), (frozenset(), None))
            if (h_val is not None and int(h_val) in sup_h) or (
                h_val is None and last_h is not None and last_h in sup_h
            ):
                suppress_row = True
        if suppress_row:
            out_metrics.append(
                {**row, "value": None, "lower": None, "upper": None, "reason": "suppressed"}
            )
        else:
            out_metrics.append(dict(row))

    # 7. Suppress attrition per run
    out_attrition: list[dict[str, Any]] = []
    for rid, arows in attr_by_run.items():
        atbl = pa.Table.from_pylist(
            [
                {
                    "step": r["step"],
                    "description": r["description"],
                    "entries": r["entries"],
                    "persons": r["persons"],
                    "outcomes": r["outcomes"],
                    "removed_entries": r["removed_entries"],
                    "removed_persons": r["removed_persons"],
                }
                for r in arows
            ]
        )
        sup_atbl = suppress_attrition(
            atbl,
            min_cell_count=min_cell_count,
            withhold_outcomes=run_outcomes_withheld.get(rid, False),
        )
        for orig, sup_r in zip(arows, sup_atbl.to_pylist(), strict=True):
            out_attrition.append(
                {
                    **orig,
                    "entries": sup_r["entries"],
                    "persons": sup_r["persons"],
                    "outcomes": sup_r["outcomes"],
                    "removed_entries": sup_r["removed_entries"],
                    "removed_persons": sup_r["removed_persons"],
                }
            )

    # 8. Suppress diagnostics
    out_diagnostics: list[dict[str, Any]] = []
    for row in diagnostics_rows:
        rid = str(row["run_id"])
        cid = str(row["check_id"])
        val = row["value"]
        hide = False
        if min_cell_count > 1:
            if cid in _OUTCOME_CHECKS and run_outcomes_withheld.get(rid, False):
                hide = True
            elif val is not None and 0 < abs(float(val)) < min_cell_count:
                hide = True
        if hide:
            out_diagnostics.append({**row, "value": None, "message": ""})
        else:
            out_diagnostics.append(dict(row))

    # 9. Redact failures (never export local error messages)
    out_failures = [{**row, "message": ""} for row in failures_rows]

    # 10. Redact runs & optionally re-save shareable models
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=".export-ledger-", dir=target.parent))
    tmp_zip = target.with_name(f".{target.name}.partial-{os.getpid()}")
    try:
        out_runs: list[dict[str, Any]] = []
        models_root = tmp_dir / "models"
        for idx_r, run in enumerate(runs_rows):
            rid = str(run["run_id"])
            exported_model_rel: str | None = None
            raw_rel = run.get("model_relpath")
            if include_models and model_saver is not None and isinstance(raw_rel, str) and raw_rel:
                safe_dir_name = hashlib.sha256(rid.encode("utf-8")).hexdigest()[:24]
                dest = models_root / f"{idx_r:06d}_{safe_dir_name}"
                model_saver(raw_rel, dest, min_cell_count, run_outcomes_withheld.get(rid, False))
                exported_model_rel = f"models/{dest.name}"
            out_runs.append(
                {
                    **run,
                    "fingerprint": None,
                    "ref_hash": None,
                    "split_hash": None,
                    "model_relpath": exported_model_rel,
                }
            )

        export_tables: dict[str, list[dict[str, Any]]] = {
            "runs": out_runs,
            "evaluations": out_evals,
            "metrics": out_metrics,
            "subgroups": out_subgroups,
            "attrition": out_attrition,
            "diagnostics": out_diagnostics,
            "failures": out_failures,
        }
        for tname, trows in export_tables.items():
            schema = canonical_table_schema(tname)
            if trows:
                cols = {f.name: [r.get(f.name) for r in trows] for f in schema}
                tbl = pa.Table.from_arrays(
                    [pa.array(cols[f.name], type=f.type) for f in schema], schema=schema
                )
            else:
                tbl = pa.Table.from_arrays(
                    [pa.array([], type=f.type) for f in schema], schema=schema
                )
            write_parquet(tbl, tmp_dir / f"{tname}.parquet")

        databases = sorted(
            {str(r["database"]) for r in out_runs if r.get("database")}
            | {str(f["database"]) for f in out_failures if f.get("database")}
        )
        manifest: dict[str, Any] = {
            "schema": "prognos.results/1.1",
            "format": "parquet",
            "study": meta.get("study_name") or "study",
            "identity": meta.get("study_identity") or "",
            "min_cell_count": int(min_cell_count),
            "prognos_version": prognos_version(),
            "exported_at": datetime.now(UTC).isoformat(),
            "databases": databases,
            "n_runs": len(out_runs),
            "n_failures": len(out_failures),
            "tables": [f"{t}.parquet" for t in export_tables],
            "include_models": bool(include_models and model_saver is not None),
        }
        (tmp_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(tmp_dir.rglob("*")):
                if file_path.is_file():
                    zf.write(file_path, file_path.relative_to(tmp_dir).as_posix())
        os.replace(tmp_zip, target)
    except BaseException:
        tmp_zip.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return target
