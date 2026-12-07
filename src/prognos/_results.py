"""Saving and loading whole results, for local use, and reading a study's exported zip.

A saved result holds patient-level data (the population, the partition, the predictions).
What is safe to share is written by `prognos._export` instead.

A saved development result::

    result/
      result.json                  schema "prognos.development_result/1.0", the Analysis,
                                   provenance, and what each part below needs to be rebuilt
      model/                       a model directory (Model.save, nothing suppressed)
      development/                 the model's development summary, unsuppressed:
        attrition.parquet, covariate_summary.parquet, performance.parquet, tuning.parquet
      data/                        PredictionData.save
      partition.parquet
      predictions/<label>.parquet  one per label (train, cv, test)
      evaluation/<label>/          metrics, calibration, calibration_curve, thresholds,
                                   subgroups (the size of each subgroup)
      diagnostics.json

A saved validation result::

    result/
      result.json                  schema "prognos.validation_result/1.0", the problem as
                                   applied, the source, the name, provenance, and what each
                                   part below needs to be rebuilt
      model/, development/         the model that was validated, as above
      data/                        PredictionData.save
      attrition.parquet, coverage.parquet, diagnostics.json
      predictions/validation.parquet
      evaluation/validation/
      recalibration/               with a recalibration: model/ and development/ of the
                                   recalibrated model, and evaluation/recalibrated/

``result.json`` is written last, after the other files are in a temporary directory that
is then renamed, so an interrupted save leaves no readable result.

The readers sit below ``_analysis`` and ``_validation`` in the layers, so they return the
arguments of the private constructors (``DevelopmentResult._create``) or the parts that
``prognos._validation.assembled`` takes, not the objects.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
import zlib
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, cast

from prognos._codec import decode, encode, from_json
from prognos._data import Attrition, AttritionStep, PredictionData
from prognos._diagnostics import Check, Diagnostics
from prognos._engine.parquet import read_parquet, write_parquet
from prognos._errors import DataError, MissingDependencyError, SpecError, check_format, message
from prognos._evaluation import Evaluation, MetricValue
from prognos._export import _TABLES, RESULTS_VERSION
from prognos._model import DevelopmentSummary, Model, Predictions
from prognos._persistence import read_model, save_model
from prognos._problem import Problem
from prognos._provenance import (
    provenance_from_dict,
    provenance_to_dict,
    source_from_dict,
    source_to_dict,
)
from prognos._split import Partition

if TYPE_CHECKING:
    import pyarrow as pa

    from prognos._analysis import Analysis, DevelopmentResult
    from prognos._model import Label
    from prognos._validation import ValidationResult

__all__ = [
    "RESULT_FILE",
    "load_development",
    "load_validation",
    "read_study_export",
    "save_development",
    "save_validation",
]

FORMAT_VERSION = (1, 0)
"""The format of the result directories this version writes: ``prognos.<kind>/1.0``."""
RESULT_FILE = "result.json"
"""The file that declares a saved result; written last."""
_KIND = "development_result"
_VALIDATION_KIND = "validation_result"
_EVALUATION_TABLES = ("calibration", "calibration_curve", "thresholds", "subgroups")

_WHAT = {_KIND: "development result", _VALIDATION_KIND: "validation result"}
_SAVER = {_KIND: "DevelopmentResult.save", _VALIDATION_KIND: "prognos.run with output="}


# --- Saving and loading a development ----------------------------------------------------


def save_development(result: DevelopmentResult, path: str | os.PathLike[str]) -> None:
    """Write a development result to a directory, patient-level parts included.

    An existing saved result at ``path`` is replaced. Any other existing non-empty path is
    refused, so that nothing unrelated is deleted.

    Raises:
        DataError: If ``path`` exists and is not a saved result.
    """
    _save(path, _KIND, lambda directory: _write_parts(result, directory))


def _save(path: str | os.PathLike[str], kind: str, write: Callable[[Path], dict[str, Any]]) -> None:
    """Write a result of ``kind`` into a staging folder, then move it to ``path``.

    ``write`` writes every part and returns the content of ``result.json``, which is
    written last. Only an empty path or a saved result of the same kind is replaced.
    """
    target = Path(path)
    if (
        target.exists()
        and (not target.is_dir() or any(target.iterdir()))
        and not _is_saved_result(target, kind)
    ):
        raise DataError(
            message(
                f"The path exists and is not a saved {_WHAT[kind]}.",
                "Saving would replace what is already there.",
                "Give a new path, an empty directory, or the directory of a result to replace.",
                str(target),
            )
        )
    # A staging folder of its own, so that two processes saving to one path do not write
    # into each other's files; the one that finishes last wins.
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=f".{target.name}.partial-", dir=target.parent))
    try:
        document = write(partial)
        (partial / RESULT_FILE).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    if target.exists():
        shutil.rmtree(target)
    os.replace(partial, target)


def _is_saved_result(directory: Path, kind: str = _KIND) -> bool:
    """Return whether a directory holds a result of ``kind`` written by prognos.

    A file named ``result.json`` is not enough: another tool's folder can hold one, and
    replacing it would delete that folder's content.
    """
    try:
        document = json.loads((directory / RESULT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    schema = document.get("schema") if isinstance(document, dict) else None
    return isinstance(schema, str) and schema.startswith(f"prognos.{kind}/")


def _write_model(model: Model, directory: Path) -> dict[str, Any]:
    """Write ``model/`` and ``development/`` under ``directory``; return what rebuilds it.

    Nothing is suppressed: this directory is local, and a loaded result must equal the
    saved one. The development summary is written again in full, because a model
    directory leaves out subgroup performance.
    """
    save_model(model, directory / "model", min_cell_count=0)
    development = model.development
    (directory / "development").mkdir()
    write_parquet(development.attrition.to_arrow(), directory / "development/attrition.parquet")
    write_parquet(
        development.covariate_summary, directory / "development/covariate_summary.parquet"
    )
    if development.performance is not None:
        write_parquet(development.performance, directory / "development/performance.parquet")
    if model.tuning is not None:
        # model.json holds the tuning table as JSON, which loses its column types.
        write_parquet(model.tuning, directory / "development/tuning.parquet")
    payload: dict[str, Any] = {
        "source": source_to_dict(development.source),
        "n": development.n,
        "n_outcomes": development.n_outcomes,
        "performance": development.performance is not None,
        "test_n": development.test_n,
        "test_n_outcomes": development.test_n_outcomes,
    }
    if development._test_horizon_counts is not None:
        payload["test_horizon_counts"] = [
            [int(h), int(n_h), int(e_h), int(c_h)]
            for h, (n_h, e_h, c_h) in development._test_horizon_counts.items()
        ]
    return payload


def _read_model(
    directory: Path, about: Mapping[str, Any], cv_predictions: Predictions | None = None
) -> Model:
    """Rebuild a model written by `_write_model`."""
    raw_h_counts = about.get("test_horizon_counts")
    h_counts = (
        None
        if raw_h_counts is None
        else {int(h): (int(n_h), int(e_h), int(c_h)) for h, n_h, e_h, c_h in raw_h_counts}
    )
    development = DevelopmentSummary(
        source=source_from_dict(about["source"]),
        attrition=_attrition(directory / "development/attrition.parquet"),
        n=int(about["n"]),
        n_outcomes=about["n_outcomes"],
        performance=read_parquet(directory / "development/performance.parquet")
        if about["performance"]
        else None,
        covariate_summary=read_parquet(directory / "development/covariate_summary.parquet"),
        # Recorded since the milestone 3 review; absent from older saved results.
        test_n=about.get("test_n"),
        test_n_outcomes=about.get("test_n_outcomes"),
        _test_horizon_counts=h_counts,
    )
    parts = read_model(directory / "model")
    parts.pop("development")
    if parts["tuning"] is not None:
        parts["tuning"] = read_parquet(directory / "development/tuning.parquet")
    return Model._create(**parts, development=development, cv_predictions=cv_predictions)


def _write_evaluation(evaluation: Evaluation, folder: Path) -> dict[str, Any]:
    """Write an evaluation's tables into ``folder``; return its other fields."""
    folder.mkdir(parents=True)
    write_parquet(evaluation.metrics, folder / "metrics.parquet")
    for name in _EVALUATION_TABLES:
        write_parquet(getattr(evaluation, name), folder / f"{name}.parquet")
    n, n_outcomes = evaluation._counts()
    payload: dict[str, Any] = {
        "outcome_type": evaluation.outcome_type,
        "n": n,
        "n_outcomes": n_outcomes,
        "confidence_level": evaluation.confidence_level,
        "bootstrap_samples": evaluation.bootstrap_samples,
    }
    if evaluation.ci_method is not None:
        payload["ci_method"] = evaluation.ci_method
    if evaluation.detail != "full":
        payload["detail"] = evaluation.detail
    if evaluation._horizon_counts is not None:
        payload["horizon_counts"] = [
            [int(h), int(n_h), int(e_h), int(c_h)]
            for h, (n_h, e_h, c_h) in evaluation._horizon_counts.items()
        ]
    if evaluation._subgroup_horizon_counts is not None:
        payload["subgroup_horizon_counts"] = [
            [str(s), int(h), int(n_s), int(e_s), int(c_s)]
            for (s, h), (n_s, e_s, c_s) in evaluation._subgroup_horizon_counts.items()
        ]
    return payload


def _write_predictions(rows: Predictions, directory: Path, label: str) -> dict[str, Any]:
    """Write one set of predictions (and its attrition) into ``directory``."""
    directory.mkdir(exist_ok=True)
    write_parquet(rows.to_arrow(), directory / f"{label}.parquet")
    attrition = rows.attrition
    if attrition is not None:
        write_parquet(attrition.to_arrow(), directory / f"{label}_attrition.parquet")
    about: dict[str, Any] = {
        "outcome_type": rows.outcome_type,
        "horizons": list(rows.horizons),
        "attrition": attrition is not None,
    }
    if rows._grid:
        about["grid"] = list(rows._grid)
    return about


def _read_predictions(directory: Path, label: str, about: Mapping[str, Any]) -> Predictions:
    import pyarrow as pa

    attrition = None
    if about["attrition"]:
        attrition = _attrition(directory / f"{label}_attrition.parquet")
    table = read_parquet(directory / f"{label}.parquet")
    # PyArrow < 18 widens dictionary<values=string, indices=int8> to indices=int32 on Parquet read.
    if "sex" in table.column_names and pa.types.is_dictionary(table.schema.field("sex").type):
        sex_type = pa.dictionary(pa.int8(), pa.string())
        if table.schema.field("sex").type != sex_type:
            idx = table.schema.get_field_index("sex")
            table = table.set_column(idx, "sex", table.column(idx).cast(sex_type))
    raw_grid = about.get("grid")
    if raw_grid is not None:
        grid = [int(d) for d in raw_grid]
    elif about["outcome_type"] == "survival":
        # Older saved results wrote risk_grid_<day> columns without listing grid in result.json.
        grid = sorted(
            int(name.removeprefix("risk_grid_"))
            for name in table.column_names
            if name.startswith("risk_grid_") and name.removeprefix("risk_grid_").isdigit()
        )
    else:
        grid = []
    return Predictions._create(
        table,
        outcome_type=about["outcome_type"],
        horizons=[int(h) for h in about["horizons"]],
        label=cast("Label", label),
        attrition=attrition,
        grid=grid,
    )


def _write_diagnostics(diagnostics: Diagnostics, path: Path) -> None:
    path.write_text(
        json.dumps([dataclasses.asdict(check) for check in diagnostics.checks], indent=2) + "\n",
        encoding="utf-8",
    )


def _read_diagnostics(path: Path) -> Diagnostics:
    return Diagnostics._create(
        [Check(**check) for check in json.loads(path.read_text(encoding="utf-8"))]
    )


def _write_parts(result: DevelopmentResult, directory: Path) -> dict[str, Any]:
    """Write every part except ``result.json`` and return the content of ``result.json``."""
    from prognos.models import SklearnClassifier

    about_model = _write_model(result.model, directory)
    evaluations = {
        label: _write_evaluation(evaluation, directory / "evaluation" / label)
        for label, evaluation in result.evaluation.items()
    }
    data = result._data
    if data is not None:
        data.save(directory / "data")
    partition = result._partition
    if partition is not None:
        write_parquet(partition.to_arrow(), directory / "partition.parquet")
    predictions: dict[str, Any] | None = None
    if result._predictions is not None:
        predictions = {
            label: _write_predictions(rows, directory / "predictions", label)
            for label, rows in result._predictions.items()
        }
    _write_diagnostics(result.diagnostics, directory / "diagnostics.json")
    analysis_estimator = result.analysis.estimator
    if isinstance(analysis_estimator, SklearnClassifier):
        from prognos._backends.sklearn import dump_skops

        dump_skops(analysis_estimator.classifier, directory / "analysis_classifier.skops")
        encoded_analysis = encode(dataclasses.replace(result.analysis, estimator=None))
        encoded_analysis["estimator"] = {
            "type": "SklearnClassifier",
            "shareable": False,
            "search": (
                None
                if analysis_estimator.search is None
                else {k: encode(v) for k, v in analysis_estimator.search.items()}
            ),
        }
    else:
        encoded_analysis = encode(result.analysis)
    return {
        "schema": "prognos.{}/{}.{}".format(_KIND, *FORMAT_VERSION),
        "prognos_version": result.provenance.prognos_version,
        "analysis": encoded_analysis,
        "provenance": provenance_to_dict(result.provenance),
        "development": about_model,
        "evaluation": evaluations,
        "predictions": predictions,
        "data": data is not None,
        "partition": partition is not None,
    }


def _read_document(source: Path, kind: str) -> dict[str, Any]:
    """Read and check ``result.json`` of a saved result of ``kind``."""
    try:
        document = json.loads((source / RESULT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DataError(
            message(
                f"The directory is not a saved {_WHAT[kind]}.",
                f"{RESULT_FILE} could not be read: {error}.",
                f"Pass the directory that {_SAVER[kind]} wrote.",
                str(source),
            )
        ) from error
    check_format(document, kind=kind, version=FORMAT_VERSION, path=source)
    return cast("dict[str, Any]", document)


def _damaged(error: Exception, what: str, fix: str, path: object) -> DataError:
    if isinstance(error, SpecError):
        why = f"Its specification could not be read: {error}"
    else:
        why = f"Reading it failed with {type(error).__name__}: {error}."
    return DataError(message(f"The {what} is incomplete or damaged.", why, fix, str(path)))


_READ_ERRORS = (
    OSError,
    KeyError,
    TypeError,
    ValueError,
    AttributeError,
    IndexError,
    zipfile.BadZipFile,
    zlib.error,
    EOFError,
    ImportError,
)
"""What reading a damaged file can raise; ``SpecError`` is a ``ValueError``."""


def load_development(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a saved development result and return the arguments of ``DevelopmentResult._create``.

    Raises:
        DataError: If the directory is not a saved result, or was written by an
            incompatible version.
    """
    source = Path(path)
    document = _read_document(source, _KIND)
    try:
        return _read_parts(source, document)
    except MissingDependencyError:
        raise
    except _READ_ERRORS as error:
        raise _damaged(
            error,
            "saved development result",
            "Save the result again with DevelopmentResult.save, and copy the whole directory.",
            source,
        ) from error


def _read_parts(source: Path, document: dict[str, Any]) -> dict[str, Any]:
    analysis_doc = document["analysis"]
    sklearn_estimator: Mapping[str, Any] | None = None
    if (
        isinstance(analysis_doc, Mapping)
        and isinstance(analysis_doc.get("estimator"), Mapping)
        and analysis_doc["estimator"].get("type") == "SklearnClassifier"
    ):
        sklearn_estimator = analysis_doc["estimator"]
        unknown_est_keys = sorted(set(sklearn_estimator) - {"type", "shareable", "search"})
        if unknown_est_keys:
            raise ValueError(
                f"SklearnClassifier in result.json has unexpected fields: {unknown_est_keys}"
            )
        if sklearn_estimator.get("shareable") is not False:
            raise ValueError("SklearnClassifier in result.json must declare shareable: false")
        analysis_doc = {**analysis_doc, "estimator": None}
    analysis = decode(analysis_doc, object)
    if type(analysis).__name__ != "Analysis":
        raise TypeError(f"result.json holds a {type(analysis).__name__}, not an Analysis")
    if sklearn_estimator is not None:
        from prognos._backends.sklearn import load_skops
        from prognos._tuning import Search
        from prognos.models import SklearnClassifier

        clf = load_skops(source / "analysis_classifier.skops")
        raw_search = sklearn_estimator.get("search")
        if raw_search is not None and not isinstance(raw_search, Mapping):
            raise TypeError("SklearnClassifier search must be a mapping or null")
        search = (
            None
            if raw_search is None
            else {str(k): cast("Search[Any]", decode(v, Search)) for k, v in raw_search.items()}
        )
        analysis = dataclasses.replace(
            cast("Any", analysis), estimator=SklearnClassifier(clf, search=search)
        )

    predictions: dict[str, Predictions] | None = None
    if document["predictions"] is not None:
        predictions = {
            label: _read_predictions(source / "predictions", label, about)
            for label, about in document["predictions"].items()
        }
    model = _read_model(
        source,
        document["development"],
        cv_predictions=None if predictions is None else predictions.get("cv"),
    )
    evaluation = {
        label: _evaluation(source / "evaluation" / label, label, about)
        for label, about in document["evaluation"].items()
    }
    return {
        "analysis": cast("Analysis", analysis),
        "model": model,
        "evaluation": evaluation,
        "diagnostics": _read_diagnostics(source / "diagnostics.json"),
        "data": PredictionData.load(source / "data") if document["data"] else None,
        "partition": Partition._create(read_parquet(source / "partition.parquet"))
        if document["partition"]
        else None,
        "predictions": predictions,
        "provenance": provenance_from_dict(document["provenance"]),
    }


def _attrition(path: Path) -> Attrition:
    return Attrition._create([AttritionStep(**row) for row in read_parquet(path).to_pylist()])


def _optional_int(value: Any) -> int | None:  # noqa: ANN401
    return None if value is None else int(value)


def _evaluation(folder: Path, label: str, about: dict[str, Any]) -> Evaluation:
    metrics = read_parquet(folder / "metrics.parquet").to_pylist()
    # A result saved before evaluations carried their subgroup sizes has no subgroups file.
    tables = {
        name: read_parquet(folder / f"{name}.parquet")
        for name in _EVALUATION_TABLES
        if name != "subgroups" or (folder / f"{name}.parquet").is_file()
    }
    raw_h = about.get("horizon_counts")
    h_counts = (
        None
        if raw_h is None
        else {int(h): (int(n_h), int(e_h), int(c_h)) for h, n_h, e_h, c_h in raw_h}
    )
    raw_sub_h = about.get("subgroup_horizon_counts")
    sub_h_counts = (
        None
        if raw_sub_h is None
        else {(str(s), int(h)): (int(n_s), int(e_s), int(c_s)) for s, h, n_s, e_s, c_s in raw_sub_h}
    )
    return Evaluation._create(
        outcome_type=about["outcome_type"],
        label=cast("Label", label),
        n=_optional_int(about["n"]),
        n_outcomes=_optional_int(about["n_outcomes"]),
        values=[MetricValue(**row) for row in metrics],
        calibration=tables["calibration"],
        calibration_curve=tables["calibration_curve"],
        thresholds=tables["thresholds"],
        confidence_level=float(about["confidence_level"]),
        subgroups=tables.get("subgroups"),
        bootstrap_samples=about.get("bootstrap_samples"),
        ci_method=about.get("ci_method"),
        detail=about.get("detail", "full"),
        horizon_counts=h_counts,
        subgroup_horizon_counts=sub_h_counts,
    )


# --- Saving and loading a validation -----------------------------------------------------


def save_validation(result: ValidationResult, path: str | os.PathLike[str]) -> None:
    """Write a validation, with its patient-level parts, to a local directory.

    Used by ``run`` to keep a finished validation, as ``save_development`` keeps a
    finished analysis. The directory declares ``"prognos.validation_result/1.0"`` and
    holds everything: the model, the data, the predictions, both evaluations, the
    coverage, the diagnostics, the attrition, and the recalibration with its model.
    Nothing is suppressed. An existing saved validation at ``path`` is replaced; any
    other existing non-empty path is refused. The files are written into a staging
    folder of their own and moved into place, ``result.json`` last.

    Raises:
        DataError: If ``path`` exists and is not a saved validation.
    """
    _save(path, _VALIDATION_KIND, lambda directory: _write_validation(result, directory))


def _write_validation(result: ValidationResult, directory: Path) -> dict[str, Any]:
    about_model = _write_model(result.model, directory)
    evaluation = _write_evaluation(result.evaluation, directory / "evaluation" / "validation")
    data = result._data
    if data is not None:
        data.save(directory / "data")
    predictions = None
    if result._predictions is not None:
        predictions = _write_predictions(
            result._predictions, directory / "predictions", "validation"
        )
    write_parquet(result.attrition.to_arrow(), directory / "attrition.parquet")
    write_parquet(result.coverage, directory / "coverage.parquet")
    _write_diagnostics(result.diagnostics, directory / "diagnostics.json")
    recalibration = result.recalibration
    about_recalibration = None
    if recalibration is not None:
        folder = directory / "recalibration"
        folder.mkdir()
        about_recalibration = {
            "method": recalibration.method,
            "parameters": dict(recalibration.parameters),
            "provenance": provenance_to_dict(recalibration.provenance),
            "model": _write_model(recalibration.model, folder),
            "evaluation": _write_evaluation(
                recalibration.evaluation, folder / "evaluation" / "recalibrated"
            ),
        }
        if recalibration.reference_horizon is not None:
            about_recalibration["reference_horizon"] = recalibration.reference_horizon
    return {
        "schema": "prognos.{}/{}.{}".format(_VALIDATION_KIND, *FORMAT_VERSION),
        "prognos_version": result.provenance.prognos_version,
        "problem": encode(result.problem),
        "source": source_to_dict(result._source),
        "same_source_as_development": result.same_source_as_development,
        "name": result._name,
        "provenance": provenance_to_dict(result.provenance),
        "model": about_model,
        "evaluation": evaluation,
        "predictions": predictions,
        "data": data is not None,
        "recalibration": about_recalibration,
    }


def load_validation(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a directory written by `save_validation`.

    Returns the parts that ``prognos._validation.assembled`` turns into a
    ``ValidationResult``: ``{"validation": {...}, "recalibration": {...} or None}``.

    Raises:
        DataError: If the directory is not a saved validation, was written by an
            incompatible version, or is damaged.
    """
    source = Path(path)
    document = _read_document(source, _VALIDATION_KIND)
    try:
        return _read_validation(source, document)
    except MissingDependencyError:
        raise
    except _READ_ERRORS as error:
        raise _damaged(
            error,
            "saved validation result",
            "Run the validation again, and copy the whole directory.",
            source,
        ) from error


def _read_validation(source: Path, document: dict[str, Any]) -> dict[str, Any]:
    predictions = None
    if document["predictions"] is not None:
        predictions = _read_predictions(
            source / "predictions", "validation", document["predictions"]
        )
    validation = {
        "model": _read_model(source, document["model"]),
        "problem": decode(document["problem"], Problem),
        "evaluation": _evaluation(
            source / "evaluation" / "validation", "validation", document["evaluation"]
        ),
        "coverage": read_parquet(source / "coverage.parquet"),
        "diagnostics": _read_diagnostics(source / "diagnostics.json"),
        "attrition": _attrition(source / "attrition.parquet"),
        "source": source_from_dict(document["source"]),
        "same_source_as_development": bool(document["same_source_as_development"]),
        "predictions": predictions,
        "data": PredictionData.load(source / "data") if document["data"] else None,
        "name": document["name"],
        "provenance": provenance_from_dict(document["provenance"]),
    }
    about = document["recalibration"]
    if about is None:
        return {"validation": validation, "recalibration": None}
    folder = source / "recalibration"
    recal_model = _read_model(folder, about["model"])
    raw_ref = about.get("reference_horizon")
    if raw_ref is None and recal_model._adjustment is not None:
        raw_ref = recal_model._adjustment.reference_horizon
    recalibration = {
        "model": recal_model,
        "evaluation": _evaluation(
            folder / "evaluation" / "recalibrated", "recalibrated", about["evaluation"]
        ),
        "method": about["method"],
        "parameters": {str(k): float(v) for k, v in about["parameters"].items()},
        "provenance": provenance_from_dict(about["provenance"]),
        "reference_horizon": None if raw_ref is None else int(raw_ref),
    }
    return {"validation": validation, "recalibration": recalibration}


# --- Reading a study's zip ---------------------------------------------------------------


_MAX_MEMBERS = 100_000
"""The most files a study zip may hold; a study of a few hundred items holds a few thousand."""

_MAX_UNPACKED = 4 << 30
"""The most bytes a study zip may unpack to in total (4 GiB). A study of a few hundred
models with their covariate tables unpacks to a few hundred megabytes."""


def read_study_export(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a zip written by ``prognos._export.export_study``.

    Returns ``{"name", "identity", "min_cell_count", "developments", "validations",
    "failures"}``: ``developments`` holds the arguments of ``DevelopmentResult._create``
    for each development (its patient-level parts ``None``), ``validations`` the parts
    that ``prognos._validation.assembled`` takes (patient-level parts ``None``), and
    ``failures`` one mapping per failed item with the columns of
    ``StudyResult.failures`` (``message`` is ``None``: the export leaves it out).
    ``min_cell_count`` is the study manifest's: the smallest minimum of its items.

    Everything is rebuilt from the files alone: the analysis, the model
    (``Model.load``), the evaluations, the attrition, the diagnostics, the coverage
    and the provenance. A cell the export suppressed is a missing value: an
    evaluation's ``n`` or ``n_outcomes`` raises ``DataError`` when it was withheld,
    and the support of the smoothed calibration curve, which is never exported, is
    given as the export's minimum cell count where the curve is shown and missing
    where it is not, so that exporting what was read gives the same tables. Every
    development, validation and evaluation carries ``exported_minimum``, the minimum
    in its item's own manifest: it can be shown at that minimum or a smaller one, as
    the export showed it, and not at a larger one. A validation whose recalibration the
    export withheld carries ``recalibration_withheld``, the recalibration's method.

    Before anything is unpacked, the zip may hold at most 100,000 files and unpack to
    at most 4 GiB in total (counted again as the files are written, since a zip's own
    records of its sizes can be false). Then every path must stay inside the folder it
    unpacks into; the manifest must be a study export of a results schema this version
    reads (``prognos.results/1.x``), with a name, an identity, a minimum cell count and
    a list of items of the right types; every file must be listed in it with its
    SHA-256; every item must be listed once; every folder under ``development/`` and
    ``validation/`` must be an item; and each item's own manifest must match its files,
    its kind, its id and its minimum.

    Raises:
        DataError: If the file is not a study export, was written by an incompatible
            version, is larger than the limits above, holds a path that leaves its
            folder, or does not match its manifests.
        MissingDependencyError: If a model in it needs an extension that is not
            installed.
    """
    source = Path(path)
    if not source.is_file() or not zipfile.is_zipfile(source):
        raise _not_a_study_export("It is not a zip file.", source)
    with tempfile.TemporaryDirectory(prefix="prognos-collect-") as work:
        root = Path(work) / "study"
        try:
            _unpack(source, root)
            manifest_path = root / "manifest.json"
            if manifest_path.is_file():
                raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if (
                    isinstance(raw_manifest, dict)
                    and raw_manifest.get("format") == "parquet"
                    and str(raw_manifest.get("schema", "")).startswith("prognos.results/1.")
                ):
                    return _read_parquet_study_export(root, raw_manifest, source)
            manifest = _checked_manifest(root, kind="study", path=source)
            header = _study_header(manifest, source)
            developments: list[dict[str, Any]] = []
            validations: list[dict[str, Any]] = []
            for item in header["items"]:
                folder = _inside(root, item["path"], source)
                kind = item["kind"]
                own = _checked_manifest(folder, kind=kind, path=source)
                minimum = own.get("min_cell_count")
                if (
                    not _whole(minimum)
                    or own.get("analysis_id") != item["id"]
                    or item.get("min_cell_count", minimum) != minimum
                ):
                    raise _not_a_study_export(
                        f"The item {item['path']} does not match its own manifest: its id or "
                        "its minimum cell count differs, or the minimum is not a whole "
                        "number of 0 or more.",
                        source,
                    )
                assert isinstance(minimum, int)
                if kind == "development":
                    developments.append(_read_development_export(folder, minimum))
                else:
                    validations.append(_read_validation_export(folder, own, minimum))
            failures = [
                {**row, "message": None} for row in _csv_rows(root / "failure.csv", "failure")
            ]
        except (DataError, MissingDependencyError):
            raise
        except _READ_ERRORS as error:
            raise _damaged(
                error,
                "study export",
                "Ask the site for the zip again, as StudyResult.export wrote it.",
                source,
            ) from error
    return {
        "name": header["name"],
        "identity": header["identity"],
        "min_cell_count": header["min_cell_count"],
        "developments": developments,
        "validations": validations,
        "failures": failures,
    }


def _read_parquet_study_export(
    root: Path, manifest: Mapping[str, Any], source: Path
) -> dict[str, Any]:
    """Read a compact Parquet study export (``prognos.results/1.1``)."""
    from prognos._engine.ledger import canonical_table_schema, empty_table

    name = manifest.get("study")
    identity = manifest.get("identity")
    min_cell = manifest.get("min_cell_count")
    if (
        not isinstance(name, str)
        or not name
        or not isinstance(identity, str)
        or not isinstance(min_cell, int)
        or isinstance(min_cell, bool)
        or min_cell < 0
    ):
        raise _not_a_study_export(
            "The Parquet study manifest is missing study, identity, or min_cell_count.",
            source,
        )
    table_names = (
        "runs",
        "evaluations",
        "metrics",
        "subgroups",
        "attrition",
        "diagnostics",
        "failures",
    )
    tables: dict[str, pa.Table] = {}
    for tname in table_names:
        file_path = _inside(root, f"{tname}.parquet", source)
        if file_path.is_file():
            tables[tname] = read_parquet(file_path, canonical_table_schema(tname))
        else:
            tables[tname] = empty_table(tname)
    databases = [str(d) for d in manifest.get("databases", []) if isinstance(d, str)]
    return {
        "format": "parquet",
        "name": name,
        "identity": identity,
        "min_cell_count": int(min_cell),
        "databases": databases,
        "tables": tables,
    }


def _whole(value: object) -> bool:
    """Return whether a manifest's value is a whole number of 0 or more."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _study_header(manifest: Mapping[str, Any], source: Path) -> dict[str, Any]:
    """Check the fields of a study's manifest beyond its files, and return them.

    The name and identity are text, the minimum cell count a whole number of 0 or
    more, and the items a list of mappings with a kind (``development`` or
    ``validation``), an id, a name (text or missing) and a folder under the folder of
    its kind, each folder listed once. Every folder under ``development/`` and
    ``validation/`` that holds a file must be an item.
    """

    def wrong(field: str, value: object) -> DataError:
        return _not_a_study_export(
            f"Its manifest's {field} is missing or of the wrong type: got {value!r}.", source
        )

    name, identity = manifest.get("name"), manifest.get("identity")
    minimum, items = manifest.get("min_cell_count"), manifest.get("items")
    if not isinstance(name, str):
        raise wrong("name", name)
    if not isinstance(identity, str):
        raise wrong("identity", identity)
    if not _whole(minimum):
        raise wrong("min_cell_count", minimum)
    if not isinstance(items, list):
        raise wrong("items", items)
    folders: set[str] = set()
    for item in items:
        if (
            not isinstance(item, dict)
            or item.get("kind") not in ("development", "validation")
            or not isinstance(item.get("id"), str)
            or not isinstance(item.get("path"), str)
            or not isinstance(item.get("name"), (str, type(None)))
            or not _whole(item.get("min_cell_count", 0))
        ):
            raise wrong("item", item)
        folder = item["path"]
        if folder in folders:
            raise _not_a_study_export(
                f"Its manifest lists the item {folder} twice; it would be counted twice.",
                source,
            )
        if len(PurePosixPath(folder).parts) != 2 or PurePosixPath(folder).parts[0] != item["kind"]:
            raise _not_a_study_export(
                f"Its manifest lists the {item['kind']} item {folder!r}, which is not a "
                f"folder directly under {item['kind']}/.",
                source,
            )
        folders.add(folder)
    present = set()
    for entry in manifest["files"]:
        parts = PurePosixPath(str(entry["path"])).parts
        if len(parts) > 2 and parts[0] in ("development", "validation"):
            present.add("/".join(parts[:2]))
    unlisted = sorted(present - folders)
    if unlisted:
        raise _not_a_study_export(
            f"It holds item folders that its manifest does not list as items: {unlisted}. "
            "Their results would be left out without a word.",
            source,
        )
    return {"name": name, "identity": identity, "min_cell_count": minimum, "items": items}


def _not_a_study_export(why: str, path: object) -> DataError:
    return DataError(
        message(
            "The file is not a study export prognos can read.",
            why,
            "Pass the zip that StudyResult.export (or prognos run) wrote, unchanged.",
            str(path),
        )
    )


def _unpack(source: Path, root: Path) -> None:
    """Unpack a zip into ``root``, refusing any path that would leave it.

    A zip with more than ``_MAX_MEMBERS`` files, or whose files declare more than
    ``_MAX_UNPACKED`` bytes in total, is refused before anything is written; and so is
    one whose files turn out larger as they are written, since the declared sizes can
    be false. Files are copied in blocks, never read whole into memory.
    """
    root.mkdir(parents=True)
    with zipfile.ZipFile(source) as archive:
        infos = archive.infolist()
        declared = sum(info.file_size for info in infos)
        if len(infos) > _MAX_MEMBERS or declared > _MAX_UNPACKED:
            raise _too_large(len(infos), declared, source)
        for info in infos:
            name = info.filename
            parts = PurePosixPath(name).parts
            if (
                not parts
                or name.startswith(("/", "\\"))
                or "\\" in name
                or ":" in parts[0]
                or any(part in ("..", ".", "") for part in parts)
            ):
                raise _not_a_study_export(
                    f"It holds the path {name!r}, which would be written outside the "
                    "folder it is unpacked into.",
                    source,
                )
        written = 0
        for info in infos:
            if info.is_dir():
                continue
            target = root.joinpath(*PurePosixPath(info.filename).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as reader, target.open("wb") as writer:
                while block := reader.read(1 << 20):
                    written += len(block)
                    if written > _MAX_UNPACKED:
                        raise _too_large(len(infos), written, source)
                    writer.write(block)


def _too_large(members: int, size: int, source: Path) -> DataError:
    return DataError(
        message(
            "The zip is larger than a study export may be.",
            f"A study export may hold at most {_MAX_MEMBERS:,} files and unpack to at most "
            f"{_MAX_UNPACKED:,} bytes in total; this one holds {members:,} files and "
            f"unpacks to at least {size:,} bytes, and unpacking it could fill the disk.",
            "Pass the zip that StudyResult.export (or prognos run) wrote, unchanged.",
            str(source),
        )
    )


def _inside(root: Path, relative: str, source: Path) -> Path:
    """Return ``root / relative``, refusing a path that leaves ``root``."""
    parts = PurePosixPath(relative).parts
    if not parts or any(part in ("..", ".", "") for part in parts) or relative.startswith("/"):
        raise _not_a_study_export(f"Its manifest names the path {relative!r}.", source)
    return root.joinpath(*parts)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _checked_manifest(directory: Path, *, kind: str, path: Path) -> dict[str, Any]:
    """Read ``manifest.json`` of an export of ``kind``; check its files and their SHA-256."""
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise _not_a_study_export(f"A manifest.json could not be read: {error}.", path) from error
    check_format(manifest, kind="results", version=RESULTS_VERSION, path=path)
    if manifest.get("kind") != kind:
        raise _not_a_study_export(
            f"A manifest.json declares the kind {manifest.get('kind')!r}, not {kind!r}.", path
        )
    listed = {str(entry["path"]): str(entry["sha256"]) for entry in manifest["files"]}
    present = {
        p.relative_to(directory).as_posix()
        for p in directory.rglob("*")
        if p.is_file() and p.relative_to(directory).as_posix() != "manifest.json"
    }
    if kind == "study":
        missing, unlisted = set(listed) - present, present - set(listed)
    else:
        # The study's manifest covers every file; an item's covers its own folder.
        missing, unlisted = set(listed) - present, set()
    if missing or unlisted:
        raise _not_a_study_export(
            f"Its files do not match its manifest: missing {sorted(missing)}, not listed "
            f"{sorted(unlisted)}.",
            path,
        )
    for relative, digest in listed.items():
        if _sha256(_inside(directory, relative, path)) != digest:
            raise _not_a_study_export(
                f"The file {relative} was changed after it was written (its SHA-256 differs "
                "from the manifest's).",
                path,
            )
    return cast("dict[str, Any]", manifest)


def _cell(text: str, kind: str) -> Any:  # noqa: ANN401
    """Return a CSV cell as the value it was written from; an empty cell is missing."""
    if text == "":
        return None
    if kind == "integer":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "boolean":
        return text == "true"
    return text


_FAILURE_TYPES = {
    "analysis": "string",
    "database": "string",
    "kind": "string",
    "stage": "string",
    "error": "string",
}


_OPTIONAL_COLUMNS: Mapping[str, frozenset[str]] = {
    "recalibration": frozenset({"reference_horizon"}),
}


def _csv_rows(path: Path, table: str) -> list[dict[str, Any]]:
    """Read an exported table, with each column's type from the export's description."""
    types = _FAILURE_TYPES if table == "failure" else {c.name: c.type for c in _TABLES[table]}
    optional = _OPTIONAL_COLUMNS.get(table, frozenset())
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [
        {
            name: _cell(row.get(name, "") if name in optional else row[name], kind)
            for name, kind in types.items()
        }
        for row in rows
    ]


def _arrow(rows: list[dict[str, Any]], fields: Mapping[str, pa.DataType]) -> pa.Table:
    import pyarrow as pa

    schema = pa.schema([pa.field(name, kind) for name, kind in fields.items()])
    return pa.Table.from_pylist([{n: r.get(n) for n in fields} for r in rows], schema)


def _evaluations_from_export(folder: Path, min_cell_count: int) -> dict[str, Evaluation]:
    """Rebuild the evaluations of an export, by label, with suppressed cells missing."""
    import pyarrow as pa

    i64, f64 = pa.int64(), pa.float64()
    by_label: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for table in ("metric", "calibration", "calibration_curve", "threshold", "subgroup"):
        for row in _csv_rows(folder / f"{table}.csv", table):
            by_label.setdefault(row["label"], {}).setdefault(table, []).append(row)
    evaluations: dict[str, Evaluation] = {}
    for about in _csv_rows(folder / "evaluation.csv", "evaluation"):
        label = about["label"]
        tables = by_label.get(label, {})
        curve = tables.get("calibration_curve", [])
        support = max(min_cell_count, 1)
        for row in curve:
            # The support is never exported: a shown point had at least the minimum.
            row["n"] = None if row["observed_risk"] is None else support
        evaluations[label] = Evaluation._create(
            outcome_type=about["outcome_type"],
            label=cast("Label", label),
            n=about["n"],
            n_outcomes=about["n_outcomes"],
            values=[
                MetricValue(
                    metric=row["metric"],
                    value=row["value"],
                    lower=row["lower"],
                    upper=row["upper"],
                    horizon=row["horizon"],
                    subgroup=row["subgroup"],
                    reason=row["reason"],
                )
                for row in tables.get("metric", [])
            ],
            calibration=_arrow(
                tables.get("calibration", []),
                {
                    "horizon": i64,
                    "risk_group": i64,
                    "min_risk": f64,
                    "max_risk": f64,
                    "n": i64,
                    "n_outcomes": i64,
                    "n_censored": i64,
                    "mean_risk": f64,
                    "observed_risk": f64,
                    "lower": f64,
                    "upper": f64,
                },
            ),
            calibration_curve=_arrow(
                curve,
                {
                    "horizon": i64,
                    "risk": f64,
                    "observed_risk": f64,
                    "lower": f64,
                    "upper": f64,
                    "n": i64,
                },
            ),
            thresholds=_arrow(
                tables.get("threshold", []),
                {
                    "horizon": i64,
                    "threshold": f64,
                    "true_positives": i64,
                    "false_positives": i64,
                    "true_negatives": i64,
                    "false_negatives": i64,
                    "sensitivity": f64,
                    "specificity": f64,
                    "positive_predictive_value": f64,
                    "negative_predictive_value": f64,
                    "net_benefit": f64,
                },
            ),
            confidence_level=float(about["confidence_level"]),
            subgroups=_arrow(
                tables.get("subgroup", []),
                {"subgroup": pa.string(), "n": i64, "n_outcomes": i64},
            ),
            bootstrap_samples=about["bootstrap_samples"],
            ci_method=about.get("ci_method"),
            detail=about.get("detail") or "full",
            exported_minimum=min_cell_count,
        )
    return evaluations


def _diagnostics_from_export(folder: Path) -> Diagnostics:
    return Diagnostics._create(
        [
            Check(
                id=row["check_id"],
                status=row["status"],
                message=row["message"] or "",
                value=row["value"],
            )
            for row in _csv_rows(folder / "diagnostic.csv", "diagnostic")
        ]
    )


def _provenance_from_export(path: Path) -> Any:  # noqa: ANN401
    document = json.loads(path.read_text(encoding="utf-8"))
    document.pop("schema", None)
    return provenance_from_dict(document)


def _read_development_export(folder: Path, minimum: int) -> dict[str, Any]:
    """Rebuild one development from its export: the arguments of ``DevelopmentResult._create``."""
    analysis = from_json(
        (folder / "analysis.json").read_text(encoding="utf-8"), object, kind="analysis"
    )
    if type(analysis).__name__ != "Analysis":
        raise TypeError(f"analysis.json holds a {type(analysis).__name__}, not an Analysis")
    return {
        "analysis": analysis,
        "model": Model._load_shareable(folder / "model"),
        "evaluation": _evaluations_from_export(folder, minimum),
        "diagnostics": _diagnostics_from_export(folder),
        "data": None,
        "partition": None,
        "predictions": None,
        "provenance": _provenance_from_export(folder / "provenance.json"),
        "exported_minimum": minimum,
    }


def _read_validation_export(
    folder: Path, manifest: Mapping[str, Any], minimum: int
) -> dict[str, Any]:
    """Rebuild one validation from its export: the parts ``assembled`` takes.

    A recalibration the export withheld (``withheld`` in ``validation.csv``) comes back
    as ``recalibration_withheld``: its method, from ``recalibration.csv``, which keeps
    the method of a withheld recalibration without its parameters.
    """
    import pyarrow as pa

    evaluations = _evaluations_from_export(folder, minimum)
    (about,) = _csv_rows(folder / "validation.csv", "validation")
    coverage = _arrow(
        _csv_rows(folder / "coverage.csv", "coverage"),
        {
            "covariate_id": pa.int64(),
            "name": pa.string(),
            "analysis": pa.string(),
            "concept_id": pa.int64(),
            "importance": pa.float64(),
            "development_mean": pa.float64(),
            "validation_mean": pa.float64(),
            "status": pa.string(),
        },
    )
    steps = [
        AttritionStep(
            step=str(row["step"]),
            description=str(row["description"] or ""),
            entries=row["entries"],
            persons=row["persons"],
            outcomes=row["outcomes"],
            removed_entries=row["removed_entries"],
            removed_persons=row["removed_persons"],
        )
        for row in _csv_rows(folder / "attrition.csv", "attrition")
    ]
    validation = {
        "model": Model._load_shareable(folder / "model"),
        "problem": from_json(
            (folder / "problem.json").read_text(encoding="utf-8"), Problem, kind="problem"
        ),
        "evaluation": evaluations["validation"],
        "coverage": coverage,
        "diagnostics": _diagnostics_from_export(folder),
        "attrition": Attrition._create(steps),
        "source": source_from_dict(manifest.get("data_source")),
        "same_source_as_development": bool(about["same_source_as_development"]),
        "predictions": None,
        "data": None,
        "name": about["name"],
        "provenance": _provenance_from_export(folder / "provenance.json"),
        "exported_minimum": minimum,
        "recalibration_withheld": None,
        "recalibration_withheld_horizon": None,
    }
    if about["recalibration"] == "withheld":
        recal_rows = _csv_rows(folder / "recalibration.csv", "recalibration")
        methods = [row["method"] for row in recal_rows]
        if len(methods) != 1 or not methods[0] or (folder / "recalibration.json").is_file():
            raise ValueError(
                "validation.csv says the recalibration was withheld, but recalibration.csv "
                "does not hold its method alone, or recalibration.json is present"
            )
        validation["recalibration_withheld"] = methods[0]
        raw_ref = recal_rows[0].get("reference_horizon")
        validation["recalibration_withheld_horizon"] = None if raw_ref is None else int(raw_ref)
        return {"validation": validation, "recalibration": None}
    if not (folder / "recalibration.json").is_file():
        return {"validation": validation, "recalibration": None}
    document = json.loads((folder / "recalibration.json").read_text(encoding="utf-8"))
    recal_model = Model._load_shareable(folder / "recalibrated_model")
    raw_ref = document.get("reference_horizon")
    if raw_ref is None and recal_model._adjustment is not None:
        raw_ref = recal_model._adjustment.reference_horizon
    recalibration = {
        "model": recal_model,
        "evaluation": evaluations["recalibrated"],
        "method": document["method"],
        "parameters": {str(k): float(v) for k, v in document["parameters"].items()},
        "provenance": provenance_from_dict(document["provenance"]),
        "reference_horizon": None if raw_ref is None else int(raw_ref),
    }
    return {"validation": validation, "recalibration": recalibration}
