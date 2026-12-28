"""Writing and reading the model directory: data files only, no code and no pickle."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from prognos._codec import decode, encode
from prognos._data import Attrition, AttritionStep
from prognos._engine.parquet import read_parquet, write_parquet
from prognos._errors import DataError, check_format, is_int, message
from prognos._export import (
    _suppressed_horizons_from_totals,
    check_minimum,
    model_outcomes_withheld,
    suppress_attrition,
    suppress_covariate_summary,
)
from prognos._problem import Problem, check_survival_follow_up
from prognos._provenance import (
    provenance_from_dict,
    provenance_to_dict,
    source_from_dict,
    source_to_dict,
)
from prognos.covariates import Covariates
from prognos.extend import Estimator
from prognos.preprocessing import PreprocessingStep

if TYPE_CHECKING:
    import pyarrow as pa

    from prognos._database import DataSource
    from prognos._model import Model
    from prognos.extend import OutcomeType

__all__ = ["Adjustment", "read_model", "save_model"]

FORMAT_VERSION = (1, 1)
"""The newest format of the model directory that this version reads and writes.

``prognos.model/1.0`` is a model as fitted. ``prognos.model/1.1`` adds
``recalibration.json`` and is written only for a recalibrated model, so that a reader
that does not know the file refuses the directory instead of giving the risks of the
model before recalibration.
"""

_RECALIBRATION_FILE = "recalibration.json"

# Concrete pre-Tier-2 defaults for GBDT fields that were added or changed defaults
# (including fields whose dataclass default became a Search object). Applied ONLY
# when loading saved models and ONLY for keys absent from model.json["estimator"].
_LEGACY_ESTIMATOR_DEFAULTS: dict[str, Mapping[str, Any]] = {
    "XGBoost": {
        "reg_lambda": 1.0,
        "colsample_bynode": 1.0,
        "max_bin": 256,
        "bagging_folds": 1,
        "calibrate": "none",
        "min_child_weight": 1.0,
        "max_depth": 6,
        "learning_rate": 0.1,
    },
    "LightGBM": {
        "reg_lambda": 1.0,
        "max_bin": 255,
        "bagging_folds": 1,
        "calibrate": "none",
        "min_child_weight": 1.0,
        "num_leaves": 31,
        "learning_rate": 0.1,
    },
    "SurvivalXGBoost": {
        "method": "discrete",
        "reg_lambda": 1.0,
        "colsample_bynode": 1.0,
        "max_bin": 256,
        "max_depth": 6,
        "learning_rate": 0.1,
    },
    "SurvivalLightGBM": {
        "method": "discrete",
        "reg_lambda": 1.0,
        "max_bin": 255,
        "num_leaves": 31,
        "learning_rate": 0.1,
    },
}


def _normalize_legacy_estimator_payload(raw_estimator: dict[str, Any]) -> dict[str, Any]:
    """Backfill absent pre-Tier-2 GBDT keys with their historical concrete defaults."""
    est_type = raw_estimator.get("type")
    if not isinstance(est_type, str):
        return raw_estimator
    defaults = _LEGACY_ESTIMATOR_DEFAULTS.get(est_type)
    if defaults is None:
        return raw_estimator
    missing = {key: value for key, value in defaults.items() if key not in raw_estimator}
    if not missing:
        return raw_estimator
    return {**raw_estimator, **missing}


@dataclass(frozen=True, slots=True, kw_only=True)
class Adjustment:
    """A recalibration that a model applies to its risks (produced by `recalibrate`).

    A risk becomes ``intercept + slope * transform(risk)``, mapped back to a probability,
    where the transform is the logit for a binary model and the complementary log-log for a
    survival model. For survival models with a slope different from 1, the shift is
    anchored at ``reference_horizon`` and scaled proportionally across horizons.

    Attributes:
        method: ``"intercept"`` (the slope is 1) or ``"slope"``.
        intercept: The fitted intercept.
        slope: The fitted slope.
        source: The database the adjustment was fitted on.
        original: The specification hash of the model before recalibration.
        reference_horizon: Days at risk used to anchor a survival recalibration, or
            ``None`` for binary recalibration (and legacy unanchored adjustments).
    """

    method: Literal["intercept", "slope"]
    intercept: float
    slope: float
    source: DataSource | None
    original: str
    reference_horizon: int | None = None


def _shareable_performance(
    performance: pa.Table | None,
    *,
    withheld: bool,
    test_known: bool,
    min_cell_count: int,
    outcome_type: OutcomeType = "binary",
    test_n_outcomes: int | None = None,
    test_horizon_counts: Mapping[int, tuple[int, int, int]] | None = None,
    exported_minimum: int | None = None,
    already_suppressed: bool = False,
) -> list[dict[str, Any]] | None:
    """Return the performance rows that may be written to a model that will be shared.

    Rows for subgroups are left out: a subgroup's metrics give away its outcome rate, and
    with it small counts. They belong in an export, which suppresses by subgroup size.
    Everything is left out when the outcome counts are withheld
    (`model_outcomes_withheld`), and, with a minimum above 1, when
    the test set's counts are not known: the metrics give its outcome rate back
    (calibration-in-the-large with the observed / expected ratio), so they are written
    only when the test set's own counts are known to be allowed.

    For survival models above minimum 1, each horizon is suppressed when its 4-atom
    counts or cross-horizon differences are small (via ``test_horizon_counts``), and
    horizon-free summary metrics are suppressed when the last horizon is suppressed;
    models loaded without per-horizon counts keep already-suppressed performance only up
    to the minimum they were saved with, and fail closed otherwise.
    """
    if performance is None or withheld or (min_cell_count > 1 and not test_known):
        return None
    rows: list[dict[str, Any]] = [
        dict(row) for row in performance.to_pylist() if row.get("subgroup") is None
    ]
    if outcome_type == "survival" and min_cell_count > 1 and not already_suppressed:
        if test_horizon_counts is not None:
            all_horizons = {int(r["horizon"]) for r in rows if r.get("horizon") is not None} | set(
                test_horizon_counts
            )
            sup_h = _suppressed_horizons_from_totals(
                all_horizons, test_horizon_counts, test_n_outcomes, min_cell_count
            )
            last_h = max(all_horizons) if all_horizons else None
            for row in rows:
                row_h = row.get("horizon")
                if (row_h is not None and int(row_h) in sup_h) or (
                    row_h is None and last_h is not None and last_h in sup_h
                ):
                    row.update(value=None, lower=None, upper=None, reason="suppressed")
        elif exported_minimum is not None and exported_minimum >= min_cell_count:
            pass
        else:
            return None
    return rows


def _is_saved_model(directory: Path) -> bool:
    """Return whether ``directory`` holds a saved prognos model directory."""
    try:
        document = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return False
    schema = document.get("schema") if isinstance(document, dict) else None
    return isinstance(schema, str) and schema.startswith("prognos.model/")


def save_model(
    model: Model,
    path: str | os.PathLike[str],
    *,
    min_cell_count: int,
    withhold_outcomes: bool | None = None,
    covariate_summary: pa.Table | None = None,
    performance: pa.Table | None = None,
    compact: bool = False,
    shared_reference: str | None = None,
) -> None:
    """Write a model directory. See ``Model.save``.

    ``covariate_summary``, when given, is written as it is in place of the model's own
    summary suppressed here. ``performance``, when given, is written (overall rows only)
    in place of re-suppressing ``development.performance`` here. An export passes the
    tables it shows, which are also checked against the other tables of the export, so
    that the model directory inside an export cannot give back what the tables beside
    it hide.

    ``withhold_outcomes`` leaves out everything that depends on outcomes; ``None``
    decides by `model_outcomes_withheld`. An export passes its
    own decision, which includes that one, so that its model directory and its tables
    agree.
    """
    check_minimum(min_cell_count)
    development = model.development
    withheld = (
        model_outcomes_withheld(development, min_cell_count=min_cell_count)
        if withhold_outcomes is None
        else withhold_outcomes
    )
    target = Path(path)
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        if not _is_saved_model(target):
            raise DataError(
                message(
                    "The path exists and is not a saved model.",
                    "Saving would mix the model's files with what is already there.",
                    "Give a new path, an empty directory, or the directory of a model to replace.",
                    str(target),
                )
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=f".{target.name}.partial-", dir=target.parent))
    try:
        estimator_directory = partial / "estimator"
        estimator_directory.mkdir(exist_ok=True)
        # Saving the estimator first means a model that cannot be saved leaves no model.json.
        model.fitted_estimator.save(estimator_directory)

        attrition = suppress_attrition(
            development.attrition.to_arrow(),
            min_cell_count=min_cell_count,
            withhold_outcomes=withheld,
        )
        test_known = development.test_n is not None and development.test_n_outcomes is not None
        shared_performance = _shareable_performance(
            development.performance if performance is None else performance,
            withheld=withheld,
            test_known=test_known,
            min_cell_count=min_cell_count,
            outcome_type=model.outcome_type,
            test_n_outcomes=development.test_n_outcomes,
            test_horizon_counts=development._test_horizon_counts,
            exported_minimum=development._exported_minimum,
            already_suppressed=performance is not None,
        )
        # The test set's counts are written with its performance: both are allowed then.
        test_shown = shared_performance is not None or min_cell_count <= 1
        (partial / "development.json").write_text(
            json.dumps(
                {
                    "source": source_to_dict(development.source),
                    "n": development.n,
                    "n_outcomes": None if withheld else development.n_outcomes,
                    "min_cell_count": min_cell_count,
                    "attrition": attrition.to_pylist(),
                    "performance": shared_performance,
                    "test_n": development.test_n if test_shown else None,
                    "test_n_outcomes": development.test_n_outcomes if test_shown else None,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if covariate_summary is not None:
            summary = covariate_summary
        elif compact:
            summary = development.covariate_summary.slice(0, 0)
        else:
            summary = suppress_covariate_summary(
                development.covariate_summary,
                n=development.n,
                n_outcomes=development.n_outcomes,
                min_cell_count=min_cell_count,
                withhold_outcomes=withheld,
            )
        write_parquet(summary, partial / "covariate_summary.parquet")
        if shared_reference is None:
            write_parquet(model._input_reference, partial / "covariates.parquet")
        (partial / "preprocessing.json").write_text(
            json.dumps([dict(step.state()) for step in model._fitted_steps], indent=2),
            encoding="utf-8",
        )
        tuning = model.tuning
        tuning_rows = None if tuning is None else tuning.to_pylist()
        if tuning_rows is not None and withheld:
            # Cross-validated scores are computed from the training outcomes.
            for row in tuning_rows:
                row["score"] = None
        adjustment = model._adjustment
        if adjustment is not None:
            payload: dict[str, Any] = {
                "method": adjustment.method,
                "intercept": adjustment.intercept,
                "slope": adjustment.slope,
                "source": source_to_dict(adjustment.source),
                "original": adjustment.original,
            }
            if adjustment.reference_horizon is not None:
                payload["reference_horizon"] = adjustment.reference_horizon
            (partial / _RECALIBRATION_FILE).write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
        from prognos.models import SklearnClassifier

        is_sklearn = isinstance(model.estimator, SklearnClassifier)
        encoded_estimator: dict[str, Any] = (
            {
                "type": "SklearnClassifier",
                "shareable": False,
                "classifier_type": (
                    f"{type(model.estimator.classifier).__module__}."
                    f"{type(model.estimator.classifier).__qualname__}"
                ),
            }
            if is_sklearn
            else encode(model.estimator)
        )
        header: dict[str, Any] = {
            "schema": f"prognos.model/1.{0 if adjustment is None else 1}",
            "prognos_version": model.provenance.prognos_version,
            "outcome_type": model.outcome_type,
            "problem": encode(model.problem),
            "covariates": encode(model.covariates),
            "estimator": encoded_estimator,
            "preprocessing": [encode(step) for step in model.preprocessing],
            "horizons": list(model.horizons),
            "tuning": tuning_rows,
            "provenance": provenance_to_dict(model.provenance),
        }
        if is_sklearn:
            header["shareable"] = False
        if shared_reference is not None:
            header["shared_reference"] = shared_reference
        (partial / "model.json").write_text(json.dumps(header, indent=2), encoding="utf-8")
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    if target.exists():
        shutil.rmtree(target)
    os.replace(partial, target)


def _tuning_from_rows(rows: list[dict[str, Any]]) -> pa.Table:
    """Rebuild the tuning table with the column types ``fit`` gives it."""
    import pyarrow as pa

    types: dict[str, pa.DataType] = {
        "candidate": pa.int32(),
        "hyperparameters": pa.string(),
        "score": pa.float64(),
        "selected": pa.bool_(),
    }
    schema = pa.schema(types)
    if rows and set(rows[0]) != set(schema.names):
        return pa.Table.from_pylist(rows)
    return pa.Table.from_pylist(rows, schema=schema)


def read_model(path: str | os.PathLike[str], *, allow_local: bool = True) -> dict[str, Any]:
    """Read a model directory and return the arguments that rebuild the model.

    The entry ``"development"`` holds the fields of the development summary. See
    ``Model.load``. When ``allow_local`` is ``False`` (for cross-site study or export
    ingestion), models marked ``shareable: false`` (such as ``SklearnClassifier``) are
    refused before any estimator artifact is read.
    """
    source = Path(path)
    try:
        header = json.loads((source / "model.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DataError(
            message(
                "The directory is not a saved model.",
                f"model.json could not be read: {error}.",
                "Pass the directory that Model.save wrote.",
                str(source),
            )
        ) from error
    check_format(header, kind="model", version=FORMAT_VERSION, path=source)
    # check_format accepted 1.0 or 1.1. The minor version says whether the model is
    # recalibrated, so the file must agree with it: a missing recalibration.json would
    # give the risks of the model before recalibration, and a stray one would recalibrate
    # a model that was saved without.
    declared = str(header["schema"])
    recalibrated = declared.endswith(".1")
    present = (source / _RECALIBRATION_FILE).is_file()
    if recalibrated != present:
        raise DataError(
            message(
                f"The model directory declares {declared} but "
                + (
                    f"has no {_RECALIBRATION_FILE}."
                    if recalibrated
                    else f"holds a {_RECALIBRATION_FILE}."
                ),
                "prognos.model/1.1 is a recalibrated model and must hold its recalibration "
                "in that file; prognos.model/1.0 is a model as fitted and must not, so that "
                "the risks are never those of another model.",
                "Copy the whole directory again from where the model was saved, or save the "
                "model again with Model.save.",
                str(source),
            )
        )
    try:
        return _read_parts(source, header, allow_local=allow_local)
    except DataError:
        raise
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise DataError(
            message(
                "The model directory is incomplete or damaged.",
                f"Reading it failed with {type(error).__name__}: {error}.",
                "Save the model again with Model.save, and copy the whole directory.",
                str(source),
            )
        ) from error


def _read_parts(
    source: Path, header: dict[str, Any], *, allow_local: bool = True
) -> dict[str, Any]:
    import pyarrow as pa

    outcome_type = header.get("outcome_type")
    if outcome_type not in ("binary", "survival"):
        raise ValueError(f"invalid outcome_type {outcome_type!r}")
    shareable_flag = header.get("shareable", True)
    if not isinstance(shareable_flag, bool):
        raise DataError(
            message(
                "The model header has an invalid shareable flag.",
                "shareable must be a boolean when present.",
                "Load an unmodified model directory written by Model.save.",
                shareable_flag,
            )
        )
    raw_estimator = header["estimator"]
    is_sklearn = (
        isinstance(raw_estimator, Mapping) and raw_estimator.get("type") == "SklearnClassifier"
    )
    if is_sklearn:
        unknown_est_keys = sorted(set(raw_estimator) - {"type", "shareable", "classifier_type"})
        if unknown_est_keys:
            raise DataError(
                message(
                    "The SklearnClassifier header in model.json has unexpected fields.",
                    "model.json must hold only the fields written by Model.save.",
                    "Load an unmodified model directory written by Model.save.",
                    unknown_est_keys,
                )
            )
        if header.get("shareable") is not False or raw_estimator.get("shareable") is not False:
            raise DataError(
                message(
                    "The SklearnClassifier model header is missing shareable: false.",
                    "SklearnClassifier models are local-only and must declare shareable: false "
                    "in both model.json and estimator.",
                    "Save the model again with Model.save.",
                    {
                        "header_shareable": header.get("shareable"),
                        "estimator_shareable": raw_estimator.get("shareable"),
                    },
                )
            )
        if not allow_local:
            raise DataError(
                message(
                    "The model uses SklearnClassifier (shareable: false) and cannot be loaded "
                    "from a shared study or export.",
                    "SklearnClassifier models are restricted to local comparison and never "
                    "travel between sites.",
                    "Remove the SklearnClassifier model from the study or export.",
                    str(source),
                )
            )
        declared_classifier = raw_estimator.get("classifier_type")
        if not isinstance(declared_classifier, str) or not declared_classifier:
            raise DataError(
                message(
                    "The SklearnClassifier model header is missing classifier_type.",
                    "model.json must declare a non-empty classifier_type matching the saved "
                    "classifier.",
                    "Save the model again with Model.save.",
                    declared_classifier,
                )
            )
        from prognos._backends.sklearn import clone_sklearn, load_sklearn
        from prognos.models import SklearnClassifier

        if outcome_type != "binary":
            raise ValueError(
                f"SklearnClassifier requires binary outcome_type, got {outcome_type!r}"
            )
        fitted_estimator = load_sklearn(source / "estimator")
        actual_classifier = (
            f"{type(fitted_estimator.classifier).__module__}."
            f"{type(fitted_estimator.classifier).__qualname__}"
        )
        if declared_classifier != actual_classifier:
            raise DataError(
                message(
                    "The classifier_type in model.json does not match the saved classifier.",
                    f"model.json declares {declared_classifier!r} while the estimator holds "
                    f"{actual_classifier!r}.",
                    "Load an unmodified model directory written by Model.save.",
                    {"expected": declared_classifier, "found": actual_classifier},
                )
            )
        estimator: Estimator = SklearnClassifier(
            clone_sklearn(fitted_estimator.classifier, fitted_estimator.injected_params),
            search=None,
        )
    else:
        if shareable_flag is False:
            raise DataError(
                message(
                    "The model is marked shareable: false.",
                    "Only local SklearnClassifier models may declare shareable: false, and "
                    "unshareable models cannot be loaded across sites.",
                    "Load an unmodified shareable model directory written by Model.save.",
                    str(source),
                )
            )
        normalized_estimator = (
            _normalize_legacy_estimator_payload(raw_estimator)
            if isinstance(raw_estimator, dict)
            else raw_estimator
        )
        estimator = decode(normalized_estimator, Estimator)
        if estimator.outcome_type != outcome_type:
            raise ValueError(
                f"model outcome_type {outcome_type!r} does not match estimator "
                f"{estimator.outcome_type!r}"
            )
        fitted_estimator = estimator.load_fitted(source / "estimator")
    problem = decode(header["problem"], Problem)
    if outcome_type == "survival":
        check_survival_follow_up(problem)
    raw_horizons = header["horizons"]
    if not isinstance(raw_horizons, list) or not all(
        is_int(h) and int(h) >= 1 for h in raw_horizons
    ):
        raise ValueError(f"invalid horizons {raw_horizons!r}")
    horizons = [int(h) for h in raw_horizons]
    if horizons != sorted(set(horizons)):
        raise ValueError(f"horizons must be strictly increasing, got {horizons!r}")
    fixed_tar = problem.time_at_risk.end_anchor == problem.time_at_risk.start_anchor
    if outcome_type == "survival" and fixed_tar and not horizons:
        raise ValueError("survival model with a fixed time-at-risk must have at least one horizon")
    if outcome_type == "binary" and len(horizons) > 1:
        raise ValueError(f"binary model may have at most one horizon, got {horizons!r}")

    steps = [decode(step, PreprocessingStep) for step in header["preprocessing"]]
    states = json.loads((source / "preprocessing.json").read_text(encoding="utf-8"))
    if not isinstance(states, list) or not all(isinstance(row, dict) for row in states):
        raise TypeError("preprocessing.json must hold a list of state objects")
    development = json.loads((source / "development.json").read_text(encoding="utf-8"))
    if not isinstance(development, dict):
        raise TypeError("development.json must hold a JSON object")
    dev_n = development["n"]
    dev_outcomes = development["n_outcomes"]
    if not is_int(dev_n) or int(dev_n) < 0:
        raise ValueError(f"invalid development n {dev_n!r}")
    if dev_outcomes is not None and (
        not is_int(dev_outcomes) or int(dev_outcomes) < 0 or int(dev_outcomes) > int(dev_n)
    ):
        raise ValueError(f"invalid development n_outcomes {dev_outcomes!r}")
    if not isinstance(development["attrition"], list):
        raise TypeError("development attrition must be a list")
    performance = development.get("performance")
    if performance is not None and (
        not isinstance(performance, list) or not all(isinstance(row, dict) for row in performance)
    ):
        raise TypeError("development performance must be a list of objects")
    saved_min = development.get("min_cell_count")
    if saved_min is not None and (not is_int(saved_min) or int(saved_min) < 0):
        raise ValueError(f"invalid development min_cell_count {saved_min!r}")
    tuning = header.get("tuning")
    recalibration = None
    if (source / _RECALIBRATION_FILE).is_file():
        saved = json.loads((source / _RECALIBRATION_FILE).read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise TypeError("recalibration.json must hold a JSON object")
        method = saved["method"]
        if method not in ("intercept", "slope"):
            raise ValueError(f"invalid recalibration method {method!r}")
        recal_intercept = float(saved["intercept"])
        recal_slope = float(saved["slope"])
        if not (math.isfinite(recal_intercept) and math.isfinite(recal_slope)):
            raise ValueError("recalibration parameters must be finite")
        original = saved["original"]
        if not isinstance(original, str) or not original:
            raise ValueError("recalibration original hash must be a non-empty string")
        raw_horizon = saved.get("reference_horizon")
        if raw_horizon is not None and (
            outcome_type != "survival" or not is_int(raw_horizon) or int(raw_horizon) < 1
        ):
            raise ValueError(f"invalid recalibration reference_horizon {raw_horizon!r}")
        recalibration = Adjustment(
            method=method,
            intercept=recal_intercept,
            slope=recal_slope,
            source=source_from_dict(saved.get("source")),
            original=original,
            reference_horizon=None if raw_horizon is None else int(raw_horizon),
        )
    shared_ref = header.get("shared_reference")
    if shared_ref is not None:
        if not allow_local:
            raise DataError(
                message(
                    "The model uses a local shared_reference and cannot be loaded from an export.",
                    "Exported models must be self-contained with their own covariates.parquet.",
                    "Export the study or model with export(), which writes self-contained models.",
                    str(source),
                )
            )
        if not isinstance(shared_ref, str) or not shared_ref:
            raise ValueError(f"invalid shared_reference {shared_ref!r}")
        ref_path = (source / shared_ref).resolve()
        input_reference = read_parquet(ref_path)
    else:
        input_reference = read_parquet(source / "covariates.parquet")
    return {
        "adjustment": recalibration,
        "problem": problem,
        "covariates": decode(header["covariates"], Covariates),
        "estimator": estimator,
        "preprocessing": steps,
        "fitted_steps": [
            step.load_fitted(state) for step, state in zip(steps, states, strict=True)
        ],
        "fitted_estimator": fitted_estimator,
        "input_reference": input_reference,
        "horizons": horizons,
        "tuning": None if tuning is None else _tuning_from_rows(tuning),
        "provenance": provenance_from_dict(header["provenance"]),
        "development": {
            "source": source_from_dict(development.get("source")),
            "attrition": Attrition._create(
                [AttritionStep(**row) for row in development["attrition"]]
            ),
            "n": int(dev_n),
            "n_outcomes": None if dev_outcomes is None else int(dev_outcomes),
            "performance": None if performance is None else pa.Table.from_pylist(performance),
            "covariate_summary": read_parquet(source / "covariate_summary.parquet"),
            # Written since the milestone 3 review; absent from older model directories.
            "test_n": development.get("test_n"),
            "test_n_outcomes": development.get("test_n_outcomes"),
            "_exported_minimum": None if saved_min is None else int(saved_min),
        },
    }
