"""Import and export regression models in R PatientLevelPrediction's ``savePlpModel`` format.

Security policy: model folders are treated as untrusted data. Symlinks and path escapes
are rejected; no R or Python code is ever executed; only ``saveType == "RtoJson"``,
``predictCyclops`` (logistic/Cox) and ``predictGlm`` (logistic/linear/identity mappings)
are accepted.
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, NoReturn, cast

import numpy as np
import pyarrow as pa

from prognos._backends.coefficients import CoefficientsFitted
from prognos._backends.cyclops import LogisticFitted
from prognos._backends.steps import (
    FittedImputation,
    FittedLogTransform,
    FittedPresenceIndicators,
    FittedQuantileSplines,
    FittedRemoval,
    FittedRobustScaling,
    FittedScaling,
    FittedScreenedInteractions,
)
from prognos._backends.survival import BaselineHazard, CoxFitted
from prognos._coefficients import no_development
from prognos._data import Attrition, AttritionStep
from prognos._db.covariates import reference_schema
from prognos._engine.cache import spec_hash as key_hash
from prognos._errors import DataError, message
from prognos._model import DevelopmentSummary, Model
from prognos._problem import Cohort, Problem, TimeAtRisk
from prognos._provenance import DataSource, capture_provenance
from prognos.bridge._fe_map import (
    FE_SPECS_BY_ID,
    fe_settings_to_prognos,
    map_fe_covariate_id,
    prognos_covariate_to_fe,
    prognos_to_fe_settings,
)
from prognos.extend import FittedStep
from prognos.models import (
    CoxRegression,
    LogisticRegression,
    _FromCoefficients,
    _FromCoxCoefficients,
)
from prognos.preprocessing import (
    Normalize,
    PreprocessingStep,
    RemoveRareCovariates,
    RemoveRedundantCovariates,
)

__all__ = ["export_plp_model", "import_plp_model"]

_ALLOWED_PREDICT_FNS: frozenset[str] = frozenset(
    {
        "predictCyclops",
        "PatientLevelPrediction::predictCyclops",
        "predictGlm",
        "PatientLevelPrediction::predictGlm",
    }
)

_ALLOWED_GLM_MAPPINGS: dict[str, Literal["logistic", "identity"]] = {
    "logistic": "logistic",
    "linear": "identity",
    "identity": "identity",
}


def _reject_nonfinite_json(token: str) -> NoReturn:
    raise ValueError(f"JSON contains non-finite numeric constant {token!r}")


def _safe_dir(path: str | os.PathLike[str]) -> Path:
    root = Path(path)
    if root.is_symlink() or root.parent.is_symlink():
        raise DataError(
            message(
                f"Refusing to load PLP model from symlinked directory: {root}.",
                "Symlinked model artifacts are rejected for security.",
                "Copy the model folder to a real local directory.",
                str(root),
            )
        )
    if not root.is_dir():
        raise DataError(
            message(
                f"PLP model directory does not exist: {root}.",
                "Pass a folder written by R PatientLevelPrediction::savePlpModel.",
                "Check the path.",
                str(root),
            )
        )
    resolved_root = root.resolve()
    for child in root.rglob("*"):
        if child.is_symlink():
            raise DataError(
                message(
                    f"Refusing to load PLP model containing symlink: {child.name}.",
                    "Symlinked files inside model folders are rejected for security.",
                    "Remove symlinks from the model folder.",
                    child.name,
                )
            )
        try:
            child.resolve().relative_to(resolved_root)
        except ValueError as error:
            raise DataError(
                message(
                    f"Model file escapes model directory: {child}.",
                    "Every artifact must stay inside the model folder.",
                    "Pass a clean savePlpModel directory.",
                    str(child),
                )
            ) from error
    return root


def _read_json(root: Path, filename: str, *, required: bool = True) -> dict[str, object] | None:
    file_path = root / filename
    if not file_path.exists():
        if required:
            raise DataError(
                message(
                    f"Required PLP model file is missing: {filename}.",
                    "A savePlpModel directory must contain attributes.json, model.json "
                    "and modelDesign.json.",
                    "Pass the model/ folder written by savePlpModel (not savePlpResult).",
                    filename,
                )
            )
        return None
    if file_path.is_symlink() or not file_path.is_file():
        raise DataError(
            message(
                f"Invalid PLP model artifact: {filename}.",
                "Expected a regular JSON file.",
                "Pass a valid savePlpModel folder.",
                filename,
            )
        )
    try:
        parsed = json.loads(
            file_path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite_json
        )
    except (OSError, ValueError, UnicodeDecodeError) as error:
        raise DataError(
            message(
                f"Could not read {filename}: {error}.",
                "PLP model artifacts must be valid UTF-8 JSON.",
                "Verify the savePlpModel folder is intact.",
                filename,
            )
        ) from error
    if not isinstance(parsed, dict):
        raise DataError(
            message(
                f"Expected JSON object in {filename}, got {type(parsed).__name__}.",
                "PLP model files are JSON objects.",
                "Verify the savePlpModel folder.",
                filename,
            )
        )
    return cast("dict[str, object]", parsed)


def _scalar(value: object) -> object:
    """Unwrap R JSON 1-element list scalars when present."""
    if isinstance(value, list) and len(value) == 1:
        return value[0]
    return value


def _to_int_or_none(value: object) -> int | None:
    v = _scalar(value)
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and math.isfinite(v):
        return int(v)
    return None


def _to_float(value: object, name: str) -> float:
    v = _scalar(value)
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(float(v)):
        raise DataError(
            message(
                f"Invalid numeric value for {name}: {v!r}.",
                "Model parameters must be finite numbers.",
                "Verify the model.json file.",
                v,
            )
        )
    return float(v)


def _extract_problem(
    model_design: Mapping[str, object],
    *,
    is_survival: bool,
    notes: list[str] | None = None,
) -> Problem:
    target_id = _to_int_or_none(model_design.get("targetId"))
    outcome_id = _to_int_or_none(model_design.get("outcomeId"))
    pop = model_design.get("populationSettings")
    pop_dict = cast("Mapping[str, object]", pop) if isinstance(pop, Mapping) else {}
    restrict = model_design.get("restrictPlpDataSettings")
    restrict_dict = cast("Mapping[str, object]", restrict) if isinstance(restrict, Mapping) else {}

    tar_start = _to_int_or_none(pop_dict.get("riskWindowStart"))
    tar_end = _to_int_or_none(pop_dict.get("riskWindowEnd"))
    if tar_start is None:
        tar_start = 1
    if tar_end is None:
        tar_end = 365
    start_anchor_raw = str(_scalar(pop_dict.get("startAnchor")) or "cohort start").strip().lower()
    end_anchor_raw = str(_scalar(pop_dict.get("endAnchor")) or "cohort start").strip().lower()
    start_anchor: Literal["cohort_start", "cohort_end"] = (
        "cohort_end" if "end" in start_anchor_raw else "cohort_start"
    )
    end_anchor: Literal["cohort_start", "cohort_end"] = (
        "cohort_end" if "end" in end_anchor_raw else "cohort_start"
    )

    first_entry = bool(_scalar(pop_dict.get("firstExposureOnly")) or False) or bool(
        _scalar(restrict_dict.get("firstExposureOnly")) or False
    )
    washout = max(
        _to_int_or_none(pop_dict.get("washoutPeriod")) or 0,
        _to_int_or_none(restrict_dict.get("washoutPeriod")) or 0,
    )
    remove_prior = _scalar(pop_dict.get("removeSubjectsWithPriorOutcome"))
    prior_outcome: Literal["exclude", "keep"] = "keep" if remove_prior is False else "exclude"
    raw_lookback = _to_int_or_none(pop_dict.get("priorOutcomeLookback"))
    if prior_outcome == "keep" or raw_lookback is None or raw_lookback >= 99999:
        lookback: int | None = None
    elif raw_lookback <= 0:
        if tar_start <= 1 or raw_lookback < 0:
            prior_outcome = "keep"
            lookback = None
        else:
            lookback = 0
            if notes is not None:
                notes.append(
                    f"priorOutcomeLookback=0 with riskWindowStart={tar_start} > 1 keeps "
                    "daysToEvent == 0 in R createStudyPopulation, whereas prognos "
                    "prior_outcome_lookback=0 excludes daysToEvent == 0"
                )
    else:
        lookback = raw_lookback - 1

    if is_survival:
        follow_up: Literal["keep", "drop", "drop_non_outcomes"] = "keep"
    else:
        require_tar = _scalar(pop_dict.get("requireTimeAtRisk"))
        include_all = _scalar(pop_dict.get("includeAllOutcomes"))
        if require_tar is False:
            follow_up = "keep"
        elif include_all is False:
            follow_up = "drop"
        else:
            follow_up = "drop_non_outcomes"

    from prognos.bridge._data import _parse_r_study_date

    study_start: str | None = None
    study_end: str | None = None
    for date_key in ("studyStartDate", "studyEndDate"):
        raw_date = _scalar(restrict_dict.get(date_key))
        if raw_date is None or (isinstance(raw_date, str) and not raw_date.strip()):
            continue
        iso = _parse_r_study_date(raw_date)
        if iso is None:
            if notes is not None:
                notes.append(
                    f"restrictPlpDataSettings.{date_key}={raw_date!r} is not a valid YYYYMMDD "
                    "or YYYY-MM-DD calendar date; omitted"
                )
        elif date_key == "studyStartDate":
            study_start = iso
        else:
            study_end = iso
    if study_start is not None and study_end is not None and study_end < study_start:
        if notes is not None:
            notes.append(
                f"restrictPlpDataSettings.studyEndDate={study_end!r} is before "
                f"studyStartDate={study_start!r}; omitted"
            )
        study_start = None
        study_end = None

    return Problem(
        target=Cohort(target_id if target_id is not None else 0),
        outcome=Cohort(outcome_id if outcome_id is not None else 0),
        time_at_risk=TimeAtRisk(
            tar_start,
            tar_end,
            start_anchor=start_anchor,
            end_anchor=end_anchor,
        ),
        first_entry_only=first_entry,
        min_prior_observation=washout,
        prior_outcome=prior_outcome,
        prior_outcome_lookback=lookback,
        incomplete_follow_up=follow_up,
        start_date=study_start,
        end_date=study_end,
    )


def _safe_csv_int(raw: str | None) -> int | None:
    if not raw or raw == "NA":
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    try:
        return int(val)
    except (ValueError, OverflowError):
        return None


def _read_importance_names(root: Path) -> dict[int, tuple[str, int | None, int | None]]:
    """Read ``covariateImportance.csv`` for covariate names, analysisId and conceptId."""
    csv_path = root / "covariateImportance.csv"
    if not csv_path.is_file():
        return {}
    out: dict[int, tuple[str, int | None, int | None]] = {}
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                cid = _safe_csv_int(row.get("covariateId"))
                if cid is None:
                    continue
                name = (row.get("covariateName") or "").strip()
                aid = _safe_csv_int(row.get("analysisId"))
                concept = _safe_csv_int(row.get("conceptId"))
                out[cid] = (name, aid, concept)
    except OSError:
        return {}
    return out


def _check_security(
    attributes: Mapping[str, object],
    model_json: Mapping[str, object],
    model_design: Mapping[str, object],
    preprocessing: Mapping[str, object] | None,
) -> tuple[str, str]:
    """Validate model type, saveType, predictionFunction, and reject code hooks.

    Returns ``(prediction_function, model_kind)`` where ``model_kind`` is
    ``"cyclops"`` or ``"glm"``.
    """
    save_type = _scalar(attributes.get("saveType"))
    ms = model_design.get("modelSettings")
    ms_dict = cast("Mapping[str, object]", ms) if isinstance(ms, Mapping) else {}
    ms_settings = ms_dict.get("settings")
    ms_settings_dict = (
        cast("Mapping[str, object]", ms_settings) if isinstance(ms_settings, Mapping) else {}
    )
    if save_type is None:
        save_type = _scalar(ms_settings_dict.get("saveType"))
    if save_type != "RtoJson":
        raise DataError(
            message(
                f"Unsupported PLP model saveType: {save_type!r}.",
                "Only JSON-serialised regression models (saveType='RtoJson') can be imported; "
                "binary R/Python/torch/xgboost artifacts cannot be safely loaded.",
                "Export a Cyclops logistic/Cox or createGlmModel model with savePlpModel.",
                save_type,
            )
        )

    pred_candidates = [
        _scalar(attributes.get("predictionFunction")),
        _scalar(ms_settings_dict.get("predict")),
        _scalar(model_json.get("predictionFunction")),
    ]
    non_null_preds = [p for p in pred_candidates if p is not None]
    if not non_null_preds:
        raise DataError(
            message(
                "PLP model specifies no predictionFunction.",
                "Only Cyclops regression and GLM models are supported.",
                "Pass a valid savePlpModel directory.",
                None,
            )
        )
    for fn in non_null_preds:
        if not isinstance(fn, str) or fn not in _ALLOWED_PREDICT_FNS:
            raise DataError(
                message(
                    f"Unsupported or unsafe predictionFunction: {fn!r}.",
                    "prognos never executes R or Python code hooks from model files; only "
                    "predictCyclops and predictGlm are accepted.",
                    "Import only Cyclops regression or createGlmModel folders.",
                    fn,
                )
            )
    pred_fn = str(non_null_preds[0])
    is_glm = pred_fn.endswith("predictGlm")

    # Reject feature engineering code/hooks
    if preprocessing is not None:
        fe = preprocessing.get("featureEngineering")
        if fe is not None and fe != [] and fe != {}:
            raise DataError(
                message(
                    "PLP model contains featureEngineering hooks, which cannot be imported.",
                    "Feature engineering in PLP runs arbitrary R code.",
                    "Only models without custom feature engineering can be imported.",
                    type(fe).__name__,
                )
            )
    fe_settings = model_design.get("featureEngineeringSettings")
    if isinstance(fe_settings, Mapping):
        fe_items: list[object] = [fe_settings]
    elif isinstance(fe_settings, list):
        fe_items = fe_settings
    else:
        fe_items = []
    for item in fe_items:
        if isinstance(item, Mapping):
            for fun_key in ("attr_fun", "funct", "fun"):
                fun = _scalar(item.get(fun_key))
                if fun is not None and fun != "sameData":
                    raise DataError(
                        message(
                            f"PLP model uses featureEngineeringSettings function {fun!r}.",
                            "Custom feature engineering functions execute R code and cannot be "
                            "imported.",
                            "Import models without custom feature engineering.",
                            fun,
                        )
                    )

    return pred_fn, ("glm" if is_glm else "cyclops")


def _parse_columns_pair(
    container: object, id_key: str, val_key: str
) -> list[tuple[object, object]]:
    """Extract ``(id, value)`` pairs from either an R columnar data.frame or list of dicts."""
    if isinstance(container, Mapping):
        ids = container.get(id_key)
        vals = container.get(val_key)
        if not isinstance(ids, list):
            ids = [] if ids is None else [ids]
        if not isinstance(vals, list):
            vals = [] if vals is None else [vals]
        if len(ids) != len(vals):
            raise DataError(
                message(
                    f"Mismatched lengths for {id_key} ({len(ids)}) and {val_key} ({len(vals)}).",
                    "Model coefficients must have one value per covariate id.",
                    "Verify the model.json file.",
                    (len(ids), len(vals)),
                )
            )
        return list(zip(ids, vals, strict=True))
    if isinstance(container, list):
        pairs: list[tuple[object, object]] = []
        for row in container:
            if isinstance(row, Mapping):
                pairs.append((row.get(id_key), row.get(val_key)))
        return pairs
    raise DataError(
        message(
            f"Could not parse {id_key}/{val_key} table from model JSON.",
            "Expected a data.frame JSON object or list of rows.",
            "Verify the model.json file.",
            type(container).__name__,
        )
    )


def _build_dev_summary(train_details: Mapping[str, object] | None) -> DevelopmentSummary:
    if train_details is None:
        return no_development()
    db_name = _scalar(train_details.get("developmentDatabase")) or _scalar(
        train_details.get("developmentDatabaseId")
    )
    source = (
        DataSource(
            name=str(db_name),
            cdm_source_name=str(db_name),
            cdm_version=None,
            vocabulary_version=None,
            source_release_date=None,
            dialect="unknown",
        )
        if isinstance(db_name, str) and db_name and db_name.lower() != "unknown"
        else None
    )
    attr_raw = train_details.get("attrition")
    steps: list[AttritionStep] = []
    if isinstance(attr_raw, Mapping):
        descs = attr_raw.get("description")
        targets = attr_raw.get("targetCount")
        people = attr_raw.get("uniquePeople")
        outcomes = attr_raw.get("outcomes")
        if isinstance(descs, list) and isinstance(targets, list):
            prev_e: int | None = None
            prev_p: int | None = None
            for i, desc in enumerate(descs):
                e = _to_int_or_none(targets[i]) if i < len(targets) else None
                p = (
                    _to_int_or_none(people[i])
                    if isinstance(people, list) and i < len(people)
                    else e
                )
                o = (
                    _to_int_or_none(outcomes[i])
                    if isinstance(outcomes, list) and i < len(outcomes)
                    else None
                )
                rem_e = (prev_e - e) if (prev_e is not None and e is not None) else 0
                rem_p = (prev_p - p) if (prev_p is not None and p is not None) else 0
                steps.append(
                    AttritionStep(
                        step=f"plp_step_{i}",
                        description=str(desc),
                        entries=e,
                        persons=p,
                        outcomes=o,
                        removed_entries=rem_e,
                        removed_persons=rem_p,
                    )
                )
                prev_e, prev_p = e, p
    n = steps[-1].entries if steps and steps[-1].entries is not None else 0
    n_out = steps[-1].outcomes if steps else None
    base = no_development()
    return DevelopmentSummary(
        source=source,
        attrition=Attrition._create(steps),
        n=n,
        n_outcomes=n_out,
        performance=None,
        covariate_summary=base.covariate_summary,
    )


def import_plp_model(
    path: str | os.PathLike[str],
) -> tuple[Model, tuple[str, ...], tuple[str, ...]]:
    """Load an R ``savePlpModel`` folder into a prognos `Model`.

    Returns ``(model, transferred, dropped)``.
    """
    root = _safe_dir(path)
    attributes = _read_json(root, "attributes.json", required=True)
    model_json = _read_json(root, "model.json", required=True)
    model_design = _read_json(root, "modelDesign.json", required=True)
    preprocessing_json = _read_json(root, "preprocessing.json", required=False) or _read_json(
        root, "preprocess.json", required=False
    )
    train_details = _read_json(root, "trainDetails.json", required=False)
    assert attributes is not None and model_json is not None and model_design is not None

    pred_fn, kind = _check_security(attributes, model_json, model_design, preprocessing_json)
    imp_meta = _read_importance_names(root)

    # Determine binary vs survival
    cyclops_type = str(_scalar(model_json.get("modelType")) or "").lower()
    if kind == "cyclops":
        if cyclops_type not in ("logistic", "cox"):
            raise DataError(
                message(
                    f"Unsupported Cyclops modelType: {cyclops_type!r}.",
                    "Only 'logistic' and 'cox' Cyclops models can be imported.",
                    "Use a Cyclops logistic or Cox regression model.",
                    cyclops_type,
                )
            )
        is_survival = cyclops_type == "cox"
    else:
        is_survival = False

    problem_notes: list[str] = []
    problem = _extract_problem(model_design, is_survival=is_survival, notes=problem_notes)
    allow_index_day = problem.time_at_risk.start == 0
    fe_map = fe_settings_to_prognos(
        model_design.get("covariateSettings"), allow_index_day=allow_index_day
    )
    transferred: list[str] = list(fe_map.transferred)
    dropped: list[str] = [*problem_notes, *fe_map.dropped]

    ref_rows: dict[int, dict[str, object]] = {}
    nonzero_pg_ids: set[int] = set()
    pg_betas: dict[int, float] = {}
    unmapped_zero_count = 0

    def _map_id(fe_id: int) -> int | None:
        meta = imp_meta.get(fe_id)
        name = meta[0] if meta and meta[0] else None
        aid = meta[1] if meta else None
        concept = meta[2] if meta else None
        mapped = map_fe_covariate_id(
            fe_id, fe_map, analysis_id=aid, concept_id=concept, covariate_name=name
        )
        if mapped is None:
            return None
        ref_rows.setdefault(mapped.covariate_id, mapped.to_ref_dict())
        return mapped.covariate_id

    intercept = 0.0
    if kind == "cyclops":
        seen_cyclops_pg: set[int] = set()
        pairs = _parse_columns_pair(model_json.get("coefficients"), "covariateIds", "betas")
        for raw_cid, raw_beta in pairs:
            cid_str = str(raw_cid)
            beta = _to_float(raw_beta, f"beta[{cid_str}]")
            if cid_str == "(Intercept)":
                intercept = beta
                continue
            try:
                fe_f = float(cid_str)
                if not math.isfinite(fe_f):
                    raise ValueError("non-finite")
                fe_id = int(fe_f)
            except (ValueError, OverflowError) as error:
                raise DataError(
                    message(
                        f"Non-integer covariateId in Cyclops model: {cid_str!r}.",
                        "FeatureExtraction covariate IDs are integers.",
                        "Verify model.json.",
                        cid_str,
                    )
                ) from error
            pg_id = _map_id(fe_id)
            if pg_id is None:
                if beta != 0.0:
                    raise DataError(
                        message(
                            f"Non-zero coefficient on unmappable FeatureExtraction covariate "
                            f"{fe_id} (analysis {fe_id % 1000}).",
                            "A model whose active predictors have no prognos equivalent cannot "
                            "reproduce R predictions.",
                            "Refit the model using FeatureExtraction analyses supported by "
                            "prognos.",
                            {"covariateId": fe_id, "beta": beta},
                        )
                    )
                unmapped_zero_count += 1
                continue
            if pg_id in seen_cyclops_pg:
                raise DataError(
                    message(
                        f"Duplicate Cyclops covariateId mapping to {pg_id} (FE {fe_id}).",
                        "Each Cyclops covariate coefficient must appear at most once.",
                        "Check model.json coefficients for duplicate covariateIds.",
                        {"fe_id": fe_id, "covariate_id": pg_id},
                    )
                )
            seen_cyclops_pg.add(pg_id)
            pg_betas[pg_id] = beta
            if beta != 0.0:
                nonzero_pg_ids.add(pg_id)
    else:
        # predictGlm
        raw_mapping = _scalar(model_json.get("mapping"))
        if not isinstance(raw_mapping, str) or raw_mapping not in _ALLOWED_GLM_MAPPINGS:
            raise DataError(
                message(
                    f"Unsupported or unsafe GLM mapping: {raw_mapping!r}.",
                    "prognos never evaluates R mapping expressions; only 'logistic', 'linear' "
                    "and 'identity' are accepted.",
                    "Use a standard GLM mapping.",
                    raw_mapping,
                )
            )
        glm_link = _ALLOWED_GLM_MAPPINGS[raw_mapping]
        intercept = _to_float(model_json.get("intercept", 0.0), "intercept")
        pairs = _parse_columns_pair(model_json.get("coefficients"), "covariateId", "coefficient")
        for raw_cid, raw_beta in pairs:
            fe_id = _to_int_or_none(raw_cid)
            if fe_id is None:
                raise DataError(
                    message(
                        f"Invalid covariateId in GLM model: {raw_cid!r}.",
                        "GLM covariateIds must be integers.",
                        "Verify model.json.",
                        raw_cid,
                    )
                )
            beta = _to_float(raw_beta, f"coefficient[{fe_id}]")
            pg_id = _map_id(fe_id)
            if pg_id is None:
                if beta != 0.0:
                    raise DataError(
                        message(
                            f"Non-zero GLM coefficient on unmappable covariate {fe_id}.",
                            "Ensure covariateSettings declares the analysis (or cohort "
                            "covariate) for every active predictor.",
                            "Check modelDesign.json covariateSettings.",
                            {"covariateId": fe_id, "coefficient": beta},
                        )
                    )
                unmapped_zero_count += 1
                continue
            pg_betas[pg_id] = pg_betas.get(pg_id, 0.0) + beta
        nonzero_pg_ids.update(pid for pid, b in pg_betas.items() if b != 0.0)

    if unmapped_zero_count:
        dropped.append(
            f"{unmapped_zero_count} zero-coefficient covariates from unmapped FeatureExtraction "
            "analyses"
        )

    # Extract tidyCovariates preprocessing (removals + max-value normalization)
    preproc_steps: list[PreprocessingStep] = []
    fitted_steps: list[FittedStep] = []
    tidy = (
        preprocessing_json.get("tidyCovariates")
        if preprocessing_json is not None
        and isinstance(preprocessing_json.get("tidyCovariates"), Mapping)
        else None
    )
    if tidy is not None:
        tidy_dict = cast("Mapping[str, object]", tidy)
        pp_design = model_design.get("preprocessSettings")
        pp_dict = cast("Mapping[str, object]", pp_design) if isinstance(pp_design, Mapping) else {}
        raw_min_frac = _scalar(pp_dict.get("minFraction"))
        min_frac = _to_float(raw_min_frac, "minFraction") if raw_min_frac is not None else 0.001

        def _map_deleted(raw: object) -> list[int]:
            if raw is None:
                return []
            items = raw if isinstance(raw, list) else [raw]
            mapped_ids: list[int] = []
            for item in items:
                fe_id = _to_int_or_none(item)
                if fe_id is None:
                    continue
                pg_id = _map_id(fe_id)
                if pg_id is not None and pg_id not in nonzero_pg_ids:
                    mapped_ids.append(pg_id)
            return sorted(set(mapped_ids))

        infreq_ids = _map_deleted(tidy_dict.get("deletedInfrequentCovariateIds"))
        if infreq_ids:
            preproc_steps.append(RemoveRareCovariates(min_fraction=min_frac))
            fitted_steps.append(FittedRemoval(infreq_ids))

        redund_ids = _map_deleted(tidy_dict.get("deletedRedundantCovariateIds"))
        if redund_ids:
            preproc_steps.append(RemoveRedundantCovariates())
            fitted_steps.append(FittedRemoval(redund_ids))

        norm_raw = tidy_dict.get("normFactors")
        if norm_raw is not None:
            nf_pairs = _parse_columns_pair(norm_raw, "covariateId", "maxValue")
            scale_ids: list[int] = []
            scale_factors: list[float] = []
            for raw_cid, raw_max in nf_pairs:
                fe_id = _to_int_or_none(raw_cid)
                if fe_id is None:
                    continue
                factor = _to_float(raw_max, f"normFactors[{fe_id}]")
                if factor <= 0:
                    continue
                pg_id = _map_id(fe_id)
                if pg_id is not None:
                    scale_ids.append(pg_id)
                    scale_factors.append(factor)
            if scale_ids:
                preproc_steps.append(Normalize(method="max"))
                fitted_steps.append(FittedScaling(scale_ids, scale_factors))
                transferred.append(f"Imported {len(scale_ids)} normalization factors")

    # Build sorted input_reference
    ordered_ids = sorted(ref_rows)
    input_reference = pa.Table.from_pylist(
        [ref_rows[cid] for cid in ordered_ids], schema=reference_schema()
    )

    coef_ids = np.array(sorted(pg_betas), dtype=np.int64)
    coef_vals = np.array([pg_betas[int(cid)] for cid in coef_ids], dtype=np.float64)

    ms = model_design.get("modelSettings")
    ms_dict = cast("Mapping[str, object]", ms) if isinstance(ms, Mapping) else {}
    ms_param = ms_dict.get("param")
    ms_param_dict = cast("Mapping[str, object]", ms_param) if isinstance(ms_param, Mapping) else {}
    prior_params = ms_param_dict.get("priorParams")
    prior_dict = (
        cast("Mapping[str, object]", prior_params) if isinstance(prior_params, Mapping) else {}
    )
    prior_type_raw = str(_scalar(prior_dict.get("priorType")) or "laplace").lower()
    penalty: Literal["lasso", "ridge"] = "ridge" if prior_type_raw == "normal" else "lasso"
    ms_settings = ms_dict.get("settings")
    ms_settings_dict = (
        cast("Mapping[str, object]", ms_settings) if isinstance(ms_settings, Mapping) else {}
    )

    if kind == "cyclops" and cyclops_type == "logistic":
        prior_var = _to_float(model_json.get("priorVariance", 0.01), "priorVariance")
        raw_tol = _scalar(ms_settings_dict.get("tolerance"))
        tol = _to_float(raw_tol, "tolerance") if raw_tol is not None else 2e-6
        max_iter = _to_int_or_none(ms_settings_dict.get("maxIterations")) or 3000
        estimator = LogisticRegression(
            penalty=penalty,
            variance=prior_var,
            tolerance=tol,
            max_iterations=max_iter,
        )
        fitted_est = LogisticFitted(
            intercept=intercept,
            covariate_ids=coef_ids,
            coefficients=coef_vals,
        )
        tar = problem.time_at_risk
        horizons: tuple[int, ...] = (
            (tar.end - tar.start + 1,) if tar.start_anchor == tar.end_anchor else ()
        )
        transferred.append(
            f"Imported Cyclops logistic model ({len(nonzero_pg_ids)} non-zero coefficients, "
            f"intercept={intercept:.6g})"
        )
    elif kind == "cyclops" and cyclops_type == "cox":
        prior_var = _to_float(model_json.get("priorVariance", 0.01), "priorVariance")
        raw_tol = _scalar(ms_settings_dict.get("tolerance"))
        tol = _to_float(raw_tol, "tolerance") if raw_tol is not None else 2e-7
        max_iter = _to_int_or_none(ms_settings_dict.get("maxIterations")) or 3000
        bs_raw = model_json.get("baselineSurvival")
        if not isinstance(bs_raw, Mapping):
            raise DataError(
                message(
                    "Cyclops Cox model is missing baselineSurvival.",
                    "Baseline survival is required to compute absolute risks by horizon.",
                    "Export the Cox model from PLP with baselineSurvival included.",
                    bs_raw,
                )
            )
        bs = cast("Mapping[str, object]", bs_raw)
        raw_times = bs.get("time")
        raw_survs = bs.get("surv")
        if (
            not isinstance(raw_times, list)
            or not isinstance(raw_survs, list)
            or not raw_times
            or len(raw_times) != len(raw_survs)
        ):
            raise DataError(
                message(
                    "Cyclops Cox baselineSurvival has invalid time/surv arrays.",
                    "Expected equal-length non-empty time and surv lists.",
                    "Verify model.json baselineSurvival.",
                    bs_raw,
                )
            )
        offset = _to_float(bs.get("offset", 0.0), "baselineSurvival.offset")
        times = np.array([_to_float(t, "baselineSurvival.time") for t in raw_times], dtype=np.int64)
        survs = np.array(
            [_to_float(s, "baselineSurvival.surv") for s in raw_survs], dtype=np.float64
        )
        if bool(np.any(times < 1)) or bool(np.any(np.diff(times) <= 0)):
            raise DataError(
                message(
                    "Cox baselineSurvival times must be strictly increasing positive integers.",
                    "Found invalid or non-increasing times.",
                    "Verify model.json baselineSurvival.time.",
                    times[:5].tolist(),
                )
            )
        if bool(np.any(survs <= 0.0)) or bool(np.any(survs > 1.0 + 1e-12)):
            raise DataError(
                message(
                    "Cox baselineSurvival surv values must lie in (0, 1].",
                    "Found invalid survival probabilities.",
                    "Verify model.json baselineSurvival.surv.",
                    survs[:5].tolist(),
                )
            )
        if bool(np.any(np.diff(survs) > 1e-9)):
            raise DataError(
                message(
                    "Cox baselineSurvival surv values must be non-increasing.",
                    "Survival probability cannot rise over time.",
                    "Verify model.json baselineSurvival.surv.",
                    survs[:5].tolist(),
                )
            )
        # Convert R's 1 - surv(t)^exp(lp - offset) to prognos's 1 - exp(-H0(t) * exp(lp))
        clipped_survs = np.clip(survs, np.finfo(np.float64).tiny, 1.0)
        h0 = np.maximum(0.0, -np.log(clipped_survs) * math.exp(-offset))
        h0 = np.maximum.accumulate(h0)
        baseline = BaselineHazard(times, h0)
        estimator = CoxRegression(
            penalty=penalty,
            variance=prior_var,
            tolerance=tol,
            max_iterations=max_iter,
        )
        fitted_est = CoxFitted(
            covariate_ids=coef_ids,
            coefficients=coef_vals,
            baseline=baseline,
        )
        tar = problem.time_at_risk
        if tar.start_anchor == tar.end_anchor:
            tar_len = tar.end - tar.start + 1
            horizons = (min(tar_len, baseline.last_day),)
        else:
            horizons = (baseline.last_day,)
        transferred.append(
            f"Imported Cyclops Cox model ({len(nonzero_pg_ids)} non-zero coefficients, "
            f"{len(times)} baseline timepoints, offset={offset:.6g})"
        )
    else:
        estimator = _FromCoefficients(link=glm_link)
        fitted_est = CoefficientsFitted(
            link=glm_link,
            intercept=intercept,
            covariate_ids=coef_ids,
            coefficients=coef_vals,
        )
        tar = problem.time_at_risk
        horizons = (tar.end - tar.start + 1,) if tar.start_anchor == tar.end_anchor else ()
        transferred.append(
            f"Imported GLM model (mapping={raw_mapping!r}, {len(nonzero_pg_ids)} non-zero "
            f"coefficients, intercept={intercept:.6g})"
        )

    dev_summary = _build_dev_summary(train_details)
    model = Model._create(
        problem=problem,
        covariates=fe_map.covariates,
        estimator=estimator,
        preprocessing=preproc_steps,
        fitted_steps=fitted_steps,
        fitted_estimator=fitted_est,
        input_reference=input_reference,
        horizons=horizons,
        tuning=None,
        cv_predictions=None,
        development=dev_summary,
        provenance=capture_provenance(
            spec_hash=key_hash(
                {
                    "bridge": "plp.import_model",
                    "predictionFunction": pred_fn,
                    "problem": problem,
                    "covariates": fe_map.covariates,
                    "estimator": estimator,
                    "intercept": intercept,
                    "coefficients": [
                        [int(c), float(b)]
                        for c, b in zip(coef_ids.tolist(), coef_vals.tolist(), strict=True)
                    ],
                }
            ),
            source=dev_summary.source,
            seed=0,
        ),
    )
    return model, tuple(transferred), tuple(dropped)


def export_plp_model(
    model: Model, path: str | os.PathLike[str]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Write a prognos regression `Model` as an R ``savePlpModel`` directory.

    Returns ``(transferred, dropped)``.
    """
    target = Path(path)
    if target.exists() or target.is_symlink():
        raise DataError(
            message(
                f"The model output path already exists: {target}.",
                "export_model never overwrites an existing directory or file.",
                "Choose a new path or delete the existing directory first.",
                str(target),
            )
        )

    est = model.estimator
    fitted = model.fitted_estimator
    if isinstance(est, LogisticRegression) and isinstance(fitted, LogisticFitted):
        export_kind: Literal["cyclops_logistic", "cyclops_cox", "glm"] = "cyclops_logistic"
    elif isinstance(est, CoxRegression) and isinstance(fitted, CoxFitted):
        export_kind = "cyclops_cox"
    elif isinstance(est, _FromCoxCoefficients) and isinstance(fitted, CoefficientsFitted):
        if fitted.defaults:
            raise DataError(
                message(
                    "Models built with missing-value defaults cannot be exported to R PLP.",
                    "R PatientLevelPrediction's Cyclops/GLM formats have no fallback values for "
                    "unrecorded measurements.",
                    "Export a model without defaults, or apply it in prognos.",
                    list(fitted.defaults),
                )
            )
        export_kind = "cyclops_cox"
    elif isinstance(est, _FromCoefficients) and isinstance(fitted, CoefficientsFitted):
        if fitted.link == "points":
            raise DataError(
                message(
                    "Points-score models cannot be exported as R PLP regression models.",
                    "R PatientLevelPrediction's savePlpModel regression formats only represent "
                    "linear/logistic/Cox models.",
                    "Export a LogisticRegression, CoxRegression, or linear/logistic "
                    "from_coefficients model.",
                    fitted.link,
                )
            )
        if fitted.defaults:
            raise DataError(
                message(
                    "Models built with missing-value defaults cannot be exported to R PLP.",
                    "R PatientLevelPrediction's GLM format has no fallback values for "
                    "unrecorded measurements.",
                    "Export a model without defaults, or apply it in prognos.",
                    list(fitted.defaults),
                )
            )
        export_kind = "glm"
    else:
        raise DataError(
            message(
                f"{type(est).__name__} models cannot be exported to R PatientLevelPrediction.",
                "Only logistic and Cox regression models (and linear/logistic/Cox models from "
                "coefficients) can be written in savePlpModel format.",
                "Fit a LogisticRegression or CoxRegression model to export to R.",
                type(est).__name__,
            )
        )

    transferred: list[str] = []
    dropped: list[str] = []

    if model.adjustment is not None:
        if export_kind != "cyclops_logistic" and not (
            export_kind == "glm"
            and isinstance(fitted, CoefficientsFitted)
            and fitted.link == "logistic"
        ):
            raise DataError(
                message(
                    "Recalibrated survival or identity-link models cannot be exported to R PLP.",
                    "R's Cyclops Cox / linear GLM JSON cannot represent post-hoc recalibration.",
                    "Export the un-recalibrated model instead.",
                    model.adjustment,
                )
            )
        transferred.append("Folded logistic recalibration adjustment into intercept and betas")

    exported_fe = prognos_to_fe_settings(model.covariates)
    dropped.extend(exported_fe.notes)

    # Encode every covariate in input_reference and feature_reference to FE ids
    ref_rows = model._input_reference.to_pylist()
    pg_to_fe: dict[int, tuple[int, int, int, str]] = {}
    fe_id_to_pg: dict[int, int] = {}
    unit_trunc_warn = False
    range_unit_warn = False

    def _register_fe_encoding(row: Mapping[str, object]) -> tuple[int, int, int, str]:
        nonlocal unit_trunc_warn, range_unit_warn
        pg_id = int(cast("int", row["covariate_id"]))
        fe_id, fe_aid, fe_concept = prognos_covariate_to_fe(row, exported_fe)
        prev_pg = fe_id_to_pg.get(fe_id)
        if prev_pg is not None and prev_pg != pg_id:
            raise DataError(
                message(
                    f"Two distinct prognos covariates ({prev_pg} and {pg_id}) encode to the same "
                    f"FeatureExtraction covariateId {fe_id}.",
                    "FeatureExtraction encodes measurement units modulo 1000 and omits units "
                    "on measurement range groups, so distinct units can collide.",
                    "Remove or merge colliding measurement units before exporting to R.",
                    {"fe_id": fe_id, "covariate_ids": (prev_pg, pg_id)},
                )
            )
        fe_id_to_pg[fe_id] = pg_id
        spec = FE_SPECS_BY_ID.get(fe_aid)
        unit = row.get("unit_concept_id")
        if spec is not None and isinstance(unit, int) and not isinstance(unit, bool):
            if spec.kind == "meas_value" and unit >= 1000:
                unit_trunc_warn = True
            elif spec.kind == "meas_range" and unit > 0:
                range_unit_warn = True
        return (fe_id, fe_aid, fe_concept, str(row.get("name") or f"covariate {pg_id}"))

    for row in ref_rows:
        pg_id = int(row["covariate_id"])
        pg_to_fe[pg_id] = _register_fe_encoding(row)

    # Inspect fitted preprocessing steps
    deleted_infreq: list[int] = []
    deleted_redund: list[int] = []
    norm_fe_ids: list[int] = []
    norm_factors: list[float] = []
    min_fraction = 0.0
    do_normalize = False
    do_remove_redund = False

    for step_spec, fitted_step in zip(model.preprocessing, model._fitted_steps, strict=True):
        if isinstance(step_spec, RemoveRareCovariates) and isinstance(fitted_step, FittedRemoval):
            min_fraction = float(step_spec.min_fraction)
            if step_spec.min_count is not None:
                dropped.append(
                    f"RemoveRareCovariates.min_count={step_spec.min_count} has no R "
                    "preprocessSettings metadata field (fitted removed covariates were exported)"
                )
            for pg_id in fitted_step.state()["removed_covariate_ids"]:
                if int(pg_id) in pg_to_fe:
                    deleted_infreq.append(pg_to_fe[int(pg_id)][0])
        elif isinstance(step_spec, RemoveRedundantCovariates) and isinstance(
            fitted_step, FittedRemoval
        ):
            do_remove_redund = True
            if not step_spec.one_hot or step_spec.duplicates:
                dropped.append(
                    f"RemoveRedundantCovariates(one_hot={step_spec.one_hot}, "
                    f"duplicates={step_spec.duplicates}) cannot be distinguished in R "
                    "preprocessSettings, which only records removeRedundancy=True "
                    "(one-hot only); the fitted removed covariate IDs were exported accurately"
                )
            for pg_id in fitted_step.state()["removed_covariate_ids"]:
                if int(pg_id) in pg_to_fe:
                    deleted_redund.append(pg_to_fe[int(pg_id)][0])
        elif isinstance(step_spec, Normalize) and isinstance(fitted_step, FittedScaling):
            do_normalize = True
            st = fitted_step.state()
            for pg_id, factor in zip(st["covariate_ids"], st["factors"], strict=True):
                if int(pg_id) in pg_to_fe:
                    norm_fe_ids.append(pg_to_fe[int(pg_id)][0])
                    norm_factors.append(float(factor))
        elif isinstance(fitted_step, FittedImputation):
            if fitted_step.state()["covariate_ids"]:
                raise DataError(
                    message(
                        "Cannot export a model with active missing-value imputation to R PLP.",
                        "R PatientLevelPrediction's tidyCovariates has no imputation step.",
                        "Refit without missing-value imputation (e.g., without MeasurementValues).",
                        len(fitted_step.state()["covariate_ids"]),
                    )
                )
            dropped.append(
                "No-op Impute() step (0 imputed covariates) omitted from R preprocessing"
            )
        elif isinstance(fitted_step, FittedRobustScaling):
            if fitted_step.state()["covariate_ids"]:
                raise DataError(
                    message(
                        "Cannot export a model with active robust normalization to R PLP.",
                        "R's savePlpModel tidyCovariates normFactors only stores max-value scales.",
                        "Fit with Covariates.plp() and prognos.preprocessing.plp() to export to R.",
                        step_spec,
                    )
                )
            dropped.append("No-op Normalize(method='robust') omitted from R preprocessing")
        elif isinstance(fitted_step, FittedLogTransform):
            if fitted_step.state()["covariate_ids"]:
                raise DataError(
                    message(
                        "Cannot export a model with active LogTransform to R PLP.",
                        "R tidyCovariates only supports rare/redundant removal and max "
                        "normalization.",
                        "Fit with Covariates.plp() and prognos.preprocessing.plp() to export to R.",
                        step_spec,
                    )
                )
            dropped.append("No-op LogTransform() omitted from R preprocessing")
        elif isinstance(fitted_step, FittedPresenceIndicators):
            if fitted_step.state()["indicators"]:
                raise DataError(
                    message(
                        "Cannot export a model with active PresenceIndicators to R PLP.",
                        "R tidyCovariates only supports rare/redundant removal and max "
                        "normalization.",
                        "Fit with Covariates.plp() and prognos.preprocessing.plp() to export to R.",
                        step_spec,
                    )
                )
            dropped.append("No-op PresenceIndicators() omitted from R preprocessing")
        elif isinstance(fitted_step, FittedQuantileSplines):
            if fitted_step.state()["splines"]:
                raise DataError(
                    message(
                        "Cannot export a model with active QuantileSplines to R PLP.",
                        "R tidyCovariates only supports rare/redundant removal and max "
                        "normalization.",
                        "Fit with Covariates.plp() and prognos.preprocessing.plp() to export to R.",
                        step_spec,
                    )
                )
            dropped.append("No-op QuantileSplines() omitted from R preprocessing")
        elif isinstance(fitted_step, FittedScreenedInteractions):
            if fitted_step.state()["pairs"]:
                raise DataError(
                    message(
                        "Cannot export a model with active ScreenedInteractions to R PLP.",
                        "R tidyCovariates only supports rare/redundant removal and max "
                        "normalization.",
                        "Fit with Covariates.plp() and prognos.preprocessing.plp() to export to R.",
                        step_spec,
                    )
                )
            dropped.append("No-op ScreenedInteractions() omitted from R preprocessing")
        else:
            raise DataError(
                message(
                    f"Cannot export preprocessing step {type(step_spec).__name__} to R PLP.",
                    "R tidyCovariates only supports rare/redundant removal and max normalization.",
                    "Fit with Covariates.plp() and prognos.preprocessing.plp() to export to R.",
                    type(step_spec).__name__,
                )
            )

    # Extract coefficients & intercept
    imp_map = dict(fitted.importance() or {})
    adj = model.adjustment
    slope_mult = float(adj.slope) if adj is not None else 1.0
    adj_intercept = float(adj.intercept) if adj is not None else 0.0

    # Ensure every active feature has an FE id
    feature_rows = model._feature_reference.to_pylist()
    for row in feature_rows:
        pg_id = int(row["covariate_id"])
        if pg_id not in pg_to_fe:
            pg_to_fe[pg_id] = _register_fe_encoding(row)
    if unit_trunc_warn:
        dropped.append(
            "MeasurementValues unit_concept_id >= 1000 is truncated modulo 1000 in "
            "FeatureExtraction covariateId encoding"
        )
    if range_unit_warn:
        dropped.append(
            "MeasurementValues(as_range_groups=True) ignores unit_concept_id in "
            "FeatureExtraction covariateId encoding"
        )

    # Build model.json, attributes.json, modelSettings
    problem = model.problem
    tar = problem.time_at_risk
    pop_settings: dict[str, object] = {
        "binary": export_kind != "cyclops_cox",
        "includeAllOutcomes": problem.incomplete_follow_up != "drop",
        "firstExposureOnly": problem.first_entry_only,
        "washoutPeriod": problem.min_prior_observation,
        "removeSubjectsWithPriorOutcome": problem.prior_outcome == "exclude",
        "priorOutcomeLookback": 99999
        if problem.prior_outcome_lookback is None
        else problem.prior_outcome_lookback + 1,
        "requireTimeAtRisk": problem.incomplete_follow_up != "keep",
        "minTimeAtRisk": (tar.end - tar.start)
        if (problem.incomplete_follow_up != "keep" and tar.start_anchor == tar.end_anchor)
        else 0,
        "riskWindowStart": tar.start,
        "startAnchor": "cohort end" if tar.start_anchor == "cohort_end" else "cohort start",
        "riskWindowEnd": tar.end,
        "endAnchor": "cohort end" if tar.end_anchor == "cohort_end" else "cohort start",
        "restrictTarToCohortEnd": False,
        "attr_class": "populationSettings",
    }

    if export_kind == "cyclops_logistic":
        assert isinstance(est, LogisticRegression) and isinstance(fitted, LogisticFitted)
        intercept = adj_intercept + slope_mult * float(fitted.intercept)
        cov_id_strs: list[str] = ["(Intercept)"]
        betas: list[float] = [intercept]
        for row in feature_rows:
            pg_id = int(row["covariate_id"])
            fe_id = pg_to_fe[pg_id][0]
            cov_id_strs.append(str(fe_id))
            betas.append(slope_mult * float(imp_map.get(pg_id, 0.0)))
        var_val = float(est.variance) if isinstance(est.variance, int | float) else 0.01
        prior_type = "normal" if est.penalty == "ridge" else "laplace"
        model_name = (
            "ridgeLogisticRegression" if est.penalty == "ridge" else "lassoLogisticRegression"
        )
        attributes_doc: dict[str, object] = {
            "class": "plpModel",
            "predictionFunction": "predictCyclops",
            "modelType": "binary",
            "saveType": "RtoJson",
        }
        model_doc: dict[str, object] = {
            "priorVariance": var_val,
            "log_likelihood": 0.0,
            "modelType": "logistic",
            "modelStatus": "OK",
            "coefficients": {
                "betas": betas,
                "covariateIds": cov_id_strs,
                "attr_class": "data.frame",
                "attr_row.names": list(range(1, len(betas) + 1)),
            },
            "attr_class": "plpModel",
        }
        model_settings_doc: dict[str, object] = {
            "fitFunction": "fitCyclopsModel",
            "param": {
                "priorParams": {
                    "priorType": prior_type,
                    "forceIntercept": False,
                    "variance": var_val,
                    "exclude": 0,
                },
                "includeCovariateIds": None,
                "upperLimit": 20,
                "lowerLimit": 0.01,
                "priorCoefs": None,
            },
            "settings": {
                "modelName": model_name,
                "modelType": "binary",
                "cyclopsModelType": "logistic",
                "priorfunction": "Cyclops::createPrior",
                "selectorType": "byPid",
                "crossValidationInPrior": False,
                "addIntercept": True,
                "useControl": True,
                "seed": model.provenance.seed,
                "threads": 1,
                "tolerance": est.tolerance,
                "cvRepetitions": 1,
                "maxIterations": est.max_iterations,
                "saveType": "RtoJson",
                "predict": "predictCyclops",
                "requiresDenseMatrix": False,
            },
            "modelName": model_name,
            "attr_class": "modelSettings",
        }
        final_params: dict[str, object] = {"variance": var_val}
    elif export_kind == "cyclops_cox":
        baseline = getattr(fitted, "baseline", None)
        assert isinstance(baseline, BaselineHazard)
        offset_val = float(fitted.offset) if isinstance(fitted, CoefficientsFitted) else 0.0
        cov_id_strs = []
        betas = []
        for row in feature_rows:
            pg_id = int(row["covariate_id"])
            fe_id = pg_to_fe[pg_id][0]
            cov_id_strs.append(str(fe_id))
            betas.append(float(imp_map.get(pg_id, 0.0)))
        var_val = (
            float(est.variance)
            if isinstance(est, CoxRegression) and isinstance(est.variance, int | float)
            else 0.01
        )
        prior_type = (
            "normal" if isinstance(est, CoxRegression) and est.penalty == "ridge" else "laplace"
        )
        model_name = "coxRidge" if prior_type == "normal" else "coxLasso"
        # H0(t) -> surv(t) = exp(-H0(t) * exp(offset_val)) with offset = -offset_val
        # Wait: 1 - exp(-H0(t)*exp(offset_val + lp)) == 1 - surv(t)^exp(lp - (-offset_val))
        # Using surv(t) = exp(-H0(t)) and offset = -offset_val gives exact identity:
        # 1 - exp(-H0(t))^exp(lp - (-offset_val)) = 1 - exp(-H0(t)*exp(lp + offset_val))!
        survs = np.exp(-baseline.cumulative)
        attributes_doc = {
            "class": "plpModel",
            "predictionFunction": "predictCyclops",
            "modelType": "survival",
            "saveType": "RtoJson",
        }
        model_doc = {
            "priorVariance": var_val,
            "log_likelihood": 0.0,
            "modelType": "cox",
            "modelStatus": "OK",
            "coefficients": {
                "betas": betas,
                "covariateIds": cov_id_strs,
                "attr_class": "data.frame",
                "attr_row.names": list(range(1, len(betas) + 1)),
            },
            "baselineSurvival": {
                "time": [int(t) for t in baseline.days.tolist()],
                "surv": [float(s) for s in survs.tolist()],
                "offset": float(-offset_val),
            },
            "attr_class": "plpModel",
        }
        model_settings_doc = {
            "fitFunction": "fitCyclopsModel",
            "param": {
                "priorParams": {
                    "priorType": prior_type,
                    "variance": var_val,
                    "exclude": None,
                },
                "includeCovariateIds": None,
                "upperLimit": 20,
                "lowerLimit": 0.01,
            },
            "settings": {
                "cyclopsModelType": "cox",
                "modelType": "survival",
                "modelName": model_name,
                "priorfunction": "Cyclops::createPrior",
                "selectorType": "byRow",
                "crossValidationInPrior": False,
                "addIntercept": False,
                "useControl": True,
                "seed": model.provenance.seed,
                "threads": 1,
                "tolerance": est.tolerance if isinstance(est, CoxRegression) else 2e-7,
                "cvRepetitions": 1,
                "maxIterations": est.max_iterations if isinstance(est, CoxRegression) else 3000,
                "saveType": "RtoJson",
                "predict": "predictCyclops",
                "requiresDenseMatrix": False,
            },
            "modelName": model_name,
            "attr_class": "modelSettings",
        }
        final_params = {"variance": var_val}
    else:
        assert isinstance(fitted, CoefficientsFitted)
        intercept = (
            adj_intercept + slope_mult * float(fitted.offset)
            if fitted.link == "logistic"
            else float(fitted.offset)
        )
        mapping_name = "logistic" if fitted.link == "logistic" else "linear"
        glm_ids: list[int] = []
        glm_coefs: list[float] = []
        for row in feature_rows:
            pg_id = int(row["covariate_id"])
            val = float(imp_map.get(pg_id, 0.0))
            if val != 0.0:
                glm_ids.append(pg_to_fe[pg_id][0])
                glm_coefs.append(slope_mult * val if fitted.link == "logistic" else val)
        model_name = "existingGLM"
        attributes_doc = {
            "class": "plpModel",
            "predictionFunction": "predictGlm",
            "modelType": "binary",
            "saveType": "RtoJson",
        }
        model_doc = {
            "intercept": intercept,
            "coefficients": {
                "covariateId": glm_ids,
                "coefficient": glm_coefs,
                "attr_class": "data.frame",
                "attr_row.names": list(range(1, len(glm_ids) + 1)),
            },
            "mapping": mapping_name,
            "predictionFunction": "PatientLevelPrediction::predictGlm",
        }
        model_settings_doc = {
            "param": {"model": model_doc},
            "settings": {
                "modelName": model_name,
                "predict": "predictGlm",
                "saveType": "RtoJson",
                "modelType": "binary",
            },
            "modelName": model_name,
            "attr_class": "modelSettings",
        }
        final_params = {}

    model_design_doc: dict[str, object] = {
        "targetId": int(problem.target.id) if problem.target.id is not None else 0,
        "outcomeId": int(problem.outcome.id) if problem.outcome.id is not None else 0,
        "restrictPlpDataSettings": {
            "studyStartDate": (
                str(problem.start_date).replace("-", "") if problem.start_date is not None else ""
            ),
            "studyEndDate": (
                str(problem.end_date).replace("-", "") if problem.end_date is not None else ""
            ),
            "firstExposureOnly": problem.first_entry_only,
            "washoutPeriod": problem.min_prior_observation,
            "sampleSize": None,
            "attr_class": "restrictPlpDataSettings",
        },
        "covariateSettings": exported_fe.settings,
        "populationSettings": pop_settings,
        "sampleSettings": [
            {
                "numberOutcomestoNonOutcomes": 1,
                "sampleSeed": 1,
                "attr_class": "sampleSettings",
                "attr_fun": "sameData",
            }
        ],
        "featureEngineeringSettings": [
            {
                "attr_class": "featureEngineeringSettings",
                "attr_fun": "sameData",
            }
        ],
        "preprocessSettings": {
            "minFraction": min_fraction,
            "normalize": do_normalize,
            "removeRedundancy": do_remove_redund,
            "attr_class": "preprocessSettings",
        },
        "modelSettings": model_settings_doc,
        "splitSettings": {
            "test": 0.25,
            "train": 0.75,
            "seed": model.provenance.seed,
            "nfold": 3,
            "attr_class": "splitSettings",
            "attr_fun": "randomSplitter",
        },
        "attr_class": "modelDesign",
    }

    tidy_doc: dict[str, object] | None = None
    if deleted_infreq or deleted_redund or norm_fe_ids:
        tidy_doc = {
            "populationSize": model.development.n,
            "cohortIds": -1,
            "deletedRedundantCovariateIds": deleted_redund,
            "deletedInfrequentCovariateIds": deleted_infreq,
            "normFactors": {
                "covariateId": norm_fe_ids,
                "maxValue": norm_factors,
                "attr_class": "data.frame",
                "attr_row.names": list(range(1, len(norm_fe_ids) + 1)),
            },
        }
    preprocessing_doc: dict[str, object] = {
        "featureEngineering": None,
        "tidyCovariates": tidy_doc,
        "requiresDenseMatrix": False,
    }

    attr_steps = model.development.attrition.steps
    db_name = (
        (model.development.source.cdm_source_name or model.development.source.name)
        if model.development.source is not None
        else "unknown"
    )
    train_details_doc: dict[str, object] = {
        "analysisId": model.problem.name or model.provenance.spec_hash[:12],
        "analysisSource": "",
        "developmentDatabase": db_name,
        "developmentDatabaseId": db_name,
        "attrition": {
            "outcomeId": [
                int(problem.outcome.id) if problem.outcome.id is not None else 0 for _ in attr_steps
            ],
            "description": [s.description for s in attr_steps],
            "targetCount": [s.entries for s in attr_steps],
            "uniquePeople": [s.persons for s in attr_steps],
            "outcomes": [s.outcomes for s in attr_steps],
            "attr_class": "data.frame",
            "attr_row.names": list(range(1, len(attr_steps) + 1)),
        },
        "trainingTime": "",
        "trainingDate": model.provenance.created.isoformat()[:10],
        "modelName": model_name,
        "finalModelParameters": final_params,
    }

    # Write all 6 files atomically into new folder
    target.mkdir(parents=True, exist_ok=False)
    try:
        for fname, doc in (
            ("attributes.json", attributes_doc),
            ("model.json", model_doc),
            ("modelDesign.json", model_design_doc),
            ("preprocessing.json", preprocessing_doc),
            ("trainDetails.json", train_details_doc),
        ):
            (target / fname).write_text(
                json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        # covariateImportance.csv
        imp_rows: list[tuple[int, str, int, int, float]] = []
        for row in feature_rows:
            pg_id = int(row["covariate_id"])
            fe_id, fe_aid, fe_concept, cname = pg_to_fe[pg_id]
            val = float(imp_map.get(pg_id, 0.0))
            if adj is not None and export_kind in ("cyclops_logistic", "glm"):
                val *= slope_mult
            imp_rows.append((fe_id, cname, fe_aid, fe_concept, val))
        imp_rows.sort(key=lambda r: -abs(r[4]))
        with (target / "covariateImportance.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "covariateId",
                    "covariateName",
                    "analysisId",
                    "conceptId",
                    "valueAsConceptId",
                    "collisions",
                    "covariateValue",
                ]
            )
            for fe_id, cname, fe_aid, fe_concept, val in imp_rows:
                writer.writerow([fe_id, cname, fe_aid, fe_concept, "NA", "NA", repr(val)])
    except Exception:
        for child in target.glob("*"):
            child.unlink(missing_ok=True)
        target.rmdir()
        raise

    n_nonzero = sum(1 for v in imp_map.values() if v != 0.0)
    transferred.append(
        f"Exported {type(est).__name__} ({n_nonzero} non-zero coefficients) to savePlpModel folder"
    )
    return tuple(transferred), tuple(dropped)
