"""Import R PatientLevelPrediction Parquet data, partitions and modelDesign JSON files."""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
import re
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn, cast

import numpy as np
import pyarrow as pa

from prognos._analysis import Analysis
from prognos._data import Attrition, AttritionStep, CovariateData, PredictionData
from prognos._db.covariates import covariates_schema, reference_schema
from prognos._db.population import COHORT_ROW_COLUMNS, label
from prognos._engine.cache import spec_hash
from prognos._engine.parquet import read_parquet
from prognos._errors import DataError, SpecError, expect, message
from prognos._problem import Cohort, Problem, TimeAtRisk
from prognos._provenance import capture_provenance
from prognos._split import Partition, Split
from prognos._tuning import Choice, Tuning
from prognos.bridge._fe_map import fe_settings_to_prognos, map_fe_analysis_ref, map_fe_covariate_id
from prognos.extend import Estimator
from prognos.models import MLP, CoxRegression, LightGBM, LogisticRegression, ResNet, XGBoost
from prognos.preprocessing import (
    Normalize,
    PreprocessingStep,
    RemoveRareCovariates,
    RemoveRedundantCovariates,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "import_plp_analyses",
    "import_plp_analysis",
    "import_plp_data",
    "import_plp_partition",
]


_INT32_MAX = 2**31 - 1


def _reject_nonfinite_json(token: str) -> NoReturn:
    raise ValueError(f"JSON contains non-finite numeric constant {token!r}")


def _check_safe_path(target: Path, *, kind: str, root: Path | None = None) -> Path:
    """Verify ``target`` and its parent chain contain no symlinks or escapes."""
    if not target.is_absolute():
        cur = Path()
        for part in target.parts:
            cur = cur / part
            if cur.is_symlink():
                raise DataError(
                    message(
                        f"Refusing to read symlinked {kind}: {cur}.",
                        "Symlinked bridge inputs are rejected for security.",
                        f"Pass a real local {kind} path.",
                        str(target),
                    )
                )
    if target.is_symlink() or target.parent.is_symlink():
        raise DataError(
            message(
                f"Refusing to read symlinked {kind}: {target}.",
                "Symlinked bridge inputs are rejected for security.",
                f"Pass a real local {kind} path.",
                str(target),
            )
        )
    if root is not None:
        try:
            target.resolve().relative_to(root.resolve())
        except ValueError as error:
            raise DataError(
                message(
                    f"Bridge file {target} escapes directory {root}.",
                    "Every imported artifact must reside inside the target folder.",
                    "Pass a clean export directory without external links.",
                    str(target),
                )
            ) from error
    return target


def _check_int32_row_ids(values: NDArray[np.int64], what: str) -> None:
    if values.size == 0:
        return
    min_id = int(np.min(values))
    max_id = int(np.max(values))
    if min_id < 0 or max_id > _INT32_MAX:
        raise DataError(
            message(
                f"{what} rowId values must fit in non-negative 32-bit signed integers.",
                f"Found rowId values outside 0..{_INT32_MAX} ({min_id}..{max_id}), which would "
                "overflow prognos' int32 row_id column.",
                "Renumber or keep rowId values within 0..2147483647 before exporting from R.",
                (min_id, max_id),
            )
        )


def _require_parquet(directory: Path, name: str, columns: Sequence[str]) -> pa.Table:
    file_path = _check_safe_path(directory / name, kind=f"Parquet file {name}", root=directory)
    if not file_path.is_file():
        raise DataError(
            message(
                f"Required R export file is missing: {name}.",
                "import_data expects plpdata_cohorts.parquet, plpdata_outcomes.parquet, "
                "covariates.parquet, covariate_ref.parquet and analysis_ref.parquet.",
                "Export all five tables from R plpData as Parquet.",
                str(file_path),
            )
        )
    table = read_parquet(file_path)
    missing = [c for c in columns if c not in table.column_names]
    if missing:
        raise DataError(
            message(
                f"{name} is missing required columns: {missing}.",
                f"Expected at least {list(columns)}.",
                "Re-export the table from R with standard PLP column names.",
                missing,
            )
        )
    return table


def _to_int64_array(table: pa.Table, col: str) -> NDArray[np.int64]:
    arr = table.column(col)
    if arr.null_count:
        raise DataError(
            message(
                f"Column {col!r} contains null values.",
                "Identifier columns cannot be null.",
                "Check the exported Parquet file.",
                arr.null_count,
            )
        )
    return np.asarray(arr.to_numpy(zero_copy_only=False), dtype=np.int64)


def import_plp_data(
    path: str | os.PathLike[str], problem: Problem
) -> tuple[PredictionData, tuple[str, ...], tuple[str, ...]]:
    """Read R PLP Parquet exports and label them with ``problem``.

    Preserves R's ``rowId`` unchanged in ``data.population["row_id"]`` and in
    ``data.covariate_data`` so that `import_partition` row IDs match 1-to-1.
    """
    expect(problem, Problem, function="import_data", argument="problem")
    directory = _check_safe_path(Path(path), kind="data directory")
    if not directory.is_dir():
        raise DataError(
            message(
                f"R data export directory does not exist: {directory}.",
                "Pass the folder containing the five Parquet files exported from R plpData.",
                "Check the path.",
                str(directory),
            )
        )

    cohorts = _require_parquet(
        directory,
        "plpdata_cohorts.parquet",
        (
            "rowId",
            "subjectId",
            "cohortStartDate",
            "daysFromObsStart",
            "daysToCohortEnd",
            "daysToObsEnd",
        ),
    )
    age_col = (
        "ageYear"
        if "ageYear" in cohorts.column_names
        else ("age" if "age" in cohorts.column_names else None)
    )
    gender_col = (
        "gender"
        if "gender" in cohorts.column_names
        else ("genderConceptId" if "genderConceptId" in cohorts.column_names else None)
    )
    if age_col is None or gender_col is None:
        raise DataError(
            message(
                "plpdata_cohorts.parquet is missing age or gender columns.",
                "Expected 'ageYear' (or 'age') and 'gender' (or 'genderConceptId').",
                "Export plpData$cohorts with standard PLP columns.",
                cohorts.column_names,
            )
        )

    outcomes_raw = _require_parquet(
        directory, "plpdata_outcomes.parquet", ("rowId", "outcomeId", "daysToEvent")
    )
    cov_long = _require_parquet(
        directory, "covariates.parquet", ("rowId", "covariateId", "covariateValue")
    )
    cov_ref = _require_parquet(
        directory,
        "covariate_ref.parquet",
        ("covariateId", "covariateName", "analysisId", "conceptId"),
    )
    analysis_ref = _require_parquet(
        directory,
        "analysis_ref.parquet",
        (
            "analysisId",
            "analysisName",
            "domainId",
            "startDay",
            "endDay",
            "isBinary",
            "missingMeansZero",
        ),
    )

    cohort_row_ids_arr = _to_int64_array(cohorts, "rowId")
    _check_int32_row_ids(cohort_row_ids_arr, "plpdata_cohorts.parquet")
    o_row_ids = _to_int64_array(outcomes_raw, "rowId")
    _check_int32_row_ids(o_row_ids, "plpdata_outcomes.parquet")
    raw_c_rows = _to_int64_array(cov_long, "rowId")
    _check_int32_row_ids(raw_c_rows, "covariates.parquet")

    # Build cohort_rows matching COHORT_ROW_COLUMNS
    n_cohort = cohorts.num_rows
    sex_raw = cohorts.column(gender_col).to_pylist()
    sex_labels = [
        "female"
        if v is not None and int(v) == 8532
        else ("male" if v is not None and int(v) == 8507 else "unknown")
        for v in sex_raw
    ]
    cohort_cols: dict[str, pa.Array | pa.ChunkedArray] = {
        "row_id": pa.array(cohort_row_ids_arr, type=pa.int64()),
        "person_id": pa.array(_to_int64_array(cohorts, "subjectId"), type=pa.int64()),
        "index_date": cohorts.column("cohortStartDate").cast(pa.date32()),
        "days_to_cohort_end": cohorts.column("daysToCohortEnd").cast(pa.int64()),
        "days_from_obs_start": cohorts.column("daysFromObsStart").cast(pa.int64()),
        "days_to_obs_end": cohorts.column("daysToObsEnd").cast(pa.int64()),
        "age": cohorts.column(age_col).cast(pa.int16()),
        "sex": pa.array(sex_labels, type=pa.string()),
        "race": pa.nulls(n_cohort, pa.string()),
        "ethnicity": pa.nulls(n_cohort, pa.string()),
    }
    cohort_rows = pa.Table.from_arrays(
        list(cohort_cols.values()), names=list(cohort_cols.keys())
    ).select(list(COHORT_ROW_COLUMNS))

    # Filter outcomes by problem.outcome.id when set
    o_outcome_ids = _to_int64_array(outcomes_raw, "outcomeId")
    o_days = outcomes_raw.column("daysToEvent").cast(pa.int64())
    if problem.outcome.id is not None:
        keep_o = o_outcome_ids == int(problem.outcome.id)
        outcomes_table = pa.Table.from_arrays(
            [
                pa.array(o_row_ids[keep_o], type=pa.int64()),
                o_days.filter(pa.array(keep_o, type=pa.bool_())),
            ],
            names=["row_id", "days_to_outcome"],
        )
    else:
        outcomes_table = pa.Table.from_arrays(
            [
                pa.array(o_row_ids, type=pa.int64()),
                o_days,
            ],
            names=["row_id", "days_to_outcome"],
        )

    labelled = label(cohort_rows, outcomes_table, problem)
    # Preserve R's original rowId in population["row_id"]!
    preserved_row_ids = labelled.cohort_row_ids.astype(np.int64)
    _check_int32_row_ids(preserved_row_ids, "population")
    population = labelled.population.set_column(
        0, "row_id", pa.array(preserved_row_ids.astype(np.int32), type=pa.int32())
    )
    attrition = Attrition._create(
        [
            AttritionStep(
                step=s.step,
                description=s.description,
                entries=s.entries,
                persons=s.persons,
                outcomes=s.outcomes,
                removed_entries=s.removed_entries,
                removed_persons=s.removed_persons,
            )
            for s in labelled.steps
        ]
    )

    # Translate analysis_ref + covariate_ref
    allow_index_day = problem.time_at_risk.start == 0
    cov_ref_rows = cov_ref.to_pylist()
    fe_map = map_fe_analysis_ref(
        analysis_ref.to_pylist(),
        allow_index_day=allow_index_day,
        covariate_ref_rows=cov_ref_rows,
    )
    transferred: list[str] = [
        f"Imported {population.num_rows} labelled population rows (from {n_cohort} target entries)",
        *fe_map.transferred,
    ]
    dropped: list[str] = list(fe_map.dropped)

    fe_to_pg: dict[int, int] = {}
    pg_missing_means_zero: dict[int, bool] = {}
    ref_rows: dict[int, dict[str, object]] = {}
    dropped_cov_refs = 0
    for row in cov_ref_rows:
        raw_cid = row.get("covariateId")
        raw_aid = row.get("analysisId")
        if raw_cid is None or raw_aid is None:
            dropped_cov_refs += 1
            continue
        fe_cid = int(raw_cid)
        fe_aid = int(raw_aid)
        concept_raw = row.get("conceptId")
        concept_id = int(concept_raw) if concept_raw is not None else None
        cname = str(row.get("covariateName") or "")
        mapped = map_fe_covariate_id(
            fe_cid, fe_map, analysis_id=fe_aid, concept_id=concept_id, covariate_name=cname
        )
        if mapped is None:
            dropped_cov_refs += 1
            continue
        fe_to_pg[fe_cid] = mapped.covariate_id
        pg_missing_means_zero[mapped.covariate_id] = mapped.missing_means_zero
        ref_rows[mapped.covariate_id] = mapped.to_ref_dict()

    if dropped_cov_refs:
        dropped.append(f"Dropped {dropped_cov_refs} covariate_ref rows from unmapped analyses")

    # Map covariates.parquet rows, filtering to kept population rowIds and mapped covariates
    raw_c_ids = _to_int64_array(cov_long, "covariateId")
    cov_val_col = cov_long.column("covariateValue")
    if cov_val_col.null_count:
        raise DataError(
            message(
                "covariates.parquet column 'covariateValue' contains null values.",
                "Every covariate measurement must have a finite numeric value.",
                "Remove or impute nulls before exporting covariates from R.",
                cov_val_col.null_count,
            )
        )
    raw_c_vals = np.asarray(cov_val_col.to_numpy(zero_copy_only=False), dtype=np.float32)
    if raw_c_vals.size and not bool(np.all(np.isfinite(raw_c_vals))):
        raise DataError(
            message(
                "covariates.parquet column 'covariateValue' contains NaN or Inf.",
                "Non-finite covariate values cannot be used in prediction models.",
                "Filter non-finite values in R before exporting covariates.",
                int(np.sum(~np.isfinite(raw_c_vals))),
            )
        )

    sorted_kept = np.sort(preserved_row_ids)
    if sorted_kept.size and raw_c_rows.size:
        pos_r = np.clip(np.searchsorted(sorted_kept, raw_c_rows), 0, sorted_kept.size - 1)
        row_ok = sorted_kept[pos_r] == raw_c_rows
    else:
        row_ok = np.zeros(raw_c_rows.size, dtype=bool)

    sorted_fe_ids = np.array(sorted(fe_to_pg), dtype=np.int64)
    pg_id_lookup = np.array([fe_to_pg[int(fid)] for fid in sorted_fe_ids], dtype=np.int64)
    zero_lookup = np.array(
        [pg_missing_means_zero[int(pg_id)] for pg_id in pg_id_lookup], dtype=bool
    )
    if sorted_fe_ids.size and raw_c_ids.size:
        pos_c = np.clip(np.searchsorted(sorted_fe_ids, raw_c_ids), 0, sorted_fe_ids.size - 1)
        cov_ok = sorted_fe_ids[pos_c] == raw_c_ids
        mapped_pg = pg_id_lookup[pos_c]
        # Drop explicit 0.0 rows for covariates whose absence means zero (e.g. CHADS2=0 in R)
        nonzero_ok = (~zero_lookup[pos_c]) | (raw_c_vals != 0.0)
        keep_mask = row_ok & cov_ok & nonzero_ok
    else:
        keep_mask = np.zeros(raw_c_rows.size, dtype=bool)
        mapped_pg = np.zeros(raw_c_rows.size, dtype=np.int64)

    kept_rows = raw_c_rows[keep_mask].astype(np.int32)
    kept_pg = mapped_pg[keep_mask].astype(np.int64)
    kept_vals = raw_c_vals[keep_mask].astype(np.float32)

    long_table = pa.table(
        [
            pa.array(kept_rows, type=pa.int32()),
            pa.array(kept_pg, type=pa.int64()),
            pa.array(kept_vals, type=pa.float32()),
            pa.nulls(kept_rows.size, pa.int32()),
        ],
        schema=covariates_schema(),
    ).sort_by([("row_id", "ascending"), ("covariate_id", "ascending")])

    reference = pa.Table.from_pylist(
        [ref_rows[cid] for cid in sorted(ref_rows)], schema=reference_schema()
    )
    sparse = not np.array_equal(
        preserved_row_ids, np.arange(preserved_row_ids.size, dtype=np.int64)
    )
    cov_data = CovariateData._create(
        reference,
        n_rows=population.num_rows,
        table=long_table,
        valid_row_ids=preserved_row_ids if sparse else None,
    )
    data = PredictionData._create(
        problem=problem,
        covariates=fe_map.covariates,
        population=population,
        attrition=attrition,
        covariate_data=cov_data,
        source=None,
        provenance=capture_provenance(
            spec_hash=spec_hash({"problem": problem, "covariates": fe_map.covariates}),
            source=None,
            seed=0,
        ),
    )
    transferred.append(
        f"Imported {reference.num_rows} covariates ({long_table.num_rows} non-zero entries)"
    )
    return data, tuple(transferred), tuple(dropped)


def import_plp_partition(
    path: str | os.PathLike[str],
    *,
    data: PredictionData | None = None,
) -> Partition:
    """Read an R PatientLevelPrediction split Parquet file into a `Partition`."""
    if data is not None:
        expect(data, PredictionData, function="import_partition", argument="data")
    file_path = _check_safe_path(Path(path), kind="partition file")
    if not file_path.is_file():
        raise DataError(
            message(
                f"Partition file does not exist: {file_path}.",
                "Pass a Parquet file containing rowId and index columns from R PLP.",
                "Check the path.",
                str(file_path),
            )
        )
    table = read_parquet(file_path)
    missing = [c for c in ("rowId", "index") if c not in table.column_names]
    if missing:
        raise DataError(
            message(
                f"Partition file is missing required columns: {missing}.",
                "Expected 'rowId' and 'index' columns.",
                "Export the PLP split/folds data frame with rowId and index.",
                table.column_names,
            )
        )
    for col in ("rowId", "index"):
        if table.column(col).null_count:
            raise DataError(
                message(
                    f"Partition column {col!r} contains null values.",
                    "Every row must have a rowId and a fold/test index.",
                    "Remove null rows before exporting.",
                    table.column(col).null_count,
                )
            )
    row_ids = np.asarray(table.column("rowId").to_numpy(zero_copy_only=False), dtype=np.int64)
    _check_int32_row_ids(row_ids, "partition")
    raw_idx = np.asarray(table.column("index").to_numpy(zero_copy_only=False), dtype=np.float64)
    if not bool(np.all(np.isfinite(raw_idx))) or not bool(np.all(np.floor(raw_idx) == raw_idx)):
        raise DataError(
            message(
                "Partition 'index' column contains non-integer or non-finite values.",
                "R PLP split indices must be integers: -1 (test), 0 (unused), or 1..k (folds).",
                "Check the exported partition file.",
                raw_idx[:5].tolist(),
            )
        )
    idx_int = raw_idx.astype(np.int64)
    if idx_int.size and int(np.min(idx_int)) < -1:
        raise DataError(
            message(
                f"Partition 'index' contains invalid value {int(np.min(idx_int))}.",
                "Valid R PLP split indices are -1 (test), 0 (unused), and 1..k (training folds).",
                "Check the exported partition file.",
                int(np.min(idx_int)),
            )
        )

    # Resolve person_id
    person_col = next(
        (c for c in ("subjectId", "personId", "person_id") if c in table.column_names), None
    )
    if person_col is not None:
        if table.column(person_col).null_count:
            raise DataError(
                message(
                    f"Partition column {person_col!r} contains null values.",
                    "Every row needs a person_id to verify no person crosses parts.",
                    "Fill missing person IDs.",
                    table.column(person_col).null_count,
                )
            )
        person_ids = np.asarray(
            table.column(person_col).to_numpy(zero_copy_only=False), dtype=np.int64
        )
    elif data is not None:
        pop = data.population
        c_rows = np.asarray(pop.column("row_id").to_numpy(zero_copy_only=False), dtype=np.int64)
        c_subj = np.asarray(pop.column("person_id").to_numpy(zero_copy_only=False), dtype=np.int64)
        order = np.argsort(c_rows, kind="stable")
        sorted_r = c_rows[order]
        pos = np.clip(np.searchsorted(sorted_r, row_ids), 0, max(sorted_r.size - 1, 0))
        if row_ids.size and (sorted_r.size == 0 or not bool(np.all(sorted_r[pos] == row_ids))):
            missing_r = row_ids[sorted_r[pos] != row_ids][:5].tolist()
            raise DataError(
                message(
                    "Some partition rowIds are absent from data.population.",
                    "Cannot verify person-level splitting when rowIds cannot be matched.",
                    "Pass the PredictionData returned by import_data for this cohort.",
                    missing_r,
                )
            )
        person_ids = c_subj[order[pos]] if row_ids.size else np.zeros(0, dtype=np.int64)
    else:
        sibling = file_path.parent / "plpdata_cohorts.parquet"
        if sibling.exists() or sibling.is_symlink():
            _check_safe_path(
                sibling, kind="cohort file plpdata_cohorts.parquet", root=file_path.parent
            )
        if sibling.is_file():
            cohorts = read_parquet(sibling)
            if "rowId" in cohorts.column_names and "subjectId" in cohorts.column_names:
                c_rows = _to_int64_array(cohorts, "rowId")
                c_subj = _to_int64_array(cohorts, "subjectId")
                order = np.argsort(c_rows, kind="stable")
                sorted_r = c_rows[order]
                pos = np.clip(np.searchsorted(sorted_r, row_ids), 0, max(sorted_r.size - 1, 0))
                if row_ids.size and (
                    sorted_r.size == 0 or not bool(np.all(sorted_r[pos] == row_ids))
                ):
                    missing_r = row_ids[sorted_r[pos] != row_ids][:5].tolist()
                    raise DataError(
                        message(
                            "Some partition rowIds are absent from plpdata_cohorts.parquet.",
                            "Cannot verify person-level splitting when rowIds cannot be matched.",
                            "Ensure the partition belongs to the same plpdata_cohorts.parquet.",
                            missing_r,
                        )
                    )
                person_ids = c_subj[order[pos]] if row_ids.size else np.zeros(0, dtype=np.int64)
            else:
                warnings.warn(
                    "Partition file lacks a subjectId column and plpdata_cohorts.parquet lacks "
                    "rowId/subjectId; falling back to person_id = row_id, so person-level split "
                    "integrity cannot be verified. Include subjectId in the split Parquet file or "
                    "pass data= to import_partition().",
                    UserWarning,
                    stacklevel=3,
                )
                person_ids = row_ids.copy()
        else:
            warnings.warn(
                "Partition file lacks a subjectId column and no sibling plpdata_cohorts.parquet "
                "was found; falling back to person_id = row_id, so person-level split integrity "
                "cannot be verified. Include subjectId in the split Parquet file or pass data= "
                "to import_partition().",
                UserWarning,
                stacklevel=3,
            )
            person_ids = row_ids.copy()

    parts = [
        "test" if int(v) == -1 else ("unused" if int(v) == 0 else f"fold_{int(v) - 1}")
        for v in idx_int.tolist()
    ]
    return Partition._create(
        pa.table(
            {
                "row_id": pa.array(row_ids, type=pa.int64()),
                "person_id": pa.array(person_ids, type=pa.int64()),
                "part": pa.array(parts, type=pa.string()),
            }
        )
    )


def _scalar(value: object) -> object:
    if isinstance(value, list) and len(value) == 1:
        return value[0]
    return value


def _opt_int(value: object) -> int | None:
    v = _scalar(value)
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and math.isfinite(v):
        return int(v)
    return None


def _opt_float(value: object) -> float | None:
    v = _scalar(value)
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int | float) and math.isfinite(float(v)):
        return float(v)
    return None


def _translate_estimator(
    model_settings: Mapping[str, object] | None,
    transferred: list[str],
    dropped: list[str],
) -> tuple[Estimator | None, bool]:
    """Translate PLP ``modelSettings`` into a prognos ``Estimator`` and ``is_survival``."""
    if not model_settings:
        return None, False
    settings = model_settings.get("settings")
    s_dict = cast("Mapping[str, object]", settings) if isinstance(settings, Mapping) else {}
    param = model_settings.get("param")
    p_dict = cast("Mapping[str, object]", param) if isinstance(param, Mapping) else {}

    model_name = str(
        _scalar(model_settings.get("modelName"))
        or _scalar(s_dict.get("modelName"))
        or _scalar(s_dict.get("name"))
        or _scalar(model_settings.get("name"))
        or _scalar(p_dict.get("modelType"))
        or ""
    )
    cyclops_type = str(_scalar(s_dict.get("cyclopsModelType")) or "").lower()
    model_type = str(_scalar(s_dict.get("modelType")) or "").lower()
    fit_fn = str(_scalar(model_settings.get("fitFunction")) or "")
    name_low = model_name.lower()

    if fit_fn == "fitCyclopsModel" or cyclops_type in ("logistic", "cox"):
        prior_params = p_dict.get("priorParams")
        pp = cast("Mapping[str, object]", prior_params) if isinstance(prior_params, Mapping) else {}
        prior_type = str(_scalar(pp.get("priorType")) or "laplace").lower()
        penalty: Literal["lasso", "ridge"] = "ridge" if prior_type == "normal" else "lasso"
        cv_in_prior = _scalar(s_dict.get("crossValidationInPrior"))
        tol = _opt_float(s_dict.get("tolerance"))
        max_iter = _opt_int(s_dict.get("maxIterations")) or 3000
        var_val = _opt_float(pp.get("variance"))

        if cyclops_type == "cox" or model_type == "survival" or "cox" in name_low:
            if cv_in_prior is False and var_val is not None:
                est: Estimator = CoxRegression(
                    penalty=penalty,
                    variance=var_val,
                    tolerance=tol or 2e-7,
                    max_iterations=max_iter,
                )
            else:
                est = CoxRegression(
                    penalty=penalty,
                    tolerance=tol or 2e-7,
                    max_iterations=max_iter,
                )
                dropped.append(
                    "Cyclops auto-search prior variance bounds replaced by prognos "
                    "LogUniform(0.001, 10.0) search"
                )
            transferred.append(f"Mapped modelSettings ({model_name or 'cox'}) -> CoxRegression")
            return est, True

        if cv_in_prior is False and var_val is not None:
            est = LogisticRegression(
                penalty=penalty,
                variance=var_val,
                tolerance=tol or 2e-6,
                max_iterations=max_iter,
            )
        else:
            est = LogisticRegression(
                penalty=penalty,
                tolerance=tol or 2e-6,
                max_iterations=max_iter,
            )
            dropped.append(
                "Cyclops auto-search prior variance bounds replaced by prognos "
                "LogUniform(0.001, 10.0) search"
            )
        transferred.append(
            f"Mapped modelSettings ({model_name or 'logistic'}) -> LogisticRegression({penalty})"
        )
        return est, False

    if "lightgbm" in name_low:
        ntrees = p_dict.get("nEstimators") or p_dict.get("nrounds") or p_dict.get("ntrees")
        num_leaves = p_dict.get("numLeaves")
        max_depth = p_dict.get("maxDepth")
        learn_rate = p_dict.get("learningRate") or p_dict.get("learnRate")

        def _lgb_int_hp(raw: object, default: int) -> int | Choice[int]:
            if isinstance(raw, list) and len(raw) > 1:
                return Choice(tuple(int(x) for x in raw))
            v = _opt_int(raw)
            return default if v is None else v

        def _lgb_depth_hp(raw: object) -> int | Choice[int | None] | None:
            if isinstance(raw, list) and len(raw) > 1:
                vals = tuple(None if int(x) <= 0 else int(x) for x in raw)
                return Choice(vals)
            v = _opt_int(raw)
            return None if (v is None or v <= 0) else v

        def _lgb_float_hp(raw: object, default: float) -> float | Choice[float]:
            if isinstance(raw, list) and len(raw) > 1:
                return Choice(tuple(float(x) for x in raw))
            v = _opt_float(raw)
            return default if v is None else v

        est = LightGBM(
            n_trees=_lgb_int_hp(ntrees, 300),
            num_leaves=_lgb_int_hp(num_leaves, 31),
            max_depth=_lgb_depth_hp(max_depth),
            learning_rate=_lgb_float_hp(learn_rate, 0.1),
            reg_lambda=1.0,
        )
        transferred.append(f"Mapped modelSettings ({model_name}) -> LightGBM")
        return est, False

    if "gradientboosting" in name_low or "xgboost" in name_low:
        ntrees = p_dict.get("ntrees")
        max_depth = p_dict.get("maxDepth")
        learn_rate = p_dict.get("learnRate")

        def _int_hp(raw: object, default: int) -> int | Choice[int]:
            if isinstance(raw, list) and len(raw) > 1:
                return Choice(tuple(int(x) for x in raw))
            v = _opt_int(raw)
            return default if v is None else v

        def _float_hp(raw: object, default: float) -> float | Choice[float]:
            if isinstance(raw, list) and len(raw) > 1:
                return Choice(tuple(float(x) for x in raw))
            v = _opt_float(raw)
            return default if v is None else v

        est = XGBoost(
            n_trees=_int_hp(ntrees, 300),
            max_depth=_int_hp(max_depth, 6),
            learning_rate=_float_hp(learn_rate, 0.1),
            reg_lambda=1.0,
        )
        transferred.append(f"Mapped modelSettings ({model_name}) -> XGBoost")
        return est, False

    if "resnet" in name_low:
        transferred.append(f"Mapped modelSettings ({model_name}) -> ResNet (defaults)")
        dropped.append(
            "Deep-learning hyperparameters from R modelSettings left at prognos defaults"
        )
        return ResNet(), False

    if "mlp" in name_low:
        transferred.append(f"Mapped modelSettings ({model_name}) -> MLP (defaults)")
        dropped.append(
            "Deep-learning hyperparameters from R modelSettings left at prognos defaults"
        )
        return MLP(), False

    dropped.append(
        f"modelSettings ({model_name or fit_fn or 'unknown'}) has no direct prognos mapping; "
        "left at default estimator"
    )
    return None, model_type == "survival"


def _load_plp_designs(path: str | os.PathLike[str]) -> list[Mapping[str, object]]:
    file_path = _check_safe_path(Path(path), kind="modelDesign file")
    if not file_path.is_file():
        raise DataError(
            message(
                f"modelDesign JSON file does not exist: {file_path}.",
                "Pass a JSON file written by savePlpAnalysesJson or ParallelLogger.",
                "Check the path.",
                str(file_path),
            )
        )
    try:
        raw = json.loads(
            file_path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite_json
        )
    except (OSError, ValueError, UnicodeDecodeError) as error:
        raise DataError(
            message(
                f"Could not read modelDesign JSON: {error}.",
                "Expected a valid UTF-8 JSON file.",
                "Check the file.",
                str(file_path),
            )
        ) from error

    if isinstance(raw, list) and raw and all(isinstance(item, dict) for item in raw):
        return [cast("Mapping[str, object]", item) for item in raw]
    if isinstance(raw, dict):
        analyses_val = raw.get("analyses")
        if (
            isinstance(analyses_val, list)
            and analyses_val
            and all(isinstance(item, dict) for item in analyses_val)
        ):
            return [cast("Mapping[str, object]", item) for item in analyses_val]
        return [cast("Mapping[str, object]", raw)]
    raise DataError(
        message(
            "modelDesign JSON must be an object or non-empty list of objects.",
            f"Got {type(raw).__name__}.",
            "Pass a PLP modelDesign JSON file from savePlpAnalysesJson or ParallelLogger.",
            type(raw).__name__,
        )
    )


def import_plp_analyses(
    path: str | os.PathLike[str], *, strict: bool = True
) -> tuple[list[Analysis], tuple[str, ...], tuple[str, ...]]:
    """Translate every design in an R ``savePlpAnalysesJson`` file into ``Analysis`` objects."""
    designs = _load_plp_designs(path)
    analyses: list[Analysis] = []
    all_transferred: list[str] = []
    all_dropped: list[str] = []
    multi = len(designs) > 1
    for i, design in enumerate(designs):
        analysis, transferred, dropped = _translate_design(design, strict=strict)
        analyses.append(analysis)
        prefix = f"[design {i}] " if multi else ""
        all_transferred.extend(f"{prefix}{line}" for line in transferred)
        all_dropped.extend(f"{prefix}{line}" for line in dropped)
    return analyses, tuple(all_transferred), tuple(all_dropped)


def import_plp_analysis(
    path: str | os.PathLike[str],
    *,
    strict: bool = True,
    index: int | None = None,
) -> tuple[Analysis, tuple[str, ...], tuple[str, ...]]:
    """Translate one R `modelDesign` JSON design into a prognos `Analysis`."""
    designs = _load_plp_designs(path)
    if index is None:
        if len(designs) > 1:
            raise DataError(
                message(
                    f"modelDesign JSON contains {len(designs)} analyses.",
                    "import_analysis() returns a single Analysis.",
                    f"Pass index=0..{len(designs) - 1} to select one, or call "
                    "import_analyses() to import all of them.",
                    len(designs),
                )
            )
        design = designs[0]
    else:
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(designs):
            raise SpecError(
                message(
                    f"Design index {index!r} is out of range for {len(designs)} design(s).",
                    f"Valid design indices are 0 to {len(designs) - 1}.",
                    f"Pass an integer from 0 to {len(designs) - 1}.",
                    index,
                )
            )
        design = designs[index]
    return _translate_design(design, strict=strict)


def _parse_r_study_date(raw: object) -> str | None:
    """Parse an R PatientLevelPrediction date ('YYYYMMDD', 8-digit int, or 'YYYY-MM-DD')."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        text = str(raw)
        if not re.fullmatch(r"\d{8}", text):
            return None
        text = f"{text[:4]}-{text[4:6]}-{text[6:8]}"
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        if re.fullmatch(r"\d{8}", text):
            text = f"{text[:4]}-{text[4:6]}-{text[6:8]}"
        elif not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            return None
    else:
        return None
    try:
        return _dt.date.fromisoformat(text).isoformat()
    except ValueError:
        return None


def _translate_design(
    design: Mapping[str, object], *, strict: bool
) -> tuple[Analysis, tuple[str, ...], tuple[str, ...]]:

    transferred: list[str] = []
    dropped: list[str] = []
    pop_issues: list[str] = []

    ms_raw = design.get("modelSettings")
    ms_dict = cast("Mapping[str, object]", ms_raw) if isinstance(ms_raw, Mapping) else None
    estimator, is_survival = _translate_estimator(ms_dict, transferred, dropped)

    restrict_raw = design.get("restrictPlpDataSettings")
    restrict = (
        cast("Mapping[str, object]", restrict_raw) if isinstance(restrict_raw, Mapping) else {}
    )
    pop_raw = design.get("populationSettings")
    pop = cast("Mapping[str, object]", pop_raw) if isinstance(pop_raw, Mapping) else {}

    # Parse cohort calendar date bounds (studyStartDate / studyEndDate)
    parsed_dates: dict[str, str | None] = {"studyStartDate": None, "studyEndDate": None}
    for date_key in ("studyStartDate", "studyEndDate"):
        val = _scalar(restrict.get(date_key))
        if val is None or (isinstance(val, str) and not val.strip()):
            continue
        iso = _parse_r_study_date(val)
        if iso is None:
            pop_issues.append(
                f"restrictPlpDataSettings.{date_key}={val!r} is not a valid YYYYMMDD or "
                "YYYY-MM-DD calendar date"
            )
        else:
            parsed_dates[date_key] = iso
    study_start = parsed_dates["studyStartDate"]
    study_end = parsed_dates["studyEndDate"]
    if study_start is not None and study_end is not None and study_end < study_start:
        pop_issues.append(
            f"restrictPlpDataSettings.studyEndDate={study_end!r} is before "
            f"studyStartDate={study_start!r}"
        )
        study_start = None
        study_end = None

    restrict_washout = _opt_int(restrict.get("washoutPeriod"))
    pop_washout = _opt_int(pop.get("washoutPeriod"))
    if (
        restrict_washout is not None
        and pop_washout is not None
        and restrict_washout > 0
        and pop_washout > 0
        and restrict_washout != pop_washout
    ):
        pop_issues.append(
            f"restrictPlpDataSettings.washoutPeriod ({restrict_washout}) disagrees with "
            f"populationSettings.washoutPeriod ({pop_washout})"
        )
    washout = max(restrict_washout or 0, pop_washout or 0)

    restrict_first = bool(_scalar(restrict.get("firstExposureOnly")) or False)
    pop_first = bool(_scalar(pop.get("firstExposureOnly")) or False)
    first_entry = restrict_first or pop_first

    tar_start = _opt_int(pop.get("riskWindowStart"))
    tar_end = _opt_int(pop.get("riskWindowEnd"))
    if tar_start is None:
        tar_start = 1
    if tar_end is None:
        tar_end = 365
    sa_raw = str(_scalar(pop.get("startAnchor")) or "cohort start").strip().lower()
    ea_raw = str(_scalar(pop.get("endAnchor")) or "cohort start").strip().lower()
    start_anchor: Literal["cohort_start", "cohort_end"] = (
        "cohort_end" if "end" in sa_raw else "cohort_start"
    )
    end_anchor: Literal["cohort_start", "cohort_end"] = (
        "cohort_end" if "end" in ea_raw else "cohort_start"
    )

    restrict_tar_end = _scalar(pop.get("restrictTarToCohortEnd"))
    if restrict_tar_end is True and end_anchor != "cohort_end":
        pop_issues.append(
            "populationSettings.restrictTarToCohortEnd=True has no direct prognos equivalent "
            "when endAnchor is 'cohort start'"
        )

    binary_flag = _scalar(pop.get("binary"))
    if binary_flag is False:
        is_survival = True

    require_tar = _scalar(pop.get("requireTimeAtRisk"))
    include_all = _scalar(pop.get("includeAllOutcomes"))
    min_tar = _opt_int(pop.get("minTimeAtRisk"))

    if is_survival:
        if require_tar is True and (min_tar is None or min_tar > 0):
            pop_issues.append(
                f"Survival analysis has requireTimeAtRisk=True (minTimeAtRisk={min_tar}), "
                "which biases censoring and is refused by prognos survival models"
            )
        incomplete_follow_up: Literal["keep", "drop", "drop_non_outcomes"] = "keep"
    elif require_tar is False or min_tar == 0:
        incomplete_follow_up = "keep"
    else:
        tar_span = tar_end - tar_start if start_anchor == end_anchor else None
        if min_tar is not None and tar_span is not None and min_tar not in (tar_span, tar_span + 1):
            pop_issues.append(
                f"populationSettings.minTimeAtRisk={min_tar} is a partial follow-up threshold "
                f"(TAR is {tar_start}..{tar_end}) and has no prognos equivalent"
            )
            incomplete_follow_up = "keep"
        else:
            incomplete_follow_up = "drop" if include_all is False else "drop_non_outcomes"

    if pop_issues:
        if strict:
            raise SpecError(
                message(
                    "R modelDesign has population-changing settings with no prognos equivalent.",
                    "; ".join(pop_issues),
                    "Pass strict=False to drop these settings and fall back to prognos defaults.",
                    pop_issues,
                )
            )
        dropped.extend(pop_issues)

    remove_prior = _scalar(pop.get("removeSubjectsWithPriorOutcome"))
    prior_outcome: Literal["exclude", "keep"] = "keep" if remove_prior is False else "exclude"
    raw_lookback = _opt_int(pop.get("priorOutcomeLookback"))
    if prior_outcome == "keep" or raw_lookback is None or raw_lookback >= 99999:
        lookback: int | None = None
    elif raw_lookback <= 0:
        if tar_start <= 1 or raw_lookback < 0:
            prior_outcome = "keep"
            lookback = None
        else:
            lookback = 0
            dropped.append(
                f"priorOutcomeLookback=0 with riskWindowStart={tar_start} > 1 keeps "
                "daysToEvent == 0 in R createStudyPopulation, whereas prognos "
                "prior_outcome_lookback=0 excludes daysToEvent == 0"
            )
    else:
        lookback = raw_lookback - 1

    target_id = _opt_int(design.get("targetId"))
    outcome_id = _opt_int(design.get("outcomeId"))
    problem = Problem(
        target=Cohort(target_id if target_id is not None else 0),
        outcome=Cohort(outcome_id if outcome_id is not None else 0),
        time_at_risk=TimeAtRisk(
            tar_start, tar_end, start_anchor=start_anchor, end_anchor=end_anchor
        ),
        first_entry_only=first_entry,
        min_prior_observation=washout,
        prior_outcome=prior_outcome,
        prior_outcome_lookback=lookback,
        incomplete_follow_up=incomplete_follow_up,
        start_date=study_start,
        end_date=study_end,
    )
    date_note = ""
    if study_start is not None or study_end is not None:
        date_note = f", dates={study_start or '..'}..{study_end or '..'}"
    transferred.append(
        f"Mapped Problem(target={problem.target.id}, outcome={problem.outcome.id}, "
        f"tar={tar_start}..{tar_end}, follow_up={incomplete_follow_up!r}{date_note})"
    )

    # Covariates
    fe_map = fe_settings_to_prognos(design.get("covariateSettings"), allow_index_day=tar_start == 0)
    transferred.extend(fe_map.transferred)
    dropped.extend(fe_map.dropped)
    covariates = fe_map.covariates if fe_map.covariates.analyses else None

    # Preprocessing
    pp_raw = design.get("preprocessSettings")
    preprocessing: list[PreprocessingStep] | None = None
    if isinstance(pp_raw, Mapping):
        pp = cast("Mapping[str, object]", pp_raw)
        steps: list[PreprocessingStep] = []
        mf = _opt_float(pp.get("minFraction"))
        if mf is not None and mf > 0:
            steps.append(RemoveRareCovariates(min_fraction=mf))
        if _scalar(pp.get("removeRedundancy")) is True:
            steps.append(RemoveRedundantCovariates())
        if _scalar(pp.get("normalize")) is True:
            steps.append(Normalize(method="max"))
        preprocessing = steps
        transferred.append(f"Mapped preprocessSettings -> {len(steps)} preprocessing steps")

    # Split
    split_raw = design.get("splitSettings")
    split_obj: Split | None = None
    seed = 0
    if isinstance(split_raw, Mapping):
        sp = cast("Mapping[str, object]", split_raw)
        test_frac = _opt_float(sp.get("test"))
        nfold = _opt_int(sp.get("nfold"))
        sp_seed = _opt_int(sp.get("seed"))
        if sp_seed is not None and sp_seed >= 0:
            seed = sp_seed
        splitter_fn = str(_scalar(sp.get("attr_fun")) or "randomSplitter")
        method: Literal["random", "temporal"] = (
            "temporal" if "time" in splitter_fn.lower() else "random"
        )
        max_train_out = _opt_int(sp.get("maxTrainingOutcomes"))
        if splitter_fn == "outcomeLimitedSplitter" and max_train_out is not None:
            folds_val = 3 if nfold is None else max(nfold, 2)
            split_obj = Split(
                test_fraction=0.25 if test_frac is None else test_frac,
                folds=folds_val,
                method="random",
                stratify=True,
                max_training_outcomes=max(max_train_out, folds_val),
            )
            transferred.append(
                f"Mapped splitSettings ({splitter_fn}) -> "
                f"Split(test_fraction={split_obj.test_fraction}, "
                f"folds={split_obj.folds}, max_training_outcomes={split_obj.max_training_outcomes})"
            )
        else:
            split_obj = Split(
                test_fraction=0.25 if test_frac is None else test_frac,
                folds=3 if nfold is None else max(nfold, 2),
                method=method,
                stratify=True,
            )
            transferred.append(
                f"Mapped splitSettings ({splitter_fn}) -> "
                f"Split(test_fraction={split_obj.test_fraction}, "
                f"folds={split_obj.folds}, method={method!r})"
            )

    # Sample / Feature engineering / Hyperparameter settings
    sample_raw = design.get("sampleSettings")
    sample_items = (
        [sample_raw]
        if isinstance(sample_raw, Mapping)
        else (sample_raw if isinstance(sample_raw, list) else [])
    )
    for item in sample_items:
        if isinstance(item, Mapping):
            fun = _scalar(item.get("attr_fun"))
            if fun is not None and fun != "sameData":
                dropped.append(f"sampleSettings ({fun}) has no prognos equivalent")

    fe_raw = design.get("featureEngineeringSettings")
    fe_items = (
        [fe_raw] if isinstance(fe_raw, Mapping) else (fe_raw if isinstance(fe_raw, list) else [])
    )
    for item in fe_items:
        if isinstance(item, Mapping):
            fun = _scalar(item.get("attr_fun"))
            if fun is not None and fun != "sameData":
                dropped.append(f"featureEngineeringSettings ({fun}) has no prognos equivalent")

    hp_raw = design.get("hyperparameterSettings")
    tuning_obj: Tuning | None = None
    if isinstance(hp_raw, Mapping):
        hp = cast("Mapping[str, object]", hp_raw)
        search_raw = str(_scalar(hp.get("search")) or "grid").lower()
        strategy: Literal["grid", "random"] = "random" if search_raw == "random" else "grid"
        tm = hp.get("tuningMetric")
        tm_name = (
            str(_scalar(cast("Mapping[str, object]", tm).get("name")) or "").lower()
            if isinstance(tm, Mapping)
            else ""
        )
        metric_map: dict[str, Literal["auto", "auroc", "auprc", "brier"]] = {
            "auc": "auroc",
            "auroc": "auroc",
            "auprc": "auprc",
            "brier": "brier",
        }
        chosen_metric: Literal["auto", "auroc", "auprc", "brier"] = (
            "auto" if is_survival else metric_map.get(tm_name, "auto")
        )
        if tm_name and tm_name not in metric_map:
            dropped.append(f"hyperparameterSettings.tuningMetric={tm_name!r} mapped to 'auto'")
        tuning_obj = Tuning(strategy=strategy, metric=chosen_metric)

    max_persons = _opt_int(restrict.get("sampleSize"))
    horizons: tuple[int, ...] | None = None
    if is_survival and start_anchor != end_anchor:
        horizons = (365,)
        dropped.append("Survival analysis with cohort_end TAR defaulted to horizons=(365,)")

    analysis = Analysis(
        problem=problem,
        covariates=covariates,
        estimator=estimator,
        preprocessing=preprocessing,
        split=split_obj,
        tuning=tuning_obj,
        horizons=horizons,
        max_persons=max_persons,
        seed=seed,
    )
    return analysis, tuple(transferred), tuple(dropped)
