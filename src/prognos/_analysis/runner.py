"""Running, checking and collecting studies across databases."""

from __future__ import annotations

import dataclasses
import importlib
import itertools
import json
import multiprocessing
import os
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from prognos._analysis.development import (
    Analysis,
    DevelopmentResult,
    _develop_on,
    _filled,
    _warn_about_follow_up,
    logger,
)
from prognos._analysis.study import (
    Execution,
    LedgerStorage,
    ModelValidation,
    Study,
    StudyResult,
    _canonical_hash,
    _check_request_horizons,
    _database,
    _Failure,
    _label,
    _model_identity,
    _model_of,
    _not_fittable,
    _recalibrate_identity,
    _recalibration_method,
    _study_identity,
    _validation_database,
    _validation_label,
)
from prognos._codec import decode, encode, spec_hash
from prognos._cohorts import (
    GENERATED_COHORT_TABLE,
    cohort_statements,
    definition_cohort_id,
    definition_sha256,
    import_circe,
)
from prognos._data import (
    PredictionData,
    _check_cohort_presence_collisions,
    _check_windows,
    checked_cohort_mapping,
    covariate_cohorts,
)
from prognos._database import CdmDatabase
from prognos._db.population import cohort_fingerprint_sql
from prognos._diagnostics import Check, Diagnostics, _small, diagnose_for_outcome
from prognos._errors import (
    CohortError,
    DatabaseError,
    DataError,
    MissingDependencyError,
    SpecError,
    expect,
    expect_count,
    expect_path,
    message,
)
from prognos._export import safe_count
from prognos._ledger import StudyLedger
from prognos._model import Model
from prognos._prepared import PreparedSplit, PreparedTestSet, prepare
from prognos._problem import Cohort, Problem
from prognos._progress import progress_scope
from prognos._provenance import source_to_dict
from prognos._results import RESULT_FILE, save_development
from prognos._split import Partition
from prognos._split import split as make_partition
from prognos._validation import ValidationResult
from prognos.covariates import CohortPresence, Covariates
from prognos.preprocessing import PreprocessingStep, ScreenedInteractions

if TYPE_CHECKING:
    from prognos._evaluation import Evaluation
    from prognos.extend import OutcomeType


def _prep_depends_on_outcome_type(steps: Sequence[PreprocessingStep]) -> bool:
    """Return True if any preprocessing step's fit can depend on ``training.outcome_type``."""
    return any(
        (isinstance(step, ScreenedInteractions) and step.outcome_type == "auto")
        or type(step).__module__ != "prognos.preprocessing"
        for step in steps
    )


_MODULE_NAME = re.compile(r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)*$")


def import_extensions(extensions: object, *, source: str = "extensions") -> tuple[str, ...]:
    """Validate and import trusted extension packages listed by the caller or site file."""
    if isinstance(extensions, (str, bytes)) or not isinstance(extensions, Sequence):
        raise SpecError(
            message(
                f"Invalid {source} argument.",
                "It must be a sequence of trusted extension package names.",
                "Pass a list of package names, such as ['mylab'].",
                extensions,
            )
        )
    names = tuple(extensions)
    bad = [name for name in names if not isinstance(name, str) or not _MODULE_NAME.fullmatch(name)]
    if bad:
        raise SpecError(
            message(
                f"Invalid package name(s) in {source}.",
                "Each entry must be a non-empty dotted Python module name (no leading dots).",
                "Pass valid package names such as ['mylab'] or ['mylab.models'].",
                bad,
            )
        )
    for name in names:
        try:
            importlib.import_module(name)
        except ImportError as error:
            raise MissingDependencyError(
                message(
                    f"The extension package {name} cannot be imported.",
                    f"{source} lists it as a trusted package. Python said: {error}",
                    f"Install it (for example: pip install {name}), or remove it from {source}.",
                    name,
                )
            ) from error
    return names


_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "ARROW_NUM_THREADS",
)


def _init_spawn_worker(threads_per_worker: int, extensions: tuple[str, ...]) -> None:
    """Configure thread limits and trusted extensions in a freshly spawned worker."""
    import pyarrow as pa

    pa.set_cpu_count(threads_per_worker)
    pa.set_io_thread_count(min(threads_per_worker, 2))
    if extensions:
        import_extensions(extensions, source="extensions")
    try:
        import sys

        if "torch" in sys.modules:
            sys.modules["torch"].set_num_threads(threads_per_worker)
    except Exception:
        pass


def _serialize_analysis_for_worker(filled: Analysis) -> tuple[str, Any]:
    """Encode an Analysis for IPC: compact JSON when codec-encodable, else pickle object."""
    try:
        return ("codec", encode(filled))
    except SpecError:
        return ("raw", filled)


def _deserialize_analysis_for_worker(kind: str, payload: object) -> Analysis:
    if kind == "codec":
        assert isinstance(payload, Mapping)
        return decode(payload, Analysis)
    assert isinstance(payload, Analysis)
    return payload


def _analysis_model_and_eval_hashes(filled: Analysis) -> tuple[str, str]:
    """Separate model-fit hash from evaluation-option hash for zero-refit metric repair."""
    assert filled.covariates is not None and filled.estimator is not None
    assert filled.preprocessing is not None
    assert filled.split is not None and filled.tuning is not None
    try:
        est_h = spec_hash(filled.estimator)
    except SpecError:
        est_h = type(filled.estimator).__qualname__
    model_h = _canonical_hash(
        {
            "problem": spec_hash(filled.problem),
            "covariates": spec_hash(filled.covariates),
            "estimator": est_h,
            "preprocessing": [spec_hash(s) for s in filled.preprocessing],
            "split": spec_hash(filled.split),
            "tuning": spec_hash(filled.tuning),
            "max_persons": filled.max_persons,
            "max_outcomes": filled.max_outcomes,
            "seed": filled.seed,
        }
    )
    eval_h = _canonical_hash(
        {
            "horizons": None if filled.horizons is None else list(filled.horizons),
            "subgroups": None if filled.subgroups is None else list(filled.subgroups),
            "confidence_level": filled.confidence_level,
            "bootstrap_samples": filled.bootstrap_samples,
            "ci": filled.ci,
            "detail": filled.detail,
        }
    )
    return model_h, eval_h


def _execute_work_unit(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Level-2/3 work unit from a read-only cached extraction directory.

    Runs inside either the main process or a ``spawn`` worker process. Never receives
    pickled ``PredictionData`` or ``PreparedSplit`` objects; loads ``PredictionData``
    read-only (``_owned_dir=None``) from ``cache_dir``.
    """
    cache_dir = Path(payload["cache_dir"])
    raw_items: list[dict[str, Any]] = payload["items"]
    ledger_root = payload["ledger_root"]
    shard_id: str = payload["shard_id"]
    study_name: str = payload["study_name"]
    study_identity: str = payload["study_identity"]
    database: str = payload["database"]
    min_cell_count: int = int(payload["min_cell_count"])
    models_mode: Literal["compact", "full", "none"] = payload["models_mode"]
    evaluate_labels: tuple[str, ...] | None = payload["evaluate_labels"]
    flush_every: int = int(payload["flush_every"])
    threads: int = int(payload["threads"])

    data = PredictionData.load(cache_dir)
    ledger: StudyLedger | None = None
    if ledger_root is not None:
        ledger = StudyLedger(
            ledger_root,
            shard_id=shard_id,
            study_name=study_name,
            study_identity=study_identity,
            database=database,
            min_cell_count=min_cell_count,
            flush_every=flush_every,
        )

    done_entries: list[tuple[int, str | None]] = []
    failed_entries: list[dict[str, Any]] = []
    part_cache: dict[tuple[str, int], Partition] = {}
    shared_test_set: PreparedTestSet | None = None
    decoded_items: list[tuple[int, str, Analysis, Any, Path | None, Path | None]] = []
    for entry in raw_items:
        filled = _deserialize_analysis_for_worker(entry["kind"], entry["analysis"])
        decoded_items.append(
            (
                int(entry["idx"]),
                str(entry["spec_key"]),
                filled,
                entry["stamp"],
                None if entry["directory"] is None else Path(entry["directory"]),
                None if entry["failure_file"] is None else Path(entry["failure_file"]),
            )
        )

    def _fail_one(
        idx: int,
        spec_key: str,
        filled: Analysis,
        stage_name: str,
        error: BaseException,
        failure_file: Path | None,
    ) -> None:
        name = filled.name or spec_key[:12]
        rec = {
            "idx": idx,
            "analysis": name,
            "database": database,
            "stage": stage_name,
            "error": type(error).__name__,
            "message": str(error),
        }
        failed_entries.append(rec)
        if ledger is not None:
            ledger.record_failure(
                spec_key,
                stage=stage_name,
                error=type(error).__name__,
                message=str(error),
                analysis_name=name,
                database=database,
                kind="development",
            )
        elif failure_file is not None:
            failure_file.parent.mkdir(parents=True, exist_ok=True)
            failure_file.write_text(
                json.dumps(
                    {
                        "analysis_hash": spec_key,
                        "analysis": name,
                        "database": database,
                        "kind": "development",
                        "stage": stage_name,
                        "error": type(error).__name__,
                        "message": str(error),
                    }
                )
                + "\n",
                encoding="utf-8",
            )

    try:
        by_prep: dict[
            tuple[str, str, int, OutcomeType | None],
            list[tuple[int, str, Analysis, Any, Path | None, Path | None]],
        ] = defaultdict(list)
        for item in decoded_items:
            filled = item[2]
            assert (
                filled.split is not None
                and filled.preprocessing is not None
                and filled.estimator is not None
            )
            pkey = (
                spec_hash(filled.split),
                _canonical_hash([spec_hash(s) for s in filled.preprocessing]),
                filled.seed,
                filled.estimator.outcome_type
                if _prep_depends_on_outcome_type(filled.preprocessing)
                else None,
            )
            by_prep[pkey].append(item)

        if len(decoded_items) >= 2:
            first_f = decoded_items[0][2]
            assert first_f.split is not None
            p0_key = (spec_hash(first_f.split), first_f.seed)
            try:
                p0 = make_partition(data, first_f.split, seed=first_f.seed)
                part_cache[p0_key] = p0
                if p0.test.size > 0:
                    shared_test_set = PreparedTestSet.from_data(data, p0.test)
            except Exception:
                shared_test_set = None

        for (split_h, _prep_h, prep_seed, _prep_outcome_type), prep_group in by_prep.items():
            rep_filled = prep_group[0][2]
            assert (
                rep_filled.split is not None
                and rep_filled.preprocessing is not None
                and rep_filled.estimator is not None
            )
            part_key = (split_h, prep_seed)
            try:
                if part_key not in part_cache:
                    part_cache[part_key] = make_partition(data, rep_filled.split, seed=prep_seed)
                part = part_cache[part_key]
            except Exception as error:
                for idx, spec_key, filled, _stamp, _dir, failure_file in prep_group:
                    _fail_one(idx, spec_key, filled, "split", error, failure_file)
                continue

            part_hash = _canonical_hash({"split": split_h, "seed": prep_seed})
            if ledger is not None:
                ledger.save_partition(part_hash, part)

            active_test_set = (
                shared_test_set
                if (
                    shared_test_set is not None
                    and part.test.size == shared_test_set.n_rows
                    and bool((part.test == shared_test_set.row_ids).all())
                )
                else None
            )

            prepared: PreparedSplit | None = None
            diag_by_outcome: dict[str, Diagnostics] = {}
            if len(prep_group) >= 2:
                try:
                    prepared = prepare(
                        data,
                        part,
                        preprocessing=rep_filled.preprocessing,
                        outcome_type=rep_filled.estimator.outcome_type,
                        test_set=active_test_set,
                        seed=prep_seed,
                        threads=threads,
                    )
                except Exception as error:
                    for idx, spec_key, filled, _stamp, _dir, failure_file in prep_group:
                        _fail_one(idx, spec_key, filled, "fit", error, failure_file)
                    continue

            try:
                for idx, spec_key, filled, stamp, directory, failure_file in prep_group:
                    name = filled.name or spec_key[:12]
                    stage = ["split"]
                    try:
                        assert filled.estimator is not None
                        pre_diag: Diagnostics | None = None
                        if prepared is not None:
                            otype = filled.estimator.outcome_type
                            pre_diag = diag_by_outcome.get(otype)
                            if pre_diag is None:
                                stage[0] = "diagnose"
                                pre_diag = diagnose_for_outcome(
                                    data,
                                    part,
                                    preprocessing=filled.preprocessing,
                                    outcome_type=otype,
                                    n_post_preprocessing=(
                                        prepared.n_covariates_after_preprocessing
                                    ),
                                )
                                diag_by_outcome[otype] = pre_diag
                        compute_summary = (ledger is None) or (models_mode == "full")
                        result = _develop_on(
                            filled,
                            data,
                            threads=threads,
                            stage=stage,
                            stacklevel=3,
                            prepared=prepared,
                            test_set=active_test_set,
                            precomputed_diagnostics=pre_diag,
                            partition=part,
                            compute_covariate_summary=compute_summary,
                            evaluate_labels=evaluate_labels,
                        )
                        stage[0] = "save"
                        if ledger is not None:
                            model_h, eval_h = _analysis_model_and_eval_hashes(filled)
                            fp_str = None if stamp is None else _canonical_hash(stamp)
                            meta: dict[str, Any] | None = None
                            assert filled.split is not None
                            if filled.split.fixed_test:
                                meta = {
                                    "ordering": filled.split.training_ordering_seed,
                                    "budget_outcomes": filled.split.max_training_outcomes,
                                    "budget_persons": filled.split.max_training_persons,
                                }
                            ledger.record(
                                spec_key,
                                analysis_name=name,
                                analysis_hash=spec_key,
                                model=result.model,
                                evaluations={str(k): v for k, v in result.evaluation.items()},
                                diagnostics=result.diagnostics,
                                attrition=data.attrition,
                                database=database,
                                kind="development",
                                problem_name=filled.problem.name,
                                estimator=type(filled.estimator).__name__,
                                metadata=meta,
                                save_model=models_mode,
                                fingerprint=fp_str,
                                split_hash=part_hash,
                                study_position=idx,
                                model_hash=model_h,
                                eval_hash=eval_h,
                            )
                            done_entries.append((idx, None))
                        elif directory is not None:
                            directory.parent.mkdir(parents=True, exist_ok=True)
                            save_development(result, directory)
                            (directory / _STAMP_FILE).write_text(
                                json.dumps(stamp, sort_keys=True) + "\n",
                                encoding="utf-8",
                            )
                            if failure_file is not None and failure_file.exists():
                                failure_file.unlink()
                            done_entries.append((idx, str(directory)))
                    except Exception as error:
                        _fail_one(idx, spec_key, filled, stage[0], error, failure_file)
                        continue
            finally:
                if prepared is not None:
                    prepared.close()
    finally:
        if shared_test_set is not None:
            shared_test_set.close()
        if ledger is not None:
            ledger.flush()
        del data

    return {"done": done_entries, "failed": failed_entries}


def _atomic_write_json_file(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.partial-{os.getpid()}-{time.time_ns()}"
    try:
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _run_advanced(
    study: Study,
    cdm: CdmDatabase | None,
    *,
    root: Path | None,
    cohorts: Mapping[int, Cohort] | None,
    extensions: tuple[str, ...],
    threads: int,
    resume: bool,
    effective_workers: int,
    ledger_cfg: LedgerStorage | None,
    exec_cfg: Execution,
) -> StudyResult:
    """Execute a study using LedgerStorage, two-phase HPC modes, sharding, or spawn workers."""
    if study.validations and (
        exec_cfg.shard is not None or exec_cfg.mode in ("extract_only", "cache_only")
    ):
        raise SpecError(
            message(
                "Studies with validations cannot run under sharding, extract_only, or cache_only.",
                "Sharded and two-phase cache_only execution currently schedule development "
                "analyses only; running with validations would skip them.",
                "Run development analyses in a sharded/two-phase study and run validations "
                "separately in a non-sharded full run (or pass validations in a regular run).",
                {
                    "mode": exec_cfg.mode,
                    "shard": exec_cfg.shard,
                    "validations": len(study.validations),
                },
            )
        )
    models = [_model_of(validation) for validation in study.validations]
    for validation, model in zip(study.validations, models, strict=True):
        _check_request_horizons(validation, model)
    identity = _study_identity(
        dataclasses.replace(
            study,
            validations=[
                dataclasses.replace(validation, model=model)
                for validation, model in zip(study.validations, models, strict=True)
            ],
        )
    )
    mapping = _study_mapping(study, models, cohorts) if cdm is not None else {}

    items: list[tuple[int, str, Analysis, str]] = []
    for position, analysis in enumerate(study.analyses, start=1):
        named = analysis
        if named.name is None:
            named = dataclasses.replace(named, name=f"analysis_{position}")
        filled = _filled(named)
        items.append((position - 1, spec_hash(named), filled, _data_key(filled)))

    temp_work: tempfile.TemporaryDirectory[str] | None = None
    work_root = root
    if work_root is None:
        temp_work = tempfile.TemporaryDirectory(prefix="prognos-workers-")
        work_root = Path(temp_work.name)

    try:
        cache_root = work_root / "cache"
        manifest_path = cache_root / "cache_manifest.json"
        extracted_root = cache_root / "extracted"
        existing_manifest: dict[str, Any] = {}
        if manifest_path.is_file():
            try:
                parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    existing_manifest = parsed
            except (OSError, ValueError):
                existing_manifest = {}

        if exec_cfg.mode == "cache_only":
            if not existing_manifest or not isinstance(existing_manifest.get("entries"), dict):
                raise DataError(
                    message(
                        "Cannot run in cache_only mode: no extraction cache manifest found.",
                        f"Expected {manifest_path} produced by an extract_only (or full) run.",
                        "Run first with Execution(mode='extract_only') (or --extract-only) on a "
                        "node with database access.",
                        str(manifest_path),
                    )
                )
            database = (
                cdm.source.name
                if cdm is not None
                else str(existing_manifest.get("database") or "cached")
            )
        else:
            assert cdm is not None
            database = cdm.source.name

        # Prepare Ledger if configured
        base_shard = (
            f"shard_{exec_cfg.shard[0]:04d}_of_{exec_cfg.shard[1]:04d}"
            if exec_cfg.shard is not None
            else "default"
        )
        ledger: StudyLedger | None = None
        if ledger_cfg is not None:
            assert root is not None
            ledger = StudyLedger(
                root,
                shard_id=base_shard,
                study_name=study.name,
                study_identity=identity,
                database=database,
                min_cell_count=study.min_cell_count,
                flush_every=ledger_cfg.flush_every,
            )

        # Group by data_key
        by_data_key: dict[str, list[tuple[int, str, Analysis]]] = defaultdict(list)
        for idx, spec_key, filled, dkey in items:
            by_data_key[dkey].append((idx, spec_key, filled))

        # Phase A: extraction (or cache lookup in cache_only)
        fingerprints: dict[int, object] = {}
        cache_entries: dict[str, dict[str, Any]] = dict(existing_manifest.get("entries", {}))
        extract_errors: dict[str, BaseException] = {}
        for dkey, group in by_data_key.items():
            rep_filled = group[0][2]
            dhash = _canonical_hash(dkey)[:24]
            edir = extracted_root / dhash
            if exec_cfg.mode == "cache_only":
                entry = cache_entries.get(dkey)
                cached_json = (
                    None if entry is None else extracted_root / str(entry["subdir"]) / "data.json"
                )
                if cached_json is None or not cached_json.is_file():
                    extract_errors[dkey] = DataError(
                        message(
                            "Cached extraction is missing for an analysis group in cache_only.",
                            f"No cached dataset found for data key {dhash} under {extracted_root}.",
                            "Run with Execution(mode='extract_only') first for this study.",
                            str(edir),
                        )
                    )
                continue
            assert cdm is not None
            try:
                stamp = _run_stamp(cdm, rep_filled, fingerprints, mapping)
            except Exception as error:
                extract_errors[dkey] = error
                continue
            prev_entry = cache_entries.get(dkey)
            if (
                resume
                and prev_entry is not None
                and prev_entry.get("stamp") == stamp
                and (extracted_root / str(prev_entry["subdir"]) / "data.json").is_file()
            ):
                continue
            try:
                data = _extract_for(rep_filled, cdm, cache=cache_root, cohorts=mapping)
                if edir.exists():
                    shutil.rmtree(edir)
                data.save(edir)
                del data
                cache_entries[dkey] = {"subdir": dhash, "stamp": stamp}
            except Exception as error:
                extract_errors[dkey] = error

        if exec_cfg.mode != "cache_only":
            assert cdm is not None
            _atomic_write_json_file(
                manifest_path,
                {
                    "schema": "prognos.cache_manifest/1.0",
                    "study_name": study.name,
                    "study_identity": identity,
                    "database": database,
                    "source": source_to_dict(cdm.source),
                    "entries": cache_entries,
                },
            )

        if exec_cfg.mode == "extract_only":
            if extract_errors:
                first_err = next(iter(extract_errors.values()))
                raise first_err
            logger.info(
                "Study %s: extracted %d cached dataset(s) into %s (extract_only)",
                study.name,
                len(cache_entries),
                cache_root,
            )
            if ledger is not None:
                return StudyResult._from_ledger(
                    ledger,
                    name=study.name,
                    identity=identity,
                    min_cell_count=study.min_cell_count,
                    keep_in_memory=False,
                )
            return StudyResult._create(
                name=study.name,
                developments=(),
                validations=(),
                failures=(),
                identity=identity,
                min_cell_count=study.min_cell_count,
            )

        # Build ALL work units deterministically BEFORE shard assignment so shard ownership
        # is invariant to which other shards have already completed and written to the ledger!
        dev_slots: dict[int, DevelopmentResult] = {}
        fail_slots: dict[int, _Failure] = {}
        all_units_l2: list[tuple[int, str, list[dict[str, Any]]]] = []
        for dkey, group in by_data_key.items():
            if dkey in extract_errors:
                err = extract_errors[dkey]
                for idx, spec_key, filled in group:
                    name = filled.name or spec_key[:12]
                    fail = _Failure(
                        analysis=name,
                        database=database,
                        stage="extract",
                        error=type(err).__name__,
                        message=str(err),
                    )
                    fail_slots[idx] = fail
                    if ledger is not None:
                        ledger.record_failure(
                            spec_key,
                            stage="extract",
                            error=type(err).__name__,
                            message=str(err),
                            analysis_name=name,
                            database=database,
                        )
                continue

            entry_meta = cache_entries[dkey]
            cdir = extracted_root / str(entry_meta["subdir"])
            stamp = entry_meta.get("stamp")
            fp_str = None if stamp is None else _canonical_hash(stamp)

            by_outer: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for idx, spec_key, filled in group:
                directory = None if ledger is not None else (work_root / "analyses" / spec_key)
                failure_file = (
                    None
                    if ledger is not None or root is None
                    else (root / "failures" / f"{spec_key}.json")
                )
                by_outer[_outer_test_key(filled)].append(
                    {
                        "idx": idx,
                        "spec_key": spec_key,
                        "_filled": filled,
                        "stamp": stamp,
                        "_fp_str": fp_str,
                        "directory": None if directory is None else str(directory),
                        "failure_file": None if failure_file is None else str(failure_file),
                        "_prep_key": (
                            spec_hash(filled.split),
                            _canonical_hash([spec_hash(s) for s in filled.preprocessing]),
                            filled.seed,
                            filled.estimator.outcome_type
                            if _prep_depends_on_outcome_type(filled.preprocessing)
                            else None,
                        )
                        if (
                            filled.split is not None
                            and filled.preprocessing is not None
                            and filled.estimator is not None
                        )
                        else ("", "", filled.seed, None),
                    }
                )
            for outer_items in by_outer.values():
                first_idx = min(it["idx"] for it in outer_items)
                all_units_l2.append((first_idx, str(cdir), outer_items))

        all_units_l2.sort(key=lambda u: u[0])

        # Adaptive granularity over the FULL study (invariant across shards and restarts):
        # keep Level-2 units when there are enough units to feed all shards/workers;
        # otherwise refine to Level-3 or individual analyses.
        target_parallel = max(
            effective_workers,
            1 if exec_cfg.shard is None else exec_cfg.shard[1],
        )
        assigned_units: list[tuple[str, list[dict[str, Any]]]]
        if len(all_units_l2) >= target_parallel or target_parallel == 1:
            assigned_units = [(cdir, uitems) for _, cdir, uitems in all_units_l2]
        else:
            units_l3: list[tuple[int, str, list[dict[str, Any]]]] = []
            for _, cdir, uitems in all_units_l2:
                by_p: dict[tuple[str, str, int, OutcomeType | None], list[dict[str, Any]]] = (
                    defaultdict(list)
                )
                for it in uitems:
                    by_p[it["_prep_key"]].append(it)
                for p_items in by_p.values():
                    units_l3.append((min(it["idx"] for it in p_items), cdir, p_items))
            units_l3.sort(key=lambda u: u[0])
            if len(units_l3) >= target_parallel:
                assigned_units = [(cdir, uitems) for _, cdir, uitems in units_l3]
            else:
                flat_units: list[tuple[int, str, list[dict[str, Any]]]] = []
                for _, cdir, uitems in all_units_l2:
                    for it in uitems:
                        flat_units.append((it["idx"], cdir, [it]))
                flat_units.sort(key=lambda u: u[0])
                assigned_units = [(cdir, uitems) for _, cdir, uitems in flat_units]

        # Deterministic round-robin shard assignment over full study units
        if exec_cfg.shard is not None:
            k_shard, n_shards = exec_cfg.shard
            assigned_units = [
                unit
                for u_idx, unit in enumerate(assigned_units)
                if (u_idx % n_shards) == (k_shard - 1)
            ]

        # Filter already-resumed analyses WITHIN this shard's assigned units
        work_units: list[tuple[str, list[dict[str, Any]]]] = []
        for cdir, uitems in assigned_units:
            pending_items: list[dict[str, Any]] = []
            for it in uitems:
                idx = int(it["idx"])
                spec_key = str(it["spec_key"])
                filled: Analysis = it["_filled"]
                stamp = it["stamp"]
                fp_str = it["_fp_str"]
                dir_str = it["directory"]
                if ledger is not None and resume:
                    assert ledger_cfg is not None
                    if ledger.is_done(
                        spec_key, fingerprint=fp_str, on_changed=ledger_cfg.on_changed
                    ):
                        continue
                if ledger is None and root is not None and resume and dir_str is not None:
                    loaded = _load_finished(Path(dir_str), filled, stamp)
                    if loaded is not None:
                        dev_slots[idx] = loaded
                        continue
                ser_kind, ser_obj = _serialize_analysis_for_worker(filled)
                pending_items.append(
                    {
                        "idx": idx,
                        "spec_key": spec_key,
                        "kind": ser_kind,
                        "analysis": ser_obj,
                        "stamp": stamp,
                        "directory": dir_str,
                        "failure_file": it["failure_file"],
                    }
                )
            if pending_items:
                work_units.append((cdir, pending_items))

        models_mode: Literal["compact", "full", "none"] = (
            "compact" if ledger_cfg is None else ledger_cfg.models
        )
        eval_labels = None if ledger_cfg is None else ledger_cfg.evaluate_labels
        flush_every = 25 if ledger_cfg is None else ledger_cfg.flush_every
        worker_threads = exec_cfg.threads_per_worker if effective_workers > 1 else threads

        payloads: list[dict[str, Any]] = []
        for u_idx, (cdir, uitems) in enumerate(work_units):
            unit_shard = f"{base_shard}_u{u_idx:05d}" if effective_workers > 1 else base_shard
            payloads.append(
                {
                    "cache_dir": cdir,
                    "items": uitems,
                    "ledger_root": None if ledger is None else str(ledger.path),
                    "shard_id": unit_shard,
                    "study_name": study.name,
                    "study_identity": identity,
                    "database": database,
                    "min_cell_count": study.min_cell_count,
                    "models_mode": models_mode,
                    "evaluate_labels": eval_labels,
                    "flush_every": flush_every,
                    "threads": worker_threads,
                }
            )

        if ledger is not None:
            ledger.flush()

        outcomes: list[dict[str, Any]] = []
        if payloads:
            if effective_workers > 1 and len(payloads) > 1:
                saved_env = {k: os.environ.get(k) for k in _THREAD_ENV_VARS}
                try:
                    for k in _THREAD_ENV_VARS:
                        os.environ[k] = str(exec_cfg.threads_per_worker)
                    ctx = multiprocessing.get_context("spawn")
                    n_procs = min(effective_workers, len(payloads))
                    with ctx.Pool(
                        processes=n_procs,
                        initializer=_init_spawn_worker,
                        initargs=(exec_cfg.threads_per_worker, extensions),
                    ) as pool:
                        for res_chunk in pool.imap_unordered(_execute_work_unit, payloads):
                            outcomes.append(res_chunk)
                finally:
                    for k, prev in saved_env.items():
                        if prev is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = prev
            else:
                for p in payloads:
                    outcomes.append(_execute_work_unit(p))

        for chunk in outcomes:
            for fail_rec in chunk["failed"]:
                fail_slots[int(fail_rec["idx"])] = _Failure(
                    analysis=str(fail_rec["analysis"]),
                    database=str(fail_rec["database"]),
                    stage=str(fail_rec["stage"]),
                    error=str(fail_rec["error"]),
                    message=str(fail_rec["message"]),
                )
            if ledger is None:
                for idx, dir_str in chunk["done"]:
                    if dir_str is not None:
                        dev_slots[int(idx)] = DevelopmentResult.load(Path(dir_str))

        if ledger is not None:
            if cdm is not None and exec_cfg.shard is None and study.validations:
                base_pos = len(study.analyses)
                for position, (request, model) in enumerate(
                    zip(study.validations, models, strict=True), 1
                ):
                    val_name = request.name or f"validation_{position}"
                    val_problem = dataclasses.replace(
                        model.problem,
                        target=request.target or model.problem.target,
                        outcome=request.outcome or model.problem.outcome,
                        start_date=request.start_date,
                        end_date=request.end_date,
                    )
                    val_key = _validation_key(_model_identity(model), val_problem, request)
                    val_run_id = f"validation:{val_key[:24]}:{position}"
                    val_reads = Analysis(problem=val_problem, covariates=model.covariates)
                    val_fp: str | None = None
                    try:
                        val_fp = _canonical_hash(_run_stamp(cdm, val_reads, fingerprints, mapping))
                    except Exception:
                        val_fp = None
                    if (
                        resume
                        and val_fp is not None
                        and ledger.is_done(
                            val_run_id,
                            fingerprint=val_fp,
                            on_changed=(
                                ledger_cfg.on_changed if ledger_cfg is not None else "stop"
                            ),
                        )
                    ):
                        continue
                    finished, failed = _run_validation(
                        request,
                        model,
                        cdm,
                        name=val_name,
                        root=None,
                        mapping=mapping,
                        fingerprints=fingerprints,
                        resume=False,
                    )
                    if finished is not None:
                        evals: dict[str, Evaluation] = {"validation": finished.evaluation}
                        if finished.recalibration is not None:
                            evals["recalibrated"] = finished.recalibration.evaluation
                        ledger.record(
                            val_run_id,
                            analysis_name=val_name,
                            analysis_hash=val_key,
                            model=finished.model,
                            evaluations=evals,
                            diagnostics=finished.diagnostics,
                            attrition=finished.attrition,
                            database=database,
                            kind="validation",
                            problem_name=finished.problem.name,
                            estimator=type(finished.model.estimator).__name__,
                            same_source_as_development=finished.same_source_as_development,
                            save_model=ledger_cfg.models if ledger_cfg is not None else "compact",
                            fingerprint=val_fp,
                            study_position=base_pos + position - 1,
                        )
                    if failed is not None:
                        ledger.record_failure(
                            val_run_id,
                            stage=failed.stage,
                            error=failed.error,
                            message=failed.message,
                            analysis_name=val_name,
                            database=database,
                            kind="validation",
                        )
            ledger.flush()
            return StudyResult._from_ledger(
                ledger,
                name=study.name,
                identity=identity,
                min_cell_count=study.min_cell_count,
                keep_in_memory=False,
            )

        developments = [dev_slots[i] for i in sorted(dev_slots)]
        failures = [fail_slots[i] for i in sorted(fail_slots)]
        validations: list[ValidationResult] = []
        if cdm is not None and exec_cfg.shard is None:
            for position, (request, model) in enumerate(
                zip(study.validations, models, strict=True), 1
            ):
                val_name = request.name or f"validation_{position}"
                finished, failed = _run_validation(
                    request,
                    model,
                    cdm,
                    name=val_name,
                    root=root,
                    mapping=mapping,
                    fingerprints=fingerprints,
                    resume=resume,
                )
                if finished is not None:
                    validations.append(finished)
                if failed is not None:
                    failures.append(failed)
        return StudyResult._create(
            name=study.name,
            developments=developments,
            validations=validations,
            failures=failures,
            identity=identity,
            min_cell_count=study.min_cell_count,
        )
    finally:
        if temp_work is not None:
            temp_work.cleanup()


def run(
    study: Study,
    cdm: CdmDatabase | None = None,
    *,
    output: str | os.PathLike[str] | None = None,
    cohorts: Mapping[int, Cohort] | None = None,
    extensions: Sequence[str] = (),
    threads: int = 1,
    resume: bool = True,
    workers: int = 1,
    storage: Literal["directory", "ledger"] | LedgerStorage | None = None,
    execution: Execution | None = None,
) -> StudyResult:
    """Run a study on one database.

    Extraction is shared between analyses with the same target cohort and covariates.
    Finished analyses are skipped on a rerun. An analysis that fails is recorded in
    ``StudyResult.failures`` and the others continue. A study can be run without
    having been saved. To run one analysis, use `develop`.

    With ``output``, each finished analysis is saved under ``output/analyses/<hash>``,
    where the hash is the specification hash of the analysis as the study wrote it
    (``cohorts`` does not change it), and extractions are cached in ``output/cache``.
    ``run.json`` beside each result records which cohort was read from which. A rerun
    loads the analyses whose saved result is there and runs the rest, including those
    that failed before. Both folders hold patient-level data. Without ``output``,
    analyses share an extraction in memory only when their problem, covariates and
    sampling are all the same.

    The validations run after the analyses, in study order. Each validates its model
    on the validation's target and outcome, or the model's, read through ``cohorts``
    like every other cohort of the study, and recalibrates when asked; it is listed
    under its name, or ``validation_<position>``. A validation that fails is recorded
    in ``failures`` with its stage (``"extract"``, ``"predict"``, ``"evaluate"`` or
    ``"save"``). A recalibration that cannot be fitted does not lose its validation:
    the validation is kept without a recalibration (saved, exported and listed), and
    the recalibration is recorded in ``failures`` with the kind ``"validation"`` and
    the stage ``"recalibrate"``. With ``output``, a finished validation is kept
    under ``output/validations/<hash>``, where the hash covers the model's content, the
    cohorts, the horizons and ``recalibrate`` (not the name), with ``run.json`` as for
    analyses, and a rerun loads it.

    Args:
        study: The study.
        cdm: The database to run on. Optional only when
            ``execution=Execution(mode="cache_only")`` reads pre-extracted data from
            ``output/cache``.
        output: Directory for results and the cache. Needed to resume, for
            ``storage="ledger"`` / `LedgerStorage`, and for ``extract_only`` /
            ``cache_only`` modes. Without it, extractions are shared within the run in
            memory, nothing is written to disk, and finished analyses are not recorded.
        cohorts: Local cohorts for the study's cohorts, keyed by the cohort id in the
            study. Use it when this site's cohort ids differ.
        extensions: Names of extension packages this site trusts. Only these are
            imported to load the study's extensions.
        threads: Number of threads to use per analysis when ``workers == 1``.
        resume: Skip analyses whose results are already in ``output``.
        workers: Number of ``spawn`` worker processes for parallel execution (default ``1``).
        storage: ``"directory"`` (default) saves one folder per analysis; ``"ledger"`` or
            a `LedgerStorage` streams results into lock-free Parquet shards under
            ``output/ledger/shards/``.
        execution: Optional `Execution` specifying two-phase HPC modes
            (``"extract_only"``, ``"cache_only"``), sharding (``shard=(k, n)``), worker
            count, and per-worker thread caps.

    Returns:
        The study result.

    Raises:
        MissingDependencyError: If the study needs an extension package that is not
            installed or not listed in ``extensions``.
        SpecError: If arguments conflict, a key of ``cohorts`` names no cohort the study
            reads, two cohorts one analysis or model uses as covariates are read from one
            cohort here, or a validation asks a binary model for other horizons.

    Example:
        >>> import prognos as pg
        >>> study = pg.Study.load("my_study")  # doctest: +SKIP
        >>> results = pg.run(study, cdm, output="results")  # doctest: +SKIP
        >>> results.export("results/site_a.zip")  # doctest: +SKIP
    """
    expect(study, Study, function="run", argument="study")
    expect_count(threads, function="run", argument="threads")
    expect_count(workers, function="run", argument="workers")

    if storage is None or storage == "directory":
        ledger_cfg: LedgerStorage | None = None
    elif storage == "ledger":
        ledger_cfg = LedgerStorage()
    elif isinstance(storage, LedgerStorage):
        ledger_cfg = storage
    else:
        raise SpecError(
            message(
                f"Invalid storage argument {storage!r}.",
                "storage must be None, 'directory', 'ledger', or a LedgerStorage instance.",
                "Pass storage='ledger' or storage=pg.types.LedgerStorage(...).",
                storage,
            )
        )

    exec_cfg = Execution() if execution is None else execution
    expect(exec_cfg, Execution, function="run", argument="execution")
    if workers > 1 and exec_cfg.workers > 1 and workers != exec_cfg.workers:
        raise SpecError(
            message(
                f"Conflicting worker counts: workers={workers} and "
                f"execution.workers={exec_cfg.workers}.",
                "Specify the worker count in only one place, or pass the same value to both.",
                "Pass workers=... or execution=Execution(workers=...).",
                {"workers": workers, "execution.workers": exec_cfg.workers},
            )
        )
    effective_workers = max(workers, exec_cfg.workers)

    root = None if output is None else Path(output)
    if ledger_cfg is not None and root is None:
        raise SpecError(
            message(
                "Ledger storage requires an output directory.",
                "The Parquet ledger writes shards under output/ledger/shards/.",
                "Pass output='results_dir' alongside storage='ledger' or LedgerStorage(...).",
                output,
            )
        )
    if exec_cfg.mode in ("extract_only", "cache_only") and root is None:
        raise SpecError(
            message(
                f"Execution mode {exec_cfg.mode!r} requires an output directory.",
                "Two-phase execution writes and reads cached extractions in output/cache/.",
                "Pass output='results_dir'.",
                output,
            )
        )
    if exec_cfg.mode == "cache_only":
        if cdm is not None:
            expect(cdm, CdmDatabase, function="run", argument="cdm")
            cdm._require_open()
    else:
        if cdm is None:
            raise SpecError(
                message(
                    "run requires a CdmDatabase unless execution=Execution(mode='cache_only').",
                    "Extracting cohorts and covariates requires an open database connection.",
                    "Pass cdm=..., or pass execution=Execution(mode='cache_only') with a "
                    "pre-populated output/cache directory.",
                    None,
                )
            )
        expect(cdm, CdmDatabase, function="run", argument="cdm")
        cdm._require_open()

    loaded_ext = import_extensions(extensions, source="extensions")
    if root is not None and root.exists() and not root.is_dir():
        raise SpecError(
            message(
                "output must be a folder.",
                "Results and the extraction cache are stored as files inside it.",
                "Pass the path of a folder; it is created if it does not exist.",
                str(root),
            )
        )
    if root is not None:
        for part in ("analyses", "validations", "failures", "cache", "ledger"):
            if (root / part).exists() and not (root / part).is_dir():
                raise SpecError(
                    message(
                        f"output/{part} must be a folder.",
                        "run keeps finished analyses, recorded failures and cached "
                        "extractions in folders of these names inside output.",
                        "Remove the file, or pass another output folder.",
                        str(root / part),
                    )
                )

    use_advanced = (
        ledger_cfg is not None
        or exec_cfg.mode != "full"
        or exec_cfg.shard is not None
        or effective_workers > 1
    )
    from contextlib import nullcontext

    if use_advanced:
        scope = nullcontext() if cdm is None else cdm._scoped_table_counts_cache()
        with scope:
            return _run_advanced(
                study,
                cdm,
                root=root,
                cohorts=cohorts,
                extensions=loaded_ext,
                threads=threads,
                resume=resume,
                effective_workers=effective_workers,
                ledger_cfg=ledger_cfg,
                exec_cfg=exec_cfg,
            )

    assert cdm is not None
    # The models to validate are read first, so that a model that cannot be read stops
    # the run before any work; the study's identity needs them anyway.
    models = [_model_of(validation) for validation in study.validations]
    for validation, model in zip(study.validations, models, strict=True):
        _check_request_horizons(validation, model)
    identity = _study_identity(
        dataclasses.replace(
            study,
            validations=[
                dataclasses.replace(validation, model=model)
                for validation, model in zip(study.validations, models, strict=True)
            ],
        )
    )
    mapping = _study_mapping(study, models, cohorts)
    database = cdm.source.name
    fingerprints: dict[int, object] = {}
    items: list[tuple[int, str, Analysis, str]] = []
    for position, analysis in enumerate(study.analyses, start=1):
        # The analysis keeps the study's cohort ids; `mapping` only says where to read
        # each cohort here, so the same analysis has the same hash at every site.
        named = analysis
        if named.name is None:
            named = dataclasses.replace(named, name=f"analysis_{position}")
        filled = _filled(named)
        items.append((position - 1, spec_hash(named), filled, _data_key(filled)))

    cache = None if root is None else root / "cache"
    dev_slots: dict[int, DevelopmentResult] = {}
    fail_slots: dict[int, _Failure] = {}
    total_items = len(items) + len(study.validations)
    completed_idx = 0
    if total_items:
        logger.info(
            "Running study %s on %s (%d %s)",
            study.name,
            database,
            total_items,
            "item" if total_items == 1 else "items",
        )

    def _record_failure(
        idx: int,
        spec_key: str,
        name: str,
        stage_name: str,
        error: BaseException,
        failure_file: Path | None,
    ) -> None:
        logger.warning("Analysis %s failed in %s: %s", name, stage_name, type(error).__name__)
        failure = _Failure(
            analysis=name,
            database=database,
            stage=stage_name,
            error=type(error).__name__,
            message=str(error),
        )
        fail_slots[idx] = failure
        if failure_file is not None:
            failure_file.parent.mkdir(parents=True, exist_ok=True)
            failure_file.write_text(
                json.dumps({"analysis_hash": spec_key, **dataclasses.asdict(failure)}) + "\n",
                encoding="utf-8",
            )

    # Hierarchical Level 1 -> 4 planner:
    # 1. Resume already-finished analyses before extracting or preparing anything.
    # 2. Group pending work by Level 1 data_key (one extraction per group).
    # 3. Within data_key, group by Level 2 outer test split (shared PreparedTestSet).
    # 4. Within Level 2, group by Level 3 (split, preprocessing, seed) (shared PreparedSplit
    #    and single diagnostics call across comparators).
    _PendingItem = tuple[int, str, Analysis, object, Path | None, Path | None]
    with (
        cdm._scoped_table_counts_cache(),
        progress_scope(f"Study {study.name} [0/{max(total_items, 1)}]") as study_prog,
    ):
        pending_by_data: dict[str, list[_PendingItem]] = defaultdict(list)
        for idx, spec_key, filled, data_key in items:
            name = filled.name or spec_key[:12]
            directory = None if root is None else root / "analyses" / spec_key
            failure_file = None if root is None else root / "failures" / f"{spec_key}.json"
            try:
                stamp = (
                    None if directory is None else _run_stamp(cdm, filled, fingerprints, mapping)
                )
            except Exception as error:
                completed_idx += 1
                study_prog.update(f"Study {study.name} [{completed_idx}/{total_items}]: {name}")
                _record_failure(idx, spec_key, name, "extract", error, failure_file)
                continue
            if directory is not None and resume:
                loaded = _load_finished(directory, filled, stamp)
                if loaded is not None:
                    completed_idx += 1
                    study_prog.update(f"Study {study.name} [{completed_idx}/{total_items}]: {name}")
                    logger.info("Analysis %s is finished in %s; skipped", name, directory)
                    dev_slots[idx] = loaded
                    continue
            pending_by_data[data_key].append(
                (idx, spec_key, filled, stamp, directory, failure_file)
            )

        for data_group in pending_by_data.values():
            first_filled = data_group[0][2]
            try:
                data = _extract_for(first_filled, cdm, cache=cache, cohorts=mapping)
            except Exception as error:
                for idx, spec_key, filled, _stamp, _directory, failure_file in data_group:
                    completed_idx += 1
                    name = filled.name or spec_key[:12]
                    study_prog.update(f"Study {study.name} [{completed_idx}/{total_items}]: {name}")
                    _record_failure(idx, spec_key, name, "extract", error, failure_file)
                continue

            # Level 2: group by outer test split key so multiple preprocessing pipelines or
            # learning-curve budgets sharing one held-out test set share one PreparedTestSet.
            by_outer: dict[str, list[_PendingItem]] = defaultdict(list)
            for entry in data_group:
                by_outer[_outer_test_key(entry[2])].append(entry)

            for outer_group in by_outer.values():
                # Build unique partitions within this outer group
                part_cache: dict[tuple[str, int], Partition] = {}
                shared_test_set: PreparedTestSet | None = None
                try:
                    by_prep: dict[tuple[str, str, int, OutcomeType | None], list[_PendingItem]] = (
                        defaultdict(list)
                    )
                    for entry in outer_group:
                        filled = entry[2]
                        assert (
                            filled.split is not None
                            and filled.preprocessing is not None
                            and filled.estimator is not None
                        )
                        pkey = (
                            spec_hash(filled.split),
                            _canonical_hash([spec_hash(s) for s in filled.preprocessing]),
                            filled.seed,
                            filled.estimator.outcome_type
                            if _prep_depends_on_outcome_type(filled.preprocessing)
                            else None,
                        )
                        by_prep[pkey].append(entry)

                    # Materialize shared PreparedTestSet once when >= 2 analyses share this test set
                    if len(outer_group) >= 2:
                        first_outer = outer_group[0][2]
                        assert first_outer.split is not None
                        p0_key = (spec_hash(first_outer.split), first_outer.seed)
                        try:
                            p0 = make_partition(data, first_outer.split, seed=first_outer.seed)
                            part_cache[p0_key] = p0
                            if p0.test.size > 0:
                                shared_test_set = PreparedTestSet.from_data(data, p0.test)
                        except Exception:
                            shared_test_set = None

                    for (
                        split_h,
                        _prep_h,
                        prep_seed,
                        _prep_outcome_type,
                    ), prep_group in by_prep.items():
                        rep_filled = prep_group[0][2]
                        assert (
                            rep_filled.split is not None
                            and rep_filled.preprocessing is not None
                            and rep_filled.estimator is not None
                        )
                        part_key = (split_h, prep_seed)
                        try:
                            if part_key not in part_cache:
                                part_cache[part_key] = make_partition(
                                    data, rep_filled.split, seed=prep_seed
                                )
                            part = part_cache[part_key]
                        except Exception as error:
                            for idx, spec_key, filled, _stamp, _dir, failure_file in prep_group:
                                completed_idx += 1
                                name = filled.name or spec_key[:12]
                                study_prog.update(
                                    f"Study {study.name} [{completed_idx}/{total_items}]: {name}"
                                )
                                _record_failure(idx, spec_key, name, "split", error, failure_file)
                            continue

                        # Verify shared_test_set rows match this partition's test rows
                        active_test_set = (
                            shared_test_set
                            if (
                                shared_test_set is not None
                                and part.test.size == shared_test_set.n_rows
                                and bool((part.test == shared_test_set.row_ids).all())
                            )
                            else None
                        )

                        # Level 3: share PreparedSplit across >= 2 estimators with identical
                        # (data, split, preprocessing, seed).
                        prepared: PreparedSplit | None = None
                        diag_by_outcome: dict[str, Diagnostics] = {}
                        if len(prep_group) >= 2:
                            try:
                                prepared = prepare(
                                    data,
                                    part,
                                    preprocessing=rep_filled.preprocessing,
                                    outcome_type=rep_filled.estimator.outcome_type,
                                    test_set=active_test_set,
                                    seed=prep_seed,
                                    threads=threads,
                                )
                            except Exception as error:
                                for idx, spec_key, filled, _stamp, _dir, failure_file in prep_group:
                                    completed_idx += 1
                                    name = filled.name or spec_key[:12]
                                    label = f"{study.name} [{completed_idx}/{total_items}]: {name}"
                                    study_prog.update(f"Study {label}")
                                    _record_failure(idx, spec_key, name, "fit", error, failure_file)
                                continue

                        try:
                            for idx, spec_key, filled, stamp, directory, failure_file in prep_group:
                                completed_idx += 1
                                name = filled.name or spec_key[:12]
                                study_prog.update(
                                    f"Study {study.name} [{completed_idx}/{total_items}]: {name}"
                                )
                                stage = ["split"]
                                started = time.perf_counter()
                                try:
                                    assert filled.estimator is not None
                                    pre_diag: Diagnostics | None = None
                                    if prepared is not None:
                                        otype = filled.estimator.outcome_type
                                        pre_diag = diag_by_outcome.get(otype)
                                        if pre_diag is None:
                                            stage[0] = "diagnose"
                                            pre_diag = diagnose_for_outcome(
                                                data,
                                                part,
                                                preprocessing=filled.preprocessing,
                                                outcome_type=otype,
                                                n_post_preprocessing=(
                                                    prepared.n_covariates_after_preprocessing
                                                ),
                                            )
                                            diag_by_outcome[otype] = pre_diag
                                    result = _develop_on(
                                        filled,
                                        data,
                                        threads=threads,
                                        stage=stage,
                                        stacklevel=3,
                                        prepared=prepared,
                                        test_set=active_test_set,
                                        precomputed_diagnostics=pre_diag,
                                        partition=part,
                                    )
                                    if directory is not None:
                                        stage[0] = "save"
                                        directory.parent.mkdir(parents=True, exist_ok=True)
                                        save_development(result, directory)
                                        (directory / _STAMP_FILE).write_text(
                                            json.dumps(stamp, sort_keys=True) + "\n",
                                            encoding="utf-8",
                                        )
                                except Exception as error:
                                    _record_failure(
                                        idx, spec_key, name, stage[0], error, failure_file
                                    )
                                    continue
                                logger.info(
                                    "Analysis %s finished in %.1fs",
                                    name,
                                    time.perf_counter() - started,
                                )
                                if failure_file is not None and failure_file.exists():
                                    failure_file.unlink()
                                dev_slots[idx] = result
                        finally:
                            if prepared is not None:
                                prepared.close()
                finally:
                    if shared_test_set is not None:
                        shared_test_set.close()
            del data

        developments = [dev_slots[i] for i in sorted(dev_slots)]
        failures: list[_Failure] = [fail_slots[i] for i in sorted(fail_slots)]
        validations: list[ValidationResult] = []
        for position, (request, model) in enumerate(zip(study.validations, models, strict=True), 1):
            completed_idx += 1
            val_name = request.name or f"validation_{position}"
            study_prog.update(f"Study {study.name} [{completed_idx}/{total_items}]: {val_name}")
            done = _run_validation(
                request,
                model,
                cdm,
                name=val_name,
                root=root,
                mapping=mapping,
                fingerprints=fingerprints,
                resume=resume,
            )
            finished, failed = done
            if finished is not None:
                validations.append(finished)
            if failed is not None:
                failures.append(failed)
    return StudyResult._create(
        name=study.name,
        developments=developments,
        validations=validations,
        failures=failures,
        identity=identity,
        min_cell_count=study.min_cell_count,
    )


def _study_mapping(
    study: Study, models: Sequence[Model], cohorts: Mapping[int, Cohort] | None
) -> dict[int, Cohort]:
    """Check the site's cohort mapping against the cohorts the study reads, and copy it.

    The study reads each analysis's target, outcome and covariate cohorts, and each
    validation's target and outcome (its own or its model's) and its model's covariate
    cohorts. See `prognos._data.checked_cohort_mapping` for what is refused.
    """
    known: list[Cohort] = []
    groups: list[list[Cohort]] = []
    for analysis in study.analyses:
        filled = _filled(analysis)
        groups.append(covariate_cohorts(filled.covariates))
        known += [filled.problem.target, filled.problem.outcome, *groups[-1]]
    for validation, model in zip(study.validations, models, strict=True):
        groups.append(covariate_cohorts(model.covariates))
        known += [
            validation.target or model.problem.target,
            validation.outcome or model.problem.outcome,
            *groups[-1],
        ]
    return checked_cohort_mapping(cohorts, known=known, covariate_groups=groups, what="the study")


def _validation_key(model_identity: str, problem: Problem, request: ModelValidation) -> str:
    """Return the name of the folder of a finished validation: a hash of what it asks.

    It covers the model's content, the target and outcome (as the study names them, so
    the site's mapping does not change it), the horizons, optional calendar bounds and
    evaluation overrides, and whether to recalibrate; not the validation's name.
    """
    payload: dict[str, Any] = {
        "model": model_identity,
        "target": spec_hash(problem.target),
        "outcome": spec_hash(problem.outcome),
        "horizons": None if request.horizons is None else list(request.horizons),
        "recalibrate": _recalibrate_identity(request),
    }
    if request.start_date is not None:
        payload["start_date"] = str(request.start_date)
    if request.end_date is not None:
        payload["end_date"] = str(request.end_date)
    if request.extra_metrics is not None:
        payload["extra_metrics"] = [spec_hash(m) for m in request.extra_metrics]
    if request.subgroups is not None:
        payload["subgroups"] = list(request.subgroups)
    if request.confidence_level is not None:
        payload["confidence_level"] = request.confidence_level
    if request.bootstrap_samples is not None:
        payload["bootstrap_samples"] = request.bootstrap_samples
    if request.seed is not None:
        payload["seed"] = request.seed
    return _canonical_hash(payload)


def _run_validation(
    request: ModelValidation,
    model: Model,
    cdm: CdmDatabase,
    *,
    name: str,
    root: Path | None,
    mapping: Mapping[int, Cohort],
    fingerprints: dict[int, object],
    resume: bool,
) -> tuple[ValidationResult | None, _Failure | None]:
    """Run one validation of a study, or load it when it is finished; see `run`.

    The target and outcome are the validation's own or the model's, in the study's
    cohort ids, read here through ``mapping`` like the model's covariate cohorts. A
    failure is returned, with the stage it happened in, rather than raised.

    Returns:
        The validation and the failure, either of which may be missing. Both are there
        when the validation finished and its recalibration could not be fitted: the
        validation is saved without one and the failure (stage ``"recalibrate"``) is
        recorded beside it, so a rerun loads the validation and runs only the
        recalibration again.
    """
    from prognos._results import save_validation
    from prognos._validation import recalibrate, validate

    problem = dataclasses.replace(
        model.problem,
        target=request.target or model.problem.target,
        outcome=request.outcome or model.problem.outcome,
        start_date=request.start_date,
        end_date=request.end_date,
    )
    key = _validation_key(_model_identity(model), problem, request)
    directory = None if root is None else root / "validations" / key
    failure_file = None if root is None else root / "failures" / f"{key}.json"
    cache = None if root is None else root / "cache"
    database = cdm.source.name
    stage = ["extract"]
    started = time.perf_counter()
    not_recalibrated: _Failure | None = None
    loaded: ValidationResult | None = None
    try:
        stamp = None
        if directory is not None:
            # The stamp reads the same cohorts as the extraction: target, outcome and the
            # model's covariate cohorts, each where the site keeps it.
            reads = Analysis(problem=problem, covariates=model.covariates)
            stamp = _run_stamp(cdm, reads, fingerprints, mapping)
            if resume:
                loaded = _load_finished_validation(directory, stamp, name)
                if loaded is not None and _recalibration_failure(failure_file) is None:
                    logger.info("Validation %s is finished in %s; skipped", name, directory)
                    return loaded, None
        if loaded is not None:
            # Finished, but its recalibration failed: only the recalibration runs again.
            logger.info("Validation %s is finished; its recalibration is run again", name)
            result = loaded
        else:
            import prognos._analysis as _pkg

            data = _pkg.extract_with_cohorts(
                problem,
                cdm,
                model.covariates,
                cohorts=mapping,
                max_persons=None,
                seed=0,
                cache=cache,
            )
            stage[0] = "evaluate"
            try:
                validate_kwargs: dict[str, Any] = {"horizons": request.horizons}
                if request.extra_metrics is not None:
                    validate_kwargs["extra_metrics"] = request.extra_metrics
                if request.subgroups is not None:
                    validate_kwargs["subgroups"] = request.subgroups
                if request.confidence_level is not None:
                    validate_kwargs["confidence_level"] = request.confidence_level
                if request.bootstrap_samples is not None:
                    validate_kwargs["bootstrap_samples"] = request.bootstrap_samples
                if request.seed is not None:
                    validate_kwargs["seed"] = request.seed
                result = validate(model, data, **validate_kwargs)
            except Exception as error:
                stage[0] = _validation_stage(error)
                raise
            result = _named(result, name)
        method = _recalibration_method(request)
        if method is not None:
            try:
                result = result._with_recalibration(recalibrate(result, method=method))
            except Exception as error:
                # The validation finished; only its recalibration is lost.
                logger.warning("Recalibration of %s failed: %s", name, type(error).__name__)
                not_recalibrated = _Failure(
                    analysis=name,
                    database=database,
                    stage="recalibrate",
                    error=type(error).__name__,
                    message=str(error),
                    kind="validation",
                )
        if directory is not None:
            stage[0] = "save"
            directory.parent.mkdir(parents=True, exist_ok=True)
            save_validation(result, directory)
            (directory / _STAMP_FILE).write_text(
                json.dumps(stamp, sort_keys=True) + "\n", encoding="utf-8"
            )
    except Exception as error:
        logger.warning("Validation %s failed in %s: %s", name, stage[0], type(error).__name__)
        failure = _Failure(
            analysis=name,
            database=database,
            stage=stage[0],
            error=type(error).__name__,
            message=str(error),
            kind="validation",
        )
        _write_failure(failure_file, key, failure)
        return None, failure
    logger.info("Validation %s finished in %.1fs", name, time.perf_counter() - started)
    if not_recalibrated is not None:
        _write_failure(failure_file, key, not_recalibrated)
    elif failure_file is not None and failure_file.exists():
        failure_file.unlink()
    return result, not_recalibrated


def _write_failure(failure_file: Path | None, key: str, failure: _Failure) -> None:
    """Record a failed validation, or a failed recalibration, under ``output/failures``."""
    if failure_file is None:
        return
    failure_file.parent.mkdir(parents=True, exist_ok=True)
    record = {"validation_hash": key, **dataclasses.asdict(failure)}
    failure_file.write_text(json.dumps(record) + "\n", encoding="utf-8")


def _recalibration_failure(failure_file: Path | None) -> str | None:
    """Return the error class of a finished validation's failed recalibration, if any.

    It is written beside the finished validation when its recalibration could not be
    fitted; a recorded failure of another stage belongs to an earlier, failed run.
    """
    if failure_file is None or not failure_file.exists():
        return None
    try:
        record = json.loads(failure_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("stage") != "recalibrate":
        return None
    return str(record.get("error", ""))


def _validation_stage(error: BaseException) -> str:
    """Return where ``validate`` failed: ``"predict"``, or ``"evaluate"`` after it.

    ``validate`` predicts, evaluates, diagnoses and compares covariates in one call; the
    traceback says whether ``predict`` was running.
    """
    from prognos import _model

    code = _model.predict.__code__
    traceback = error.__traceback__
    while traceback is not None:
        if traceback.tb_frame.f_code is code:
            return "predict"
        traceback = traceback.tb_next
    return "evaluate"


def _named(result: ValidationResult, name: str) -> ValidationResult:
    """Return a validation listed under ``name``, its recalibration pointing at it."""
    from prognos._validation import Recalibration

    renamed = ValidationResult._create(
        model=result.model,
        problem=result.problem,
        evaluation=result.evaluation,
        coverage=result.coverage,
        diagnostics=result.diagnostics,
        attrition=result.attrition,
        source=result._source,
        same_source_as_development=result.same_source_as_development,
        predictions=result._predictions,
        data=result._data,
        recalibration=None,
        name=name,
        provenance=result.provenance,
        exported_minimum=result._exported_minimum,
        recalibration_withheld=result._recalibration_withheld,
    )
    old = result.recalibration
    if old is None:
        return renamed
    return renamed._with_recalibration(
        Recalibration._create(
            validation=renamed,
            model=old.model,
            evaluation=old.evaluation,
            method=old.method,
            parameters=old.parameters,
            provenance=old.provenance,
        )
    )


def _load_finished_validation(directory: Path, stamp: object, name: str) -> ValidationResult | None:
    """Return the saved result of a finished validation, or ``None`` if it must run.

    It is reused only when ``run.json`` beside it agrees with ``stamp``: the same
    database, the same cohorts read from the same cohorts here, with the same rows. The
    folder's hash leaves out the name, so the result is returned under ``name``.
    """
    from prognos._results import load_validation
    from prognos._validation import assembled

    try:
        saved = json.loads((directory / _STAMP_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if saved != stamp:
        logger.info(
            "The saved validation in %s was made from another database or other cohort rows; "
            "it is run again",
            directory,
        )
        return None
    try:
        loaded = assembled(load_validation(directory))
    except DataError as error:
        logger.warning(
            "The saved validation in %s cannot be read and is run again: %s", directory, error
        )
        return None
    return loaded if loaded._name == name else _named(loaded, name)


def _outer_test_key(filled: Analysis) -> str:
    """Return a key identifying the outer held-out test set for Level 2 sharing."""
    assert filled.split is not None
    sp = filled.split
    return json.dumps(
        {
            "method": sp.method,
            "test_fraction": None if sp.split_date is not None else sp.test_fraction,
            "split_date": None if sp.split_date is None else str(sp.split_date),
            "stratify": sp.stratify,
            "gap_days": sp.gap_days,
            "fixed_test": bool(getattr(sp, "fixed_test", False)),
            "max_training_outcomes": (
                None if getattr(sp, "fixed_test", False) else sp.max_training_outcomes
            ),
            "max_training_persons": (
                None
                if getattr(sp, "fixed_test", False)
                else getattr(sp, "max_training_persons", None)
            ),
            "outer_folds": getattr(sp, "outer_folds", None),
            "outer_fold": getattr(sp, "outer_fold", None),
            "seed": filled.seed,
        },
        sort_keys=True,
    )


def _data_key(filled: Analysis) -> str:
    """Return what decides an analysis's extracted data: problem, covariates, sampling."""
    assert filled.covariates is not None
    return json.dumps(
        {
            "problem": spec_hash(filled.problem),
            "covariates": spec_hash(filled.covariates),
            "max_persons": filled.max_persons,
            "max_outcomes": filled.max_outcomes,
            "seed": filled.seed
            if (filled.max_persons is not None or filled.max_outcomes is not None)
            else None,
        },
        sort_keys=True,
    )


def _extract_for(
    filled: Analysis,
    cdm: CdmDatabase,
    *,
    cache: Path | None,
    cohorts: Mapping[int, Cohort] | None = None,
) -> PredictionData:
    """Extract the data of one filled-in analysis, warning as `develop` does.

    ``cohorts`` says where the study's cohorts are in this database (see ``run``).
    """
    import prognos._analysis as _pkg

    data = _pkg.extract_with_cohorts(
        filled.problem,
        cdm,
        filled.covariates,
        cohorts=cohorts,
        max_persons=filled.max_persons,
        max_outcomes=filled.max_outcomes,
        seed=filled.seed,
        cache=cache,
    )
    _warn_about_follow_up(data, filled, stacklevel=4)
    return data


_STAMP_FILE = "run.json"
"""Beside a result saved by ``run``: which database and cohort contents it was made from."""


def _run_stamp(
    cdm: CdmDatabase,
    filled: Analysis,
    fingerprints: dict[int, object],
    mapping: Mapping[int, Cohort] | None = None,
) -> object:
    """Return what a saved result must agree on with the database to be reused.

    The folder of a finished analysis is named by the hash of the analysis, which says
    nothing about the data. The stamp adds the database's identity, which cohort of the
    study was read from which cohort here (``mapping``), and a summary of the rows of
    every cohort the analysis reads, so that a result made on another database, from
    other cohorts, or before a cohort was generated again, is not taken for a finished
    one.
    """
    adapter = cdm._adapter
    d = adapter.dialect
    table = d.qualify(cdm.cohort_schema, cdm.cohort_table)
    cohorts = [filled.problem.target, filled.problem.outcome]
    if filled.covariates is not None:
        for analysis in filled.covariates.analyses:
            if isinstance(analysis, CohortPresence):
                cohorts.extend(analysis.cohorts)
    local = dict(mapping or {})
    read: dict[int, int | None] = {}
    existing_ids: set[int] = set()
    generated: dict[str, object] = {}
    for c in cohorts:
        here = local.get(c.id, c) if c.id is not None else c
        if here.definition is not None:
            read_id = int(here.id) if here.id is not None else definition_cohort_id(here.definition)
            if c.id is not None:
                read[int(c.id)] = read_id
            generated[str(read_id)] = {
                "definition_sha256": definition_sha256(here.definition),
                "work_schema": cdm.work_schema,
            }
        else:
            if c.id is not None:
                read[int(c.id)] = here.id
            if here.id is not None:
                existing_ids.add(int(here.id))
    summary: dict[str, object] = {}
    for cohort_id in sorted(existing_ids):
        if cohort_id not in fingerprints:
            rows = adapter.fetch_arrow(cohort_fingerprint_sql(d, table, cohort_id)).to_pylist()
            fingerprints[cohort_id] = rows[0] if rows else None
        summary[str(cohort_id)] = fingerprints[cohort_id]
    stamp: dict[str, object] = {
        "source": source_to_dict(cdm.source),
        "cdm_schema": cdm.cdm_schema,
        "cohort_table": f"{cdm.cohort_schema}.{cdm.cohort_table}",
        "cohorts": summary,
        "cohorts_read": {str(key): value for key, value in sorted(read.items())},
    }
    if generated:
        stamp["generated_cohorts"] = generated
    # Through JSON, so that it compares equal to the stamp read back from the file.
    return json.loads(json.dumps(stamp, sort_keys=True, default=str))


def _load_finished(directory: Path, filled: Analysis, stamp: object) -> DevelopmentResult | None:
    """Return the saved result of a finished analysis, or ``None`` if it must run.

    The folder is named by the specification hash, which leaves out every ``name`` and
    ``description``, so a saved result may have been made under other names: of the
    analysis, its problem, its cohorts or its covariate analyses. The result returned
    carries the names of ``filled``, the analysis as it is run now, on the analysis, the
    model and the data.
    """
    if not (directory / RESULT_FILE).is_file():
        return None
    try:
        saved = json.loads((directory / _STAMP_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = None
    if saved != stamp:
        logger.info(
            "The saved result in %s was made from another database or other cohort rows; "
            "the analysis is run again",
            directory,
        )
        return None
    try:
        loaded = DevelopmentResult.load(directory)
    except DataError as error:
        logger.warning(
            "The saved result in %s cannot be read and is run again: %s", directory, error
        )
        return None
    if loaded.analysis == filled or (
        loaded.analysis.problem == filled.problem
        and loaded.analysis.covariates == filled.covariates
        and loaded.analysis.name == filled.name
        and spec_hash(loaded.analysis) == spec_hash(filled)
    ):
        return loaded
    # Names are not part of the hash: a renamed analysis keeps its result, under the
    # names it has now.
    assert filled.covariates is not None
    model = loaded.model
    renamed_model = Model._create(
        problem=filled.problem,
        covariates=filled.covariates,
        estimator=model.estimator,
        preprocessing=model.preprocessing,
        fitted_steps=model._fitted_steps,
        fitted_estimator=model.fitted_estimator,
        input_reference=model._input_reference,
        horizons=model.horizons,
        tuning=model.tuning,
        cv_predictions=model.cv_predictions,
        development=model.development,
        provenance=model.provenance,
        adjustment=model._adjustment,
    )
    data = loaded._data
    if data is not None:
        data = PredictionData._create(
            problem=filled.problem,
            covariates=filled.covariates,
            population=data.population,
            attrition=data.attrition,
            covariate_data=data._covariate_data,
            source=data.source,
            provenance=data.provenance,
        )
    return DevelopmentResult._create(
        analysis=filled,
        model=renamed_model,
        evaluation=loaded.evaluation,
        diagnostics=loaded.diagnostics,
        data=data,
        partition=loaded._partition,
        predictions=loaded._predictions,
        provenance=loaded.provenance,
        exported_minimum=loaded._exported_minimum,
    )


def check(
    study: Study,
    cdm: CdmDatabase,
    *,
    cohorts: Mapping[int, Cohort] | None = None,
    extensions: Sequence[str] = (),
) -> Diagnostics:
    """Check a study against a database without extracting anything.

    Checks that the cohorts exist and are not empty, that the CDM tables and
    vocabulary the covariates need are present, and that every specification is valid.
    The command line runs the same checks.

    The checks are ``specification.<analysis>`` for each analysis and validation (its
    types are known here, its windows fit its time-at-risk, this version of prognos can
    fit its estimator — failing without fitting anything if an estimator does not
    implement ``fit()`` — and a validation's horizons match the model's outcome type,
    time-at-risk and baseline hazard), ``cohort.<id>`` for each
    cohort the study reads, read through ``cohorts`` as `run` reads it (an empty
    target or outcome fails; an empty cohort used only as a covariate warns), and
    ``cdm.<table>`` or ``vocabulary.<table>`` for each table the covariates read. It
    counts the entries of each cohort and asks each table for no rows; nothing is
    extracted. A cohort size from 1 to 4 is not shown. ``cohorts.mapping`` fails when
    ``cohorts`` cannot be used, for the reasons `run` refuses it.
    ``cdm.cdm_source_name`` warns when the database records no CDM source name, which
    makes ``ValidationResult.same_source_as_development`` uncertain.

    Args:
        study: The study.
        cdm: The database.
        cohorts: Local cohorts for the study's cohorts, as in `run`.
        extensions: Names of trusted extension packages to import before checking
            models or specifications, as in `run`.

    Returns:
        One check per finding.

    Example:
        >>> import prognos as pg
        >>> print(pg.check(pg.Study.load("my_study"), cdm))  # doctest: +SKIP
    """
    from prognos.models import SklearnClassifier

    expect(study, Study, function="check", argument="study")
    expect(cdm, CdmDatabase, function="check", argument="cdm")
    cdm._require_open()
    import_extensions(extensions, source="extensions")
    checks: list[Check] = []
    wanted: dict[tuple[object, ...], tuple[Cohort, bool]] = {}
    per_analysis_cohorts: list[tuple[str, list[Cohort]]] = []
    tables: set[str] = set()
    groups: list[list[Cohort]] = []

    def _def_key(definition: str | None) -> str | None:
        if definition is None:
            return None
        try:
            return definition_sha256(definition)
        except CohortError:
            return definition

    def read(problem: Problem, covariates: Covariates, run_label: str) -> None:
        cov_cohorts = covariate_cohorts(covariates)
        groups.append(cov_cohorts)
        analysis_list = [problem.target, problem.outcome, *cov_cohorts]
        per_analysis_cohorts.append((run_label, analysis_list))
        for cohort, needed in (
            (problem.target, True),
            (problem.outcome, True),
            *(
                (c, False)
                for a in covariates.analyses
                if isinstance(a, CohortPresence)
                for c in a.cohorts
            ),
        ):
            key = (cohort.id, _def_key(cohort.definition))
            before = wanted.get(key)
            wanted[key] = (cohort, needed or (before is not None and before[1]))
        tables.update(_tables_needed(covariates))

    seen_spec_checks: dict[
        tuple[object, ...], tuple[Literal["pass", "warn", "fail"], str, Problem, Covariates]
    ] = {}
    passing_spec_checks: list[Check] = []
    other_spec_checks: list[Check] = []
    read_seen: set[tuple[int, int]] = set()

    for position, analysis in enumerate(study.analyses, start=1):
        label = analysis.name or f"analysis_{position}"
        is_sklearn = isinstance(analysis.estimator, SklearnClassifier)
        # Deduplicate repeated (problem, covariates, estimator, preprocessing, horizons, tuning)
        # checks across learning-curve budgets & orderings (50k analyses -> ~500 checks).
        dedup_key = (
            id(analysis.problem),
            id(analysis.covariates),
            id(analysis.estimator),
            id(analysis.preprocessing),
            id(analysis.tuning),
            analysis.horizons,
        )
        cached_spec = seen_spec_checks.get(dedup_key)
        if cached_spec is not None:
            c_status, c_msg, c_prob, c_covs = cached_spec
            chk = Check(id=f"specification.{label}", status=c_status, message=c_msg)
            if c_status == "pass":
                passing_spec_checks.append(chk)
            else:
                other_spec_checks.append(chk)
            if c_status != "fail":
                rc_key = (id(c_prob), id(c_covs))
                if rc_key not in read_seen:
                    read_seen.add(rc_key)
                    read(c_prob, c_covs, label)
            continue

        unregistered_warning: str | None = None
        try:
            if is_sklearn:
                assert isinstance(analysis.estimator, SklearnClassifier)
                from prognos._backends.sklearn import clone_sklearn

                try:
                    decode(encode(dataclasses.replace(analysis, estimator=None)), Analysis)
                except SpecError as ser_err:
                    if "has no registered name" in str(ser_err):
                        unregistered_warning = str(ser_err)
                    else:
                        raise
                cloned = clone_sklearn(analysis.estimator.classifier)
                if analysis.estimator.search:
                    known_params = set(cloned.get_params(deep=True))
                    unknown_params = sorted(set(analysis.estimator.search) - known_params)
                    if unknown_params:
                        raise SpecError(
                            message(
                                f"SklearnClassifier.search names unknown parameter(s) "
                                f"{unknown_params}.",
                                "Search keys must be parameters accepted by "
                                "classifier.get_params(deep=True).",
                                "Use valid parameter names for the wrapped classifier.",
                                unknown_params,
                            )
                        )
            else:
                try:
                    decode(encode(analysis), Analysis)
                except SpecError as ser_err:
                    if "has no registered name" in str(ser_err):
                        unregistered_warning = str(ser_err)
                    else:
                        raise
            filled = _filled(analysis)
            assert filled.covariates is not None
            _check_windows(filled.problem, filled.covariates)
            _check_cohort_presence_collisions(filled.covariates)
        except (SpecError, MissingDependencyError) as error:
            msg_str = str(error)
            other_spec_checks.append(
                Check(id=f"specification.{label}", status="fail", message=msg_str)
            )
            seen_spec_checks[dedup_key] = (
                "fail",
                msg_str,
                analysis.problem,
                analysis.covariates or Covariates.default(),
            )
            continue
        unfittable = _not_fittable(filled)
        if unfittable is not None:
            # It would fail at every site in run, after extracting.
            other_spec_checks.append(
                Check(id=f"specification.{label}", status="fail", message=unfittable)
            )
            seen_spec_checks[dedup_key] = ("fail", unfittable, filled.problem, filled.covariates)
            continue
        if is_sklearn:
            msg_str = (
                "The analysis uses SklearnClassifier (local-only): it can run "
                "locally on this database but cannot be saved into a portable study or "
                "exported."
            )
            other_spec_checks.append(
                Check(id=f"specification.{label}", status="warn", message=msg_str)
            )
            seen_spec_checks[dedup_key] = ("warn", msg_str, filled.problem, filled.covariates)
        elif unregistered_warning is not None:
            msg_str = (
                "The analysis uses an unregistered local extension: it can run "
                "locally in memory on this database, but must be decorated with "
                "@prognos.extend.register(...) to be saved in a portable study or exported."
            )
            other_spec_checks.append(
                Check(id=f"specification.{label}", status="warn", message=msg_str)
            )
            seen_spec_checks[dedup_key] = ("warn", msg_str, filled.problem, filled.covariates)
        else:
            msg_str = "The analysis is valid for this version of prognos."
            passing_spec_checks.append(
                Check(id=f"specification.{label}", status="pass", message=msg_str)
            )
            seen_spec_checks[dedup_key] = ("pass", msg_str, filled.problem, filled.covariates)
        rc_key = (id(filled.problem), id(filled.covariates))
        if rc_key not in read_seen:
            read_seen.add(rc_key)
            read(filled.problem, filled.covariates, label)

    if len(passing_spec_checks) > 50:
        checks.append(
            Check(
                id="specification.summary",
                status="pass",
                message=(
                    f"All {len(passing_spec_checks)} passing analysis specifications are valid "
                    "for this version of prognos."
                ),
                value=float(len(passing_spec_checks)),
            )
        )
    else:
        checks.extend(passing_spec_checks)
    checks.extend(other_spec_checks)
    for position, validation in enumerate(study.validations, start=1):
        label = validation.name or f"validation_{position}"
        try:
            model = _model_of(validation)
            is_sklearn = isinstance(model.estimator, SklearnClassifier)
            parts: tuple[object, ...] = (
                (model.problem, model.covariates, *model.preprocessing)
                if is_sklearn
                else (model.problem, model.covariates, model.estimator, *model.preprocessing)
            )
            for part in parts:
                decode(encode(part), type(part))
            _check_request_horizons(validation, model)
            _check_cohort_presence_collisions(model.covariates)
        except (SpecError, MissingDependencyError, DataError) as error:
            checks.append(Check(id=f"specification.{label}", status="fail", message=str(error)))
            continue
        if is_sklearn:
            checks.append(
                Check(
                    id=f"specification.{label}",
                    status="warn",
                    message="The model to validate uses SklearnClassifier (local-only): it can "
                    "be validated locally but cannot be saved into a portable study or exported.",
                )
            )
        else:
            checks.append(
                Check(
                    id=f"specification.{label}",
                    status="pass",
                    message="The model to validate can be read by this version of prognos.",
                )
            )
        problem = dataclasses.replace(
            model.problem,
            target=validation.target or model.problem.target,
            outcome=validation.outcome or model.problem.outcome,
        )
        read(problem, model.covariates, label)

    try:
        local = checked_cohort_mapping(
            cohorts,
            known=[cohort for cohort, _ in wanted.values()],
            covariate_groups=groups,
            what="the study",
        )
    except SpecError as error:
        checks.append(Check(id="cohorts.mapping", status="fail", message=str(error)))
        local = {}
    checks += _cohort_checks(
        cdm, list(wanted.values()), local, per_analysis_cohorts=per_analysis_cohorts
    )
    checks += _table_checks(cdm, tables)
    if not (cdm.source.cdm_source_name or "").strip():
        checks.append(
            Check(
                id="cdm.cdm_source_name",
                status="warn",
                message=f"The database has no cdm_source_name in cdm_source, so results "
                f"call it {cdm.source.name!r}, and whether a validation here is on the "
                "database a model was developed or recalibrated on is decided by that "
                "name alone, which is uncertain. Give the database a name with "
                "connect(name=...) (name in the site file), or fill "
                "cdm_source.cdm_source_name.",
            )
        )
    diagnostics = Diagnostics._create(checks, title=f"Study check ({study.name})")
    logger.info("Checked study %s: %s", study.name, diagnostics._heading())
    return diagnostics


def _cohort_checks(
    cdm: CdmDatabase,
    study_cohorts: Sequence[tuple[Cohort, bool]],
    local: Mapping[int, Cohort],
    *,
    per_analysis_cohorts: Sequence[tuple[str, Sequence[Cohort]]] = (),
) -> list[Check]:
    """Return one check per cohort of the study, counted where this site keeps it.

    ``study_cohorts`` holds each cohort with whether it is a target or outcome, which
    must not be empty, rather than only a covariate.
    """
    checks: list[Check] = []
    counted: list[tuple[Cohort, Cohort, bool, str]] = []
    table = f"{cdm.cohort_schema}.{cdm.cohort_table}"
    dialect = cdm._adapter.dialect
    seen_conflict_ids: set[int] = set()
    for run_label, analysis_cohorts in per_analysis_cohorts:
        gen_defs_by_id: dict[int, str] = {}
        for cohort in analysis_cohorts:
            here = local.get(cohort.id, cohort) if cohort.id is not None else cohort
            if here.definition is None:
                continue
            try:
                target_id = (
                    int(here.id) if here.id is not None else definition_cohort_id(here.definition)
                )
                def_sha = definition_sha256(here.definition)
            except CohortError:
                continue
            prev_sha = gen_defs_by_id.get(target_id)
            if prev_sha is not None and prev_sha != def_sha and target_id not in seen_conflict_ids:
                seen_conflict_ids.add(target_id)
                checks.append(
                    Check(
                        id=f"cohort.{target_id}.conflict",
                        status="fail",
                        message=f"In {run_label}, two different cohort definitions share cohort "
                        f"id {target_id}, so they cannot both be generated into "
                        f"{cdm.work_schema or '<work_schema>'}.{GENERATED_COHORT_TABLE}. Give "
                        "each definition cohort its own id or map them to distinct cohorts.",
                    )
                )
            else:
                gen_defs_by_id[target_id] = def_sha

    used_check_ids: set[str] = set()

    def _unique_check_id(base: str, *, suffix: str = "") -> str:
        candidate = base if base not in used_check_ids else f"{base}{suffix}"
        if candidate not in used_check_ids:
            used_check_ids.add(candidate)
            return candidate
        idx = 2
        while f"{base}.{idx}" in used_check_ids:
            idx += 1
        final = f"{base}.{idx}"
        used_check_ids.add(final)
        return final

    for cohort, needed in study_cohorts:
        here = local.get(cohort.id, cohort) if cohort.id is not None else cohort
        name = cohort.name or here.name
        if cohort.id is not None:
            about = f"Cohort {cohort.id}" + (f" ({name})" if name else "")
            base_id = f"cohort.{cohort.id}"
            check_id = _unique_check_id(
                base_id,
                suffix=".definition" if here.definition is not None else ".existing",
            )
        else:
            about = f"Cohort ({name})" if name else "Cohort (from definition)"
            if name:
                base_id = f"cohort.{name}"
            elif here.definition is not None:
                try:
                    base_id = f"cohort.{definition_cohort_id(here.definition)}"
                except CohortError:
                    base_id = "cohort.invalid"
            else:
                base_id = "cohort.unknown"
            check_id = _unique_check_id(base_id, suffix=".definition")
        if here.definition is not None:
            if cdm.work_schema is None:
                checks.append(
                    Check(
                        id=check_id,
                        status="fail",
                        message=f"{about} is given as a Circe definition, which requires a "
                        "work_schema so prognos can generate it into "
                        f"<work_schema>.{GENERATED_COHORT_TABLE}. Pass work_schema=... to "
                        "connect(), or map the cohort to an existing local cohort id "
                        "(the site file's cohorts, or cohorts= in Python).",
                    )
                )
                continue
            try:
                import_circe()
                target_id = (
                    int(here.id) if here.id is not None else definition_cohort_id(here.definition)
                )
                temp_schema = cdm.work_schema if not dialect.has_temporary_tables else None
                session_id = "pgcheck0" if not dialect.has_temporary_tables else None
                cohort_statements(
                    here.definition,
                    dialect.name,
                    cdm.cdm_schema,
                    cdm.work_schema,
                    GENERATED_COHORT_TABLE,
                    target_id,
                    vocabulary_schema=cdm.cdm_schema,
                    temp_emulation_schema=temp_schema,
                    session_id=session_id,
                )
            except (MissingDependencyError, CohortError) as error:
                checks.append(
                    Check(
                        id=check_id,
                        status="fail",
                        message=f"{about} definition could not be validated: {error}",
                    )
                )
                continue
            checks.append(
                Check(
                    id=check_id,
                    status="pass",
                    message=f"{about} Circe definition compiled for {dialect.name}; will "
                    f"generate into {cdm.work_schema}.{GENERATED_COHORT_TABLE} on run.",
                )
            )
            continue
        if here.id is None:
            checks.append(
                Check(
                    id=check_id,
                    status="fail",
                    message=f"{about} has neither an id nor a Circe definition.",
                )
            )
            continue
        counted.append((cohort, here, needed, check_id))
    if not counted:
        return checks
    try:
        counts = cdm.cohort_counts([here for _, here, _, _ in counted])
    except DatabaseError as error:
        return [
            *checks,
            Check(id="cohort.table", status="fail", message=f"{table} cannot be read: {error}"),
        ]
    for cohort, here, needed, check_id in counted:
        assert here.id is not None
        n = counts.get(int(here.id), 0)
        name = cohort.name or here.name
        about = f"Cohort {cohort.id}" + (f" ({name})" if name else "")
        where = f"cohort {here.id} of {table}" if here.id != cohort.id else table
        if n > 0:
            checks.append(
                Check(
                    id=check_id,
                    status="pass",
                    message=f"{about} has {safe_count(n)} entries in {where}.",
                    value=None if _small(n) else float(n),
                )
            )
            continue
        use = "the target or outcome" if needed else "a covariate only"
        checks.append(
            Check(
                id=check_id,
                status="fail" if needed else "warn",
                message=f"{about} has no entries in {where}; it is {use}. Check the cohort id, "
                "generate the cohort, or map the study's cohort to the one that holds it here "
                "(the site file's cohorts, or cohorts= in Python).",
                value=0.0,
            )
        )
    return checks


_VOCABULARY_TABLES = frozenset({"concept", "concept_ancestor", "concept_relationship"})


def _tables_needed(covariates: Covariates) -> set[str]:
    """Return the CDM and vocabulary tables that extracting ``covariates`` reads.

    Covariate analyses of extensions are not listed: their SQL is their own.
    """
    from prognos._db.covariates import COUNT_SOURCES, DOMAIN_TABLES
    from prognos.covariates import (
        ConceptCounts,
        Concepts,
        Demographics,
        Events,
        MeasurementValues,
        RiskScore,
    )

    tables = {"person", "observation_period"}
    if covariates.exclude_concepts and covariates.exclude_descendants:
        tables.add("concept_ancestor")
    for analysis in covariates.analyses:
        if isinstance(analysis, Demographics):
            tables.add("concept")
        elif isinstance(analysis, Concepts):
            occurrence, _, _, era = DOMAIN_TABLES[analysis.domain]
            tables |= {era if analysis.eras and era else occurrence, "concept"}
            if analysis.ancestors:
                tables.add("concept_ancestor")
        elif isinstance(analysis, ConceptCounts):
            tables.add(COUNT_SOURCES[analysis.domain][0])
        elif isinstance(analysis, MeasurementValues):
            tables |= {analysis.domain, "concept"}
        elif isinstance(analysis, RiskScore):
            tables |= {"condition_era", "concept", "concept_ancestor"}
            if analysis.score == "dcsi":
                tables.add("concept_relationship")
        elif isinstance(analysis, Events):
            tables |= {DOMAIN_TABLES[domain][0] for domain in analysis.domains} | {"concept"}
    return tables


def _table_checks(cdm: CdmDatabase, tables: set[str]) -> list[Check]:
    """Return one check per table: does it exist? Each is asked for no rows."""
    adapter = cdm._adapter
    d = adapter.dialect
    checks = []
    for table in sorted(tables):
        kind = "vocabulary" if table in _VOCABULARY_TABLES else "cdm"
        try:
            adapter.fetch_arrow(f"SELECT * FROM {d.qualify(cdm.cdm_schema, table)} WHERE 1 = 0")
        except DatabaseError:
            checks.append(
                Check(
                    id=f"{kind}.{table}",
                    status="fail",
                    message=f"The table {table} is not in the schema {cdm.cdm_schema}, and the "
                    "study's covariates read it. Add it to the CDM, or ask the coordinator "
                    "for a study without these covariates.",
                )
            )
            continue
        checks.append(
            Check(
                id=f"{kind}.{table}",
                status="pass",
                message=f"The table {table} is in the schema {cdm.cdm_schema}.",
            )
        )
    return checks


def collect(paths: Sequence[str | os.PathLike[str]]) -> StudyResult:
    """Combine the exported results of several sites into one study result.

    Args:
        paths: The zip files written by `StudyResult.export` at each site.

    Each file holds one database's results. The developments and validations are in
    study order, as far as the files show it (each file lists what finished there in
    study order; an item that finished nowhere is only in ``failures``), then by
    database name. One file is enough.

    Each development and validation keeps the minimum cell count its site exported it
    with: a site may raise the study's minimum, never lower it. Exporting the combined
    result (`StudyResult.export`) writes each item again at that minimum, so the
    tables come out as the site wrote them. The combined result's own minimum cell
    count is the smallest of the files' (the study's, unless every site raised it).

    Returns:
        One study result. Its patient-level parts raise ``DataError``.

    Raises:
        DataError: If the files belong to different studies (their specification
            hashes differ), or two files hold results from the same database.

    Example:
        >>> combined = pg.collect(["site_a.zip", "site_b.zip"])  # doctest: +SKIP
        >>> combined.compare("auroc")  # doctest: +SKIP
    """
    from prognos._results import read_study_export
    from prognos._validation import assembled

    if isinstance(paths, (str, bytes, os.PathLike)) or not isinstance(paths, Sequence) or not paths:
        raise SpecError(
            message(
                "collect needs a list of files.",
                "It combines the zips written by StudyResult.export at each site.",
                'Pass a list, such as ["site_a.zip", "site_b.zip"]; one file is enough.',
                paths,
            )
        )
    checked_paths = [expect_path(p, function="collect", argument="paths") for p in paths]
    exports = [(path, read_study_export(path)) for path in checked_paths]
    first_path, first = exports[0]
    for path, export in exports[1:]:
        if export["identity"] != first["identity"]:
            raise DataError(
                message(
                    "The files hold results of different studies.",
                    f"{first_path.name} holds the study {first['name']!r} and {path.name} "
                    f"the study {export['name']!r}, and their identities differ. A study's "
                    "identity covers its analyses and validations, so results of two "
                    "studies, or of two versions of one study, do not line up.",
                    "Collect only the files that sites returned for one study.",
                    {str(first_path): first["identity"], str(path): export["identity"]},
                )
            )
    formats = {export.get("format", "csv") for _, export in exports}
    if len(formats) > 1:
        raise DataError(
            message(
                "Cannot mix CSV (1.0) and Parquet (1.1) study exports in one collect() call.",
                "The files passed to collect() use different export archive formats.",
                "Export all sites using the same format, or collect them separately.",
                sorted(formats),
            )
        )
    if formats == {"parquet"}:
        import pyarrow as pa

        holder: dict[str, Path] = {}
        per_table: dict[str, list[pa.Table]] = defaultdict(list)
        for site_idx, (path, export) in enumerate(exports):
            tables: Mapping[str, pa.Table] = export["tables"]
            dbs = set(export.get("databases", ()))
            if not dbs and tables["runs"].num_rows:
                dbs |= {
                    str(d) for d in tables["runs"]["database"].to_pylist() if d is not None and d
                }
            if not dbs and tables["failures"].num_rows:
                dbs |= {
                    str(d)
                    for d in tables["failures"]["database"].to_pylist()
                    if d is not None and d
                }
            for database in sorted(dbs):
                if database in holder:
                    raise DataError(
                        message(
                            "Two files hold results from the same database.",
                            f"{holder[database].name} and {path.name} both hold results from "
                            f"{database!r}; combining them would count that database twice.",
                            "Collect one file per database: the latest run of each site.",
                            [str(holder[database]), str(path)],
                        )
                    )
                holder[database] = path
            prefix = f"s{site_idx}:"
            for tname, tbl in tables.items():
                if tbl.num_rows and "run_id" in tbl.column_names:
                    idx_col = tbl.schema.get_field_index("run_id")
                    prefixed = pa.array(
                        [f"{prefix}{v}" for v in tbl.column("run_id").to_pylist()],
                        type=pa.string(),
                    )
                    tbl = tbl.set_column(idx_col, "run_id", prefixed)
                per_table[tname].append(tbl)
        merged_tables = {
            tname: (pa.concat_tables(tbls) if len(tbls) > 1 else tbls[0])
            for tname, tbls in per_table.items()
        }
        return StudyResult._from_parquet_tables(
            name=str(first["name"]),
            tables=merged_tables,
            identity=str(first["identity"]),
            min_cell_count=min(int(export["min_cell_count"]) for _, export in exports),
        )
    developments: list[DevelopmentResult] = []
    validations: list[ValidationResult] = []
    failures: list[Mapping[str, Any]] = []
    development_order: list[list[str]] = []
    validation_order: list[list[str]] = []
    holder: dict[str, Path] = {}
    for path, export in exports:
        found = [DevelopmentResult._create(**parts) for parts in export["developments"]]
        checked = [assembled(parts) for parts in export["validations"]]
        databases = (
            {_database(r) for r in found}
            | {_validation_database(v) for v in checked}
            | {str(f["database"]) for f in export["failures"]}
        )
        for database in sorted(databases):
            if database in holder:
                raise DataError(
                    message(
                        "Two files hold results from the same database.",
                        f"{holder[database].name} and {path.name} both hold results from "
                        f"{database!r}; combining them would count that database twice.",
                        "Collect one file per database: the latest run of each site.",
                        [str(holder[database]), str(path)],
                    )
                )
            holder[database] = path
        developments += found
        validations += checked
        failures += export["failures"]
        development_order.append([_label(r) for r in found])
        validation_order.append([_validation_label(v) for v in checked])
    by_development = _merged_order(development_order)
    by_validation = _merged_order(validation_order)
    developments.sort(key=lambda r: (by_development[_label(r)], _database(r)))
    validations.sort(key=lambda v: (by_validation[_validation_label(v)], _validation_database(v)))
    return StudyResult._create(
        name=first["name"],
        developments=developments,
        validations=validations,
        failures=[_collected_failure(f) for f in failures],
        identity=first["identity"],
        # Each item keeps its own export's minimum; the combined result's is the
        # smallest, so that exporting it again writes every item at its own.
        min_cell_count=min(int(export["min_cell_count"]) for _, export in exports),
    )


def _merged_order(sequences: Sequence[Sequence[str]]) -> dict[str, int]:
    """Return a position for every name, keeping the order of each sequence.

    Each file lists its items in study order but leaves out those that failed there, so
    each sequence is a part of the study order. The names are sorted so that every
    sequence keeps its order (a topological sort of the pairs of neighbours), and where
    the files do not say, by where a name is first seen.
    """
    import heapq

    first_seen: dict[str, int] = {}
    after: dict[str, set[str]] = {}
    waiting: Counter[str] = Counter()
    for sequence in sequences:
        for name in sequence:
            first_seen.setdefault(name, len(first_seen))
            after.setdefault(name, set())
        for earlier, later in itertools.pairwise(sequence):
            if later not in after[earlier]:
                after[earlier].add(later)
                waiting[later] += 1
    ready = [(position, name) for name, position in first_seen.items() if waiting[name] == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        _, name = heapq.heappop(ready)
        order.append(name)
        for later in after[name]:
            waiting[later] -= 1
            if waiting[later] == 0:
                heapq.heappush(ready, (first_seen[later], later))
    # Files that disagree (not from one study order) leave a cycle: by first sight.
    order += sorted(set(first_seen) - set(order), key=first_seen.__getitem__)
    return {name: position for position, name in enumerate(order)}


def _collected_failure(row: Mapping[str, Any]) -> _Failure:
    """Return a failure read from an export, which holds no message."""
    return _Failure(
        analysis=str(row["analysis"]),
        database=str(row["database"]),
        stage=str(row["stage"]),
        error=str(row["error"]),
        message=str(row.get("message") or ""),
        kind="validation" if row.get("kind") == "validation" else "development",
    )
