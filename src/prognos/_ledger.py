"""Public lock-free Parquet StudyLedger for large-scale benchmarks and studies."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pyarrow as pa

from prognos._data import Attrition
from prognos._diagnostics import Diagnostics
from prognos._engine.ledger import ParquetShardStore
from prognos._errors import DataError, SpecError, expect_path, message
from prognos._evaluation import Evaluation
from prognos._export import check_minimum, export_ledger
from prognos._model import Model
from prognos._persistence import save_model as _save_model_dir
from prognos._split import Partition

if TYPE_CHECKING:
    from types import TracebackType

__all__ = ["StudyLedger"]

ModelSaveMode = Literal["compact", "full", "none"]
OnChangedMode = Literal["stop", "archive", "rerun"]


def _unpack_metadata_columns(table: pa.Table) -> pa.Table:
    """Append top-level scalar metadata keys from ``metadata_json`` as columns when present."""
    if table.num_rows == 0 or "metadata_json" not in table.column_names:
        return table
    raw_col = table.column("metadata_json").to_pylist()
    parsed_rows: list[dict[str, Any]] = []
    keys: list[str] = []
    seen: set[str] = set()
    existing = set(table.column_names)
    for raw in raw_col:
        if isinstance(raw, str) and raw:
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    parsed_rows.append(obj)
                    for k in obj:
                        if k not in existing and k not in seen:
                            seen.add(k)
                            keys.append(k)
                    continue
            except ValueError:
                pass
        parsed_rows.append({})
    if not keys:
        return table
    out = table
    for key in keys:
        vals = [row.get(key) for row in parsed_rows]
        non_null = [v for v in vals if v is not None]
        if not non_null:
            arr: pa.Array = pa.array([None] * len(vals), type=pa.string())
        elif all(isinstance(v, bool) for v in non_null):
            arr = pa.array(vals, type=pa.bool_())
        elif all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
            arr = pa.array(vals, type=pa.int64())
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
            arr = pa.array([None if v is None else float(v) for v in vals], type=pa.float64())
        else:
            arr = pa.array(
                [
                    None
                    if v is None
                    else (v if isinstance(v, str) else json.dumps(v, sort_keys=True))
                    for v in vals
                ],
                type=pa.string(),
            )
        out = out.append_column(key, arr)
    return out


def _eval_rows(
    run_id: str,
    label: str,
    evaluation: Evaluation,
    ts: int,
) -> dict[str, list[dict[str, Any]]]:
    """Serialize one ``Evaluation`` into canonical shard rows (with small-cell count tables)."""
    eval_row: dict[str, Any] = {
        "run_id": run_id,
        "label": label,
        "outcome_type": evaluation.outcome_type,
        "n": None if evaluation.n is None else int(evaluation.n),
        "n_outcomes": None if evaluation.n_outcomes is None else int(evaluation.n_outcomes),
        "confidence_level": float(evaluation.confidence_level),
        "bootstrap_samples": (
            None if evaluation.bootstrap_samples is None else int(evaluation.bootstrap_samples)
        ),
        "ci_method": evaluation.ci_method,
        "detail": evaluation.detail,
        "updated_at": ts,
    }
    metric_rows: list[dict[str, Any]] = [
        {
            "run_id": run_id,
            "label": label,
            "metric": row["metric"],
            "value": row["value"],
            "lower": row["lower"],
            "upper": row["upper"],
            "horizon": row["horizon"],
            "subgroup": row["subgroup"],
            "reason": row["reason"],
            "updated_at": ts,
        }
        for row in evaluation.metrics.to_pylist()
    ]
    sub_rows: list[dict[str, Any]] = [
        {
            "run_id": run_id,
            "label": label,
            "subgroup": row["subgroup"],
            "n": row["n"],
            "n_outcomes": row["n_outcomes"],
            "updated_at": ts,
        }
        for row in evaluation.subgroups.to_pylist()
    ]
    h_rows: list[dict[str, Any]] = []
    if evaluation._horizon_counts:
        for h, (n_h, ev_h, cen_h) in sorted(evaluation._horizon_counts.items()):
            h_rows.append(
                {
                    "run_id": run_id,
                    "label": label,
                    "horizon": int(h),
                    "n": int(n_h),
                    "events_by_h": int(ev_h),
                    "censored_before_h": int(cen_h),
                    "updated_at": ts,
                }
            )
    sh_rows: list[dict[str, Any]] = []
    if evaluation._subgroup_horizon_counts:
        for (sname, h), (n_h, ev_h, cen_h) in sorted(evaluation._subgroup_horizon_counts.items()):
            sh_rows.append(
                {
                    "run_id": run_id,
                    "label": label,
                    "subgroup": str(sname),
                    "horizon": int(h),
                    "n": int(n_h),
                    "events_by_h": int(ev_h),
                    "censored_before_h": int(cen_h),
                    "updated_at": ts,
                }
            )
    return {
        "evaluations": [eval_row],
        "metrics": metric_rows,
        "subgroups": sub_rows,
        "horizon_counts": h_rows,
        "subgroup_horizon_counts": sh_rows,
    }


def _safe_run_dir_name(run_id: str) -> str:
    return hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:24]


class StudyLedger:
    """Lock-free append-only Parquet ledger for large-scale studies and custom benchmarks.

    Each process or HPC shard writes atomic Parquet segments under
    ``<path>/ledger/shards/<shard_id>/``. Readers query all shards together via DuckDB
    without file locks (safe on NFS, Lustre, GPFS, and local filesystems).

    Supports:

    - Resumable `is_done` checks with optional input fingerprinting,
    - Compact model storage with deduplicated covariate references (`save_model="compact"`),
    - Zero-refit metric updates via `upsert_metrics`,
    - Custom user `metadata` columns (e.g., ``task_id``, ``budget``, ``ordering``, ``method``),
    - Small-cell and cross-budget suppressed `export` into a Parquet archive.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        shard_id: str = "default",
        study_name: str | None = None,
        study_identity: str = "",
        database: str = "",
        min_cell_count: int = 5,
        flush_every: int = 25,
    ) -> None:
        """Open or create a ledger at ``path``."""
        root = expect_path(path, function="StudyLedger", argument="path")
        check_minimum(min_cell_count)
        self._store = ParquetShardStore(root, shard_id=shard_id, flush_every=flush_every)
        existing = self._store.read_meta()
        eff_name = study_name if study_name is not None else existing.get("study_name", root.name)
        eff_identity = study_identity or str(existing.get("study_identity", ""))
        eff_db = database or str(existing.get("database", ""))
        existing_min = existing.get("min_cell_count")
        eff_min = (
            max(int(existing_min), int(min_cell_count))
            if isinstance(existing_min, int)
            else int(min_cell_count)
        )
        self._study_name = str(eff_name)
        self._study_identity = eff_identity
        self._database = eff_db
        self._min_cell_count = eff_min
        if (
            not existing
            or existing.get("study_name") != self._study_name
            or existing.get("study_identity") != self._study_identity
            or existing.get("min_cell_count") != self._min_cell_count
            or (self._database and existing.get("database") != self._database)
        ):
            self._store.write_meta(
                {
                    "study_name": self._study_name,
                    "study_identity": self._study_identity,
                    "database": self._database,
                    "min_cell_count": self._min_cell_count,
                }
            )
        self._known_cache: dict[str, str | None] | None = None

    def __enter__(self) -> StudyLedger:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.flush()

    @property
    def path(self) -> Path:
        """Root directory of the ledger."""
        return self._store.root

    @property
    def shard_id(self) -> str:
        """Shard identifier written by this ledger handle."""
        return self._store.shard_id

    @property
    def study_name(self) -> str:
        """Study name recorded in the ledger metadata."""
        return self._study_name

    @property
    def study_identity(self) -> str:
        """Study specification identity hash recorded in the ledger metadata."""
        return self._study_identity

    @property
    def min_cell_count(self) -> int:
        """Minimum cell count enforced by this ledger on export."""
        return self._min_cell_count

    @property
    def _raw_store(self) -> ParquetShardStore:
        return self._store

    def _known(self) -> dict[str, str | None]:
        if self._known_cache is None:
            self._known_cache = self._store.known_run_fingerprints()
        return self._known_cache

    def is_done(
        self,
        run_id: str,
        *,
        fingerprint: str | None = None,
        on_changed: OnChangedMode = "stop",
    ) -> bool:
        """Return whether ``run_id`` is already completed in any shard of the ledger.

        Args:
            run_id: Unique identifier for the run.
            fingerprint: Optional content fingerprint (e.g., cohort or spec hash). If
                given and different from the recorded fingerprint, ``on_changed`` decides
                how to respond.
            on_changed: ``"stop"`` raises `DataError` on fingerprint mismatch;
                ``"rerun"`` and ``"archive"`` both return ``False`` so the caller re-executes
                and supersedes the previous record with a newer timestamp while retaining
                append-only history in prior Parquet shards.
        """
        if on_changed not in ("stop", "archive", "rerun"):
            raise SpecError(
                message(
                    f"Unknown on_changed mode {on_changed!r}.",
                    "on_changed must be 'stop', 'archive', or 'rerun'.",
                    "Pass one of those values.",
                    on_changed,
                )
            )
        known = self._known()
        if run_id not in known:
            return False
        recorded_fp = known[run_id]
        if fingerprint is not None and recorded_fp is not None and recorded_fp != fingerprint:
            if on_changed == "stop":
                raise DataError(
                    message(
                        f"Run {run_id!r} already exists in the ledger with a different "
                        "fingerprint.",
                        "The input data or specification changed since the previous run, and "
                        "on_changed='stop' refuses to silently mix incompatible runs.",
                        "Pass on_changed='rerun' (or 'archive') to supersede the previous run, "
                        "or use a new ledger directory.",
                        {"recorded": recorded_fp, "current": fingerprint},
                    )
                )
            return False
        return True

    def save_partition(self, split_hash: str, partition: Partition) -> str:
        """Persist a `Partition` once under ``partitions/<split_hash>.parquet``."""
        return self._store.save_partition_table(split_hash, partition.to_arrow())

    def load_partition(self, split_hash: str) -> Partition:
        """Load a `Partition` persisted by `save_partition`."""
        return Partition.from_arrow(self._store.load_partition_table(split_hash))

    def record(
        self,
        run_id: str,
        *,
        analysis_name: str | None = None,
        analysis_hash: str | None = None,
        model: Model | None = None,
        evaluation: Evaluation | None = None,
        evaluations: Mapping[str, Evaluation] | None = None,
        diagnostics: Diagnostics | None = None,
        attrition: Attrition | None = None,
        database: str | None = None,
        kind: Literal["development", "validation"] = "development",
        problem_name: str | None = None,
        estimator: str | None = None,
        same_source_as_development: bool = True,
        metadata: Mapping[str, Any] | None = None,
        save_model: ModelSaveMode = "compact",
        fingerprint: str | None = None,
        split_hash: str | None = None,
        study_position: int = 0,
        model_hash: str | None = None,
        eval_hash: str | None = None,
    ) -> None:
        """Record a completed run (model, evaluations, diagnostics, attrition, metadata)."""
        if save_model not in ("compact", "full", "none"):
            raise SpecError(
                message(
                    f"Unknown save_model mode {save_model!r}.",
                    "save_model must be 'compact', 'full', or 'none'.",
                    "Pass one of those values.",
                    save_model,
                )
            )
        if evaluation is not None and evaluations is not None:
            raise SpecError(
                message(
                    "Pass either evaluation= or evaluations=, not both.",
                    "evaluation= records a single Evaluation; evaluations= records a mapping.",
                    "Provide only one of the two arguments.",
                    {"evaluation": evaluation.label, "evaluations": list(evaluations)},
                )
            )
        ts = self._store.next_timestamp_ns()
        eval_map: dict[str, Evaluation] = {}
        if evaluation is not None:
            eval_map[evaluation.label] = evaluation
        elif evaluations is not None:
            eval_map = {str(k): v for k, v in evaluations.items()}

        ref_hash: str | None = None
        model_relpath: str | None = None
        if model is not None and save_model != "none":
            safe_dir = _safe_run_dir_name(run_id)
            model_dir = self._store.models_dir / safe_dir
            model_dir.parent.mkdir(parents=True, exist_ok=True)
            if save_model == "compact":
                ref_hash, ref_rel = self._store.save_reference(model._input_reference)
                shared_rel = f"../../{ref_rel}"
                _save_model_dir(
                    model,
                    model_dir,
                    min_cell_count=0,
                    compact=True,
                    shared_reference=shared_rel,
                )
            else:
                _save_model_dir(model, model_dir, min_cell_count=0)
            model_relpath = f"models/{safe_dir}"

        resolved_db = (
            database
            if database is not None
            else (
                model.development.source.name
                if model is not None and model.development.source is not None
                else self._database
            )
        )
        resolved_problem = (
            problem_name
            if problem_name is not None
            else (model.problem.name if model is not None else None)
        )
        resolved_est = (
            estimator
            if estimator is not None
            else (type(model.estimator).__name__ if model is not None else None)
        )
        resolved_attrition = (
            attrition
            if attrition is not None
            else (model.development.attrition if model is not None else None)
        )
        meta_json = (
            json.dumps(dict(metadata), sort_keys=True, default=str)
            if metadata is not None
            else None
        )

        run_row: dict[str, Any] = {
            "run_id": run_id,
            "analysis_hash": analysis_hash or run_id,
            "model_hash": model_hash or (model.provenance.spec_hash if model is not None else None),
            "eval_hash": eval_hash,
            "analysis_name": analysis_name or run_id,
            "database": resolved_db or "",
            "kind": kind,
            "problem_name": resolved_problem,
            "estimator": resolved_est,
            "same_source_as_development": bool(same_source_as_development),
            "fingerprint": fingerprint,
            "model_relpath": model_relpath,
            "ref_hash": ref_hash,
            "split_hash": split_hash,
            "metadata_json": meta_json,
            "study_position": int(study_position),
            "updated_at": ts,
        }

        batch: dict[str, list[dict[str, Any]]] = {
            "runs": [run_row],
            "evaluations": [],
            "metrics": [],
            "subgroups": [],
            "horizon_counts": [],
            "subgroup_horizon_counts": [],
            "attrition": [],
            "diagnostics": [],
        }
        for lbl, ev in eval_map.items():
            parts = _eval_rows(run_id, lbl, ev, ts)
            for key, rows in parts.items():
                batch[key].extend(rows)

        if resolved_attrition is not None:
            for step_idx, row in enumerate(resolved_attrition.to_arrow().to_pylist()):
                batch["attrition"].append(
                    {
                        "run_id": run_id,
                        "step_index": step_idx,
                        "step": row["step"],
                        "description": row["description"],
                        "entries": row["entries"],
                        "persons": row["persons"],
                        "outcomes": row["outcomes"],
                        "removed_entries": row["removed_entries"],
                        "removed_persons": row["removed_persons"],
                        "updated_at": ts,
                    }
                )
        if diagnostics is not None:
            for chk in diagnostics.checks:
                batch["diagnostics"].append(
                    {
                        "run_id": run_id,
                        "check_id": chk.id,
                        "status": chk.status,
                        "value": chk.value,
                        "message": chk.message,
                        "updated_at": ts,
                    }
                )

        self._store.append_rows(batch, increment_records=1)
        self._known()[run_id] = fingerprint

    def upsert_metrics(
        self,
        run_id: str,
        evaluation: Evaluation,
        *,
        label: str | None = None,
        eval_hash: str | None = None,
    ) -> None:
        """Append a newer evaluation snapshot for ``run_id`` without refitting the model.

        DuckDB queries select the latest ``updated_at`` per ``(run_id, label)`` and join
        all child metric/subgroup/horizon tables to that snapshot atomically.
        """
        ts = self._store.next_timestamp_ns()
        target_label = evaluation.label if label is None else str(label)
        parts = _eval_rows(run_id, target_label, evaluation, ts)
        if eval_hash is not None:
            # Also refresh eval_hash on the run row if the run exists.
            runs_tbl = self._store.latest_runs()
            for row in runs_tbl.to_pylist():
                if row["run_id"] == run_id:
                    updated_run = {**row, "eval_hash": eval_hash, "updated_at": ts}
                    parts["runs"] = [updated_run]
                    break
        self._store.append_rows(parts, increment_records=1)

    def record_failure(
        self,
        run_id: str,
        *,
        stage: str,
        error: str,
        message: str = "",
        analysis_name: str | None = None,
        database: str | None = None,
        kind: Literal["development", "validation"] = "development",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Record a failed run in this shard."""
        ts = self._store.next_timestamp_ns()
        meta_json = (
            json.dumps(dict(metadata), sort_keys=True, default=str)
            if metadata is not None
            else None
        )
        self._store.append_rows(
            {
                "failures": [
                    {
                        "run_id": run_id,
                        "analysis": analysis_name or run_id,
                        "database": database if database is not None else self._database,
                        "kind": kind,
                        "stage": stage,
                        "error": error,
                        "message": message,
                        "metadata_json": meta_json,
                        "updated_at": ts,
                    }
                ]
            },
            increment_records=1,
        )

    def flush(self) -> None:
        """Atomically flush any buffered shard rows to Parquet files on disk."""
        self._store.flush()

    def runs(self, *, unpack_metadata: bool = True) -> pa.Table:
        """Return deduplicated completed runs across all shards."""
        table = self._store.latest_runs()
        return _unpack_metadata_columns(table) if unpack_metadata else table

    def evaluations(self) -> pa.Table:
        """Return deduplicated evaluations across all shards."""
        return self._store.latest_evaluations()

    def metrics(self, *, label: str | None = None, metric: str | None = None) -> pa.Table:
        """Return deduplicated metrics across all shards, optionally filtered."""
        return self._store.latest_metrics(label=label, metric=metric)

    def failures(self) -> pa.Table:
        """Return active failures not superseded by a later completed run."""
        return self._store.active_failures()

    @property
    def n_runs(self) -> int:
        """Number of completed runs across all shards."""
        n_dev, n_val, _ = self._store.run_counts()
        return n_dev + n_val

    @property
    def n_failures(self) -> int:
        """Number of active failures across all shards."""
        _, _, n_fail = self._store.run_counts()
        return n_fail

    def counts(self) -> tuple[int, int, int]:
        """Return ``(n_developments, n_validations, n_active_failures)``."""
        return self._store.run_counts()

    def load_model(self, run_id: str) -> Model:
        """Load the saved model for ``run_id`` (resolving compact shared references)."""
        self.flush()
        runs = self._store.latest_runs()
        for row in runs.to_pylist():
            if row["run_id"] == run_id:
                rel = row.get("model_relpath")
                if not rel:
                    raise DataError(
                        message(
                            f"Run {run_id!r} has no saved model in this ledger.",
                            "The run was recorded without a model (or with save_model='none').",
                            "Record the run with save_model='compact' or 'full'.",
                            run_id,
                        )
                    )
                return Model.load(self._store.root / str(rel))
        raise DataError(
            message(
                f"Run {run_id!r} was not found in this ledger.",
                "No completed run with that identifier exists in any shard.",
                "Inspect ledger.runs() for recorded run_ids.",
                run_id,
            )
        )

    def export(
        self,
        path: str | os.PathLike[str],
        *,
        min_cell_count: int | None = None,
        include_models: bool = False,
    ) -> Path:
        """Export the ledger to a small-cell-suppressed Parquet zip archive."""
        self.flush()
        if min_cell_count is None:
            effective = self._min_cell_count
        else:
            check_minimum(min_cell_count)
            if min_cell_count < self._min_cell_count:
                raise SpecError(
                    message(
                        "Cannot lower min_cell_count below the ledger's minimum.",
                        f"This ledger requires a minimum cell count of at least "
                        f"{self._min_cell_count}.",
                        f"Pass min_cell_count >= {self._min_cell_count} or omit it.",
                        min_cell_count,
                    )
                )
            effective = int(min_cell_count)

        def _resave_model(
            model_relpath: str, dest: Path, min_count: int, withhold_outcomes: bool
        ) -> None:
            loaded = Model.load(self._store.root / model_relpath)
            from prognos.models import SklearnClassifier

            if isinstance(loaded.estimator, SklearnClassifier):
                raise DataError(
                    message(
                        "Cannot include a SklearnClassifier model in a shared ledger export.",
                        "SklearnClassifier models are local-only (shareable: false) and cannot "
                        "travel between sites.",
                        "Export without include_models=True, or replace SklearnClassifier with a "
                        "shareable estimator.",
                        model_relpath,
                    )
                )
            _save_model_dir(
                loaded,
                dest,
                min_cell_count=min_count,
                withhold_outcomes=withhold_outcomes,
            )

        return export_ledger(
            self._store,
            path,
            min_cell_count=effective,
            include_models=include_models,
            model_saver=_resave_model if include_models else None,
        )
