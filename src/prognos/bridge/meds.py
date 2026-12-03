"""Bridge to the Medical Event Data Standard (MEDS).

Exports `prognos` cohorts, outcomes, and patient-level splits to MEDS-compliant Parquet
files (`meds.LabelSchema` and `meds.SubjectSplitSchema`), and imports MEDS model
predictions (`predicted_boolean_probability`) back into `prognos.Predictions` for head-to-head
evaluation, recalibration, subgroup audits, and HTML reporting.

Requires no additional dependencies beyond `prognos` itself (uses `pyarrow` directly).
"""

from __future__ import annotations

import datetime
import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from prognos._analysis import DevelopmentResult
from prognos._codec import spec_hash
from prognos._data import PredictionData, extract_with_cohorts
from prognos._database import CdmDatabase
from prognos._errors import (
    DataError,
    SpecError,
    expect,
    expect_count,
    expect_path,
    is_int,
    message,
)
from prognos._model import Label, Predictions, _binary_horizons, _prediction_table
from prognos._problem import Problem
from prognos._provenance import prognos_version
from prognos._split import Partition
from prognos._validation import ValidationResult
from prognos.bridge._meds_etl import (
    DEFAULT_MEDS_DOMAINS,
    CodeFormat,
    MedDomain,
    export_dataset,
)
from prognos.bridge._report import BridgeReport
from prognos.covariates import Covariates

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray

__all__ = [
    "DEFAULT_MEDS_DOMAINS",
    "BridgeReport",
    "CodeFormat",
    "LabelLayout",
    "MedDomain",
    "MedSplit",
    "MissingSubjectsPolicy",
    "PredictionTimePolicy",
    "export_cv_splits",
    "export_dataset",
    "export_labels",
    "export_splits",
    "extract_population",
    "import_predictions",
]

PredictionTimePolicy = (
    Literal["auto", "prior_day_end", "index_day_start", "index_day_end"] | datetime.time
)
"""How an OMOP DATE ``index_date`` maps to a MEDS ``timestamp[us]`` ``prediction_time``."""

LabelLayout = Literal["auto", "single", "by_split", "match_meds"]
"""Output file/directory layout for `export_labels`."""

MissingSubjectsPolicy = Literal["error", "drop"]
"""How `export_labels(..., meds_dir=...)` handles cohort subjects absent from ``meds_dir``."""

MedSplit = Literal["train", "tuning", "held_out"]
"""Canonical MEDS subject split names (``meds.SubjectSplitSchema``)."""

_US_PER_DAY = 86_400_000_000
_END_OF_DAY_US = _US_PER_DAY - 1  # 23:59:59.999999
_END_OF_DAY_SEC_US = _US_PER_DAY - 1_000_000  # 23:59:59.000000
_KEY_DTYPE = np.dtype([("s", "<i8"), ("d", "<i8")])
_VALID_MEDS_SPLITS: tuple[MedSplit, ...] = ("train", "tuning", "held_out")
_VALID_LABELS: tuple[Label, ...] = ("train", "cv", "test", "validation", "recalibrated", "new")

_META_SCHEMA = b"prognos.meds.schema"
_META_POLICY = b"prognos.meds.prediction_time_policy"
_META_DAY_OFFSET = b"prognos.meds.day_offset"
_META_TIME_OF_DAY = b"prognos.meds.time_of_day"
_META_PROBLEM_HASH = b"prognos.meds.problem_hash"
_META_VERSION = b"prognos.meds.prognos_version"


@dataclass(frozen=True, slots=True)
class _ResolvedTimePolicy:
    """Concrete timestamp mapping between OMOP ``index_date`` and MEDS ``prediction_time``."""

    name: str
    day_offset: int
    time_of_day: datetime.time
    time_of_day_us: int


def _time_to_us(t: datetime.time) -> int:
    return (((t.hour * 60 + t.minute) * 60) + t.second) * 1_000_000 + t.microsecond


def _us_to_time_str(us: int) -> str:
    sec, rem_us = divmod(int(us), 1_000_000)
    hour, rem = divmod(sec, 3600)
    minute, second = divmod(rem, 60)
    if rem_us:
        return f"{hour:02d}:{minute:02d}:{second:02d}.{rem_us:06d}"
    return f"{hour:02d}:{minute:02d}:{second:02d}"


def _policy_from_explicit(
    policy: PredictionTimePolicy,
    *,
    function: str,
) -> _ResolvedTimePolicy:
    if isinstance(policy, datetime.time):
        if policy.tzinfo is not None:
            raise SpecError(
                message(
                    f"{function} got a timezone-aware datetime.time for prediction_time.",
                    "MEDS prediction_time uses timezone-naive timestamp[us].",
                    "Pass a naive datetime.time (for example datetime.time(23, 59, 59)), "
                    "or a named policy ('auto', 'prior_day_end', 'index_day_start', "
                    "'index_day_end').",
                    policy,
                )
            )
        tod_us = _time_to_us(policy)
        return _ResolvedTimePolicy(
            name=f"time:{_us_to_time_str(tod_us)}",
            day_offset=0,
            time_of_day=policy,
            time_of_day_us=tod_us,
        )
    if policy == "prior_day_end":
        t = datetime.time(23, 59, 59, 999_999)
        return _ResolvedTimePolicy("prior_day_end", -1, t, _END_OF_DAY_US)
    if policy == "index_day_start":
        t = datetime.time(0, 0, 0)
        return _ResolvedTimePolicy("index_day_start", 0, t, 0)
    if policy == "index_day_end":
        t = datetime.time(23, 59, 59, 999_999)
        return _ResolvedTimePolicy("index_day_end", 0, t, _END_OF_DAY_US)
    raise SpecError(
        message(
            f"Unknown prediction_time policy {policy!r}.",
            "MEDS timestamps must align explicitly with OMOP DATE index dates.",
            "Pass 'auto', 'prior_day_end', 'index_day_start', 'index_day_end', "
            "or a timezone-naive datetime.time.",
            policy,
        )
    )


def _max_covariate_window_end(data: PredictionData) -> int | None:
    ends = [a.window.end for a in data.covariates.analyses if a.window is not None]
    return max(ends) if ends else None


def _tar_starts_on_index_day(data: PredictionData) -> bool:
    tar = data.problem.time_at_risk
    return tar.start_anchor == "cohort_start" and tar.start == 0


def _resolve_time_policy(
    policy: PredictionTimePolicy,
    data: PredictionData,
    *,
    function: str,
    warn_day_zero: bool,
) -> tuple[_ResolvedTimePolicy, list[str]]:
    """Resolve ``prediction_time`` against ``data``'s problem and covariate windows."""
    notes_dropped: list[str] = []
    max_end = _max_covariate_window_end(data)
    tar_day_zero = _tar_starts_on_index_day(data)
    if policy == "auto":
        if max_end is not None and max_end == 0:
            if tar_day_zero:
                raise SpecError(
                    message(
                        "Cannot auto-select prediction_time when covariates include day 0 "
                        "and time_at_risk starts on day 0.",
                        "MEDS models include all events with event.time <= prediction_time. "
                        "Using index_day_end (23:59:59.999999) can leak day-0 outcome events, "
                        "while prior_day_end excludes day-0 predictors.",
                        "Pass prediction_time='prior_day_end', 'index_day_start', "
                        "'index_day_end', or an explicit datetime.time matching your "
                        "OMOP-to-MEDS ETL convention.",
                        {"time_at_risk": data.problem.time_at_risk, "max_window_end": max_end},
                    )
                )
            resolved = _policy_from_explicit("index_day_end", function=function)
        else:
            resolved = _policy_from_explicit("prior_day_end", function=function)
            if max_end is not None and max_end < -1:
                notes_dropped.append(
                    f"Covariate windows end on day {max_end}, whereas MEDS labels carry a single "
                    "prediction_time cutoff (set to prior_day_end, day -1 23:59:59.999999); "
                    "MEDS features between day "
                    f"{max_end + 1} and day -1 are not masked by label timestamps alone."
                )
        return resolved, notes_dropped

    resolved = _policy_from_explicit(policy, function=function)
    if warn_day_zero and resolved.day_offset == 0 and tar_day_zero:
        warnings.warn(
            f"{function} is writing prediction_time on index_date ({resolved.name}) while "
            "problem.time_at_risk starts on day 0. MEDS models include all events with "
            "event.time <= prediction_time, which may leak same-day outcomes unless your "
            "OMOP-to-MEDS ETL timestamps outcomes strictly after prediction_time.",
            UserWarning,
            stacklevel=3,
        )
    return resolved, notes_dropped


def _unpack_data_and_partition(
    source: PredictionData | DevelopmentResult | ValidationResult,
    partition: Partition | None,
    *,
    function: str,
) -> tuple[PredictionData, Partition | None]:
    expect(
        source,
        (PredictionData, DevelopmentResult, ValidationResult),
        function=function,
        argument="source",
    )
    if partition is not None:
        expect(partition, Partition, function=function, argument="partition")
    if isinstance(source, PredictionData):
        data = source
        eff_partition = partition
    elif isinstance(source, DevelopmentResult):
        data = source.data
        eff_partition = source.partition if partition is None else partition
    else:
        data = source.data
        eff_partition = partition
    return data, eff_partition


def _check_partition_matches_data(partition: Partition, data: PredictionData) -> pa.Table:
    """Validate that ``partition`` belongs to ``data`` and return ``partition.to_arrow()``."""
    pop = data.population
    ptable = partition.to_arrow()
    pop_rows = np.asarray(pop.column("row_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    pop_persons = np.asarray(pop.column("person_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    p_rows = np.asarray(ptable.column("row_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    p_persons = np.asarray(
        ptable.column("person_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    if pop_rows.size != p_rows.size:
        raise DataError(
            message(
                "The partition does not match the population row count.",
                f"Population has {pop_rows.size} rows, partition has {p_rows.size} rows.",
                "Create the partition with prognos.split(data, ...) on the same PredictionData.",
                {"population_rows": int(pop_rows.size), "partition_rows": int(p_rows.size)},
            )
        )
    pop_order = np.argsort(pop_rows)
    p_order = np.argsort(p_rows)
    if not (
        np.array_equal(pop_rows[pop_order], p_rows[p_order])
        and np.array_equal(pop_persons[pop_order], p_persons[p_order])
    ):
        raise DataError(
            message(
                "The partition does not belong to this PredictionData.",
                "Its row_id / person_id pairs differ from data.population.",
                "Create the partition with prognos.split(data, ...) on the same PredictionData.",
                None,
            )
        )
    return ptable


def _validate_tuning_fold(
    tuning_fold: int | None,
    n_folds: int,
    *,
    function: str,
) -> int | None:
    if tuning_fold is None:
        return None
    if not is_int(tuning_fold):
        raise SpecError(
            message(
                f"{function} got non-integer tuning_fold.",
                "tuning_fold selects which cross-validation fold maps to the MEDS 'tuning' split.",
                "Pass a zero-based fold index (for example 0), or None to put all training folds "
                "into 'train'.",
                tuning_fold,
            )
        )
    idx = int(tuning_fold)
    if idx < 0 or idx >= n_folds:
        raise SpecError(
            message(
                f"tuning_fold={idx} is out of range for a partition with {n_folds} folds.",
                f"Valid fold indices are 0 through {n_folds - 1}.",
                "Pass an existing fold index, or tuning_fold=None.",
                idx,
            )
        )
    if n_folds < 2:
        raise SpecError(
            message(
                f"Cannot assign tuning_fold={idx} when the partition has only {n_folds} fold.",
                "Assigning the only training fold to 'tuning' would leave the MEDS 'train' "
                "split empty.",
                "Pass tuning_fold=None to map all training rows to 'train', or split with "
                "folds >= 2.",
                {"tuning_fold": idx, "n_folds": n_folds},
            )
        )
    return idx


def _part_to_meds_split(part: str, tuning_fold: int | None) -> MedSplit | None:
    if part == "test":
        return "held_out"
    if part == "unused":
        return None
    if tuning_fold is not None and part == f"fold_{tuning_fold}":
        return "tuning"
    return "train"


def _row_part_map(ptable: pa.Table) -> dict[int, str]:
    rids = np.asarray(ptable.column("row_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    parts = ptable.column("part").to_pylist()
    return {int(rid): str(part) for rid, part in zip(rids.tolist(), parts, strict=True)}


def _extract_subject_splits_from_partition(
    partition: Partition,
    *,
    tuning_fold: int | None,
    function: str,
) -> tuple[NDArray[np.int64], list[MedSplit], int]:
    """Return sorted ``(subject_ids, splits, n_unused_only_persons)`` from a `Partition`."""
    checked_tuning = _validate_tuning_fold(tuning_fold, partition.n_folds, function=function)
    ptable = partition.to_arrow()
    persons = np.asarray(ptable.column("person_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    parts = ptable.column("part").to_pylist()

    active: dict[int, MedSplit] = {}
    all_persons: set[int] = set()
    for pid, part in zip(persons.tolist(), parts, strict=True):
        all_persons.add(pid)
        mapped = _part_to_meds_split(str(part), checked_tuning)
        if mapped is None:
            continue
        prev = active.get(pid)
        if prev is not None and prev != mapped:
            raise DataError(
                message(
                    f"Subject {pid} appears in conflicting MEDS splits ({prev!r} and {mapped!r}).",
                    "MEDS subject_splits assigns each subject_id to a single split.",
                    "Ensure the partition assigns all active entries of a person to one part.",
                    pid,
                )
            )
        active[pid] = mapped

    unused_only = len(all_persons) - len(active)
    ordered_ids = sorted(active)
    return (
        np.asarray(ordered_ids, dtype=np.int64),
        [active[pid] for pid in ordered_ids],
        unused_only,
    )


def _label_schema(metadata: dict[bytes | str, bytes | str] | None = None) -> pa.Schema:
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("subject_id", pa.int64(), nullable=False),
            pa.field("prediction_time", pa.timestamp("us"), nullable=False),
            pa.field("boolean_value", pa.bool_(), nullable=False),
        ],
        metadata=metadata,
    )


def _split_schema(metadata: dict[bytes | str, bytes | str] | None = None) -> pa.Schema:
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("subject_id", pa.int64(), nullable=False),
            pa.field("split", pa.string(), nullable=False),
        ],
        metadata=metadata,
    )


def _build_label_table(
    subject_ids: NDArray[np.int64],
    pred_us: NDArray[np.int64],
    outcomes: NDArray[np.bool_],
    schema: pa.Schema,
) -> pa.Table:
    import pyarrow as pa

    if subject_ids.size > 0:
        order = np.lexsort((pred_us, subject_ids))
        subject_ids = subject_ids[order]
        pred_us = pred_us[order]
        outcomes = outcomes[order]
    return pa.table(
        [
            pa.array(subject_ids, type=pa.int64()),
            pa.array(pred_us, type=pa.timestamp("us")),
            pa.array(outcomes, type=pa.bool_()),
        ],
        schema=schema,
    )


def _make_keys(subject_ids: NDArray[np.int64], days: NDArray[np.int64]) -> NDArray[Any]:
    stacked = np.ascontiguousarray(np.column_stack((subject_ids, days)), dtype="<i8")
    return stacked.view(_KEY_DTYPE).reshape(-1)


def _check_unique_keys(
    subject_ids: NDArray[np.int64],
    days: NDArray[np.int64],
    *,
    what: str,
) -> None:
    if subject_ids.size <= 1:
        return
    keys = _make_keys(subject_ids, days)
    sorted_keys = np.sort(keys)
    dups = sorted_keys[1:] == sorted_keys[:-1]
    if bool(np.any(dups)):
        n_dups = int(np.count_nonzero(dups))
        first = sorted_keys[1:][dups][0]
        first_sid, first_day = int(first[0]), int(first[1])
        sample_date = datetime.date(1970, 1, 1) + datetime.timedelta(days=first_day)
        raise DataError(
            message(
                f"{what} contains duplicate (subject_id, prediction_time) pairs.",
                "MEDS identifies each prediction row by (subject_id, prediction_time); "
                "multiple entries for the same person on the same date cannot be matched back "
                "unambiguously.",
                "Deduplicate same-day target cohort entries (or set first_entry_only=True on "
                "Problem) before exporting to MEDS.",
                f"{n_dups} duplicate(s), e.g. subject_id={first_sid} on {sample_date}",
            )
        )


def _discover_meds_shards(meds_dir: Path) -> tuple[Path, list[Path]]:
    """Return ``(data_root, relative_shard_paths)`` for a MEDS dataset directory."""
    if not meds_dir.is_dir():
        raise DataError(
            message(
                f"meds_dir does not exist or is not a directory: {meds_dir}",
                "layout='match_meds' mirrors the shard paths of an existing MEDS dataset.",
                "Pass the root MEDS directory (containing data/) or its data/ directory.",
                str(meds_dir),
            )
        )
    data_subdir = meds_dir / "data"
    data_root = data_subdir if data_subdir.is_dir() else meds_dir
    shards = sorted(p.relative_to(data_root) for p in data_root.rglob("*.parquet") if p.is_file())
    if not shards:
        raise DataError(
            message(
                f"No .parquet shards found under {data_root}.",
                "layout='match_meds' needs the MEDS data shards to align subject_id sharding.",
                "Pass a MEDS dataset directory containing data/**/*.parquet shards.",
                str(data_root),
            )
        )
    return data_root, shards


def _index_meds_shards(data_root: Path, shards: Sequence[Path]) -> dict[int, Path]:
    """Map each ``subject_id`` in ``data_root`` to its unique relative shard path."""
    import pyarrow.parquet as pq

    subject_to_shard: dict[int, Path] = {}
    for rel in shards:
        full = data_root / rel
        schema = pq.read_schema(full)
        if "subject_id" not in schema.names:
            raise DataError(
                message(
                    f"MEDS shard {rel.as_posix()!r} has no 'subject_id' column.",
                    "Every MEDS data shard must carry an integer subject_id column.",
                    "Check that meds_dir points to a valid MEDS dataset.",
                    schema.names,
                )
            )
        col = pq.read_table(full, columns=["subject_id"]).column("subject_id")
        if col.null_count:
            raise DataError(
                message(
                    f"MEDS shard {rel.as_posix()!r} has null subject_id values.",
                    "MEDS subject_id values must be non-null integers.",
                    "Repair the MEDS dataset before exporting labels.",
                    col.null_count,
                )
            )
        unique_ids = np.unique(
            np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.int64)
        ).tolist()
        for sid in unique_ids:
            prev = subject_to_shard.get(sid)
            if prev is not None and prev != rel:
                raise DataError(
                    message(
                        f"MEDS dataset violates subject-shard contiguity for subject_id {sid}.",
                        f"The subject appears in both {prev.as_posix()!r} and {rel.as_posix()!r}.",
                        "Re-shard the MEDS dataset so each subject_id lives in a single shard.",
                        sid,
                    )
                )
            subject_to_shard[sid] = rel
    return subject_to_shard


def _assign_subject_shards(subject_ids: NDArray[np.int64], n_shards: int) -> NDArray[np.int64]:
    """Assign each row to a shard in ``0..n_shards-1``, keeping each subject in one shard."""
    unique_subjects, inv = np.unique(subject_ids, return_inverse=True)
    subject_shard = np.arange(unique_subjects.size, dtype=np.int64) % n_shards
    return subject_shard[inv]


def _write_parquet(table: pa.Table, destination: Path) -> None:
    import pyarrow.parquet as pq

    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, destination)


def extract_population(
    problem: Problem,
    cdm: CdmDatabase,
    *,
    max_persons: int | None = None,
    max_outcomes: int | None = None,
    seed: int = 0,
    cache: str | os.PathLike[str] | None = None,
) -> PredictionData:
    """Extract only the labelled population and demographics (no OMOP covariates).

    Lightweight alternative to `prognos.extract` when MEDS models (such as MEDS-Tab or
    MEDS foundation models) build their own features directly from a MEDS dataset and only
    need OMOP cohort eligibility, outcomes, demographics (``age``, ``sex``), and splits.
    Runs zero covariate SQL and skips re-uploading pre-filtered cohort rows to scratch.

    Args:
        problem: The prediction problem defining target/outcome cohorts, time-at-risk,
            and population eligibility rules.
        cdm: The OMOP CDM database to query.
        max_persons: Optional cap on randomly sampled target persons (mutually exclusive
            with ``max_outcomes``).
        max_outcomes: Optional cap on outcome-positive entries using prevalence-preserving
            subsampling (mutually exclusive with ``max_persons``).
        seed: Random seed for optional subsampling.
        cache: Optional directory for caching the extraction.

    Returns:
        A `PredictionData` with the full labelled population, attrition, and demographics,
        and an empty `CovariateData` (0 covariates), ready for `prognos.split`,
        `export_labels`, `export_splits`, and `import_predictions`.

    Raises:
        SpecError: If ``max_persons`` and ``max_outcomes`` are both set or arguments are
            invalid.
        CohortError: If a cohort is missing or empty.
        DataError: If nobody in the population has the outcome.
        DatabaseError: If a SQL statement fails.
    """
    expect(problem, Problem, function="extract_population", argument="problem")
    expect(cdm, CdmDatabase, function="extract_population", argument="cdm")
    if max_persons is not None:
        expect_count(max_persons, function="extract_population", argument="max_persons")
    if max_outcomes is not None:
        expect_count(max_outcomes, function="extract_population", argument="max_outcomes")
    if max_persons is not None and max_outcomes is not None:
        raise SpecError(
            message(
                "max_persons and max_outcomes cannot both be set.",
                "max_persons caps total people before labelling, whereas max_outcomes "
                "performs prevalence-preserving outcome-aware subsampling after labelling.",
                "Pass either max_persons or max_outcomes, not both.",
                {"max_persons": max_persons, "max_outcomes": max_outcomes},
            )
        )
    expect_count(seed, function="extract_population", argument="seed", minimum=0)
    return extract_with_cohorts(
        problem,
        cdm,
        Covariates([]),
        cohorts=None,
        max_persons=max_persons,
        max_outcomes=max_outcomes,
        seed=seed,
        cache=cache,
        allow_empty_covariates=True,
    )


def export_labels(
    source: PredictionData | DevelopmentResult | ValidationResult,
    path: str | os.PathLike[str],
    *,
    partition: Partition | None = None,
    prediction_time: PredictionTimePolicy = "auto",
    include_unused: bool = False,
    layout: LabelLayout = "auto",
    meds_dir: str | os.PathLike[str] | None = None,
    tuning_fold: int | None = 0,
    n_shards: int | None = None,
    on_missing_subjects: MissingSubjectsPolicy = "error",
) -> BridgeReport:
    """Export cohort entries and binary outcomes to MEDS ``LabelSchema`` Parquet file(s).

    Writes exact MEDS ``LabelSchema`` columns (``subject_id: int64``,
    ``prediction_time: timestamp[us]`` timezone-naive, ``boolean_value: bool``, all
    non-null), sorted by ``(subject_id, prediction_time)``, with Parquet schema metadata
    recording the ``prediction_time`` policy for lossless round-trip import.

    To export labels without extracting OMOP covariates, pass data extracted with
    `extract_population`.

    Args:
        source: Extracted `PredictionData`, `DevelopmentResult`, or local
            `ValidationResult`.
        path: Output file (when ``layout="single"`` and ``n_shards=None``) or output
            directory (when writing sharded, split, or ``meds_dir``-mirrored labels).
        partition: Optional `Partition` (defaults to ``source.partition`` when ``source``
            is a `DevelopmentResult`). Rows marked ``"unused"`` are excluded unless
            ``include_unused=True``.
        prediction_time: How OMOP DATE ``index_date`` maps to MEDS ``prediction_time``:
            ``"auto"`` (default) chooses ``"prior_day_end"`` (``(index_date - 1d)
            23:59:59.999999``) when covariate windows end on or before day ``-1`` (or no
            covariates were extracted), and ``"index_day_end"`` (``index_date
            23:59:59.999999``) when covariate windows include day 0 and
            ``time_at_risk`` does not start on day 0; if both include day 0, ``"auto"``
            raises `SpecError` to prevent silent day-0 leakage. Explicit options are
            ``"prior_day_end"``, ``"index_day_start"`` (``00:00:00``), ``"index_day_end"``,
            or a timezone-naive `datetime.time`.
        include_unused: When ``True``, keep rows labelled ``"unused"`` in ``partition``
            (only allowed with ``layout="single"`` or ``layout="match_meds"``).
        layout: Output layout:
            - ``"auto"``: ``"match_meds"`` if ``meds_dir`` is given; ``"single"`` if
              ``n_shards`` is given or ``path`` ends in ``.parquet`` or no partition is
              present; ``"by_split"`` otherwise.
            - ``"single"``: one Parquet file at ``path`` (or ``path/{0..n-1}.parquet``
              when ``n_shards`` is set).
            - ``"by_split"``: ``path/{train,tuning,held_out}/0.parquet`` (or multiple
              shards per split when ``n_shards`` is set).
            - ``"match_meds"``: mirrors every ``*.parquet`` shard path under
              ``meds_dir/data/`` (or ``meds_dir``), routing each ``subject_id`` to the
              exact same relative shard path as required by MEDS-Tab.
        meds_dir: Path to an existing MEDS dataset directory (root containing ``data/``
            or the ``data/`` directory itself) whose shard layout to mirror.
        tuning_fold: Which training fold maps to the MEDS ``"tuning"`` split (default
            ``0``; pass ``None`` to place all training folds into ``"train"``).
        n_shards: Optional number of subject-contiguous shards to write under
            ``layout="single"`` or ``layout="by_split"``.
        on_missing_subjects: When ``meds_dir`` is given, ``"error"`` (default) raises
            `DataError` if any cohort subject is absent from ``meds_dir``; ``"drop"``
            omits those rows and reports them in ``BridgeReport.dropped``.

    Returns:
        A `BridgeReport` detailing what was written and what was omitted.

    Raises:
        SpecError: On invalid arguments, conflicting layout options, or ambiguous day-0
            ``prediction_time="auto"``.
        DataError: On mismatched partition, duplicate ``(subject_id, prediction_time)``,
            empty output, invalid ``meds_dir``, or conflicting splits in ``meds_dir``.
    """
    import pyarrow as pa

    data, eff_partition = _unpack_data_and_partition(source, partition, function="export_labels")
    target = expect_path(path, function="export_labels", argument="path")
    if not isinstance(include_unused, bool):
        raise SpecError(
            message(
                "include_unused must be a boolean.",
                "It controls whether partition rows marked 'unused' are included in labels.",
                "Pass include_unused=False or include_unused=True.",
                include_unused,
            )
        )
    if layout not in ("auto", "single", "by_split", "match_meds"):
        raise SpecError(
            message(
                f"Unknown layout {layout!r}.",
                "layout selects how MEDS label Parquet files are organized on disk.",
                "Pass 'auto', 'single', 'by_split', or 'match_meds'.",
                layout,
            )
        )
    if on_missing_subjects not in ("error", "drop"):
        raise SpecError(
            message(
                f"Unknown on_missing_subjects policy {on_missing_subjects!r}.",
                "It controls what happens when a cohort subject is absent from meds_dir.",
                "Pass 'error' or 'drop'.",
                on_missing_subjects,
            )
        )
    meds_path = (
        None
        if meds_dir is None
        else expect_path(meds_dir, function="export_labels", argument="meds_dir")
    )
    if n_shards is not None:
        expect_count(n_shards, function="export_labels", argument="n_shards", minimum=1)

    resolved_layout: Literal["single", "by_split", "match_meds"]
    if layout == "auto":
        if meds_path is not None:
            resolved_layout = "match_meds"
        elif n_shards is not None:
            resolved_layout = "single"
        elif eff_partition is not None and target.suffix.lower() != ".parquet":
            resolved_layout = "by_split"
        else:
            resolved_layout = "single"
    else:
        resolved_layout = layout

    if resolved_layout == "match_meds" and meds_path is None:
        raise SpecError(
            message(
                "layout='match_meds' requires meds_dir.",
                "Mirroring MEDS data shards requires the path to the MEDS dataset.",
                "Pass meds_dir=..., or choose layout='single' or layout='by_split'.",
                layout,
            )
        )
    if resolved_layout != "match_meds" and meds_path is not None:
        raise SpecError(
            message(
                f"meds_dir cannot be combined with layout={layout!r}.",
                "meds_dir is only used when mirroring a MEDS dataset's shard layout.",
                "Use layout='auto' or layout='match_meds', or leave meds_dir=None.",
                {"layout": layout, "meds_dir": str(meds_path)},
            )
        )
    if resolved_layout == "match_meds" and n_shards is not None:
        raise SpecError(
            message(
                "n_shards cannot be combined with meds_dir / layout='match_meds'.",
                "Shard count and names are taken directly from meds_dir.",
                "Leave n_shards=None when passing meds_dir.",
                n_shards,
            )
        )
    if resolved_layout == "by_split" and eff_partition is None:
        raise SpecError(
            message(
                "layout='by_split' requires a partition.",
                "Splitting label files into train/, tuning/, and held_out/ needs a Partition.",
                "Pass partition=..., pass a DevelopmentResult, or use layout='single'.",
                layout,
            )
        )
    if resolved_layout == "by_split" and include_unused:
        raise SpecError(
            message(
                "include_unused=True cannot be used with layout='by_split'.",
                "MEDS split directories only define 'train', 'tuning', and 'held_out'.",
                "Leave include_unused=False, or use layout='single'.",
                include_unused,
            )
        )
    if resolved_layout == "single" and n_shards is not None and target.suffix.lower() == ".parquet":
        raise SpecError(
            message(
                "n_shards writes multiple Parquet files into a directory, not a single .parquet "
                "file.",
                f"Got path={str(target)!r} with n_shards={n_shards}.",
                "Pass a directory path without a .parquet suffix, or leave n_shards=None.",
                str(target),
            )
        )

    checked_tuning: int | None = None
    ptable: pa.Table | None = None
    if eff_partition is not None:
        ptable = _check_partition_matches_data(eff_partition, data)
        if resolved_layout in ("by_split", "match_meds"):
            checked_tuning = _validate_tuning_fold(
                tuning_fold, eff_partition.n_folds, function="export_labels"
            )

    resolved_policy, dropped = _resolve_time_policy(
        prediction_time, data, function="export_labels", warn_day_zero=True
    )

    pop = data.population
    if pop.num_rows == 0:
        raise DataError(
            message(
                "Cannot export MEDS labels from an empty population.",
                "The extracted PredictionData has 0 rows.",
                "Check the target cohort and Problem eligibility rules.",
                0,
            )
        )
    if pop.column("index_date").null_count:
        raise DataError(
            message(
                "Population contains null index_date values.",
                "MEDS prediction_time must be non-null for every row.",
                "Ensure every cohort row has a valid index_date.",
                pop.column("index_date").null_count,
            )
        )
    if pop.column("outcome").null_count:
        raise DataError(
            message(
                "Population contains null outcome values.",
                "MEDS boolean_value must be non-null for every label row.",
                "Ensure outcomes are populated before exporting MEDS labels.",
                pop.column("outcome").null_count,
            )
        )

    row_ids = np.asarray(pop.column("row_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    subject_ids = np.asarray(pop.column("person_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    index_days = np.asarray(
        pop.column("index_date").cast(pa.int32()).to_numpy(zero_copy_only=False), dtype=np.int64
    )
    outcomes = np.asarray(pop.column("outcome").to_numpy(zero_copy_only=False), dtype=bool)
    follow_up_complete = (
        np.asarray(pop.column("follow_up_complete").to_numpy(zero_copy_only=False), dtype=bool)
        if "follow_up_complete" in pop.column_names
        else np.ones(pop.num_rows, dtype=bool)
    )

    row_splits: list[MedSplit | None] | None = None
    n_unused_dropped = 0
    if ptable is not None:
        part_by_row = _row_part_map(ptable)
        parts_aligned = [part_by_row[int(rid)] for rid in row_ids.tolist()]
        keep_mask = np.asarray(
            [True if include_unused else (p != "unused") for p in parts_aligned],
            dtype=bool,
        )
        n_unused_dropped = int(np.count_nonzero(~keep_mask))
        if n_unused_dropped:
            dropped.append(
                f"Excluded {n_unused_dropped} partition rows marked 'unused' "
                "(pass include_unused=True to keep them)."
            )
        subject_ids = subject_ids[keep_mask]
        index_days = index_days[keep_mask]
        outcomes = outcomes[keep_mask]
        follow_up_complete = follow_up_complete[keep_mask]
        if resolved_layout in ("by_split", "match_meds"):
            row_splits = [
                _part_to_meds_split(p, checked_tuning)
                for p, keep in zip(parts_aligned, keep_mask.tolist(), strict=True)
                if keep
            ]

    if subject_ids.size == 0:
        raise DataError(
            message(
                "No label rows remain to export after filtering.",
                "All rows were marked 'unused' in the partition.",
                "Check the split settings or pass include_unused=True.",
                0,
            )
        )

    _check_unique_keys(subject_ids, index_days, what="Exported population")

    pred_us = (index_days + resolved_policy.day_offset) * _US_PER_DAY + (
        resolved_policy.time_of_day_us
    )
    metadata: dict[bytes | str, bytes | str] = {
        _META_SCHEMA: b"meds.label_schema",
        _META_POLICY: resolved_policy.name.encode("utf-8"),
        _META_DAY_OFFSET: str(resolved_policy.day_offset).encode("utf-8"),
        _META_TIME_OF_DAY: _us_to_time_str(resolved_policy.time_of_day_us).encode("utf-8"),
        _META_PROBLEM_HASH: spec_hash(data.problem).encode("utf-8"),
        _META_VERSION: prognos_version().encode("utf-8"),
    }
    schema = _label_schema(metadata)

    transferred: list[str] = []
    if resolved_layout == "single":
        if n_shards is None:
            if target.exists() and target.is_dir():
                raise DataError(
                    message(
                        f"Output path {str(target)!r} is an existing directory.",
                        "layout='single' without n_shards writes a single Parquet file.",
                        "Pass a .parquet file path (for example labels.parquet), or pass "
                        "n_shards= to write shard files into the directory.",
                        str(target),
                    )
                )
            table = _build_label_table(subject_ids, pred_us, outcomes, schema)
            _write_parquet(table, target)
            n_subjects = int(np.unique(subject_ids).size)
            transferred.append(
                f"Wrote {table.num_rows} MEDS label rows ({n_subjects} subjects) to {target}"
            )
        else:
            if target.exists() and not target.is_dir():
                raise DataError(
                    message(
                        f"Output path {str(target)!r} is an existing file, not a directory.",
                        f"Writing {n_shards} shards requires a directory path.",
                        "Pass a directory path for sharded label output.",
                        str(target),
                    )
                )
            shard_idx = _assign_subject_shards(subject_ids, n_shards)
            non_empty = 0
            for s in range(n_shards):
                mask = shard_idx == s
                if bool(np.any(mask)):
                    non_empty += 1
                table = _build_label_table(subject_ids[mask], pred_us[mask], outcomes[mask], schema)
                _write_parquet(table, target / f"{s}.parquet")
            n_subjects = int(np.unique(subject_ids).size)
            transferred.append(
                f"Wrote {subject_ids.size} MEDS label rows ({n_subjects} subjects) across "
                f"{n_shards} subject-contiguous shards ({non_empty} non-empty) in {target}"
            )
    elif resolved_layout == "by_split":
        if target.exists() and not target.is_dir():
            raise DataError(
                message(
                    f"Output path {str(target)!r} is an existing file, not a directory.",
                    "layout='by_split' writes <split>/*.parquet subdirectories.",
                    "Pass a directory path without a .parquet suffix.",
                    str(target),
                )
            )
        assert row_splits is not None
        per_split_counts: list[str] = []
        total_files = 0
        shards_per_split = 1 if n_shards is None else n_shards
        for split_name in _VALID_MEDS_SPLITS:
            mask = np.asarray([sp == split_name for sp in row_splits], dtype=bool)
            if not bool(np.any(mask)):
                continue
            sub_ids = subject_ids[mask]
            sub_us = pred_us[mask]
            sub_out = outcomes[mask]
            if shards_per_split == 1:
                table = _build_label_table(sub_ids, sub_us, sub_out, schema)
                _write_parquet(table, target / split_name / "0.parquet")
                total_files += 1
            else:
                shard_idx = _assign_subject_shards(sub_ids, shards_per_split)
                for s in range(shards_per_split):
                    sm = shard_idx == s
                    table = _build_label_table(sub_ids[sm], sub_us[sm], sub_out[sm], schema)
                    _write_parquet(table, target / split_name / f"{s}.parquet")
                    total_files += 1
            per_split_counts.append(
                f"{split_name}={sub_ids.size} rows ({int(np.unique(sub_ids).size)} subjects)"
            )
        transferred.append(
            f"Wrote {subject_ids.size} MEDS label rows across {total_files} split Parquet "
            f"file(s) in {target} ({', '.join(per_split_counts)})"
        )
    else:
        assert meds_path is not None
        if target.exists() and not target.is_dir():
            raise DataError(
                message(
                    f"Output path {str(target)!r} is an existing file, not a directory.",
                    "layout='match_meds' writes mirrored shard Parquet files into a directory.",
                    "Pass a directory path for mirrored label output.",
                    str(target),
                )
            )
        data_root, shards = _discover_meds_shards(meds_path)
        subject_to_shard = _index_meds_shards(data_root, shards)

        mapped_shards: list[Path | None] = [
            subject_to_shard.get(int(sid)) for sid in subject_ids.tolist()
        ]
        missing_mask = np.asarray([p is None for p in mapped_shards], dtype=bool)
        n_missing_rows = int(np.count_nonzero(missing_mask))
        if n_missing_rows:
            missing_subjects = np.unique(subject_ids[missing_mask])
            if on_missing_subjects == "error":
                raise DataError(
                    message(
                        f"{missing_subjects.size} cohort subject(s) ({n_missing_rows} rows) were "
                        f"not found in meds_dir ({data_root}).",
                        "Every exported label subject must map to a shard in meds_dir.",
                        "Verify that meds_dir matches this OMOP database, or pass "
                        "on_missing_subjects='drop' to omit absent subjects.",
                        missing_subjects[:5].tolist(),
                    )
                )
            dropped.append(
                f"Omitted {n_missing_rows} label rows ({missing_subjects.size} subjects) absent "
                f"from meds_dir ({data_root})."
            )
        kept_indices = np.flatnonzero(~missing_mask)
        if kept_indices.size == 0:
            raise DataError(
                message(
                    f"None of the cohort subjects were found in meds_dir ({data_root}).",
                    "No label rows could be matched to any MEDS shard.",
                    "Check that meds_dir was built from the same OMOP person_id space.",
                    str(data_root),
                )
            )
        if row_splits is not None:
            mismatched_subjects: set[int] = set()
            for idx in kept_indices.tolist():
                rel = mapped_shards[idx]
                expected_split = row_splits[idx]
                if (
                    rel is not None
                    and expected_split is not None
                    and len(rel.parts) >= 2
                    and rel.parts[0] in _VALID_MEDS_SPLITS
                    and rel.parts[0] != expected_split
                ):
                    mismatched_subjects.add(int(subject_ids[idx]))
            if mismatched_subjects:
                raise DataError(
                    message(
                        f"{len(mismatched_subjects)} subject(s) have conflicting splits between "
                        "partition and meds_dir shard paths.",
                        "meds_dir shards sit under split directories (train/tuning/held_out) that "
                        "do not match the provided partition.",
                        "Re-shard the MEDS dataset with splits from export_splits(partition, ...), "
                        "or omit partition= if meds_dir defines its own splits.",
                        sorted(mismatched_subjects)[:5],
                    )
                )

        rows_by_shard: dict[Path, list[int]] = {rel: [] for rel in shards}
        for idx in kept_indices.tolist():
            rel = mapped_shards[idx]
            assert rel is not None
            rows_by_shard[rel].append(idx)

        non_empty = 0
        for rel in shards:
            idxs = rows_by_shard[rel]
            if idxs:
                non_empty += 1
                arr = np.asarray(idxs, dtype=np.intp)
                table = _build_label_table(subject_ids[arr], pred_us[arr], outcomes[arr], schema)
            else:
                table = schema.empty_table()
            _write_parquet(table, target / rel)

        written_subjects = int(np.unique(subject_ids[kept_indices]).size)
        transferred.append(
            f"Wrote {kept_indices.size} MEDS label rows ({written_subjects} subjects) across "
            f"{len(shards)} mirrored shards ({non_empty} non-empty) in {target}"
        )
        follow_up_complete = follow_up_complete[kept_indices]

    transferred.append(
        f"Aligned prediction_time with policy {resolved_policy.name!r} "
        f"(day_offset={resolved_policy.day_offset}, "
        f"time={_us_to_time_str(resolved_policy.time_of_day_us)})"
    )

    n_incomplete = int(np.count_nonzero(~follow_up_complete))
    if n_incomplete > 0:
        dropped.append(
            f"Censoring / days_at_risk omitted: meds.LabelSchema stores binary boolean_value only "
            f"({n_incomplete} exported rows have incomplete follow-up)."
        )
    dropped.append(
        "Population metadata (row_id, days_at_risk, age, sex) and OMOP covariates are not stored "
        "in meds.LabelSchema; prognos re-attaches them automatically on import_predictions()."
    )
    return BridgeReport(transferred=tuple(transferred), dropped=tuple(dropped))


def export_splits(
    source: Partition | DevelopmentResult | PredictionData | ValidationResult,
    path: str | os.PathLike[str],
    *,
    tuning_fold: int | None = 0,
    default_split: MedSplit = "held_out",
) -> BridgeReport:
    """Export person-level split assignments to MEDS ``SubjectSplitSchema`` Parquet.

    Writes ``subject_id: int64`` and ``split: string`` (``"train"``, ``"tuning"``,
    ``"held_out"``), one row per active subject, sorted by ``subject_id``.

    Args:
        source: A `Partition` or `DevelopmentResult` (mapping ``test -> "held_out"``,
            ``fold_<tuning_fold> -> "tuning"``, remaining folds -> ``"train"``, and
            omitting subjects whose entries are all ``"unused"``), OR a `PredictionData`
            / `ValidationResult` without a partition (assigning all unique subjects to
            ``default_split``, useful for external validation datasets).
        path: Output Parquet file path (for example
            ``"meds_dir/metadata/subject_splits.parquet"``). Missing parent directories
            are created automatically.
        tuning_fold: Which training fold maps to ``"tuning"`` when exporting a
            `Partition` or `DevelopmentResult` (default ``0``; ``None`` maps every
            training fold to ``"train"``).
        default_split: Split name assigned to all subjects when ``source`` is a
            `PredictionData` or `ValidationResult` (default ``"held_out"``).

    Returns:
        A `BridgeReport` describing the exported splits and any omitted unused subjects.

    Raises:
        SpecError: On invalid arguments, out-of-range ``tuning_fold``, or invalid
            ``default_split``.
        DataError: If ``path`` is an existing directory, the source has no active
            subjects, or a subject appears in conflicting active splits.
    """
    import pyarrow as pa

    expect(
        source,
        (Partition, DevelopmentResult, PredictionData, ValidationResult),
        function="export_splits",
        argument="source",
    )
    target = expect_path(path, function="export_splits", argument="path")
    if target.exists() and target.is_dir():
        raise DataError(
            message(
                f"Output path {str(target)!r} is an existing directory.",
                "export_splits writes a single Parquet file (meds.SubjectSplitSchema).",
                "Pass a file path such as metadata/subject_splits.parquet.",
                str(target),
            )
        )
    if default_split not in _VALID_MEDS_SPLITS:
        raise SpecError(
            message(
                f"Unknown default_split {default_split!r}.",
                "MEDS subject splits use 'train', 'tuning', or 'held_out'.",
                "Pass default_split='held_out', 'train', or 'tuning'.",
                default_split,
            )
        )

    transferred: list[str] = []
    dropped: list[str] = []

    if isinstance(source, (Partition, DevelopmentResult)):
        part = source if isinstance(source, Partition) else source.partition
        subject_ids, splits, n_unused_only = _extract_subject_splits_from_partition(
            part, tuning_fold=tuning_fold, function="export_splits"
        )
        if subject_ids.size == 0:
            raise DataError(
                message(
                    "Partition has no active subjects to export.",
                    "Every row in the partition is marked 'unused'.",
                    "Provide a partition with at least one train or test subject.",
                    0,
                )
            )
        if n_unused_only:
            dropped.append(
                f"Omitted {n_unused_only} subject(s) whose entries were all marked 'unused'."
            )
        if part.n_folds > 2 and tuning_fold is not None:
            dropped.append(
                f"Collapsed {part.n_folds - 1} training folds into a single MEDS 'train' split "
                f"(fold_{tuning_fold} -> 'tuning'); use export_cv_splits() for per-fold CV."
            )
        elif tuning_fold is None and part.n_folds > 1:
            dropped.append(
                f"Collapsed all {part.n_folds} training folds into 'train' (tuning_fold=None)."
            )
    else:
        data = source if isinstance(source, PredictionData) else source.data
        pop = data.population
        if pop.num_rows == 0:
            raise DataError(
                message(
                    "Cannot export MEDS splits from an empty population.",
                    "The population has 0 rows.",
                    "Check the target cohort and Problem eligibility rules.",
                    0,
                )
            )
        subject_ids = np.unique(
            np.asarray(pop.column("person_id").to_numpy(zero_copy_only=False), dtype=np.int64)
        )
        splits = [default_split] * int(subject_ids.size)

    metadata: dict[bytes | str, bytes | str] = {
        _META_SCHEMA: b"meds.subject_split_schema",
        _META_VERSION: prognos_version().encode("utf-8"),
    }
    schema = _split_schema(metadata)
    table = pa.table(
        [
            pa.array(subject_ids, type=pa.int64()),
            pa.array(splits, type=pa.string()),
        ],
        schema=schema,
    )
    _write_parquet(table, target)

    counts = {name: splits.count(name) for name in _VALID_MEDS_SPLITS if name in splits}
    summary = ", ".join(f"{k}={v}" for k, v in counts.items())
    transferred.append(f"Wrote {table.num_rows} MEDS subject split rows to {target} ({summary})")
    return BridgeReport(transferred=tuple(transferred), dropped=tuple(dropped))


def export_cv_splits(
    source: Partition | DevelopmentResult,
    path: str | os.PathLike[str],
) -> BridgeReport:
    """Export one MEDS ``subject_splits.parquet`` per cross-validation fold.

    For a K-fold `Partition` (``K >= 2``), writes ``path/fold_<i>/subject_splits.parquet``
    for ``i = 0 .. K-1`` where ``fold_<i>`` is assigned to ``"tuning"``, the remaining
    ``K - 1`` folds to ``"train"``, and ``test`` to ``"held_out"``.

    Args:
        source: A `Partition` or `DevelopmentResult` with at least 2 cross-validation folds.
        path: Output directory in which ``fold_<i>/subject_splits.parquet`` files are written.

    Returns:
        A `BridgeReport` summarizing the exported fold split files.

    Raises:
        SpecError: If ``source`` has fewer than 2 folds.
        DataError: If ``path`` is an existing regular file.
    """
    expect(source, (Partition, DevelopmentResult), function="export_cv_splits", argument="source")
    target = expect_path(path, function="export_cv_splits", argument="path")
    if target.exists() and not target.is_dir():
        raise DataError(
            message(
                f"Output path {str(target)!r} is an existing file, not a directory.",
                "export_cv_splits writes fold_<i>/subject_splits.parquet subdirectories.",
                "Pass a directory path.",
                str(target),
            )
        )
    part = source if isinstance(source, Partition) else source.partition
    if part.n_folds < 2:
        raise SpecError(
            message(
                f"export_cv_splits requires at least 2 folds, got {part.n_folds}.",
                "Each fold file holds out one fold as 'tuning' and the rest as 'train'.",
                "Split with folds >= 2, or use export_splits(..., tuning_fold=None).",
                part.n_folds,
            )
        )

    transferred: list[str] = []
    dropped_set: list[str] = []
    for k in range(part.n_folds):
        fold_path = target / f"fold_{k}" / "subject_splits.parquet"
        rep = export_splits(part, fold_path, tuning_fold=k)
        transferred.extend(rep.transferred)
        for note in rep.dropped:
            if "Collapsed" not in note and note not in dropped_set:
                dropped_set.append(note)
    return BridgeReport(transferred=tuple(transferred), dropped=tuple(dropped_set))


def _read_prediction_parquets(
    path: Path,
    probability_column: str,
) -> tuple[pa.Table, _ResolvedTimePolicy | None, list[str], int]:
    """Read one or more MEDS prediction Parquet files and return combined columns + metadata."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not path.exists():
        raise DataError(
            message(
                f"Prediction path does not exist: {path}",
                "import_predictions reads a MEDS prediction Parquet file or directory of shards.",
                "Pass an existing .parquet file or directory containing .parquet files.",
                str(path),
            )
        )
    if path.is_dir():
        files = sorted(p for p in path.rglob("*.parquet") if p.is_file())
        if not files:
            raise DataError(
                message(
                    f"No .parquet files found under {path}.",
                    "import_predictions expects at least one Parquet file.",
                    "Check the directory written by your MEDS model.",
                    str(path),
                )
            )
    else:
        files = [path]

    required = ("subject_id", "prediction_time", probability_column)
    tables: list[pa.Table] = []
    meta_policies: set[tuple[str, int, str]] = set()
    extra_cols_seen: set[str] = set()
    has_boolean_flags: list[bool] = []

    for f in files:
        tbl = pq.read_table(f)
        missing = [c for c in required if c not in tbl.column_names]
        if missing:
            raise DataError(
                message(
                    f"MEDS prediction file {f.name!r} lacks required columns: {missing}.",
                    f"Expected at least {list(required)}.",
                    "Check the prediction output schema or pass probability_column=...",
                    missing,
                )
            )
        meta = tbl.schema.metadata or {}
        if _META_POLICY in meta and _META_DAY_OFFSET in meta and _META_TIME_OF_DAY in meta:
            meta_policies.add(
                (
                    meta[_META_POLICY].decode("utf-8"),
                    int(meta[_META_DAY_OFFSET].decode("utf-8")),
                    meta[_META_TIME_OF_DAY].decode("utf-8"),
                )
            )
        keep_cols = ["subject_id", "prediction_time", probability_column]
        has_bool = "boolean_value" in tbl.column_names
        has_boolean_flags.append(has_bool)
        if has_bool:
            keep_cols.append("boolean_value")
        for col in tbl.column_names:
            if col not in keep_cols:
                extra_cols_seen.add(col)
        if tbl.num_rows > 0:
            tables.append(tbl.select(keep_cols))

    if len(meta_policies) > 1:
        raise DataError(
            message(
                "Prediction Parquet shards disagree on prognos.meds.prediction_time_policy "
                "metadata.",
                f"Observed policies: {sorted(meta_policies)}.",
                "Ensure all shards come from the same label export, or pass prediction_time= "
                "explicitly.",
                sorted(meta_policies),
            )
        )
    if not tables:
        raise DataError(
            message(
                f"Prediction Parquet input at {path} contains 0 rows.",
                "At least one predicted row is required.",
                "Check that the MEDS model wrote predictions for this split.",
                str(path),
            )
        )

    any_bool = any(has_boolean_flags)
    if any_bool and not all(has_boolean_flags):
        normalized: list[pa.Table] = []
        for tbl in tables:
            if "boolean_value" not in tbl.column_names:
                tbl = tbl.append_column("boolean_value", pa.nulls(tbl.num_rows, type=pa.bool_()))
            normalized.append(tbl)
        tables = normalized

    combined = pa.concat_tables(tables, promote_options="permissive")
    meta_policy: _ResolvedTimePolicy | None = None
    if meta_policies:
        pname, offset, tod_str = next(iter(meta_policies))
        t_parsed = datetime.time.fromisoformat(tod_str)
        meta_policy = _ResolvedTimePolicy(
            name=pname,
            day_offset=offset,
            time_of_day=t_parsed,
            time_of_day_us=_time_to_us(t_parsed),
        )
    return combined, meta_policy, sorted(extra_cols_seen), len(files)


def _timestamp_column_to_us(col: pa.ChunkedArray[Any]) -> NDArray[np.int64]:
    import pyarrow as pa

    if col.null_count:
        raise DataError(
            message(
                "MEDS prediction column 'prediction_time' contains null values.",
                "Every prediction row must have a non-null prediction_time.",
                "Remove or fix null prediction_time rows.",
                col.null_count,
            )
        )
    dtype = col.type
    if not pa.types.is_timestamp(dtype):
        raise DataError(
            message(
                f"MEDS prediction column 'prediction_time' must be a timestamp, got {dtype}.",
                "MEDS requires timezone-naive timestamp[us] prediction_time.",
                "Cast prediction_time to timestamp[us] before importing.",
                str(dtype),
            )
        )
    if dtype.tz is not None:
        raise DataError(
            message(
                f"MEDS prediction column 'prediction_time' is timezone-aware ({dtype}).",
                "MEDS prediction_time must be timezone-naive so dates align unambiguously with "
                "OMOP DATE index dates.",
                "Strip timezone awareness (convert to local naive timestamp[us]) before importing.",
                str(dtype),
            )
        )
    if dtype.unit == "ns":
        ns = np.asarray(col.cast(pa.int64()).to_numpy(zero_copy_only=False), dtype=np.int64)
        return np.floor_divide(ns, 1000)
    us_col = col if dtype.unit == "us" else col.cast(pa.timestamp("us"))
    return np.asarray(us_col.cast(pa.int64()).to_numpy(zero_copy_only=False), dtype=np.int64)


def _check_auto_time_of_day(
    tod_us: NDArray[np.int64],
    resolved: _ResolvedTimePolicy,
) -> None:
    """Reject contradictory timestamp time-of-day when inferring ``prediction_time='auto'``."""
    unique_tod = np.unique(tod_us)
    if resolved.name in ("prior_day_end", "index_day_end"):
        allowed = {_END_OF_DAY_US, _END_OF_DAY_SEC_US}
        if not all(int(u) in allowed for u in unique_tod.tolist()):
            observed = [_us_to_time_str(int(u)) for u in unique_tod[:3].tolist()]
            hint = (
                "Pass prediction_time='index_day_start' explicitly."
                if unique_tod.size == 1 and int(unique_tod[0]) == 0
                else "Pass prediction_time= explicitly to match the timestamps in this file."
            )
            raise DataError(
                message(
                    f"Prediction timestamps ({', '.join(observed)}) do not match the inferred "
                    f"policy {resolved.name!r} (23:59:59.999999).",
                    "Without prognos metadata in the prediction file, prediction_time='auto' "
                    "refuses to guess when observed timestamps contradict the default cutoff.",
                    hint,
                    observed,
                )
            )


def _resolve_reference_rows(
    reference: PredictionData | DevelopmentResult | ValidationResult,
    rows: Sequence[int] | NDArray[np.integer[Any]] | None,
    *,
    label: Label,
) -> tuple[PredictionData, NDArray[np.int64] | None, str | None]:
    expect(
        reference,
        (PredictionData, DevelopmentResult, ValidationResult),
        function="import_predictions",
        argument="reference",
    )
    if isinstance(reference, PredictionData):
        data = reference
        default_note = None
        selected_rows: NDArray[np.int64] | None = None
    elif isinstance(reference, ValidationResult):
        data = reference.data
        default_note = None
        selected_rows = None
    else:
        data = reference.data
        if rows is None and label == "test":
            selected_rows = np.asarray(reference.partition.test, dtype=np.int64)
            default_note = "DevelopmentResult.partition.test"
        elif rows is None and label in ("train", "cv"):
            selected_rows = np.asarray(reference.partition.train, dtype=np.int64)
            default_note = "DevelopmentResult.partition.train"
        else:
            selected_rows = None
            default_note = None

    if rows is not None:
        if isinstance(rows, Partition):
            raise SpecError(
                message(
                    "rows must be a sequence or array of row_id integers, not a Partition.",
                    "A Partition holds train, test, and fold row_ids separately.",
                    "Pass partition.test, partition.train, or partition.fold(k).",
                    repr(rows),
                )
            )
        if isinstance(rows, (str, bytes)):
            raise SpecError(
                message(
                    "rows must be a sequence or array of row_id integers.",
                    "Pass row_id integers selecting which rows of reference to match.",
                    "Pass partition.test or a list/array of integer row_ids.",
                    rows,
                )
            )
        raw = np.asarray(rows)
        if raw.ndim != 1 or (
            raw.size > 0 and (raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer))
        ):
            raise SpecError(
                message(
                    "rows must be a 1D sequence or integer array of row_id values.",
                    "Each entry selects one row of reference.population by its integer row_id.",
                    "Pass partition.test or a 1D array/list of integer row_ids.",
                    (raw.shape, str(raw.dtype)),
                )
            )
        selected_rows = raw.astype(np.int64, copy=False)
        if selected_rows.size != np.unique(selected_rows).size:
            raise DataError(
                message(
                    "rows contains duplicate row_id values.",
                    "Each cohort entry can appear at most once.",
                    "Pass unique row_id integers (for example partition.test).",
                    int(selected_rows.size - np.unique(selected_rows).size),
                )
            )
        default_note = None
    return data, selected_rows, default_note


def _subset_positions(population: pa.Table, rows: NDArray[np.int64] | None) -> NDArray[np.int64]:
    pop_rids = np.asarray(
        population.column("row_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    if rows is None:
        return np.arange(pop_rids.size, dtype=np.int64)
    if rows.size == 0:
        raise DataError(
            message(
                "rows is empty; cannot import predictions for 0 rows.",
                "At least one target row is required to construct Predictions.",
                "Pass a non-empty row subset (such as partition.test).",
                0,
            )
        )
    order = np.argsort(pop_rids)
    sorted_rids = pop_rids[order]
    idx = np.searchsorted(sorted_rids, rows)
    valid = (idx < sorted_rids.size) & (
        sorted_rids[np.minimum(idx, max(sorted_rids.size - 1, 0))] == rows
    )
    if not bool(np.all(valid)):
        missing = rows[~valid][:5].tolist()
        raise DataError(
            message(
                f"{int(np.count_nonzero(~valid))} requested row_id(s) do not exist in reference.",
                "Every row_id in rows must come from reference.population.",
                "Pass row_ids from a Partition created on this exact PredictionData.",
                missing,
            )
        )
    return order[idx].astype(np.int64, copy=False)


def _match_in_sorted(
    sorted_keys: NDArray[Any],
    query_keys: NDArray[Any],
) -> tuple[NDArray[np.bool_], NDArray[np.intp]]:
    if sorted_keys.size == 0:
        return np.zeros(query_keys.size, dtype=bool), np.zeros(query_keys.size, dtype=np.intp)
    idx = np.searchsorted(sorted_keys, query_keys)
    clipped = np.minimum(idx, sorted_keys.size - 1)
    matched = (idx < sorted_keys.size) & (sorted_keys[clipped] == query_keys)
    return matched, idx.astype(np.intp, copy=False)


def import_predictions(
    path: str | os.PathLike[str],
    reference: PredictionData | DevelopmentResult | ValidationResult,
    *,
    rows: Sequence[int] | NDArray[np.integer[Any]] | None = None,
    label: Label = "test",
    prediction_time: PredictionTimePolicy = "auto",
    probability_column: str = "predicted_boolean_probability",
    allow_subset: bool = False,
) -> tuple[Predictions, BridgeReport]:
    """Import MEDS binary prediction Parquet file(s) into `prognos.Predictions`.

    Reads a single Parquet file or directory of sharded Parquet files (such as MEDS-Tab
    or MEDS-DEV prediction outputs), inverts ``prediction_time`` back to OMOP
    ``index_date``, verifies ``boolean_value`` agreement when present, and re-attaches
    ``row_id``, ``days_at_risk``, ``age``, ``sex`` (and optional ``race``, ``ethnicity``)
    from ``reference`` so the imported predictions work identically with
    `prognos.evaluate`, `prognos.recalibrate`, subgroup audits, and `Evaluation.report`.

    Args:
        path: Path to a prediction ``.parquet`` file or directory containing ``.parquet``
            shards (searched recursively).
        reference: The `PredictionData`, `DevelopmentResult`, or `ValidationResult` whose
            population the MEDS labels were exported from. When ``reference`` is a
            `DevelopmentResult` and ``rows=None``, defaults to ``reference.partition.test``
            for ``label="test"`` and ``reference.partition.train`` for
            ``label in ("train", "cv")``.
        rows: Optional 1D sequence/array of ``row_id`` integers (for example
            ``partition.test``) selecting which rows of ``reference`` to match. Extra
            prediction rows belonging to other rows of ``reference`` outside ``rows`` are
            filtered out and noted in ``BridgeReport.dropped``.
        label: Prediction label attached to the returned `Predictions` (default ``"test"``).
        prediction_time: Timestamp convention used when exporting the labels. ``"auto"``
            uses Parquet schema metadata written by `export_labels` when preserved;
            otherwise it infers the same default policy as `export_labels` from
            ``reference`` and checks that the file's timestamps agree.
        probability_column: Name of the predicted probability column (default
            ``"predicted_boolean_probability"``).
        allow_subset: When ``False`` (default), every requested row of ``reference`` must
            have a prediction. Set ``True`` to allow evaluating a non-empty matched subset
            (missing reference rows are reported in ``BridgeReport.dropped``).

    Returns:
        ``(predictions, report)`` where ``predictions`` is a binary `Predictions` object
        and ``report`` is a `BridgeReport`.

    Raises:
        SpecError: On invalid arguments or unknown ``label`` / ``prediction_time``.
        DataError: On missing files/columns, null or out-of-range probabilities, duplicate
            predictions, mismatched ``boolean_value``, unknown subjects/dates, or missing
            reference rows (when ``allow_subset=False``).
    """
    import pyarrow as pa

    target = expect_path(path, function="import_predictions", argument="path")
    if label not in _VALID_LABELS:
        raise SpecError(
            message(
                f"Unknown label {label!r}.",
                "The label identifies which rows the imported predictions represent.",
                f"Pass one of {list(_VALID_LABELS)}.",
                label,
            )
        )
    if not isinstance(probability_column, str) or not probability_column:
        raise SpecError(
            message(
                "probability_column must be a non-empty column name string.",
                "It names the Parquet column holding predicted probabilities in [0, 1].",
                "Pass probability_column='predicted_boolean_probability' or your column name.",
                probability_column,
            )
        )
    if not isinstance(allow_subset, bool):
        raise SpecError(
            message(
                "allow_subset must be a boolean.",
                "It controls whether reference rows without predictions are tolerated.",
                "Pass allow_subset=False or allow_subset=True.",
                allow_subset,
            )
        )

    data, selected_rows, default_rows_note = _resolve_reference_rows(reference, rows, label=label)
    table, meta_policy, extra_cols, n_files = _read_prediction_parquets(target, probability_column)

    subj_col = table.column("subject_id")
    if subj_col.null_count or not pa.types.is_integer(subj_col.type):
        raise DataError(
            message(
                "MEDS prediction column 'subject_id' must be non-null integers.",
                f"Got type {subj_col.type} with {subj_col.null_count} null(s).",
                "Ensure subject_id is non-null int64.",
                str(subj_col.type),
            )
        )
    pred_subjects = np.asarray(subj_col.to_numpy(zero_copy_only=False), dtype=np.int64)
    pred_us = _timestamp_column_to_us(table.column("prediction_time"))

    prob_col = table.column(probability_column)
    if prob_col.null_count or not (
        pa.types.is_floating(prob_col.type) or pa.types.is_integer(prob_col.type)
    ):
        raise DataError(
            message(
                f"MEDS prediction column {probability_column!r} must be non-null numbers.",
                f"Got type {prob_col.type} with {prob_col.null_count} null(s).",
                "Pass finite probabilities in [0, 1].",
                str(prob_col.type),
            )
        )
    probs = np.asarray(prob_col.cast(pa.float64()).to_numpy(zero_copy_only=False), dtype=np.float64)
    bad_probs = ~np.isfinite(probs) | (probs < 0.0) | (probs > 1.0)
    if bool(np.any(bad_probs)):
        raise DataError(
            message(
                f"MEDS prediction column {probability_column!r} has values outside [0, 1].",
                f"Found {int(np.count_nonzero(bad_probs))} NaN, infinite, or out-of-range "
                "value(s).",
                "Ensure the column holds calibrated or uncalibrated probabilities in [0, 1], "
                "not logits.",
                int(np.count_nonzero(bad_probs)),
            )
        )

    pred_bool: NDArray[np.bool_] | None = None
    if "boolean_value" in table.column_names and label != "new":
        bcol = table.column("boolean_value")
        if bcol.null_count:
            raise DataError(
                message(
                    "MEDS prediction column 'boolean_value' contains null values.",
                    "When present on labelled predictions, boolean_value is verified against "
                    "reference outcomes.",
                    "Fill boolean_value or omit the column before importing.",
                    bcol.null_count,
                )
            )
        if not pa.types.is_boolean(bcol.type):
            arr = np.asarray(bcol.to_numpy(zero_copy_only=False))
            if not bool(np.isin(arr, (0, 1)).all()):
                raise DataError(
                    message(
                        "MEDS prediction column 'boolean_value' is not boolean or 0/1.",
                        f"Got column type {bcol.type}.",
                        "Provide boolean outcomes in boolean_value.",
                        str(bcol.type),
                    )
                )
            pred_bool = np.asarray(arr != 0, dtype=bool)
        else:
            pred_bool = np.asarray(bcol.to_numpy(zero_copy_only=False), dtype=bool)

    pred_days = np.floor_divide(pred_us, _US_PER_DAY)
    pred_tod_us = np.remainder(pred_us, _US_PER_DAY)

    policy_source: str
    if prediction_time != "auto":
        resolved_policy = _policy_from_explicit(prediction_time, function="import_predictions")
        policy_source = "explicit"
    elif meta_policy is not None:
        resolved_policy = meta_policy
        policy_source = "parquet metadata"
    else:
        resolved_policy, _ = _resolve_time_policy(
            "auto", data, function="import_predictions", warn_day_zero=False
        )
        _check_auto_time_of_day(pred_tod_us, resolved_policy)
        policy_source = "inferred from reference"

    pred_index_days = pred_days - resolved_policy.day_offset
    _check_unique_keys(pred_subjects, pred_index_days, what="MEDS predictions")

    pop = data.population
    all_subjects = np.asarray(
        pop.column("person_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    all_days = np.asarray(
        pop.column("index_date").cast(pa.int32()).to_numpy(zero_copy_only=False), dtype=np.int64
    )
    all_outcomes = np.asarray(pop.column("outcome").to_numpy(zero_copy_only=False), dtype=bool)
    all_dar = np.asarray(pop.column("days_at_risk").to_numpy(zero_copy_only=False), dtype=np.int64)

    target_positions = _subset_positions(pop, selected_rows)
    ref_subjects = all_subjects[target_positions]
    ref_days = all_days[target_positions]
    _check_unique_keys(ref_subjects, ref_days, what="Reference population")

    ref_keys = _make_keys(ref_subjects, ref_days)
    ref_order = np.argsort(ref_keys)
    ref_sorted = ref_keys[ref_order]

    all_keys = _make_keys(all_subjects, all_days)
    all_sorted = np.sort(all_keys)

    pred_keys = _make_keys(pred_subjects, pred_index_days)
    in_target, target_slot = _match_in_sorted(ref_sorted, pred_keys)
    in_any_ref, _ = _match_in_sorted(all_sorted, pred_keys)

    unknown_mask = ~in_any_ref
    if bool(np.any(unknown_mask)):
        n_unknown = int(np.count_nonzero(unknown_mask))
        alt_offset = 0 if resolved_policy.day_offset == -1 else -1
        alt_keys = _make_keys(pred_subjects, pred_days - alt_offset)
        alt_in_any, _ = _match_in_sorted(all_sorted, alt_keys)
        if bool(np.all(alt_in_any)):
            suggested = (
                "prediction_time='index_day_end' (or 'index_day_start')"
                if alt_offset == 0
                else "prediction_time='prior_day_end'"
            )
            hint = (
                f"All prediction rows match reference with day_offset={alt_offset}. "
                f"Pass {suggested} explicitly."
            )
        else:
            hint = (
                "Ensure the prediction file was generated from labels exported from this "
                "exact reference PredictionData and prediction_time policy."
            )
        raise DataError(
            message(
                f"{n_unknown} prediction row(s) do not match any (person_id, index_date) in "
                "reference.",
                f"Matched using policy {resolved_policy.name!r} "
                f"(day_offset={resolved_policy.day_offset}, {policy_source}).",
                hint,
                n_unknown,
            )
        )

    outside_subset_mask = in_any_ref & ~in_target
    n_outside_subset = int(np.count_nonzero(outside_subset_mask))

    matched_pred_idx = np.flatnonzero(in_target)
    matched_ref_pos_in_subset = ref_order[target_slot[matched_pred_idx]]

    risk_for_subset = np.full(target_positions.size, np.nan, dtype=np.float64)
    has_pred = np.zeros(target_positions.size, dtype=bool)
    risk_for_subset[matched_ref_pos_in_subset] = probs[matched_pred_idx]
    has_pred[matched_ref_pos_in_subset] = True

    if pred_bool is not None:
        expected_outcomes = all_outcomes[target_positions[matched_ref_pos_in_subset]]
        mismatches = pred_bool[matched_pred_idx] != expected_outcomes
        if bool(np.any(mismatches)):
            n_bad = int(np.count_nonzero(mismatches))
            raise DataError(
                message(
                    f"MEDS boolean_value disagrees with reference outcomes on {n_bad} row(s).",
                    "Imported predictions appear to come from a different task, outcome cohort, "
                    "or time-at-risk window than reference.",
                    "Verify that the prediction file was produced for the same Problem.",
                    n_bad,
                )
            )

    n_missing = int(np.count_nonzero(~has_pred))
    if n_missing > 0 and not allow_subset:
        alt_offset = 0 if resolved_policy.day_offset == -1 else -1
        alt_keys = _make_keys(pred_subjects, pred_days - alt_offset)
        alt_in_target, _ = _match_in_sorted(ref_sorted, alt_keys)
        if int(np.count_nonzero(alt_in_target)) == target_positions.size:
            suggested = (
                "prediction_time='index_day_end' (or 'index_day_start')"
                if alt_offset == 0
                else "prediction_time='prior_day_end'"
            )
            hint = (
                f"All {target_positions.size} rows match with day_offset={alt_offset}. "
                f"Pass {suggested} explicitly."
            )
        else:
            hint = (
                "Pass rows= matching the split predicted in the file (for example "
                "partition.test), or pass allow_subset=True to evaluate the matched subset."
            )
        raise DataError(
            message(
                f"{n_missing} of {target_positions.size} reference rows have no prediction in "
                f"{target}.",
                "By default import_predictions requires a complete 1-to-1 match on the target "
                "rows so evaluation is not silently restricted to a subset.",
                hint,
                {"missing": n_missing, "expected": int(target_positions.size)},
            )
        )

    if not bool(np.any(has_pred)):
        raise DataError(
            message(
                "No prediction rows matched the requested reference rows.",
                "All rows in the file belonged to other rows of reference outside rows=.",
                "Pass rows= matching the split predicted in the file.",
                0,
            )
        )

    kept_subset_mask = has_pred
    final_positions = target_positions[kept_subset_mask]
    final_risk = risk_for_subset[kept_subset_mask]

    horizons = _binary_horizons(data.problem)
    if not horizons:
        max_dar = int(np.max(all_dar[final_positions])) if final_positions.size else 1
        horizons = (max(1, max_dar),)

    pred_table = _prediction_table(pop, final_positions, final_risk)
    predictions = Predictions._create(
        pred_table,
        outcome_type="binary",
        horizons=horizons,
        label=label,
    )

    transferred: list[str] = [
        f"Imported {final_positions.size} MEDS predictions from {n_files} Parquet file(s) "
        f"(column {probability_column!r}, label={label!r})",
        f"Matched prediction_time using policy {resolved_policy.name!r} ({policy_source})",
    ]
    if default_rows_note is not None:
        transferred.append(f"Matched against {default_rows_note} ({target_positions.size} rows)")
    if pred_bool is not None:
        transferred.append("Verified boolean_value matches reference outcomes on all matched rows")

    dropped: list[str] = []
    if n_outside_subset:
        dropped.append(
            f"Excluded {n_outside_subset} prediction rows belonging to other rows of reference "
            "outside the requested row subset."
        )
    if n_missing:
        dropped.append(
            f"Omitted {n_missing} reference rows without predictions (allow_subset=True)."
        )
    if extra_cols:
        dropped.append(
            f"Ignored extra Parquet columns not used by prognos.Predictions: "
            f"{', '.join(extra_cols)}."
        )
    return predictions, BridgeReport(transferred=tuple(transferred), dropped=tuple(dropped))
