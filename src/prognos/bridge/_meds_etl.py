"""Cohort-scoped, multi-dialect OMOP CDM to MEDS dataset exporter."""

from __future__ import annotations

import datetime
import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from prognos._analysis import DevelopmentResult
from prognos._data import PredictionData
from prognos._database import CdmDatabase
from prognos._db.connection import Adapter, ScratchSpace
from prognos._db.dialect import Dialect
from prognos._errors import DataError, SpecError, expect, expect_count, expect_path, message
from prognos._progress import progress_scope, safe_log_count
from prognos._provenance import prognos_version
from prognos._split import Partition
from prognos._validation import ValidationResult
from prognos.bridge._report import BridgeReport

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray

    from prognos.bridge.meds import MedSplit, PredictionTimePolicy

logger = logging.getLogger("prognos")

MedDomain = Literal[
    "condition",
    "drug",
    "procedure",
    "measurement",
    "observation",
    "device",
    "visit",
]
"""OMOP clinical event domains supported by `export_dataset`."""

CodeFormat = Literal["vocabulary", "concept_id"]
"""How OMOP ``concept_id`` values are formatted as MEDS ``code`` strings."""

DEFAULT_MEDS_DOMAINS: tuple[MedDomain, ...] = (
    "condition",
    "drug",
    "procedure",
    "measurement",
    "observation",
    "device",
    "visit",
)

_MEDS_VERSION = "0.3.3"
_US_PER_DAY = 86_400_000_000
_SHARD_PERSONS_TABLE = "prognos_meds_shard_persons"
_CONCEPT_IDS_TABLE = "prognos_meds_concept_ids"
_IN_CHUNK_SIZE = 500
_VALID_DOMAINS: frozenset[str] = frozenset(DEFAULT_MEDS_DOMAINS)
_VALID_MEDS_SPLITS: tuple[MedSplit, ...] = ("train", "tuning", "held_out")


@dataclass(frozen=True, slots=True)
class _DomainTableSpec:
    domain: MedDomain
    table: str
    concept_col: str
    start_date_col: str
    start_datetime_col: str
    end_date_col: str | None = None
    end_datetime_col: str | None = None
    value_number_col: str | None = None
    value_concept_col: str | None = None
    unit_concept_col: str | None = None
    value_string_col: str | None = None


_DOMAIN_SPECS: dict[MedDomain, _DomainTableSpec] = {
    "condition": _DomainTableSpec(
        domain="condition",
        table="condition_occurrence",
        concept_col="condition_concept_id",
        start_date_col="condition_start_date",
        start_datetime_col="condition_start_datetime",
        end_date_col="condition_end_date",
        end_datetime_col="condition_end_datetime",
    ),
    "drug": _DomainTableSpec(
        domain="drug",
        table="drug_exposure",
        concept_col="drug_concept_id",
        start_date_col="drug_exposure_start_date",
        start_datetime_col="drug_exposure_start_datetime",
        end_date_col="drug_exposure_end_date",
        end_datetime_col="drug_exposure_end_datetime",
    ),
    "procedure": _DomainTableSpec(
        domain="procedure",
        table="procedure_occurrence",
        concept_col="procedure_concept_id",
        start_date_col="procedure_date",
        start_datetime_col="procedure_datetime",
    ),
    "measurement": _DomainTableSpec(
        domain="measurement",
        table="measurement",
        concept_col="measurement_concept_id",
        start_date_col="measurement_date",
        start_datetime_col="measurement_datetime",
        value_number_col="value_as_number",
        value_concept_col="value_as_concept_id",
        unit_concept_col="unit_concept_id",
        value_string_col="value_as_string",
    ),
    "observation": _DomainTableSpec(
        domain="observation",
        table="observation",
        concept_col="observation_concept_id",
        start_date_col="observation_date",
        start_datetime_col="observation_datetime",
        value_number_col="value_as_number",
        value_concept_col="value_as_concept_id",
        unit_concept_col="unit_concept_id",
        value_string_col="value_as_string",
    ),
    "device": _DomainTableSpec(
        domain="device",
        table="device_exposure",
        concept_col="device_concept_id",
        start_date_col="device_exposure_start_date",
        start_datetime_col="device_exposure_start_datetime",
        end_date_col="device_exposure_end_date",
        end_datetime_col="device_exposure_end_datetime",
    ),
    "visit": _DomainTableSpec(
        domain="visit",
        table="visit_occurrence",
        concept_col="visit_concept_id",
        start_date_col="visit_start_date",
        start_datetime_col="visit_start_datetime",
        end_date_col="visit_end_date",
        end_datetime_col="visit_end_datetime",
    ),
}


def _time_to_us(t: datetime.time) -> int:
    return (((t.hour * 60 + t.minute) * 60) + t.second) * 1_000_000 + t.microsecond


def _data_schema(*, include_text_values: bool) -> pa.Schema:
    import pyarrow as pa

    fields = [
        pa.field("subject_id", pa.int64(), nullable=False),
        pa.field("time", pa.timestamp("us"), nullable=True),
        pa.field("code", pa.string(), nullable=False),
        pa.field("numeric_value", pa.float32(), nullable=True),
    ]
    if include_text_values:
        fields.append(pa.field("text_value", pa.string(), nullable=True))
    return pa.schema(fields)


def _code_metadata_schema() -> pa.Schema:
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("code", pa.string(), nullable=False),
            pa.field("description", pa.string(), nullable=True),
            pa.field("parent_codes", pa.list_(pa.string()), nullable=True),
        ]
    )


def _probe_table_columns(adapter: Adapter, schema: str, table: str) -> set[str] | None:
    """Return lowercase column names of ``schema.table``, or ``None`` if absent."""
    if not adapter.table_exists(schema, table):
        return None
    qualified = adapter.dialect.qualify(schema, table)
    empty = adapter.fetch_arrow(f"SELECT * FROM {qualified} WHERE 1 = 0")
    return {name.lower() for name in empty.column_names}


def _col_or_null(cols: set[str], name: str | None, alias: str) -> str:
    if name is not None and name in cols:
        return f"x.{name} AS {alias}"
    return f"NULL AS {alias}"


def _person_sql(d: Dialect, cdm_schema: str, cols: set[str], scope_table: str) -> str:
    person = d.qualify(cdm_schema, "person")
    return (
        "SELECT x.person_id AS person_id,\n"
        f"  {_col_or_null(cols, 'gender_concept_id', 'gender_concept_id')},\n"
        f"  {_col_or_null(cols, 'race_concept_id', 'race_concept_id')},\n"
        f"  {_col_or_null(cols, 'ethnicity_concept_id', 'ethnicity_concept_id')},\n"
        f"  {_col_or_null(cols, 'year_of_birth', 'year_of_birth')},\n"
        f"  {_col_or_null(cols, 'month_of_birth', 'month_of_birth')},\n"
        f"  {_col_or_null(cols, 'day_of_birth', 'day_of_birth')},\n"
        f"  {_col_or_null(cols, 'birth_datetime', 'birth_datetime')}\n"
        f"FROM {person} x\n"
        f"INNER JOIN {scope_table} s ON s.person_id = x.person_id"
    )


def _death_sql(d: Dialect, cdm_schema: str, cols: set[str], scope_table: str) -> str:
    death = d.qualify(cdm_schema, "death")
    return (
        "SELECT x.person_id AS person_id,\n"
        f"  {_col_or_null(cols, 'death_date', 'death_date')},\n"
        f"  {_col_or_null(cols, 'death_datetime', 'death_datetime')}\n"
        f"FROM {death} x\n"
        f"INNER JOIN {scope_table} s ON s.person_id = x.person_id"
    )


def _domain_sql(
    d: Dialect,
    cdm_schema: str,
    spec: _DomainTableSpec,
    cols: set[str],
    scope_table: str,
    *,
    use_datetimes: bool,
    include_end_events: bool,
    include_units: bool,
    include_text_values: bool,
) -> str:
    tbl = d.qualify(cdm_schema, spec.table)
    select_parts = [
        "x.person_id AS person_id",
        f"x.{spec.concept_col} AS concept_id",
        f"{_col_or_null(cols, spec.start_date_col, 'start_date')}",
        f"{_col_or_null(cols, spec.start_datetime_col if use_datetimes else None, 'start_dt')}",
    ]
    if include_end_events and spec.end_date_col is not None:
        select_parts.append(_col_or_null(cols, spec.end_date_col, "end_date"))
        select_parts.append(
            _col_or_null(cols, spec.end_datetime_col if use_datetimes else None, "end_dt")
        )
    if spec.value_number_col is not None:
        select_parts.append(_col_or_null(cols, spec.value_number_col, "value_as_number"))
    if spec.value_concept_col is not None:
        select_parts.append(_col_or_null(cols, spec.value_concept_col, "value_as_concept_id"))
    if include_units and spec.unit_concept_col is not None:
        select_parts.append(_col_or_null(cols, spec.unit_concept_col, "unit_concept_id"))
    if include_text_values and spec.value_string_col is not None:
        select_parts.append(_col_or_null(cols, spec.value_string_col, "value_as_string"))
    cols_sql = ",\n  ".join(select_parts)
    return (
        f"SELECT {cols_sql}\n"
        f"FROM {tbl} x\n"
        f"INNER JOIN {scope_table} s ON s.person_id = x.person_id\n"
        f"WHERE x.{spec.concept_col} IS NOT NULL AND x.{spec.concept_col} <> 0"
    )


def _date_col_to_days(col: pa.ChunkedArray[Any]) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """Convert an Arrow date/timestamp/string column to ``(days_since_epoch, valid_mask)``."""
    import pyarrow as pa

    n = len(col)
    if n == 0 or pa.types.is_null(col.type):
        return np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
    if pa.types.is_date32(col.type):
        valid = np.asarray(col.is_valid().to_numpy(zero_copy_only=False), dtype=bool)
        filled = col.cast(pa.int32()).fill_null(pa.scalar(0, pa.int32()))
        return np.asarray(filled.to_numpy(zero_copy_only=False), dtype=np.int64), valid
    if pa.types.is_date64(col.type):
        d32 = col.cast(pa.date32())
        valid = np.asarray(d32.is_valid().to_numpy(zero_copy_only=False), dtype=bool)
        filled = d32.cast(pa.int32()).fill_null(pa.scalar(0, pa.int32()))
        return np.asarray(filled.to_numpy(zero_copy_only=False), dtype=np.int64), valid
    if pa.types.is_timestamp(col.type):
        us, valid = _timestamp_col_to_us(col)
        return np.floor_divide(us, _US_PER_DAY), valid
    # Fallback for string or Python object dates from DB-API drivers
    vals = col.to_pylist()
    days = np.zeros(n, dtype=np.int64)
    valid = np.zeros(n, dtype=bool)
    epoch = datetime.date(1970, 1, 1)
    for i, v in enumerate(vals):
        if v is None:
            continue
        if isinstance(v, datetime.datetime):
            days[i] = (v.date() - epoch).days
            valid[i] = True
        elif isinstance(v, datetime.date):
            days[i] = (v - epoch).days
            valid[i] = True
        elif isinstance(v, str) and v.strip():
            try:
                parsed = datetime.date.fromisoformat(v.strip()[:10])
                days[i] = (parsed - epoch).days
                valid[i] = True
            except ValueError:
                continue
    return days, valid


def _timestamp_col_to_us(col: pa.ChunkedArray[Any]) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """Convert an Arrow timestamp/date/string column to timezone-naive ``(us, valid_mask)``."""
    import pyarrow as pa
    import pyarrow.compute as pc

    n = len(col)
    if n == 0 or pa.types.is_null(col.type):
        return np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
    dtype = col.type
    if pa.types.is_timestamp(dtype):
        valid = np.asarray(col.is_valid().to_numpy(zero_copy_only=False), dtype=bool)
        if dtype.tz is not None:
            col = pc.cast(col, pa.timestamp(dtype.unit, tz=None))
        if dtype.unit == "ns":
            filled_ns = col.cast(pa.int64()).fill_null(pa.scalar(0, pa.int64()))
            us = np.floor_divide(
                np.asarray(filled_ns.to_numpy(zero_copy_only=False), dtype=np.int64), 1000
            )
            return us, valid
        us_col = col if dtype.unit == "us" else col.cast(pa.timestamp("us"))
        filled = us_col.cast(pa.int64()).fill_null(pa.scalar(0, pa.int64()))
        return np.asarray(filled.to_numpy(zero_copy_only=False), dtype=np.int64), valid
    if pa.types.is_date(dtype):
        days, valid = _date_col_to_days(col)
        return days * _US_PER_DAY, valid
    vals = col.to_pylist()
    us_out = np.zeros(n, dtype=np.int64)
    valid = np.zeros(n, dtype=bool)
    epoch = datetime.datetime(1970, 1, 1)
    for i, v in enumerate(vals):
        if v is None:
            continue
        if isinstance(v, datetime.datetime):
            naive = v.replace(tzinfo=None)
            delta = naive - epoch
            us_out[i] = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
            valid[i] = True
        elif isinstance(v, str) and v.strip():
            try:
                parsed = datetime.datetime.fromisoformat(v.strip()).replace(tzinfo=None)
                delta = parsed - epoch
                us_out[i] = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
                valid[i] = True
            except ValueError:
                continue
    return us_out, valid


def _combine_event_times(
    date_col: pa.ChunkedArray[Any],
    dt_col: pa.ChunkedArray[Any] | None,
    *,
    date_tod_us: int,
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """Combine optional ``*_datetime`` with ``*_date + date_tod_us`` as naive ``timestamp[us]``."""
    days, date_valid = _date_col_to_days(date_col)
    fallback_us = days * _US_PER_DAY + date_tod_us
    if dt_col is None:
        return fallback_us, date_valid
    dt_us, dt_valid = _timestamp_col_to_us(dt_col)
    us = np.where(dt_valid, dt_us, fallback_us)
    valid = dt_valid | date_valid
    return us, valid


def _to_int64_with_valid(col: pa.ChunkedArray[Any]) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    import pyarrow as pa

    n = len(col)
    if n == 0 or pa.types.is_null(col.type):
        return np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
    valid = np.asarray(col.is_valid().to_numpy(zero_copy_only=False), dtype=bool)
    casted = col.cast(pa.int64()).fill_null(pa.scalar(0, pa.int64()))
    return np.asarray(casted.to_numpy(zero_copy_only=False), dtype=np.int64), valid


def _to_float32_with_valid(
    col: pa.ChunkedArray[Any],
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    import pyarrow as pa

    n = len(col)
    if n == 0 or pa.types.is_null(col.type):
        return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=bool)
    valid = np.asarray(col.is_valid().to_numpy(zero_copy_only=False), dtype=bool)
    casted = col.cast(pa.float64()).fill_null(pa.scalar(0.0, pa.float64()))
    arr64 = np.asarray(casted.to_numpy(zero_copy_only=False), dtype=np.float64)
    finite = np.isfinite(arr64)
    valid = valid & finite
    arr32 = np.where(valid, arr64, 0.0).astype(np.float32)
    return arr32, valid & np.isfinite(arr32)


def _fetch_concept_lookup(
    adapter: Adapter,
    scratch: ScratchSpace,
    cdm_schema: str,
    concept_ids: Sequence[int],
    *,
    concept_table_exists: bool,
    code_format: CodeFormat,
    cache: dict[int, tuple[str, str | None]],
) -> None:
    """Populate ``cache[concept_id] = (meds_code, description)`` for unseen concept IDs."""
    import pyarrow as pa

    missing = sorted({int(cid) for cid in concept_ids if cid != 0 and cid not in cache})
    if not missing:
        return
    if not concept_table_exists:
        for cid in missing:
            cache[cid] = (f"OMOP/{cid}", None)
        return

    d = adapter.dialect
    concept_tbl = d.qualify(cdm_schema, "concept")
    found: dict[int, tuple[str | None, str | None, str | None]] = {}

    if len(missing) <= _IN_CHUNK_SIZE:
        id_list = ", ".join(str(cid) for cid in missing)
        sql = (
            "SELECT concept_id, vocabulary_id, concept_code, concept_name\n"
            f"FROM {concept_tbl}\n"
            f"WHERE concept_id IN ({id_list})"
        )
        tbl = adapter.fetch_arrow(sql)
        _ingest_concept_rows(tbl, found)
    else:
        ids_table = pa.table({"concept_id": pa.array(missing, type=pa.int64())})
        ref = scratch.upload(_CONCEPT_IDS_TABLE, ids_table, indexes=(("concept_id",),))
        try:
            sql = (
                "SELECT c.concept_id, c.vocabulary_id, c.concept_code, c.concept_name\n"
                f"FROM {concept_tbl} c\n"
                f"INNER JOIN {ref} ids ON ids.concept_id = c.concept_id"
            )
            tbl = adapter.fetch_arrow(sql)
            _ingest_concept_rows(tbl, found)
        finally:
            scratch.drop(_CONCEPT_IDS_TABLE)

    for cid in missing:
        row = found.get(cid)
        if row is None:
            cache[cid] = (f"OMOP/{cid}", None)
            continue
        vocab, ccode, cname = row
        if code_format == "vocabulary" and vocab and ccode:
            code_str = f"{vocab}/{ccode}"
        else:
            code_str = f"OMOP/{cid}"
        cache[cid] = (code_str, cname)


def _ingest_concept_rows(
    tbl: pa.Table,
    out: dict[int, tuple[str | None, str | None, str | None]],
) -> None:
    if tbl.num_rows == 0:
        return
    cids = tbl.column("concept_id").to_pylist()
    vocabs = tbl.column("vocabulary_id").to_pylist()
    codes = tbl.column("concept_code").to_pylist()
    names = tbl.column("concept_name").to_pylist()
    for cid, vocab, ccode, cname in zip(cids, vocabs, codes, names, strict=True):
        if cid is None:
            continue
        v_s = str(vocab).strip() if vocab is not None else ""
        c_s = str(ccode).strip() if ccode is not None else ""
        n_s = str(cname).strip() if cname is not None else None
        out[int(cid)] = (v_s or None, c_s or None, n_s or None)


def _fetch_direct_parents(
    adapter: Adapter,
    scratch: ScratchSpace,
    cdm_schema: str,
    concept_ids: Sequence[int],
    *,
    concept_table_exists: bool,
    code_format: CodeFormat,
    cache: dict[int, tuple[str, str | None]],
) -> dict[int, list[str]]:
    """Query direct parents (``min_levels_of_separation = 1``) from ``concept_ancestor``."""
    import pyarrow as pa

    unique_ids = sorted({int(cid) for cid in concept_ids if cid != 0})
    if not unique_ids:
        return {}
    d = adapter.dialect
    anc_tbl = d.qualify(cdm_schema, "concept_ancestor")
    parents_by_desc: dict[int, list[int]] = {}
    all_ancestors: set[int] = set()

    if len(unique_ids) <= _IN_CHUNK_SIZE:
        id_list = ", ".join(str(cid) for cid in unique_ids)
        sql = (
            "SELECT descendant_concept_id, ancestor_concept_id\n"
            f"FROM {anc_tbl}\n"
            f"WHERE min_levels_of_separation = 1\n"
            f"  AND descendant_concept_id IN ({id_list})\n"
            "  AND ancestor_concept_id <> descendant_concept_id"
        )
        tbl = adapter.fetch_arrow(sql)
    else:
        ids_table = pa.table({"concept_id": pa.array(unique_ids, type=pa.int64())})
        ref = scratch.upload(_CONCEPT_IDS_TABLE, ids_table, indexes=(("concept_id",),))
        try:
            sql = (
                "SELECT a.descendant_concept_id, a.ancestor_concept_id\n"
                f"FROM {anc_tbl} a\n"
                f"INNER JOIN {ref} ids ON ids.concept_id = a.descendant_concept_id\n"
                "WHERE a.min_levels_of_separation = 1\n"
                "  AND a.ancestor_concept_id <> a.descendant_concept_id"
            )
            tbl = adapter.fetch_arrow(sql)
        finally:
            scratch.drop(_CONCEPT_IDS_TABLE)

    if tbl.num_rows == 0:
        return {}
    descs = tbl.column("descendant_concept_id").to_pylist()
    ancs = tbl.column("ancestor_concept_id").to_pylist()
    for desc, anc in zip(descs, ancs, strict=True):
        if desc is None or anc is None or int(anc) == 0:
            continue
        di, ai = int(desc), int(anc)
        parents_by_desc.setdefault(di, []).append(ai)
        all_ancestors.add(ai)

    _fetch_concept_lookup(
        adapter,
        scratch,
        cdm_schema,
        sorted(all_ancestors),
        concept_table_exists=concept_table_exists,
        code_format=code_format,
        cache=cache,
    )
    resolved: dict[int, list[str]] = {}
    for desc_id, anc_ids in parents_by_desc.items():
        codes = sorted({cache[a][0] for a in anc_ids if a in cache})
        if codes:
            resolved[desc_id] = codes
    return resolved


def _sort_meds_table(table: pa.Table) -> pa.Table:
    """Sort a MEDS event table by ``(subject_id ASC, time ASC NULLS FIRST, code ASC)``."""
    import pyarrow.compute as pc

    if table.num_rows <= 1:
        return table
    has_time = pc.is_valid(table.column("time"))
    augmented = table.append_column("_prognos_has_time", has_time)
    sorted_tbl = augmented.sort_by(
        [
            ("subject_id", "ascending"),
            ("_prognos_has_time", "ascending"),
            ("time", "ascending"),
            ("code", "ascending"),
        ]
    )
    return sorted_tbl.drop_columns(["_prognos_has_time"])


def _chunk_subjects(
    subjects: NDArray[np.int64],
    *,
    shard_size: int,
    n_shards: int | None,
) -> list[NDArray[np.int64]]:
    """Split sorted unique ``subjects`` into contiguous non-empty subject chunks."""
    if subjects.size == 0:
        return []
    if n_shards is not None:
        k = min(n_shards, int(subjects.size))
        return [
            np.asarray(chunk, dtype=np.int64) for chunk in np.array_split(subjects, k) if chunk.size
        ]
    chunks: list[NDArray[np.int64]] = []
    for start in range(0, int(subjects.size), shard_size):
        chunks.append(subjects[start : start + shard_size])
    return chunks


def _plan_shards(
    cdm: CdmDatabase,
    *,
    source: PredictionData
    | DevelopmentResult
    | ValidationResult
    | Sequence[int]
    | NDArray[np.integer[Any]]
    | None,
    partition: Partition | None,
    tuning_fold: int | None,
    default_split: MedSplit | None,
    shard_size: int,
    n_shards: int | None,
) -> tuple[
    list[tuple[Path, NDArray[np.int64]]],
    tuple[NDArray[np.int64], list[MedSplit]] | None,
    Partition | None,
    list[str],
]:
    """Return ``(shard_plan, split_assignment, effective_partition, dropped_notes)``."""
    from prognos.bridge.meds import (
        _check_partition_matches_data,
        _extract_subject_splits_from_partition,
    )

    dropped: list[str] = []
    eff_partition: Partition | None = partition

    if isinstance(source, DevelopmentResult):
        eff_data: PredictionData | None = source.data
        if eff_partition is None:
            eff_partition = source.partition
        else:
            _check_partition_matches_data(eff_partition, eff_data)
    elif isinstance(source, PredictionData):
        eff_data = source
        if eff_partition is not None:
            _check_partition_matches_data(eff_partition, eff_data)
    elif isinstance(source, ValidationResult):
        eff_data = source.data
        if eff_partition is not None:
            _check_partition_matches_data(eff_partition, eff_data)
    else:
        eff_data = None

    if eff_partition is not None:
        sids, splits, n_unused_only = _extract_subject_splits_from_partition(
            eff_partition, tuning_fold=tuning_fold, function="export_dataset"
        )
        if sids.size == 0:
            raise DataError(
                message(
                    "Partition has no active subjects to export.",
                    "Every row in the partition is marked 'unused'.",
                    "Provide a partition with at least one active train or test subject.",
                    0,
                )
            )
        if n_unused_only:
            dropped.append(
                f"Omitted {n_unused_only} subject(s) whose entries were all marked 'unused'."
            )
        plan: list[tuple[Path, NDArray[np.int64]]] = []
        split_arr = np.asarray(splits, dtype=object)
        for split_name in _VALID_MEDS_SPLITS:
            sub = sids[split_arr == split_name]
            for idx, chunk in enumerate(
                _chunk_subjects(sub, shard_size=shard_size, n_shards=n_shards)
            ):
                plan.append((Path(split_name) / f"{idx}.parquet", chunk))
        return plan, (sids, splits), eff_partition, dropped

    if eff_data is not None:
        pop = eff_data.population
        if pop.num_rows == 0:
            raise DataError(
                message(
                    "Cannot export MEDS dataset from an empty population.",
                    "The PredictionData population has 0 rows.",
                    "Check the target cohort and Problem eligibility rules.",
                    0,
                )
            )
        subjects = np.unique(
            np.asarray(pop.column("person_id").to_numpy(zero_copy_only=False), dtype=np.int64)
        )
    elif source is not None:
        raw = np.asarray(source)
        if raw.ndim != 1 or (
            raw.size > 0 and (raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer))
        ):
            raise SpecError(
                message(
                    "source must be a PredictionData, DevelopmentResult, ValidationResult, "
                    "1D sequence of integer person_ids, or None.",
                    f"Got array/sequence with shape {raw.shape} and dtype {raw.dtype}.",
                    "Pass PredictionData, DevelopmentResult, integer person_ids, or None "
                    "to export the whole CDM.",
                    (raw.shape, str(raw.dtype)),
                )
            )
        subjects = np.unique(raw.astype(np.int64, copy=False))
        if subjects.size == 0:
            raise DataError(
                message(
                    "source contains 0 person_ids.",
                    "At least one subject_id is required to export a MEDS dataset.",
                    "Pass non-empty person_ids or leave source=None to export the whole CDM.",
                    0,
                )
            )
    else:
        import pyarrow as pa

        adapter = cdm._adapter
        person_tbl = adapter.dialect.qualify(cdm.cdm_schema, "person")
        tbl = adapter.fetch_arrow(f"SELECT DISTINCT person_id FROM {person_tbl} ORDER BY person_id")
        if tbl.num_rows == 0:
            raise DataError(
                message(
                    "CDM person table has 0 rows.",
                    "Cannot export a MEDS dataset with no subjects.",
                    "Verify the OMOP CDM schema and person table.",
                    cdm.cdm_schema,
                )
            )
        subjects = np.asarray(
            tbl.column("person_id").cast(pa.int64()).to_numpy(zero_copy_only=False), dtype=np.int64
        )
        subjects = np.unique(subjects)

    chunks = _chunk_subjects(subjects, shard_size=shard_size, n_shards=n_shards)
    if default_split is not None:
        plan = [(Path(default_split) / f"{i}.parquet", ch) for i, ch in enumerate(chunks)]
        return plan, (subjects, [default_split] * int(subjects.size)), None, dropped
    plan = [(Path(f"{i}.parquet"), ch) for i, ch in enumerate(chunks)]
    return plan, None, None, dropped


def _build_shard_events(
    adapter: Adapter,
    scratch: ScratchSpace,
    cdm_schema: str,
    shard_subjects: NDArray[np.int64],
    *,
    active_domains: Sequence[tuple[_DomainTableSpec, set[str]]],
    person_cols: set[str] | None,
    death_cols: set[str] | None,
    concept_table_exists: bool,
    code_format: CodeFormat,
    date_tod_us: int,
    use_datetimes: bool,
    include_static: bool,
    include_death: bool,
    include_end_events: bool,
    include_units: bool,
    include_text_values: bool,
    concept_cache: dict[int, tuple[str, str | None]],
    observed_codes: dict[str, tuple[str | None, int | None, str | None]],
) -> pa.Table:
    """Query OMOP tables for one subject shard and return a sorted ``meds.DataSchema`` table."""
    import pyarrow as pa

    d = adapter.dialect
    schema = _data_schema(include_text_values=include_text_values)
    scope_tbl = pa.table({"person_id": pa.array(shard_subjects, type=pa.int64())})
    scope_ref = scratch.upload(_SHARD_PERSONS_TABLE, scope_tbl, indexes=(("person_id",),))

    part_tables: list[pa.Table] = []
    try:
        # 1. Static demographics & MEDS_BIRTH from person table
        if include_static and person_cols is not None:
            ptbl = adapter.fetch_arrow(_person_sql(d, cdm_schema, person_cols, scope_ref))
            if ptbl.num_rows > 0:
                part_tables.extend(
                    _person_events(
                        adapter,
                        scratch,
                        cdm_schema,
                        ptbl,
                        concept_table_exists=concept_table_exists,
                        code_format=code_format,
                        date_tod_us=date_tod_us,
                        use_datetimes=use_datetimes,
                        include_text_values=include_text_values,
                        concept_cache=concept_cache,
                        observed_codes=observed_codes,
                        schema=schema,
                    )
                )

        # 2. MEDS_DEATH from death table
        if include_death and death_cols is not None:
            dtbl = adapter.fetch_arrow(_death_sql(d, cdm_schema, death_cols, scope_ref))
            if dtbl.num_rows > 0:
                death_ev = _death_events(
                    dtbl,
                    date_tod_us=date_tod_us,
                    use_datetimes=use_datetimes,
                    include_text_values=include_text_values,
                    observed_codes=observed_codes,
                    schema=schema,
                )
                if death_ev is not None:
                    part_tables.append(death_ev)

        # 3. Clinical event domains
        for spec, tcols in active_domains:
            sql = _domain_sql(
                d,
                cdm_schema,
                spec,
                tcols,
                scope_ref,
                use_datetimes=use_datetimes,
                include_end_events=include_end_events,
                include_units=include_units,
                include_text_values=include_text_values,
            )
            raw_tbl = adapter.fetch_arrow(sql)
            if raw_tbl.num_rows == 0:
                continue
            part_tables.extend(
                _domain_events(
                    adapter,
                    scratch,
                    cdm_schema,
                    spec,
                    raw_tbl,
                    concept_table_exists=concept_table_exists,
                    code_format=code_format,
                    date_tod_us=date_tod_us,
                    include_end_events=include_end_events,
                    include_units=include_units,
                    include_text_values=include_text_values,
                    concept_cache=concept_cache,
                    observed_codes=observed_codes,
                    schema=schema,
                )
            )
    finally:
        scratch.drop(_SHARD_PERSONS_TABLE)

    if not part_tables:
        return schema.empty_table()
    combined = pa.concat_tables(part_tables)
    return _sort_meds_table(combined)


def _make_event_table(
    subject_ids: NDArray[np.int64],
    times_us: pa.Array[Any],
    codes: list[str],
    numeric_values: pa.Array[Any],
    text_values: pa.Array[Any] | None,
    schema: pa.Schema,
) -> pa.Table:
    import pyarrow as pa

    arrays: list[pa.Array[Any]] = [
        pa.array(subject_ids, type=pa.int64()),
        times_us,
        pa.array(codes, type=pa.string()),
        numeric_values,
    ]
    if text_values is not None:
        arrays.append(text_values)
    return pa.table(arrays, schema=schema)


def _person_events(
    adapter: Adapter,
    scratch: ScratchSpace,
    cdm_schema: str,
    ptbl: pa.Table,
    *,
    concept_table_exists: bool,
    code_format: CodeFormat,
    date_tod_us: int,
    use_datetimes: bool,
    include_text_values: bool,
    concept_cache: dict[int, tuple[str, str | None]],
    observed_codes: dict[str, tuple[str | None, int | None, str | None]],
    schema: pa.Schema,
) -> list[pa.Table]:
    import pyarrow as pa

    out: list[pa.Table] = []
    pids, pid_valid = _to_int64_with_valid(ptbl.column("person_id"))
    genders, g_valid = _to_int64_with_valid(ptbl.column("gender_concept_id"))
    races, r_valid = _to_int64_with_valid(ptbl.column("race_concept_id"))
    ethnicities, e_valid = _to_int64_with_valid(ptbl.column("ethnicity_concept_id"))

    demo_cids: set[int] = set()
    for arr, valid in ((genders, g_valid), (races, r_valid), (ethnicities, e_valid)):
        nonzero = arr[valid & (arr != 0)]
        if nonzero.size:
            demo_cids.update(np.unique(nonzero).tolist())
    _fetch_concept_lookup(
        adapter,
        scratch,
        cdm_schema,
        sorted(demo_cids),
        concept_table_exists=concept_table_exists,
        code_format=code_format,
        cache=concept_cache,
    )

    # Static demographics (time=NULL)
    static_sids: list[int] = []
    static_codes: list[str] = []
    for arr, valid in ((genders, g_valid), (races, r_valid), (ethnicities, e_valid)):
        mask = pid_valid & valid & (arr != 0)
        for pid, cid in zip(pids[mask].tolist(), arr[mask].tolist(), strict=True):
            code_str, desc = concept_cache[cid]
            static_sids.append(pid)
            static_codes.append(code_str)
            observed_codes.setdefault(code_str, (desc, cid, None))
    if static_sids:
        n_s = len(static_sids)
        out.append(
            _make_event_table(
                np.asarray(static_sids, dtype=np.int64),
                pa.nulls(n_s, type=pa.timestamp("us")),
                static_codes,
                pa.nulls(n_s, type=pa.float32()),
                pa.nulls(n_s, type=pa.string()) if include_text_values else None,
                schema,
            )
        )

    # MEDS_BIRTH
    years, y_valid = _to_int64_with_valid(ptbl.column("year_of_birth"))
    months, m_valid = _to_int64_with_valid(ptbl.column("month_of_birth"))
    days_col, d_valid = _to_int64_with_valid(ptbl.column("day_of_birth"))
    bdt_us, bdt_valid = (
        _timestamp_col_to_us(ptbl.column("birth_datetime"))
        if use_datetimes
        else (np.zeros(ptbl.num_rows, dtype=np.int64), np.zeros(ptbl.num_rows, dtype=bool))
    )

    birth_sids: list[int] = []
    birth_us: list[int] = []
    epoch = datetime.date(1970, 1, 1)
    for i in range(ptbl.num_rows):
        if not pid_valid[i]:
            continue
        if bdt_valid[i]:
            birth_sids.append(int(pids[i]))
            birth_us.append(int(bdt_us[i]))
            continue
        if not y_valid[i] or years[i] <= 0 or years[i] > 9999:
            continue
        mo = int(months[i]) if (m_valid[i] and 1 <= months[i] <= 12) else 1
        dy = int(days_col[i]) if (d_valid[i] and 1 <= days_col[i] <= 31) else 1
        try:
            bdate = datetime.date(int(years[i]), mo, dy)
        except ValueError:
            bdate = datetime.date(int(years[i]), mo, 1)
        birth_sids.append(int(pids[i]))
        birth_us.append((bdate - epoch).days * _US_PER_DAY + date_tod_us)

    if birth_sids:
        n_b = len(birth_sids)
        observed_codes.setdefault("MEDS_BIRTH", ("Birth", None, None))
        out.append(
            _make_event_table(
                np.asarray(birth_sids, dtype=np.int64),
                pa.array(birth_us, type=pa.timestamp("us")),
                ["MEDS_BIRTH"] * n_b,
                pa.nulls(n_b, type=pa.float32()),
                pa.nulls(n_b, type=pa.string()) if include_text_values else None,
                schema,
            )
        )
    return out


def _death_events(
    dtbl: pa.Table,
    *,
    date_tod_us: int,
    use_datetimes: bool,
    include_text_values: bool,
    observed_codes: dict[str, tuple[str | None, int | None, str | None]],
    schema: pa.Schema,
) -> pa.Table | None:
    import pyarrow as pa

    pids, pid_valid = _to_int64_with_valid(dtbl.column("person_id"))
    dt_col = dtbl.column("death_datetime") if use_datetimes else None
    times_us, time_valid = _combine_event_times(
        dtbl.column("death_date"), dt_col, date_tod_us=date_tod_us
    )
    mask = pid_valid & time_valid
    if not bool(np.any(mask)):
        return None
    kept_pids = pids[mask]
    kept_us = times_us[mask]
    n = int(kept_pids.size)
    observed_codes.setdefault("MEDS_DEATH", ("Death", None, None))
    return _make_event_table(
        kept_pids,
        pa.array(kept_us, type=pa.timestamp("us")),
        ["MEDS_DEATH"] * n,
        pa.nulls(n, type=pa.float32()),
        pa.nulls(n, type=pa.string()) if include_text_values else None,
        schema,
    )


def _domain_events(
    adapter: Adapter,
    scratch: ScratchSpace,
    cdm_schema: str,
    spec: _DomainTableSpec,
    raw: pa.Table,
    *,
    concept_table_exists: bool,
    code_format: CodeFormat,
    date_tod_us: int,
    include_end_events: bool,
    include_units: bool,
    include_text_values: bool,
    concept_cache: dict[int, tuple[str, str | None]],
    observed_codes: dict[str, tuple[str | None, int | None, str | None]],
    schema: pa.Schema,
) -> list[pa.Table]:
    import pyarrow as pa

    out: list[pa.Table] = []
    pids, pid_valid = _to_int64_with_valid(raw.column("person_id"))
    cids, cid_valid = _to_int64_with_valid(raw.column("concept_id"))
    start_us, start_valid = _combine_event_times(
        raw.column("start_date"), raw.column("start_dt"), date_tod_us=date_tod_us
    )

    has_num = "value_as_number" in raw.column_names
    nums, num_valid = (
        _to_float32_with_valid(raw.column("value_as_number"))
        if has_num
        else (np.zeros(raw.num_rows, dtype=np.float32), np.zeros(raw.num_rows, dtype=bool))
    )
    has_val_cid = "value_as_concept_id" in raw.column_names
    val_cids, val_cid_valid = (
        _to_int64_with_valid(raw.column("value_as_concept_id"))
        if has_val_cid
        else (np.zeros(raw.num_rows, dtype=np.int64), np.zeros(raw.num_rows, dtype=bool))
    )
    has_unit = include_units and "unit_concept_id" in raw.column_names
    unit_cids, unit_valid = (
        _to_int64_with_valid(raw.column("unit_concept_id"))
        if has_unit
        else (np.zeros(raw.num_rows, dtype=np.int64), np.zeros(raw.num_rows, dtype=bool))
    )
    has_text = include_text_values and "value_as_string" in raw.column_names
    text_list: list[str | None] | None = (
        [None if v is None else str(v) for v in raw.column("value_as_string").to_pylist()]
        if has_text
        else None
    )

    # Collect all concept IDs needed for this table chunk in one batch lookup
    needed: set[int] = set(np.unique(cids[cid_valid & (cids != 0)]).tolist())
    if has_val_cid:
        needed.update(np.unique(val_cids[val_cid_valid & (val_cids != 0)]).tolist())
    if has_unit:
        needed.update(np.unique(unit_cids[unit_valid & (unit_cids != 0)]).tolist())
    _fetch_concept_lookup(
        adapter,
        scratch,
        cdm_schema,
        sorted(needed),
        concept_table_exists=concept_table_exists,
        code_format=code_format,
        cache=concept_cache,
    )

    # Start events
    mask = pid_valid & cid_valid & (cids != 0) & start_valid
    indices = np.flatnonzero(mask)
    if indices.size > 0:
        ev_codes: list[str] = []
        ev_nums: list[float | None] = []
        ev_texts: list[str | None] | None = [] if include_text_values else None
        for idx in indices.tolist():
            cid = int(cids[idx])
            base_code, base_desc = concept_cache[cid]
            if has_num and num_valid[idx]:
                if has_unit and unit_valid[idx] and int(unit_cids[idx]) != 0:
                    ucid = int(unit_cids[idx])
                    ucode, udesc = concept_cache[ucid]
                    code_str = f"{base_code}//{ucode}"
                    desc = f"{base_desc} ({udesc})" if base_desc and udesc else (base_desc or udesc)
                    observed_codes.setdefault(base_code, (base_desc, cid, None))
                    observed_codes.setdefault(code_str, (desc, None, base_code))
                else:
                    code_str = base_code
                    observed_codes.setdefault(code_str, (base_desc, cid, None))
                ev_codes.append(code_str)
                ev_nums.append(float(nums[idx]))
            elif has_val_cid and val_cid_valid[idx] and int(val_cids[idx]) != 0:
                vcid = int(val_cids[idx])
                vcode, vdesc = concept_cache[vcid]
                code_str = f"{base_code}//{vcode}"
                desc = f"{base_desc}: {vdesc}" if base_desc and vdesc else (base_desc or vdesc)
                observed_codes.setdefault(base_code, (base_desc, cid, None))
                observed_codes.setdefault(code_str, (desc, None, base_code))
                ev_codes.append(code_str)
                ev_nums.append(None)
            else:
                observed_codes.setdefault(base_code, (base_desc, cid, None))
                ev_codes.append(base_code)
                ev_nums.append(None)
            if ev_texts is not None:
                ev_texts.append(text_list[idx] if text_list is not None else None)

        out.append(
            _make_event_table(
                pids[indices],
                pa.array(start_us[indices], type=pa.timestamp("us")),
                ev_codes,
                pa.array(ev_nums, type=pa.float32()),
                pa.array(ev_texts, type=pa.string()) if ev_texts is not None else None,
                schema,
            )
        )

    # Optional end events (e.g. visit/drug/condition/device end)
    if include_end_events and "end_date" in raw.column_names:
        end_us, end_valid = _combine_event_times(
            raw.column("end_date"), raw.column("end_dt"), date_tod_us=date_tod_us
        )
        end_mask = pid_valid & cid_valid & (cids != 0) & end_valid
        end_indices = np.flatnonzero(end_mask)
        if end_indices.size > 0:
            end_codes: list[str] = []
            for idx in end_indices.tolist():
                cid = int(cids[idx])
                base_code, base_desc = concept_cache[cid]
                end_code = f"{base_code}//END"
                observed_codes.setdefault(base_code, (base_desc, cid, None))
                observed_codes.setdefault(
                    end_code,
                    (f"{base_desc} (end)" if base_desc else None, None, base_code),
                )
                end_codes.append(end_code)
            n_end = int(end_indices.size)
            out.append(
                _make_event_table(
                    pids[end_indices],
                    pa.array(end_us[end_indices], type=pa.timestamp("us")),
                    end_codes,
                    pa.nulls(n_end, type=pa.float32()),
                    pa.nulls(n_end, type=pa.string()) if include_text_values else None,
                    schema,
                )
            )

    return out


def _write_codes_metadata(
    adapter: Adapter,
    scratch: ScratchSpace,
    cdm_schema: str,
    target: Path,
    *,
    observed_codes: dict[str, tuple[str | None, int | None, str | None]],
    concept_cache: dict[int, tuple[str, str | None]],
    concept_table_exists: bool,
    ancestor_table_exists: bool,
    include_parent_codes: bool,
    code_format: CodeFormat,
) -> int:
    """Write ``metadata/codes.parquet`` conforming to ``meds.CodeMetadataSchema``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    base_cids = [cid for _, cid, _ in observed_codes.values() if cid is not None]
    parents_by_cid: dict[int, list[str]] = {}
    if include_parent_codes and ancestor_table_exists and base_cids:
        parents_by_cid = _fetch_direct_parents(
            adapter,
            scratch,
            cdm_schema,
            base_cids,
            concept_table_exists=concept_table_exists,
            code_format=code_format,
            cache=concept_cache,
        )

    sorted_codes = sorted(observed_codes)
    descriptions: list[str | None] = []
    parents: list[list[str] | None] = []
    for code_str in sorted_codes:
        desc, cid, parent_override = observed_codes[code_str]
        descriptions.append(desc)
        if parent_override is not None:
            parents.append([parent_override])
        elif cid is not None and cid in parents_by_cid:
            parents.append(parents_by_cid[cid])
        else:
            parents.append(None)

    table = pa.table(
        [
            pa.array(sorted_codes, type=pa.string()),
            pa.array(descriptions, type=pa.string()),
            pa.array(parents, type=pa.list_(pa.string())),
        ],
        schema=_code_metadata_schema(),
    )
    dst = target / "metadata" / "codes.parquet"
    dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dst)
    return table.num_rows


def _write_dataset_metadata(
    cdm: CdmDatabase,
    target: Path,
    *,
    dataset_name: str | None,
    dataset_version: str,
    code_format: CodeFormat,
    date_time_of_day: datetime.time,
    include_text_values: bool,
) -> Path:
    """Write ``metadata/dataset.json`` conforming to ``meds.DatasetMetadataSchema``."""
    src = cdm.source
    resolved_name = (
        dataset_name
        if dataset_name is not None
        else (src.cdm_source_name or src.name or "omop_cdm")
    )
    payload: dict[str, Any] = {
        "dataset_name": resolved_name,
        "dataset_version": dataset_version,
        "etl_name": "prognos.bridge.meds",
        "etl_version": prognos_version(),
        "meds_version": _MEDS_VERSION,
        "created_at": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "extension_columns": ["text_value"] if include_text_values else [],
        "site_properties": {
            "cdm_source_name": src.cdm_source_name,
            "cdm_version": src.cdm_version,
            "vocabulary_version": src.vocabulary_version,
            "code_format": code_format,
            "date_time_of_day": date_time_of_day.isoformat(),
        },
    }
    dst = target / "metadata" / "dataset.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return dst


def export_dataset(
    cdm: CdmDatabase,
    path: str | os.PathLike[str],
    *,
    source: PredictionData
    | DevelopmentResult
    | ValidationResult
    | Sequence[int]
    | NDArray[np.integer[Any]]
    | None = None,
    partition: Partition | None = None,
    domains: Sequence[MedDomain] = DEFAULT_MEDS_DOMAINS,
    code_format: CodeFormat = "vocabulary",
    date_time_of_day: datetime.time = datetime.time(0, 0, 0),
    use_datetimes: bool = True,
    include_static: bool = True,
    include_death: bool = True,
    include_end_events: bool = False,
    include_units: bool = True,
    include_text_values: bool = False,
    include_parent_codes: bool = True,
    tuning_fold: int | None = 0,
    default_split: MedSplit | None = None,
    shard_size: int = 50_000,
    n_shards: int | None = None,
    labels_dir: str | os.PathLike[str] | None = None,
    prediction_time: PredictionTimePolicy = "auto",
    include_unused: bool = False,
    dataset_name: str | None = None,
    dataset_version: str = "0.1.0",
) -> BridgeReport:
    """Export an OMOP CDM (whole database or cohort-scoped) to a MEDS dataset directory.

    Writes a complete MEDS v0.3/v0.4 dataset directly from any OMOP database supported by
    `prognos` (DuckDB, PostgreSQL, SQL Server, Databricks), streaming one subject-contiguous
    shard at a time so memory stays bounded:

    - ``<path>/data/<split>/<shard>.parquet`` (or ``<path>/data/<shard>.parquet`` when
      unsplit) with exact ``meds.DataSchema`` (``subject_id: int64``,
      ``time: timestamp[us]`` timezone-naive, ``code: string``, ``numeric_value: float32``,
      and optional ``text_value: string``), sorted by ``(subject_id, time NULLS FIRST, code)``.
    - ``<path>/metadata/dataset.json`` (``meds.DatasetMetadataSchema``).
    - ``<path>/metadata/codes.parquet`` (``meds.CodeMetadataSchema`` with OMOP concept
      descriptions and optional direct ``concept_ancestor`` ``parent_codes``).
    - ``<path>/metadata/subject_splits.parquet`` whenever ``partition``, ``DevelopmentResult``,
      or ``default_split`` is provided.
    - Optional ``labels_dir``: when given alongside a `PredictionData`, `DevelopmentResult`,
      or `ValidationResult`, also exports matching MEDS task labels mirroring the exact
      shards written under ``<path>/data/`` for turnkey `MEDS-Tab` / `MEDS-DEV` runs.

    Args:
        cdm: Open `CdmDatabase` connection.
        path: Output MEDS dataset root directory.
        source: Optional scope restricting export to specific subjects: a `PredictionData`,
            `DevelopmentResult`, `ValidationResult`, or 1D sequence/array of OMOP
            ``person_id`` integers. ``None`` exports every person in ``cdm.person``.
        partition: Optional `Partition` (defaults to ``source.partition`` when ``source``
            is a `DevelopmentResult`). Organizes shards under ``data/{train,tuning,held_out}/``
            and writes ``metadata/subject_splits.parquet``.
        domains: Clinical OMOP domains to export. Defaults to all 7 standard event domains:
            ``("condition", "drug", "procedure", "measurement", "observation", "device",
            "visit")``.
        code_format: ``"vocabulary"`` (default, formats OMOP concepts as
            ``"<vocabulary_id>/<concept_code>"`` with ``"OMOP/<concept_id>"`` fallback,
            matching ``OMOP_MEDS`` / ``meds_etl``) or ``"concept_id"``
            (``"OMOP/<concept_id>"``).
        date_time_of_day: Naive time of day attached to ``DATE``-only OMOP records when no
            ``*_datetime`` is available (default ``00:00:00`` so day-0 events fall strictly
            after ``prediction_time="prior_day_end"``).
        use_datetimes: When ``True`` (default), prefer OMOP ``*_datetime`` columns where
            present and non-null, falling back to ``*_date`` + ``date_time_of_day``.
        include_static: Emit timeless (``time=NULL``) demographic events (gender, race,
            ethnicity) and ``MEDS_BIRTH`` from the ``person`` table.
        include_death: Emit ``MEDS_DEATH`` events from the ``death`` table if present.
        include_end_events: Also emit ``<code>//END`` events for domains with end dates
            (conditions, drugs, visits, devices).
        include_units: Qualify numeric measurements/observations with non-zero
            ``unit_concept_id`` as ``"<base_code>//<unit_code>"`` so values in different
            units do not mix.
        include_text_values: Include optional ``text_value: string`` extension column for
            ``value_as_string`` on measurements and observations.
        include_parent_codes: Populate ``parent_codes`` in ``metadata/codes.parquet`` from
            direct ``concept_ancestor`` parents (``min_levels_of_separation = 1``).
        tuning_fold: Which training fold maps to ``"tuning"`` when exporting a `Partition`
            (default ``0``; ``None`` maps all training folds to ``"train"``).
        default_split: When exporting without a `Partition`, optionally assign every subject
            to ``"train"``, ``"tuning"``, or ``"held_out"`` and write
            ``metadata/subject_splits.parquet`` + ``data/<default_split>/*.parquet``.
        shard_size: Maximum distinct subjects per Parquet shard (default ``50_000``).
            Ignored when ``n_shards`` is set.
        n_shards: Optional explicit number of shards (per split when partitioned, or total
            when unsplit).
        labels_dir: Optional output directory to also write matching `export_labels` shards
            mirroring ``<path>/data/``. Requires ``source`` to be `PredictionData`,
            `DevelopmentResult`, or `ValidationResult`.
        prediction_time: Passed through to `export_labels` when ``labels_dir`` is set.
        include_unused: Passed through to `export_labels` when ``labels_dir`` is set.
        dataset_name: Optional ``dataset_name`` for ``metadata/dataset.json`` (defaults to
            ``cdm.source.cdm_source_name`` or ``cdm.source.name``).
        dataset_version: ``dataset_version`` string for ``metadata/dataset.json``.

    Returns:
        A `BridgeReport` summarizing exported shards, events, codes, metadata, and any
        skipped optional OMOP tables.

    Raises:
        SpecError: On invalid arguments, unknown domains/formats, timezone-aware
            ``date_time_of_day``, or ``labels_dir`` without a labelled ``source``.
        DataError: If ``path`` is an existing regular file, no subjects exist, or the
            ``partition`` does not match ``source``.
        DatabaseError: If an OMOP SQL query fails.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from prognos.bridge.meds import _META_SCHEMA, _META_VERSION, _split_schema, export_labels

    expect(cdm, CdmDatabase, function="export_dataset", argument="cdm")
    cdm._require_open()
    target = expect_path(path, function="export_dataset", argument="path")
    if target.exists() and not target.is_dir():
        raise DataError(
            message(
                f"Output path {str(target)!r} is an existing file, not a directory.",
                "export_dataset writes a MEDS dataset directory (data/, metadata/).",
                "Pass a directory path.",
                str(target),
            )
        )
    if partition is not None:
        expect(partition, Partition, function="export_dataset", argument="partition")
    if isinstance(domains, (str, bytes)):
        raise SpecError(
            message(
                "domains must be a sequence of domain names, not a string.",
                f"Valid domains are {list(DEFAULT_MEDS_DOMAINS)}.",
                "Pass a tuple or list such as ('condition', 'drug', 'measurement').",
                domains,
            )
        )
    dedup_domains: list[MedDomain] = []
    for dom in domains:
        if dom not in _VALID_DOMAINS:
            raise SpecError(
                message(
                    f"Unknown OMOP domain {dom!r} in domains.",
                    f"Supported domains are {list(DEFAULT_MEDS_DOMAINS)}.",
                    "Remove the unknown domain or pick from the supported list.",
                    dom,
                )
            )
        if dom not in dedup_domains:
            dedup_domains.append(dom)
    if not dedup_domains and not include_static and not include_death:
        raise SpecError(
            message(
                "Nothing selected to export.",
                "domains is empty and both include_static and include_death are False.",
                "Include at least one domain, or enable include_static / include_death.",
                None,
            )
        )
    if code_format not in ("vocabulary", "concept_id"):
        raise SpecError(
            message(
                f"Unknown code_format {code_format!r}.",
                "code_format controls how OMOP concept_id values are encoded as MEDS codes.",
                "Pass 'vocabulary' or 'concept_id'.",
                code_format,
            )
        )
    if not isinstance(date_time_of_day, datetime.time) or date_time_of_day.tzinfo is not None:
        raise SpecError(
            message(
                "date_time_of_day must be a timezone-naive datetime.time.",
                "MEDS event timestamps must be timezone-naive timestamp[us].",
                "Pass a naive datetime.time such as datetime.time(0, 0, 0).",
                date_time_of_day,
            )
        )
    if default_split is not None and default_split not in _VALID_MEDS_SPLITS:
        raise SpecError(
            message(
                f"Unknown default_split {default_split!r}.",
                "MEDS subject splits use 'train', 'tuning', or 'held_out'.",
                "Pass default_split='held_out', 'train', 'tuning', or None.",
                default_split,
            )
        )
    expect_count(shard_size, function="export_dataset", argument="shard_size", minimum=1)
    if n_shards is not None:
        expect_count(n_shards, function="export_dataset", argument="n_shards", minimum=1)
    if labels_dir is not None and not isinstance(
        source, (PredictionData, DevelopmentResult, ValidationResult)
    ):
        raise SpecError(
            message(
                "labels_dir requires source to be a PredictionData, DevelopmentResult, or "
                "ValidationResult.",
                "MEDS task labels need cohort index_date and outcome values from a labelled "
                "extraction.",
                "Pass source=pop_data (from meds.extract_population or pg.extract), or leave "
                "labels_dir=None.",
                type(source).__name__,
            )
        )
    has_effective_partition = partition is not None or isinstance(source, DevelopmentResult)
    if labels_dir is not None and has_effective_partition and include_unused:
        raise SpecError(
            message(
                "include_unused=True cannot be combined with a partitioned export_dataset and "
                "labels_dir.",
                "Partitioned MEDS datasets place active subjects into train/, tuning/, and "
                "held_out/; unused-only subjects have no split.",
                "Leave include_unused=False, or call export_labels(..., include_unused=True) "
                "separately with layout='single'.",
                include_unused,
            )
        )
    if dataset_name is not None and not isinstance(dataset_name, str):
        raise SpecError(
            message(
                "dataset_name must be a string or None.",
                "It populates metadata/dataset.json.",
                "Pass a string name or leave dataset_name=None.",
                dataset_name,
            )
        )
    if not isinstance(dataset_version, str) or not dataset_version:
        raise SpecError(
            message(
                "dataset_version must be a non-empty string.",
                "It populates metadata/dataset.json.",
                "Pass a version string such as '0.1.0'.",
                dataset_version,
            )
        )

    shard_plan, split_assignment, eff_partition, dropped = _plan_shards(
        cdm,
        source=source,
        partition=partition,
        tuning_fold=tuning_fold,
        default_split=default_split,
        shard_size=shard_size,
        n_shards=n_shards,
    )

    adapter = cdm._adapter
    cdm_schema = cdm.cdm_schema
    date_tod_us = _time_to_us(date_time_of_day)

    person_cols = _probe_table_columns(adapter, cdm_schema, "person") if include_static else None
    if include_static and person_cols is None:
        dropped.append("Skipped static demographics / MEDS_BIRTH: person table not found.")
    death_cols = _probe_table_columns(adapter, cdm_schema, "death") if include_death else None
    if include_death and death_cols is None:
        dropped.append("Skipped MEDS_DEATH: death table not found in CDM schema.")

    active_domains: list[tuple[_DomainTableSpec, set[str]]] = []
    for dom in dedup_domains:
        spec = _DOMAIN_SPECS[dom]
        tcols = _probe_table_columns(adapter, cdm_schema, spec.table)
        if tcols is None:
            dropped.append(f"Skipped domain {dom!r}: table {spec.table!r} not found in CDM schema.")
        else:
            active_domains.append((spec, tcols))

    concept_table_exists = adapter.table_exists(cdm_schema, "concept")
    if not concept_table_exists:
        dropped.append(
            "OMOP concept table not found: fell back to 'OMOP/<concept_id>' codes without "
            "concept descriptions."
        )
    ancestor_table_exists = (
        adapter.table_exists(cdm_schema, "concept_ancestor") if include_parent_codes else False
    )
    if include_parent_codes and not ancestor_table_exists:
        dropped.append(
            "OMOP concept_ancestor table not found: metadata/codes.parquet parent_codes left null."
        )

    concept_cache: dict[int, tuple[str, str | None]] = {}
    observed_codes: dict[str, tuple[str | None, int | None, str | None]] = {}
    total_events = 0
    total_subjects = sum(int(sids.size) for _, sids in shard_plan)

    with ScratchSpace(adapter) as scratch:
        with progress_scope(
            f"Exporting MEDS dataset ({safe_log_count(total_subjects)} subjects, "
            f"{len(shard_plan)} shard(s))"
        ) as prog:
            for shard_i, (rel_path, shard_sids) in enumerate(shard_plan, start=1):
                prog.update(
                    f"Exporting MEDS shard {shard_i}/{len(shard_plan)}: {rel_path.as_posix()}"
                )
                shard_tbl = _build_shard_events(
                    adapter,
                    scratch,
                    cdm_schema,
                    shard_sids,
                    active_domains=active_domains,
                    person_cols=person_cols,
                    death_cols=death_cols,
                    concept_table_exists=concept_table_exists,
                    code_format=code_format,
                    date_tod_us=date_tod_us,
                    use_datetimes=use_datetimes,
                    include_static=include_static,
                    include_death=include_death,
                    include_end_events=include_end_events,
                    include_units=include_units,
                    include_text_values=include_text_values,
                    concept_cache=concept_cache,
                    observed_codes=observed_codes,
                )
                dst = target / "data" / rel_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(shard_tbl, dst)
                total_events += shard_tbl.num_rows

        n_codes = _write_codes_metadata(
            adapter,
            scratch,
            cdm_schema,
            target,
            observed_codes=observed_codes,
            concept_cache=concept_cache,
            concept_table_exists=concept_table_exists,
            ancestor_table_exists=ancestor_table_exists,
            include_parent_codes=include_parent_codes,
            code_format=code_format,
        )

    _write_dataset_metadata(
        cdm,
        target,
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        code_format=code_format,
        date_time_of_day=date_time_of_day,
        include_text_values=include_text_values,
    )

    transferred: list[str] = [
        f"Wrote {total_events} MEDS events for {total_subjects} subjects across "
        f"{len(shard_plan)} shard(s) in {target / 'data'}",
        f"Exported domains: {', '.join(spec.domain for spec, _ in active_domains) or '(none)'} "
        f"(code_format={code_format!r}, date_time_of_day={date_time_of_day.isoformat()})",
        f"Wrote metadata/codes.parquet ({n_codes} unique codes) and metadata/dataset.json",
    ]

    if split_assignment is not None:
        split_sids, split_vals = split_assignment
        split_meta: dict[bytes | str, bytes | str] = {
            _META_SCHEMA: b"meds.subject_split_schema",
            _META_VERSION: prognos_version().encode("utf-8"),
        }
        split_tbl = pa.table(
            [
                pa.array(split_sids, type=pa.int64()),
                pa.array(split_vals, type=pa.string()),
            ],
            schema=_split_schema(split_meta),
        )
        split_dst = target / "metadata" / "subject_splits.parquet"
        split_dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(split_tbl, split_dst)
        counts = {name: split_vals.count(name) for name in _VALID_MEDS_SPLITS if name in split_vals}
        summary = ", ".join(f"{k}={v}" for k, v in counts.items())
        transferred.append(
            f"Wrote metadata/subject_splits.parquet ({split_tbl.num_rows} subjects: {summary})"
        )

    if labels_dir is not None:
        assert isinstance(source, (PredictionData, DevelopmentResult, ValidationResult))
        label_rep = export_labels(
            source,
            labels_dir,
            partition=eff_partition,
            prediction_time=prediction_time,
            include_unused=include_unused,
            layout="match_meds",
            meds_dir=target,
            tuning_fold=tuning_fold,
        )
        transferred.extend(label_rep.transferred)
        dropped.extend(label_rep.dropped)

    if not include_end_events and any(spec.end_date_col is not None for spec, _ in active_domains):
        dropped.append(
            "Event end timestamps (condition/drug/visit/device end dates) omitted "
            "(pass include_end_events=True to emit //END events)."
        )
    if not include_text_values and any(
        spec.value_string_col is not None for spec, _ in active_domains
    ):
        dropped.append(
            "String measurement/observation values (value_as_string) omitted "
            "(pass include_text_values=True to include the text_value column)."
        )

    return BridgeReport(transferred=tuple(transferred), dropped=tuple(dropped))
