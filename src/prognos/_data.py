"""Extracted data: the labelled population and its covariates."""

from __future__ import annotations

import dataclasses
import html
import json
import logging
import os
import shutil
import tempfile
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np

from prognos._codec import decode, encode
from prognos._cohorts import (
    GENERATED_COHORT_TABLE,
    definition_cohort_id,
    definition_sha256,
    ensure_generated_cohorts,
    scoped_generated_cohorts,
    validate_definition_cohorts,
)
from prognos._database import CdmDatabase, DataSource
from prognos._db import covariates as covariate_sql
from prognos._db.connection import ScratchSpace
from prognos._db.covariates import (
    DATABRICKS_BROADCAST_MAX_ROWS,
    _ExtractedCovariates,
    covariates_schema,
    reference_schema,
    run_analyses_disk_backed,
)
from prognos._db.population import (
    SEX_CATEGORIES,
    Labelled,
    StepCounts,
    cohort_fingerprint_sql,
    cohort_persons_sql,
    cohort_rows_sql,
    label,
    outcomes_sql,
    population_schema,
    prior_outcomes_sql,
    sample_persons,
    select_new,
    subsample_labelled,
)
from prognos._engine.cache import cache_entry, spec_hash, store_entry
from prognos._engine.native import native_module
from prognos._engine.parquet import read_parquet, write_parquet
from prognos._errors import (
    CohortError,
    DatabaseError,
    DataError,
    SpecError,
    check_format,
    expect,
    expect_count,
    expect_path,
    message,
)
from prognos._problem import Cohort, Problem
from prognos._progress import (
    progress_scope,
    safe_log_count,
    safe_outcome_count,
)
from prognos._progress import warn as _progress_warn
from prognos._provenance import (
    Provenance,
    capture_provenance,
    provenance_from_dict,
    provenance_to_dict,
    source_from_dict,
    source_to_dict,
)
from prognos._seeds import derive_seed
from prognos._sqlopt.config import resolve_config
from prognos.covariates import CohortPresence, Covariates
from prognos.extend import ExtractionContext

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray
    from scipy.sparse import csr_array, sparray

    from prognos._engine.events import EventArrays

logger = logging.getLogger("prognos")

_FORMAT_VERSION = (1, 0)
"""The format of the data directory this version writes: ``prognos.prediction_data/1.0``."""
_ROWS_TABLE = "prognos_cohort_rows"
_SAMPLE_TABLE = "prognos_sample"
_OUTCOME_SCOPE_TABLE = "prognos_outcome_scope"
_COV_SCOPE_TABLE = "prognos_cov_scope"
_EXTRACTION_FORMAT = 2
"""Part of the cache key. Raise it whenever the SQL of an analysis, or what ``extract``
stores, changes, so that a cache written by an older prognos is not reused."""

_ROWS_FILE = "cohort_rows.parquet"
_COVARIATES_FILE = "covariates.parquet"
_REFERENCE_FILE = "covariate_reference.parquet"
_POPULATION_FILE = "population.parquet"
_SAMPLE_META_FILE = "outcome_sample.json"
_COHORT_ROW_IDS_FILE = "cohort_row_ids.parquet"
_ENTRY_FILES = (_ROWS_FILE, _COVARIATES_FILE, _REFERENCE_FILE)
_OUTCOME_SAMPLE_ENTRY_FILES = (
    _POPULATION_FILE,
    _SAMPLE_META_FILE,
    _COHORT_ROW_IDS_FILE,
    _COVARIATES_FILE,
    _REFERENCE_FILE,
)

__all__ = [
    "Attrition",
    "AttritionStep",
    "CovariateData",
    "PopulationSummary",
    "PredictionData",
    "count_population",
    "extract",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class AttritionStep:
    """One step that can remove cohort entries from the population.

    Attributes:
        step: A stable identifier, such as ``"in_observation"``, ``"first_entry_only"``,
            ``"min_prior_observation"``, ``"prior_outcome"``, ``"outcome_before_risk"`` or
            ``"incomplete_follow_up"``.
        description: The same in words.
        entries: Cohort entries remaining after the step.
        persons: Distinct people remaining after the step.
        outcomes: Remaining entries with the outcome in their time-at-risk.
        removed_entries: Cohort entries this step removed.
        removed_persons: People who had entries before this step and have none after it.

    The counts are ``None`` where they were suppressed: in the attrition of a model that
    was saved with a minimum cell count, a row with a count below the minimum is blanked.
    """

    step: str
    description: str
    entries: int | None
    persons: int | None
    outcomes: int | None
    removed_entries: int | None
    removed_persons: int | None


class Attrition:
    """How the population shrank, one row per step, in the order the steps ran.

    Every standard step is listed even if it removed nobody, so two attrition tables
    with the same optional filters can be compared row by row. Optional steps (such as
    ``"study_period"`` when `Problem.start_date` or `Problem.end_date` is set) are
    included only when configured.
    """

    __slots__ = ("_steps",)
    _steps: tuple[AttritionStep, ...]

    @classmethod
    def _create(cls, steps: Sequence[AttritionStep]) -> Attrition:
        self = cls.__new__(cls)
        self._steps = tuple(steps)
        return self

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Attrition) and self._steps == other._steps

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        # No counts: a repr ends up in logs and pasted tracebacks.
        return f"Attrition(steps={len(self._steps)})"

    @property
    def steps(self) -> Sequence[AttritionStep]:
        """The steps in order, starting with the target cohort as found."""
        return self._steps

    def to_arrow(self) -> pa.Table:
        """Return the attrition as an Arrow table with one row per step.

        The columns are the attributes of `AttritionStep`.
        """
        import pyarrow as pa

        fields = [f.name for f in dataclasses.fields(AttritionStep)]
        columns = {name: [getattr(step, name) for step in self._steps] for name in fields}
        return pa.table(columns, schema=_attrition_schema())

    def __arrow_c_stream__(self, requested_schema: object = None) -> object:
        """Export the attrition table via the Arrow C Stream PyCapsule interface."""
        return self.to_arrow().__arrow_c_stream__(cast("Any", requested_schema))

    def __str__(self) -> str:
        """Return the attrition as a plain-text table."""
        headers = ["step", "entries", "persons", "outcomes", "removed_entries", "removed_persons"]
        rows = [
            [
                "—"
                if (val := getattr(step, h)) is None
                else f"{val:,}"
                if isinstance(val, int) and not isinstance(val, bool)
                else str(val)
                for h in headers
            ]
            for step in self._steps
        ]
        widths = [max([len(h), *(len(r[i]) for r in rows)]) for i, h in enumerate(headers)]
        lines = [
            "  ".join(
                h.ljust(w) if i == 0 else h.rjust(w)
                for i, (h, w) in enumerate(zip(headers, widths, strict=True))
            )
        ]
        for row in rows:
            lines.append(
                "  ".join(
                    c.ljust(w) if i == 0 else c.rjust(w)
                    for i, (c, w) in enumerate(zip(row, widths, strict=True))
                )
            )
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        headers = [
            "step",
            "description",
            "entries",
            "persons",
            "outcomes",
            "removed_entries",
            "removed_persons",
        ]

        def _cell(val: object) -> str:
            if val is None:
                return "—"
            if isinstance(val, int) and not isinstance(val, bool):
                return f"{val:,}"
            return str(val)

        head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
        body = "".join(
            "<tr>"
            + "".join(f"<td>{html.escape(_cell(getattr(step, h)))}</td>" for h in headers)
            + "</tr>"
            for step in self._steps
        )
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


class CovariateData:
    """Sparse covariates for a set of people, with what each covariate means."""

    __slots__ = (
        "__weakref__",
        "_all_cols_in_reference",
        "_csr",
        "_finalizer",
        "_n_rows",
        "_owner",
        "_path",
        "_reference",
        "_row_id_map",
        "_table",
        "_valid_row_ids",
    )

    _all_cols_in_reference: bool
    _csr: csr_array | None
    _finalizer: weakref.finalize[Any, Any] | None
    _owner: object | None
    _reference: pa.Table
    _row_id_map: NDArray[np.int64] | None
    _n_rows: int
    _table: pa.Table | None
    _path: Path | None
    _valid_row_ids: NDArray[np.int64] | None

    @classmethod
    def _create(
        cls,
        reference: pa.Table,
        *,
        n_rows: int,
        table: pa.Table | None = None,
        path: str | os.PathLike[str] | None = None,
        csr: csr_array | None = None,
        valid_row_ids: NDArray[np.int64] | None = None,
        all_cols_in_reference: bool = False,
        _owned_dir: str | os.PathLike[str] | None = None,
        _row_id_map: NDArray[np.int64] | None = None,
        _owner: object | None = None,
    ) -> CovariateData:
        sources = int(table is not None) + int(path is not None) + int(csr is not None)
        if sources != 1:
            raise ValueError("Give exactly one of table, path, and csr.")
        self = cls.__new__(cls)
        self._all_cols_in_reference = bool(all_cols_in_reference)
        self._reference = reference
        self._n_rows = int(n_rows)
        self._table = table
        self._path = None if path is None else Path(path)
        self._csr = csr
        self._owner = _owner
        self._finalizer = (
            weakref.finalize(self, shutil.rmtree, os.fspath(_owned_dir), ignore_errors=True)
            if _owned_dir is not None
            else None
        )
        if _row_id_map is None:
            self._row_id_map = None
        else:
            mapped = np.array(_row_id_map, dtype=np.int64, copy=True)
            mapped.flags.writeable = False
            self._row_id_map = mapped
        if valid_row_ids is None:
            self._valid_row_ids = None
        else:
            sorted_ids = np.sort(np.asarray(valid_row_ids, dtype=np.int64))
            sorted_ids.flags.writeable = False
            self._valid_row_ids = sorted_ids
        return self

    def _map_row_ids(self, row_ids: NDArray[np.int64]) -> NDArray[np.int64]:
        """Translate logical ``row_id`` values to underlying Parquet/table ``row_id`` values."""
        if self._row_id_map is None:
            return row_ids
        return np.ascontiguousarray(self._row_id_map[row_ids], dtype=np.int64)

    def __repr__(self) -> str:
        rows, columns = self.shape
        return f"CovariateData(rows={rows}, covariates={columns})"

    def _storage_label(self) -> str:
        if self._csr is not None:
            return "in-memory CSR"
        if self._table is not None:
            return "in-memory Arrow"
        return "disk-backed Parquet"

    def _analysis_breakdown(self) -> list[tuple[str, int]]:
        counts: dict[str, int] = {}
        if "analysis" in self._reference.column_names:
            for item in self._reference.column("analysis").to_pylist():
                key = str(item) if item is not None else "(unnamed)"
                counts[key] = counts.get(key, 0) + 1
        return list(counts.items())

    def __str__(self) -> str:
        """Return the covariate matrix shape, storage mode, and analysis breakdown."""
        rows, columns = self.shape
        lines = [
            f"CovariateData: {safe_log_count(rows)} entries x {columns:,} covariates "
            f"({self._storage_label()})"
        ]
        for analysis, count in self._analysis_breakdown():
            lines.append(f"  {analysis}: {count:,}")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        rows, columns = self.shape
        header = (
            f"<p><strong>CovariateData</strong>: {html.escape(safe_log_count(rows))} entries "
            f"&times; {columns:,} covariates ({html.escape(self._storage_label())})</p>"
        )
        breakdown = self._analysis_breakdown()
        if not breakdown:
            return header
        body = "".join(
            f"<tr><td>{html.escape(name)}</td><td style='text-align:right'>{count:,}</td></tr>"
            for name, count in breakdown
        )
        return (
            header
            + "<table><thead><tr><th>analysis</th><th style='text-align:right'>covariates</th>"
            + f"</tr></thead><tbody>{body}</tbody></table>"
        )

    @property
    def reference(self) -> pa.Table:
        """One row per covariate.

        Columns: ``covariate_id``, ``name``, ``analysis``, ``concept_id``, ``window_start``,
        ``window_end``, ``is_binary`` and ``missing_means_zero``.
        """
        return self._reference

    @property
    def shape(self) -> tuple[int, int]:
        """Number of rows (cohort entries) and number of covariates."""
        return (self._n_rows, self._reference.num_rows)

    def to_arrow(self) -> pa.Table:
        """Return the covariates in long format.

        Columns: ``row_id``, ``covariate_id``, ``value`` and, for dated events,
        ``day_offset`` (days before the index date; null for covariates without a date).
        """
        if self._table is not None:
            return self._table
        if self._csr is not None:
            import pyarrow as pa

            mat = self._csr
            ids = np.asarray(
                self._reference.column("covariate_id").to_numpy(zero_copy_only=False),
                dtype=np.int64,
            )
            row_ids = np.repeat(np.arange(self._n_rows, dtype=np.int32), np.diff(mat.indptr))
            cov_ids = ids[mat.indices]
            vals = mat.data.astype(np.float32, copy=False)
            return pa.table(
                [
                    pa.array(row_ids, type=pa.int32()),
                    pa.array(cov_ids, type=pa.int64()),
                    pa.array(vals, type=pa.float32()),
                    pa.nulls(vals.size, type=pa.int32()),
                ],
                schema=covariates_schema(),
            )
        assert self._path is not None
        table = read_parquet(self._path, covariates_schema())
        if self._row_id_map is not None:
            table = _remap_covariates(table, self._row_id_map)
        if not self._all_cols_in_reference and table.num_rows > 0:
            import pyarrow.compute as pc

            keep = pc.is_in(
                table.column("covariate_id"), value_set=self._reference.column("covariate_id")
            )
            table = table.filter(keep)
        return table

    def __arrow_c_stream__(self, requested_schema: object = None) -> object:
        """Export the long-format covariates via the Arrow C Stream PyCapsule interface."""
        return self.to_arrow().__arrow_c_stream__(cast("Any", requested_schema))

    def to_csr(
        self, *, row_ids: Sequence[int] | NDArray[np.integer[Any]] | None = None
    ) -> csr_array:
        """Return the covariates as a SciPy CSR array. Nothing is made dense.

        A binary covariate that occurs several times for one entry (such as a concept
        recorded on several days, from `Events`) is 1, not
        the number of records. A numeric covariate whose absence does not mean zero
        (reference column ``missing_means_zero`` false) is not stored where it is absent,
        and a recorded value of exactly 0 is kept as a stored entry, so the two can be
        told apart; the default preprocessing imputes only the absent ones.

        Args:
            row_ids: The rows to include, in this order. Defaults to every row in
                ascending ``row_id`` order.

        Returns:
            A matrix whose columns follow the order of `reference`.

        Raises:
            DataError: If a row id is not one of this data's rows.
        """
        ids = np.asarray(self._reference.column("covariate_id").to_numpy(), dtype=np.int64)
        if row_ids is None:
            row_ids = (
                np.arange(self._n_rows, dtype=np.int64)
                if self._valid_row_ids is None
                else self._valid_row_ids
            )
        return self._to_csr(row_ids=np.asarray(row_ids, dtype=np.int64), covariate_ids=ids)

    def _validate_row_ids(self, row_ids: NDArray[np.int64]) -> None:
        if self._valid_row_ids is None:
            outside = (row_ids < 0) | (row_ids >= self._n_rows)
            detail = (
                "This dataset has 0 rows."
                if self._n_rows == 0
                else (
                    f"The rows are numbered from 0 to {self._n_rows - 1}; any other row id "
                    "would give an empty row, as if the entry had no covariates."
                )
            )
        elif row_ids.size == 0:
            return
        elif self._valid_row_ids.size == 0:
            outside = np.ones(row_ids.size, dtype=bool)
            detail = "Every row id must belong to the population."
        else:
            pos = np.clip(
                np.searchsorted(self._valid_row_ids, row_ids),
                0,
                self._valid_row_ids.size - 1,
            )
            outside = self._valid_row_ids[pos] != row_ids
            detail = "Every row id must belong to the population."
        if bool(np.any(outside)):
            raise DataError(
                message(
                    "Some row ids are not rows of this data.",
                    detail,
                    "Pass row ids from data.population or from a partition made on this data.",
                    row_ids[outside][:5].tolist(),
                )
            )

    def _to_csr(
        self,
        *,
        row_ids: NDArray[np.int64],
        covariate_ids: NDArray[np.int64],
        dtype: Literal["float32", "float64"] = "float64",
    ) -> csr_array:
        """Return the matrix for some rows and some covariates, in the orders given.

        A covariate that this data does not have is a column of zeros, which is how a
        model's covariates are lined up on data from another database.
        """
        import pyarrow as pa
        import pyarrow.compute as pc

        from prognos._engine.csr import csr_from_parquet, csr_from_table

        self._validate_row_ids(row_ids)
        ref_ids = np.asarray(
            self._reference.column("covariate_id").to_numpy(zero_copy_only=False),
            dtype=np.int64,
        )
        bin_col = self._reference.column("is_binary")
        if bin_col.null_count:
            bin_col = bin_col.fill_null(pa.scalar(False, type=pa.bool_()))
        ref_bin = np.asarray(bin_col.to_numpy(zero_copy_only=False), dtype=np.bool_)
        same_cols = bool(np.array_equal(covariate_ids, ref_ids))
        if same_cols:
            binary = ref_bin
        elif ref_ids.size == 0 or covariate_ids.size == 0:
            binary = np.zeros(covariate_ids.size, dtype=np.bool_)
        else:
            idx_arr = pc.index_in(
                pa.array(covariate_ids, type=pa.int64()),
                value_set=pa.array(ref_ids, type=pa.int64()),
            )
            idx = np.asarray(
                idx_arr.fill_null(-1).to_numpy(zero_copy_only=False),
                dtype=np.int32,
            )
            binary = np.where(idx >= 0, ref_bin[np.maximum(idx, 0)], False)
        all_cols_known = same_cols and self._all_cols_in_reference
        if self._csr is not None:
            return _slice_csr_covariates(
                self._csr,
                ref_ids=ref_ids,
                row_ids=row_ids,
                covariate_ids=covariate_ids,
                same_cols=same_cols,
                dtype=dtype,
            )
        if self._table is not None:
            raw_rows = self._map_row_ids(row_ids)
            return csr_from_table(
                self._table,
                row_ids=raw_rows,
                covariate_ids=covariate_ids,
                binary=binary,
                all_cols_known=all_cols_known,
                dtype=dtype,
            )
        assert self._path is not None
        raw_rows = self._map_row_ids(row_ids)
        return csr_from_parquet(
            self._path,
            row_ids=raw_rows,
            covariate_ids=covariate_ids,
            binary=binary,
            all_cols_known=all_cols_known,
            dtype=dtype,
        )

    def _has_dated_events(self) -> bool:
        """Return whether selected covariates may contain non-null ``day_offset``."""
        if self._csr is not None:
            return False
        if not self._all_cols_in_reference:
            if self._reference.num_rows == 0:
                return False
            non_dated_prefixes = (
                "Demographics",
                "Concepts",
                "ConceptCounts",
                "MeasurementValues",
                "RiskScore",
                "CohortPresence",
            )
            analyses = self._reference.column("analysis").to_pylist()
            if all(isinstance(a, str) and a.startswith(non_dated_prefixes) for a in analyses):
                return False
        if self._table is not None:
            return (
                "day_offset" in self._table.column_names
                and self._table.column("day_offset").null_count < self._table.num_rows
            )
        assert self._path is not None
        from prognos._engine.events import _parquet_has_dated_events

        return _parquet_has_dated_events(self._path)

    def _try_stream_present_counts(self, *, row_ids: NDArray[np.int64]) -> NDArray[np.int64] | None:
        """Stream per-column present counts over ``row_ids`` directly from sorted Parquet."""
        native = native_module()
        if native is None or self._path is None:
            return None
        import pyarrow as pa
        import pyarrow.parquet as pq

        self._validate_row_ids(row_ids)
        unique_rows = np.asarray(row_ids, dtype=np.int64)
        if not _all_unique_int(unique_rows):
            return None
        unique_rows = self._map_row_ids(unique_rows)
        cov_ids = np.asarray(
            self._reference.column("covariate_id").to_numpy(zero_copy_only=False),
            dtype=np.int64,
        )
        bin_col = self._reference.column("is_binary")
        if bin_col.null_count:
            bin_col = bin_col.fill_null(pa.scalar(False, type=pa.bool_()))
        is_binary = np.asarray(bin_col.to_numpy(zero_copy_only=False), dtype=np.bool_)
        zero_col = self._reference.column("missing_means_zero")
        if zero_col.null_count:
            zero_col = zero_col.fill_null(pa.scalar(True, type=pa.bool_()))
        absence_is_unknown = ~np.asarray(zero_col.to_numpy(zero_copy_only=False), dtype=np.bool_)
        acc = native.PresentCountsAccumulator(
            np.ascontiguousarray(unique_rows, dtype=np.int64),
            np.ascontiguousarray(cov_ids, dtype=np.int64),
            np.ascontiguousarray(is_binary, dtype=np.bool_),
            np.ascontiguousarray(absence_is_unknown, dtype=np.bool_),
        )
        with pq.ParquetFile(self._path) as pf:
            for batch in pf.iter_batches(
                batch_size=2_000_000, columns=["row_id", "covariate_id", "value"]
            ):
                if batch.num_rows == 0:
                    continue
                r_col, c_col, v_col = batch.column(0), batch.column(1), batch.column(2)
                if (
                    r_col.null_count
                    or c_col.null_count
                    or v_col.null_count
                    or not pa.types.is_integer(r_col.type)
                    or not pa.types.is_integer(c_col.type)
                    or not (pa.types.is_floating(v_col.type) or pa.types.is_integer(v_col.type))
                ):
                    return None
                r = r_col.to_numpy(zero_copy_only=False)
                if r.dtype not in (np.int32, np.int64):
                    r = r.astype(np.int64, copy=False)
                c = c_col.to_numpy(zero_copy_only=False)
                if c.dtype not in (np.int32, np.int64):
                    c = c.astype(np.int64, copy=False)
                v = v_col.to_numpy(zero_copy_only=False)
                if v.dtype not in (np.float32, np.float64):
                    v = v.astype(np.float64, copy=False)
                if not acc.update_batch(r, c, v):
                    return None
        return acc.finish()

    def _present_counts(self, *, row_ids: NDArray[np.int64]) -> NDArray[np.int64]:
        """Return per-column present counts over ``row_ids`` without materializing long Arrow.

        Matches ``RemoveRareCovariates``: a covariate with ``missing_means_zero=True`` counts
        non-zero entries; a covariate with ``missing_means_zero=False`` counts stored entries
        (including recorded zeros).
        """
        import pyarrow as pa

        n_cols = int(self._reference.num_rows)
        rows = np.asarray(row_ids, dtype=np.int64)
        if n_cols == 0 or rows.size == 0:
            return np.zeros(n_cols, dtype=np.int64)
        if rows.size > 1 and not bool(np.all(rows[1:] > rows[:-1])):
            rows = np.unique(rows)

        if self._path is not None:
            streamed = self._try_stream_present_counts(row_ids=rows)
            if streamed is not None:
                return streamed

        unk: NDArray[np.bool_] | None = None
        if "missing_means_zero" in self._reference.column_names:
            zero_col = self._reference.column("missing_means_zero")
            if zero_col.null_count:
                zero_col = zero_col.fill_null(pa.scalar(True, type=pa.bool_()))
            unk_arr = ~np.asarray(zero_col.to_numpy(zero_copy_only=False), dtype=np.bool_)
            if bool(np.any(unk_arr)):
                unk = unk_arr

        native = native_module()
        if self._csr is not None:
            self._validate_row_ids(rows)
            mapped = self._map_row_ids(rows)
            if mapped.size == self._csr.shape[0] and bool(
                np.array_equal(mapped, np.arange(mapped.size, dtype=np.int64))
            ):
                indices, values = self._csr.indices, self._csr.data
            elif native is not None:
                _, indices, values = native.take_csr_rows(
                    self._csr.indptr, self._csr.indices, self._csr.data, mapped
                )
            else:
                sub = self._csr[mapped]
                indices, values = sub.indices, sub.data
        else:
            ref_ids = np.asarray(
                self._reference.column("covariate_id").to_numpy(zero_copy_only=False),
                dtype=np.int64,
            )
            sub = self._to_csr(row_ids=rows, covariate_ids=ref_ids, dtype="float64")
            indices, values = sub.indices, sub.data

        if values.size == 0:
            return np.zeros(n_cols, dtype=np.int64)
        if native is not None:
            counts_native: NDArray[np.int64] = native.present_counts_csr(
                indices, values, unk, n_cols
            )
            return counts_native
        if not bool(np.any(values == 0)):
            return np.bincount(indices, minlength=n_cols).astype(np.int64)
        if unk is None:
            return np.bincount(indices[values != 0], minlength=n_cols).astype(np.int64)
        nonzero = np.bincount(indices[values != 0], minlength=n_cols)
        stored = np.bincount(indices, minlength=n_cols)
        return np.where(unk, stored, nonzero).astype(np.int64)

    def _to_events(
        self,
        *,
        row_ids: NDArray[np.int64],
        covariate_ids: NDArray[np.int64],
        selected_rows_only: bool = False,
    ) -> EventArrays | None:
        """Return dated events for some rows and some covariates, or ``None`` if undated."""
        from prognos._engine.events import events_from_parquet, events_from_table

        self._validate_row_ids(row_ids)
        if self._csr is not None:
            return None
        if self._table is not None:
            return events_from_table(
                self._table,
                row_ids=self._map_row_ids(row_ids),
                covariate_ids=covariate_ids,
                selected_rows_only=selected_rows_only,
            )
        assert self._path is not None
        return events_from_parquet(
            self._path,
            row_ids=self._map_row_ids(row_ids),
            covariate_ids=covariate_ids,
            selected_rows_only=selected_rows_only,
        )


class PredictionData:
    """The labelled population for one problem, with its covariates and attrition.

    Produced by `extract`. It holds patient-level data and never leaves the site:
    it can be saved and loaded locally, but it cannot be exported.

    Example:
        >>> import prognos as pg
        >>> data = pg.PredictionData.load("data/gi_bleed")  # doctest: +SKIP
        >>> data.covariate_summary()  # doctest: +SKIP
    """

    __slots__ = (
        "_attrition",
        "_covariate_data",
        "_covariate_summary_cache",
        "_covariates",
        "_population",
        "_problem",
        "_provenance",
        "_source",
    )

    _problem: Problem
    _covariates: Covariates
    _population: pa.Table
    _attrition: Attrition
    _covariate_data: CovariateData
    _covariate_summary_cache: pa.Table | None
    _source: DataSource | None
    _provenance: Provenance

    @classmethod
    def _create(
        cls,
        *,
        problem: Problem,
        covariates: Covariates,
        population: pa.Table,
        attrition: Attrition,
        covariate_data: CovariateData,
        source: DataSource | None,
        provenance: Provenance,
    ) -> PredictionData:
        self = cls.__new__(cls)
        self._problem = problem
        self._covariates = covariates
        self._population = population
        self._attrition = attrition
        self._covariate_data = covariate_data
        self._covariate_summary_cache = None
        self._source = source
        self._provenance = provenance
        return self

    def __repr__(self) -> str:
        n = self._population.num_rows
        return f"PredictionData(entries={n}, covariates={self._covariate_data.shape[1]})"

    def __len__(self) -> int:
        """Return the number of cohort entries in the population."""
        return int(self._population.num_rows)

    @property
    def n(self) -> int:
        """The number of cohort entries in the population."""
        return int(self._population.num_rows)

    @property
    def n_outcomes(self) -> int:
        """The number of cohort entries with the outcome."""
        import pyarrow.compute as pc

        return int(pc.sum(self._population.column("outcome")).as_py() or 0)

    def to_csr(
        self, *, row_ids: Sequence[int] | NDArray[np.integer[Any]] | None = None
    ) -> csr_array:
        """Return the covariates as a SciPy CSR array (shortcut for ``covariate_data.to_csr``)."""
        if row_ids is None:
            return self._covariate_data.to_csr()
        return self._covariate_data.to_csr(row_ids=np.asarray(row_ids, dtype=np.int64))

    @property
    def problem(self) -> Problem:
        """The problem the population was labelled for."""
        return self._problem

    @property
    def covariates(self) -> Covariates:
        """The covariate specification that was asked for."""
        return self._covariates

    @property
    def population(self) -> pa.Table:
        """One row per cohort entry that passed the population rules.

        Columns: ``row_id`` (numbered from 0 within this extraction; the lasting identity
        of an entry is its ``person_id`` and ``index_date``), ``person_id``,
        ``index_date``, ``outcome`` (true if the outcome is in the time-at-risk and
        before the end of follow-up), ``days_to_outcome`` (from the index date; null if
        none), ``days_at_risk`` (days observed at risk, counted from the first day at
        risk, which is day 1, so at least 1), ``follow_up_complete`` (true when the
        whole time-at-risk is observed), ``age``, ``sex``, and ``race`` and
        ``ethnicity`` (null where not recorded).

        Follow-up ends on the earlier of the end of the observation period that
        contains the index date and the last day of the time-at-risk.
        """
        return self._population

    @property
    def covariate_data(self) -> CovariateData:
        """The covariates of the population."""
        return self._covariate_data

    @property
    def attrition(self) -> Attrition:
        """How the population shrank from the target cohort."""
        return self._attrition

    @property
    def source(self) -> DataSource | None:
        """The database the data came from, if it is known."""
        return self._source

    @property
    def provenance(self) -> Provenance:
        """What produced this data."""
        return self._provenance

    @classmethod
    def from_arrow(
        cls,
        problem: Problem,
        *,
        population: pa.Table,
        covariates: pa.Table,
        covariate_reference: pa.Table,
        source: DataSource | None = None,
    ) -> PredictionData:
        """Build prediction data from tables that were extracted elsewhere.

        Args:
            problem: The problem the population was labelled for.
            population: A table with the columns of `population`.
            covariates: Long-format covariates, as returned by
                `CovariateData.to_arrow`.
            covariate_reference: One row per covariate, as in
                `CovariateData.reference`.
            source: Where the data came from.

        Raises:
            DataError: If a column is missing or has the wrong type.
        """
        import pyarrow.compute as pc

        expect(problem, Problem, function="PredictionData.from_arrow", argument="problem")
        if source is not None:
            expect(source, DataSource, function="PredictionData.from_arrow", argument="source")
        population = _checked_population(population)
        reference = _checked_reference(covariate_reference)
        long = _checked_covariates(covariates, population.num_rows, reference)
        n = population.num_rows
        persons = int(pc.count_distinct(population.column("person_id")).as_py() or 0)
        outcomes = int(pc.sum(population.column("outcome")).as_py() or 0)
        attrition = Attrition._create(
            (
                AttritionStep(
                    step="supplied",
                    description="Population supplied to from_arrow; no rule was applied by prognos",
                    entries=n,
                    persons=persons,
                    outcomes=outcomes,
                    removed_entries=0,
                    removed_persons=0,
                ),
            )
        )
        spec = Covariates(())
        return cls._create(
            problem=problem,
            covariates=spec,
            population=population,
            attrition=attrition,
            covariate_data=CovariateData._create(
                reference, n_rows=n, table=long, all_cols_in_reference=True
            ),
            source=source,
            provenance=capture_provenance(
                spec_hash=spec_hash({"problem": problem, "covariates": spec}),
                source=source,
                seed=0,
            ),
        )

    @classmethod
    def from_csr(
        cls,
        matrix: sparray,
        *,
        outcome: Sequence[bool | int] | NDArray[Any],
        person_ids: Sequence[int] | NDArray[np.integer[Any]] | None = None,
        days_at_risk: Sequence[int] | NDArray[np.integer[Any]] | None = None,
        covariate_ids: Sequence[int] | NDArray[np.integer[Any]] | None = None,
        covariate_names: Sequence[str] | None = None,
        is_binary: bool | Sequence[bool] | NDArray[np.bool_] = False,
        missing_means_zero: bool | Sequence[bool] | NDArray[np.bool_] = True,
        problem: Problem | None = None,
        source: DataSource | None = None,
    ) -> PredictionData:
        """Build prediction data directly from a SciPy sparse array without long-format conversion.

        The sparse array is kept in CSR form so `fit`, `split`,
        `predict`, and `covariate_summary` operate directly on the sparse
        buffers without expanding into a long Arrow table. Pass a canonical, read-only
        ``scipy.sparse.csr_array`` (with ``float32`` or ``float64`` data) to avoid
        copying the underlying buffers.

        Args:
            matrix: A 2D SciPy sparse array of shape ``(n_rows, n_covariates)``.
                Non-CSR formats (such as CSC or COO) are converted to CSR.
            outcome: 1D boolean or ``0``/``1`` outcome label for each row.
            person_ids: 1D integer person id for each row. Defaults to ``0`` through
                ``n_rows - 1`` (one entry per person).
            days_at_risk: Optional 1D positive integer follow-up duration per row (needed
                for survival models such as `CoxRegression`). Defaults to the
                problem's time-at-risk length (``365`` when ``problem`` is omitted).
            covariate_ids: Optional unique 1D integer id for each column. Defaults to
                ``0`` through ``n_covariates - 1``.
            covariate_names: Optional display name for each column. Defaults to
                ``"covariate_<id>"``.
            is_binary: Whether each column is a binary indicator (one bool for all
                columns, or a 1D boolean sequence of length ``n_covariates``). Defaults
                to ``False`` so continuous columns are scaled safely by
                `Normalize` (``0``/``1`` columns have max
                absolute value 1 and are unaffected).
            missing_means_zero: Whether absent matrix entries mean zero for each column
                (one bool or a 1D sequence of length ``n_covariates``). Defaults to
                ``True`` (standard sparse matrix semantics).
            problem: Optional `Problem` metadata. When omitted, a synthetic
                problem with fixed ``TimeAtRisk(1, max_days)`` is recorded.
            source: Optional `DataSource` describing where the data came from.

        Returns:
            CSR-backed prediction data usable with every prognos function and estimator.

        Raises:
            DataError: If ``matrix`` is not a 2D SciPy sparse matrix, contains non-finite
                values, or any array shape, uniqueness, or value check fails.

        Example:
            >>> import numpy as np
            >>> from scipy.sparse import csr_array
            >>> import prognos as pg
            >>> X = csr_array(np.eye(10, dtype=np.float32))
            >>> y = np.array([1, 0, 1, 0, 1, 0, 1, 0, 0, 0], dtype=bool)
            >>> data = pg.PredictionData.from_csr(X, outcome=y)
            >>> data.covariate_data.shape
            (10, 10)
        """
        import pyarrow as pa

        from prognos._db.population import SEX_CATEGORIES
        from prognos._problem import Cohort, TimeAtRisk

        cov_data = _covariate_data_from_csr(
            matrix,
            covariate_ids=covariate_ids,
            covariate_names=covariate_names,
            is_binary=is_binary,
            missing_means_zero=missing_means_zero,
        )
        n_rows = cov_data._n_rows
        y_arr = np.asarray(outcome)
        if y_arr.ndim != 1 or y_arr.size != n_rows:
            raise DataError(
                message(
                    "outcome must be a 1D array with one value per row of matrix.",
                    f"Expected shape ({n_rows},), got {y_arr.shape}.",
                    "Pass one boolean or 0/1 outcome value per row.",
                    y_arr.shape,
                )
            )
        if y_arr.dtype == np.bool_:
            y_bool = y_arr.astype(np.bool_, copy=False)
        else:
            if not np.issubdtype(y_arr.dtype, np.number) or not bool(
                np.all(np.isfinite(y_arr)) and np.isin(y_arr, (0, 1)).all()
            ):
                raise DataError(
                    message(
                        "outcome must contain only boolean or 0/1 values.",
                        "Each row label indicates whether the outcome occurred.",
                        "Pass a boolean array or integers 0 and 1.",
                        str(y_arr.dtype),
                    )
                )
            y_bool = (y_arr != 0).astype(np.bool_)

        if person_ids is None:
            p_arr = np.arange(n_rows, dtype=np.int64)
        else:
            p_arr = np.asarray(person_ids)
            if (
                p_arr.ndim != 1
                or p_arr.size != n_rows
                or not np.issubdtype(p_arr.dtype, np.integer)
            ):
                raise DataError(
                    message(
                        "person_ids must be a 1D integer array with one value per row.",
                        f"Expected integer array of length {n_rows}.",
                        "Pass one integer person_id per row, or omit person_ids.",
                        (p_arr.shape, str(p_arr.dtype)),
                    )
                )
            p_arr = p_arr.astype(np.int64, copy=False)

        if source is not None:
            expect(source, DataSource, function="PredictionData.from_csr", argument="source")
        if days_at_risk is None:
            default_days = (
                int(problem.time_at_risk.end) - int(problem.time_at_risk.start) + 1
                if problem is not None and problem.time_at_risk.end_anchor == "cohort_start"
                else 365
            )
            dar_arr = np.full(n_rows, max(default_days, 1), dtype=np.int32)
        else:
            dar_raw = np.asarray(days_at_risk)
            max_i32 = int(np.iinfo(np.int32).max)
            if (
                dar_raw.ndim != 1
                or dar_raw.size != n_rows
                or dar_raw.dtype == np.bool_
                or not np.issubdtype(dar_raw.dtype, np.integer)
                or (n_rows > 0 and (int(np.min(dar_raw)) < 1 or int(np.max(dar_raw)) > max_i32))
            ):
                raise DataError(
                    message(
                        "days_at_risk must be a 1D array of positive 32-bit integers "
                        f"(1..{max_i32}).",
                        "Every cohort entry must have at least 1 day at risk.",
                        "Pass positive whole days at risk for every row.",
                        (dar_raw.shape, str(dar_raw.dtype)),
                    )
                )
            dar_arr = dar_raw.astype(np.int32, copy=False)

        if problem is None:
            max_dar = int(np.max(dar_arr)) if n_rows > 0 else 365
            problem = Problem(
                target=Cohort(0),
                outcome=Cohort(0),
                time_at_risk=TimeAtRisk(1, max(max_dar, 1)),
            )
        else:
            expect(problem, Problem, function="PredictionData.from_csr", argument="problem")

        tar_start = int(problem.time_at_risk.start)
        days_to_out = np.where(y_bool, np.maximum(dar_arr + tar_start - 1, tar_start), 0).astype(
            np.int32
        )
        if days_at_risk is not None and problem.time_at_risk.end_anchor == "cohort_start":
            tar_len = max(int(problem.time_at_risk.end) - tar_start + 1, 1)
            fu_complete = dar_arr >= tar_len
        else:
            fu_complete = np.ones(n_rows, dtype=np.bool_)
        sex_dict = pa.DictionaryArray.from_arrays(
            pa.nulls(n_rows, type=pa.int8()),
            pa.array(SEX_CATEGORIES, type=pa.string()),
        )
        population = pa.table(
            [
                pa.array(np.arange(n_rows, dtype=np.int32), type=pa.int32()),
                pa.array(p_arr, type=pa.int64()),
                pa.nulls(n_rows, type=pa.date32()),
                pa.array(y_bool, type=pa.bool_()),
                pa.array(days_to_out, mask=~y_bool, type=pa.int32()),
                pa.array(dar_arr, type=pa.int32()),
                pa.array(fu_complete, type=pa.bool_()),
                pa.nulls(n_rows, type=pa.int32()),
                pa.nulls(n_rows, type=pa.int16()),
                sex_dict,
                pa.nulls(n_rows, type=pa.string()),
                pa.nulls(n_rows, type=pa.string()),
            ],
            schema=population_schema(),
        )
        n_persons = int(np.unique(p_arr).size)
        n_outcomes = int(np.count_nonzero(y_bool))
        attrition = Attrition._create(
            (
                AttritionStep(
                    step="supplied",
                    description="Population supplied to from_csr; no rule was applied by prognos",
                    entries=n_rows,
                    persons=n_persons,
                    outcomes=n_outcomes,
                    removed_entries=0,
                    removed_persons=0,
                ),
            )
        )
        spec = Covariates(())
        return cls._create(
            problem=problem,
            covariates=spec,
            population=population,
            attrition=attrition,
            covariate_data=cov_data,
            source=source,
            provenance=capture_provenance(
                spec_hash=spec_hash({"problem": problem, "covariates": spec}),
                source=source,
                seed=0,
            ),
        )

    def covariate_summary(self) -> pa.Table:
        """Return each covariate's mean and standard deviation, by outcome.

        The table is computed on the local data and is not suppressed. Columns:
        ``covariate_id``, ``name``, ``analysis``, ``count``, ``mean``, ``sd``,
        ``count_outcome``, ``mean_outcome``, ``sd_outcome``, ``count_no_outcome``,
        ``mean_no_outcome`` and ``sd_no_outcome``.

        Returns:
            One row per covariate.
        """
        if self._covariate_summary_cache is None:
            self._covariate_summary_cache = _covariate_summary(self)
        return self._covariate_summary_cache

    def select_covariates(self, smaller: Covariates) -> PredictionData:
        """Return a zero-copy view restricted to a subset `Covariates` specification.

        Avoids re-querying the database when comparing multiple feature sets (for example
        demographics-only vs full concepts, or tabular vs sequence features) extracted
        together from one superset `Covariates`. Refuses any transformation that cannot be
        answered soundly without re-querying the database (such as un-excluding concepts,
        adding descendant exclusions, narrowing ``Concepts(ancestors=True)``, or changing
        ``Events.domains`` or ``Demographics.age`` encoding).

        Raises:
            SpecError: If ``smaller`` is not a valid subset of ``self.covariates``.
        """
        import pyarrow as pa

        from prognos._db.covariates import ATTRIBUTE_CODES, analysis_identity
        from prognos.covariates import (
            CohortPresence,
            ConceptCounts,
            Concepts,
            CovariateAnalysis,
            Demographics,
            Events,
            MeasurementValues,
            RiskScore,
        )

        expect(smaller, Covariates, function="PredictionData.select_covariates", argument="smaller")
        if not smaller.analyses:
            raise SpecError(
                message(
                    "smaller covariates has no analyses.",
                    "Selecting an empty Covariates specification would leave zero covariates.",
                    "Pass a non-empty Covariates specification.",
                    smaller,
                )
            )
        if not self._covariates.analyses:
            raise SpecError(
                message(
                    "Cannot subset covariates on PredictionData without Covariates provenance.",
                    "Data created via PredictionData.from_csr has no Covariates specification to "
                    "verify subset soundness against.",
                    "Extract data with pg.extract(...) using a superset Covariates spec first.",
                    self._covariates,
                )
            )
        _check_windows(self._problem, smaller)
        _check_cohort_presence_collisions(smaller)

        # Global exclusion checks
        parent_excl = {int(c) for c in self._covariates.exclude_concepts}
        smaller_excl = {int(c) for c in smaller.exclude_concepts}
        removed_excl = parent_excl - smaller_excl
        if removed_excl:
            raise SpecError(
                message(
                    "select_covariates cannot un-exclude concepts excluded during extraction.",
                    f"Concepts {sorted(removed_excl)[:5]} were excluded when this data was "
                    "extracted and are absent from the stored covariates.",
                    "Keep all parent exclude_concepts, or extract again without excluding them.",
                    sorted(removed_excl)[:5],
                )
            )
        added_excl = smaller_excl - parent_excl
        if added_excl:
            if smaller.exclude_descendants:
                raise SpecError(
                    message(
                        "select_covariates cannot add exclude_concepts with "
                        "exclude_descendants=True.",
                        "Expanding descendant concepts requires querying the OMOP "
                        "concept_ancestor table in the database.",
                        "Set exclude_descendants=False (for exact concept ids only) or extract "
                        "again from the database.",
                        sorted(added_excl)[:5],
                    )
                )
            for a in smaller.analyses:
                if isinstance(a, Concepts) and a.ancestors:
                    raise SpecError(
                        message(
                            "select_covariates cannot add exclude_concepts when "
                            "Concepts(ancestors=True) is kept.",
                            "Ancestor roll-up covariates aggregate over descendants at SQL time "
                            "and cannot be soundly updated post-extraction.",
                            "Drop Concepts(ancestors=True), or re-extract with exclude_concepts.",
                            a,
                        )
                    )
                if isinstance(a, ConceptCounts):
                    raise SpecError(
                        message(
                            "select_covariates cannot add exclude_concepts when "
                            "ConceptCounts is kept.",
                            "Concept counts sum across concepts at SQL time and cannot be "
                            "soundly recomputed post-extraction.",
                            "Drop ConceptCounts, or re-extract with exclude_concepts.",
                            a,
                        )
                    )
                builtin_types = (
                    Demographics,
                    Concepts,
                    MeasurementValues,
                    CohortPresence,
                    RiskScore,
                    Events,
                )
                if not isinstance(a, builtin_types) and not bool(
                    getattr(type(a), "covariate_key_is_concept", False)
                ):
                    raise SpecError(
                        message(
                            f"select_covariates cannot add exclude_concepts when custom analysis "
                            f"{type(a).__name__} is kept.",
                            "Custom analyses may aggregate concepts unless "
                            "covariate_key_is_concept=True.",
                            "Re-extract from the database with exclude_concepts.",
                            a,
                        )
                    )

        # Match every requested analysis in `smaller` to a covering analysis in `self._covariates`
        def _win_pair(a: CovariateAnalysis) -> tuple[int | None, int | None]:
            return (None, None) if a.window is None else (a.window.start, a.window.end)

        def _covers(parent: CovariateAnalysis, child: CovariateAnalysis) -> bool:
            if type(parent) is not type(child):
                return False
            if _win_pair(parent) != _win_pair(child):
                return False
            if isinstance(child, Demographics) and isinstance(parent, Demographics):
                if child.age != "none" and child.age != parent.age:
                    return False
                for fl in ("sex", "race", "ethnicity", "index_year", "index_month"):
                    if getattr(child, fl) and not getattr(parent, fl):
                        return False
                return True
            if isinstance(child, Concepts) and isinstance(parent, Concepts):
                if (
                    child.domain != parent.domain
                    or child.eras != parent.eras
                    or child.ancestors != parent.ancestors
                    or child.value != parent.value
                ):
                    return False
                if child.ancestors:
                    return set(child.include_concepts) == set(parent.include_concepts)
                if parent.include_concepts:
                    if not child.include_concepts:
                        return False
                    return set(child.include_concepts) <= set(parent.include_concepts)
                return True
            if isinstance(child, ConceptCounts) and isinstance(parent, ConceptCounts):
                return child.domain == parent.domain
            if isinstance(child, MeasurementValues) and isinstance(parent, MeasurementValues):
                if (
                    child.domain != parent.domain
                    or child.aggregate != parent.aggregate
                    or child.as_range_groups != parent.as_range_groups
                ):
                    return False
                if parent.include_concepts:
                    if not child.include_concepts:
                        return False
                    return set(child.include_concepts) <= set(parent.include_concepts)
                return True
            if isinstance(child, RiskScore) and isinstance(parent, RiskScore):
                return child.score == parent.score
            if isinstance(child, CohortPresence) and isinstance(parent, CohortPresence):
                p_ids = {_effective_cohort_id(c) for c in parent.cohorts}
                c_ids = {_effective_cohort_id(c) for c in child.cohorts}
                return c_ids <= p_ids
            if isinstance(child, Events) and isinstance(parent, Events):
                if set(child.domains) != set(parent.domains):
                    return False
                if parent.include_concepts:
                    if not child.include_concepts:
                        return False
                    return set(child.include_concepts) <= set(parent.include_concepts)
                return True
            # Custom CovariateAnalysis: require exact identity match
            return analysis_identity(parent) == analysis_identity(child)

        matched_pairs: list[tuple[CovariateAnalysis, CovariateAnalysis]] = []
        for child in smaller.analyses:
            found = next((p for p in self._covariates.analyses if _covers(p, child)), None)
            if found is None:
                raise SpecError(
                    message(
                        f"Requested analysis {child!r} is not covered by the extracted covariates.",
                        "select_covariates can only select subsets of analyses already extracted "
                        "(without changing windows, Events.domains, Demographics.age encoding, or "
                        "narrowing Concepts(ancestors=True)).",
                        "Extract a superset Covariates specification covering all desired subsets.",
                        child,
                    )
                )
            matched_pairs.append((child, found))

        # Filter reference rows cleanly in Python (reference has <= ~100k rows)
        ref = self._covariate_data.reference
        ref_rows = ref.to_pylist()
        keep_mask = np.zeros(len(ref_rows), dtype=np.bool_)

        def _row_matches_analysis(row: dict[str, Any], child: CovariateAnalysis) -> bool:
            if row["analysis"] != analysis_identity(child):
                return False
            ws, we = _win_pair(child)
            if row["window_start"] != ws or row["window_end"] != we:
                return False
            cid = row["concept_id"]
            vcid = row["value_concept_id"]
            if isinstance(child, Demographics):
                name = str(row["name"] or "")
                if cid == -1:
                    return child.age == "years"
                if name.startswith("age group: "):
                    return child.age == "five_year_groups"
                if cid in (8507, 8532) and vcid is None:
                    return child.sex
                if vcid == ATTRIBUTE_CODES["race"]:
                    return child.race
                if vcid == ATTRIBUTE_CODES["ethnicity"]:
                    return child.ethnicity
                if name.startswith("index year: "):
                    return child.index_year
                if name.startswith("index month: "):
                    return child.index_month
                return True
            if isinstance(child, (Concepts, MeasurementValues, Events)):
                if added_excl and cid is not None and int(cid) in added_excl:
                    return False
                if child.include_concepts:
                    return cid is not None and int(cid) in child.include_concepts
                return True
            if isinstance(child, CohortPresence):
                allowed = {_effective_cohort_id(c) for c in child.cohorts}
                return cid is not None and int(cid) in allowed
            if added_excl and cid is not None and int(cid) in added_excl:
                return False
            return True

        for idx, row in enumerate(ref_rows):
            for child, _ in matched_pairs:
                if _row_matches_analysis(row, child):
                    keep_mask[idx] = True
                    break

        new_ref = ref.filter(pa.array(keep_mask, type=pa.bool_()))
        parent_cov = self._covariate_data
        new_cov = CovariateData._create(
            new_ref,
            n_rows=parent_cov._n_rows,
            table=parent_cov._table,
            path=parent_cov._path,
            csr=parent_cov._csr,
            all_cols_in_reference=False,
            valid_row_ids=parent_cov._valid_row_ids,
            _owned_dir=None,
            _row_id_map=parent_cov._row_id_map,
            _owner=parent_cov,
        )
        new_hash = spec_hash({"problem": self._problem, "covariates": smaller})
        return PredictionData._create(
            problem=self._problem,
            covariates=smaller,
            population=self._population,
            attrition=self._attrition,
            covariate_data=new_cov,
            source=self._source,
            provenance=capture_provenance(
                spec_hash=new_hash,
                source=self._source,
                seed=self._provenance.seed,
            ),
        )

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write the data atomically to a directory of Parquet files and one JSON file.

        An existing saved prediction-data directory at ``path`` is replaced atomically;
        any other non-empty directory or file is refused so unrelated data is never
        overwritten.

        Args:
            path: The directory to write.

        Returns:
            The directory written.

        Raises:
            SpecError: If ``path`` is not a valid path.
            DataError: If ``path`` exists as a file or a non-empty directory that is not
                saved prediction data.
        """
        directory = expect_path(path, function="PredictionData.save", argument="path")
        if directory.exists():
            if not directory.is_dir():
                raise DataError(
                    message(
                        "The destination exists and is a file, not a directory.",
                        "PredictionData.save writes a directory of Parquet and JSON files.",
                        "Pass a new directory path or an existing saved PredictionData directory.",
                        str(directory),
                    )
                )
            if any(directory.iterdir()):
                _read_document(directory)
        directory.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".prognos-data-", dir=directory.parent))
        backup: Path | None = None
        try:
            write_parquet(self._population, staging / "population.parquet")
            write_parquet(self._attrition.to_arrow(), staging / "attrition.parquet")
            cov_path = self._covariate_data._path
            if cov_path is not None and self._covariate_data._table is None:
                import pyarrow as pa
                import pyarrow.compute as pc
                import pyarrow.parquet as pq

                target = staging / "covariates.parquet"
                schema = covariates_schema()
                row_map = self._covariate_data._row_id_map
                ref_ids_arr = (
                    None
                    if self._covariate_data._all_cols_in_reference
                    else self._covariate_data.reference.column("covariate_id")
                )
                wrote = False
                with pq.ParquetWriter(target, schema, compression="zstd") as writer:
                    with pq.ParquetFile(cov_path) as pf:
                        for batch in pf.iter_batches(batch_size=2_000_000):
                            if batch.num_rows == 0:
                                continue
                            tbl = pa.Table.from_batches([batch])
                            if row_map is not None:
                                tbl = _remap_covariates(tbl, row_map)
                                if tbl.num_rows == 0:
                                    continue
                            if ref_ids_arr is not None:
                                tbl = tbl.filter(
                                    pc.is_in(tbl.column("covariate_id"), value_set=ref_ids_arr)
                                )
                                if tbl.num_rows == 0:
                                    continue
                            if tbl.column_names != schema.names:
                                tbl = tbl.select(schema.names)
                            if tbl.schema != schema:
                                tbl = tbl.cast(schema)
                            writer.write_table(tbl)
                            wrote = True
                    if not wrote:
                        writer.write_table(schema.empty_table())
            else:
                write_parquet(self._covariate_data.to_arrow(), staging / "covariates.parquet")
            write_parquet(self._covariate_data.reference, staging / "covariate_reference.parquet")
            document: dict[str, Any] = {
                "schema": "prognos.prediction_data/{}.{}".format(*_FORMAT_VERSION),
                "problem": encode(self._problem),
                "covariates": encode(self._covariates),
                "data_source": source_to_dict(self._source),
                "provenance": provenance_to_dict(self._provenance),
                "vocabulary_version": None
                if self._source is None
                else self._source.vocabulary_version,
            }
            pop_row_ids = np.asarray(
                self._population.column("row_id").to_numpy(zero_copy_only=False)
            )
            if not np.array_equal(pop_row_ids, np.arange(self._population.num_rows)):
                document["sparse_row_ids"] = True
            (staging / "data.json").write_text(
                json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            if directory.exists():
                backup = Path(tempfile.mkdtemp(prefix=".prognos-old-", dir=directory.parent))
                shutil.rmtree(backup)
                directory.rename(backup)
            staging.rename(directory)
        except BaseException:
            if backup is not None and backup.exists() and not directory.exists():
                backup.rename(directory)
            shutil.rmtree(staging, ignore_errors=True)
            raise
        if backup is not None and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        return directory

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> PredictionData:
        """Load prediction data written by `save`.

        Args:
            path: The directory written by `save`.

        Returns:
            The data.

        Raises:
            DataError: If the directory is not saved prediction data, or was written by
                an incompatible version.
        """
        directory = expect_path(path, function="PredictionData.load", argument="path")
        document = _read_document(directory)
        sparse = bool(document.get("sparse_row_ids", False))
        try:
            problem = decode(document["problem"], Problem)
            covariates = decode(document["covariates"], Covariates)
            source = source_from_dict(document["data_source"])
            provenance = provenance_from_dict(document["provenance"])
            population = _checked_population(
                read_parquet(directory / "population.parquet"), allow_sparse=sparse
            )
            reference = _checked_reference(read_parquet(directory / "covariate_reference.parquet"))
            attrition_table = read_parquet(directory / "attrition.parquet", _attrition_schema())
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise DataError(
                message(
                    "The directory is not readable prediction data.",
                    f"A file or field is missing or damaged: {error}",
                    "Save the data again with PredictionData.save.",
                    str(directory),
                )
            ) from error
        if not isinstance(problem, Problem) or not isinstance(covariates, Covariates):
            raise DataError(
                message(
                    "The saved specification has the wrong type.",
                    "data.json must hold a Problem and a Covariates.",
                    "Save the data again with PredictionData.save.",
                    str(directory),
                )
            )
        steps = tuple(AttritionStep(**row) for row in attrition_table.to_pylist())
        covariate_path = directory / "covariates.parquet"
        if not covariate_path.is_file():
            raise DataError(
                message(
                    "The covariates file is missing.",
                    "Saved prediction data has covariates.parquet next to data.json.",
                    "Save the data again with PredictionData.save.",
                    str(covariate_path),
                )
            )
        import pyarrow as pa
        import pyarrow.parquet as pq

        try:
            with pq.ParquetFile(covariate_path) as pf:
                cov_num_rows = pf.metadata.num_rows
                cov_file_schema = pf.schema_arrow
        except (OSError, ValueError, pa.ArrowInvalid) as error:
            raise DataError(
                message(
                    "The saved covariates file could not be read.",
                    f"covariates.parquet is damaged or not a Parquet file: {error}",
                    "Save the data again with PredictionData.save.",
                    str(covariate_path),
                )
            ) from error
        expected_schema = covariates_schema()
        missing_cols = [c for c in expected_schema.names if c not in cov_file_schema.names]
        if missing_cols:
            raise DataError(
                message(
                    "The saved covariates file is invalid.",
                    f"Missing columns {missing_cols} in {covariate_path}.",
                    "Save the data again with PredictionData.save.",
                    str(covariate_path),
                )
            )
        valid_row_ids = (
            np.asarray(population.column("row_id").to_numpy(zero_copy_only=False), dtype=np.int64)
            if sparse
            else None
        )
        use_disk = cov_num_rows > covariate_sql._effective_spill_rows()
        try:
            cov_table = None if use_disk else read_parquet(covariate_path, expected_schema)
        except (OSError, ValueError, pa.ArrowInvalid) as error:
            raise DataError(
                message(
                    "The saved covariates file could not be read.",
                    f"covariates.parquet is damaged or has an unexpected schema: {error}",
                    "Save the data again with PredictionData.save.",
                    str(covariate_path),
                )
            ) from error
        return cls._create(
            problem=problem,
            covariates=covariates,
            population=population,
            attrition=Attrition._create(steps),
            covariate_data=CovariateData._create(
                reference,
                n_rows=population.num_rows,
                table=cov_table,
                path=covariate_path if use_disk else None,
                valid_row_ids=valid_row_ids,
                all_cols_in_reference=True,
            ),
            source=source,
            provenance=provenance,
        )

    def __str__(self) -> str:
        """Return a plain-text summary of the population, covariate count, and attrition."""
        import pyarrow.compute as pc

        n = self._population.num_rows
        outcomes = int(pc.sum(self._population.column("outcome")).as_py() or 0)
        columns = self._covariate_data.shape[1]
        title = self._problem.name or "PredictionData"
        source = self._source.name if self._source is not None else "unknown source"
        summary = (
            f"{title} ({source}): {safe_log_count(n)} entries, "
            f"{safe_outcome_count(n, outcomes)} with the outcome, "
            f"{columns:,} covariates"
        )
        return f"{summary}\n{self._attrition}"

    def _repr_html_(self) -> str:
        import pyarrow.compute as pc

        n = self._population.num_rows
        outcomes = int(pc.sum(self._population.column("outcome")).as_py() or 0)
        columns = self._covariate_data.shape[1]
        title = html.escape(self._problem.name or "PredictionData")
        source = html.escape(self._source.name) if self._source is not None else "unknown source"
        return (
            f"<div><strong>{title}</strong> ({source}): {safe_log_count(n)} entries, "
            f"{safe_outcome_count(n, outcomes)} with the outcome, "
            f"{columns:,} covariates.</div>" + self._attrition._repr_html_()
        )


def extract(
    problem: Problem,
    cdm: CdmDatabase,
    *,
    covariates: Covariates | None = None,
    max_persons: int | None = None,
    max_outcomes: int | None = None,
    seed: int = 0,
    cache: str | os.PathLike[str] | None = None,
) -> PredictionData:
    """Extract the labelled population and its covariates for one problem.

    Cohorts given as definitions are generated first. Nothing is written to disk unless
    ``cache`` names a directory. With a cache, a second problem with the same target and
    covariates reuses the extraction, as long as the target cohort's rows, the number of
    rows in each clinical table, and what the database says about itself are unchanged.
    To force a fresh extraction, delete the directory or pass another.

    Args:
        problem: The prediction problem.
        cdm: The database to extract from.
        covariates: What to extract. Defaults to `Covariates.default`.
        max_persons: Extract a random sample of at most this many people from the target
            cohort. The sample is drawn by person and depends only on ``seed`` and the
            person ids. Cannot be combined with ``max_outcomes``.
        max_outcomes: Extract a prevalence-preserving outcome-aware subsample of at most
            this many outcome-positive entries. Whole people are sampled after population
            labelling and before covariate extraction so covariate queries scan only the
            sampled cohort while keeping the true outcome prevalence intact. Cannot be
            combined with ``max_persons``.
        seed: The run's seed; sampling uses the seed of the step ``"extract.sample"`` or
            ``"extract.sample_outcomes"`` derived from it.
        cache: Directory for cached extractions, usually a folder inside the study's
            folder. It holds patient-level data. ``None`` caches nothing.

    Returns:
        The labelled population with covariates and attrition.

    Raises:
        SpecError: If a covariate window overlaps the time-at-risk, or if both
            ``max_persons`` and ``max_outcomes`` are given. Checked before any query.
        MissingDependencyError: If a cohort definition must be generated and the
            ``prognos[cohorts]`` extra is not installed.
        CohortError: If a cohort is missing or empty.
        DataError: If nobody in the population has the outcome.
        DatabaseError: If a statement fails.

    Example:
        >>> import prognos as pg
        >>> data = pg.extract(problem, cdm)  # doctest: +SKIP
        >>> data.attrition  # doctest: +SKIP
    """
    expect(problem, Problem, function="extract", argument="problem")
    expect(cdm, CdmDatabase, function="extract", argument="cdm")
    if covariates is not None:
        expect(covariates, Covariates, function="extract", argument="covariates")
    if max_persons is not None:
        expect_count(max_persons, function="extract", argument="max_persons")
    if max_outcomes is not None:
        expect_count(max_outcomes, function="extract", argument="max_outcomes")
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
    expect_count(seed, function="extract", argument="seed", minimum=0)
    return extract_with_cohorts(
        problem,
        cdm,
        covariates,
        cohorts=None,
        max_persons=max_persons,
        max_outcomes=max_outcomes,
        seed=seed,
        cache=cache,
    )


# --- Table schemas and checks ---------------------------------------------------------


def _attrition_schema() -> pa.Schema:
    import pyarrow as pa

    fields: list[pa.Field[Any]] = [
        pa.field("step", pa.string()),
        pa.field("description", pa.string()),
        pa.field("entries", pa.int64()),
        pa.field("persons", pa.int64()),
        pa.field("outcomes", pa.int64()),
        pa.field("removed_entries", pa.int64()),
        pa.field("removed_persons", pa.int64()),
    ]
    return pa.schema(fields)


_OPTIONAL_COLUMNS = {
    "population": ("days_of_prior_observation", "race", "ethnicity"),
    "reference": ("unit_concept_id", "value_concept_id"),
    "covariates": ("day_offset",),
}


def _conform(table: pa.Table, schema: pa.Schema, what: str) -> pa.Table:
    """Select and cast the columns of ``schema``; optional columns default to null."""
    import pyarrow as pa

    if not isinstance(table, pa.Table):
        hint = (
            "Convert it first with pyarrow.Table.from_pandas(df)."
            if type(table).__name__ == "DataFrame"
            else f"Pass a pyarrow.Table for the {what} table."
        )
        raise DataError(
            message(
                f"The {what} table must be a pyarrow.Table.",
                f"Got a {type(table).__name__} instead of a PyArrow table.",
                hint,
                type(table).__name__,
            )
        )
    optional = _OPTIONAL_COLUMNS[what]
    missing = [
        name for name in schema.names if name not in table.column_names and name not in optional
    ]
    if missing:
        raise DataError(
            message(
                f"The {what} table lacks required columns.",
                f"prognos needs the columns {', '.join(schema.names)}.",
                "Add the missing columns (see help(prognos.PredictionData)).",
                missing,
            )
        )
    columns = []
    for field in schema:
        if field.name not in table.column_names:
            columns.append(pa.nulls(table.num_rows, cast("Any", field.type)))
            continue
        column = table.column(field.name)
        try:
            if field.name == "sex":
                column = _sex_column(column)
            else:
                column = column.cast(field.type)
        except (
            pa.ArrowInvalid,
            pa.ArrowNotImplementedError,
            pa.ArrowTypeError,
            pa.ArrowCapacityError,
        ) as error:
            raise DataError(
                message(
                    f"Column {field.name} of the {what} table has the wrong type.",
                    f"It must be convertible to {field.type}: {error}",
                    "Convert the column before passing it.",
                    str(column.type),
                )
            ) from error
        columns.append(column)
    return pa.Table.from_arrays(columns, schema=schema)


def _sex_column(column: Any) -> Any:  # noqa: ANN401
    import pyarrow as pa
    import pyarrow.compute as pc

    strings = column.cast(pa.string())
    unique_values = pc.unique(strings).to_pylist()
    codes = {name: code for code, name in enumerate(SEX_CATEGORIES)}
    unknown = sorted({v for v in unique_values if v not in codes and v is not None})
    if unknown:
        raise DataError(
            message(
                "Column sex has unknown values.",
                f"sex must be one of {', '.join(SEX_CATEGORIES)}.",
                "Map the values to these categories.",
                unknown[:5],
            )
        )
    categories = pa.array(SEX_CATEGORIES, type=pa.string())
    unknown_code = pa.scalar(codes["unknown"], type=pa.int32())
    indices = pc.fill_null(pc.index_in(strings, value_set=categories), unknown_code).cast(pa.int8())
    flat = indices.combine_chunks() if isinstance(indices, pa.ChunkedArray) else indices
    assert isinstance(flat, pa.Array)
    return pa.DictionaryArray.from_arrays(flat, categories)


def _checked_population(table: pa.Table, *, allow_sparse: bool = False) -> pa.Table:
    population = _conform(table, population_schema(), "population")
    for req_col in ("row_id", "person_id", "outcome", "days_at_risk"):
        if population.column(req_col).null_count:
            raise DataError(
                message(
                    f"The population {req_col} contains nulls.",
                    f"Every population row must have a non-null {req_col}.",
                    f"Remove or fill null {req_col} values.",
                    population.column(req_col).null_count,
                )
            )
    row_id = np.asarray(population.column("row_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    if allow_sparse:
        if row_id.size and (int(np.min(row_id)) < 0 or not _all_unique_int(row_id)):
            raise DataError(
                message(
                    "The population row_id values are invalid.",
                    "Sparse row_id values must be non-negative and unique.",
                    "Ensure every row has a unique non-negative row_id.",
                    row_id[:5].tolist(),
                )
            )
    elif not np.array_equal(row_id, np.arange(population.num_rows)):
        raise DataError(
            message(
                "The population row_id is not dense.",
                "row_id numbers the rows 0, 1, 2, ... in order, so matrices need no lookup.",
                "Number the rows from 0 in table order.",
                row_id[:5].tolist(),
            )
        )
    return population


def _checked_reference(table: pa.Table) -> pa.Table:
    reference = _conform(table, reference_schema(), "reference")
    if reference.column("covariate_id").null_count:
        raise DataError(
            message(
                "The covariate reference contains null covariate_id values.",
                "Every reference row must identify one covariate by its integer id.",
                "Remove or fill null covariate_id values.",
                reference.column("covariate_id").null_count,
            )
        )
    ids = reference.column("covariate_id").to_pylist()
    if len(set(ids)) != len(ids):
        raise DataError(
            message(
                "The covariate reference has duplicate covariate ids.",
                "Each covariate id must name exactly one covariate.",
                "Remove the duplicate rows.",
                len(ids) - len(set(ids)),
            )
        )
    return reference.sort_by("covariate_id")


def _checked_covariates(table: pa.Table, n_rows: int, reference: pa.Table) -> pa.Table:
    import pyarrow.compute as pc

    long = _conform(table, covariates_schema(), "covariates")
    for req_col in ("row_id", "covariate_id", "value"):
        if long.column(req_col).null_count:
            raise DataError(
                message(
                    f"The covariates {req_col} column contains nulls.",
                    f"Every long-format covariate row must have a non-null {req_col}.",
                    f"Drop rows with missing {req_col} values (omit absent sparse entries).",
                    long.column(req_col).null_count,
                )
            )
    if long.num_rows:
        vals = np.asarray(long.column("value").to_numpy(zero_copy_only=False), dtype=np.float64)
        if not bool(np.all(np.isfinite(vals))):
            raise DataError(
                message(
                    "The covariates value column contains NaN or infinite values.",
                    "Covariate values must be finite numbers; omit missing entries instead.",
                    "Remove or replace NaN and infinite covariate values.",
                    int(np.count_nonzero(~np.isfinite(vals))),
                )
            )
    row_ids = np.asarray(long.column("row_id").to_numpy(zero_copy_only=False))
    if row_ids.size and (row_ids.min() < 0 or row_ids.max() >= n_rows):
        raise DataError(
            message(
                "Covariates refer to rows outside the population.",
                "row_id in the covariates must be a row_id of the population.",
                "Filter the covariates to the population.",
                (int(row_ids.min()), int(row_ids.max())),
            )
        )
    known = pc.is_in(long.column("covariate_id"), value_set=reference.column("covariate_id"))
    if long.num_rows and not pc.all(known).as_py():
        raise DataError(
            message(
                "Covariates have ids that are not in the reference.",
                "Every covariate id needs a reference row that says what it means.",
                "Add the missing ids to the covariate reference.",
                long.filter(pc.invert(known)).column("covariate_id")[:5].to_pylist(),
            )
        )
    return long.sort_by([("row_id", "ascending"), ("covariate_id", "ascending")])


def _bool_mask_arg(
    value: bool | Sequence[bool] | NDArray[np.bool_],
    n_cols: int,
    name: str,
) -> NDArray[np.bool_]:
    if isinstance(value, bool):
        return np.full(n_cols, value, dtype=np.bool_)
    arr = np.asarray(value)
    if arr.ndim != 1 or arr.size != n_cols or arr.dtype != np.bool_:
        raise DataError(
            message(
                f"{name} must be a bool or a 1D boolean array of length {n_cols}.",
                "Each entry describes one column of the sparse matrix.",
                f"Pass True, False, or a 1D boolean array of length {n_cols}.",
                (arr.shape, str(arr.dtype)),
            )
        )
    return arr.astype(np.bool_, copy=False)


def _canonicalize_input_csr(matrix: Any, binary: NDArray[np.bool_]) -> csr_array:  # noqa: ANN401
    """Validate and wrap a SciPy sparse array as read-only canonical CSR."""
    from scipy.sparse import csr_array, issparse

    from prognos._engine.native import canonical_csr

    if not issparse(matrix):
        raise DataError(
            message(
                "Expected a SciPy sparse array.",
                "Covariates are stored sparsely so zeros cost nothing.",
                "Pass a scipy.sparse.csr_array (or csc_array / coo_array).",
                type(matrix).__name__,
            )
        )
    shape = getattr(matrix, "shape", ())
    if len(shape) != 2:
        raise DataError(
            message(
                "The sparse array must be two-dimensional.",
                "Rows are entries and columns are covariates.",
                "Pass a 2D sparse array of shape (n_rows, n_covariates).",
                shape,
            )
        )
    if not (
        np.issubdtype(matrix.dtype, np.bool_)
        or (
            np.issubdtype(matrix.dtype, np.number)
            and not np.issubdtype(matrix.dtype, np.complexfloating)
        )
    ):
        raise DataError(
            message(
                "The sparse array must have a real numeric or boolean dtype.",
                f"Got dtype {matrix.dtype}, which cannot be used as covariate values.",
                "Cast the sparse array to float32, float64, integer, or bool.",
                str(matrix.dtype),
            )
        )
    n_rows, n_cols = int(shape[0]), int(shape[1])
    is_csr = getattr(matrix, "format", None) == "csr"
    if (
        is_csr
        and matrix.has_canonical_format
        and matrix.has_sorted_indices
        and matrix.data.dtype in (np.float32, np.float64)
    ):
        shared = not any(a.flags.writeable for a in (matrix.data, matrix.indices, matrix.indptr))
        data = matrix.data if shared else matrix.data.copy()
        indices = matrix.indices if shared else matrix.indices.copy()
        indptr = matrix.indptr if shared else matrix.indptr.copy()
    else:
        csr: Any = (
            csr_array(
                (matrix.data.copy(), matrix.indices.copy(), matrix.indptr.copy()),
                shape=(n_rows, n_cols),
            )
            if is_csr
            else csr_array(matrix, copy=True)
        )
        has_dups = not csr.has_canonical_format
        if has_dups:
            if bool(np.any(binary)) and csr.nnz > 0:
                # Duplicate records on binary columns clamp to 1.0 (matching CSR semantics),
                # while single records keep their value.
                csr.sort_indices()
                indptr_u = csr.indptr
                indices_u = csr.indices
                data_u = csr.data.astype(np.float64, copy=False)
                row_idx = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(indptr_u))
                dup_prev = np.zeros(data_u.size, dtype=np.bool_)
                if data_u.size > 1:
                    same = (row_idx[1:] == row_idx[:-1]) & (indices_u[1:] == indices_u[:-1])
                    dup_prev[1:] = same
                is_dup_pair = dup_prev.copy()
                if data_u.size > 1:
                    is_dup_pair[:-1] |= dup_prev[1:]
                csr.sum_duplicates()
                # Clamp summed duplicate entries on binary columns to 1.0 when non-zero.
                if bool(np.any(is_dup_pair)):
                    # Re-mark cells that came from duplicate binary entries via sum_duplicates
                    # by checking group starts in the pre-sum arrays.
                    starts = np.flatnonzero(~dup_prev)
                    group_sizes = np.diff(np.append(starts, data_u.size))
                    rep_bin = (group_sizes > 1) & binary[indices_u[starts]]
                    if bool(np.any(rep_bin)):
                        # Map back to post-sum_duplicates positions (same order as starts).
                        if csr.data.size == starts.size:
                            d_out = csr.data.astype(np.float64, copy=True)
                            d_out[rep_bin & (d_out != 0.0)] = 1.0
                            csr.data = d_out
            else:
                csr.sum_duplicates()
        if not csr.has_sorted_indices:
            csr.sort_indices()
        if csr.data.dtype in (np.float32, np.float64):
            data = csr.data
        else:
            data = csr.data.astype(np.float32)
        indices = csr.indices
        indptr = csr.indptr

    if data.size > 0 and not bool(np.all(np.isfinite(data))):
        raise DataError(
            message(
                "The sparse matrix contains NaN or infinite values.",
                "Missing values in CSR matrices should be omitted rather than stored as NaN.",
                "Remove or impute non-finite entries before calling from_csr or predict.",
                int(np.count_nonzero(~np.isfinite(data))),
            )
        )
    return canonical_csr(indptr, indices, data, (n_rows, n_cols))


def _covariate_data_from_csr(
    matrix: Any,  # noqa: ANN401
    *,
    covariate_ids: Sequence[int] | NDArray[np.integer[Any]] | None = None,
    covariate_names: Sequence[str] | None = None,
    is_binary: bool | Sequence[bool] | NDArray[np.bool_] = False,
    missing_means_zero: bool | Sequence[bool] | NDArray[np.bool_] = True,
) -> CovariateData:
    """Wrap a SciPy sparse array as a CSR-backed `CovariateData`."""
    import pyarrow as pa
    from scipy.sparse import issparse

    if not issparse(matrix):
        raise DataError(
            message(
                "Expected a SciPy sparse array.",
                "Covariates are stored sparsely so zeros cost nothing.",
                "Pass a scipy.sparse.csr_array (or csc_array / coo_array).",
                type(matrix).__name__,
            )
        )
    shape = getattr(matrix, "shape", None)
    n_cols = int(shape[1]) if isinstance(shape, tuple) and len(shape) == 2 else 0
    bin_mask = (
        _bool_mask_arg(is_binary, n_cols, "is_binary")
        if isinstance(shape, tuple) and len(shape) == 2
        else np.empty(0, dtype=np.bool_)
    )
    csr = _canonicalize_input_csr(matrix, bin_mask)
    n_rows, n_cols = csr.shape
    bin_mask = _bool_mask_arg(is_binary, n_cols, "is_binary")
    zero_mask = _bool_mask_arg(missing_means_zero, n_cols, "missing_means_zero")

    if covariate_ids is None:
        cov_ids = np.arange(n_cols, dtype=np.int64)
    else:
        cov_arr = np.asarray(covariate_ids)
        if (
            cov_arr.ndim != 1
            or cov_arr.size != n_cols
            or not np.issubdtype(cov_arr.dtype, np.integer)
        ):
            raise DataError(
                message(
                    f"covariate_ids must be a 1D integer array of length {n_cols}.",
                    "Each column of the sparse matrix needs one integer covariate id.",
                    f"Pass {n_cols} unique integer ids, or omit covariate_ids.",
                    (cov_arr.shape, str(cov_arr.dtype)),
                )
            )
        cov_ids = cov_arr.astype(np.int64, copy=False)
        if not _all_unique_int(cov_ids):
            raise DataError(
                message(
                    "covariate_ids contains duplicates.",
                    "Each column of the sparse matrix must have a distinct covariate id.",
                    "Pass unique integer ids.",
                    int(n_cols - np.unique(cov_ids).size),
                )
            )

    if covariate_names is None:
        names = [f"covariate_{int(cid)}" for cid in cov_ids.tolist()]
    else:
        if isinstance(covariate_names, (str, bytes)) or not isinstance(covariate_names, Sequence):
            raise DataError(
                message(
                    "covariate_names must be a sequence of strings.",
                    f"Each of the {n_cols} columns needs one string name.",
                    "Pass a list or tuple of strings, or omit covariate_names.",
                    type(covariate_names).__name__,
                )
            )
        names = [str(n) for n in covariate_names]
        if len(names) != n_cols:
            raise DataError(
                message(
                    f"covariate_names must have length {n_cols}, got {len(names)}.",
                    "Each column of the sparse matrix needs one name.",
                    f"Pass {n_cols} names, or omit covariate_names.",
                    len(names),
                )
            )

    reference = pa.table(
        {
            "covariate_id": pa.array(cov_ids, type=pa.int64()),
            "name": pa.array(names, type=pa.string()),
            "analysis": pa.array(["csr"] * n_cols, type=pa.string()),
            "concept_id": pa.nulls(n_cols, type=pa.int64()),
            "unit_concept_id": pa.nulls(n_cols, type=pa.int64()),
            "value_concept_id": pa.nulls(n_cols, type=pa.int64()),
            "window_start": pa.nulls(n_cols, type=pa.int32()),
            "window_end": pa.nulls(n_cols, type=pa.int32()),
            "is_binary": pa.array(bin_mask, type=pa.bool_()),
            "missing_means_zero": pa.array(zero_mask, type=pa.bool_()),
        },
        schema=reference_schema(),
    )
    return CovariateData._create(reference, n_rows=n_rows, csr=csr, all_cols_in_reference=True)


def _slice_csr_covariates(
    csr: csr_array,
    *,
    ref_ids: NDArray[np.int64],
    row_ids: NDArray[np.int64],
    covariate_ids: NDArray[np.int64],
    same_cols: bool,
    dtype: Literal["float32", "float64"],
) -> csr_array:
    """Slice rows and align columns on an in-memory canonical CSR matrix."""
    from prognos._engine.native import canonical_csr

    if not _all_unique_int(row_ids):
        raise DataError(
            message(
                "The row ids contain duplicates.",
                "Each matrix row must correspond to a distinct entry.",
                "Pass unique row_ids.",
                int(row_ids.size - np.unique(row_ids).size),
            )
        )
    if not _all_unique_int(covariate_ids):
        raise DataError(
            message(
                "The covariate ids contain duplicates.",
                "Each matrix column must correspond to a distinct covariate.",
                "Pass unique covariate_ids.",
                int(covariate_ids.size - np.unique(covariate_ids).size),
            )
        )

    n_rows_out = int(row_ids.size)
    n_cols_out = int(covariate_ids.size)
    target_dt: type[np.float32] | type[np.float64] = (
        np.float32 if dtype == "float32" else np.float64
    )
    identity_rows = n_rows_out == csr.shape[0] and bool(
        np.array_equal(row_ids, np.arange(n_rows_out, dtype=np.int64))
    )

    # 1. Row slice (zero-copy when identity_rows, Rust take_csr_rows otherwise).
    if identity_rows:
        sub = csr
    elif n_rows_out == 0:
        sub = canonical_csr(
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=target_dt),
            (0, csr.shape[1]),
        )
    else:
        native = native_module()
        if native is not None:
            ip, idx, val = native.take_csr_rows(csr.indptr, csr.indices, csr.data, row_ids)
            sub = canonical_csr(ip, idx, val, (n_rows_out, csr.shape[1]))
        else:
            sliced = csr[row_ids]
            sub = canonical_csr(sliced.indptr, sliced.indices, sliced.data, sliced.shape)

    # 2. Column alignment.
    if same_cols:
        if sub.data.dtype == target_dt:
            return sub
        return canonical_csr(sub.indptr, sub.indices, sub.data.astype(target_dt), sub.shape)

    if n_cols_out == 0 or sub.nnz == 0:
        return canonical_csr(
            np.zeros(n_rows_out + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=target_dt),
            (n_rows_out, n_cols_out),
        )

    # Map each source column j -> destination column dst[j] (-1 if dropped).
    src_to_dst = np.full(ref_ids.size, -1, dtype=np.int64)
    if ref_ids.size > 0:
        order_req = np.argsort(covariate_ids, kind="stable")
        sorted_req = covariate_ids[order_req]
        pos = np.clip(np.searchsorted(sorted_req, ref_ids), 0, sorted_req.size - 1)
        hit = sorted_req[pos] == ref_ids
        src_to_dst[hit] = order_req[pos[hit]]

    # Fast path: monotonic subset of columns matching 0..n_cols_out-1 without gaps/reordering.
    kept_src = np.flatnonzero(src_to_dst >= 0)
    if kept_src.size == n_cols_out and bool(
        np.array_equal(src_to_dst[kept_src], np.arange(n_cols_out, dtype=np.int64))
    ):
        native = native_module()
        if native is not None:
            ip, idx, val = native.filter_csr_columns(
                sub.indptr,
                sub.indices,
                sub.data,
                np.ascontiguousarray(kept_src, dtype=np.int64),
                sub.shape[1],
            )
            if val.dtype != target_dt:
                val = val.astype(target_dt)
            return canonical_csr(ip, idx, val, (n_rows_out, n_cols_out))

    # General column remap (handles permutations, extra columns, and absent zero columns).
    from scipy.sparse import csr_array

    mapped_cols = src_to_dst[sub.indices]
    keep_nz = mapped_cols >= 0
    if not bool(np.any(keep_nz)):
        return canonical_csr(
            np.zeros(n_rows_out + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=target_dt),
            (n_rows_out, n_cols_out),
        )
    row_of_nz = np.repeat(np.arange(n_rows_out, dtype=np.int64), np.diff(sub.indptr))
    kept_rows = row_of_nz[keep_nz]
    kept_cols = mapped_cols[keep_nz]
    kept_vals = sub.data[keep_nz].astype(target_dt, copy=False)
    counts = np.bincount(kept_rows, minlength=n_rows_out)
    out_nnz = int(kept_vals.size)
    idx_dtype: type[np.int32] | type[np.int64] = (
        np.int32
        if out_nnz <= np.iinfo(np.int32).max and n_cols_out <= np.iinfo(np.int32).max
        else np.int64
    )
    out_indptr = np.empty(n_rows_out + 1, dtype=idx_dtype)
    out_indptr[0] = 0
    np.cumsum(counts, out=out_indptr[1:])
    mat = csr_array(
        (kept_vals, kept_cols.astype(idx_dtype, copy=False), out_indptr),
        shape=(n_rows_out, n_cols_out),
        copy=False,
    )
    mat.sort_indices()
    return canonical_csr(mat.indptr, mat.indices, mat.data, (n_rows_out, n_cols_out))


# --- Covariate summary -----------------------------------------------------------------


def _covariate_summary(data: PredictionData) -> pa.Table:
    import pyarrow as pa

    reference = data.covariate_data.reference
    ids = np.asarray(
        reference.column("covariate_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    bin_col = reference.column("is_binary")
    if bin_col.null_count:
        bin_col = bin_col.fill_null(pa.scalar(False, type=pa.bool_()))
    binary = np.asarray(bin_col.to_numpy(zero_copy_only=False), dtype=bool)
    zero_col = reference.column("missing_means_zero")
    if zero_col.null_count:
        zero_col = zero_col.fill_null(pa.scalar(True, type=pa.bool_()))
    zero = np.asarray(zero_col.to_numpy(zero_copy_only=False), dtype=bool)
    pop_rows = np.asarray(
        data.population.column("row_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    outcome = np.asarray(
        data.population.column("outcome").to_numpy(zero_copy_only=False), dtype=bool
    )
    n_cols = ids.size
    if pop_rows.size == 0:
        if data.covariate_data.to_arrow().num_rows > 0:
            raise DataError(
                message(
                    "Covariates refer to rows outside an empty population.",
                    "row_id in covariates must match a population row_id.",
                    "Filter covariates to the population.",
                    data.covariate_data.to_arrow().column("row_id")[:5].to_pylist(),
                )
            )
        count_all = np.zeros(n_cols, dtype=np.int64)
        count_pos = np.zeros(n_cols, dtype=np.int64)
        count_neg = np.zeros(n_cols, dtype=np.int64)
        total_pos = np.zeros(n_cols, dtype=np.float64)
        sq_pos = np.zeros(n_cols, dtype=np.float64)
        total_neg = np.zeros(n_cols, dtype=np.float64)
        sq_neg = np.zeros(n_cols, dtype=np.float64)
    else:
        streamed = _try_stream_covariate_summary(
            data.covariate_data,
            pop_rows=pop_rows,
            outcome=outcome,
            covariate_ids=ids,
            binary=binary,
        )
        if streamed is not None:
            count_pos, count_neg, total_pos, sq_pos, total_neg, sq_neg = streamed
            count_all = count_pos + count_neg
        else:
            matrix = data.covariate_data._to_csr(row_ids=pop_rows, covariate_ids=ids)
            column_idx = matrix.indices
            if column_idx.size == 0:
                count_all = np.zeros(n_cols, dtype=np.int64)
                count_pos = np.zeros(n_cols, dtype=np.int64)
                count_neg = np.zeros(n_cols, dtype=np.int64)
                total_pos = np.zeros(n_cols, dtype=np.float64)
                sq_pos = np.zeros(n_cols, dtype=np.float64)
                total_neg = np.zeros(n_cols, dtype=np.float64)
                sq_neg = np.zeros(n_cols, dtype=np.float64)
            elif (native := native_module()) is not None:
                count_pos, count_neg, total_pos, sq_pos, total_neg, sq_neg = (
                    native.covariate_summary_csr(
                        matrix.indptr,
                        matrix.indices,
                        matrix.data,
                        np.ascontiguousarray(outcome, dtype=np.bool_),
                        np.ascontiguousarray(binary, dtype=np.bool_),
                        n_cols,
                    )
                )
                count_all = count_pos + count_neg
            else:
                cov_outcome = np.repeat(outcome, np.diff(matrix.indptr))
                vals = matrix.data.astype(np.float64, copy=False)
                counted = (~binary[column_idx]) | (vals != 0.0)
                count_all = np.bincount(column_idx[counted], minlength=n_cols).astype(np.int64)
                count_pos = np.bincount(column_idx[counted & cov_outcome], minlength=n_cols).astype(
                    np.int64
                )
                count_neg = count_all - count_pos
                pos_col = column_idx[cov_outcome]
                pos_val = vals[cov_outcome]
                neg_col = column_idx[~cov_outcome]
                neg_val = vals[~cov_outcome]
                total_pos = np.asarray(
                    np.bincount(pos_col, weights=pos_val, minlength=n_cols), dtype=np.float64
                )
                sq_pos = np.asarray(
                    np.bincount(pos_col, weights=pos_val * pos_val, minlength=n_cols),
                    dtype=np.float64,
                )
                total_neg = np.asarray(
                    np.bincount(neg_col, weights=neg_val, minlength=n_cols), dtype=np.float64
                )
                sq_neg = np.asarray(
                    np.bincount(neg_col, weights=neg_val * neg_val, minlength=n_cols),
                    dtype=np.float64,
                )
    total_all = total_pos + total_neg
    sq_all = sq_pos + sq_neg

    columns: dict[str, Any] = {
        "covariate_id": reference.column("covariate_id"),
        "name": reference.column("name"),
        "analysis": reference.column("analysis"),
    }
    n_total = int(outcome.size)
    n_out = int(outcome.sum())
    groups = (
        ("", n_total, count_all, total_all, sq_all),
        ("_outcome", n_out, count_pos, total_pos, sq_pos),
        ("_no_outcome", n_total - n_out, count_neg, total_neg, sq_neg),
    )
    for suffix, group_size, count, total, squares in groups:
        n = np.where(zero, group_size, count).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(n > 0, total / n, np.nan)
            variance = np.where(n > 1, (squares - n * mean**2) / (n - 1), np.nan)
        sd = np.sqrt(np.clip(variance, 0.0, None))
        columns[f"count{suffix}"] = pa.array(count, type=pa.int64())
        columns[f"mean{suffix}"] = pa.array(mean, type=pa.float64(), from_pandas=True)
        columns[f"sd{suffix}"] = pa.array(sd, type=pa.float64(), from_pandas=True)
    return pa.table(columns)


def _all_unique_int(arr: NDArray[Any]) -> bool:
    """Return True when every integer entry in a 1D array is unique (O(n) fast path if sorted)."""
    if arr.size <= 1:
        return True
    if bool(np.all(arr[1:] > arr[:-1])):
        return True
    return int(np.unique(arr).size) == int(arr.size)


def _try_stream_covariate_summary(
    covariate_data: CovariateData,
    *,
    pop_rows: NDArray[np.int64],
    outcome: NDArray[np.bool_],
    covariate_ids: NDArray[np.int64],
    binary: NDArray[np.bool_],
) -> (
    tuple[
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]
    | None
):
    native = native_module()
    if native is None or covariate_data._csr is not None:
        return None
    import pyarrow as pa

    covariate_data._validate_row_ids(pop_rows)
    if not _all_unique_int(pop_rows) or not _all_unique_int(covariate_ids):
        return None
    row_arr = np.ascontiguousarray(covariate_data._map_row_ids(pop_rows), dtype=np.int64)
    out_arr = np.ascontiguousarray(outcome, dtype=np.bool_)
    cov_arr = np.ascontiguousarray(covariate_ids, dtype=np.int64)
    bin_arr = np.ascontiguousarray(binary, dtype=np.bool_)
    cols = ["row_id", "covariate_id", "value"]
    if covariate_data._table is None:
        assert covariate_data._path is not None
        fast_summary = native.parquet_covariate_summary(
            os.fspath(covariate_data._path), row_arr, out_arr, cov_arr, bin_arr
        )
        if fast_summary is not None:
            return fast_summary
    acc = native.CovariateSummaryAccumulator(row_arr, out_arr, cov_arr, bin_arr)
    if covariate_data._table is not None:
        batch_iter = covariate_data._table.select(cols).to_batches(max_chunksize=2_000_000)
        for batch in batch_iter:
            if batch.num_rows == 0:
                continue
            r_col, c_col, v_col = batch.column(0), batch.column(1), batch.column(2)
            if (
                r_col.null_count
                or c_col.null_count
                or v_col.null_count
                or not pa.types.is_integer(r_col.type)
                or not pa.types.is_integer(c_col.type)
                or not (pa.types.is_floating(v_col.type) or pa.types.is_integer(v_col.type))
            ):
                return None
            r = r_col.to_numpy(zero_copy_only=False)
            if r.dtype not in (np.int32, np.int64):
                r = r.astype(np.int64, copy=False)
            c = c_col.to_numpy(zero_copy_only=False)
            if c.dtype not in (np.int32, np.int64):
                c = c.astype(np.int64, copy=False)
            v = v_col.to_numpy(zero_copy_only=False)
            if v.dtype not in (np.float32, np.float64):
                v = v.astype(np.float64, copy=False)
            if not acc.update_batch(r, c, v):
                return None
    else:
        assert covariate_data._path is not None
        import pyarrow.parquet as pq

        with pq.ParquetFile(covariate_data._path) as pf:
            for batch in pf.iter_batches(batch_size=2_000_000, columns=cols):
                if batch.num_rows == 0:
                    continue
                r_col, c_col, v_col = batch.column(0), batch.column(1), batch.column(2)
                if (
                    r_col.null_count
                    or c_col.null_count
                    or v_col.null_count
                    or not pa.types.is_integer(r_col.type)
                    or not pa.types.is_integer(c_col.type)
                    or not (pa.types.is_floating(v_col.type) or pa.types.is_integer(v_col.type))
                ):
                    return None
                r = r_col.to_numpy(zero_copy_only=False)
                if r.dtype not in (np.int32, np.int64):
                    r = r.astype(np.int64, copy=False)
                c = c_col.to_numpy(zero_copy_only=False)
                if c.dtype not in (np.int32, np.int64):
                    c = c.astype(np.int64, copy=False)
                v = v_col.to_numpy(zero_copy_only=False)
                if v.dtype not in (np.float32, np.float64):
                    v = v.astype(np.float64, copy=False)
                if not acc.update_batch(r, c, v):
                    return None
    return acc.finish()


# --- data.json ---------------------------------------------------------------------------


def _read_document(directory: Path) -> dict[str, Any]:
    path = directory / "data.json"
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DataError(
            message(
                "The directory is not saved prediction data.",
                f"It has no readable data.json: {error}",
                "Pass a directory written by PredictionData.save.",
                str(directory),
            )
        ) from error
    check_format(document, kind="prediction_data", version=_FORMAT_VERSION, path=directory)
    checked: dict[str, Any] = document
    return checked


# --- extract ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _ResolvedCohort:
    """One specification cohort resolved to the table and id to read on this database."""

    spec_cohort: Cohort
    site_cohort: Cohort
    spec_id: int
    read_id: int
    from_definition: bool
    definition: str | None
    definition_hash: str | None


def _effective_cohort_id(cohort: Cohort) -> int | None:
    """Return a cohort's explicit id, or its deterministic definition id if it has one."""
    if cohort.id is not None:
        return int(cohort.id)
    if cohort.definition is not None:
        return definition_cohort_id(cohort.definition)
    return None


def _cohort_read_key(cohort: Cohort) -> tuple[bool, int] | None:
    """Return ``(from_definition, read_id)`` distinguishing existing vs generated tables."""
    if cohort.definition is not None:
        cid = int(cohort.id) if cohort.id is not None else definition_cohort_id(cohort.definition)
        return (True, cid)
    if cohort.id is not None:
        return (False, int(cohort.id))
    return None


def _resolve_cohort(spec_cohort: Cohort, site_cohort: Cohort, role: str) -> _ResolvedCohort:
    """Resolve ``spec_cohort`` mapped to ``site_cohort`` for extraction."""
    if site_cohort.definition is not None:
        read_id = (
            int(site_cohort.id)
            if site_cohort.id is not None
            else definition_cohort_id(site_cohort.definition)
        )
        spec_id = int(spec_cohort.id) if spec_cohort.id is not None else read_id
        return _ResolvedCohort(
            spec_cohort=spec_cohort,
            site_cohort=site_cohort,
            spec_id=spec_id,
            read_id=read_id,
            from_definition=True,
            definition=site_cohort.definition,
            definition_hash=definition_sha256(site_cohort.definition),
        )
    if site_cohort.id is None:
        raise CohortError(
            message(
                f"The {role} cohort has no id.",
                "An existing cohort is read from the cohort table by its id.",
                "Give the cohort an id.",
                site_cohort,
            )
        )
    read_id = int(site_cohort.id)
    spec_id = int(spec_cohort.id) if spec_cohort.id is not None else read_id
    return _ResolvedCohort(
        spec_cohort=spec_cohort,
        site_cohort=site_cohort,
        spec_id=spec_id,
        read_id=read_id,
        from_definition=False,
        definition=None,
        definition_hash=None,
    )


_CDM_TABLES = (
    "person",
    "observation_period",
    "condition_occurrence",
    "condition_era",
    "drug_exposure",
    "drug_era",
    "procedure_occurrence",
    "measurement",
    "observation",
    "device_exposure",
    "visit_occurrence",
    "death",
)


def _cdm_table_counts(adapter: Any, cdm_schema: str) -> dict[str, int | None]:  # noqa: ANN401
    """Return the number of rows in each clinical table, for the cache key.

    A cached extraction is reused only while these counts, the cohort's rows and what the
    database says about itself are unchanged. A table that does not exist counts as
    ``None``. A change that keeps every count the same is not noticed.
    """
    d = adapter.dialect
    counts: dict[str, int | None] = {}
    for table in _CDM_TABLES:
        if not adapter.table_exists(cdm_schema, table):
            counts[table] = None
            continue
        try:
            result = adapter.fetch_arrow(
                f"SELECT {d.cast('COUNT(*)', 'bigint')} AS n FROM {d.qualify(cdm_schema, table)}"
            )
        except DatabaseError:
            counts[table] = None
            continue
        counts[table] = int(result.column("n").to_pylist()[0])
    return counts


def _cached_cdm_table_counts(cdm: CdmDatabase) -> dict[str, int | None]:
    """Return session-cached clinical CDM table counts for ``cdm.cdm_schema``."""
    cache = getattr(cdm, "_cdm_table_counts_cache", None)
    schema = cdm.cdm_schema
    if isinstance(cache, dict) and schema in cache:
        return dict(cache[schema])
    counts = _cdm_table_counts(cdm._adapter, schema)
    if isinstance(cache, dict):
        cache[schema] = dict(counts)
    return counts


def _check_windows(problem: Problem, covariates: Covariates) -> None:
    # With the start anchored on the cohort end, the first day at risk is tar.start or later,
    # because a cohort never ends before it starts; tar.start is therefore the earliest.
    tar = problem.time_at_risk
    check_index_day_outcome(
        problem, covariates, lambda cohort: cohort, _effective_cohort_id(problem.outcome)
    )
    for analysis in covariates.analyses:
        window = analysis.window
        if window is None or window.end < tar.start:
            continue
        if analysis.allow_index_day and window.end == 0 and tar.start == 0:
            # The caller says that what this analysis reads on the index day is known
            # when the prediction is made (ADR 0014). diagnose reports it.
            continue
        index_day = (
            " If the analysis reads a fact about the index event itself that is known "
            "when the prediction is made, such as the type of surgery, pass "
            "allow_index_day=True to that analysis."
            if window.end == 0 and tar.start == 0
            else ""
        )
        raise SpecError(
            message(
                f"Covariate window ({window.start}, {window.end}) overlaps the "
                f"time-at-risk, which starts on day {tar.start}.",
                "Covariates would include days on which the outcome can occur.",
                f"End the window on day {tar.start - 1} or earlier, or start the "
                f"time-at-risk later.{index_day}",
                window,
            )
        )


def check_index_day_outcome(
    problem: Problem,
    covariates: Covariates,
    at_site: Callable[[Cohort], Cohort],
    outcome_id: int | None,
) -> None:
    """Refuse an analysis allowed to read the index day that reads the outcome cohort.

    ``allow_index_day`` says that what an analysis reads on day 0 is known when the
    prediction is made. For a `CohortPresence` of the
    outcome cohort, with a time-at-risk from day 0, what it reads on day 0 is the
    outcome itself. ``at_site`` gives the cohort read here for a cohort of the
    specification and ``outcome_id`` the id of the outcome cohort read here, so a
    cohort mapping that reads such an analysis's cohort from the outcome cohort is
    refused too. Without a mapping, ``at_site`` returns its argument.

    Raises:
        SpecError: If such an analysis reads the outcome cohort.
    """
    if outcome_id is None or problem.time_at_risk.start != 0:
        return
    for analysis in covariates.analyses:
        window = analysis.window
        if not (
            isinstance(analysis, CohortPresence)
            and analysis.allow_index_day
            and window is not None
            and window.end == 0
        ):
            continue
        for cohort in analysis.cohorts:
            here = at_site(cohort)
            here_id = _effective_cohort_id(here)
            if here_id is not None and int(here_id) == int(outcome_id):
                spec_id = _effective_cohort_id(cohort)
                mapped = (
                    ""
                    if spec_id is not None and int(spec_id) == int(outcome_id)
                    else f" (cohort {cohort.id} is read from it through cohorts)"
                )
                raise SpecError(
                    message(
                        f"A CohortPresence analysis allowed to read the index day reads "
                        f"the outcome cohort {outcome_id}{mapped}.",
                        "The time-at-risk starts on day 0, so on the index day this "
                        "covariate is the outcome itself, which is not known when the "
                        "prediction is made.",
                        "Remove allow_index_day from that analysis or end its window on "
                        "day -1, or read another cohort for it.",
                        analysis,
                    )
                )


def index_day_analyses(problem: Problem, covariates: Covariates) -> list[str]:
    """Return the labels of the analyses that read the index day inside the time-at-risk.

    They are the analyses with ``allow_index_day=True`` whose window ends on day 0 when
    the time-at-risk starts on day 0. Used by ``diagnose``.
    """
    if problem.time_at_risk.start != 0:
        return []
    return [
        analysis.name or type(analysis).__name__
        for analysis in covariates.analyses
        if analysis.allow_index_day and analysis.window is not None and analysis.window.end == 0
    ]


_REMAP_LUT_CAP = 32_000_000


def _remap_covariates(long: pa.Table, cohort_row_ids: NDArray[np.int64]) -> pa.Table:
    """Keep the covariates of population rows and renumber them to population row ids."""
    import pyarrow as pa

    n_cohort = cohort_row_ids.size
    if n_cohort == 0 or long.num_rows == 0:
        return covariates_schema().empty_table()
    col_idx = long.schema.get_field_index("row_id")
    raw_col = long.column("row_id")
    dense_cohort = (
        cohort_row_ids[0] == 0
        and cohort_row_ids[-1] == n_cohort - 1
        and bool(np.all(cohort_row_ids[1:] == cohort_row_ids[:-1] + 1))
    )
    if dense_cohort:
        rows_fast = np.asarray(raw_col.to_numpy(zero_copy_only=False))
        if int(np.min(rows_fast)) >= 0 and int(np.max(rows_fast)) < n_cohort:
            if raw_col.type == pa.int32():
                return long
            return long.set_column(col_idx, "row_id", raw_col.cast(pa.int32()))

    if (native := native_module()) is not None:
        cov_col = long.column("covariate_id")
        val_col = long.column("value")
        day_col = long.column("day_offset")
        all_null_days = day_col.null_count == long.num_rows
        days_ok = all_null_days or day_col.null_count == 0
        if (
            raw_col.null_count == 0
            and cov_col.null_count == 0
            and val_col.null_count == 0
            and days_ok
            and pa.types.is_integer(raw_col.type)
            and pa.types.is_integer(cov_col.type)
            and (pa.types.is_floating(val_col.type) or pa.types.is_integer(val_col.type))
            and (all_null_days or pa.types.is_integer(day_col.type))
        ):
            cov_idx = long.schema.get_field_index("covariate_id")
            val_idx = long.schema.get_field_index("value")
            day_idx = long.schema.get_field_index("day_offset")
            row_chunks: list[NDArray[Any]] = []
            cov_chunks: list[NDArray[Any]] = []
            val_chunks: list[NDArray[Any]] = []
            day_chunks: list[NDArray[Any]] | None = None if all_null_days else []
            for batch in long.to_batches(max_chunksize=2_000_000):
                r = batch.column(col_idx).to_numpy(zero_copy_only=False)
                if r.dtype not in (np.int32, np.int64):
                    r = r.astype(np.int64, copy=False)
                c = batch.column(cov_idx).to_numpy(zero_copy_only=False)
                if c.dtype not in (np.int32, np.int64):
                    c = c.astype(np.int64, copy=False)
                v = batch.column(val_idx).to_numpy(zero_copy_only=False)
                if v.dtype not in (np.float32, np.float64):
                    v = v.astype(np.float32, copy=False)
                row_chunks.append(r)
                cov_chunks.append(c)
                val_chunks.append(v)
                if day_chunks is not None:
                    d = batch.column(day_idx).to_numpy(zero_copy_only=False)
                    if d.dtype not in (np.int32, np.int64):
                        d = d.astype(np.int32, copy=False)
                    day_chunks.append(d)
            kept_r, kept_c, kept_v, kept_d = native.remap_covariates_chunks(
                row_chunks,
                cov_chunks,
                val_chunks,
                day_chunks,
                np.ascontiguousarray(cohort_row_ids, dtype=np.int64),
            )
            return pa.table(
                [
                    pa.array(kept_r, type=pa.int32()),
                    pa.array(kept_c, type=pa.int64()),
                    pa.array(kept_v, type=pa.float32()),
                    pa.nulls(kept_r.size, type=pa.int32())
                    if kept_d is None
                    else pa.array(kept_d, type=pa.int32()),
                ],
                schema=covariates_schema(),
            )

    rows = np.asarray(raw_col.to_numpy(zero_copy_only=False))
    min_cohort_id = int(np.min(cohort_row_ids))
    max_cohort_id = int(np.max(cohort_row_ids))
    if min_cohort_id >= 0 and max_cohort_id < _REMAP_LUT_CAP:
        lut = np.full(max_cohort_id + 1, -1, dtype=np.int32)
        lut[cohort_row_ids] = np.arange(n_cohort, dtype=np.int32)
        in_range = (rows >= 0) & (rows < lut.size)
        if bool(np.all(in_range)):
            mapped = lut[rows]
        else:
            mapped = np.full(rows.size, -1, dtype=np.int32)
            mapped[in_range] = lut[rows[in_range]]
        matched = mapped >= 0
        if bool(np.all(matched)):
            return long.set_column(col_idx, "row_id", pa.array(mapped, type=pa.int32()))
        pa_mask = pa.array(matched)
        kept_rows = mapped[matched]
        if long.column("day_offset").null_count == long.num_rows:
            kept = long.select(["covariate_id", "value"]).filter(pa_mask)
            return pa.table(
                [
                    pa.array(kept_rows, type=pa.int32()),
                    kept.column(0),
                    kept.column(1),
                    pa.nulls(kept_rows.size, pa.int32()),
                ],
                schema=covariates_schema(),
            )
        kept = long.filter(pa_mask)
        return kept.set_column(col_idx, "row_id", pa.array(kept_rows, type=pa.int32()))
    position = np.clip(np.searchsorted(cohort_row_ids, rows), 0, n_cohort - 1)
    matched = cohort_row_ids[position] == rows
    kept = long.filter(pa.array(matched))
    return kept.set_column(col_idx, "row_id", pa.array(position[matched].astype(np.int32)))


def extract_with_cohorts(
    problem: Problem,
    cdm: CdmDatabase,
    covariates: Covariates | None,
    *,
    cohorts: Mapping[int, Cohort] | None,
    max_persons: int | None,
    max_outcomes: int | None = None,
    seed: int,
    cache: str | os.PathLike[str] | None,
    argument: str | None = None,
    allow_empty_covariates: bool = False,
) -> PredictionData:
    """Do the work of `extract`, reading each cohort where it is at this site.

    ``cohorts`` maps a cohort id of the specification (the problem's target and outcome,
    and the cohorts used as covariates) to the cohort to read in this database's cohort
    table. The specification is not changed: the data carries the problem and the
    covariates as given, and a covariate made from a cohort keeps the id it has in the
    specification. A study or a model therefore means the same covariates at every
    site, whatever the sites call their cohorts. Used by ``run`` and ``validate``.
    ``argument`` names the caller's mapping in the warning for an empty covariate
    cohort (`_covariate_cohorts`).
    """
    import pyarrow.compute as pc

    cdm._require_open()
    if covariates is None:
        covariates = Covariates.default()
    at_site = _site_cohorts(cohorts)
    target = _resolve_cohort(problem.target, at_site(problem.target), "target")
    outcome = _resolve_cohort(problem.outcome, at_site(problem.outcome), "outcome")
    _check_extraction(problem, covariates, cache, allow_empty_covariates=allow_empty_covariates)
    check_index_day_outcome(problem, covariates, at_site, outcome.read_id)
    if max_persons is not None and max_persons < 1:
        raise SpecError(
            message(
                "max_persons must be at least 1.",
                "It is the largest number of people to sample from the target cohort.",
                "Pass a positive number, or None for everyone.",
                max_persons,
            )
        )
    if max_outcomes is not None and (isinstance(max_outcomes, bool) or max_outcomes < 1):
        raise SpecError(
            message(
                "max_outcomes must be at least 1.",
                "It is the largest number of outcome-positive entries to keep when "
                "performing outcome-aware subsampling.",
                "Pass a positive integer, or None for everyone.",
                max_outcomes,
            )
        )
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
    t_extract0 = time.perf_counter()
    with progress_scope(f"Extracting cohort {target.read_id}"):
        cov_resolved, generated_table, scoped_ids = _prepare_cohorts(
            cdm,
            covariates,
            at_site,
            required=[(target, "target"), (outcome, "outcome")],
            argument=argument,
        )
        d = cdm._adapter.dialect
        existing_table = d.qualify(cdm.cohort_schema, cdm.cohort_table)
        target_table = _cohort_table_ref(target, existing_table, generated_table)
        outcome_is_scoped = outcome.from_definition and outcome.read_id in scoped_ids
        outcome_table = (
            None
            if outcome_is_scoped
            else _cohort_table_ref(outcome, existing_table, generated_table)
        )
        scoped_cov_ids = {
            r.read_id for r in cov_resolved if r.from_definition and r.read_id in scoped_ids
        }
        sampled = None
        if max_persons is not None:
            sampled = (
                f"Entries of a random sample of at most {max_persons} persons from the target "
                f"cohort (seed {seed})"
            )

        def _select_labelled(rows_tbl: pa.Table, outcomes_tbl: pa.Table | None) -> Labelled:
            assert outcomes_tbl is not None
            res = label(rows_tbl, outcomes_tbl, problem, target_description=sampled)
            if not pc.any(res.population.column("outcome")).as_py():
                raise DataError(
                    message(
                        "Nobody in the population has the outcome.",
                        "A model cannot be fitted or evaluated without outcomes.",
                        "Check the outcome cohort, the time-at-risk and the population rules; the "
                        "attrition shows where outcomes were lost.",
                        [
                            (
                                s.step,
                                safe_log_count(s.entries),
                                None
                                if s.outcomes is None
                                else safe_outcome_count(s.entries, s.outcomes),
                            )
                            for s in res.steps
                        ],
                    )
                )
            if max_outcomes is not None:
                res = subsample_labelled(res, max_outcomes, seed)
            n_pop = res.population.num_rows
            n_out = int(pc.sum(res.population.column("outcome")).as_py() or 0)
            logger.info(
                "Labelled population: %s entries (%s outcomes)",
                safe_log_count(n_pop),
                safe_outcome_count(n_pop, n_out),
            )
            return res

        raw = _rows_and_covariates(
            cdm,
            covariates,
            target=target,
            target_table=target_table,
            cov_resolved=cov_resolved,
            existing_table=existing_table,
            generated_table=generated_table,
            scoped_outcome=outcome if outcome_is_scoped else None,
            scoped_cov_ids=scoped_cov_ids,
            cov_warning_argument=argument,
            max_persons=max_persons,
            max_outcomes=max_outcomes,
            sample_start_date=(
                str(problem.start_date)
                if max_persons is not None and problem.start_date is not None
                else None
            ),
            sample_end_date=(
                str(problem.end_date)
                if max_persons is not None and problem.end_date is not None
                else None
            ),
            problem_for_cache=problem if max_outcomes is not None else None,
            outcome_fingerprint_target=(
                (outcome, outcome_table) if max_outcomes is not None else None
            ),
            seed=seed,
            cache=cache,
            outcome_table=outcome_table,
            outcomes_query_for_table=lambda rows_table, out_tbl: outcomes_sql(
                d, rows_table, out_tbl, outcome.read_id
            ),
            select_fn=_select_labelled if (cache is None or max_outcomes is not None) else None,
        )
        extracted_long = raw.extracted
        reference = raw.reference
        if raw.labelled is not None:
            labelled = raw.labelled
        else:
            assert raw.rows is not None
            try:
                labelled = _select_labelled(raw.rows, raw.outcomes)
                raw.rows = None
                raw.outcomes = None
            except Exception:
                if extracted_long.temp_dir is not None:
                    extracted_long.temp_dir.cleanup()
                raise
        population = labelled.population
        covariate_data, attrition = _selected(
            labelled,
            extracted_long,
            reference,
            pre_filtered=raw.pre_filtered,
            n_raw_rows=raw.n_raw_rows,
        )
        del labelled, extracted_long, reference, raw
    n_final = population.num_rows
    n_final_outcomes = int(pc.sum(population.column("outcome")).as_py() or 0)
    logger.info(
        "Extraction complete: %s entries (%s outcomes) x %d covariates in %.1fs",
        safe_log_count(n_final),
        safe_outcome_count(n_final, n_final_outcomes),
        covariate_data.shape[1],
        time.perf_counter() - t_extract0,
    )
    source = cdm.source
    hashed: dict[str, Any] = {
        "problem": problem,
        "covariates": covariates,
        "max_persons": max_persons,
    }
    if max_outcomes is not None:
        hashed["max_outcomes"] = max_outcomes
    return PredictionData._create(
        problem=problem,
        covariates=covariates,
        population=population,
        attrition=attrition,
        covariate_data=covariate_data,
        source=source,
        provenance=capture_provenance(spec_hash=spec_hash(hashed), source=source, seed=seed),
    )


@dataclass(frozen=True, slots=True)
class NewPeople:
    """What `extract_new` returns: the people to predict for and their covariates.

    Attributes:
        population: The population table, with null ``outcome``, ``days_to_outcome``,
            ``days_at_risk`` and ``follow_up_complete``.
        covariate_data: Their covariates, by the population's ``row_id``.
        attrition: The rules applied, and those that could not be.
        source: The database.
    """

    population: pa.Table
    covariate_data: CovariateData
    attrition: Attrition
    source: DataSource


def extract_new(
    problem: Problem,
    cdm: CdmDatabase,
    covariates: Covariates,
    *,
    target: Cohort | None,
    outcome: Cohort | None,
    cohorts: Mapping[int, Cohort] | None,
    cache: str | os.PathLike[str] | None,
) -> NewPeople:
    """Extract covariates for people whose outcome is not known. Used by ``predict``.

    The cohort-row table and the covariates are built as by `extract_with_cohorts`
    (and share its cache). Nothing is labelled: the population rules that need no
    follow-up are applied (`select_new`), and of the
    outcome cohort, when one is given, only entries that start before the index date
    are read, in the query itself (`prior_outcomes_sql`).

    ``target`` and ``outcome`` are cohorts of this database. ``target`` defaults to the
    problem's target, read through ``cohorts`` like the cohorts used as covariates.

    Raises:
        CohortError: If the target cohort, or the outcome cohort when one is given, is
            missing or empty.
        SpecError: If a covariate window overlaps the time-at-risk.
    """
    cdm._require_open()
    t_new0 = time.perf_counter()
    at_site = _site_cohorts(cohorts)
    target_spec = target if target is not None else problem.target
    target_site = target if target is not None else at_site(problem.target)
    resolved_target = _resolve_cohort(target_spec, target_site, "target")
    resolved_outcome = None if outcome is None else _resolve_cohort(outcome, outcome, "outcome")
    _check_extraction(problem, covariates, cache)
    check_index_day_outcome(
        problem,
        covariates,
        at_site,
        resolved_outcome.read_id
        if resolved_outcome is not None
        else _effective_cohort_id(at_site(problem.outcome)),
    )
    required: list[tuple[_ResolvedCohort, str]] = [(resolved_target, "target")]
    if resolved_outcome is not None:
        # Counted as extract counts it: a wrong id would remove nobody while the
        # attrition says people with a prior outcome were removed.
        required.append((resolved_outcome, "outcome"))
    cov_resolved, generated_table, scoped_ids = _prepare_cohorts(
        cdm, covariates, at_site, required=required, argument="predict(cohorts=...)"
    )
    d = cdm._adapter.dialect
    existing_table = d.qualify(cdm.cohort_schema, cdm.cohort_table)
    target_table = _cohort_table_ref(resolved_target, existing_table, generated_table)
    outcome_is_scoped = (
        resolved_outcome is not None
        and resolved_outcome.from_definition
        and resolved_outcome.read_id in scoped_ids
    )
    outcome_table = (
        None
        if resolved_outcome is None or outcome_is_scoped
        else _cohort_table_ref(resolved_outcome, existing_table, generated_table)
    )
    scoped_cov_ids = {
        r.read_id for r in cov_resolved if r.from_definition and r.read_id in scoped_ids
    }
    raw = _rows_and_covariates(
        cdm,
        covariates,
        target=resolved_target,
        target_table=target_table,
        cov_resolved=cov_resolved,
        existing_table=existing_table,
        generated_table=generated_table,
        scoped_outcome=resolved_outcome if outcome_is_scoped else None,
        scoped_cov_ids=scoped_cov_ids,
        cov_warning_argument="predict(cohorts=...)",
        max_persons=None,
        seed=0,
        cache=cache,
        outcome_table=outcome_table,
        outcomes_query_for_table=None
        if resolved_outcome is None
        else lambda rows_table, out_tbl: prior_outcomes_sql(
            d, rows_table, out_tbl, resolved_outcome.read_id
        ),
        select_fn=(lambda r, p: select_new(r, p, problem)) if cache is None else None,
    )
    extracted_long = raw.extracted
    reference = raw.reference
    if raw.labelled is not None:
        selected = raw.labelled
    else:
        assert raw.rows is not None
        try:
            selected = select_new(raw.rows, raw.outcomes, problem)
            raw.rows = None
            raw.outcomes = None
        except Exception:
            if extracted_long.temp_dir is not None:
                extracted_long.temp_dir.cleanup()
            raise
    covariate_data, attrition = _selected(
        selected,
        extracted_long,
        reference,
        pre_filtered=raw.pre_filtered,
        n_raw_rows=raw.n_raw_rows,
    )
    del extracted_long, reference, raw
    logger.info(
        "Extracted %s new entries x %s covariates in %.1fs",
        safe_log_count(selected.population.num_rows),
        f"{covariate_data.shape[1]:,}",
        time.perf_counter() - t_new0,
    )
    return NewPeople(
        population=selected.population,
        covariate_data=covariate_data,
        attrition=attrition,
        source=cdm.source,
    )


def covariate_cohorts(covariates: Covariates | None) -> list[Cohort]:
    """Return the cohorts that ``covariates`` uses as covariates (``CohortPresence``)."""
    if covariates is None:
        return []
    return [
        cohort
        for analysis in covariates.analyses
        if isinstance(analysis, CohortPresence)
        for cohort in analysis.cohorts
    ]


def checked_cohort_mapping(
    cohorts: Mapping[int, Cohort] | None,
    *,
    known: Sequence[Cohort],
    covariate_groups: Sequence[Sequence[Cohort]],
    what: str,
) -> dict[int, Cohort]:
    """Check a mapping from cohort ids of a specification to cohorts here, and copy it.

    Args:
        cohorts: The mapping as the caller gave it, or ``None``.
        known: Every cohort of the specification (a model's or a study's) that the
            mapping may name.
        covariate_groups: The cohorts used as covariates, one group per covariate
            specification (a model's, or each analysis of a study).
        what: The specification, for messages ("the model", "the study").

    Raises:
        SpecError: If ``cohorts`` is not a mapping from whole numbers to cohorts, if a
            key names no cohort of the specification (a typo would otherwise leave the
            cohort read under its own id, unnoticed), or if two cohorts used as
            covariates by one specification would be read from the same cohort here
            (they would give two identical covariates, and a model with a weight on
            each would count that cohort twice).
    """
    if cohorts is None:
        return {}
    if not isinstance(cohorts, Mapping) or not all(
        isinstance(key, int) and not isinstance(key, bool) and isinstance(value, Cohort)
        for key, value in cohorts.items()
    ):
        raise SpecError(
            message(
                "cohorts is not a mapping from cohort ids to cohorts.",
                f"It maps the id of a cohort of {what} to the cohort that holds it here.",
                "Pass a dict such as {1: Cohort(1001)}.",
                cohorts,
            )
        )
    mapping = dict(cohorts)
    ids = sorted({int(c.id) for c in known if c.id is not None})
    unknown = sorted(key for key in mapping if key not in ids)
    if unknown:
        raise SpecError(
            message(
                f"cohorts maps {'an id' if len(unknown) == 1 else 'ids'} that "
                f"{'names' if len(unknown) == 1 else 'name'} no cohort of {what}: "
                f"{', '.join(map(str, unknown))}.",
                f"A key of cohorts is the id a cohort has in {what}; any other key would "
                "be ignored and the cohort it was meant for read under its own id.",
                f"Use the ids of {what}'s cohorts as keys: {', '.join(map(str, ids))}.",
                {key: mapping[key] for key in unknown},
            )
        )
    for group in covariate_groups:
        read_from: dict[tuple[bool, int], set[int]] = {}
        for cohort in group:
            spec_id = _effective_cohort_id(cohort)
            if spec_id is None:
                continue
            here = mapping.get(int(cohort.id), cohort) if cohort.id is not None else cohort
            read_key = _cohort_read_key(here)
            if read_key is not None:
                read_from.setdefault(read_key, set()).add(spec_id)
        shared = {local: sorted(spec) for local, spec in read_from.items() if len(spec) > 1}
        if shared:
            (_, local), spec = next(iter(sorted(shared.items())))
            raise SpecError(
                message(
                    f"cohorts reads the covariate cohorts {', '.join(map(str, spec))} of "
                    f"{what} from the same cohort {local} here.",
                    "They would give identical covariates, and a model with a weight on "
                    "each would count that cohort more than once.",
                    "Map each covariate cohort to its own cohort here. A cohort this site "
                    "does not have can be mapped to an empty cohort, which gives no "
                    "covariate; each missing cohort needs an empty cohort of its own.",
                    {local: spec},
                )
            )
    return mapping


def _site_cohorts(cohorts: Mapping[int, Cohort] | None) -> Callable[[Cohort], Cohort]:
    """Return the function that gives the cohort to read here for a specification's cohort."""
    local = dict(cohorts or {})

    def at_site(cohort: Cohort) -> Cohort:
        return local.get(cohort.id, cohort) if cohort.id is not None else cohort

    return at_site


def _check_cohort_presence_collisions(covariates: Covariates) -> None:
    """Reject any ``CohortPresence`` analysis whose cohorts resolve to the same spec id."""
    for analysis in covariates.analyses:
        if not isinstance(analysis, CohortPresence):
            continue
        seen_spec_ids: set[int] = set()
        for cohort in analysis.cohorts:
            spec_id = _effective_cohort_id(cohort)
            if spec_id is None:
                continue
            if spec_id in seen_spec_ids:
                raise SpecError(
                    message(
                        f"CohortPresence resolves multiple cohorts to the same id {spec_id}.",
                        "Each cohort in CohortPresence must map to a distinct covariate id, "
                        "so two entries with the same id or derived definition id cannot share "
                        "one CohortPresence analysis.",
                        "Assign distinct cohort ids or remove the colliding entry.",
                        spec_id,
                    )
                )
            seen_spec_ids.add(spec_id)


def _check_extraction(
    problem: Problem,
    covariates: Covariates,
    cache: str | os.PathLike[str] | None,
    *,
    allow_empty_covariates: bool = False,
) -> None:
    """Run the checks of an extraction that need no database."""
    if not covariates.analyses and not allow_empty_covariates:
        raise SpecError(
            message(
                "The covariates have no analyses.",
                "Nothing would be extracted.",
                "Give at least one analysis, or leave covariates out to use the default.",
                covariates,
            )
        )
    _check_cohort_presence_collisions(covariates)
    _check_windows(problem, covariates)
    if cache is not None and Path(cache).exists() and not Path(cache).is_dir():
        raise SpecError(
            message(
                "cache must be a folder.",
                "Extractions are stored as files inside it.",
                "Pass the path of a folder; it is created if it does not exist.",
                str(cache),
            )
        )


def _cohort_table_ref(
    resolved: _ResolvedCohort, existing_table: str, generated_table: str | None
) -> str:
    """Return the qualified SQL table reference holding ``resolved``."""
    if resolved.from_definition:
        assert generated_table is not None
        return generated_table
    return existing_table


def _cohort_table_label(cdm: CdmDatabase, *, from_definition: bool) -> str:
    """Return the human-readable ``schema.table`` label for a cohort source."""
    if from_definition:
        return f"{cdm.work_schema}.{GENERATED_COHORT_TABLE}"
    return f"{cdm.cohort_schema}.{cdm.cohort_table}"


def _covariate_cohorts_source(
    cov_resolved: Sequence[_ResolvedCohort],
    existing_table: str,
    generated_table: str | None,
    *,
    scoped_table: str | None = None,
    scoped_ids: set[int] | None = None,
) -> tuple[str, dict[int, str] | None]:
    """Return the SQL table or discriminated ``UNION ALL`` subquery for ``CohortPresence``.

    Returns ``(table_or_subquery, cohort_sources)``; ``cohort_sources`` maps ``spec_id``
    to its ``_source_kind`` (``'existing'``, ``'generated'``, or ``'scoped'``) whenever
    more than one backing table is unioned, or ``None`` when all cohorts come from one table.
    """
    scoped = scoped_ids or set()

    def _source_kind(r: _ResolvedCohort) -> str:
        if not r.from_definition:
            return "existing"
        if r.read_id in scoped:
            return "scoped"
        return "generated"

    existing_ids = sorted({r.read_id for r in cov_resolved if _source_kind(r) == "existing"})
    generated_ids = sorted({r.read_id for r in cov_resolved if _source_kind(r) == "generated"})
    ephem_ids = sorted({r.read_id for r in cov_resolved if _source_kind(r) == "scoped"})

    buckets: list[tuple[str, str, list[int]]] = []
    if existing_ids:
        buckets.append(("existing", existing_table, existing_ids))
    if generated_ids:
        assert generated_table is not None
        buckets.append(("generated", generated_table, generated_ids))
    if ephem_ids:
        assert scoped_table is not None
        buckets.append(("scoped", scoped_table, ephem_ids))

    if not buckets:
        return existing_table, None
    if len(buckets) == 1:
        return buckets[0][1], None

    parts = [
        "  SELECT "
        f"'{kind}' AS _source_kind, cohort_definition_id, subject_id, "
        "cohort_start_date, cohort_end_date\n"
        f"  FROM {table_ref}\n"
        f"  WHERE cohort_definition_id IN ({', '.join(str(i) for i in ids)})"
        for kind, table_ref, ids in buckets
    ]
    union_sql = "(\n" + "\n  UNION ALL\n".join(parts) + "\n)"
    return union_sql, {r.spec_id: _source_kind(r) for r in cov_resolved}


def _warn_empty_covariate_cohort(
    cdm: CdmDatabase,
    resolved: _ResolvedCohort,
    *,
    argument: str | None,
    stacklevel: int = 4,
) -> None:
    """Warn that a ``CohortPresence`` cohort had zero entries."""
    table_label = _cohort_table_label(cdm, from_definition=resolved.from_definition)
    hint = (
        f" The usual cause is a cohort this site keeps under another id: map the "
        f"model's cohort {resolved.spec_cohort.id} to it with {argument}."
        if argument is not None
        and resolved.site_cohort is resolved.spec_cohort
        and resolved.spec_cohort.id is not None
        else ""
    )
    # Not an error: at a small site of a network study a covariate cohort can be
    # empty. But a wrong cohort id looks the same, so say it.
    _progress_warn(
        f"The cohort {resolved.read_id} used by CohortPresence has no entries in "
        f"{table_label}, so it gives no covariate. Check "
        f"the cohort id if you expected people in it.{hint}",
        stacklevel=stacklevel,
    )


def _prepare_cohorts(
    cdm: CdmDatabase,
    covariates: Covariates,
    at_site: Callable[[Cohort], Cohort],
    *,
    required: Sequence[tuple[_ResolvedCohort, str]],
    argument: str | None = None,
) -> tuple[list[_ResolvedCohort], str | None, set[int]]:
    """Generate eager definition cohorts, check entry counts, and identify scoped definitions.

    When optimization is enabled (``optimize=True`` and ``person_scope`` active), Circe
    definitions for outcome and ``CohortPresence`` cohorts that are not already cached in
    ``work_schema.prognos_cohort`` are deferred and returned in ``scoped_ids`` so they can
    be generated restricted to the target (or kept) persons inside ``_rows_and_covariates``.
    All definition cohorts are still validated upfront (``work_schema``, conflicting ids,
    JSON validity, and CircePy availability) before any database queries execute.

    Raises:
        CohortError: If a required cohort is missing or empty, or cannot be generated.
        MissingDependencyError: If a cohort definition needs ``prognos[cohorts]``.
    """
    cov_resolved = [
        _resolve_cohort(cohort, at_site(cohort), "covariate")
        for cohort in covariate_cohorts(covariates)
    ]
    all_resolved = [*(r for r, _ in required), *cov_resolved]
    all_defs = [
        (r.read_id, r.definition)
        for r in all_resolved
        if r.from_definition and r.definition is not None
    ]
    if all_defs:
        validate_definition_cohorts(cdm, all_defs)

    cfg = resolve_config(optimize=bool(getattr(cdm, "_optimize", True)))
    can_scope = cfg.enabled and cfg.is_pass_enabled("person_scope") and cfg.enable_person_scope

    eager_ids: set[int] = set()
    eager_defs: list[tuple[int, str]] = []
    scoped_ids: set[int] = set()

    for resolved, role in required:
        if not resolved.from_definition or resolved.definition is None:
            continue
        already_cached = (
            resolved.definition_hash is not None
            and cdm._generated_cohorts.get(resolved.read_id) == resolved.definition_hash
        )
        if role == "target" or not can_scope or already_cached or resolved.read_id in eager_ids:
            eager_ids.add(resolved.read_id)
            eager_defs.append((resolved.read_id, resolved.definition))
        else:
            scoped_ids.add(resolved.read_id)

    for resolved in cov_resolved:
        if not resolved.from_definition or resolved.definition is None:
            continue
        already_cached = (
            resolved.definition_hash is not None
            and cdm._generated_cohorts.get(resolved.read_id) == resolved.definition_hash
        )
        if not can_scope or already_cached or resolved.read_id in eager_ids:
            eager_ids.add(resolved.read_id)
            eager_defs.append((resolved.read_id, resolved.definition))
        else:
            scoped_ids.add(resolved.read_id)

    generated_table = ensure_generated_cohorts(cdm, eager_defs) if eager_defs else None

    d = cdm._adapter.dialect
    existing_table = d.qualify(cdm.cohort_schema, cdm.cohort_table)
    existing_ids = [r.read_id for r in all_resolved if not r.from_definition]
    generated_ids = [
        r.read_id for r in all_resolved if r.from_definition and r.read_id not in scoped_ids
    ]
    with progress_scope("Checking cohort counts"):
        existing_counts = (
            cdm._count_cohorts_in_table(existing_table, existing_ids) if existing_ids else {}
        )
        generated_counts = (
            cdm._count_cohorts_in_table(generated_table, generated_ids)
            if generated_ids and generated_table is not None
            else {}
        )

    def count_of(resolved: _ResolvedCohort) -> int:
        bucket = generated_counts if resolved.from_definition else existing_counts
        return bucket.get(resolved.read_id, 0)

    for resolved in cov_resolved:
        if resolved.from_definition and resolved.read_id in scoped_ids:
            continue
        if count_of(resolved) == 0:
            _warn_empty_covariate_cohort(cdm, resolved, argument=argument, stacklevel=4)
    checked_required: list[tuple[_ResolvedCohort, str]] = []
    for resolved, role in required:
        if resolved.from_definition and resolved.read_id in scoped_ids:
            continue
        checked_required.append((resolved, role))
        if count_of(resolved) == 0:
            table_label = _cohort_table_label(cdm, from_definition=resolved.from_definition)
            raise CohortError(
                message(
                    f"The {role} cohort is missing or empty.",
                    f"The cohort table {table_label} has no rows "
                    f"with cohort_definition_id {resolved.read_id}.",
                    "Generate the cohort first, or check the cohort id and cohort table.",
                    resolved.site_cohort,
                )
            )
    if checked_required:
        summary = ", ".join(
            f"{role} {resolved.read_id} ({safe_log_count(count_of(resolved))} entries)"
            for resolved, role in checked_required
        )
        logger.info("Prepared cohorts: %s", summary)
    return cov_resolved, generated_table, scoped_ids


@dataclass(slots=True)
class _RawExtraction:
    rows: pa.Table | None
    outcomes: pa.Table | None
    labelled: Labelled | None
    extracted: _ExtractedCovariates
    reference: pa.Table
    pre_filtered: bool
    n_raw_rows: int


def _rows_and_covariates(
    cdm: CdmDatabase,
    covariates: Covariates,
    *,
    target: _ResolvedCohort,
    target_table: str,
    cov_resolved: Sequence[_ResolvedCohort],
    existing_table: str,
    generated_table: str | None,
    max_persons: int | None,
    seed: int,
    cache: str | os.PathLike[str] | None,
    outcome_table: str | None = None,
    outcomes_query_for_table: Callable[[str, str], str] | None = None,
    scoped_outcome: _ResolvedCohort | None = None,
    scoped_cov_ids: set[int] | None = None,
    cov_warning_argument: str | None = None,
    select_fn: Callable[[pa.Table, pa.Table | None], Labelled] | None = None,
    max_outcomes: int | None = None,
    sample_start_date: str | None = None,
    sample_end_date: str | None = None,
    problem_for_cache: Problem | None = None,
    outcome_fingerprint_target: tuple[_ResolvedCohort, str | None] | None = None,
) -> _RawExtraction:
    """Build the cohort-row table and the covariates, from the cache when it has them.

    ``outcomes_query_for_table`` gives the query for outcome entries from the cohort-row
    table and the outcome cohort table; ``None`` reads no outcomes. When ``scoped_outcome``
    is provided, the outcome Circe definition is generated on the fly restricted to the
    distinct persons in the target cohort-row table. Deferred ``scoped_cov_ids`` are
    generated restricted to the final kept cohort rows right before covariate extraction.
    """
    import pyarrow as pa

    adapter = cdm._adapter
    d = adapter.dialect
    target_id = target.read_id
    source = cdm.source
    scoped_cov = scoped_cov_ids or set()
    entry: Path | None = None
    plain_key: dict[str, Any] = {}
    if cache is not None:
        fingerprint = adapter.fetch_arrow(cohort_fingerprint_sql(d, target_table, target_id))
        cov_fingerprints: dict[str, Any] = {}
        seen_cov_sources: set[tuple[bool, int]] = set()
        for r in cov_resolved:
            source_pair = (r.from_definition, r.read_id)
            if source_pair in seen_cov_sources:
                continue
            seen_cov_sources.add(source_pair)
            label = _cohort_table_label(cdm, from_definition=r.from_definition)
            if r.from_definition and r.read_id in scoped_cov:
                cov_fingerprints[f"{label}:{r.read_id}"] = {
                    "scoped": True,
                    "definition_hash": r.definition_hash,
                }
            else:
                cov_table = _cohort_table_ref(r, existing_table, generated_table)
                cov_fingerprints[f"{label}:{r.read_id}"] = {
                    "fingerprint": adapter.fetch_arrow(
                        cohort_fingerprint_sql(d, cov_table, r.read_id)
                    ).to_pylist()[0],
                    "definition_hash": r.definition_hash,
                }
        source_key = source_to_dict(source)
        target_table_label = _cohort_table_label(cdm, from_definition=target.from_definition)
        key: dict[str, Any] = {
            "extraction_format": _EXTRACTION_FORMAT,
            "covariate_cohorts": cov_fingerprints,
            # Which cohort of the specification is read from which cohort and table here.
            "covariate_cohorts_read": sorted(
                {
                    (
                        r.spec_id,
                        r.read_id,
                        _cohort_table_label(cdm, from_definition=r.from_definition),
                        r.definition_hash,
                    )
                    for r in cov_resolved
                },
                key=lambda item: (item[0], item[1], item[2], item[3] or ""),
            ),
            "cohort_names": [[r.spec_id, r.spec_cohort.name] for r in cov_resolved],
            "source": source_key,
            "cdm_schema": cdm.cdm_schema,
            "cohort_table": target_table_label,
            "target": target_id,
            "target_definition_hash": target.definition_hash,
            "target_fingerprint": fingerprint.to_pylist()[0],
            "cdm_tables": _cached_cdm_table_counts(cdm),
            "covariates": covariates,
            "names": [analysis.name for analysis in covariates.analyses],
            "max_persons": max_persons,
            "seed": seed if (max_persons is not None or max_outcomes is not None) else None,
        }
        if max_persons is not None and (
            sample_start_date is not None or sample_end_date is not None
        ):
            key["study_period"] = [sample_start_date, sample_end_date]
        if max_outcomes is not None:
            key["max_outcomes"] = max_outcomes
            key["problem"] = problem_for_cache
            if outcome_fingerprint_target is not None:
                out_res, out_tbl = outcome_fingerprint_target
                key["outcome_read_id"] = out_res.read_id
                key["outcome_definition_hash"] = out_res.definition_hash
                if scoped_outcome is not None or out_tbl is None:
                    key["outcome_scoped"] = True
                else:
                    key["outcome_fingerprint"] = adapter.fetch_arrow(
                        cohort_fingerprint_sql(d, out_tbl, out_res.read_id)
                    ).to_pylist()[0]
        source_id = f"{source.name}-{spec_hash(source_key)[:12]}"
        entry, plain_key = cache_entry(Path(cache), source_id, key)
    rows: pa.Table | None = None
    outcomes: pa.Table | None = None
    labelled: Labelled | None = None
    pre_filtered = False
    n_raw_rows = 0
    with ScratchSpace(
        adapter,
        work_schema=cdm.work_schema,
        optimize=cdm._optimize,
        owns_connection=cdm._owns,
        profile=cdm._sqlopt_profile,
    ) as scratch:
        if cdm._sqlopt_profile is None and scratch.session_profile is not None:
            cdm._sqlopt_profile = scratch.session_profile

        def _distinct_person_count(tbl: pa.Table) -> int:
            if tbl.num_rows == 0:
                return 0
            return int(np.unique(tbl.column("person_id").to_numpy(zero_copy_only=False)).size)

        def _fetch_outcomes(
            active_rows_ref: str,
            n_rows_in_ref: int,
            n_distinct_persons: int,
        ) -> pa.Table | None:
            if outcomes_query_for_table is None:
                return None
            if scoped_outcome is None:
                assert outcome_table is not None
                return adapter.fetch_arrow(outcomes_query_for_table(active_rows_ref, outcome_table))
            assert scoped_outcome.definition is not None
            # On Databricks, skip person-scoping above the broadcast cap: shuffle-joining a
            # multi-million-person table into every CDM scan inside Circe adds shuffle overhead
            # without broadcast pruning, whereas generating once into prognos_cohort is cached.
            if d.name == "databricks" and n_distinct_persons > DATABRICKS_BROADCAST_MAX_ROWS:
                cached_out_tbl = ensure_generated_cohorts(
                    cdm, [(scoped_outcome.read_id, scoped_outcome.definition)]
                )
                return adapter.fetch_arrow(
                    outcomes_query_for_table(active_rows_ref, cached_out_tbl)
                )
            created_scope = False
            if n_distinct_persons == n_rows_in_ref:
                scope_ref = active_rows_ref
            else:
                scope_ref = scratch.create(
                    _OUTCOME_SCOPE_TABLE,
                    f"SELECT DISTINCT person_id FROM {active_rows_ref}",
                    primary_key=("person_id",),
                )
                created_scope = True
            try:
                with scoped_generated_cohorts(
                    cdm,
                    [(scoped_outcome.read_id, scoped_outcome.definition)],
                    person_scope_table=scope_ref,
                    person_scope_rows=n_distinct_persons,
                ) as ephem_outcome_table:
                    return adapter.fetch_arrow(
                        outcomes_query_for_table(active_rows_ref, ephem_outcome_table)
                    )
            finally:
                if created_scope:
                    scratch.drop(_OUTCOME_SCOPE_TABLE)

        outcome_sample_cache = max_outcomes is not None
        if (
            entry is not None
            and outcome_sample_cache
            and all((entry / name).is_file() for name in _OUTCOME_SAMPLE_ENTRY_FILES)
        ):
            import pyarrow.parquet as pq

            logger.info("Reusing the cached outcome-sampled extraction in %s", entry)
            try:
                pop_tbl = read_parquet(entry / _POPULATION_FILE, population_schema())
                meta_obj = json.loads((entry / _SAMPLE_META_FILE).read_text(encoding="utf-8"))
                steps_cached = tuple(StepCounts(**s) for s in meta_obj["steps"])
                cohort_row_ids = np.asarray(
                    read_parquet(entry / _COHORT_ROW_IDS_FILE)
                    .column("cohort_row_id")
                    .to_numpy(zero_copy_only=False),
                    dtype=np.int64,
                )
                labelled = Labelled(
                    population=pop_tbl,
                    cohort_row_ids=cohort_row_ids,
                    steps=steps_cached,
                )
                pre_filtered = bool(meta_obj["pre_filtered"])
                n_raw_rows = int(meta_obj["n_raw_rows"])
                cov_cache_path = entry / _COVARIATES_FILE
                with pq.ParquetFile(cov_cache_path) as pf:
                    n_cov_rows = pf.metadata.num_rows
                reference = read_parquet(entry / _REFERENCE_FILE, reference_schema())
                if n_cov_rows > covariate_sql._effective_spill_rows():
                    extracted = _ExtractedCovariates(
                        table=None, path=cov_cache_path, reference=reference
                    )
                else:
                    extracted = _ExtractedCovariates(
                        table=read_parquet(cov_cache_path, covariates_schema()),
                        path=None,
                        reference=reference,
                    )
            except (OSError, ValueError, KeyError, TypeError, pa.ArrowInvalid) as error:
                raise DataError(
                    message(
                        "The cached extraction could not be read.",
                        f"A cache file in {entry} is damaged or unreadable: {error}",
                        "Delete the damaged cache folder and run extraction again.",
                        str(entry),
                    )
                ) from error
        elif (
            entry is not None
            and not outcome_sample_cache
            and all((entry / name).is_file() for name in _ENTRY_FILES)
        ):
            import pyarrow.parquet as pq

            logger.info("Reusing the cached extraction in %s", entry)
            try:
                rows = read_parquet(entry / _ROWS_FILE)
                n_raw_rows = rows.num_rows
                rows_ref = scratch.upload(
                    _ROWS_TABLE,
                    rows.select(["row_id", "person_id", "index_date"]),
                    indexes=(("person_id", "index_date"),),
                )
                cov_cache_path = entry / _COVARIATES_FILE
                with pq.ParquetFile(cov_cache_path) as pf:
                    n_cov_rows = pf.metadata.num_rows
                reference = read_parquet(entry / _REFERENCE_FILE, reference_schema())
                if n_cov_rows > covariate_sql._effective_spill_rows():
                    extracted = _ExtractedCovariates(
                        table=None, path=cov_cache_path, reference=reference
                    )
                else:
                    extracted = _ExtractedCovariates(
                        table=read_parquet(cov_cache_path, covariates_schema()),
                        path=None,
                        reference=reference,
                    )
            except (OSError, ValueError, KeyError, TypeError, pa.ArrowInvalid) as error:
                raise DataError(
                    message(
                        "The cached extraction could not be read.",
                        f"A cache file in {entry} is damaged or unreadable: {error}",
                        "Delete the damaged cache folder and run extraction again.",
                        str(entry),
                    )
                ) from error
            outcomes = _fetch_outcomes(rows_ref, n_raw_rows, _distinct_person_count(rows))
        else:
            sample_table = None
            if max_persons is not None:
                persons = adapter.fetch_arrow(
                    cohort_persons_sql(
                        d,
                        target_table,
                        target_id,
                        start_date=sample_start_date,
                        end_date=sample_end_date,
                    )
                )
                ids = np.asarray(persons.column("person_id").to_numpy(zero_copy_only=False))
                chosen = sample_persons(
                    ids.astype(np.int64), max_persons, derive_seed(seed, "extract.sample")
                )
                sample_table = scratch.upload(
                    _SAMPLE_TABLE,
                    pa.table({"person_id": pa.array(chosen)}),
                    indexes=(("person_id",),),
                )
            t_rows0 = time.perf_counter()
            with progress_scope(f"Extracting cohort rows (cohort {target_id})"):
                rows_sql = cohort_rows_sql(
                    d, cdm.cdm_schema, target_table, target_id, sample_table=sample_table
                )
                rows_ref = scratch.create(
                    _ROWS_TABLE,
                    rows_sql,
                    indexes=(("person_id", "index_date"),),
                    order_by=("person_id",),
                )
                rows = adapter.fetch_arrow(f"SELECT * FROM {rows_ref} ORDER BY row_id")
                n_raw_rows = rows.num_rows
                n_raw_persons = _distinct_person_count(rows)
            logger.info(
                "Fetched %s target cohort rows in %.1fs",
                safe_log_count(n_raw_rows),
                time.perf_counter() - t_rows0,
            )
            if outcomes_query_for_table is not None:
                t_out0 = time.perf_counter()
                with progress_scope(
                    f"Fetching outcomes for {safe_log_count(n_raw_rows)} cohort rows"
                ):
                    outcomes = _fetch_outcomes(rows_ref, n_raw_rows, n_raw_persons)
                logger.info(
                    "Fetched outcomes for %s cohort rows in %.1fs",
                    safe_log_count(n_raw_rows),
                    time.perf_counter() - t_out0,
                )

            cohort_ids = {
                r.spec_id: r.read_id
                for r in cov_resolved
                if r.spec_cohort.id is not None and r.spec_id != r.read_id
            }
            definition_ids = {
                r.spec_cohort.definition: (r.spec_id, r.read_id)
                for r in cov_resolved
                if r.spec_cohort.id is None and r.spec_cohort.definition is not None
            }

            n_active_persons = n_raw_persons
            if (entry is None or outcome_sample_cache) and select_fn is not None:
                labelled = select_fn(rows, outcomes)
                rows = None
                outcomes = None
                if labelled.population.num_rows == 0:
                    empty_ref = reference_schema().empty_table()
                    return _RawExtraction(
                        rows=None,
                        outcomes=None,
                        labelled=labelled,
                        extracted=_ExtractedCovariates(
                            table=covariates_schema().empty_table(),
                            path=None,
                            reference=empty_ref,
                        ),
                        reference=empty_ref,
                        pre_filtered=True,
                        n_raw_rows=n_raw_rows,
                    )
                identity_rows = labelled.population.num_rows == n_raw_rows and bool(
                    np.array_equal(labelled.cohort_row_ids, np.arange(n_raw_rows, dtype=np.int64))
                )
                can_fast_upload = adapter.can_fast_upload(labelled.population.num_rows)
                if identity_rows or not covariates.analyses:
                    pre_filtered = True
                elif can_fast_upload:
                    kept_rows_table = pa.table(
                        [
                            labelled.population.column("row_id").cast(pa.int64()),
                            labelled.population.column("person_id").cast(pa.int64()),
                            labelled.population.column("index_date"),
                        ],
                        names=["row_id", "person_id", "index_date"],
                    )
                    t_upload0 = time.perf_counter()
                    with progress_scope(
                        f"Uploading {safe_log_count(kept_rows_table.num_rows)} "
                        "pre-filtered cohort rows"
                    ):
                        rows_ref = scratch.upload(
                            _ROWS_TABLE,
                            kept_rows_table,
                            indexes=(("person_id", "index_date"),),
                        )
                    logger.info(
                        "Uploaded %s pre-filtered cohort rows in %.1fs",
                        safe_log_count(kept_rows_table.num_rows),
                        time.perf_counter() - t_upload0,
                    )
                    pre_filtered = True
                if pre_filtered:
                    n_active_persons = _distinct_person_count(labelled.population)

            cohort_n_rows = (
                labelled.population.num_rows
                if (pre_filtered and labelled is not None)
                else n_raw_rows
            )

            scoped_cov_resolved = [
                r
                for r in cov_resolved
                if r.from_definition and r.read_id in scoped_cov and r.definition is not None
            ]
            scoped_cov_pairs = [
                (r.read_id, r.definition) for r in scoped_cov_resolved if r.definition is not None
            ]
            if scoped_cov_pairs and (
                d.name == "databricks" and n_active_persons > DATABRICKS_BROADCAST_MAX_ROWS
            ):
                generated_table = ensure_generated_cohorts(cdm, scoped_cov_pairs)
                gen_counts = cdm._count_cohorts_in_table(
                    generated_table, [r.read_id for r in scoped_cov_resolved]
                )
                for resolved in scoped_cov_resolved:
                    if gen_counts.get(resolved.read_id, 0) == 0:
                        _warn_empty_covariate_cohort(
                            cdm,
                            resolved,
                            argument=cov_warning_argument,
                            stacklevel=5,
                        )
                scoped_cov_pairs = []
            if not covariates.analyses:
                empty_ref = reference_schema().empty_table()
                extracted = _ExtractedCovariates(
                    table=covariates_schema().empty_table(),
                    path=None,
                    reference=empty_ref,
                )
            elif scoped_cov_pairs:
                created_cov_scope = False
                if n_active_persons == cohort_n_rows:
                    cov_scope_ref = rows_ref
                else:
                    cov_scope_ref = scratch.create(
                        _COV_SCOPE_TABLE,
                        f"SELECT DISTINCT person_id FROM {rows_ref}",
                        primary_key=("person_id",),
                    )
                    created_cov_scope = True
                try:
                    with scoped_generated_cohorts(
                        cdm,
                        scoped_cov_pairs,
                        person_scope_table=cov_scope_ref,
                        person_scope_rows=n_active_persons,
                    ) as scoped_cov_table:
                        scoped_counts = cdm._count_cohorts_in_table(
                            scoped_cov_table, [r.read_id for r in scoped_cov_resolved]
                        )
                        for resolved in scoped_cov_resolved:
                            if scoped_counts.get(resolved.read_id, 0) == 0:
                                _warn_empty_covariate_cohort(
                                    cdm,
                                    resolved,
                                    argument=cov_warning_argument,
                                    stacklevel=5,
                                )
                        covariate_source, cohort_sources = _covariate_cohorts_source(
                            cov_resolved,
                            existing_table,
                            generated_table,
                            scoped_table=scoped_cov_table,
                            scoped_ids=scoped_cov,
                        )
                        context = ExtractionContext(
                            dialect=d.name,
                            cdm_schema=cdm.cdm_schema,
                            cohort_table=rows_ref,
                            generated_cohorts=covariate_source,
                            cohort_rows=cohort_n_rows if scratch._config.enabled else None,
                        )
                        extracted = run_analyses_disk_backed(
                            adapter,
                            covariates.analyses,
                            context,
                            exclude_concepts=covariates.exclude_concepts,
                            exclude_descendants=covariates.exclude_descendants,
                            cohort_ids=cohort_ids,
                            definition_ids=definition_ids,
                            cohort_sources=cohort_sources,
                            scratch=scratch,
                            allow_disk_backed=True,
                        )
                finally:
                    if created_cov_scope:
                        scratch.drop(_COV_SCOPE_TABLE)
            else:
                covariate_source, cohort_sources = _covariate_cohorts_source(
                    cov_resolved, existing_table, generated_table
                )
                context = ExtractionContext(
                    dialect=d.name,
                    cdm_schema=cdm.cdm_schema,
                    cohort_table=rows_ref,
                    generated_cohorts=covariate_source,
                    cohort_rows=cohort_n_rows if scratch._config.enabled else None,
                )
                extracted = run_analyses_disk_backed(
                    adapter,
                    covariates.analyses,
                    context,
                    exclude_concepts=covariates.exclude_concepts,
                    exclude_descendants=covariates.exclude_descendants,
                    cohort_ids=cohort_ids,
                    definition_ids=definition_ids,
                    cohort_sources=cohort_sources,
                    scratch=scratch,
                    allow_disk_backed=True,
                )
            reference = extracted.reference
            if entry is not None and outcome_sample_cache:
                assert labelled is not None
                cached_labelled = labelled
                cached_cov = extracted
                cached_pre_filtered = pre_filtered
                cached_n_raw = n_raw_rows

                def write_outcome_sampled(directory: Path) -> None:
                    write_parquet(
                        cached_labelled.population, directory / _POPULATION_FILE, compression="lz4"
                    )
                    write_parquet(
                        pa.table(
                            {"cohort_row_id": pa.array(cached_labelled.cohort_row_ids, pa.int64())}
                        ),
                        directory / _COHORT_ROW_IDS_FILE,
                        compression="lz4",
                    )
                    (directory / _SAMPLE_META_FILE).write_text(
                        json.dumps(
                            {
                                "pre_filtered": cached_pre_filtered,
                                "n_raw_rows": cached_n_raw,
                                "steps": [dataclasses.asdict(s) for s in cached_labelled.steps],
                            }
                        ),
                        encoding="utf-8",
                    )
                    if cached_cov.path is not None:
                        dst = directory / _COVARIATES_FILE
                        try:
                            os.link(cached_cov.path, dst)
                        except OSError:
                            shutil.copy2(cached_cov.path, dst)
                    else:
                        assert cached_cov.table is not None
                        write_parquet(
                            cached_cov.table, directory / _COVARIATES_FILE, compression="lz4"
                        )
                    write_parquet(
                        cached_cov.reference, directory / _REFERENCE_FILE, compression="lz4"
                    )

                store_entry(entry, plain_key, write_outcome_sampled)
                if extracted.path is not None and (entry / _COVARIATES_FILE).is_file():
                    if extracted.temp_dir is not None:
                        extracted.temp_dir.cleanup()
                    extracted = _ExtractedCovariates(
                        table=None, path=entry / _COVARIATES_FILE, reference=reference
                    )
            elif entry is not None:
                assert rows is not None
                extracted_rows = rows
                extracted_cov = extracted

                def write(directory: Path) -> None:
                    write_parquet(extracted_rows, directory / _ROWS_FILE, compression="lz4")
                    if extracted_cov.path is not None:
                        dst = directory / _COVARIATES_FILE
                        try:
                            os.link(extracted_cov.path, dst)
                        except OSError:
                            shutil.copy2(extracted_cov.path, dst)
                    else:
                        assert extracted_cov.table is not None
                        write_parquet(
                            extracted_cov.table, directory / _COVARIATES_FILE, compression="lz4"
                        )
                    write_parquet(
                        extracted_cov.reference, directory / _REFERENCE_FILE, compression="lz4"
                    )

                store_entry(entry, plain_key, write)
                if extracted.path is not None and (entry / _COVARIATES_FILE).is_file():
                    if extracted.temp_dir is not None:
                        extracted.temp_dir.cleanup()
                    extracted = _ExtractedCovariates(
                        table=None, path=entry / _COVARIATES_FILE, reference=reference
                    )
    return _RawExtraction(
        rows=rows,
        outcomes=outcomes,
        labelled=labelled,
        extracted=extracted,
        reference=reference,
        pre_filtered=pre_filtered,
        n_raw_rows=n_raw_rows,
    )


def _selected(
    labelled: Labelled,
    extracted: _ExtractedCovariates,
    reference: pa.Table,
    *,
    pre_filtered: bool = False,
    n_raw_rows: int | None = None,
) -> tuple[CovariateData, Attrition]:
    """Return the covariates of the population's rows, renumbered, and the attrition."""
    import pyarrow as pa
    import pyarrow.compute as pc

    population = labelled.population
    native = native_module()
    identity_rows = (
        n_raw_rows is not None
        and population.num_rows == n_raw_rows
        and bool(np.array_equal(labelled.cohort_row_ids, np.arange(n_raw_rows, dtype=np.int64)))
    )
    try:
        if extracted.path is None:
            assert extracted.table is not None
            if pre_filtered:
                remapped = extracted.table
                steps = tuple(AttritionStep(**dataclasses.asdict(s)) for s in labelled.steps)
                pa.default_memory_pool().release_unused()
                return (
                    CovariateData._create(
                        reference,
                        n_rows=population.num_rows,
                        table=remapped,
                        all_cols_in_reference=True,
                    ),
                    Attrition._create(steps),
                )
            remapped = _remap_covariates(extracted.table, labelled.cohort_row_ids)
            cov_col = remapped.column("covariate_id")
            if remapped.num_rows > 0 and cov_col.null_count == 0 and native is not None:
                chunks = [
                    np.asarray(chunk.to_numpy(zero_copy_only=False), dtype=np.int64)
                    for chunk in cov_col.chunks
                    if len(chunk) > 0
                ]
                present_ids: Any = pa.array(native.unique_int64_chunks(chunks), type=pa.int64())
            else:
                present_ids = pc.unique(cov_col)
            present = pc.is_in(reference.column("covariate_id"), value_set=present_ids)
            reference = reference.filter(present)
            steps = tuple(AttritionStep(**dataclasses.asdict(s)) for s in labelled.steps)
            pa.default_memory_pool().release_unused()
            return (
                CovariateData._create(
                    reference,
                    n_rows=population.num_rows,
                    table=remapped,
                    all_cols_in_reference=True,
                ),
                Attrition._create(steps),
            )

        out_dir = tempfile.mkdtemp(prefix="prognos_cov_")
        out_path = Path(out_dir) / "covariates.parquet"
        try:
            if extracted.temp_dir is not None:
                try:
                    os.replace(extracted.path, out_path)
                except OSError:
                    shutil.move(os.fspath(extracted.path), out_path)
            else:
                try:
                    os.link(extracted.path, out_path)
                except OSError:
                    shutil.copy2(extracted.path, out_path)
            if pre_filtered or identity_rows:
                steps = tuple(AttritionStep(**dataclasses.asdict(s)) for s in labelled.steps)
                pa.default_memory_pool().release_unused()
                cov_data = CovariateData._create(
                    reference,
                    n_rows=population.num_rows,
                    path=out_path,
                    all_cols_in_reference=True,
                    _owned_dir=out_dir,
                )
                return cov_data, Attrition._create(steps)

            # Zero-rewrite row mapping: keep the hardlinked/moved Parquet intact and scan
            # read-only over `labelled.cohort_row_ids` to prune covariates with zero occurrences.
            import pyarrow.parquet as pq

            present_chunks: list[NDArray[np.int64]] = []
            keep_ids = np.sort(np.asarray(labelled.cohort_row_ids, dtype=np.int64))
            if keep_ids.size > 0:
                with pq.ParquetFile(out_path) as pf:
                    for batch in pf.iter_batches(
                        batch_size=2_000_000, columns=["row_id", "covariate_id"]
                    ):
                        if batch.num_rows == 0:
                            continue
                        r_arr = np.asarray(
                            batch.column(0).to_numpy(zero_copy_only=False), dtype=np.int64
                        )
                        pos = np.searchsorted(keep_ids, r_arr)
                        in_bounds = pos < keep_ids.size
                        matched = np.zeros(r_arr.size, dtype=np.bool_)
                        matched[in_bounds] = keep_ids[pos[in_bounds]] == r_arr[in_bounds]
                        if not bool(np.any(matched)):
                            continue
                        c_arr = np.asarray(
                            batch.column(1).to_numpy(zero_copy_only=False), dtype=np.int64
                        )[matched]
                        if native is not None:
                            present_chunks.append(native.unique_int64_chunks([c_arr]))
                        else:
                            present_chunks.append(np.unique(c_arr))

            if not present_chunks:
                present_ids = pa.array([], type=pa.int64())
            elif native is not None:
                present_ids = pa.array(native.unique_int64_chunks(present_chunks), type=pa.int64())
            else:
                present_ids = pa.array(np.unique(np.concatenate(present_chunks)), type=pa.int64())
            present = pc.is_in(reference.column("covariate_id"), value_set=present_ids)
            reference = reference.filter(present)
            steps = tuple(AttritionStep(**dataclasses.asdict(s)) for s in labelled.steps)
            pa.default_memory_pool().release_unused()
            cov_data = CovariateData._create(
                reference,
                n_rows=population.num_rows,
                path=out_path,
                all_cols_in_reference=False,
                _owned_dir=out_dir,
                _row_id_map=labelled.cohort_row_ids,
            )
            return cov_data, Attrition._create(steps)
        except BaseException:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise
    finally:
        if extracted.temp_dir is not None:
            extracted.temp_dir.cleanup()


def _safe_complement_count(part: int, total: int, *, minimum: int = 5) -> str:
    """Format ``part`` safely for display, hiding small counts and small complements."""
    if 0 < total < minimum or 0 < part < minimum or 0 < (total - part) < minimum:
        return f"<{minimum}" if 0 < part < minimum else "suppressed"
    return f"{part:,}"


@dataclass(frozen=True, slots=True, kw_only=True)
class PopulationSummary:
    """Lightweight feasibility and attrition summary from `count_population`.

    Computed without extracting any covariates. Local attributes carry exact counts;
    ``__repr__`` omits counts, ``__str__`` / ``_repr_html_`` apply minimum-cell-count
    suppression with complement protection, and `export_population_summaries` applies
    small-cell suppression before writing shareable files.
    """

    problem: Problem
    source: DataSource
    attrition: Attrition
    n: int
    n_outcomes: int
    n_persons: int
    n_outcome_persons: int
    n_incomplete_follow_up: int
    max_days_at_risk: int | None
    error: str | None = None

    def __repr__(self) -> str:
        prob = (
            self.problem.name
            or f"target={self.problem.target.id}->outcome={self.problem.outcome.id}"
        )
        return (
            f"PopulationSummary(problem={prob!r}, source={self.source.name!r}, "
            f"ok={self.error is None})"
        )

    def to_arrow(self) -> pa.Table:
        """Return this summary as a single-row Arrow table."""
        import pyarrow as pa

        return pa.table(
            {
                "problem_name": pa.array([self.problem.name], type=pa.string()),
                "target_id": pa.array([_effective_cohort_id(self.problem.target)], type=pa.int64()),
                "outcome_id": pa.array(
                    [_effective_cohort_id(self.problem.outcome)], type=pa.int64()
                ),
                "source": pa.array([self.source.name], type=pa.string()),
                "n": pa.array([self.n], type=pa.int64()),
                "n_outcomes": pa.array([self.n_outcomes], type=pa.int64()),
                "n_persons": pa.array([self.n_persons], type=pa.int64()),
                "n_outcome_persons": pa.array([self.n_outcome_persons], type=pa.int64()),
                "n_incomplete_follow_up": pa.array([self.n_incomplete_follow_up], type=pa.int64()),
                "max_days_at_risk": pa.array([self.max_days_at_risk], type=pa.int64()),
                "error": pa.array([self.error], type=pa.string()),
            }
        )

    def __arrow_c_stream__(self, requested_schema: object = None) -> object:
        return self.to_arrow().__arrow_c_stream__(cast("Any", requested_schema))

    def _display_items(self) -> list[tuple[str, str]]:
        from prognos._export import safe_count

        prob = (
            self.problem.name
            or f"target {self.problem.target.id} -> outcome {self.problem.outcome.id}"
        )
        items: list[tuple[str, str]] = [
            ("Problem", prob),
            ("Source", self.source.name),
        ]
        if self.error is not None:
            items.append(("Error", self.error))
            return items
        items.extend(
            [
                ("Entries", safe_count(self.n)),
                ("Persons", safe_count(self.n_persons)),
                ("Outcomes", _safe_complement_count(self.n_outcomes, self.n)),
                (
                    "Outcome persons",
                    _safe_complement_count(self.n_outcome_persons, self.n_persons),
                ),
                (
                    "Incomplete follow-up",
                    _safe_complement_count(self.n_incomplete_follow_up, self.n),
                ),
                (
                    "Max days at risk",
                    "—" if self.max_days_at_risk is None else f"{self.max_days_at_risk:,}",
                ),
            ]
        )
        return items

    def __str__(self) -> str:
        from prognos._export import suppress_attrition

        lines = [f"{k}: {v}" for k, v in self._display_items()]
        if self.error is None and self.attrition.steps:
            suppressed = suppress_attrition(self.attrition.to_arrow(), min_cell_count=5)
            lines.append("Attrition (counts <5 suppressed):")
            for row in suppressed.to_pylist():
                ent = "—" if row["entries"] is None else f"{row['entries']:,}"
                out = "—" if row["outcomes"] is None else f"{row['outcomes']:,}"
                lines.append(f"  {row['step']}: entries={ent}, outcomes={out}")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        rows = "".join(
            f"<tr><th style='text-align:left'>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>"
            for k, v in self._display_items()
        )
        return f"<table>{rows}</table>"


def _join_outcomes_in_memory(rows_tbl: pa.Table, outcome_dates: pa.Table) -> pa.Table:
    """Compute exact ``(row_id, days_to_outcome)`` table matching ``outcomes_sql``."""
    import pyarrow as pa

    empty = pa.table(
        {
            "row_id": pa.array([], type=pa.int64()),
            "days_to_outcome": pa.array([], type=pa.int64()),
        }
    )
    if rows_tbl.num_rows == 0 or outcome_dates.num_rows == 0:
        return empty

    row_ids = np.asarray(rows_tbl.column("row_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    row_pids = np.asarray(
        rows_tbl.column("person_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    idx_days = np.asarray(
        rows_tbl.column("index_date")
        .cast(pa.date32())
        .cast(pa.int32())
        .to_numpy(zero_copy_only=False),
        dtype=np.int64,
    )

    out_pids = np.asarray(
        outcome_dates.column("person_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    out_days = np.asarray(
        outcome_dates.column("outcome_date")
        .cast(pa.date32())
        .cast(pa.int32())
        .to_numpy(zero_copy_only=False),
        dtype=np.int64,
    )
    order = np.argsort(out_pids, kind="mergesort")
    out_pids = out_pids[order]
    out_days = out_days[order]

    lo = np.searchsorted(out_pids, row_pids, side="left")
    hi = np.searchsorted(out_pids, row_pids, side="right")
    counts = hi - lo
    total = int(counts.sum())
    if total == 0:
        return empty

    rep_rows = np.repeat(row_ids, counts)
    rep_idx = np.repeat(idx_days, counts)
    # Build matching indices into out_days without Python loops
    nonzero = counts > 0
    lo_nz = lo[nonzero]
    cnt_nz = counts[nonzero]
    starts = np.cumsum(cnt_nz) - cnt_nz
    offsets = np.arange(total, dtype=np.int64) - np.repeat(starts, cnt_nz)
    out_idx = np.repeat(lo_nz, cnt_nz) + offsets
    days = out_days[out_idx] - rep_idx

    # Match ORDER BY c.row_id, days_to_outcome
    sort_ord = np.lexsort((days, rep_rows))
    return pa.table(
        {
            "row_id": pa.array(rep_rows[sort_ord], type=pa.int64()),
            "days_to_outcome": pa.array(days[sort_ord], type=pa.int64()),
        }
    )


def _sample_rows_in_memory(
    rows_tbl: pa.Table,
    max_persons: int,
    seed: int,
    *,
    problem: Problem | None = None,
) -> pa.Table:
    """Filter ``rows_tbl`` to ``sample_persons`` and renumber ``row_id`` to ``0..k-1``."""
    import pyarrow as pa

    from prognos._db.population import _date_days_column, _study_period_mask

    if rows_tbl.num_rows == 0:
        return rows_tbl
    pids = np.asarray(rows_tbl.column("person_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    eligible_pids = pids
    if problem is not None and (problem.start_date is not None or problem.end_date is not None):
        index_days, index_valid = _date_days_column(rows_tbl, "index_date")
        in_period = _study_period_mask(index_days, index_valid, problem)
        eligible_pids = pids[in_period]
    if eligible_pids.size == 0:
        return rows_tbl.slice(0, 0)
    chosen = sample_persons(eligible_pids, max_persons, seed)
    if chosen.size == np.unique(pids).size:
        return rows_tbl
    mask = np.isin(pids, chosen)
    filtered = rows_tbl.filter(pa.array(mask, type=pa.bool_()))
    col_idx = filtered.schema.get_field_index("row_id")
    return filtered.set_column(
        col_idx,
        "row_id",
        pa.array(np.arange(filtered.num_rows, dtype=np.int64), type=pa.int64()),
    )


@overload
def count_population(
    problems: Problem,
    cdm: CdmDatabase,
    *,
    cohorts: Mapping[int, Cohort] | None = ...,
    max_persons: int | None = ...,
    seed: int = ...,
    cache: str | os.PathLike[str] | None = ...,
) -> PopulationSummary: ...
@overload
def count_population(
    problems: Sequence[Problem],
    cdm: CdmDatabase,
    *,
    cohorts: Mapping[int, Cohort] | None = ...,
    max_persons: int | None = ...,
    seed: int = ...,
    cache: str | os.PathLike[str] | None = ...,
    on_error: Literal["raise", "record"] = ...,
) -> list[PopulationSummary]: ...
def count_population(
    problems: Problem | Sequence[Problem],
    cdm: CdmDatabase,
    *,
    cohorts: Mapping[int, Cohort] | None = None,
    max_persons: int | None = None,
    seed: int = 0,
    cache: str | os.PathLike[str] | None = None,
    on_error: Literal["raise", "record"] = "raise",
) -> PopulationSummary | list[PopulationSummary]:
    """Count labelled population sizes and outcomes without extracting any covariates.

    Runs only the population query and labelling/attrition rules (zero covariate queries),
    fetching each distinct target and outcome cohort once across a batch of problems.
    Never raises `DataError` when a problem has zero outcomes, making it suitable for
    pre-screening candidate tasks before covariate extraction.

    Args:
        problems: One `Problem` or a sequence of `Problem` objects.
        cdm: Open `CdmDatabase`. Works on read-only databases when cohorts are already
            materialized in the cohort table.
        cohorts: Optional local cohort mapping keyed by cohort id in ``problems``.
        max_persons: Optional target person cap matching `extract(..., max_persons=...)`.
        seed: Random seed for ``max_persons`` sampling.
        cache: Optional cache directory (validated if provided).
        on_error: In batch mode, ``"raise"`` (default) stops on the first database or
            cohort error, whereas ``"record"`` captures errors in ``PopulationSummary.error``.

    Returns:
        A `PopulationSummary` for a single `Problem`, or a ``list[PopulationSummary]``
        preserving input order for a sequence of problems.
    """
    cdm._require_open()
    expect(cdm, CdmDatabase, function="count_population", argument="cdm")
    expect_count(seed, function="count_population", argument="seed", minimum=0)
    if max_persons is not None:
        expect_count(max_persons, function="count_population", argument="max_persons", minimum=1)
    if on_error not in ("raise", "record"):
        raise SpecError(
            message(
                f"Unknown on_error value: {on_error!r}.",
                "count_population supports 'raise' or 'record'.",
                "Pass on_error='raise' or on_error='record'.",
                on_error,
            )
        )
    if cache is not None and Path(cache).exists() and not Path(cache).is_dir():
        raise SpecError(
            message(
                "cache must be a folder.",
                "Pass a directory path or None.",
                "Remove the file or pass another directory.",
                str(cache),
            )
        )

    single = isinstance(problems, Problem)
    if single:
        problem_list: list[Problem] = [problems]
    else:
        if isinstance(problems, (str, bytes)) or not isinstance(problems, Sequence):
            raise SpecError(
                message(
                    "problems must be a Problem or a sequence of Problem instances.",
                    "count_population screens one problem or a batch of problems.",
                    "Pass a Problem or a list of Problem objects.",
                    type(problems).__name__,
                )
            )
        problem_list = list(problems)
        for p in problem_list:
            expect(p, Problem, function="count_population", argument="problems")
    if not problem_list:
        return []

    known = [c for p in problem_list for c in (p.target, p.outcome)]
    mapping = checked_cohort_mapping(
        cohorts, known=known, covariate_groups=[], what="count_population"
    )
    at_site = _site_cohorts(mapping)
    d = cdm._adapter.dialect
    existing_table = d.qualify(cdm.cohort_schema, cdm.cohort_table)
    source = cdm.source

    # Generate any definition-backed cohorts once upfront
    defs: list[tuple[int, str]] = []
    seen_defs: set[int] = set()
    resolved_pairs: list[tuple[_ResolvedCohort, _ResolvedCohort]] = []
    for p in problem_list:
        rt = _resolve_cohort(p.target, at_site(p.target), "target")
        ro = _resolve_cohort(p.outcome, at_site(p.outcome), "outcome")
        resolved_pairs.append((rt, ro))
        for res in (rt, ro):
            if res.from_definition and res.definition is not None and res.read_id not in seen_defs:
                seen_defs.add(res.read_id)
                defs.append((res.read_id, res.definition))
    generated_table: str | None = None
    if defs:
        validate_definition_cohorts(cdm, defs)
        generated_table = ensure_generated_cohorts(cdm, defs)

    target_cache: dict[tuple[bool, int], pa.Table | Exception] = {}
    outcome_cache: dict[tuple[bool, int], pa.Table | Exception] = {}
    sampled_desc = (
        None
        if max_persons is None
        else (
            f"Entries of a random sample of at most {max_persons} persons from the target "
            f"cohort (seed {seed})"
        )
    )

    def _get_target_rows(rt: _ResolvedCohort) -> pa.Table:
        tkey = (rt.from_definition, rt.read_id)
        cached = target_cache.get(tkey)
        if cached is not None:
            if isinstance(cached, Exception):
                raise cached
            return cached
        try:
            tbl_ref = _cohort_table_ref(rt, existing_table, generated_table)
            rows_tbl = cdm._adapter.fetch_arrow(
                cohort_rows_sql(d, cdm.cdm_schema, tbl_ref, rt.read_id)
            )
            target_cache[tkey] = rows_tbl
            return rows_tbl
        except Exception as err:
            target_cache[tkey] = err
            raise

    def _get_outcome_dates(ro: _ResolvedCohort) -> pa.Table:
        okey = (ro.from_definition, ro.read_id)
        cached = outcome_cache.get(okey)
        if cached is not None:
            if isinstance(cached, Exception):
                raise cached
            return cached
        try:
            tbl_ref = _cohort_table_ref(ro, existing_table, generated_table)
            sql = (
                f"SELECT {d.cast('subject_id', 'bigint')} AS person_id,\n"
                f"  {d.cast('cohort_start_date', 'date')} AS outcome_date\n"
                f"FROM {tbl_ref}\n"
                f"WHERE cohort_definition_id = {int(ro.read_id)}"
            )
            out_tbl = cdm._adapter.fetch_arrow(sql)
            outcome_cache[okey] = out_tbl
            return out_tbl
        except Exception as err:
            outcome_cache[okey] = err
            raise

    results: list[PopulationSummary] = []
    for p, (rt, ro) in zip(problem_list, resolved_pairs, strict=True):
        try:
            rows_tbl = _get_target_rows(rt)
            if max_persons is not None and rows_tbl.num_rows > 0:
                rows_tbl = _sample_rows_in_memory(rows_tbl, max_persons, seed, problem=p)
            if rows_tbl.num_rows == 0:
                empty_step = AttritionStep(
                    step="target_cohort",
                    description=sampled_desc or "Entries in the target cohort",
                    entries=0,
                    persons=0,
                    outcomes=0,
                    removed_entries=0,
                    removed_persons=0,
                )
                results.append(
                    PopulationSummary(
                        problem=p,
                        source=source,
                        attrition=Attrition._create((empty_step,)),
                        n=0,
                        n_outcomes=0,
                        n_persons=0,
                        n_outcome_persons=0,
                        n_incomplete_follow_up=0,
                        max_days_at_risk=None,
                    )
                )
                continue
            out_dates = _get_outcome_dates(ro)
            outcomes_tbl = _join_outcomes_in_memory(rows_tbl, out_dates)
            labelled = label(rows_tbl, outcomes_tbl, p, target_description=sampled_desc)
            pop = labelled.population
            n_rows = int(pop.num_rows)
            if n_rows > 0:
                y = np.asarray(pop.column("outcome").to_numpy(zero_copy_only=False), dtype=np.bool_)
                pids = np.asarray(
                    pop.column("person_id").to_numpy(zero_copy_only=False), dtype=np.int64
                )
                fup = np.asarray(
                    pop.column("follow_up_complete").to_numpy(zero_copy_only=False), dtype=np.bool_
                )
                days = np.asarray(
                    pop.column("days_at_risk").to_numpy(zero_copy_only=False), dtype=np.int64
                )
                n_out = int(y.sum())
                n_pers = int(np.unique(pids).size)
                n_out_pers = int(np.unique(pids[y]).size)
                n_inc = int((~fup).sum())
                max_dar: int | None = int(np.max(days))
            else:
                n_out = n_pers = n_out_pers = n_inc = 0
                max_dar = None
            steps = tuple(AttritionStep(**dataclasses.asdict(s)) for s in labelled.steps)
            results.append(
                PopulationSummary(
                    problem=p,
                    source=source,
                    attrition=Attrition._create(steps),
                    n=n_rows,
                    n_outcomes=n_out,
                    n_persons=n_pers,
                    n_outcome_persons=n_out_pers,
                    n_incomplete_follow_up=n_inc,
                    max_days_at_risk=max_dar,
                )
            )
        except Exception as err:
            if single or on_error == "raise":
                raise
            results.append(
                PopulationSummary(
                    problem=p,
                    source=source,
                    attrition=Attrition._create(()),
                    n=0,
                    n_outcomes=0,
                    n_persons=0,
                    n_outcome_persons=0,
                    n_incomplete_follow_up=0,
                    max_days_at_risk=None,
                    error=f"{type(err).__name__}: {err}",
                )
            )

    return results[0] if single else results
