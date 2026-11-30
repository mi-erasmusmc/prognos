"""Lock-free append-only Parquet shard store queried via DuckDB (Layer 2).

Each process or HPC shard writes exclusively into its own directory under
``<root>/ledger/shards/<shard_id>/part_NNNNNN.<table>.parquet`` using atomic
``.partial`` -> ``os.replace()`` commits. Readers merge all shards via DuckDB
``read_parquet(..., union_by_name=true)`` with deterministic last-write-wins
deduplication on ``updated_at``, eliminating multi-writer file locks on NFS,
Lustre, GPFS, and SMB filesystems.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from prognos._engine.parquet import read_parquet, write_parquet
from prognos._errors import DataError, SpecError, message

if TYPE_CHECKING:
    import duckdb

__all__ = [
    "LEDGER_TABLES",
    "ParquetShardStore",
    "canonical_table_schema",
    "empty_table",
    "valid_shard_id",
]

_SHARD_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

LEDGER_TABLES: tuple[str, ...] = (
    "runs",
    "evaluations",
    "metrics",
    "subgroups",
    "horizon_counts",
    "subgroup_horizon_counts",
    "attrition",
    "diagnostics",
    "failures",
)


def valid_shard_id(shard_id: str) -> str:
    """Validate a filesystem-safe shard identifier."""
    if not isinstance(shard_id, str) or not shard_id or not _SHARD_ID_RE.fullmatch(shard_id):
        raise SpecError(
            message(
                f"Invalid shard_id {shard_id!r}.",
                "Shard identifiers name subdirectories under ledger/shards/.",
                "Use only letters, digits, '.', '_' and '-' (for example 'shard_0001_of_0008').",
                shard_id,
            )
        )
    if shard_id in {".", ".."}:
        raise SpecError(
            message(
                f"Invalid shard_id {shard_id!r}.",
                "Shard identifiers cannot be '.' or '..'.",
                "Pass a descriptive name such as 'default' or 'shard_0001_of_0008'.",
                shard_id,
            )
        )
    return shard_id


def canonical_table_schema(name: str) -> pa.Schema:
    """Return the fixed Arrow schema for one canonical ledger table."""
    schemas: dict[str, pa.Schema] = {
        "runs": pa.schema(
            [
                ("run_id", pa.string()),
                ("analysis_hash", pa.string()),
                ("model_hash", pa.string()),
                ("eval_hash", pa.string()),
                ("analysis_name", pa.string()),
                ("database", pa.string()),
                ("kind", pa.string()),
                ("problem_name", pa.string()),
                ("estimator", pa.string()),
                ("same_source_as_development", pa.bool_()),
                ("fingerprint", pa.string()),
                ("model_relpath", pa.string()),
                ("ref_hash", pa.string()),
                ("split_hash", pa.string()),
                ("metadata_json", pa.string()),
                ("study_position", pa.int64()),
                ("updated_at", pa.int64()),
            ]
        ),
        "evaluations": pa.schema(
            [
                ("run_id", pa.string()),
                ("label", pa.string()),
                ("outcome_type", pa.string()),
                ("n", pa.int64()),
                ("n_outcomes", pa.int64()),
                ("confidence_level", pa.float64()),
                ("bootstrap_samples", pa.int64()),
                ("ci_method", pa.string()),
                ("detail", pa.string()),
                ("updated_at", pa.int64()),
            ]
        ),
        "metrics": pa.schema(
            [
                ("run_id", pa.string()),
                ("label", pa.string()),
                ("metric", pa.string()),
                ("value", pa.float64()),
                ("lower", pa.float64()),
                ("upper", pa.float64()),
                ("horizon", pa.int64()),
                ("subgroup", pa.string()),
                ("reason", pa.string()),
                ("updated_at", pa.int64()),
            ]
        ),
        "subgroups": pa.schema(
            [
                ("run_id", pa.string()),
                ("label", pa.string()),
                ("subgroup", pa.string()),
                ("n", pa.int64()),
                ("n_outcomes", pa.int64()),
                ("updated_at", pa.int64()),
            ]
        ),
        "horizon_counts": pa.schema(
            [
                ("run_id", pa.string()),
                ("label", pa.string()),
                ("horizon", pa.int64()),
                ("n", pa.int64()),
                ("events_by_h", pa.int64()),
                ("censored_before_h", pa.int64()),
                ("updated_at", pa.int64()),
            ]
        ),
        "subgroup_horizon_counts": pa.schema(
            [
                ("run_id", pa.string()),
                ("label", pa.string()),
                ("subgroup", pa.string()),
                ("horizon", pa.int64()),
                ("n", pa.int64()),
                ("events_by_h", pa.int64()),
                ("censored_before_h", pa.int64()),
                ("updated_at", pa.int64()),
            ]
        ),
        "attrition": pa.schema(
            [
                ("run_id", pa.string()),
                ("step_index", pa.int64()),
                ("step", pa.string()),
                ("description", pa.string()),
                ("entries", pa.int64()),
                ("persons", pa.int64()),
                ("outcomes", pa.int64()),
                ("removed_entries", pa.int64()),
                ("removed_persons", pa.int64()),
                ("updated_at", pa.int64()),
            ]
        ),
        "diagnostics": pa.schema(
            [
                ("run_id", pa.string()),
                ("check_id", pa.string()),
                ("status", pa.string()),
                ("value", pa.float64()),
                ("message", pa.string()),
                ("updated_at", pa.int64()),
            ]
        ),
        "failures": pa.schema(
            [
                ("run_id", pa.string()),
                ("analysis", pa.string()),
                ("database", pa.string()),
                ("kind", pa.string()),
                ("stage", pa.string()),
                ("error", pa.string()),
                ("message", pa.string()),
                ("metadata_json", pa.string()),
                ("updated_at", pa.int64()),
            ]
        ),
    }
    if name not in schemas:
        raise ValueError(f"Unknown ledger table {name!r}")
    return schemas[name]


def empty_table(name: str) -> pa.Table:
    """Return an empty Arrow table with the canonical schema of ``name``."""
    schema = canonical_table_schema(name)
    return pa.Table.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema)


def _rows_to_table(name: str, rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    schema = canonical_table_schema(name)
    if not rows:
        return empty_table(name)
    cols: dict[str, list[Any]] = {field.name: [] for field in schema}
    for row in rows:
        for field in schema:
            cols[field.name].append(row.get(field.name))
    arrays = [pa.array(cols[field.name], type=field.type) for field in schema]
    return pa.Table.from_arrays(arrays, schema=schema)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.partial-{os.getpid()}-{time.time_ns()}"
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _sql_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


class ParquetShardStore:
    """Append-only lock-free Parquet shard storage with DuckDB reader queries."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        shard_id: str = "default",
        flush_every: int = 25,
    ) -> None:
        self._root = Path(root)
        self._shard_id = valid_shard_id(shard_id)
        if isinstance(flush_every, bool) or not isinstance(flush_every, int) or flush_every < 1:
            raise SpecError(
                message(
                    "flush_every must be a positive integer.",
                    "It controls how many records are buffered before writing a Parquet segment.",
                    "Pass an integer of 1 or more (for example 25).",
                    flush_every,
                )
            )
        self._flush_every = flush_every
        self._buffers: dict[str, list[dict[str, Any]]] = {t: [] for t in LEDGER_TABLES}
        self._pending_records = 0
        self._last_ts = 0
        self._next_part = self._discover_next_part()

    @property
    def root(self) -> Path:
        """Root directory of the ledger."""
        return self._root

    @property
    def shard_id(self) -> str:
        """Identifier of the shard this instance appends to."""
        return self._shard_id

    @property
    def shards_root(self) -> Path:
        """Directory holding all shard folders."""
        return self._root / "ledger" / "shards"

    @property
    def shard_dir(self) -> Path:
        """Directory for this writer's shard."""
        return self.shards_root / self._shard_id

    @property
    def references_dir(self) -> Path:
        """Directory for deduplicated covariate references."""
        return self._root / "references"

    @property
    def partitions_dir(self) -> Path:
        """Directory for deduplicated task partitions."""
        return self._root / "partitions"

    @property
    def models_dir(self) -> Path:
        """Directory for saved models."""
        return self._root / "models"

    def _discover_next_part(self) -> int:
        if not self.shard_dir.is_dir():
            return 1
        highest = 0
        for entry in self.shard_dir.iterdir():
            match = re.match(r"^part_(\d+)\.", entry.name)
            if match:
                highest = max(highest, int(match.group(1)))
        return highest + 1

    def next_timestamp_ns(self) -> int:
        """Return a strictly increasing integer timestamp in nanoseconds."""
        now = time.time_ns()
        if now <= self._last_ts:
            now = self._last_ts + 1
        self._last_ts = now
        return now

    def read_meta(self) -> dict[str, Any]:
        """Read ``study_meta.json`` if present, else an empty dict."""
        meta_path = self._root / "study_meta.json"
        if not meta_path.is_file():
            return {}
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise DataError(
                message(
                    "The ledger metadata file study_meta.json cannot be read.",
                    str(error),
                    "Check that the ledger directory is intact.",
                    str(meta_path),
                )
            ) from error
        if not isinstance(loaded, dict):
            raise DataError(
                message(
                    "The ledger metadata file study_meta.json is malformed.",
                    "Expected a JSON object.",
                    "Remove or regenerate the ledger directory.",
                    str(meta_path),
                )
            )
        return loaded

    def write_meta(self, updates: Mapping[str, Any]) -> dict[str, Any]:
        """Merge ``updates`` into ``study_meta.json`` atomically."""
        current = self.read_meta()
        merged = {**current, **updates}
        merged.setdefault("schema", "prognos.ledger/1.0")
        _atomic_write_json(self._root / "study_meta.json", merged)
        return merged

    def save_reference(self, reference: pa.Table) -> tuple[str, str]:
        """Deduplicate a covariate reference table under ``references/<hash>.parquet``.

        Returns ``(ref_hash, relative_posix_path_from_root)``.
        """
        sink = pa.BufferOutputStream()
        writer = pa.ipc.new_stream(sink, reference.schema)
        writer.write_table(reference)
        writer.close()
        digest = hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()[:24]
        target = self.references_dir / f"{digest}.parquet"
        if not target.is_file():
            self.references_dir.mkdir(parents=True, exist_ok=True)
            write_parquet(reference, target)
        return digest, f"references/{digest}.parquet"

    def save_partition_table(self, split_hash: str, table: pa.Table) -> str:
        """Persist a partition table once under ``partitions/<split_hash>.parquet``."""
        target = self.partitions_dir / f"{split_hash}.parquet"
        if not target.is_file():
            self.partitions_dir.mkdir(parents=True, exist_ok=True)
            write_parquet(table, target)
        return f"partitions/{split_hash}.parquet"

    def load_partition_table(self, split_hash: str) -> pa.Table:
        """Read a persisted partition table from ``partitions/<split_hash>.parquet``."""
        target = self.partitions_dir / f"{split_hash}.parquet"
        if not target.is_file():
            raise DataError(
                message(
                    f"No saved partition found for split_hash {split_hash!r}.",
                    "The partition Parquet file is missing from the ledger.",
                    "Save the partition via StudyLedger.save_partition() before loading it.",
                    str(target),
                )
            )
        return read_parquet(target)

    def append_rows(
        self,
        table_rows: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        increment_records: int = 1,
    ) -> None:
        """Buffer rows for one or more canonical tables; auto-flush at ``flush_every``."""
        for table_name, rows in table_rows.items():
            if table_name not in self._buffers:
                raise ValueError(f"Unknown ledger table {table_name!r}")
            if rows:
                self._buffers[table_name].extend(dict(r) for r in rows)
        self._pending_records += increment_records
        if self._pending_records >= self._flush_every:
            self.flush()

    def has_buffered(self) -> bool:
        """Return whether any uncommitted rows are buffered in memory."""
        return any(self._buffers.values())

    def flush(self) -> None:
        """Atomically write buffered rows as new Parquet segment files in this shard."""
        if not self.has_buffered():
            self._pending_records = 0
            return
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        part_num = self._next_part
        self._next_part += 1
        # Write child tables before runs/evaluations so a crash mid-flush never leaves
        # a run referencing missing child rows.
        write_order = (
            "attrition",
            "diagnostics",
            "metrics",
            "subgroups",
            "horizon_counts",
            "subgroup_horizon_counts",
            "evaluations",
            "failures",
            "runs",
        )
        for table_name in write_order:
            rows = self._buffers[table_name]
            if not rows:
                continue
            table = _rows_to_table(table_name, rows)
            dest = self.shard_dir / f"part_{part_num:06d}.{table_name}.parquet"
            write_parquet(table, dest)
            rows.clear()
        self._pending_records = 0

    def _shard_files(self, table_name: str) -> list[Path]:
        if not self.shards_root.is_dir():
            return []
        files = sorted(self.shards_root.glob(f"*/part_*.{table_name}.parquet"))
        return [f for f in files if f.is_file()]

    def _connect_duckdb(self) -> duckdb.DuckDBPyConnection:
        import duckdb

        return duckdb.connect(":memory:")

    def _read_raw(self, conn: duckdb.DuckDBPyConnection, table_name: str) -> str:
        """Register a DuckDB view for ``table_name`` over all shards; return view name."""
        files = self._shard_files(table_name)
        view = f"raw_{table_name}"
        if not files:
            conn.register(view, empty_table(table_name))
            return view
        file_list = ", ".join(_sql_quote(str(f)) for f in files)
        conn.execute(
            f"CREATE OR REPLACE VIEW {view} AS "
            f"SELECT * FROM read_parquet([{file_list}], union_by_name=true)"
        )
        return view

    def _query_table(self, conn: duckdb.DuckDBPyConnection, sql: str, fallback: str) -> pa.Table:
        result = conn.sql(sql).to_arrow_table()
        return empty_table(fallback) if result is None else result

    def latest_runs(self) -> pa.Table:
        """Return deduplicated latest runs across all shards ordered by study_position, run_id."""
        self.flush()
        if not self._shard_files("runs"):
            return empty_table("runs")
        with self._connect_duckdb() as conn:
            self._read_raw(conn, "runs")
            tbl = self._query_table(
                conn,
                """
                SELECT * FROM (
                    SELECT *,
                           ROW_NUMBER() OVER (PARTITION BY run_id ORDER BY updated_at DESC) AS _rn
                    FROM raw_runs
                )
                WHERE _rn = 1
                ORDER BY study_position ASC, run_id ASC
                """,
                "runs",
            )
            return tbl.drop_columns(["_rn"]) if "_rn" in tbl.column_names else tbl

    def latest_evaluations(self) -> pa.Table:
        """Return deduplicated latest evaluations per ``(run_id, label)``."""
        self.flush()
        if not self._shard_files("evaluations"):
            return empty_table("evaluations")
        with self._connect_duckdb() as conn:
            self._read_raw(conn, "evaluations")
            tbl = self._query_table(
                conn,
                """
                SELECT * FROM (
                    SELECT *,
                           ROW_NUMBER() OVER (
                               PARTITION BY run_id, label ORDER BY updated_at DESC
                           ) AS _rn
                    FROM raw_evaluations
                )
                WHERE _rn = 1
                ORDER BY run_id ASC, label ASC
                """,
                "evaluations",
            )
            return tbl.drop_columns(["_rn"]) if "_rn" in tbl.column_names else tbl

    def _latest_eval_child(self, table_name: str) -> pa.Table:
        """Return rows of an evaluation child table matching the latest evaluation snapshot."""
        self.flush()
        if not self._shard_files(table_name) or not self._shard_files("evaluations"):
            return empty_table(table_name)
        with self._connect_duckdb() as conn:
            self._read_raw(conn, "evaluations")
            self._read_raw(conn, table_name)
            return self._query_table(
                conn,
                f"""
                WITH latest_eval AS (
                    SELECT run_id, label, MAX(updated_at) AS max_ts
                    FROM raw_evaluations
                    GROUP BY run_id, label
                )
                SELECT c.*
                FROM raw_{table_name} AS c
                INNER JOIN latest_eval AS e
                  ON c.run_id = e.run_id
                 AND c.label = e.label
                 AND c.updated_at = e.max_ts
                """,
                table_name,
            )

    def latest_metrics(self, *, label: str | None = None, metric: str | None = None) -> pa.Table:
        """Return deduplicated latest metrics across all shards, with optional filters."""
        self.flush()
        if not self._shard_files("metrics") or not self._shard_files("evaluations"):
            return empty_table("metrics")
        where_parts: list[str] = []
        if label is not None:
            where_parts.append(f"c.label = {_sql_quote(label)}")
        if metric is not None:
            where_parts.append(f"c.metric = {_sql_quote(metric)}")
        where_sql = (" WHERE " + " AND ".join(where_parts)) if where_parts else ""
        with self._connect_duckdb() as conn:
            self._read_raw(conn, "evaluations")
            self._read_raw(conn, "metrics")
            return self._query_table(
                conn,
                f"""
                WITH latest_eval AS (
                    SELECT run_id, label, MAX(updated_at) AS max_ts
                    FROM raw_evaluations
                    GROUP BY run_id, label
                )
                SELECT c.*
                FROM raw_metrics AS c
                INNER JOIN latest_eval AS e
                  ON c.run_id = e.run_id
                 AND c.label = e.label
                 AND c.updated_at = e.max_ts
                {where_sql}
                ORDER BY c.run_id ASC, c.label ASC, c.metric ASC
                """,
                "metrics",
            )

    def latest_subgroups(self) -> pa.Table:
        """Return deduplicated latest subgroup count rows."""
        return self._latest_eval_child("subgroups")

    def latest_horizon_counts(self) -> pa.Table:
        """Return deduplicated latest survival horizon count rows."""
        return self._latest_eval_child("horizon_counts")

    def latest_subgroup_horizon_counts(self) -> pa.Table:
        """Return deduplicated latest subgroup survival horizon count rows."""
        return self._latest_eval_child("subgroup_horizon_counts")

    def _latest_run_child(self, table_name: str, order_by: str) -> pa.Table:
        self.flush()
        if not self._shard_files(table_name):
            return empty_table(table_name)
        with self._connect_duckdb() as conn:
            self._read_raw(conn, table_name)
            return self._query_table(
                conn,
                f"""
                WITH latest_ts AS (
                    SELECT run_id, MAX(updated_at) AS max_ts
                    FROM raw_{table_name}
                    GROUP BY run_id
                )
                SELECT c.*
                FROM raw_{table_name} AS c
                INNER JOIN latest_ts AS t
                  ON c.run_id = t.run_id AND c.updated_at = t.max_ts
                ORDER BY {order_by}
                """,
                table_name,
            )

    def latest_attrition(self) -> pa.Table:
        """Return deduplicated latest attrition rows per run."""
        return self._latest_run_child("attrition", "c.run_id ASC, c.step_index ASC")

    def latest_diagnostics(self) -> pa.Table:
        """Return deduplicated latest diagnostic check rows per run."""
        return self._latest_run_child("diagnostics", "c.run_id ASC, c.check_id ASC")

    def active_failures(self) -> pa.Table:
        """Return latest failures not superseded by a later successful run of the same run_id."""
        self.flush()
        if not self._shard_files("failures"):
            return empty_table("failures")
        with self._connect_duckdb() as conn:
            self._read_raw(conn, "failures")
            self._read_raw(conn, "runs")
            return self._query_table(
                conn,
                """
                WITH latest_fail AS (
                    SELECT *,
                           ROW_NUMBER() OVER (PARTITION BY run_id ORDER BY updated_at DESC) AS _rn
                    FROM raw_failures
                ),
                latest_run AS (
                    SELECT run_id, MAX(updated_at) AS run_ts
                    FROM raw_runs
                    GROUP BY run_id
                )
                SELECT f.run_id, f.analysis, f.database, f.kind, f.stage,
                       f.error, f.message, f.metadata_json, f.updated_at
                FROM latest_fail AS f
                LEFT JOIN latest_run AS r ON f.run_id = r.run_id
                WHERE f._rn = 1
                  AND (r.run_ts IS NULL OR f.updated_at > r.run_ts)
                ORDER BY f.run_id ASC
                """,
                "failures",
            )

    def known_run_fingerprints(self) -> dict[str, str | None]:
        """Return ``{run_id: fingerprint}`` for every completed run on disk and in buffer."""
        found: dict[str, tuple[int, str | None]] = {}
        if self._shard_files("runs"):
            with self._connect_duckdb() as conn:
                self._read_raw(conn, "runs")
                rows = conn.execute(
                    """
                    SELECT run_id, fingerprint, updated_at FROM (
                        SELECT run_id, fingerprint, updated_at,
                               ROW_NUMBER() OVER (
                                   PARTITION BY run_id ORDER BY updated_at DESC
                               ) AS _rn
                        FROM raw_runs
                    )
                    WHERE _rn = 1
                    """
                ).fetchall()
                for run_id, fp, ts in rows:
                    found[str(run_id)] = (int(ts), None if fp is None else str(fp))
        for row in self._buffers["runs"]:
            rid = str(row["run_id"])
            ts = int(row["updated_at"])
            fp = row.get("fingerprint")
            prev = found.get(rid)
            if prev is None or ts >= prev[0]:
                found[rid] = (ts, None if fp is None else str(fp))
        return {rid: fp for rid, (_, fp) in found.items()}

    def run_counts(self) -> tuple[int, int, int]:
        """Return ``(n_developments, n_validations, n_active_failures)`` without loading tables."""
        self.flush()
        n_dev = 0
        n_val = 0
        n_fail = 0
        has_runs = bool(self._shard_files("runs"))
        has_fails = bool(self._shard_files("failures"))
        if not has_runs and not has_fails:
            return 0, 0, 0
        with self._connect_duckdb() as conn:
            self._read_raw(conn, "runs")
            if has_runs:
                rows = conn.execute(
                    """
                    SELECT kind, COUNT(*) FROM (
                        SELECT run_id, kind,
                               ROW_NUMBER() OVER (PARTITION BY run_id ORDER BY updated_at DESC) AS r
                        FROM raw_runs
                    )
                    WHERE r = 1
                    GROUP BY kind
                    """
                ).fetchall()
                for kind, cnt in rows:
                    if kind == "validation":
                        n_val += int(cnt)
                    else:
                        n_dev += int(cnt)
            if has_fails:
                self._read_raw(conn, "failures")
                row = conn.execute(
                    """
                    WITH latest_fail AS (
                        SELECT run_id, updated_at,
                               ROW_NUMBER() OVER (PARTITION BY run_id ORDER BY updated_at DESC) AS r
                        FROM raw_failures
                    ),
                    latest_run AS (
                        SELECT run_id, MAX(updated_at) AS run_ts
                        FROM raw_runs
                        GROUP BY run_id
                    )
                    SELECT COUNT(*)
                    FROM latest_fail AS f
                    LEFT JOIN latest_run AS lr ON f.run_id = lr.run_id
                    WHERE f.r = 1 AND (lr.run_ts IS NULL OR f.updated_at > lr.run_ts)
                    """
                ).fetchone()
                n_fail = int(row[0]) if row else 0
        return n_dev, n_val, n_fail
