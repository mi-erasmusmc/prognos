"""Parquet input and output for local artifacts."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import pyarrow as pa

__all__ = ["read_parquet", "write_parquet"]


def write_parquet(
    table: pa.Table,
    path: str | os.PathLike[str],
    *,
    compression: Literal["gzip", "brotli", "lz4", "zstd", "snappy", "none"] = "zstd",
    compression_level: int | None = None,
) -> Path:
    """Write a table to a Parquet file atomically (temporary name, then rename)."""
    import pyarrow.parquet as pq

    target = Path(path)
    partial = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.partial")
    try:
        pq.write_table(
            table,
            partial,
            compression=compression,
            compression_level=compression_level,
        )
        os.replace(partial, target)
    except BaseException:
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def read_parquet(path: str | os.PathLike[str], schema: pa.Schema | None = None) -> pa.Table:
    """Read a Parquet file, cast to ``schema`` when one is given."""
    import pyarrow.parquet as pq

    table = pq.read_table(Path(path))
    if schema is not None:
        if table.column_names != schema.names:
            table = table.select(schema.names)
        if table.schema != schema:
            table = table.cast(schema)
    return table
