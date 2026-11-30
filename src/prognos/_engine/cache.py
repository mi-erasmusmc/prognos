"""The content cache: extractions stored under a hash of what produced them.

Layout: ``<cache>/<data source id>/<hash>/`` holding the cohort-row table and the
covariates of one (target, covariates, sampling) combination, plus ``key.json`` with the
inputs to the hash. A directory is written to a temporary name and renamed when it is
complete, so a reader never sees half an entry. Any directory may be deleted at any time.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from prognos import _codec

__all__ = ["cache_entry", "spec_hash", "store_entry", "user_cache_dir"]


def user_cache_dir() -> Path:
    """Return prognos' directory in the user cache directory of this platform.

    ``XDG_CACHE_HOME`` (or ``~/.cache``) on Linux, ``~/Library/Caches`` on macOS and
    ``%LOCALAPPDATA%`` on Windows.
    """
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "prognos"


def _plain(value: Any) -> Any:  # noqa: ANN401
    """Turn a specification into JSON-compatible values, keeping the type names."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {"type": type(value).__qualname__, "hash": _codec.spec_hash(value)}
    if isinstance(value, enum.Enum):
        return _plain(value.value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return repr(value)


def spec_hash(obj: object) -> str:
    """Return the SHA-256 of the canonical JSON of a cache key.

    A key is a specification or a mapping that holds specifications and plain values.
    Specifications are hashed by `prognos._codec.spec_hash`, so a name or a
    description does not change the key.
    """
    text = json.dumps(_plain(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode()).hexdigest()


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "source"


def cache_entry(root: Path, source_id: str, key: object) -> tuple[Path, dict[str, Any]]:
    """Return the directory of the cache entry for ``key`` and the key as JSON values.

    The directory exists only if the entry is complete.
    """
    plain = _plain(key)
    return root / _safe(source_id) / spec_hash(key), plain


def store_entry(directory: Path, key: dict[str, Any], write: Callable[[Path], None]) -> Path:
    """Write a cache entry: ``write`` fills a temporary directory, which is then renamed.

    If another process finished the same entry first, its entry is kept.
    """
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".partial-", dir=directory.parent))
    try:
        write(staging)
        (staging / "key.json").write_text(
            json.dumps(key, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        try:
            staging.rename(directory)
        except OSError:
            if not directory.is_dir():
                raise
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return directory
