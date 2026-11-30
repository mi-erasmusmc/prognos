"""Provenance: what produced a result."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

__all__ = ["DataSource", "Provenance"]


@dataclass(frozen=True, slots=True, kw_only=True)
class DataSource:
    """What a database says about itself. Stored with every result.

    Attributes:
        name: The name given to `connect`, or the CDM source name.
        cdm_source_name: ``cdm_source.cdm_source_name``.
        cdm_version: ``cdm_source.cdm_version``.
        vocabulary_version: ``cdm_source.vocabulary_version``.
        source_release_date: ``cdm_source.source_release_date``.
        dialect: The SQL dialect.
    """

    name: str
    cdm_source_name: str | None
    cdm_version: str | None
    vocabulary_version: str | None
    source_release_date: date | None
    dialect: str


_DEFAULT_SOURCE_NAME = "database"
"""The name `connect` gives a database without a name or CDM source name."""


def same_source(developed_on: DataSource | None, here: DataSource | None) -> bool:
    """Return whether two databases are the same, by the rule of ``same_source_as_development``."""
    if developed_on is None or here is None:
        return False

    def cdm_name(source: DataSource) -> str | None:
        name = (source.cdm_source_name or "").strip().casefold()
        return name or None

    a, b = cdm_name(developed_on), cdm_name(here)
    if a is not None and b is not None:
        return a == b
    # The name connect gives a database opened without one is no evidence of anything.
    name = developed_on.name.strip().casefold()
    return name != _DEFAULT_SOURCE_NAME and name == here.name.strip().casefold()


@dataclass(frozen=True, slots=True, kw_only=True)
class Provenance:
    """Everything needed to say where a result came from. Carried by every artifact.

    Attributes:
        spec_hash: A hash of the specification that produced the artifact. Two artifacts
            with the same hash were produced from identical specifications.
        source: What the database said about itself.
        prognos_version: The version of prognos.
        package_versions: Versions of the packages that affect results (numpy, scipy,
            the model libraries, the database driver).
        python_version: The Python version.
        platform: Operating system and machine type.
        created: When the artifact was produced, in UTC.
        seed: The seed the run was started with.
    """

    spec_hash: str
    source: DataSource | None
    prognos_version: str
    package_versions: Mapping[str, str]
    python_version: str
    platform: str
    created: datetime
    seed: int

    def __post_init__(self) -> None:
        from types import MappingProxyType

        object.__setattr__(self, "package_versions", MappingProxyType(dict(self.package_versions)))

    def __hash__(self) -> int:
        return hash(
            (
                self.spec_hash,
                self.source,
                self.prognos_version,
                tuple(sorted(self.package_versions.items())),
                self.python_version,
                self.platform,
                self.created,
                self.seed,
            )
        )


_PACKAGES = ("numpy", "scipy", "pyarrow", "duckdb")


def _version(package: str) -> str | None:
    from importlib import metadata

    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def prognos_version() -> str:
    """Return the installed prognos version, or ``"unknown"`` when running uninstalled."""
    return _version("prognos") or "unknown"


def capture_provenance(
    *,
    spec_hash: str,
    source: DataSource | None,
    seed: int,
    packages: tuple[str, ...] = _PACKAGES,
) -> Provenance:
    """Return the provenance of an artifact produced now, in this environment."""
    import platform
    import sys
    from datetime import UTC

    versions = {name: v for name in packages if (v := _version(name)) is not None}
    return Provenance(
        spec_hash=spec_hash,
        source=source,
        prognos_version=prognos_version(),
        package_versions=versions,
        python_version=platform.python_version(),
        platform=f"{sys.platform}-{platform.machine()}",
        created=datetime.now(UTC),
        seed=seed,
    )


def source_to_dict(source: DataSource | None) -> dict[str, Any] | None:
    """Return a data source as JSON-compatible values."""
    if source is None:
        return None
    released = source.source_release_date
    return {
        "name": source.name,
        "cdm_source_name": source.cdm_source_name,
        "cdm_version": source.cdm_version,
        "vocabulary_version": source.vocabulary_version,
        "source_release_date": None if released is None else released.isoformat(),
        "dialect": source.dialect,
    }


def source_from_dict(data: Mapping[str, Any] | None) -> DataSource | None:
    """Rebuild a data source from `source_to_dict` output."""
    if data is None:
        return None
    released = data.get("source_release_date")
    return DataSource(
        name=data["name"],
        cdm_source_name=data.get("cdm_source_name"),
        cdm_version=data.get("cdm_version"),
        vocabulary_version=data.get("vocabulary_version"),
        source_release_date=None if released is None else date.fromisoformat(released),
        dialect=data["dialect"],
    )


def provenance_to_dict(provenance: Provenance) -> dict[str, Any]:
    """Return a provenance record as JSON-compatible values."""
    return {
        "spec_hash": provenance.spec_hash,
        "source": source_to_dict(provenance.source),
        "prognos_version": provenance.prognos_version,
        "package_versions": dict(provenance.package_versions),
        "python_version": provenance.python_version,
        "platform": provenance.platform,
        "created": provenance.created.isoformat(),
        "seed": provenance.seed,
    }


def provenance_from_dict(data: Mapping[str, Any]) -> Provenance:
    """Rebuild a provenance record from `provenance_to_dict` output."""
    return Provenance(
        spec_hash=data["spec_hash"],
        source=source_from_dict(data.get("source")),
        prognos_version=data["prognos_version"],
        package_versions=dict(data["package_versions"]),
        python_version=data["python_version"],
        platform=data["platform"],
        created=datetime.fromisoformat(data["created"]),
        seed=int(data["seed"]),
    )
