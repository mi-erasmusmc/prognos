"""One zip per site: what export_study writes, and what read_study_export rebuilds from it.

The study result holds two developments (one with too few test outcomes, so its outcome
counts are withheld), a validation with a recalibration, and a failure whose message
names a schema of the site's database. Every file in the zip is enumerated and accounted
for; the auditors of ``test_export.py`` find nothing in it at minimums 5 and 10; a
changed file, an unlisted file and a path that climbs out of the folder are refused;
and what is read exports again to the same tables.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pyarrow as pa
import pytest

import prognos as pg
from prognos._analysis import DevelopmentResult
from prognos._errors import DataError
from prognos._export import export_development, export_study, export_validation
from prognos._results import read_study_export
from prognos._validation import assembled
from tests.test_export import (
    _hand_built,
    _population_of,
    _true_subgroup_sizes,
    audit,
    audit_validation,
    coverage_counts,
    validated,
    validation_data,
    validation_subgroups,
)

pytestmark = pytest.mark.cyclops

SECRET = "cdm_site_secret.person"
"""A schema name in a failure's message: it must not leave the site."""


@pytest.fixture(scope="module")
def items() -> tuple[list[DevelopmentResult], list[pg.ValidationResult]]:
    pytest.importorskip("cyclops")
    first = _hand_built(test_outcomes=20)
    second = _hand_built(test_outcomes=3, seed=1, estimator=pg.LogisticRegression(variance=0.2))
    validation = validated(first.model, validation_data(300, 60), recalibrate="slope")
    return [first, second], [validation]


def _failures() -> pa.Table:
    return pa.table(
        {
            "analysis": ["broken"],
            "database": ["site_b"],
            "kind": ["validation"],
            "stage": ["extract"],
            "error": ["CohortError"],
            "message": [f"Cohort 99 is empty in {SECRET}."],
        }
    )


def _export(
    items: tuple[list[DevelopmentResult], list[pg.ValidationResult]],
    path: Path,
    minimum: int = 5,
) -> None:
    developments, validations = items
    export_study(
        path,
        name="gi-bleed-network",
        identity="abc123",
        min_cell_count=minimum,
        developments=developments,
        validations=validations,
        failures=_failures(),
    )


def _unzip(path: Path, target: Path) -> Path:
    with zipfile.ZipFile(path) as archive:
        archive.extractall(target)
    return target


def _rezip(source: Path, target: Path, change: dict[str, bytes | None]) -> None:
    """Copy a zip, replacing (or with ``None`` removing) the members named in ``change``."""
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target, "w") as new:
        for name in old.namelist():
            if name in change:
                content = change[name]
                if content is not None:
                    new.writestr(name, content)
                continue
            new.writestr(name, old.read(name))
        for name, content in change.items():
            if name not in old.namelist() and content is not None:
                new.writestr(name, content)


@pytest.mark.parametrize("minimum", [5, 10])
def test_every_file_in_the_zip_is_accounted_for_and_leaks_nothing(
    items: tuple[list[DevelopmentResult], list[pg.ValidationResult]],
    tmp_path: Path,
    minimum: int,
) -> None:
    developments, validations = items
    _export(items, tmp_path / "site.zip", minimum)
    root = _unzip(tmp_path / "site.zip", tmp_path / "unzipped")
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["schema"] == "prognos.results/1.0"
    assert manifest["kind"] == "study"
    assert (manifest["name"], manifest["identity"]) == ("gi-bleed-network", "abc123")
    assert manifest["min_cell_count"] == minimum
    assert manifest["data_source"]["name"] == "site_b"
    assert isinstance(manifest["prognos_version"], str)
    kinds = [(item["kind"], item["path"]) for item in manifest["items"]]
    assert kinds == [
        ("development", f"development/{developments[0].provenance.spec_hash}"),
        ("development", f"development/{developments[1].provenance.spec_hash}"),
        ("validation", f"validation/{validations[0].provenance.spec_hash}"),
    ]
    accounted = {"manifest.json", "failure.csv"}
    for item, result in zip(manifest["items"][:2], developments, strict=True):
        folder = root / item["path"]
        audit(
            folder,
            minimum,
            development=True,
            population=_population_of(result),
            subgroup_sizes=_true_subgroup_sizes(result),
        )
        accounted |= {f"{item['path']}/{p.relative_to(folder).as_posix()}" for p in _files(folder)}
    item = manifest["items"][2]
    folder = root / item["path"]
    audit_validation(
        folder,
        minimum,
        population=(300, 60),
        counts=coverage_counts(validations[0]),
        subgroup_sizes=validation_subgroups(validations[0]),
    )
    accounted |= {f"{item['path']}/{p.relative_to(folder).as_posix()}" for p in _files(folder)}
    with zipfile.ZipFile(tmp_path / "site.zip") as archive:
        assert set(archive.namelist()) == accounted
    listed = {entry["path"] for entry in manifest["files"]}
    assert listed == accounted - {"manifest.json"}
    # The failure, without its message; nothing names the site's schema or a local path.
    assert (root / "failure.csv").read_text() == (
        "analysis,database,kind,stage,error\nbroken,site_b,validation,extract,CohortError\n"
    )
    for path in _files(root):
        content = path.read_bytes()
        assert SECRET.encode() not in content, path
        assert str(tmp_path).encode() not in content, path


def _files(folder: Path) -> list[Path]:
    return [p for p in folder.rglob("*") if p.is_file()]


def test_a_study_export_reads_back_and_exports_again_to_the_same_tables(
    items: tuple[list[DevelopmentResult], list[pg.ValidationResult]], tmp_path: Path
) -> None:
    developments, validations = items
    _export(items, tmp_path / "site.zip")
    read = read_study_export(tmp_path / "site.zip")
    assert (read["name"], read["identity"], read["min_cell_count"]) == (
        "gi-bleed-network",
        "abc123",
        5,
    )
    assert read["failures"] == [
        {
            "analysis": "broken",
            "database": "site_b",
            "kind": "validation",
            "stage": "extract",
            "error": "CohortError",
            "message": None,
        }
    ]
    rebuilt = [DevelopmentResult._create(**parts) for parts in read["developments"]]
    assert [r.analysis for r in rebuilt] == [r.analysis for r in developments]
    assert [r.provenance for r in rebuilt] == [r.provenance for r in developments]
    first, second = rebuilt
    assert first.evaluation["test"].n == developments[0].evaluation["test"].n
    assert first.evaluation["test"].metric("auroc") == developments[0].evaluation["test"].metric(
        "auroc"
    )
    # The second development's outcome counts were withheld: missing, not made up.
    assert second.evaluation["test"].n_outcomes is None
    assert second.evaluation["test"].metric("auroc").value is None
    assert "suppressed" in str(second.evaluation["test"])
    assert str(first.evaluation["test"]) == str(developments[0].evaluation["test"])
    with pytest.raises(DataError, match="no extracted data"):
        first.data  # noqa: B018
    data = validation_data(300, 60)
    for original, again in zip(developments, rebuilt, strict=True):
        risks = pg.predict(again.model, data).to_arrow().column("risk")
        assert risks.equals(pg.predict(original.model, data).to_arrow().column("risk"))
    (validation,) = [assembled(parts) for parts in read["validations"]]
    assert validation.recalibration is not None
    assert validation.recalibration.method == "slope"
    original = validations[0]
    assert original.recalibration is not None
    assert validation.recalibration.parameters == original.recalibration.parameters
    assert validation._name == original._name
    assert validation.problem == original.problem
    assert validation._source == original._source
    assert validation.evaluation.n_outcomes == 60
    with pytest.raises(DataError, match="no predictions"):
        validation.predictions  # noqa: B018
    # Exporting what was read gives the same tables.
    exported = _unzip(tmp_path / "site.zip", tmp_path / "unzipped")
    for result in rebuilt:
        folder = f"development/{result.provenance.spec_hash}"
        export_development(result, tmp_path / "again" / folder)
        _same_tables(exported / folder, tmp_path / "again" / folder)
    folder = f"validation/{validation.provenance.spec_hash}"
    export_validation(validation, tmp_path / "again" / folder)
    _same_tables(exported / folder, tmp_path / "again" / folder)


def _same_tables(first: Path, second: Path) -> None:
    """Every file but the manifest is the same; so is the manifest but for the time."""
    files = sorted(p.relative_to(first).as_posix() for p in _files(first))
    assert files == sorted(p.relative_to(second).as_posix() for p in _files(second))
    for name in files:
        if name == "manifest.json":
            a, b = (json.loads((d / name).read_text()) for d in (first, second))
            a.pop("created"), b.pop("created")
            assert a == b
            continue
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


def test_a_changed_or_added_file_is_refused(
    items: tuple[list[DevelopmentResult], list[pg.ValidationResult]], tmp_path: Path
) -> None:
    _export(items, tmp_path / "site.zip")
    with zipfile.ZipFile(tmp_path / "site.zip") as archive:
        name = next(n for n in archive.namelist() if n.endswith("/metric.csv"))
        content = archive.read(name)
    tampered = content.replace(b"0.", b"0.9", 1)
    if tampered == content:
        tampered = content + b"\n"
    _rezip(tmp_path / "site.zip", tmp_path / "changed.zip", {name: tampered})
    with pytest.raises(DataError, match="changed after it was written"):
        read_study_export(tmp_path / "changed.zip")
    _rezip(tmp_path / "site.zip", tmp_path / "added.zip", {"development/extra.csv": b"a\n1\n"})
    with pytest.raises(DataError, match="not listed"):
        read_study_export(tmp_path / "added.zip")
    _rezip(tmp_path / "site.zip", tmp_path / "removed.zip", {name: None})
    with pytest.raises(DataError, match="missing"):
        read_study_export(tmp_path / "removed.zip")


@pytest.mark.parametrize("name", ["../outside.txt", "development/../../outside.txt", "/tmp/x.txt"])
def test_a_path_that_climbs_out_is_refused(tmp_path: Path, name: str) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("manifest.json", "{}")
        archive.writestr(name, "x")
    (tmp_path / "work").mkdir()
    path = tmp_path / "work" / "evil.zip"
    path.write_bytes(buffer.getvalue())
    with pytest.raises(DataError, match="outside the folder"):
        read_study_export(path)
    assert not (tmp_path / "outside.txt").exists()
    assert sorted(p.name for p in (tmp_path / "work").iterdir()) == ["evil.zip"]


def test_what_is_not_a_study_export_is_refused(
    items: tuple[list[DevelopmentResult], list[pg.ValidationResult]], tmp_path: Path
) -> None:
    (tmp_path / "notes.txt").write_text("not a zip")
    with pytest.raises(DataError, match="not a zip file"):
        read_study_export(tmp_path / "notes.txt")
    with pytest.raises(DataError, match="not a zip file"):
        read_study_export(tmp_path / "missing.zip")
    developments, _ = items
    export_development(developments[0], tmp_path / "development.zip")
    with pytest.raises(DataError, match="kind 'development', not 'study'"):
        read_study_export(tmp_path / "development.zip")
    _export(items, tmp_path / "site.zip")
    manifest = json.loads(zipfile.ZipFile(tmp_path / "site.zip").read("manifest.json"))
    manifest["schema"] = "prognos.results/2.0"
    _rezip(
        tmp_path / "site.zip",
        tmp_path / "newer.zip",
        {"manifest.json": json.dumps(manifest).encode()},
    )
    with pytest.raises(DataError, match="results"):
        read_study_export(tmp_path / "newer.zip")


def test_a_study_without_finished_items_still_exports_its_failures(tmp_path: Path) -> None:
    export_study(
        tmp_path / "site",
        name="s",
        identity="i",
        min_cell_count=5,
        developments=[],
        validations=[],
        failures=_failures(),
    )
    # A zip whatever the suffix.
    assert zipfile.is_zipfile(tmp_path / "site")
    read = read_study_export(tmp_path / "site")
    assert read["developments"] == [] and read["validations"] == []
    assert [f["error"] for f in read["failures"]] == ["CohortError"]
    manifest = json.loads(zipfile.ZipFile(tmp_path / "site").read("manifest.json"))
    assert manifest["database_id"] == "site_b" and manifest["data_source"] is None
    (tmp_path / "folder").mkdir()
    with pytest.raises(DataError, match="is a directory"):
        export_study(
            tmp_path / "folder",
            name="s",
            identity="i",
            min_cell_count=5,
            developments=[],
            validations=[],
            failures=_failures(),
        )


def test_two_items_with_one_id_get_folders_of_their_own(
    items: tuple[list[DevelopmentResult], list[pg.ValidationResult]], tmp_path: Path
) -> None:
    developments, _ = items
    export_study(
        tmp_path / "site.zip",
        name="s",
        identity="i",
        min_cell_count=5,
        developments=[developments[0], developments[0]],
        validations=[],
        failures=_failures().slice(0, 0),
    )
    manifest = json.loads(zipfile.ZipFile(tmp_path / "site.zip").read("manifest.json"))
    spec = developments[0].provenance.spec_hash
    assert [i["path"] for i in manifest["items"]] == [
        f"development/{spec}",
        f"development/{spec}-2",
    ]
    assert len(read_study_export(tmp_path / "site.zip")["developments"]) == 2
