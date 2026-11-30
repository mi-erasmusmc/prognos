"""The command line, run in process against Eunomia."""

from __future__ import annotations

import csv
import json
import os
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pytest

import prognos as pg
import prognos._analysis as analysis_module
from prognos._cli import main
from prognos.covariates import Concepts, Covariates, Demographics, Window

from .conftest import PG_CDM_SCHEMA, PG_COHORT_SCHEMA
from .test_study_validations import needs

PROBLEM = pg.Problem(
    target=pg.Cohort(1001, name="celecoxib"),
    outcome=pg.Cohort(1003, name="bleed"),
    time_at_risk=pg.TimeAtRisk(1, 365),
    name="year",
)
SMALL = Covariates([Demographics(), Concepts(domain="condition", window=Window(-365, -1))])


def _site(tmp_path: Path, connection: Path | str, extra: str = "") -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    file = tmp_path / "site.toml"
    file.write_text(
        f'connection = {json.dumps(str(connection))}\nname = "site_a"\nthreads = 1\n'
        f'{extra}\n[cohorts]\n"1001" = 1\n"1003" = 3\n'
    )
    return file


def _study(tmp_path: Path, **options: Any) -> Path:  # noqa: ANN401
    study = pg.Study(
        name="gi-bleed",
        analyses=[
            pg.Analysis(
                problem=PROBLEM,
                covariates=SMALL,
                estimator=pg.LogisticRegression(variance=0.1),
                name="lasso",
            )
        ],
        **options,
    )
    study.save(tmp_path / "study")
    return tmp_path / "study"


class Exports:
    """Stands in for StudyResult.export, for a run that is itself replaced."""

    def __init__(self) -> None:
        self.calls: list[tuple[analysis_module.StudyResult, Path]] = []


@pytest.fixture
def exports(monkeypatch: pytest.MonkeyPatch) -> Exports:
    recorded = Exports()

    def export(self: analysis_module.StudyResult, path: str | os.PathLike[str]) -> None:
        recorded.calls.append((self, Path(path)))
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("placeholder.txt", "")

    monkeypatch.setattr(analysis_module.StudyResult, "export", export)
    return recorded


# --- check ------------------------------------------------------------------------------------


def test_check_prints_the_checks_and_exits_0(
    tmp_path: Path, eunomia_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["check", str(_study(tmp_path)), "--site", str(_site(tmp_path, eunomia_file))])
    out, err = capsys.readouterr()
    assert code == 0
    assert "0 failed" in out and "[pass] cohort.1001" in out and "[pass] cdm.person" in out
    assert "cohort 1 of main.cohort" in out
    # Logging goes to stderr through the prognos logger.
    assert "prognos: Checked study gi-bleed" in err


def test_check_exits_1_when_a_check_fails(
    tmp_path: Path, eunomia_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site = tmp_path / "site.toml"
    # No mapping: cohort 1001 is not here. (A site file must give its name.)
    site.write_text(f'connection = {json.dumps(str(eunomia_file))}\nname = "site_a"\n')
    assert main(["check", str(_study(tmp_path)), "--site", str(site)]) == 1
    assert "[fail] cohort.1001" in capsys.readouterr().out


def test_a_relative_database_path_is_taken_from_the_site_file(
    tmp_path: Path, eunomia_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "site"
    folder.mkdir()
    (folder / "cdm.duckdb").symlink_to(eunomia_file)
    site = _site(folder, "cdm.duckdb")
    study = _study(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["check", str(study), "--site", str(site)]) == 0


# --- run --------------------------------------------------------------------------------------


def test_run_passes_the_site_file_to_run_and_exports_into_the_output(
    tmp_path: Path, eunomia_file: Path, exports: Exports, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def run(study: pg.Study, cdm: pg.CdmDatabase, **options: Any) -> analysis_module.StudyResult:  # noqa: ANN401
        seen.update(options, study=study, database=cdm.source.name)
        return analysis_module.StudyResult._create(name=study.name, developments=[], failures=[])

    monkeypatch.setattr(analysis_module, "run", run)
    study = _study(tmp_path, min_cell_count=10)
    site = _site(tmp_path, eunomia_file, 'min_cell_count = 20\nextensions = ["json"]')
    output = tmp_path / "out"
    assert main(["run", str(study), "--site", str(site), "--output", str(output)]) == 0
    assert seen["study"].min_cell_count == 20
    assert seen["study"].analyses == pg.Study.load(study).analyses
    assert seen["cohorts"] == {1001: pg.Cohort(1), 1003: pg.Cohort(3)}
    assert seen["extensions"] == ("json",) and seen["threads"] == 1 and seen["resume"] is True
    assert seen["output"] == output and seen["database"] == "site_a"
    assert [path for _, path in exports.calls] == [output / "gi-bleed_site_a.zip"]


LEAK_SCHEMA = "leakcheck_cdm_x7"
LEAK_COHORT_SCHEMA = "leakcheck_cohorts_x7"
LEAK_COHORT_TABLE = "leakcheck_cohort_table_x7"


def _moved_copy(eunomia_file: Path, folder: Path) -> Path:
    """Copy Eunomia with its tables moved into schemas whose names appear nowhere else."""
    import shutil

    import duckdb

    folder.mkdir(parents=True, exist_ok=True)
    copy = folder / "leakcheck_database_x7.duckdb"
    shutil.copy(eunomia_file, copy)
    connection = duckdb.connect(str(copy))
    try:
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        ]
        connection.execute(f"CREATE SCHEMA {LEAK_SCHEMA}")
        connection.execute(f"CREATE SCHEMA {LEAK_COHORT_SCHEMA}")
        for table in tables:
            target = (
                f"{LEAK_COHORT_SCHEMA}.{LEAK_COHORT_TABLE}"
                if table == "cohort"
                else f"{LEAK_SCHEMA}.{table}"
            )
            connection.execute(f"CREATE TABLE {target} AS SELECT * FROM main.{table}")
            connection.execute(f"DROP TABLE main.{table}")
    finally:
        connection.close()
    return copy


def _texts(archive: Path, folder: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(archive) as opened:
        opened.extractall(folder)
        names = opened.namelist()
    return {name: (folder / name).read_bytes() for name in names if not name.endswith("/")}


@pytest.mark.cyclops
@pytest.mark.slow
@needs("export_study", "read_study_export")
def test_run_on_eunomia_develops_resumes_exports_and_collects(
    tmp_path: Path, eunomia_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("cyclops")
    copy = _moved_copy(eunomia_file, tmp_path / "leakcheck_folder_x7")
    site = _site(
        tmp_path / "leakcheck_site_x7",
        copy,
        f'cdm_schema = "{LEAK_SCHEMA}"\ncohort_schema = "{LEAK_COHORT_SCHEMA}"\n'
        f'cohort_table = "{LEAK_COHORT_TABLE}"',
    )
    study, output = _study(tmp_path), tmp_path / "out"
    arguments = ["run", str(study), "--site", str(site), "--output", str(output)]
    assert main(arguments) == 0
    archive = output / "gi-bleed_site_a.zip"
    assert archive.is_file()
    err = capsys.readouterr().err
    assert "Traceback" not in err and "1 analysis finished, 0 failed" in err

    # What comes back is the same analysis as develop with the site's cohorts.
    (development,) = pg.collect([archive]).developments
    assert development.analysis.name == "lasso"
    assert development.provenance.source is not None
    assert development.provenance.source.name == "site_a"
    from .conftest import no_bootstrap_context

    with pg.eunomia() as cdm, no_bootstrap_context():
        local = pg.Problem(
            target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
        )
        direct = pg.develop(
            local, cdm, covariates=SMALL, estimator=pg.LogisticRegression(variance=0.1)
        )
    assert development.evaluation["test"].metric("auroc").value == pytest.approx(
        direct.evaluation["test"].metric("auroc").value, abs=1e-9
    )

    # A second run resumes: the finished analysis is loaded, not run again.
    assert main(arguments) == 0
    assert "is finished in" in capsys.readouterr().err

    # Nothing from the site file but the database name is in the zip: not the schema
    # names, the cohort table, the path of the database or of the site file.
    texts = _texts(archive, tmp_path / "unpacked")
    secrets = [
        LEAK_SCHEMA,
        LEAK_COHORT_SCHEMA,
        LEAK_COHORT_TABLE,
        "leakcheck_database_x7",
        "leakcheck_folder_x7",
        "leakcheck_site_x7",
        str(tmp_path),
    ]
    for name, content in texts.items():
        for secret in secrets:
            assert secret.encode() not in content, (name, secret)
            assert secret not in name
    assert any(b"site_a" in content for content in texts.values())

    # The coordinator's command combines the zips into one table.
    combined = tmp_path / "combined"
    assert main(["collect", str(archive), "--output", str(combined)]) == 0
    with (combined / "table.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == [
        "analysis",
        "database",
        "kind",
        "label",
        "same_source_as_development",
        "metric",
        "horizon",
        "value",
        "lower",
        "upper",
        "reason",
    ]
    expected = pg.collect([archive]).table().to_pylist()
    assert [(r["analysis"], r["database"], r["metric"]) for r in rows] == [
        (r["analysis"], r["database"], r["metric"]) for r in expected
    ]
    auroc = next(r for r in rows if r["metric"] == "auroc")
    assert float(auroc["value"]) == pytest.approx(
        development.evaluation["test"].metric("auroc").value
    )


@needs("export_study")
def test_run_exits_1_when_an_analysis_fails(
    tmp_path: Path, eunomia_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site = tmp_path / "site.toml"
    site.write_text(
        f'connection = {json.dumps(str(eunomia_file))}\nname = "site_a"\n'
    )  # 1001 is not here
    output = tmp_path / "out"
    code = main(["run", str(_study(tmp_path)), "--site", str(site), "--output", str(output)])
    assert code == 1
    assert (output / "gi-bleed_site_a.zip").is_file()
    err = capsys.readouterr().err
    assert "0 analyses finished, 1 failed" in err
    assert str(output / "failures") in err


def test_collect_of_files_that_are_not_there_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from prognos._errors import DataError

    def read(path: Any) -> Any:  # noqa: ANN401
        raise DataError(f"{path} is not a study export")

    monkeypatch.setattr("prognos._results.read_study_export", read)
    zips = [str(tmp_path / "a.zip"), str(tmp_path / "b.zip")]
    assert main(["collect", *zips, "--output", str(tmp_path / "combined")]) == 1
    err = capsys.readouterr().err
    assert "a.zip is not a study export" in err and "Traceback" not in err
    assert not (tmp_path / "combined").exists()


@pytest.mark.cyclops
@pytest.mark.postgresql
@needs("export_study")
def test_the_zip_holds_no_connection_details(
    tmp_path: Path,
    postgresql_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("cyclops")
    parts = urlsplit(postgresql_uri)
    if parts.password is None:
        pytest.skip("the test server's URI has no password to move into the environment")
    netloc = f"{parts.username}@{parts.hostname}" + (f":{parts.port}" if parts.port else "")
    without = urlunsplit(parts._replace(netloc=netloc))
    site = _site(
        tmp_path / "site",
        without,
        f'password_env = "PROGNOS_CLI_TEST_PASSWORD"\ncdm_schema = "{PG_CDM_SCHEMA}"\n'
        f'cohort_schema = "{PG_COHORT_SCHEMA}"',
    )
    monkeypatch.setenv("PROGNOS_CLI_TEST_PASSWORD", parts.password)
    output = tmp_path / "out"
    assert main(["run", str(_study(tmp_path)), "--site", str(site), "--output", str(output)]) == 0
    texts = _texts(output / "gi-bleed_site_a.zip", tmp_path / "unpacked")
    secrets = [
        "PROGNOS_CLI_TEST_PASSWORD",
        postgresql_uri,
        without,
        netloc,
        f":{parts.password}@",
        str(tmp_path),
    ]
    for name, content in texts.items():
        for secret in secrets:
            assert secret.encode() not in content, (name, secret)


# --- Mistakes: exit code 2, the message, no traceback ---------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [[], ["fly"], ["check"], ["check", "study"], ["run", "study", "--site", "s.toml"], ["collect"]],
)
def test_an_invalid_command_line_exits_2(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(argv) == 2
    assert "usage: prognos" in capsys.readouterr().err


def test_help_exits_0(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--help"]) == 0
    assert "run" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ('connection = "x"\npasword = "typo"\nschema = "cdm"\n', "does not know: pasword, schema"),
        ('name = "site_a"\n', "has no connection"),
        ('connection = "x"\nthreads = 0\n', "threads must be a whole number of at least 1"),
        ('connection = "x"\nmin_cell_count = "5"\n', "min_cell_count must be a whole number"),
        ('connection = "x"\ncdm_schema = 3\n', "cdm_schema must be text"),
        ('connection = "x"\nextensions = "mylab"\n', "extensions must be a list"),
        ('connection = "x"\n[cohorts]\nfirst = 3\n', "cohorts must map study cohort ids"),
        ('connection = "x"\n[cohorts]\n"1" = "three"\n', "cohorts must map study cohort ids"),
        ('connection = = "x"\n', "not valid TOML"),
    ],
)
def test_a_wrong_site_file_exits_2_with_its_message(
    tmp_path: Path, content: str, match: str, capsys: pytest.CaptureFixture[str]
) -> None:
    site = tmp_path / "site.toml"
    site.write_text(content)
    assert main(["check", str(_study(tmp_path)), "--site", str(site)]) == 2
    err = capsys.readouterr().err
    assert match in err and "Traceback" not in err


def test_mistakes_in_the_study_or_the_site_exit_2(
    tmp_path: Path, eunomia_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    study = _study(tmp_path, min_cell_count=10)
    cases = [
        (str(tmp_path), _site(tmp_path, eunomia_file), "not a saved study"),
        (str(study), _site(tmp_path / "1", eunomia_file, "min_cell_count = 5"), "never lower it"),
        (
            str(study),
            _site(tmp_path / "2", eunomia_file, 'extensions = ["notinstalledlab"]'),
            "notinstalledlab",
        ),
        (
            str(study),
            _site(tmp_path / "3", eunomia_file, 'password_env = "PW"'),
            "password_env for a DuckDB",
        ),
        (str(study), tmp_path / "missing.toml", "site file cannot be read"),
    ]
    for study_path, site, match in cases:
        assert main(["check", study_path, "--site", str(site)]) == 2, match
        err = capsys.readouterr().err
        assert match in err and "Traceback" not in err


def test_a_site_file_without_a_name_is_refused(
    tmp_path: Path, eunomia_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Without it the CDM schema name from the site file went into every exported file
    # and the zip's name (review finding S6).
    site = tmp_path / "site.toml"
    site.write_text(f'connection = {json.dumps(str(eunomia_file))}\ncdm_schema = "main"\n')
    assert main(["check", str(_study(tmp_path)), "--site", str(site)]) == 2
    err = capsys.readouterr().err
    assert "has no name" in err and "only thing from the site file that is shared" in err


def test_a_database_that_cannot_be_opened_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site = _site(tmp_path, tmp_path / "missing.duckdb")
    assert main(["check", str(_study(tmp_path)), "--site", str(site)]) == 1
    err = capsys.readouterr().err
    assert "DuckDB database file does not exist" in err and "Traceback" not in err


@pytest.mark.postgresql
def test_the_password_can_come_from_the_environment(
    tmp_path: Path,
    postgresql_uri: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parts = urlsplit(postgresql_uri)
    if parts.password is None:
        pytest.skip("the test server's URI has no password to move into the environment")
    netloc = f"{parts.username}@{parts.hostname}" + (f":{parts.port}" if parts.port else "")
    without = urlunsplit(parts._replace(netloc=netloc))
    site = _site(
        tmp_path,
        without,
        f'password_env = "PROGNOS_CLI_TEST_PASSWORD"\ncdm_schema = "{PG_CDM_SCHEMA}"\n'
        f'cohort_schema = "{PG_COHORT_SCHEMA}"',
    )
    study = _study(tmp_path)
    monkeypatch.delenv("PROGNOS_CLI_TEST_PASSWORD", raising=False)
    assert main(["check", str(study), "--site", str(site)]) == 2
    assert "PROGNOS_CLI_TEST_PASSWORD is not set" in capsys.readouterr().err
    monkeypatch.setenv("PROGNOS_CLI_TEST_PASSWORD", parts.password)
    assert main(["check", str(study), "--site", str(site)]) == 0
    out, err = capsys.readouterr()
    assert "[pass] cohort.1001" in out
    assert postgresql_uri not in out + err and f":{parts.password}@" not in out + err
    assert parts.password not in site.read_text()
    assert json.dumps(parts.password) not in (study / "study.json").read_text()


def test_a_warning_is_one_line_without_a_file_path(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    # Found while writing the documentation: warnings reached the terminal in Python's
    # format, with the path of an internal file and a line of source code.
    import warnings

    from prognos import _cli

    def handler(arguments: object) -> int:
        warnings.simplefilter("always")  # whatever filter the test run was started with
        warnings.warn("the design check failed", stacklevel=1)
        return 0

    class Parser:
        def parse_args(self, argv: object) -> object:
            return type("Arguments", (), {"handler": staticmethod(handler)})()

    monkeypatch.setattr(_cli, "_parser", Parser)
    shown = warnings.showwarning
    assert main(["check"]) == 0
    assert capsys.readouterr().err.strip() == "prognos: warning: the design check failed"
    assert warnings.showwarning is shown


def test_site_file_dialect_option(
    tmp_path: Path, eunomia_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = _site(tmp_path / "good", eunomia_file, 'dialect = "duckdb"')
    assert main(["check", str(_study(tmp_path)), "--site", str(good)]) == 0
    capsys.readouterr()

    bad = _site(tmp_path / "bad", eunomia_file, 'dialect = "bogus"')
    assert main(["check", str(_study(tmp_path)), "--site", str(bad)]) == 2
    assert "unknown dialect" in capsys.readouterr().err
