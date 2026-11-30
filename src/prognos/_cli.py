"""Command line: run a study at a site without writing Python."""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import re
import sys
import tomllib
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TextIO, cast

from prognos._errors import MissingDependencyError, PrognosError, SpecError, message
from prognos._progress import (
    _CONTROLLER,
    ProgressAwareHandler,
    _get_progress_override,
    _resolve_env_log_level,
    write_stderr_line,
)

if TYPE_CHECKING:
    from prognos._analysis import Study
    from prognos._database import CdmDatabase, DialectName
    from prognos._problem import Cohort

__all__ = ["main"]

logger = logging.getLogger("prognos")

_TEXT_KEYS = (
    "connection",
    "dialect",
    "password_env",
    "cdm_schema",
    "cohort_schema",
    "cohort_table",
    "work_schema",
    "name",
)
_DIALECTS: tuple[DialectName, ...] = ("duckdb", "postgresql", "sqlserver", "databricks")
_SITE_KEYS = frozenset({*_TEXT_KEYS, "cohorts", "extensions", "threads", "min_cell_count"})


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _Site:
    """What a site file says. It never leaves the site."""

    connection: str
    dialect: DialectName | None = None
    password_env: str | None = None
    cdm_schema: str = "main"
    cohort_schema: str | None = None
    cohort_table: str = "cohort"
    work_schema: str | None = None
    name: str | None = None
    cohorts: Mapping[int, int] = dataclasses.field(default_factory=dict)
    extensions: tuple[str, ...] = ()
    threads: int = 1
    min_cell_count: int | None = None


def _site_error(what: str, why: str, fix: str, got: object) -> SpecError:
    return SpecError(message(what, why, fix, got))


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _read_site(path: Path) -> _Site:
    """Read and check a site file.

    A relative DuckDB path in ``connection`` is taken from the site file's folder, so the
    file works from any working directory.
    """
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except OSError as error:
        raise _site_error(
            "The site file cannot be read.",
            str(error),
            "Pass the path of the site file (TOML) with --site.",
            str(path),
        ) from error
    except tomllib.TOMLDecodeError as error:
        raise _site_error(
            "The site file is not valid TOML.",
            str(error),
            "Correct the line named above.",
            str(path),
        ) from error
    unknown = sorted(set(data) - _SITE_KEYS)
    if unknown:
        raise _site_error(
            f"The site file has keys prognos does not know: {', '.join(unknown)}.",
            f"A site file holds only these keys: {', '.join(sorted(_SITE_KEYS))}.",
            "Remove or correct the keys named.",
            unknown,
        )
    if "connection" not in data:
        raise _site_error(
            "The site file has no connection.",
            "prognos needs to know which database to open.",
            "Add connection = 'path/to/cdm.duckdb' or 'postgresql://user@host:5432/db'.",
            str(path),
        )
    for key in _TEXT_KEYS:
        if key in data and (not isinstance(data[key], str) or not data[key]):
            raise _site_error(
                f"The site file's {key} must be text.",
                "It names a database, schema, table or environment variable.",
                f'Write it in quotes: {key} = "...".',
                data[key],
            )
    for key, minimum, example in (("threads", 1, 4), ("min_cell_count", 0, 10)):
        if key in data and (not _whole(data[key]) or data[key] < minimum):
            raise _site_error(
                f"The site file's {key} must be a whole number of at least {minimum}.",
                "It is a count.",
                f"Write it without quotes, such as {key} = {example}.",
                data[key],
            )
    extensions = data.get("extensions", [])
    if not isinstance(extensions, list) or not all(isinstance(e, str) for e in extensions):
        raise _site_error(
            "The site file's extensions must be a list of package names.",
            "Only these packages are imported to read the study's extensions.",
            'Write extensions = ["mylab"].',
            extensions,
        )
    raw = data.get("cohorts", {})
    if not isinstance(raw, dict):
        raise _site_error(
            "The site file's cohorts must be a table from study cohort ids to local ids.",
            "It says where each of the study's cohorts is in this database's cohort table.",
            'Write a [cohorts] table with lines such as "1001" = 12.',
            raw,
        )
    cohorts: dict[int, int] = {}
    for key, value in raw.items():
        if not re.fullmatch(r"\d+", key) or not _whole(value) or value < 0:
            raise _site_error(
                "The site file's cohorts must map study cohort ids to local cohort ids.",
                "Both are cohort_definition_id numbers.",
                'Write lines such as "1001" = 12 in the [cohorts] table.',
                f"{key} = {value!r}",
            )
        cohorts[int(key)] = value
    raw_dialect = data.get("dialect")
    if raw_dialect is not None and raw_dialect not in _DIALECTS:
        raise _site_error(
            f"The site file has an unknown dialect: {raw_dialect!r}.",
            f"Supported dialects are {', '.join(repr(item) for item in _DIALECTS)}.",
            "Set dialect to one of those names, or leave it out to detect from connection.",
            raw_dialect,
        )
    if "name" not in data:
        raise _site_error(
            "The site file has no name.",
            "The name is the database's name in every result: it is written into the "
            "files of the zip and the zip's file name, and it is the only thing from the "
            "site file that is shared.",
            'Add a name you are happy to share, such as name = "site_a".',
            str(path),
        )
    connection = data["connection"]
    if "://" not in connection and not Path(connection).is_absolute():
        connection = str(path.parent / connection)
    return _Site(
        connection=connection,
        dialect=cast("DialectName | None", raw_dialect),
        password_env=data.get("password_env"),
        cdm_schema=data.get("cdm_schema", "main"),
        cohort_schema=data.get("cohort_schema"),
        cohort_table=data.get("cohort_table", "cohort"),
        work_schema=data.get("work_schema"),
        name=data.get("name"),
        cohorts=cohorts,
        extensions=tuple(extensions),
        threads=data.get("threads", 1),
        min_cell_count=data.get("min_cell_count"),
    )


def _with_password(site: _Site) -> str:
    """Return the connection, with the password from the environment if the site names one."""
    if site.password_env is None:
        return site.connection
    if "://" not in site.connection:
        raise _site_error(
            "The site file gives password_env for a DuckDB file.",
            "A DuckDB file has no password.",
            "Remove password_env, or give a connection URL.",
            site.password_env,
        )
    password = os.environ.get(site.password_env)
    if password is None:
        raise _site_error(
            f"The environment variable {site.password_env} is not set.",
            "The site file says the database password is in it.",
            f"Set {site.password_env} before running prognos, or remove password_env.",
            site.password_env,
        )
    from urllib.parse import urlencode

    separator = "&" if "?" in site.connection else "?"
    return site.connection + separator + urlencode({"password": password})


def _connect(site: _Site) -> CdmDatabase:
    from prognos._database import connect

    return connect(
        _with_password(site),
        cdm_schema=site.cdm_schema,
        cohort_schema=site.cohort_schema,
        cohort_table=site.cohort_table,
        work_schema=site.work_schema,
        dialect=site.dialect,
        name=site.name,
    )


def _load_study(path: str, site: _Site, *, extra_extensions: Sequence[str] = ()) -> Study:
    """Import the extension packages the site trusts, then read the study."""
    from prognos._analysis import Study
    from prognos._analysis.runner import import_extensions

    merged = tuple(dict.fromkeys((*site.extensions, *extra_extensions)))
    import_extensions(merged, source="the site file's extensions")
    study = Study.load(path)
    if site.min_cell_count is not None:
        if site.min_cell_count < study.min_cell_count:
            raise _site_error(
                "The site file's min_cell_count is below the study's.",
                f"A site may raise the study's minimum cell count ({study.min_cell_count}) "
                "but never lower it.",
                f"Set min_cell_count to {study.min_cell_count} or more, or remove it.",
                site.min_cell_count,
            )
        study = dataclasses.replace(study, min_cell_count=site.min_cell_count)
    return study


def _local_cohorts(site: _Site) -> dict[int, Cohort]:
    from prognos._problem import Cohort

    return {study_id: Cohort(local_id) for study_id, local_id in site.cohorts.items()}


def _file_name(text: str) -> str:
    """Return ``text`` with every character that is unsafe in a file name replaced."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._") or "results"


def _parse_shard(raw: str | None) -> tuple[int, int] | None:
    if raw is None:
        return None
    match = re.fullmatch(r"(\d+)/(\d+)", raw.strip())
    if not match:
        raise SpecError(
            message(
                f"Invalid --shard specification {raw!r}.",
                "Expected K/N where K is the 1-indexed shard and N is the total shard count.",
                "Pass e.g. --shard 1/8.",
                raw,
            )
        )
    k, n = int(match.group(1)), int(match.group(2))
    if n < 1 or k < 1 or k > n:
        raise SpecError(
            message(
                f"Invalid --shard range {k}/{n}.",
                "Shard index K must satisfy 1 <= K <= N.",
                "Pass e.g. --shard 1/8 through --shard 8/8.",
                raw,
            )
        )
    return (k, n)


def _run(arguments: argparse.Namespace) -> int:
    from prognos import _analysis
    from prognos._analysis import Execution, LedgerStorage, Study

    extract_only = bool(getattr(arguments, "extract_only", False))
    cache_only = bool(getattr(arguments, "cache_only", False))
    shard = _parse_shard(getattr(arguments, "shard", None))
    workers = int(getattr(arguments, "workers", 1))
    threads_per_worker = int(getattr(arguments, "threads_per_worker", 1))
    raw_storage = getattr(arguments, "storage", None)
    models_mode = getattr(arguments, "models", "compact")
    output = Path(arguments.output)

    if not cache_only and not arguments.site:
        raise SpecError(
            message(
                "--site is required unless --cache-only is passed.",
                "prognos needs a site TOML file to connect to the database.",
                "Pass --site site.toml, or run from pre-extracted cache with --cache-only.",
                None,
            )
        )

    cli_extensions = tuple(getattr(arguments, "extensions", None) or ())
    site = _read_site(Path(arguments.site)) if arguments.site else None
    if site is not None:
        study = _load_study(arguments.study, site, extra_extensions=cli_extensions)
        extensions = tuple(dict.fromkeys((*site.extensions, *cli_extensions)))
        cohorts = _local_cohorts(site)
        threads = site.threads
    else:
        if cli_extensions:
            from prognos._analysis.runner import import_extensions

            import_extensions(cli_extensions, source="--extensions")
        study = Study.load(arguments.study)
        extensions = cli_extensions
        cohorts = None
        threads = threads_per_worker

    mode = "extract_only" if extract_only else ("cache_only" if cache_only else "full")
    effective_storage_name = raw_storage
    if effective_storage_name is None and shard is not None:
        effective_storage_name = "ledger"
    storage_opt: LedgerStorage | None = (
        LedgerStorage(models=models_mode) if effective_storage_name == "ledger" else None
    )
    exec_opt: Execution | None = (
        Execution(
            mode=mode,  # type: ignore[arg-type]
            workers=workers,
            threads_per_worker=threads_per_worker,
            shard=shard,
        )
        if (mode != "full" or shard is not None or workers > 1)
        else None
    )

    if cache_only:
        database = site.name if site is not None and site.name else "cached"
        results = _analysis.run(
            study,
            None,
            output=output,
            extensions=extensions,
            threads=threads,
            resume=not getattr(arguments, "no_resume", False),
            workers=workers,
            storage=storage_opt,
            execution=exec_opt,
        )
    else:
        assert site is not None
        with _connect(site) as cdm:
            database = cdm.source.name
            results = _analysis.run(
                study,
                cdm,
                output=output,
                cohorts=cohorts,
                extensions=extensions,
                threads=threads,
                resume=not getattr(arguments, "no_resume", False),
                workers=workers,
                storage=storage_opt,
                execution=exec_opt,
            )

    if extract_only:
        logger.info("Study %s: extraction complete in %s", study.name, output / "cache")
        return 0

    failed = results.failures.num_rows
    n_dev, n_val = results.n_developments, results.n_validations
    if n_dev and n_val:
        done_str = (
            f"{_how_many(n_dev, 'analysis', 'analyses')} and "
            f"{_how_many(n_val, 'validation', 'validations')}"
        )
    elif n_val:
        done_str = _how_many(n_val, "validation", "validations")
    else:
        done_str = _how_many(n_dev, "analysis", "analyses")

    if shard is not None:
        logger.info(
            "Study %s (shard %d/%d): %s finished across ledger, %d failed; "
            "run 'prognos export %s --output <archive.zip>' once all shards finish",
            study.name,
            shard[0],
            shard[1],
            done_str,
            failed,
            output,
        )
        return 1 if failed else 0

    archive = output / f"{_file_name(study.name)}_{_file_name(database)}.zip"
    output.mkdir(parents=True, exist_ok=True)
    results.export(archive)
    logger.info(
        "Study %s: %s finished, %d failed; results for the coordinator in %s",
        study.name,
        done_str,
        failed,
        archive,
    )
    if failed:
        logger.warning("Failure details written to %s", output / "failures")
    return 1 if failed else 0


def _export(arguments: argparse.Namespace) -> int:
    from prognos._ledger import StudyLedger

    ledger_dir = Path(arguments.directory)
    if not (ledger_dir / "study_meta.json").is_file() and not (ledger_dir / "ledger").is_dir():
        raise SpecError(
            message(
                f"{ledger_dir} does not contain a prognos Parquet ledger.",
                "prognos export merges ledger shards written by 'prognos run --storage ledger' "
                "or '--shard K/N'.",
                "Pass the --output directory used by prognos run.",
                str(ledger_dir),
            )
        )
    ledger = StudyLedger(ledger_dir)
    min_cell = getattr(arguments, "min_cell_count", None)
    include_models = bool(getattr(arguments, "include_models", False))
    archive = ledger.export(
        arguments.output,
        min_cell_count=min_cell,
        include_models=include_models,
    )
    logger.info(
        "Exported ledger %s (%d runs, %d failures) to %s",
        ledger.study_name,
        ledger.n_runs,
        ledger.n_failures,
        archive,
    )
    return 0


def _how_many(n: int, one: str, many: str) -> str:
    """Return ``"1 analysis"`` or ``"3 analyses"``."""
    return f"{n} {one if n == 1 else many}"


def _check(arguments: argparse.Namespace) -> int:
    from prognos import _analysis

    site = _read_site(Path(arguments.site))
    study = _load_study(arguments.study, site)
    with _connect(site) as cdm:
        diagnostics = _analysis.check(
            study, cdm, cohorts=_local_cohorts(site), extensions=site.extensions
        )
    sys.stdout.write(str(diagnostics) + "\n")
    return 0 if diagnostics.ok else 1


def _collect(arguments: argparse.Namespace) -> int:
    import pyarrow.csv

    from prognos import _analysis

    output = Path(arguments.output)
    if output.exists() and not output.is_dir():
        raise SpecError(
            message(
                "--output must be a folder.",
                "The combined table is written as a file inside it.",
                "Pass the path of a folder; it is created if it does not exist.",
                str(output),
            )
        )
    combined = _analysis.collect(arguments.zips)
    output.mkdir(parents=True, exist_ok=True)
    pyarrow.csv.write_csv(combined.table(), output / "table.csv")
    logger.info(
        "Combined %s into %s",
        _how_many(len(arguments.zips), "file", "files"),
        output / "table.csv",
    )
    return 0


def _add_runtime_flags(parser: argparse.ArgumentParser, *, suppress_defaults: bool) -> None:
    default = argparse.SUPPRESS if suppress_defaults else False
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=default,
        help="show DEBUG logs (SQL statements and optimizer details)",
    )
    verbosity.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        default=default,
        help="show only warnings and errors",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        default=default,
        help="disable the live single-line terminal progress indicator",
    )


def _parser() -> argparse.ArgumentParser:
    from prognos import __version__

    parser = argparse.ArgumentParser(
        prog="prognos",
        description="Run a prognos study at a site, check it first, or combine results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  prognos check study_dir --site site.toml\n"
            "  prognos run study_dir --site site.toml --output results_dir\n"
            "  prognos run study_dir --site site.toml --output results_dir --extract-only\n"
            "  prognos run study_dir --output results_dir --cache-only --shard 1/8 --workers 4\n"
            "  prognos export results_dir --output site_a.zip\n"
            "  prognos collect site_a.zip site_b.zip --output combined_dir"
        ),
    )
    parser.add_argument("-V", "--version", action="version", version=f"prognos {__version__}")
    _add_runtime_flags(parser, suppress_defaults=False)

    sub_common = argparse.ArgumentParser(add_help=False)
    _add_runtime_flags(sub_common, suppress_defaults=True)

    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    run = commands.add_parser(
        "run",
        parents=[sub_common],
        help="run a saved study and write the shareable zip into the output folder",
    )
    run.add_argument("study", metavar="STUDY", help="the study folder written by Study.save")
    run.add_argument(
        "--site",
        required=False,
        default=None,
        metavar="SITE.toml",
        help="the site file (optional with --cache-only)",
    )
    run.add_argument(
        "--output",
        required=True,
        metavar="DIR",
        help="folder for results, the cache (patient-level, stays here) and the zip",
    )
    run.add_argument(
        "--no-resume",
        action="store_true",
        help="re-run every analysis and validation instead of reusing finished results in DIR",
    )
    mode_group = run.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--extract-only",
        action="store_true",
        help="extract and cache cohorts/covariates from the database, then exit without fitting",
    )
    mode_group.add_argument(
        "--cache-only",
        action="store_true",
        help="fit purely from pre-extracted data in DIR/cache without a database connection",
    )
    run.add_argument(
        "--shard",
        default=None,
        metavar="K/N",
        help="run shard K of N into lock-free ledger shards (implies --storage ledger; no zip)",
    )
    run.add_argument(
        "--workers",
        type=int,
        default=1,
        metavar="W",
        help="number of spawn worker processes for parallel fitting (default: 1)",
    )
    run.add_argument(
        "--threads-per-worker",
        type=int,
        default=1,
        metavar="T",
        help="thread cap per worker process (default: 1)",
    )
    run.add_argument(
        "--storage",
        choices=("directory", "ledger"),
        default=None,
        help="result storage backend: 'directory' (default) or 'ledger' (Parquet shards)",
    )
    run.add_argument(
        "--models",
        choices=("compact", "full", "none"),
        default="compact",
        help="model persistence under --storage ledger (default: compact)",
    )
    run.add_argument(
        "--extensions",
        nargs="+",
        default=None,
        metavar="PKG",
        help="trusted extension packages to import before loading STUDY (useful with --cache-only)",
    )
    run.set_defaults(handler=_run)
    export_cmd = commands.add_parser(
        "export",
        parents=[sub_common],
        help="merge ledger shards in DIR into one small-cell-suppressed Parquet zip",
    )
    export_cmd.add_argument(
        "directory", metavar="DIR", help="output directory holding a Parquet ledger"
    )
    export_cmd.add_argument(
        "--output", required=True, metavar="ARCHIVE.zip", help="destination zip archive path"
    )
    export_cmd.add_argument(
        "--min-cell-count",
        type=int,
        default=None,
        metavar="N",
        help="optional stricter minimum cell count (>= ledger minimum)",
    )
    export_cmd.add_argument(
        "--include-models",
        action="store_true",
        help="include small-cell-suppressed shareable models in the archive",
    )
    export_cmd.set_defaults(handler=_export)
    check = commands.add_parser(
        "check",
        parents=[sub_common],
        help="check the study against the database without extracting anything",
    )
    check.add_argument("study", metavar="STUDY", help="the study folder written by Study.save")
    check.add_argument("--site", required=True, metavar="SITE.toml", help="the site file")
    check.set_defaults(handler=_check)
    collect = commands.add_parser(
        "collect", parents=[sub_common], help="combine the zips returned by sites"
    )
    collect.add_argument("zips", nargs="+", metavar="ZIP", help="zips written by prognos run")
    collect.add_argument(
        "--output", required=True, metavar="DIR", help="folder for the combined table"
    )
    collect.set_defaults(handler=_collect)
    return parser


def _show_warning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: TextIO | None = None,
    line: str | None = None,
) -> None:
    """Write a warning to stderr as one ``prognos: warning:`` line."""
    write_stderr_line(f"prognos: warning: {message}\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``prognos`` command.

    Commands:

    - ``prognos check STUDY --site SITE.toml``: validate the study and the connection,
      and count the cohorts, without extracting anything.
    - ``prognos run STUDY --site SITE.toml --output DIR``: run a saved study on the
      database described in the site file, then write the shareable zip. Supports
      two-phase HPC execution (``--extract-only``, ``--cache-only``), lock-free
      Parquet sharding (``--shard K/N``, ``--storage ledger``, ``--models``),
      worker pools (``--workers``, ``--threads-per-worker``), and explicit
      ``--extensions PKG...``.
    - ``prognos export DIR --output ARCHIVE.zip``: merge Parquet ledger shards in
      ``DIR`` into one small-cell-suppressed shareable zip.
    - ``prognos collect ZIP... --output DIR``: combine the zips returned by sites.

    The site file holds the connection and schema names, in the vocabulary of
    `prognos.connect`. It never leaves the site.

    The site file is TOML with these keys: ``connection`` (a DuckDB file, relative to
    the site file, or a connection URL; required), ``dialect`` (optional SQL dialect
    override: ``duckdb``, ``postgresql``, ``sqlserver``, or ``databricks``),
    ``password_env`` (the name of an environment variable that holds the database password,
    so that it need not be in the file), ``cdm_schema``, ``cohort_schema``,
    ``cohort_table``, ``work_schema``, ``name`` (the database's name in results, the only
    part of the file that is shared; required), ``cohorts`` (a table from the study's
    cohort ids to this database's), ``extensions`` (extension packages this site trusts),
    ``threads`` and ``min_cell_count`` (which may raise the study's minimum, never lower
    it). Any other key is an error.

    ``run`` keeps finished analyses and the extraction cache in ``DIR`` and resumes from
    them; ``DIR/<study>_<database>.zip`` is what goes back to the coordinator. ``check``
    prints one line per check. ``collect`` writes ``DIR/table.csv``, one row per
    analysis or validation, database and metric (the columns of ``StudyResult.table``).
    Errors are printed to stderr without a traceback; progress is logged to stderr. An
    interrupt (Ctrl-C) prints one line saying that the same command resumes the run,
    and exits with code ``130``.

    Args:
        argv: The arguments, without the program name. Defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code: ``0`` on success, ``1`` if any analysis failed, ``2`` for
        an invalid command line or specification, ``130`` when interrupted. A failed
        validation counts as a failed analysis; a failed recalibration of a validation
        that finished counts too.

    Example:
        A site file::

            connection = "postgresql://analyst@dbserver:5432/ehr"
            password_env = "EHR_PASSWORD"
            cdm_schema = "cdm"
            cohort_schema = "results"
            work_schema = "scratch"
            name = "site_a"
            threads = 8

            [cohorts]
            "1001" = 12

        >>> from prognos._cli import main
        >>> main(["check", "gi_bleed_network", "--site", "site.toml"])  # doctest: +SKIP
        0
    """
    try:
        arguments = _parser().parse_args(argv)
    except SystemExit as exit:
        # argparse has printed the usage, version, or error.
        return exit.code if isinstance(exit.code, int) else 2
    handler = ProgressAwareHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("prognos: %(message)s"))
    level = logger.level
    prev_propagate = logger.propagate
    prev_progress = _get_progress_override()
    prior_managed = [h for h in logger.handlers if getattr(h, "_prognos_managed", False)]
    for existing in prior_managed:
        logger.removeHandler(existing)
    logger.addHandler(handler)
    logger.propagate = False
    if getattr(arguments, "verbose", False):
        target_level = logging.DEBUG
    elif getattr(arguments, "quiet", False):
        target_level = logging.WARNING
    elif level != logging.NOTSET:
        target_level = level
    else:
        env_level = _resolve_env_log_level()
        target_level = logging.INFO if env_level is None else env_level
    handler.setLevel(target_level)
    logger.setLevel(target_level)
    changed_progress = bool(getattr(arguments, "no_progress", False))
    if changed_progress:
        _CONTROLLER.set_override(False)
    try:
        try:
            with warnings.catch_warnings():
                # A warning is for the person at the terminal: one line like the log
                # lines, not Python's format with a file path and a line of source.
                warnings.showwarning = _show_warning  # ty: ignore[invalid-assignment]  # typeshed defines showwarning via def
                code: int = arguments.handler(arguments)
        except (SpecError, MissingDependencyError, NotImplementedError) as error:
            write_stderr_line(f"prognos: {error}\n")
            return 2
        except (PrognosError, OSError) as error:
            write_stderr_line(f"prognos: {error}\n")
            return 1
        except KeyboardInterrupt:
            # Ctrl-C. Results are written into staging folders and moved into place
            # when complete, so what is left is either finished or ignored by a rerun.
            write_stderr_line(
                "prognos: Interrupted. Run the same command again to resume: finished "
                "work is kept and the rest is run again.\n"
            )
            return 130
        return code
    finally:
        if changed_progress:
            _CONTROLLER.set_override(prev_progress)
        logger.removeHandler(handler)
        for existing in prior_managed:
            logger.addHandler(existing)
        logger.setLevel(level)
        logger.propagate = prev_propagate
