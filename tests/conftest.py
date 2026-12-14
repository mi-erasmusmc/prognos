"""Shared fixtures: the Eunomia database, R's parity fixtures and the PostgreSQL server."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import json
import os
import re
import shutil
import time
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

# Cap BLAS/OpenMP/Accelerate thread pools inside xdist workers before NumPy/prognos load.
if "PYTEST_XDIST_WORKER" in os.environ:
    for _var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "TORCH_NUM_THREADS",
    ):
        os.environ.setdefault(_var, "1")

import pytest

if importlib.util.find_spec("hypothesis") is not None:
    from hypothesis import settings as _hypothesis_settings

    # Avoid spurious 200 ms deadline flakes from cold imports on contended CI/xdist workers.
    _hypothesis_settings.register_profile("default", deadline=None)
    _hypothesis_settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))

import prognos as pg
from prognos._errors import DatabaseError
from prognos.covariates import Concepts, Covariates, Demographics, Window

FIXTURES = Path(__file__).parent / "fixtures/eunomia-p1a"

POSTGRESQL_VARIABLE = "PROGNOS_TEST_POSTGRESQL"
"""The environment variable with the URI of the PostgreSQL server for tests."""
PG_CDM_SCHEMA = "cdm"
PG_COHORT_SCHEMA = "results"


def _postgresql_skip_reason() -> str | None:
    if not os.environ.get(POSTGRESQL_VARIABLE):
        return (
            f"{POSTGRESQL_VARIABLE} is not set; set it to the URI of a PostgreSQL server "
            "(for example postgresql://prognos:prognos@localhost:5432/prognos) to run the "
            "PostgreSQL tests"
        )
    if importlib.util.find_spec("adbc_driver_postgresql") is None:
        return "the PostgreSQL driver is not installed (uv sync --extra postgresql)"
    return None


def pytest_configure(config: pytest.Config) -> None:
    """Pre-warm the shared Eunomia cache once on the controller before xdist workers spawn."""
    if hasattr(config, "workerinput"):
        return
    if getattr(config.option, "collectonly", False):
        return
    if getattr(config.option, "numprocesses", None) in (None, 0):
        return
    markexpr = (getattr(config.option, "markexpr", "") or "").strip()
    if markexpr == "ohdsi_servers" or (
        re.search(r"\bohdsi_servers\b", markexpr)
        and not re.search(r"\bnot\s*(?:\([^)]*)?\bohdsi_servers\b", markexpr)
    ):
        return
    from prognos._db.eunomia import eunomia_database

    try:
        eunomia_database("GiBleed")
    except DatabaseError:
        pass


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register options controlling slow end-to-end test execution."""
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="run slow end-to-end journey and heavy integration tests",
    )


def _should_run_slow(config: pytest.Config) -> bool:
    """Return whether ``@pytest.mark.slow`` tests should run in this pytest invocation.

    Deterministic across controller and xdist workers for identical CLI args and environment.
    """
    if bool(config.getoption("--runslow", default=False)):
        return True
    if bool(os.environ.get("CI")):
        return True
    markexpr = (getattr(config.option, "markexpr", "") or "").strip()
    if re.search(r"\bslow\b", markexpr) and not re.search(
        r"\bnot\s*(?:\([^)]*)?\bslow\b", markexpr
    ):
        return True
    if bool((getattr(config.option, "keyword", "") or "").strip()):
        return True
    targets = (*getattr(config, "args", ()), *config.invocation_params.args)
    return any("::" in str(arg) for arg in targets)


_OPTIONAL_EXTRA_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cyclops", ("cyclops",)),
    ("cohorts", ("circe",)),
    ("torch", ("torch", "safetensors")),
    ("boosting", ("xgboost",)),
    ("lightgbm", ("lightgbm",)),
    ("plots", ("matplotlib",)),
    ("sklearn", ("sklearn", "skops")),
)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    reason = _postgresql_skip_reason()
    if reason is not None:
        skip = pytest.mark.skip(reason=reason)
        for item in items:
            if "postgresql" in item.keywords:
                item.add_marker(skip)
    for marker, modules in _OPTIONAL_EXTRA_MARKERS:
        missing = [mod for mod in modules if importlib.util.find_spec(mod) is None]
        if missing:
            skip_extra = pytest.mark.skip(
                reason=f"optional extra '{marker}' is not installed (missing {', '.join(missing)})"
            )
            for item in items:
                if marker in item.keywords:
                    item.add_marker(skip_extra)
    if not _should_run_slow(config):
        kept: list[pytest.Item] = []
        deselected: list[pytest.Item] = []
        for item in items:
            if "slow" in item.keywords:
                deselected.append(item)
            else:
                kept.append(item)
        if deselected:
            config.hook.pytest_deselected(items=deselected)
            items[:] = kept


@pytest.fixture(scope="session")
def eunomia_file() -> Path:
    from prognos._db.eunomia import eunomia_database

    try:
        return eunomia_database("GiBleed")
    except DatabaseError as error:
        pytest.skip(f"Eunomia data is not available: {error}")


@pytest.fixture(scope="session")
def _session_cdm(eunomia_file: Path) -> Iterator[pg.CdmDatabase]:
    """Session-scoped Eunomia database shared by read-only tests."""
    database = pg.eunomia()
    if "PYTEST_XDIST_WORKER" in os.environ:
        database._adapter.execute("PRAGMA threads=2")
    try:
        yield database
    finally:
        database.close()


@pytest.fixture
def cdm(_session_cdm: pg.CdmDatabase) -> pg.CdmDatabase:
    """Read-only Eunomia database with a clean statement log per test."""
    _session_cdm._adapter.statements.clear()
    return _session_cdm


@pytest.fixture
def writable_cdm(eunomia_file: Path) -> Iterator[pg.CdmDatabase]:
    """Fresh private Eunomia copy for tests that mutate tables or schemas."""
    database = pg.eunomia()
    try:
        yield database
    finally:
        database.close()


def _apply_no_bootstrap(patch: pytest.MonkeyPatch) -> None:
    """Patch evaluate call sites on ``patch`` so omitted bootstrap_samples defaults to 0."""
    import prognos._analysis.development as dev_module
    import prognos._evaluation as eval_module
    import prognos._validation as val_module

    real_evaluate = eval_module.evaluate

    def fast_evaluate(*args: Any, **kwargs: Any) -> pg.Evaluation:  # noqa: ANN401
        kwargs.setdefault("bootstrap_samples", 0)
        return real_evaluate(*args, **kwargs)

    patch.setattr(eval_module, "evaluate", fast_evaluate)
    patch.setattr(dev_module, "evaluate", fast_evaluate)
    patch.setattr(val_module, "evaluate", fast_evaluate)
    patch.setattr(pg, "evaluate", fast_evaluate)


@contextlib.contextmanager
def no_bootstrap_context() -> Iterator[None]:
    """Default omitted bootstrap_samples to 0 for non-statistical plumbing tests."""
    with pytest.MonkeyPatch.context() as patch:
        _apply_no_bootstrap(patch)
        yield


@pytest.fixture
def no_bootstrap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Opt-in fixture that defaults omitted bootstrap_samples to 0 on pytest's undo stack."""
    _apply_no_bootstrap(monkeypatch)


_EUNOMIA_PROBLEM = pg.Problem(
    target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
)
_EUNOMIA_YEAR_PROBLEM = pg.Problem(
    target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365), name="year"
)
_EUNOMIA_SMALL = Covariates([Demographics(), Concepts(domain="condition", window=Window(-365, -1))])


def _shared_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a temp root shared across xdist workers for this pytest session."""
    base = tmp_path_factory.getbasetemp()
    return base.parent if "PYTEST_XDIST_WORKER" in os.environ else base


def _build_once(root: Path, name: str, builder: Callable[[Path], None]) -> Path:
    """Run ``builder(staging)`` under a cross-process lock once per pytest session."""
    target = root / name
    ready = root / f"{name}.ready"
    if ready.is_file():
        return target
    lock = root / f".{name}.lock"
    deadline = time.monotonic() + 180.0
    while True:
        try:
            lock.mkdir(parents=False)
            break
        except FileExistsError:
            if ready.is_file():
                return target
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for shared fixture lock: {lock}") from None
            time.sleep(0.05)
    try:
        if ready.is_file():
            return target
        staging = root / f".{name}.{os.getpid()}.tmp"
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        try:
            builder(staging)
            staging.rename(target)
            ready.write_text("ok", encoding="utf-8")
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
    finally:
        with contextlib.suppress(OSError):
            lock.rmdir()
    return target


def _cached_development(
    root: Path,
    name: str,
    build: Callable[[], pg.DevelopmentResult],
) -> pg.DevelopmentResult:
    """Build a DevelopmentResult once per pytest session across all xdist workers."""
    built: list[pg.DevelopmentResult] = []

    def _write(staging: Path) -> None:
        result = build()
        result.save(staging)
        built.append(result)

    target = _build_once(root, name, _write)
    return built[0] if built else pg.DevelopmentResult.load(target)


def _cached_text(root: Path, name: str, build: Callable[[], str]) -> str:
    """Build UTF-8 text once per pytest session across all xdist workers."""
    built: list[str] = []

    def _write(staging: Path) -> None:
        text = build()
        staging.mkdir(parents=True, exist_ok=True)
        (staging / "content.txt").write_text(text, encoding="utf-8")
        built.append(text)

    target = _build_once(root, name, _write)
    return built[0] if built else (target / "content.txt").read_text(encoding="utf-8")


def _save_study_result(result: pg.StudyResult, directory: Path) -> None:
    """Serialize a StudyResult (developments, validations, failures, metadata) to ``directory``."""
    from prognos._results import save_validation

    directory.mkdir(parents=True, exist_ok=True)
    for index, development in enumerate(result.developments):
        development.save(directory / f"dev_{index}")
    for index, validation in enumerate(result.validations):
        save_validation(validation, directory / f"val_{index}")
    meta = {
        "name": result._name,
        "identity": result._identity,
        "min_cell_count": result._min_cell_count,
        "n_devs": len(result.developments),
        "val_names": [validation._name for validation in result.validations],
        "failures": [dataclasses.asdict(failure) for failure in result._failures],
    }
    (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _load_study_result(directory: Path) -> pg.StudyResult:
    """Load a StudyResult serialized by :func:`_save_study_result`."""
    from prognos._analysis.runner import _named
    from prognos._analysis.study import _Failure
    from prognos._results import load_validation
    from prognos._validation import assembled

    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    developments = [
        pg.DevelopmentResult.load(directory / f"dev_{index}") for index in range(meta["n_devs"])
    ]
    validations = [
        _named(assembled(load_validation(directory / f"val_{index}")), str(vname))
        for index, vname in enumerate(meta["val_names"])
    ]
    failures = [_Failure(**row) for row in meta.get("failures", ())]
    return pg.StudyResult._create(
        name=meta["name"],
        developments=developments,
        failures=failures,
        validations=validations,
        identity=meta["identity"],
        min_cell_count=meta["min_cell_count"],
    )


def _cached_network_study(
    root: Path,
    name: str,
    build: Callable[[], pg.StudyResult],
) -> pg.StudyResult:
    """Build a StudyResult once per pytest session across all xdist workers."""
    built: list[pg.StudyResult] = []

    def _write(staging: Path) -> None:
        result = build()
        _save_study_result(result, staging)
        built.append(result)

    target = _build_once(root, name, _write)
    return built[0] if built else _load_study_result(target)


@pytest.fixture(scope="session")
def eunomia_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Shared extraction cache directory atomic across xdist workers."""
    folder = _shared_root(tmp_path_factory) / "eunomia_cache"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


@pytest.fixture(scope="session")
def eunomia_development(
    _session_cdm: pg.CdmDatabase,
    eunomia_cache: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> pg.DevelopmentResult:
    """Read-only Journey 1 default development on Eunomia (full bootstrap, shared)."""
    pytest.importorskip("cyclops")

    def _build() -> pg.DevelopmentResult:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pg.develop(_EUNOMIA_PROBLEM, _session_cdm, cache=eunomia_cache)

    return _cached_development(_shared_root(tmp_path_factory), "eunomia_development", _build)


@pytest.fixture(scope="session")
def eunomia_development_v005(
    _session_cdm: pg.CdmDatabase,
    eunomia_cache: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> pg.DevelopmentResult:
    """Read-only default-covariates development with variance=0.05 (full bootstrap, shared)."""
    pytest.importorskip("cyclops")

    def _build() -> pg.DevelopmentResult:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pg.develop(
                _EUNOMIA_PROBLEM,
                _session_cdm,
                estimator=pg.LogisticRegression(variance=0.05),
                cache=eunomia_cache,
            )

    return _cached_development(_shared_root(tmp_path_factory), "eunomia_development_v005", _build)


@pytest.fixture(scope="session")
def eunomia_small_development_seed2(
    _session_cdm: pg.CdmDatabase,
    eunomia_cache: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> pg.DevelopmentResult:
    """Read-only small-covariates development with seed=2 (full bootstrap, shared)."""
    pytest.importorskip("cyclops")

    def _build() -> pg.DevelopmentResult:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pg.develop(
                _EUNOMIA_PROBLEM,
                _session_cdm,
                covariates=_EUNOMIA_SMALL,
                seed=2,
                cache=eunomia_cache,
            )

    return _cached_development(
        _shared_root(tmp_path_factory), "eunomia_small_development_seed2", _build
    )


@pytest.fixture(scope="session")
def eunomia_small_v01_development(
    _session_cdm: pg.CdmDatabase,
    eunomia_cache: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> pg.DevelopmentResult:
    """Read-only small-covariates development with year name and variance=0.1 (shared)."""
    pytest.importorskip("cyclops")

    def _build() -> pg.DevelopmentResult:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pg.develop(
                _EUNOMIA_YEAR_PROBLEM,
                _session_cdm,
                covariates=_EUNOMIA_SMALL,
                estimator=pg.LogisticRegression(variance=0.1),
                cache=eunomia_cache,
            )

    return _cached_development(
        _shared_root(tmp_path_factory), "eunomia_small_v01_development", _build
    )


@pytest.fixture(scope="session")
def eunomia_network_study(
    _session_cdm: pg.CdmDatabase,
    eunomia_small_v01_development: pg.DevelopmentResult,
    tmp_path_factory: pytest.TempPathFactory,
) -> pg.StudyResult:
    """Read-only network study (2 developments + 1 recalibrated validation, shared)."""
    pytest.importorskip("cyclops")

    def _build() -> pg.StudyResult:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = eunomia_small_v01_development.model
            study = pg.Study(
                name="network",
                analyses=[
                    pg.Analysis(
                        problem=_EUNOMIA_YEAR_PROBLEM,
                        covariates=_EUNOMIA_SMALL,
                        estimator=pg.LogisticRegression(variance=v),
                        name=name,
                    )
                    for name, v in (("first", 0.1), ("second", 0.05))
                ],
                validations=[pg.ModelValidation(model=model, recalibrate=True, name="check")],
            )
            return pg.run(study, _session_cdm)

    return _cached_network_study(_shared_root(tmp_path_factory), "eunomia_network_study", _build)


@pytest.fixture(scope="session")
def postgresql_uri(eunomia_file: Path) -> str:
    """The test server's URI, with Eunomia loaded into the schemas cdm and results."""
    reason = _postgresql_skip_reason()
    if reason is not None:
        pytest.skip(reason)
    if "PYTEST_XDIST_WORKER" in os.environ:
        raise pytest.UsageError(
            "PostgreSQL integration tests share one server and must run sequentially; "
            "re-run with `-n 0` (e.g. `uv run pytest -n 0 -m postgresql`)."
        )
    uri = os.environ[POSTGRESQL_VARIABLE]
    from prognos._db.connection import import_postgresql_driver
    from prognos._db.eunomia import copy_to_postgresql

    driver = import_postgresql_driver()
    with driver.connect(uri, autocommit=True) as connection:
        copy_to_postgresql(
            connection,
            cdm_schema=PG_CDM_SCHEMA,
            cohort_schema=PG_COHORT_SCHEMA,
            source=eunomia_file,
        )
    return uri


@pytest.fixture
def pg_cdm(postgresql_uri: str) -> Iterator[pg.CdmDatabase]:
    """Eunomia on the PostgreSQL test server."""
    database = pg.connect(postgresql_uri, cdm_schema=PG_CDM_SCHEMA, cohort_schema=PG_COHORT_SCHEMA)
    try:
        yield database
    finally:
        database.close()
