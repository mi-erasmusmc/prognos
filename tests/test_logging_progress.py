"""Tests for prognos structured logging and interactive terminal progress indicators."""

from __future__ import annotations

import io
import logging
import os
import subprocess
import sys
import time
from collections.abc import Iterator

import pytest

import prognos as pg
from prognos._cohorts.circe import _progress_step_label
from prognos._progress import (
    ENV_LOG,
    ENV_PROGRESS,
    ProgressAwareHandler,
    format_rows,
    is_progress_enabled,
    progress_scope,
    safe_log_count,
    safe_outcome_count,
)
from prognos._sqlopt.circe import execute_plan
from prognos._sqlopt.config import resolve_config
from prognos._sqlopt.executor import CallableExecutor
from prognos._sqlopt.ir import ExecutionPlan, PlanStep
from prognos._sqlopt.profile import SessionProfile


class _FakeTty(io.StringIO):
    """In-memory stream simulating a TTY with a configurable encoding."""

    def __init__(self, *, tty: bool = True, encoding: str = "utf-8") -> None:
        super().__init__()
        self._tty = tty
        self._encoding = encoding

    def isatty(self) -> bool:
        return self._tty

    @property
    def encoding(self) -> str:
        return self._encoding


@pytest.fixture
def restore_logging_and_progress() -> Iterator[None]:
    """Snapshot and restore logger handlers, level, propagate flag, and progress override."""
    pkg_logger = logging.getLogger("prognos")
    prev_handlers = list(pkg_logger.handlers)
    prev_level = pkg_logger.level
    prev_propagate = pkg_logger.propagate
    pg.configure(progress="auto", optimize_sql="auto")
    try:
        yield
    finally:
        pg.configure(progress="auto", optimize_sql="auto")
        for handler in list(pkg_logger.handlers):
            pkg_logger.removeHandler(handler)
        for handler in prev_handlers:
            pkg_logger.addHandler(handler)
        pkg_logger.setLevel(prev_level)
        pkg_logger.propagate = prev_propagate


def test_default_import_attaches_only_null_handler() -> None:
    env = {k: v for k, v in os.environ.items() if k != ENV_LOG}
    code = (
        "import logging, prognos; "
        "lg = logging.getLogger('prognos'); "
        "types = [type(h).__name__ for h in lg.handlers]; "
        "print(types, lg.propagate, len(logging.getLogger().handlers))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert out.stdout.strip() == "['NullHandler'] True 0"


def test_env_prognos_log_enables_logging_on_import() -> None:
    env = dict(os.environ)
    env[ENV_LOG] = "INFO"
    code = (
        "import logging, prognos; "
        "lg = logging.getLogger('prognos'); "
        "managed = [type(h).__name__ for h in lg.handlers "
        "if getattr(h, '_prognos_managed', False)]; "
        "print(managed, lg.level, lg.propagate, len(logging.getLogger().handlers))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert out.stdout.strip() == f"['ProgressAwareHandler'] {logging.INFO} False 0"


def test_enable_logging_scoped_idempotent_and_validated(
    restore_logging_and_progress: None,
) -> None:
    del restore_logging_and_progress
    buf1 = io.StringIO()
    pg.configure(log_level="INFO", stream=buf1)
    logger = logging.getLogger("prognos")
    assert logger.level == logging.INFO
    assert logger.propagate is False

    # Unrelated third-party logger stays completely silent.
    logging.getLogger("databricks.sql").info("HTTP 200 noise")
    logger.info("Stage ready")
    assert "Stage ready" in buf1.getvalue()
    assert "HTTP 200 noise" not in buf1.getvalue()

    # Repeated call updates handler in place without duplicating handlers.
    buf2 = io.StringIO()
    pg.configure(log_level=logging.DEBUG, stream=buf2)
    managed = [h for h in logger.handlers if getattr(h, "_prognos_managed", False)]
    assert len(managed) == 1
    assert isinstance(managed[0], ProgressAwareHandler)
    logger.debug("SQL detail")
    assert "SQL detail" in buf2.getvalue()
    assert "SQL detail" not in buf1.getvalue()

    # log_level="OFF" disables managed logging cleanly.
    pg.configure(log_level="OFF")
    assert not [h for h in logger.handlers if getattr(h, "_prognos_managed", False)]

    with pytest.raises(pg.SpecError):
        pg.configure(log_level="VERBOSE")
    with pytest.raises(pg.SpecError):
        pg.configure(log_level=True)
    with pytest.raises(pg.SpecError):
        pg.configure(log_level="INFO", propagate="yes")  # type: ignore[arg-type]


def test_progress_auto_detection_and_overrides(
    monkeypatch: pytest.MonkeyPatch, restore_logging_and_progress: None
) -> None:
    del restore_logging_and_progress
    tty = _FakeTty(tty=True)
    non_tty = _FakeTty(tty=False)

    monkeypatch.delenv(ENV_PROGRESS, raising=False)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    assert is_progress_enabled(tty) is True
    assert is_progress_enabled(non_tty) is False

    monkeypatch.setenv("CI", "true")
    assert is_progress_enabled(tty) is False
    monkeypatch.delenv("CI")

    monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/test_logging_progress.py::test")
    assert is_progress_enabled(tty) is False
    monkeypatch.delenv("PYTEST_CURRENT_TEST")

    monkeypatch.setenv("TERM", "dumb")
    assert is_progress_enabled(tty) is False
    monkeypatch.setenv("TERM", "xterm-256color")

    monkeypatch.setenv(ENV_PROGRESS, "off")
    assert is_progress_enabled(tty) is False

    monkeypatch.setenv(ENV_PROGRESS, "on")
    assert is_progress_enabled(non_tty) is True

    pg.configure(progress=False)
    assert is_progress_enabled(tty) is False
    assert is_progress_enabled(non_tty) is False

    pg.configure(progress=True)
    assert is_progress_enabled(non_tty) is True

    pg.configure(progress="auto")
    assert is_progress_enabled(non_tty) is True  # PROGNOS_PROGRESS=on still applies

    with pytest.raises(pg.SpecError):
        pg.configure(progress="on")  # type: ignore[arg-type]


def test_progress_scope_delay_avoids_flicker_for_fast_stages(
    restore_logging_and_progress: None,
) -> None:
    del restore_logging_and_progress
    tty = _FakeTty(tty=True)
    pg.configure(progress=True)
    with progress_scope("Quick step", stream=tty, delay=5.0, tick_interval=0.05) as scope:
        assert scope.active is True
        scope.update("Still quick")
    assert tty.getvalue() == ""


def test_progress_scope_renders_updates_ascii_fallback_and_clears(
    restore_logging_and_progress: None,
) -> None:
    del restore_logging_and_progress
    pg.configure(progress=True)

    # UTF-8 TTY uses Braille spinner, animates, supports nesting, and clears cleanly.
    utf_tty = _FakeTty(tty=True, encoding="utf-8")
    with progress_scope("Outer stage", stream=utf_tty, delay=0.0, tick_interval=0.02) as outer:
        time.sleep(0.05)
        with progress_scope("Inner stage", stream=utf_tty) as inner:
            time.sleep(0.06)
            inner.update("Inner updated")
            time.sleep(0.05)
        outer.update("Back to outer")
        time.sleep(0.05)
    rendered = utf_tty.getvalue()
    assert "Outer stage" in rendered
    assert "Inner stage" in rendered
    assert "Inner updated" in rendered
    assert "Back to outer" in rendered
    assert any(ch in rendered for ch in "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏")
    assert rendered.endswith("\r")

    # Non-UTF-8 (e.g. legacy Windows cp1252) falls back to ASCII spinner.
    ascii_tty = _FakeTty(tty=True, encoding="cp1252")
    with progress_scope("Windows stage", stream=ascii_tty, delay=0.0, tick_interval=0.02):
        time.sleep(0.05)
    ascii_out = ascii_tty.getvalue()
    assert "Windows stage" in ascii_out
    assert not any(ch in ascii_out for ch in "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏")
    assert any(f"\r{ch} Windows stage" in ascii_out for ch in "|/-\\")
    assert ascii_out.endswith("\r")

    # Line is cleared even when an exception interrupts the scope.
    err_tty = _FakeTty(tty=True, encoding="utf-8")
    with pytest.raises(RuntimeError, match="boom"):
        with progress_scope("Failing stage", stream=err_tty, delay=0.0, tick_interval=0.02):
            raise RuntimeError("boom")
    assert err_tty.getvalue().endswith("\r")


def test_progress_and_logging_interleave_cleanly(restore_logging_and_progress: None) -> None:
    del restore_logging_and_progress
    tty = _FakeTty(tty=True, encoding="utf-8")
    pg.configure(progress=True, log_level="INFO", stream=tty)
    logger = logging.getLogger("prognos")
    with progress_scope("Working", stream=tty, delay=0.0, tick_interval=0.05):
        logger.info("Milestone reached")
    output = tty.getvalue()
    # Log line must start on a cleared carriage-returned line (never mid-spinner text).
    lines = [segment for segment in output.split("\r") if "Milestone reached" in segment]
    assert len(lines) == 1
    assert not lines[0].lstrip().startswith(("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"))
    assert lines[0].endswith("\n")


def test_safe_log_count_and_formatting() -> None:
    assert safe_log_count(0) == "0"
    for small in (1, 2, 3, 4):
        assert safe_log_count(small) == "fewer than 5"
    assert safe_log_count(5) == "5"
    assert safe_log_count(113_947) == "113,947"

    assert safe_outcome_count(100, 0) == "0"
    assert safe_outcome_count(100, 3) == "a suppressed number of"
    assert safe_outcome_count(100, 98) == "a suppressed number of"
    assert safe_outcome_count(100, 20) == "20"
    assert safe_outcome_count(113_947, 5_000) == "5,000"

    assert format_rows(420) == "420"
    assert format_rows(9_999) == "9,999"
    assert format_rows(25_400) == "25k"
    assert format_rows(14_820_000) == "14.8M"


def test_progress_step_label_humanizes_raw_and_optimized_circe_steps() -> None:
    assert (
        _progress_step_label(
            "CREATE TABLE `main`.`work`.pg12ab34qualified_events USING DELTA AS SELECT 1",
            "raw:4",
            dialect="databricks",
            session_id="pg12ab34",
        )
        == "qualified_events"
    )
    assert (
        _progress_step_label(
            "INSERT INTO `main`.`work`.`pgsc_deadbeef_cohort` SELECT 1",
            "stmt:6",
            dialect="databricks",
            session_id="pg12ab34",
        )
        == "insert cohort"
    )
    assert (
        _progress_step_label(
            "DROP VIEW IF EXISTS `pg12ab34final_cohort`",
            "stmt:11",
            dialect="databricks",
            session_id="pg12ab34",
        )
        == "cleanup final_cohort"
    )
    assert (
        _progress_step_label(
            'CREATE UNLOGGED TABLE "work"."pso_a1b2c3d4_included_events" AS SELECT 1',
            "create:included_events",
            dialect="postgresql",
            session_id=None,
        )
        == "included_events"
    )
    assert (
        _progress_step_label(
            "SET LOCAL work_mem = '64MB'",
            "raw:0",
            dialect="postgresql",
            session_id=None,
        )
        == ""
    )


def test_execute_plan_on_step_callback() -> None:
    seen: list[tuple[int, int, str, str, bool]] = []

    def _exec(sql: str) -> None:
        if "FAIL" in sql:
            raise RuntimeError("best effort failure")

    plan = ExecutionPlan(
        dialect="duckdb",
        steps=(
            PlanStep(label="step_a", sql="SELECT 1", kind="execute_sql"),
            PlanStep(label="step_b", sql="FAIL", kind="execute_sql", best_effort=True),
            PlanStep(label="step_c", sql="SELECT 2", kind="execute_sql"),
        ),
    )
    profile = SessionProfile(dialect="duckdb", owns_connection=True, probed=False)
    report = execute_plan(
        CallableExecutor("duckdb", _exec, lambda _sql: ()),
        plan,
        profile=profile,
        config=resolve_config(False),
        on_step=lambda i, total, label, phase, dt: seen.append(
            (i, total, label, phase, dt is not None)
        ),
    )
    assert len(report.step_timings) == 3
    assert seen == [
        (0, 3, "step_a", "start", False),
        (0, 3, "step_a", "done", True),
        (1, 3, "step_b", "start", False),
        (1, 3, "step_b", "done", True),
        (2, 3, "step_c", "start", False),
        (2, 3, "step_c", "done", True),
    ]


@pytest.mark.cyclops
def test_end_to_end_extract_and_fit_logs_stages_without_patient_ids(
    caplog: pytest.LogCaptureFixture, cdm: pg.CdmDatabase
) -> None:
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )
    with caplog.at_level(logging.INFO, logger="prognos"):
        data = pg.extract(problem, cdm, covariates=pg.Covariates.default())
        partition = pg.split(data, pg.Split(test_fraction=0.25, folds=2), seed=0)
        pg.fit(
            pg.LogisticRegression(variance=0.1),
            data,
            partition,
            seed=0,
        )

    messages = [record.getMessage() for record in caplog.records if record.levelno == logging.INFO]
    joined = "\n".join(messages)
    assert "Prepared cohorts:" in joined
    assert "Fetched " in joined and "target cohort rows" in joined
    assert "Labelled population:" in joined
    assert "Covariates [1/" in joined
    assert "Sorted " in joined
    assert "Extraction complete:" in joined
    assert "Fitting LogisticRegression on " in joined
    assert "Cross-validating LogisticRegression finished" in joined
    assert "Fitted LogisticRegression on " in joined

    # Never log patient identifiers or patient-level dates.
    assert "person_id" not in joined
    sample_dates = {str(d) for d in data.population.column("index_date").to_pylist()[:5]}
    for dt_str in sample_dates:
        assert dt_str not in joined
