"""Wave 3 UX & API tests: interactive console, HTML cards, progress, logging, and CLI."""

from __future__ import annotations

import io
import json
import logging
import sys
import time
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from scipy.sparse import csr_matrix

import prognos as pg
import prognos._analysis as analysis_module
from prognos._cli import main as cli_main
from prognos._data import Attrition, AttritionStep
from prognos._evaluation import MetricValue
from prognos._progress import (
    ENV_LOG,
    _configure_package_logging,
    _get_progress_override,
    _supports_unicode,
    progress_scope,
    write_stderr_line,
)
from prognos._progress import warn as progress_warn
from prognos._sqlopt.circe import execute_plan
from prognos._sqlopt.config import resolve_config
from prognos._sqlopt.executor import CallableExecutor
from prognos._sqlopt.ir import ExecutionPlan, PlanStep
from prognos._sqlopt.profile import SessionProfile
from prognos.covariates import (
    CohortPresence,
    ConceptCounts,
    Concepts,
    Covariates,
    Demographics,
    Events,
    MeasurementValues,
    RiskScore,
    Window,
)


class _FakeTty(io.StringIO):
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


def _synthetic_data(n: int = 120, *, n_outcomes: int = 30, seed: int = 0) -> pg.PredictionData:
    rng = np.random.default_rng(seed)
    X_dense = rng.normal(size=(n, 4))
    score = 1.5 * X_dense[:, 0] - 0.8 * X_dense[:, 1] + rng.normal(scale=0.5, size=n)
    order = np.argsort(score)
    y = np.zeros(n, dtype=bool)
    y[order[-n_outcomes:]] = True
    X = csr_matrix(X_dense)
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(2),
        time_at_risk=pg.TimeAtRisk(1, 365),
        name="synthetic_problem",
    )
    return pg.PredictionData.from_csr(
        X,
        outcome=y,
        covariate_names=["x0", "x1", "x2", "x3"],
        problem=problem,
    )


# --- P0-18: Clean __repr__ and Cohort Circe JSON summary -------------------------------------


def test_cohort_repr_summarizes_circe_json_and_preserves_plain_repr() -> None:
    plain = pg.Cohort(1, name="Celecoxib new users")
    assert repr(plain) == "Cohort(id=1, name='Celecoxib new users', definition=None)"

    big_payload = json.dumps({"PrimaryCriteria": {"CriteriaList": [{"x": "a" * 5000}]}})
    circe = pg.Cohort(id=42, name="big_cohort", definition=big_payload)
    r = repr(circe)
    assert "definition=<Circe JSON," in r
    assert "chars>" in r
    assert "aaaa" not in r
    assert len(r) < 160


@pytest.mark.cyclops
def test_core_artifacts_have_clean_count_free_repr() -> None:
    data = _synthetic_data(120, n_outcomes=30)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = pg.develop(
            data.problem,
            data,
            estimator=pg.LogisticRegression(variance=0.1),
            split=pg.Split(test_fraction=0.25, folds=2),
            seed=0,
        )

    assert "object at 0x" not in repr(result)
    assert repr(result).startswith("DevelopmentResult(")
    assert "30" not in repr(result) and "120" not in repr(result)

    assert "object at 0x" not in repr(result.model)
    assert repr(result.model).startswith("Model(")
    assert "30" not in repr(result.model) and "120" not in repr(result.model)

    assert "object at 0x" not in repr(result.attrition)
    assert repr(result.attrition) == f"Attrition(steps={len(result.attrition.steps)})"

    dev_summary_repr = repr(result.model.development)
    assert dev_summary_repr.startswith("DevelopmentSummary(")
    assert "pyarrow.Table" not in dev_summary_repr


# --- P1-8: Complete __str__, structured _repr_html_, and summary fixes -----------------------


@pytest.mark.cyclops
def test_all_artifacts_render_clean_str_and_html(eunomia_file: Path) -> None:
    data = _synthetic_data(120, n_outcomes=30)
    partition = pg.split(data, pg.Split(test_fraction=0.25, folds=2), seed=0)

    assert "synthetic_problem" in str(data) and "entries" in str(data)
    assert "CovariateData:" in str(data.covariate_data)
    assert "<table>" in data.covariate_data._repr_html_()
    assert "Partition:" in str(partition) and "2 folds" in str(partition)
    assert "<table>" in partition._repr_html_()

    with pg.connect(eunomia_file, name="eunomia_test") as cdm:
        assert "eunomia_test" in str(cdm) and "open" in str(cdm)
        assert "<table>" in cdm._repr_html_()
    assert "closed" in str(cdm)

    covs = Covariates(
        [
            Demographics(age="years", sex=True),
            Concepts(domain="condition", window=Window(-365, -1), ancestors=True),
            ConceptCounts(domain="drug", window=Window(-30, -1)),
            MeasurementValues(window=Window(-180, -1), aggregate="mean", as_range_groups=True),
            RiskScore(score="charlson"),
            CohortPresence(cohorts=[pg.Cohort(1)], window=Window(-365, -1)),
            Events(domains=["condition", "drug"], window=Window(-90, -1)),
        ],
        exclude_concepts=[12345],
    )
    assert "Covariates: 7 analyses" in str(covs) and "Excluded concepts: 1" in str(covs)
    assert "<table>" in covs._repr_html_()

    analysis = pg.Analysis(problem=data.problem, covariates=covs, name="main_model")
    assert "main_model" in str(analysis) and "<table>" in analysis._repr_html_()

    study = pg.Study(name="my_study", analyses=[analysis], description="test study")
    assert "my_study" in str(study) and "test study" in str(study)
    assert "<table>" in study._repr_html_()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = pg.develop(
            data.problem,
            data,
            estimator=pg.LogisticRegression(variance=0.1),
            split=pg.Split(test_fraction=0.25, folds=2),
            seed=0,
        )

    preds = result.predictions["test"]
    assert "Label: test" in str(preds) and "<table>" in preds._repr_html_()

    # Structured HTML cards (no <pre> dumps) on DevelopmentResult, ValidationResult, Recalibration.
    dev_html = result._repr_html_()
    assert "<table>" in dev_html and "<pre>" not in dev_html

    val = pg.validate(result.model, data)
    val_html = val._repr_html_()
    assert "<table>" in val_html and "<pre>" not in val_html

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        recal = pg.recalibrate(val, method="intercept", folds=2)
    recal_html = recal._repr_html_()
    assert "<table>" in recal_html and "<pre>" not in recal_html


@pytest.mark.cyclops
def test_metric_value_str_and_evaluation_ci_column_and_alignment() -> None:
    mv_ci = MetricValue(metric="auroc", value=0.7824, lower=0.7412, upper=0.8234)
    assert str(mv_ci) == "auroc: 0.782 (0.741 to 0.823)"

    mv_surv = MetricValue(
        metric="auc_at_horizon", value=0.71, lower=None, upper=None, horizon=365, subgroup="sex=F"
    )
    assert str(mv_surv) == "auc_at_horizon @ day 365 [sex=F]: 0.710"

    mv_missing = MetricValue(
        metric="calibration_slope", value=None, lower=None, upper=None, reason="constant risks"
    )
    assert str(mv_missing) == "calibration_slope: missing (constant risks)"

    # Evaluation with bootstrap_samples=0 omits blank CI column in both str and HTML.
    data = _synthetic_data(120, n_outcomes=30)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pg.develop(
            data.problem,
            data,
            estimator=pg.LogisticRegression(variance=0.1),
            split=pg.Split(test_fraction=0.25, folds=2),
            seed=0,
        )
    train_eval = res.evaluation["train"]
    assert "CI" not in str(train_eval)
    assert "CI" not in train_eval._repr_html_()

    # Missing metric reasons under bootstrap_samples=0 show "note" header, never "95% CI".
    const_model = pg.Model.from_coefficients(
        problem=data.problem,
        covariates=data.covariates,
        coefficients={},
        intercept=-1.0,
    )
    const_preds = pg.predict(const_model, data, label="validation")
    const_eval = pg.evaluate(const_preds, bootstrap_samples=0, subgroups=())
    assert "note" in str(const_eval) and "95% CI" not in str(const_eval)
    assert "<th>note</th>" in const_eval._repr_html_() and "95% CI" not in const_eval._repr_html_()

    # Suppressed evaluation aligns cleanly without overflowing {b:>8}.
    small_data = _synthetic_data(60, n_outcomes=3)
    small_preds = pg.predict(res.model, small_data, label="validation")
    suppressed_eval = pg.evaluate(small_preds, bootstrap_samples=0, subgroups=())
    text = str(suppressed_eval)
    assert "CI" not in text
    assert "suppressed" in text
    header_line = next(ln for ln in text.splitlines() if "metric" in ln and "value" in ln)
    auroc_line = next(ln for ln in text.splitlines() if ln.strip().startswith("auroc"))
    assert header_line.index("value") + len("value") == auroc_line.index("suppressed") + len(
        "suppressed"
    )


def test_diagnostics_title_distinguishes_study_check_from_design_diagnostics(
    cdm: pg.CdmDatabase,
) -> None:
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    study = pg.Study(
        name="gi_study",
        analyses=[pg.Analysis(problem=problem, covariates=Covariates([Demographics()]))],
    )
    checked = pg.check(study, cdm)
    assert str(checked).startswith("Study check (gi_study):")
    assert "Study check (gi_study):" in checked._repr_html_()

    data = _synthetic_data(100, n_outcomes=25)
    design = pg.diagnose(data)
    assert str(design).startswith("Design diagnostics:")


@pytest.mark.cyclops
def test_study_result_omits_empty_table_and_uses_dynamic_ci_header() -> None:
    # All failed: no empty <table> in _repr_html_().
    from prognos._analysis.study import _Failure

    failed_only = pg.StudyResult._create(
        name="all_failed",
        developments=[],
        validations=[],
        failures=[
            _Failure(
                analysis="a1",
                database="db1",
                stage="extract",
                error="CohortError",
                message="empty",
            )
        ],
    )
    html_out = failed_only._repr_html_()
    assert "<table>" not in html_out
    assert "<ul>" in html_out and "CohortError" in html_out

    # Custom 90% confidence level: header reflects 90% CI, not hardcoded 95% CI.
    data = _synthetic_data(120, n_outcomes=30)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pg.fit(
            pg.LogisticRegression(variance=0.1),
            data,
            pg.split(data, pg.Split(test_fraction=0.25, folds=2), seed=0),
            seed=0,
        )
    preds = pg.predict(model, data, label="validation")
    eval_90 = pg.evaluate(preds, confidence_level=0.90, bootstrap_samples=15, subgroups=())
    val_90 = pg.ValidationResult._create(
        model=model,
        problem=data.problem,
        evaluation=eval_90,
        coverage=pa.table(
            {"covariate_id": [], "name": [], "status": [], "smd": []},
            schema=pa.schema(
                [
                    ("covariate_id", pa.int64()),
                    ("name", pa.string()),
                    ("status", pa.string()),
                    ("smd", pa.float64()),
                ]
            ),
        ),
        diagnostics=pg.diagnose(data),
        attrition=Attrition._create(
            [
                AttritionStep(
                    step="start",
                    description="start",
                    entries=120,
                    persons=120,
                    outcomes=30,
                    removed_entries=0,
                    removed_persons=0,
                )
            ]
        ),
        source=None,
        same_source_as_development=False,
        predictions=preds,
        data=data,
        recalibration=None,
        name="v90",
        provenance=model.provenance,
    )
    sr_90 = pg.StudyResult._create(name="ci90", developments=[], validations=[val_90], failures=[])
    assert "90% CI" in str(sr_90) and "95% CI" not in str(sr_90)
    assert "90% CI" in sr_90._repr_html_() and "95% CI" not in sr_90._repr_html_()

    # Zero bootstraps: CI column omitted completely.
    eval_0 = pg.evaluate(preds, bootstrap_samples=0, subgroups=())
    val_0 = pg.ValidationResult._create(
        model=model,
        problem=data.problem,
        evaluation=eval_0,
        coverage=val_90.coverage,
        diagnostics=val_90.diagnostics,
        attrition=val_90.attrition,
        source=None,
        same_source_as_development=False,
        predictions=preds,
        data=data,
        recalibration=None,
        name="v0",
        provenance=model.provenance,
    )
    sr_0 = pg.StudyResult._create(name="ci0", developments=[], validations=[val_0], failures=[])
    assert "CI" not in str(sr_0)
    assert "CI" not in sr_0._repr_html_()


# --- P0-19 & P1-9: Progress, warnings, and platform hardening --------------------------------


def test_progress_disable_stops_active_spinner_and_warnings_do_not_corrupt(
    restore_logging_and_progress: None,
) -> None:
    del restore_logging_and_progress
    tty = _FakeTty(tty=True, encoding="utf-8")
    pg.configure(progress=True)
    with progress_scope("Long task", stream=tty, delay=0.0, tick_interval=0.02):
        time.sleep(0.05)
        pg.configure(progress=False)
        pos_after_disable = len(tty.getvalue())
        time.sleep(0.08)
        # Ticker must NOT revive the spinner after progress=False.
        assert len(tty.getvalue()) == pos_after_disable

    # write_stderr_line clears spinner, prints clean line, and restores spinner.
    tty2 = _FakeTty(tty=True, encoding="utf-8")
    pg.configure(progress=True)
    with progress_scope("Running", stream=tty2, delay=0.0, tick_interval=0.05):
        write_stderr_line("prognos: warning: check me\n", stream=tty2)
    out = tty2.getvalue()
    matching = [seg for seg in out.split("\r") if "prognos: warning: check me" in seg]
    assert len(matching) == 1
    assert matching[0] == "prognos: warning: check me\n"

    # progress_warn clears active spinner while emitting Python warnings.
    tty3 = _FakeTty(tty=True, encoding="utf-8")
    with progress_scope("Extracting", stream=tty3, delay=0.0, tick_interval=0.05):
        with pytest.warns(UserWarning, match="clean warning"):
            progress_warn("clean warning", stacklevel=1)


def test_progress_sanitizes_newlines_does_not_throttle_after_log_and_handles_closed_stream(
    restore_logging_and_progress: None,
) -> None:
    del restore_logging_and_progress
    tty = _FakeTty(tty=True, encoding="utf-8")
    pg.configure(progress=True, log_level="INFO", stream=tty)
    lg = logging.getLogger("prognos")

    with progress_scope("Line1\nLine2\tTab\rCR", stream=tty, delay=0.0, tick_interval=0.5) as prog:
        lg.info("Log line")
        # Immediately update right after log emission — redraw_locked must not throttle update!
        prog.update("Immediately updated")

    rendered = tty.getvalue()
    assert "Line1 Line2 Tab CR" in rendered
    assert "Immediately updated" in rendered

    # Closed stream never raises ValueError/OSError.
    closed_tty = _FakeTty(tty=True, encoding="utf-8")
    with progress_scope("About to close", stream=closed_tty, delay=0.0, tick_interval=0.02) as p:
        closed_tty.close()
        p.update("After close")


def test_progress_windows_legacy_console_uses_ascii_and_invalid_prognos_log_warns(
    monkeypatch: pytest.MonkeyPatch, restore_logging_and_progress: None
) -> None:
    del restore_logging_and_progress

    class _RealFdStream(io.StringIO):
        encoding = "utf-8"

        def fileno(self) -> int:
            return 2

    stream = _RealFdStream()
    monkeypatch.setattr(sys, "platform", "win32")
    for var in ("WT_SESSION", "TERM_PROGRAM", "ANSICON", "ConEmuANSI"):
        monkeypatch.delenv(var, raising=False)
    assert _supports_unicode(stream) is False

    monkeypatch.setenv("WT_SESSION", "1")
    assert _supports_unicode(stream) is True

    # Unrecognized PROGNOS_LOG emits a helpful warning.
    monkeypatch.setenv(ENV_LOG, "INF0_TYPO")
    with pytest.warns(UserWarning, match="Unrecognized PROGNOS_LOG"):
        _configure_package_logging()


# --- P0-20: CLI flags, PROGNOS_LOG honoring, propagate isolation, and OSError handling -------


def test_cli_version_flags_quiet_verbose_no_resume_no_progress_and_propagate(
    tmp_path: Path,
    eunomia_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    restore_logging_and_progress: None,
) -> None:
    del restore_logging_and_progress
    assert cli_main(["--version"]) == 0
    assert f"prognos {pg.__version__}" in capsys.readouterr().out

    problem = pg.Problem(
        target=pg.Cohort(1001), outcome=pg.Cohort(1003), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    study = pg.Study(
        name="cli_test",
        analyses=[pg.Analysis(problem=problem, covariates=Covariates([Demographics()]))],
    )
    study_dir = tmp_path / "study"
    study.save(study_dir)
    site = tmp_path / "site.toml"
    site.write_text(
        f'connection = {json.dumps(str(eunomia_file))}\nname = "site_a"\n'
        'extensions = ["json"]\n[cohorts]\n"1001" = 1\n"1003" = 3\n',
        encoding="utf-8",
    )

    # -q silences INFO logs; works both before and after subcommand.
    assert cli_main(["-q", "check", str(study_dir), "--site", str(site)]) == 0
    out, err = capsys.readouterr()
    assert "Study check (cli_test):" in out
    assert "Checked study" not in err

    assert cli_main(["check", str(study_dir), "--site", str(site), "-q"]) == 0
    assert "Checked study" not in capsys.readouterr().err

    # PROGNOS_LOG=WARNING is respected (not overridden to INFO).
    monkeypatch.setenv(ENV_LOG, "WARNING")
    assert cli_main(["check", str(study_dir), "--site", str(site)]) == 0
    assert "Checked study" not in capsys.readouterr().err
    monkeypatch.delenv(ENV_LOG, raising=False)

    # -v turns on DEBUG logs.
    assert cli_main(["check", str(study_dir), "--site", str(site), "-v"]) == 0
    assert "SELECT" in capsys.readouterr().err

    # Root logger handler must not receive duplicate lines (logger.propagate = False during CLI).
    root_buf = io.StringIO()
    root_handler = logging.StreamHandler(root_buf)
    root_logger = logging.getLogger()
    root_logger.addHandler(root_handler)
    try:
        assert cli_main(["check", str(study_dir), "--site", str(site)]) == 0
        assert root_buf.getvalue() == ""
    finally:
        root_logger.removeHandler(root_handler)

    # --no-resume and --no-progress forward properly and restore progress override.
    seen: dict[str, Any] = {}

    def fake_run(s: pg.Study, cdm: pg.CdmDatabase, **kwargs: object) -> analysis_module.StudyResult:
        seen.update(kwargs, progress_override=_get_progress_override())
        return analysis_module.StudyResult._create(name=s.name, developments=[], failures=[])

    monkeypatch.setattr(analysis_module, "run", fake_run)
    prev_override = _get_progress_override()
    assert (
        cli_main(
            [
                "run",
                str(study_dir),
                "--site",
                str(site),
                "--output",
                str(tmp_path / "out"),
                "--no-resume",
                "--no-progress",
            ]
        )
        == 0
    )
    assert seen["resume"] is False
    assert seen["progress_override"] is False
    assert _get_progress_override() == prev_override

    # check forwards site.extensions to _analysis.check.
    checked_kwargs: dict[str, Any] = {}
    orig_check = analysis_module.check

    def spy_check(s: pg.Study, cdm: pg.CdmDatabase, **kwargs: Any) -> pg.Diagnostics:  # noqa: ANN401
        checked_kwargs.update(kwargs)
        return orig_check(s, cdm, **kwargs)

    monkeypatch.setattr(analysis_module, "check", spy_check)
    assert cli_main(["check", str(study_dir), "--site", str(site)]) == 0
    assert checked_kwargs["extensions"] == ("json",)

    # collect pluralizes "1 file" cleanly and OSError exits 1 without traceback.
    def fake_collect(zips: object) -> analysis_module.StudyResult:
        return analysis_module.StudyResult._create(name="c", developments=[], failures=[])

    monkeypatch.setattr(analysis_module, "collect", fake_collect)
    assert cli_main(["collect", "only.zip", "--output", str(tmp_path / "comb")]) == 0
    assert "Combined 1 file into" in capsys.readouterr().err

    def boom_collect(zips: object) -> analysis_module.StudyResult:
        raise PermissionError("disk full")

    monkeypatch.setattr(analysis_module, "collect", boom_collect)
    assert cli_main(["collect", "only.zip", "--output", str(tmp_path / "comb2")]) == 1
    err = capsys.readouterr().err
    assert "disk full" in err and "Traceback" not in err


# --- P1-10: Stage logging, sqlopt DEBUG demotion, and stacklevel fixes -----------------------


def test_sqlopt_summary_logged_at_debug_not_info(caplog: pytest.LogCaptureFixture) -> None:
    plan = ExecutionPlan(
        dialect="duckdb",
        steps=(PlanStep(kind="execute_sql", sql="SELECT 1", label="step_a"),),
        applied_passes=("test_pass",),
    )
    executor = CallableExecutor("duckdb", lambda _sql: None, lambda _sql: ())
    profile = SessionProfile(dialect="duckdb", owns_connection=True, probed=False)
    cfg = resolve_config(True)

    with caplog.at_level(logging.DEBUG, logger="prognos"):
        execute_plan(executor, plan, profile=profile, config=cfg)

    info_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    debug_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert not any("sqlopt (" in m for m in info_msgs)
    assert any("sqlopt (" in m for m in debug_msgs)


@pytest.mark.cyclops
def test_develop_validate_recalibrate_evaluate_and_run_emit_info_logs(
    caplog: pytest.LogCaptureFixture, cdm: pg.CdmDatabase
) -> None:
    data = _synthetic_data(120, n_outcomes=30)
    with caplog.at_level(logging.INFO, logger="prognos"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dev = pg.develop(
            data.problem,
            data,
            estimator=pg.LogisticRegression(variance=0.1),
            split=pg.Split(test_fraction=0.25, folds=2),
            seed=0,
        )
        val = pg.validate(dev.model, data)
        pg.recalibrate(val, method="intercept", folds=2)
        pg.evaluate(val.predictions, bootstrap_samples=5, subgroups=())

    info_text = "\n".join(r.getMessage() for r in caplog.records if r.levelno == logging.INFO)
    assert "Developed " in info_text
    assert "Validated " in info_text
    assert "Recalibrated " in info_text
    assert "Evaluated " in info_text

    # Study failure logs at WARNING level (not INFO) and uses "in %.1fs" format.
    caplog.clear()
    bad_study = pg.Study(
        name="warn_study",
        analyses=[
            pg.Analysis(
                problem=pg.Problem(
                    target=pg.Cohort(999999),
                    outcome=pg.Cohort(3),
                    time_at_risk=pg.TimeAtRisk(1, 365),
                ),
                covariates=Covariates([Demographics()]),
                name="missing_target",
            )
        ],
    )
    with caplog.at_level(logging.INFO, logger="prognos"):
        pg.run(bad_study, cdm)
    warn_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("Analysis missing_target failed" in m for m in warn_msgs)
    assert any("Running study warn_study" in r.getMessage() for r in caplog.records)


@pytest.mark.cyclops
def test_recalibrate_warning_stacklevel_points_to_caller() -> None:
    data = _synthetic_data(120, n_outcomes=25)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pg.fit(
            pg.LogisticRegression(variance=0.1),
            data,
            pg.split(data, pg.Split(test_fraction=0.25, folds=2), seed=0),
            seed=0,
        )
        val = pg.validate(model, data)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pg.recalibrate(val, method="slope", folds=2)

    slope_warnings = [w for w in caught if "method='slope'" in str(w.message)]
    assert slope_warnings
    assert Path(slope_warnings[0].filename).name == Path(__file__).name
