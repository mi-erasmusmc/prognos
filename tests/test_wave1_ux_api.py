"""Regression tests for Wave 1 UX & API review fixes (privacy, security, suppression, guards)."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from scipy.sparse import csr_matrix

import prognos as pg
from prognos._analysis.development import _warn_about_follow_up
from prognos._data import Attrition, AttritionStep
from prognos._database import _url_without_password, _without_password
from prognos._db.connection import (
    AdapterExecutor,
    DbApiAdapter,
    _databricks_sql_upload,
    _sql_upload,
)
from prognos._db.dialect import DatabricksDialect, PostgresDialect
from prognos._errors import DatabaseError, DataError, SpecError
from prognos._export.suppression import check_minimum
from prognos._provenance import DataSource, capture_provenance
from prognos._sqlopt.config import OptimizeConfig
from prognos._sqlopt.profile import SessionProfile
from prognos._sqlopt.scratch import ScratchManager
from prognos.covariates import CohortPresence, Covariates, Demographics, Window
from prognos.models import LogisticRegression
from prognos.preprocessing import RemoveRareCovariates


class _RecordingCursor:
    def __init__(self, executed: list[str], *, fail_on: str | None = None) -> None:
        self._executed = executed
        self._fail_on = fail_on

    def execute(self, sql: str) -> None:
        self._executed.append(sql)
        if self._fail_on and self._fail_on in sql:
            raise RuntimeError("simulated warehouse error")

    def close(self) -> None:
        pass


class _RecordingConn:
    def __init__(self, *, fail_on: str | None = None) -> None:
        self.executed: list[str] = []
        self._fail_on = fail_on

    def cursor(self) -> _RecordingCursor:
        return _RecordingCursor(self.executed, fail_on=self._fail_on)

    def close(self) -> None:
        pass


# --- P0-1: Patient-row SQL redaction in logs, statements, and errors ---


def test_inline_sql_uploads_redact_patient_rows(caplog: pytest.LogCaptureFixture) -> None:
    cohort = pa.table(
        {
            "row_id": pa.array([0, 1], pa.int64()),
            "person_id": pa.array([987654321, 123456789], pa.int64()),
            "index_date": pa.array([date(2021, 3, 15), date(2022, 7, 19)], pa.date32()),
        }
    )

    # Databricks CTAS VALUES + INSERT upload
    conn = _RecordingConn()
    adapter = DbApiAdapter(conn, DatabricksDialect(), work_schema="cat.scratch")
    with caplog.at_level(logging.DEBUG, logger="prognos"):
        _databricks_sql_upload(adapter, "pop", cohort, work_schema="cat.scratch", max_rows=1)
    assert len(conn.executed) == 2
    assert "987654321" in conn.executed[0]
    assert "123456789" in conn.executed[1]
    assert all("987654321" not in s and "123456789" not in s for s in adapter.statements)
    assert all("2021-03-15" not in s and "2022-07-19" not in s for s in adapter.statements)
    assert all("987654321" not in r.getMessage() for r in caplog.records)
    assert any("rows omitted" in s for s in adapter.statements)

    # Generic _sql_upload error must NOT include patient IDs
    failing_conn = _RecordingConn(fail_on="INSERT INTO")
    failing_adapter = DbApiAdapter(failing_conn, PostgresDialect(), work_schema="scratch")
    with pytest.raises(DatabaseError) as exc_info:
        _sql_upload(failing_adapter, "pop", cohort, work_schema="scratch")
    assert "987654321" not in str(exc_info.value)
    assert "2021-03-15" not in str(exc_info.value)
    assert "rows omitted" in str(exc_info.value)

    # ScratchManager.upload_rows via AdapterExecutor must also redact
    sm_conn = _RecordingConn()
    sm_adapter = DbApiAdapter(sm_conn, PostgresDialect(), work_schema="scratch")
    profile = SessionProfile(dialect="postgresql", work_schema="scratch", probed=False)
    mgr = ScratchManager(AdapterExecutor(sm_adapter), profile, config=OptimizeConfig())
    mgr.upload_rows(
        "pop",
        [("row_id", "bigint"), ("person_id", "bigint")],
        [(0, 987654321), (1, 123456789)],
    )
    assert any("987654321" in s for s in sm_conn.executed)
    assert all("987654321" not in s for s in sm_adapter.statements)


# --- P0-2: check_minimum rejects bool and non-integral values ---


@pytest.mark.parametrize("bad", [True, False, "5", 2.5, None, -1])
def test_check_minimum_rejects_bool_and_non_int(bad: object) -> None:
    with pytest.raises(SpecError):
        check_minimum(bad)  # type: ignore[arg-type]


# --- P0-3: StudyResult.report defaults to study's min_cell_count ---


def test_study_result_report_defaults_to_study_min_cell_count(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    X_dense = rng.binomial(1, 0.4, size=(60, 4)).astype(np.float32)
    y = np.zeros(60, dtype=bool)
    y[:7] = True  # 7 outcomes: >= 5, but < 10!
    data = pg.PredictionData.from_csr(
        csr_matrix(X_dense),
        outcome=y,
        source=DataSource(
            name="site_strict",
            cdm_source_name="Site Strict",
            cdm_version="5.4",
            vocabulary_version="v5",
            source_release_date=None,
            dialect="duckdb",
        ),
    )
    part = pg.split(data, pg.Split(test_fraction=0.0, folds=2), seed=0)
    from prognos._analysis.development import Analysis, DevelopmentResult
    from prognos._analysis.study import Study, StudyResult
    from prognos._diagnostics import diagnose_for_outcome
    from prognos._evaluation import evaluate
    from prognos._model import fit, predict
    from prognos.models import LightGBM

    est = LightGBM(n_trees=5, max_depth=2, num_leaves=4, min_child_samples=5)
    model = fit(est, data, part, seed=0)
    preds = predict(model, data, label="train")
    ev = evaluate(preds, bootstrap_samples=0)
    diag = diagnose_for_outcome(data, part)
    analysis = Analysis(
        problem=data.problem,
        covariates=data.covariates,
        estimator=est,
        name="strict_lgbm",
    )
    dev = DevelopmentResult._create(
        analysis=analysis,
        model=model,
        evaluation={"train": ev, "cv": ev},
        diagnostics=diag,
        data=data,
        partition=part,
        predictions={"train": preds, "cv": preds},
        provenance=capture_provenance(spec_hash="abc", source=data.source, seed=0),
    )
    study = Study(name="strict_study", analyses=[analysis], min_cell_count=10)
    sr = StudyResult._create(
        name=study.name,
        developments=[dev],
        validations=[],
        failures=[],
        identity="strict-study-id",
        min_cell_count=10,
    )
    # Default report() must inherit min_cell_count=10 (so 7 outcomes is suppressed!)
    report_path = tmp_path / "strict.html"
    sr.report(report_path)
    html_text = report_path.read_text(encoding="utf-8")
    assert "suppressed" in html_text

    # Export with min_cell_count=0, collect, then report() with default must NOT crash
    sr_zero = StudyResult._create(
        name="zero_study",
        developments=[dev],
        validations=[],
        failures=[],
        identity="zero-study-id",
        min_cell_count=0,
    )
    zpath = tmp_path / "zero.zip"
    sr_zero.export(zpath)
    collected = pg.collect([zpath])
    collected_report = tmp_path / "collected.html"
    collected.report(collected_report)
    assert collected_report.is_file()
    # Collected DevelopmentResult.report() also defaults cleanly to exported minimum (0)
    dev_report = tmp_path / "dev_collected.html"
    collected.developments[0].report(dev_report)
    assert dev_report.is_file()


# --- P0-4: Credential scrubbing & Databricks URL parsing / password_env ---


def test_credential_scrubbing_extended_params_and_extra_secrets() -> None:
    url = "sqlserver://host/db?pwd=topsecret1&client_secret=topsecret2&api_key=topsecret3"
    cleaned = _url_without_password(url)
    for secret in ("topsecret1", "topsecret2", "topsecret3"):
        assert secret not in cleaned
    scrubbed = _without_password(
        "failed with env_tok_999 and topsecret2",
        url,
        extra_secrets=("env_tok_999",),
    )
    assert "env_tok_999" not in scrubbed
    assert "topsecret2" not in scrubbed


def test_connect_databricks_malformed_url_and_password_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_kwargs: dict[str, object] = {}

    class _FakeDriver:
        def connect(self, **kwargs: object) -> object:
            captured_kwargs.update(kwargs)
            raise RuntimeError(f"auth error with {kwargs.get('access_token')}")

    monkeypatch.setattr("prognos._database.import_databricks_driver", lambda: _FakeDriver())

    # Malformed IPv6 URL raises DatabaseError, not raw ValueError
    with pytest.raises(DatabaseError, match="could not be parsed"):
        pg.connect("databricks://[::1/bad", work_schema="cat.scratch")

    # ?password=<val> (emitted by CLI password_env) is accepted as access_token AND scrubbed
    with pytest.raises(DatabaseError) as exc_info:
        pg.connect(
            "databricks://my.host.com?http_path=/sql/1.0/warehouses/abc&password=my_cli_secret",
            work_schema="cat.scratch",
        )
    assert captured_kwargs["access_token"] == "my_cli_secret"
    assert "my_cli_secret" not in str(exc_info.value)

    # Env DATABRICKS_TOKEN is scrubbed even when not in the URL
    monkeypatch.setenv("DATABRICKS_TOKEN", "dapi_env_secret_xyz")
    with pytest.raises(DatabaseError) as exc_info2:
        pg.connect(
            "databricks://my.host.com?http_path=/sql/1.0/warehouses/abc",
            work_schema="cat.scratch",
        )
    assert "dapi_env_secret_xyz" not in str(exc_info2.value)


# --- P0-5 & P0-6: No person_id or unsuppressed small counts in errors/warnings/summaries ---


def test_partition_clash_omits_person_id() -> None:
    table = pa.table(
        {"row_id": [0, 1], "person_id": [999888777, 999888777], "part": ["test", "fold_0"]}
    )
    with pytest.raises(DataError) as exc_info:
        pg.Partition.from_arrow(table)
    assert "999888777" not in str(exc_info.value)
    assert "fewer than 5" in str(exc_info.value)


def test_follow_up_warning_suppresses_small_counts() -> None:
    # 3 of 50 incomplete = 6% (> 5%), small count 3 must be suppressed in warning!
    X = csr_matrix(np.eye(50, 2, dtype=np.float32))
    y = np.array([1] * 10 + [0] * 40, dtype=bool)
    days = np.full(50, 365, dtype=np.int32)
    days[:3] = 100
    data = pg.PredictionData.from_csr(
        X,
        outcome=y,
        days_at_risk=days,
        problem=pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(2),
            time_at_risk=pg.TimeAtRisk(1, 365),
            incomplete_follow_up="keep",
        ),
    )
    from prognos._analysis.development import Analysis

    filled = Analysis(problem=data.problem, covariates=data.covariates)
    with pytest.warns(UserWarning) as caught:
        _warn_about_follow_up(data, filled)
    msg = str(caught[0].message)
    assert "3 of 50" not in msg
    assert "exact count suppressed" in msg


def test_dynamic_exported_minimum_in_printed_summaries() -> None:
    from prognos._evaluation import Evaluation

    ev = Evaluation._create(
        label="test",
        outcome_type="binary",
        n=100,
        n_outcomes=None,
        confidence_level=0.95,
        bootstrap_samples=0,
        values=(),
        calibration=pa.table({"group": [], "n": [], "mean_predicted": [], "observed": []}),
        calibration_curve=pa.table({"predicted": [], "observed": [], "lower": [], "upper": []}),
        thresholds=pa.table({}),
        exported_minimum=10,
    )
    assert "fewer than 10" in str(ev)
    assert "fewer than 5" not in str(ev)


# --- P0-7 & P0-8: from_csr demographics/follow-up & predict on held-out CSR data ---


def test_from_csr_null_demographics_and_predict_without_label() -> None:
    rng = np.random.default_rng(123)
    X_train = csr_matrix(rng.binomial(1, 0.3, size=(120, 5)).astype(np.float32))
    y_train = rng.binomial(1, 0.25, size=120).astype(bool)
    X_test = csr_matrix(rng.binomial(1, 0.3, size=(40, 5)).astype(np.float32))
    y_test = rng.binomial(1, 0.25, size=40).astype(bool)

    train_data = pg.PredictionData.from_csr(X_train, outcome=y_train)
    test_data = pg.PredictionData.from_csr(X_test, outcome=y_test)

    # Demographics and dates are null (not fabricated 0 / 1970-01-01 / "unknown")
    assert train_data.population.column("age").null_count == 120
    assert train_data.population.column("days_of_prior_observation").null_count == 120
    assert train_data.population.column("index_date").null_count == 120
    assert train_data.population.column("sex").null_count == 120

    # Temporal split refuses null index dates cleanly
    with pytest.raises(DataError, match="index dates"):
        pg.split(train_data, pg.Split(method="temporal"))

    # Fitting on from_csr and predicting on held-out from_csr without label works!
    from prognos.models import LightGBM

    part = pg.split(train_data, pg.Split(test_fraction=0.0, folds=2), seed=0)
    model = pg.fit(
        LightGBM(n_trees=5, max_depth=2, num_leaves=4, min_child_samples=5),
        train_data,
        part,
        seed=0,
    )
    preds = pg.predict(model, test_data)
    assert preds.label == "validation"
    ev = pg.evaluate(preds, bootstrap_samples=0)
    # No bogus age_group=0-9 or sex=unknown subgroups!
    assert ev.subgroups.num_rows == 0


# --- P0-9: TRIPOD+AI item 20b handles continuous age in years ---


def test_tripod_item_20b_continuous_age_not_multiplied_by_100(tmp_path: Path) -> None:
    cdm = pg.eunomia()
    try:
        problem = pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
            name="age_years_test",
        )
        covs = Covariates([Demographics(age="years", sex=True)])
        from prognos.models import LightGBM

        res = pg.develop(
            problem,
            cdm,
            covariates=covs,
            estimator=LightGBM(n_trees=5, max_depth=2, num_leaves=4, min_child_samples=5),
            split=pg.Split(test_fraction=0.25, folds=2),
        )
        out = tmp_path / "report.html"
        res.report(out, min_cell_count=0)
        html_text = out.read_text(encoding="utf-8")
        assert "age in years" in html_text
        # Mean age is ~50-65 years; rendered in mean/SD table rather than 5000%+ under % of entries
        assert ">mean</th>" in html_text
        assert ">SD</th>" in html_text
        age_row = html_text.split("age in years", 1)[1].split("</tr>", 1)[0]
        assert "00." not in age_row and "000." not in age_row
    finally:
        cdm.close()


# --- P0-10: CohortPresence overlap with definition-only cohorts ---


def test_cohort_presence_distinct_definition_only_cohorts_do_not_collide() -> None:
    c1 = pg.Cohort(definition='{"PrimaryCriteria": {"CriteriaList": [1]}}', name="def1")
    c2 = pg.Cohort(definition='{"PrimaryCriteria": {"CriteriaList": [2]}}', name="def2")
    w = Window(-365, -1)
    covs = Covariates(
        [CohortPresence(cohorts=[c1], window=w), CohortPresence(cohorts=[c2], window=w)]
    )
    assert len(covs.analyses) == 2

    # Same definition in two analyses with same window STILL collides
    c1_dup = pg.Cohort(definition='{"PrimaryCriteria": {"CriteriaList": [1]}}', name="def1_copy")
    with pytest.raises(SpecError, match="same window"):
        Covariates(
            [CohortPresence(cohorts=[c1], window=w), CohortPresence(cohorts=[c1_dup], window=w)]
        )


# --- P0-11: Attrition.__str__ empty steps & suppressed None cells ---


def test_attrition_str_and_html_empty_and_suppressed() -> None:
    empty = Attrition._create(())
    assert "step" in str(empty)
    assert "<table>" in empty._repr_html_()

    suppressed = Attrition._create(
        (
            AttritionStep(
                step="target_cohort",
                description="Target",
                entries=1000,
                persons=950,
                outcomes=None,
                removed_entries=0,
                removed_persons=0,
            ),
        )
    )
    assert "None" not in str(suppressed)
    assert "—" in str(suppressed)
    assert "1,000" in str(suppressed)
    assert "None" not in suppressed._repr_html_()


# --- P0-12: Closed CdmDatabase raises clean DatabaseError ---


def test_closed_cdm_raises_database_error() -> None:
    cdm = pg.eunomia()
    cdm.close()
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    with pytest.raises(DatabaseError, match="closed"):
        cdm.cohort_counts([pg.Cohort(1)])
    with pytest.raises(DatabaseError, match="closed"):
        pg.extract(problem, cdm)
    with pytest.raises(DatabaseError, match="closed"):
        pg.develop(problem, cdm)
    study = pg.Study(name="s", analyses=[pg.Analysis(problem=problem)])
    with pytest.raises(DatabaseError, match="closed"):
        pg.check(study, cdm)
    with pytest.raises(DatabaseError, match="closed"):
        pg.run(study, cdm)


# --- P0-13: Everyday mistakes raise PrognosError instead of raw tracebacks ---


def test_defensive_input_guards_raise_prognos_errors(tmp_path: Path) -> None:
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )

    class DataFrame:
        pass

    # Non-Arrow table to from_arrow / Partition.from_arrow
    with pytest.raises(DataError, match="from_pandas"):
        pg.PredictionData.from_arrow(
            problem,
            population=DataFrame(),  # type: ignore[arg-type]
            covariates=pa.table({}),
            covariate_reference=pa.table({}),
        )
    with pytest.raises(DataError, match="from_pandas"):
        pg.Partition.from_arrow(DataFrame())  # type: ignore[arg-type]

    # Float row_id rejected in Partition.from_arrow (no silent truncation)
    with pytest.raises(DataError, match="whole integers"):
        pg.Partition.from_arrow(
            pa.table({"row_id": [0.5, 1.5], "person_id": [1, 2], "part": ["test", "fold_0"]})
        )

    # from_csr guards
    X = csr_matrix(np.eye(10, 3, dtype=np.float32))
    y = np.array([1, 0] * 5, dtype=bool)
    with pytest.raises(DataError, match="sequence of strings"):
        pg.PredictionData.from_csr(X, outcome=y, covariate_names="abc")  # type: ignore[arg-type]
    with pytest.raises(DataError, match="32-bit"):
        pg.PredictionData.from_csr(X, outcome=y, days_at_risk=np.full(10, 2**32, dtype=np.int64))
    with pytest.raises(DataError, match="real numeric"):
        pg.PredictionData.from_csr(csr_matrix(np.ones((10, 3), dtype=np.complex64)), outcome=y)
    with pytest.raises(DataError, match="SciPy sparse matrix"):
        pg.PredictionData.from_csr(
            np.ones((10, 3), dtype=np.float32),  # type: ignore[arg-type]
            outcome=y,
            is_binary=[True],
        )

    # Corrupt covariates.parquet raises DataError on PredictionData.load
    data = pg.PredictionData.from_csr(X, outcome=y)
    saved = tmp_path / "corrupt_data"
    data.save(saved)
    (saved / "covariates.parquet").write_bytes(b"not a parquet file")
    with pytest.raises(DataError, match="could not be read"):
        pg.PredictionData.load(saved)

    # fit() & diagnose() validate preprocessing & tuning
    part = pg.split(data, pg.Split(test_fraction=0.0, folds=2), seed=0)
    with pytest.raises(SpecError, match="preprocessing"):
        pg.fit(
            LogisticRegression(),
            data,
            part,
            preprocessing=RemoveRareCovariates(),  # type: ignore[arg-type]
        )
    with pytest.raises(SpecError, match="tuning"):
        pg.fit(LogisticRegression(), data, part, tuning="grid")  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="preprocessing"):
        pg.diagnose(data, part, preprocessing=RemoveRareCovariates())  # type: ignore[arg-type]

    # predict() & evaluate() & Evaluation.metric/plot guards
    from prognos.models import LightGBM

    model = pg.fit(
        LightGBM(n_trees=5, max_depth=2, num_leaves=4, min_child_samples=5),
        data,
        part,
        seed=0,
    )
    with pytest.raises(SpecError, match="binary model"):
        pg.predict(model, data, rows=part.train, horizons=365)  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="Partition"):
        pg.predict(model, data, rows=part)  # type: ignore[arg-type]

    preds = pg.predict(model, data, label="train")
    with pytest.raises(SpecError, match="seed"):
        pg.evaluate(preds, seed=-1)
    with pytest.raises(SpecError, match="confidence level"):
        pg.evaluate(preds, confidence_level="0.95")  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="subgroups"):
        pg.evaluate(preds, subgroups="sex")  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="extra_metrics"):
        pg.evaluate(preds, extra_metrics=object())  # type: ignore[arg-type]

    ev = pg.evaluate(preds, bootstrap_samples=0)
    with pytest.raises(SpecError, match="per-horizon"):
        ev.metric("auroc", horizon=365)
    with pytest.raises(SpecError, match="specific horizon"):
        ev.plot("roc", horizon=365)

    # ModelValidation & Study.grid guards
    with pytest.raises(SpecError, match="Cohort"):
        pg.ModelValidation(model=model, target=1)  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="sequence"):
        pg.Study.grid(name="g", problems=problem, estimators=[LogisticRegression()])  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="sequence"):
        pg.Study.grid(name="g", problems=[problem], estimators=LogisticRegression())  # type: ignore[arg-type]

    # connect() & cohort_counts() & check() guards
    with pytest.raises(SpecError, match="cdm_schema"):
        pg.connect("foo.duckdb", cdm_schema=123)  # type: ignore[arg-type]
    with pg.eunomia() as cdm:
        with pytest.raises(SpecError, match="sequence of Cohort"):
            cdm.cohort_counts(pg.Cohort(1))  # type: ignore[arg-type]
        study = pg.Study(name="s", analyses=[pg.Analysis(problem=problem)])
        diag = pg.check(study, cdm, cohorts=[pg.Cohort(1)])  # type: ignore[arg-type]
        assert not diag.ok
