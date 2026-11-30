"""What the second round of the milestone 4 review found.

The findings are in design/reviews/milestone-4-findings-b.json.

Findings S2 to S9 are the second reviewer's, U2 to U15 the user reviewer's, numbered in the
order of the file. Each test fails without its fix.
"""

from __future__ import annotations

import csv
import dataclasses
import html
import json
import re
import shutil
import signal
import subprocess
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import prognos as pg
from prognos._analysis import DevelopmentResult, StudyResult, _Failure, _study_identity
from prognos._cli import main
from prognos._data import checked_cohort_mapping
from prognos._errors import SpecError
from prognos._export import (
    _SUMMARY_DEPENDENTS,
    export_development,
    export_validation,
    shareable_evaluation,
    shareable_validation,
    suppress_covariate_summary,
)
from prognos._report import write_study_report
from prognos._validation import _same_source
from prognos.covariates import CohortPresence, Concepts, Covariates, Demographics, Window
from prognos.extend import Estimator

from .sharing_audit import (
    audit_counts,
    development_truth,
    small_cells_development,
    small_cells_validation,
    validation_truth,
)
from .test_validation import Weights, draw, simulated, source, weights_model  # noqa: F401

# --- S8: the study report's docstrings name the refusal above a collected minimum -------------


def test_s8_the_study_report_documents_the_refusal_of_a_larger_minimum() -> None:
    for documented in (write_study_report, StudyResult.report):
        doc = documented.__doc__ or ""
        assert "changes nothing" not in doc
        raises = doc.split("Raises:")[1]
        assert "DataError" in raises and "minimum" in raises


# --- U11: a collected result's failures have no messages -------------------------------------


def _failure(message: str) -> _Failure:
    return _Failure(
        analysis="lasso",
        database="site_b",
        stage="extract",
        error="CohortError",
        message=message,
        kind="development",
    )


def test_u11_a_collected_failure_does_not_point_to_messages() -> None:
    collected = StudyResult._create(name="s", developments=[], failures=[_failure("")])
    text = str(collected)
    assert "see .failures" not in text
    assert "messages stay at the site" in text
    # The column is kept, empty.
    assert collected.failures.column_names[-1] == "message"
    assert collected.failures.column("message").to_pylist() == [""]
    local = StudyResult._create(name="s", developments=[], failures=[_failure("no cohort 3")])
    assert "see .failures for the messages" in str(local)


# --- S3: the default connection name never makes two databases the same ---------------------


def test_s3_the_default_name_is_never_a_match() -> None:
    assert not _same_source(source("database", None), source("database", None))
    assert not _same_source(source("Database ", None), source("database", "Other"))
    assert not _same_source(source("database", "IPCI"), source("database", None))
    # Names given on purpose still decide without a CDM source name.
    assert _same_source(source("site_a", None), source("site_a", None))
    assert _same_source(source("a", None), source("a", "IPCI"))
    # Two CDM source names decide whatever the connection names.
    assert _same_source(source("database", "IPCI"), source("database", "ipci"))
    assert not _same_source(source("site_a", "IPCI"), source("site_a", "SIDIAP"))


def test_s3_a_development_without_a_cdm_source_name_is_warned_about(no_bootstrap: None) -> None:
    columns, outcome = draw(1_000, 0.3, 0.4, 5.0, 0.6, seed=1)
    unnamed_development = simulated(columns, outcome, data_source=source("database", None))
    model = pg.fit(Weights(), unnamed_development, preprocessing=[])
    columns, outcome = draw(1_000, 0.3, 0.4, 5.0, 0.6, seed=4)
    named = simulated(columns, outcome, data_source=source("site_b", "Site B"))
    with pytest.warns(UserWarning, match="no cdm_source_name") as caught:
        result = pg.validate(model, named)
    assert sum("cdm_source_name" in str(w.message) for w in caught) == 1
    assert "developed (or recalibrated) on ('database')" in str(caught[0].message)
    assert not result.same_source_as_development
    # Both unnamed: still one warning, and not the same database.
    unnamed = simulated(columns, outcome, data_source=source("database", None))
    with pytest.warns(UserWarning, match="no cdm_source_name") as caught:
        result = pg.validate(model, unnamed)
    assert sum("cdm_source_name" in str(w.message) for w in caught) == 1
    assert not result.same_source_as_development


def test_s3_a_named_development_and_validation_give_no_warning(
    weights_model: pg.Model,  # noqa: F811
    no_bootstrap: None,
) -> None:
    columns, outcome = draw(1_000, 0.3, 0.4, 5.0, 0.6, seed=4)
    named = simulated(columns, outcome, data_source=source("site_b", "Site B"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pg.validate(weights_model, named)


# --- S7: allow_index_day never reads the outcome cohort ----------------------------------------

DAY_0 = pg.Problem(
    target=pg.Cohort(1),
    outcome=pg.Cohort(3),
    time_at_risk=pg.TimeAtRisk(0, 30),
    incomplete_follow_up="keep",
)


def _on_index_day(cohort: int) -> CohortPresence:
    return CohortPresence(
        cohorts=[pg.Cohort(cohort)], window=Window(None, 0), name="item", allow_index_day=True
    )


def test_s7_an_analysis_allowed_the_index_day_cannot_read_the_outcome_cohort() -> None:
    with pytest.raises(SpecError, match="reads the outcome cohort 3") as refused:
        pg.Analysis(problem=DAY_0, covariates=Covariates([_on_index_day(3)]))
    assert "outcome itself" in str(refused.value)
    # Another cohort, or a time-at-risk from day 1, is accepted.
    pg.Analysis(problem=DAY_0, covariates=Covariates([_on_index_day(106)]))
    day_1 = dataclasses.replace(DAY_0, time_at_risk=pg.TimeAtRisk(1, 30))
    pg.Analysis(problem=day_1, covariates=Covariates([_on_index_day(3)]))


def test_s7_a_mapping_that_reads_the_outcome_cohort_for_it_is_refused(
    cdm: pg.CdmDatabase,
) -> None:
    model = pg.Model.from_coefficients(
        DAY_0, Covariates([_on_index_day(106)]), coefficients={"item": 1.0}, intercept=-2.0
    )
    with pytest.raises(SpecError, match="cohort 106 is read from it through cohorts"):
        pg.validate(model, cdm, cohorts={106: pg.Cohort(3)})
    with pytest.raises(SpecError, match="cohort 106 is read from it through cohorts"):
        pg.predict(model, cdm, cohorts={106: pg.Cohort(3)})
    # The outcome given here counts too.
    with pytest.raises(SpecError, match="reads the outcome cohort 106"):
        pg.validate(model, cdm, outcome=pg.Cohort(106))
    with pytest.raises(SpecError, match="reads the outcome cohort 106"):
        pg.predict(model, cdm, outcome=pg.Cohort(106))


# --- S9: the mapping's message says each missing cohort needs its own empty cohort -------------


def test_s9_the_message_asks_for_one_empty_cohort_per_missing_cohort() -> None:
    with pytest.raises(SpecError) as refused:
        checked_cohort_mapping(
            {2: pg.Cohort(4)},
            known=[pg.Cohort(2), pg.Cohort(4)],
            covariate_groups=[[pg.Cohort(2), pg.Cohort(4)]],
            what="the model",
        )
    assert "each missing cohort needs an empty cohort of its own" in str(refused.value)


# --- U15 (a): the warning for an empty covariate cohort names cohorts= ------------------------


def test_u15_an_empty_covariate_cohort_warning_names_the_mapping(
    cdm: pg.CdmDatabase, no_bootstrap: None
) -> None:
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    covariates = Covariates(
        [
            Demographics(),
            CohortPresence(cohorts=[pg.Cohort(2101)], window=Window(None, -1), name="items"),
        ]
    )
    model = pg.Model.from_coefficients(
        problem,
        covariates,
        coefficients={("items", 2101): 1.0, ("demographics", 8507): 0.1},
        intercept=-2.0,
    )
    for call, name in ((pg.validate, "validate"), (pg.predict, "predict")):
        with pytest.warns(UserWarning, match="has no entries") as caught:
            call(model, cdm)
        (warning,) = [w for w in caught if "has no entries" in str(w.message)]
        assert f"{name}(cohorts=...)" in str(warning.message)
        assert "cohort 2101" in str(warning.message)
    # Mapped to a cohort that is empty here, the cause is not a missing mapping.
    with pytest.warns(UserWarning, match="has no entries") as caught:
        pg.validate(model, cdm, cohorts={2101: pg.Cohort(2102)})
    (warning,) = [w for w in caught if "has no entries" in str(w.message)]
    assert "cohorts=" not in str(warning.message)


# --- U2: a recalibration that cannot be fitted keeps its validation --------------------------

YEAR = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))


def _flat_model() -> pg.Model:
    """A points model whose only item is an empty cohort here: everyone has one risk."""
    covariates = Covariates(
        [CohortPresence(cohorts=[pg.Cohort(2101)], window=Window(None, -1), name="items")]
    )
    return pg.Model.from_coefficients(
        YEAR, covariates, coefficients={("items", 2101): 1}, risk_by_score={0: 0.2, 1: 0.4}
    )


def test_u2_a_recalibration_that_fails_keeps_the_validation(
    cdm: pg.CdmDatabase, tmp_path: Path, no_bootstrap: None
) -> None:
    model = _flat_model()
    study = pg.Study(
        name="flat",
        validations=[
            pg.ModelValidation(model=model, recalibrate=True, name="slope"),
            pg.ModelValidation(model=model, recalibrate="intercept", name="intercept"),
        ],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = pg.run(study, cdm, output=tmp_path / "out")
    assert [v._name for v in result.validations] == ["slope", "intercept"]
    slope, intercept = result.validations
    assert slope.recalibration is None and slope.evaluation.n > 0
    assert intercept.recalibration is not None
    assert intercept.recalibration.method == "intercept"
    rows = result.failures.to_pylist()
    assert [(r["analysis"], r["kind"], r["stage"], r["error"]) for r in rows] == [
        ("slope", "validation", "recalibrate", "DataError")
    ]
    assert "same risk" in rows[0]["message"]
    # compare lists the validation once, and says why it has no recalibrated row.
    compared = result.compare("brier", include_development_site=True).to_pylist()
    assert [r["analysis"] for r in compared] == ["slope", "intercept"]
    assert all(r["value"] is not None for r in compared)
    recalibrated = result.compare(
        "brier", label="recalibrated", include_development_site=True
    ).to_pylist()
    assert len(recalibrated) == 2
    assert recalibrated[0]["value"] is None
    assert recalibrated[0]["reason"] == "The recalibration failed: DataError."
    # The export holds the validation and the failure.
    result.export(tmp_path / "flat.zip")
    with zipfile.ZipFile(tmp_path / "flat.zip") as archive:
        names = archive.namelist()
    assert len({n.split("/")[1] for n in names if n.startswith("validation/")}) == 2
    collected = pg.collect([tmp_path / "flat.zip"])
    assert [v._name for v in collected.validations] == ["slope", "intercept"]
    assert collected.failures.column("stage").to_pylist() == ["recalibrate"]
    # A rerun loads the validation and reports the failed recalibration again.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = pg.run(study, cdm, output=tmp_path / "out")
    assert [v._name for v in again.validations] == ["slope", "intercept"]
    assert again.failures.to_pylist() == rows


def test_u2_the_method_is_part_of_the_specification(tmp_path: Path) -> None:
    model = _flat_model()
    with pytest.raises(SpecError, match="recalibrate must be True, False"):
        pg.ModelValidation(model=model, recalibrate="logistic")  # type: ignore[arg-type]
    study = pg.Study(
        name="methods",
        validations=[
            pg.ModelValidation(model=model, recalibrate="intercept", name="a"),
            pg.ModelValidation(model=model, recalibrate="slope", name="b"),
            pg.ModelValidation(model=model, recalibrate=True, name="c"),
        ],
    )
    study.save(tmp_path / "study")
    loaded = pg.Study.load(tmp_path / "study")
    assert [v.recalibrate for v in loaded.validations] == ["intercept", "slope", True]
    assert _study_identity(study) == _study_identity(loaded)
    # True and "slope" ask for the same thing; "intercept" is another study.
    identities = {
        value: _study_identity(
            dataclasses.replace(
                study,
                validations=[dataclasses.replace(v, recalibrate=value) for v in study.validations],
            )
        )
        for value in (True, "slope", "intercept", False)
    }
    assert identities[True] == identities["slope"]
    assert len({identities[True], identities["intercept"], identities[False]}) == 3


# --- U10: check fails an analysis this version cannot fit ------------------------------------


def test_u10_check_fails_an_estimator_that_cannot_be_fitted_yet(
    cdm: pg.CdmDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prognos import _codec

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Unbuilt(Estimator):
        pass

    monkeypatch.setitem(_codec._extensions, "test_u10.Unbuilt", Unbuilt)
    monkeypatch.setitem(_codec._extension_names, Unbuilt, "test_u10.Unbuilt")

    study = pg.Study(
        name="later",
        analyses=[
            pg.Analysis(problem=YEAR, name="lasso"),
            pg.Analysis(problem=YEAR, estimator=pg.XGBoost(), name="boosting"),
            pg.Analysis(problem=YEAR, estimator=pg.MLP(), name="mlp"),
            pg.Analysis(problem=YEAR, estimator=Unbuilt(), name="unbuilt"),
        ],
    )
    checks = {c.id: c for c in pg.check(study, cdm).checks}
    assert checks["specification.lasso"].status == "pass"
    assert checks["specification.boosting"].status == "pass"
    assert checks["specification.mlp"].status == "pass"
    assert checks["specification.unbuilt"].status == "fail"
    assert "Unbuilt does not implement fit()" in checks["specification.unbuilt"].message
    # Its cohorts are still checked.
    assert checks["cohort.1"].status == "pass"


def test_u10_check_allows_a_survival_outcome(cdm: pg.CdmDatabase) -> None:
    study = pg.Study(
        name="cox",
        analyses=[pg.Analysis(problem=YEAR, estimator=pg.CoxRegression(), name="cox")],
    )
    check = {c.id: c for c in pg.check(study, cdm).checks}["specification.cox"]
    assert check.status == "pass"


# --- U15 (b): horizons for a binary model are refused before any site runs ----------------


def test_u15_horizons_for_a_binary_model_are_refused(cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    model = _flat_model()
    with pytest.raises(SpecError, match="horizons must be left out for a binary model"):
        pg.ModelValidation(model=model, horizons=[180, 365])
    model.save(tmp_path / "model")
    study = pg.Study(
        name="horizons",
        validations=[pg.ModelValidation(model=str(tmp_path / "model"), horizons=[180], name="h")],
    )
    check = {c.id: c for c in pg.check(study, cdm).checks}["specification.h"]
    assert check.status == "fail" and "binary model" in check.message
    with pytest.raises(SpecError, match="horizons must be left out for a binary model"):
        pg.run(study, cdm, output=tmp_path / "out")
    assert not (tmp_path / "out" / "validations").exists()


# --- U12: Ctrl-C stops the command with one line and exit code 130 ---------------------------


PROGRAM = "import sys; from prognos._cli import main; sys.exit(main())"


@pytest.mark.cyclops
@pytest.mark.slow
def test_u12_an_interrupted_run_says_how_to_resume_and_resumes(
    eunomia_file: Path, tmp_path: Path
) -> None:
    database = tmp_path / "eunomia.duckdb"
    shutil.copy(eunomia_file, database)
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    covariates = Covariates([Demographics(), Concepts(domain="condition", window=Window(-365, -1))])
    pg.Study(
        name="interrupted",
        analyses=[
            pg.Analysis(
                problem=problem,
                covariates=covariates,
                estimator=pg.LogisticRegression(variance=0.1),
                name=f"lasso_{k}",
                seed=k,
            )
            for k in range(1, 5)
        ],
    ).save(tmp_path / "study")
    site = tmp_path / "site.toml"
    site.write_text(f'connection = {json.dumps(str(database))}\nname = "site_a"\nthreads = 1\n')
    output = tmp_path / "results"
    arguments = ["run", str(tmp_path / "study"), "--site", str(site), "--output", str(output)]
    process = subprocess.Popen(
        [sys.executable, "-c", PROGRAM, *arguments],
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stderr is not None
    lines = []
    for line in process.stderr:
        lines.append(line)
        if "Analysis lasso_1 finished" in line:
            process.send_signal(signal.SIGINT)
            break
    rest = process.stderr.read()
    code = process.wait(timeout=600)
    text = "".join(lines) + rest
    assert code == 130, text
    assert "Traceback" not in text and "KeyboardInterrupt" not in text
    assert rest.strip().splitlines()[-1].startswith("prognos: Interrupted. Run the same command")
    assert sum("Interrupted" in line for line in text.splitlines()) == 1
    assert not (output / "interrupted_site_a.zip").exists()
    # The rerun takes up where it stopped and finishes; the first analysis is not redone.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(arguments) == 0
    collected = pg.collect([output / "interrupted_site_a.zip"])
    assert len(collected.developments) == 4
    assert collected.failures.num_rows == 0


# --- S2: the recalibrated evaluation exported on its own shows no thresholds or groups ------


def test_s2_a_recalibrated_evaluation_exported_alone_has_no_thresholds_or_groups(
    weights_model: pg.Model,  # noqa: F811
    tmp_path: Path,
    no_bootstrap: None,
) -> None:
    columns, outcome = draw(2_000, 0.5, 0.2, 5.0, 0.6, seed=3)
    data = simulated(columns, outcome, data_source=source("site_b", "Site B"))
    validation = pg.validate(weights_model, data)
    recalibration = pg.recalibrate(validation, method="slope")
    evaluation = recalibration.evaluation
    assert evaluation.label == "recalibrated"
    assert evaluation.thresholds.num_rows > 0 and evaluation.calibration.num_rows > 0
    for minimum in (0, 5, 10):
        shared = shareable_evaluation(evaluation, min_cell_count=minimum)
        assert shared.thresholds.num_rows == 0 and shared.calibration.num_rows == 0
        assert shared.metrics.num_rows > 0
    evaluation.export(tmp_path / "recalibrated", min_cell_count=5)
    for table in ("threshold", "calibration"):
        with open(tmp_path / "recalibrated" / f"{table}.csv", encoding="utf-8") as file:
            assert len(file.read().strip().splitlines()) == 1, table
    # The validation's own evaluation keeps its tables.
    assert shareable_evaluation(validation.evaluation, min_cell_count=5).thresholds.num_rows > 0


# --- S6 and U8: the printed coverage follows the export at the printed minimum ---------------


def test_s6_u8_the_printed_coverage_counts_blanked_levels_as_not_shown(
    weights_model: pg.Model,  # noqa: F811
    no_bootstrap: None,
) -> None:
    columns, outcome = draw(2_000, 0.3, 0.4, 5.0, 0.6, seed=7)
    rare = np.zeros(2_000)
    rare[:3] = 1.0  # three entries have covariate 2: its status may not be shown
    columns[2] = rare
    data = simulated(columns, outcome, data_source=source("site_b", "Site B"))
    validation = pg.validate(weights_model, data)
    raw = dict(
        zip(
            validation.coverage.column("covariate_id").to_pylist(),
            validation.coverage.column("status").to_pylist(),
            strict=True,
        )
    )
    assert raw[2] in ("present", "shifted")
    shown = shareable_validation(validation, min_cell_count=5).coverage
    blanked = [
        name
        for name, status in zip(
            shown.column("name").to_pylist(), shown.column("status").to_pylist(), strict=True
        )
        if status is None
    ]
    assert blanked
    text = str(validation)
    (line,) = [x for x in text.splitlines() if x.startswith("Coverage of the")]
    assert f"{len(blanked)} not shown" in line
    statuses = [s for s in shown.column("status").to_pylist() if s is not None]
    assert f"{statuses.count('present')} present" in line
    assert f"{statuses.count('shifted')} shifted" in line
    for name in blanked:
        assert str(name) not in text.split(line)[1]


# --- S4: the study report shows each item's diagnostics that warn or fail --------------------


def test_s4_the_study_report_shows_the_index_day_warning(
    cdm: pg.CdmDatabase, tmp_path: Path, no_bootstrap: None
) -> None:
    covariates = Covariates([_on_index_day(1)])
    model = pg.Model.from_coefficients(
        DAY_0, covariates, coefficients={"item": 0.5}, intercept=-2.0
    )
    validation = pg.validate(model, cdm)
    checks = {c.id: c.status for c in validation.diagnostics.checks}
    assert checks["covariates.index_day"] == "warn"
    result = StudyResult._create(
        name="index-day", developments=[], validations=[validation], failures=[]
    )
    result.report(tmp_path / "study.html")
    text = (tmp_path / "study.html").read_text(encoding="utf-8")
    assert "covariates.index_day" in text
    assert "allow_index_day=True" in text
    # Only checks that warn or fail are listed.
    passed = [check_id for check_id, status in checks.items() if status == "pass"]
    assert passed and not any(f"<code>{check_id}</code>" in text for check_id in passed)


# --- S5: for sex and age group the cross-table check decides --------------------------------


def _summary_row(name: str, count: int, outcomes: int) -> dict[str, object]:
    return {
        "covariate_id": hash(name) % 1000,
        "analysis": "Demographics",
        "name": name,
        "count": count,
        "count_outcome": outcomes,
        "count_no_outcome": count - outcomes,
        **{column: 0.5 for column in _SUMMARY_DEPENDENTS},
    }


def test_s5_one_blanked_sex_level_no_longer_takes_the_other() -> None:
    # The reviewer's numbers: 6,000 entries, 62 of unknown sex (13 with the outcome).
    rows = [
        _summary_row("sex = male", 2969, 750),
        _summary_row("sex = female", 2969, 737),
        _summary_row("race = a", 5000, 1200),
        _summary_row("race = b", 1000 - 3, 300),
        _summary_row("race = c", 3, 0),
    ]
    summary = pa.Table.from_pylist(rows)
    shown = suppress_covariate_summary(summary, n=6000, n_outcomes=1500, min_cell_count=20)
    names, values = shown.column("name").to_pylist(), shown.column("count").to_pylist()
    counts = dict(zip(names, values, strict=True))
    # Total outcomes minus the two sexes is 13: the totals check blanks one sex ...
    assert counts["sex = female"] is None
    # ... and the other stays, for suppress_across_tables to judge with the subgroups.
    assert counts["sex = male"] == 2969
    # Race is checked against nothing else: one blanked level still takes another.
    assert counts["race = c"] is None and counts["race = b"] is None


@pytest.fixture(scope="module")
def large_development() -> DevelopmentResult:
    pytest.importorskip("cyclops")
    return small_cells_development(seed=5, n=6_000, n_test=1_500, unknown_every=97)


@pytest.mark.cyclops
def test_s5_a_large_development_keeps_what_the_cross_table_check_does_not_need(
    large_development: DevelopmentResult, tmp_path: Path
) -> None:
    unknown = [s == "unknown" for s in large_development.data.population.column("sex").to_pylist()]
    outcome = large_development.data.population.column("outcome").to_pylist()
    assert sum(unknown) == 65  # 62 and the three of every small-cells data
    assert 1 <= sum(o for o, u in zip(outcome, unknown, strict=True) if u) < 20
    export_development(large_development, tmp_path / "dev", min_cell_count=20)
    with open(tmp_path / "dev" / "covariate_summary.csv", encoding="utf-8") as file:
        summary = {row["name"]: row for row in csv.DictReader(file)}
    # The totals check blanks one sex (fewer than 20 outcomes of unknown sex); the other
    # is kept, where the rule of one blanked level used to blank it too.
    sexes = [summary[f"sex = {s}"]["count"] for s in ("female", "male")]
    assert sorted(value == "" for value in sexes) == [False, True]
    validation = small_cells_validation(large_development.model, n=3_000, unknown_every=97)
    export_validation(validation, tmp_path / "val", min_cell_count=20)
    with open(tmp_path / "val" / "coverage.csv", encoding="utf-8") as file:
        coverage = {row["name"]: row for row in csv.DictReader(file)}
    # The model uses one sex level; its development mean is shown where the summary is.
    used = [name for name in coverage if name.startswith("sex = ")]
    assert used
    for name in used:
        assert (coverage[name]["development_mean"] == "") == (summary[name]["count"] == "")
    assert any(coverage[name]["development_mean"] != "" for name in used)


@pytest.mark.cyclops
@pytest.mark.parametrize("minimum", [5, 10, 20])
def test_s5_no_small_count_follows_from_large_or_small_exports(
    large_development: DevelopmentResult, minimum: int, tmp_path: Path
) -> None:
    small = small_cells_development()
    for name, development in (("large", large_development), ("small", small)):
        folder = tmp_path / f"dev_{name}"
        export_development(development, folder, min_cell_count=minimum)
        audit_counts(folder, development_truth(development), minimum, kind="development")
        for every in (None, 97):
            validation = small_cells_validation(
                development.model, n=3_000 if every else 400, unknown_every=every
            )
            folder = tmp_path / f"val_{name}_{every}"
            export_validation(validation, folder, min_cell_count=minimum)
            audit_counts(folder, validation_truth(validation), minimum, kind="validation")


# --- The reports name an analysis by its label, not its internal identity --------------------


def test_the_reports_show_the_analysis_by_its_label(
    cdm: pg.CdmDatabase, tmp_path: Path, no_bootstrap: None
) -> None:
    conditions = Concepts(domain="condition", window=Window(-365, -1))
    covariates = Covariates([Demographics(), conditions, _on_index_day(1)])
    label = "condition occurrence (days -365 to -1)"
    model = pg.Model.from_coefficients(
        YEAR,
        covariates,
        coefficients={(label, 372328): 0.4, ("demographics", 8507): 0.1, "item": 0.2},
        intercept=-2.0,
    )
    identities = set(model.importance.column("analysis").to_pylist())
    assert any("{" in identity for identity in identities)  # the internal identity
    validation = pg.validate(model, cdm)
    validation.report(tmp_path / "validation.html")
    text = (tmp_path / "validation.html").read_text(encoding="utf-8")
    cells = re.findall(r"<td>([^<]*)</td>", text)
    assert html.escape(label) in cells and "demographics" in cells and "item" in cells
    for identity in identities:
        assert html.escape(identity, quote=True) not in text


# --- U5 and U7: the checklist marks nothing as from the run that the run cannot know -------


def _item(text: str, number: str) -> tuple[str, str]:
    """Return the status and the body text of one checklist item of a report."""
    match = re.search(
        rf'<section class="item" id="item-{number}">(.*?)</section>', text, flags=re.DOTALL
    )
    assert match is not None, number
    status = re.search(r'<p class="status status-(\w+)">', match.group(1))
    assert status is not None
    return status.group(1), html.unescape(re.sub(r"<[^>]+>", "", match.group(1)))


def test_u5_u7_a_model_from_coefficients_leaves_its_development_to_the_authors(
    cdm: pg.CdmDatabase, tmp_path: Path, no_bootstrap: None
) -> None:
    covariates = Covariates(
        [Demographics(age="years"), Concepts(domain="condition", window=Window(-365, -1))]
    )
    model = pg.Model.from_coefficients(
        YEAR,
        covariates,
        coefficients={
            ("condition occurrence (days -365 to -1)", 372328): 0.4,
            ("demographics", -1): 0.02,
            ("demographics", 8507): 0.1,
        },
        intercept=-3.0,
    )
    validation = pg.validate(model, cdm)
    validation.report(tmp_path / "published.html")
    text = (tmp_path / "published.html").read_text(encoding="utf-8")
    status, body = _item(text, "13")
    assert status == "open" and "This evaluation applied no class imbalance method" in body
    status, body = _item(text, "11")
    assert status == "partly"
    assert "count, score or age" in body  # age in years is not a record that exists
    assert "2 covariates are 1 when a record exists" in body
    assert "when the model was developed is for the authors" in body
    assert "as in development" not in text
    status, body = _item(text, "12g")
    assert "published coefficients" in body and "fitted preprocessing" not in body
    _, body = _item(text, "7")
    assert "no preprocessing" in body and "fitted in development" not in body


def test_u5_u7_a_withheld_recalibration_is_said_to_be_withheld(
    weights_model: pg.Model,  # noqa: F811
    tmp_path: Path,
    no_bootstrap: None,
) -> None:
    columns, _ = draw(400, 0.3, 0.4, 5.0, 0.6, seed=4)
    few = np.zeros(400, dtype=bool)
    few[:3] = True
    data = simulated(columns, few, data_source=source("site_c", "Site C"))
    validation = pg.validate(weights_model, data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        recalibrated = validation._with_recalibration(
            pg.recalibrate(validation, method="intercept")
        )
    recalibrated.report(tmp_path / "withheld.html")
    text = (tmp_path / "withheld.html").read_text(encoding="utf-8")
    for number in ("12f", "24"):
        _, body = _item(text, number)
        assert "withheld" in body, number
        assert "cross-fitted performance are under" not in body
        assert "was estimated by cross-fitting" not in body
    # A model fitted here keeps its development facts.
    status, body = _item(text, "13")
    assert status == "filled"
    status, _ = _item(text, "11")
    assert status == "filled"
