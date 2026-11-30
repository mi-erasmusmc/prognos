"""The HTML report of a study: an overview by database, the failures, one section per
item, for a result of run and of collect, with only what the shareable tables hold.

Validations of simulated data for the structure (fast, no Cyclops); a study run on
Eunomia, exported and collected, for the same numbers; and journey 5 with two sites.
"""

from __future__ import annotations

import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

import prognos as pg
from prognos._analysis import StudyResult, _Failure
from prognos._errors import SpecError
from prognos._export import shareable_development, shareable_validation
from prognos._report import _METRIC_TEXT, write_study_report
from prognos.covariates import Concepts, Covariates, Demographics, Window

from .test_collect import _site_copy
from .test_report import _allowed, _int, _parse, _Strict
from .test_report_validation import DEVELOPMENT, _validate
from .test_validation import Weights, draw, simulated, source

cyclops = pytest.mark.cyclops
MAIN = ("AUROC", "Brier score", "Calibration slope", "Observed / expected ratio")
OVERVIEW = ("analysis", "database", "kind", "entries", "with the outcome", *MAIN)
PROBLEM = pg.Problem(
    target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365), name="year"
)
SMALL = Covariates([Demographics(), Concepts(domain="condition", window=Window(-365, -1))])
SECRET = "relation cdm.secret_schema does not exist"


def _write(result: StudyResult, folder: Path, minimum: int = 5) -> str:
    path = folder / "study.html"
    started = time.perf_counter()
    result.report(path, min_cell_count=minimum)
    _write.seconds = time.perf_counter() - started  # type: ignore[attr-defined]
    return path.read_text(encoding="utf-8")


def _overview(parser: _Strict) -> list[list[str]]:
    (table,) = [t for t in parser.tables if t and tuple(t[0]) == OVERVIEW]
    return table


def _check_page(text: str, minimum: int = 5) -> _Strict:
    assert text.startswith("<!DOCTYPE html>")
    parser = _parse(text)
    assert parser.errors == [] and parser.stack == []
    ids = [a["id"] for _, a in parser.tags if a.get("id")]
    assert len(ids) == len(set(ids))
    names = {tag for tag, _ in parser.tags}
    assert not names & {"script", "link", "iframe", "object", "embed", "base", "form"}
    targets = set(ids)
    for _, attributes in parser.tags:
        if "src" in attributes:
            assert (attributes["src"] or "").startswith("data:image/png;base64,")
        if "href" in attributes:
            href = attributes["href"] or ""
            assert href.startswith("#") and href[1:] in targets, href
    for count in parser.counts:
        assert count == "suppressed" or _allowed(int(count), minimum), count
    return parser


# --- A study of validations on simulated data ------------------------------------------------


@pytest.fixture(scope="module")
def simulated_study() -> StudyResult:
    columns, outcome = draw(2_000, 0.3, 0.4, 5.0, 0.6, seed=1)
    model = pg.fit(
        Weights(), simulated(columns, outcome, data_source=DEVELOPMENT), preprocessing=[]
    )
    columns, outcome = draw(2_000, 0.6, 0.0, 5.0, 0.6, seed=2)
    external = _validate(model, columns, outcome, source("site_b", "Site B"))
    external = external._with_recalibration(pg.recalibrate(external, method="intercept"))
    columns, outcome = draw(1_500, 0.3, 0.4, 5.0, 0.6, seed=3)
    same = _validate(model, columns, outcome, DEVELOPMENT)
    few = np.zeros(400, dtype=bool)
    few[:3] = True
    columns, _ = draw(400, 0.3, 0.4, 5.0, 0.6, seed=4)
    withheld = _validate(model, columns, few, source("site_c", "Site C"))
    failure = _Failure(
        analysis="weights",
        database="site_d",
        stage="extract",
        error="DataError",
        message=SECRET,
        kind="validation",
    )
    return StudyResult._create(
        name="simulated",
        developments=[],
        validations=[external, same, withheld],
        failures=[failure],
        min_cell_count=5,
    )


@pytest.fixture(scope="module")
def simulated_study_html(
    simulated_study: StudyResult, tmp_path_factory: pytest.TempPathFactory
) -> str:
    from .conftest import _cached_text, _shared_root

    def _build() -> str:
        with tempfile.TemporaryDirectory() as folder:
            return _write(simulated_study, Path(folder))

    return _cached_text(_shared_root(tmp_path_factory), "report_simulated_study_html_5", _build)


def test_a_study_of_validations_has_every_part(simulated_study_html: str) -> None:
    text = simulated_study_html
    parser = _check_page(text)
    sections = [a["id"] for tag, a in parser.tags if tag == "section" and a.get("id")]
    assert sections == [
        "overview",
        "failures",
        "validations",
        "validation-1",
        "validation-2",
        "validation-3",
        "software",
    ]
    overview = _overview(parser)
    # One row per validation and one for the recalibration.
    assert [(r[1], r[2]) for r in overview[1:]] == [
        ("site_b", "validation"),
        ("site_b", "recalibrated, cross-fitted"),
        ("site_dev", "validation, not external"),
        ("site_c", "validation"),
    ]
    # The withheld validation shows its size and nothing that depends on outcomes.
    withheld = overview[4]
    assert _int(withheld[3]) == 400 and withheld[4] == "suppressed"
    assert all(cell == "not estimated: suppressed" for cell in withheld[5:])
    assert "1 validation is on the database the model was developed on" in text
    # The failure is listed without its message, which can hold database details.
    (failures,) = [t for t in parser.tables if t and t[0][:2] == ["analysis", "database"]][1:]
    assert failures[1] == ["weights", "site_d", "validation", "extract", "DataError"]
    assert SECRET not in text and "secret_schema" not in text


def test_the_overview_has_a_forest_plot_per_main_metric(simulated_study_html: str) -> None:
    pytest.importorskip("matplotlib")
    text = simulated_study_html
    for name in MAIN:
        assert f"{name} with its interval, by analysis and database." in text
    # Four forest plots, a calibration plot per validation whose counts are shown, and
    # one after the recalibration.
    assert text.count('<img src="data:image/png;base64,') == 4 + 2 + 1


def test_without_matplotlib_the_study_report_has_its_tables(
    simulated_study: StudyResult, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    for name in [m for m in sys.modules if m == "matplotlib" or m.startswith("matplotlib.")]:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    text = _write(simulated_study, tmp_path)
    assert "<img" not in text
    assert "prognos[plots]" in text
    _overview(_check_page(text))


def test_the_overview_shows_the_shareable_metrics(
    simulated_study: StudyResult, simulated_study_html: str, tmp_path: Path
) -> None:
    for minimum in (0, 5, 11):
        text = simulated_study_html if minimum == 5 else _write(simulated_study, tmp_path, minimum)
        parser = _check_page(text, minimum)
        rows = _overview(parser)[1:]
        expected = []
        for validation in simulated_study.validations:
            shared = shareable_validation(validation, min_cell_count=minimum)
            for evaluation in shared.evaluations.values():
                expected.append((evaluation.n, evaluation.n_outcomes, evaluation.metrics))
        assert len(rows) == len(expected)
        for row, (n, n_outcomes, metrics) in zip(rows, expected, strict=True):
            assert (_int(row[3]), _int(row[4])) == (n, n_outcomes)
            values = {r["metric"]: r for r in metrics.to_pylist() if r["subgroup"] is None}
            for cell, name in zip(row[5:], MAIN, strict=True):
                metric = {text: key for key, text in _METRIC_TEXT.items()}[name]
                assert cell == _cell(values[metric])


def _cell(row: dict[str, object]) -> str:
    if row["value"] is None:
        return f"not estimated: {row['reason']}"
    text = f"{row['value']:.3f}"
    if row["lower"] is not None and row["upper"] is not None:
        text += f" ({row['lower']:.3f} to {row['upper']:.3f})"
    return text


def test_an_empty_study_and_a_bad_minimum(tmp_path: Path) -> None:
    empty = StudyResult._create(name="empty", developments=[], failures=[])
    text = _write(empty, tmp_path)
    _check_page(text)
    assert "No development or validation finished." in text
    assert "None: every development and validation finished." in text
    with pytest.raises(SpecError, match="negative"):
        write_study_report(empty, tmp_path / "r.html", min_cell_count=-1)


# --- A study run on Eunomia, exported and collected ---------------------------------------------


@pytest.fixture(scope="module")
def finished(eunomia_network_study: StudyResult) -> StudyResult:
    return eunomia_network_study


@pytest.fixture(scope="module")
def finished_html(finished: StudyResult, tmp_path_factory: pytest.TempPathFactory) -> str:
    from .conftest import _cached_text, _shared_root

    def _build() -> str:
        with tempfile.TemporaryDirectory() as folder:
            return _write(finished, Path(folder))

    return _cached_text(_shared_root(tmp_path_factory), "report_finished_study_html_5", _build)


@cyclops
def test_a_run_and_its_collected_export_give_the_same_overview(
    finished: StudyResult, finished_html: str, tmp_path: Path
) -> None:
    """On a collected result the cells were suppressed already; the rules change nothing."""
    text = finished_html
    parser = _check_page(text)
    finished.export(tmp_path / "site.zip")
    combined = pg.collect([tmp_path / "site.zip"])
    again = _check_page(_write(combined, tmp_path))
    assert _overview(again) == _overview(parser)
    # Every table of the per-item sections is the same too.
    assert again.tables == parser.tables
    # The validation on the development database is flagged.
    rows = _overview(parser)[1:]
    assert [r[2] for r in rows] == [
        "development, test set",
        "development, test set",
        "validation, <strong>not external</strong>".replace("<strong>", "").replace(
            "</strong>", ""
        ),
        "recalibrated, cross-fitted",
    ]


@cyclops
def test_the_overview_holds_the_numbers_of_the_collected_export(
    finished: StudyResult, finished_html: str, tmp_path: Path
) -> None:
    finished.export(tmp_path / "site.zip")
    combined = pg.collect([tmp_path / "site.zip"])
    rows = _overview(_parse(finished_html))[1:]
    exported = {
        (r["analysis"], r["label"], r["metric"]): r
        for label in ("test", "validation", "recalibrated")
        for r in combined.table(label=label).to_pylist()  # type: ignore[arg-type]
    }
    labels = {
        "development, test set": "test",
        "validation, not external": "validation",
        "recalibrated, cross-fitted": "recalibrated",
    }
    metric_of = {text: key for key, text in _METRIC_TEXT.items()}
    for row in rows:
        for cell, name in zip(row[5:], MAIN, strict=True):
            other = exported[(row[0], labels[row[2]], metric_of[name])]
            assert cell == _cell(other)
    # The sizes are the export's.
    sizes = []
    for development in combined.developments:
        sizes.append(development.evaluation["test"]._counts())
    for validation in combined.validations:
        sizes.append(validation.evaluation._counts())
        assert validation.recalibration is not None
        sizes.append(validation.recalibration.evaluation._counts())
    assert [(_int(r[3]), _int(r[4])) for r in rows] == sizes


@cyclops
def test_the_item_sections_lead_with_what_their_reports_lead_with(
    finished: StudyResult, finished_html: str
) -> None:
    text = finished_html
    for development in finished.developments:
        shared = shareable_development(development, min_cell_count=5)
        assert f'Population: <span class="count">{shared.n}</span> entries' in text
    assert "Covariate coverage: Of the" in text
    assert "Recalibration (method <code>slope</code>)" in text
    assert "Not external:" in text
    pytest.importorskip("matplotlib")
    # Four forest plots; a calibration plot per item, and one after the recalibration.
    assert text.count('<img src="data:image/png;base64,') == 4 + 3 + 1


@cyclops
def test_a_validation_report_shows_the_development_as_the_saved_model_has_it(
    finished: StudyResult, tmp_path: Path
) -> None:
    validation = finished.validations[0]
    path = tmp_path / "validation.html"
    validation.report(path)
    text = path.read_text(encoding="utf-8")
    validation.model.save(tmp_path / "model", min_cell_count=5)
    performance = pg.Model.load(tmp_path / "model").development.performance
    tables = [t for t in _parse(text).tables if t and t[0][:1] == ["metric"]]
    assert performance is not None
    assert tables[0][0] == ["metric", "This validation", "At development, test set"]
    rows = {r["metric"]: r for r in performance.to_pylist() if r["subgroup"] is None}
    metric_of = {text: key for key, text in _METRIC_TEXT.items()}
    for row in tables[0][1:]:
        assert row[2] == _cell(rows[metric_of[row[0]]])
    assert "This is not an external validation." in text


# --- Journey 5 with two sites -------------------------------------------------------------------


@cyclops
@pytest.mark.slow
def test_journey_5_reports_of_collected_results(eunomia_file: Path, tmp_path: Path) -> None:
    """Journey 5 at two sites: the first round's and the second round's collected reports."""
    pytest.importorskip("cyclops")
    sites = ("site_a", "site_b")
    copies = {site: _site_copy(eunomia_file, tmp_path / site, site, 0) for site in sites}
    problem = pg.Problem(
        target=pg.Cohort(1, name="celecoxib"),
        outcome=pg.Cohort(3, name="gi_bleed"),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )
    study = pg.Study.grid(
        name="gi-bleed-network",
        problems=[problem],
        estimators={
            "lasso": pg.LogisticRegression(variance=0.1),
            "boosting": pg.LogisticRegression(variance=0.01),
        },
    )
    study.save(tmp_path / "gi_bleed_network")
    returned = []
    for site, copy in copies.items():
        with pg.connect(copy, name=site) as cdm, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = pg.run(pg.Study.load(tmp_path / "gi_bleed_network"), cdm)
        results.export(tmp_path / f"{site}.zip")
        returned.append(tmp_path / f"{site}.zip")
    combined = pg.collect(returned)
    text = _write(combined, tmp_path)
    first_seconds = _write.seconds  # type: ignore[attr-defined]
    parser = _check_page(text)
    rows = _overview(parser)[1:]
    assert len(rows) == 4 and {r[1] for r in rows} == set(sites)
    assert all("not estimated" not in cell for r in rows for cell in r[5:])
    assert "on 2 databases: site_a, site_b" in text

    site_a_model = combined.select(database="site_a").developments[0].model
    second = pg.Study(
        name="gi-bleed-validation",
        validations=[pg.ModelValidation(model=site_a_model, recalibrate=True)],
    )
    second.save(tmp_path / "gi_bleed_validation")
    returned = []
    for site, copy in copies.items():
        with pg.connect(copy, name=site) as cdm, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = pg.run(pg.Study.load(tmp_path / "gi_bleed_validation"), cdm)
        results.export(tmp_path / f"{site}_validation.zip")
        returned.append(tmp_path / f"{site}_validation.zip")
    validated = pg.collect(returned)
    text = _write(validated, tmp_path)
    second_seconds = _write.seconds  # type: ignore[attr-defined]
    parser = _check_page(text)
    rows = _overview(parser)[1:]
    assert [(r[1], r[2]) for r in rows] == [
        ("site_a", "validation, not external"),
        ("site_a", "recalibrated, cross-fitted"),
        ("site_b", "validation"),
        ("site_b", "recalibrated, cross-fitted"),
    ]
    assert "Open squares" in text or "<img" not in text
    for validation in validated.validations:
        page = tmp_path / "one.html"
        validation.report(page)
        _check_page(page.read_text(encoding="utf-8"))
    # Written in seconds, a few hundred kilobytes to a few megabytes.
    assert first_seconds < 60 and second_seconds < 60
    assert len(text.encode()) < 5_000_000


@cyclops
@pytest.mark.slow
def test_survival_and_mixed_study_html_reports(
    simulated_study: StudyResult, tmp_path: Path
) -> None:
    import html

    from tests.sharing_audit import (
        small_cells_survival_development,
        small_cells_survival_validation,
    )

    pytest.importorskip("cyclops")
    surv_dev = small_cells_survival_development(horizons=(90, 365))
    surv_val = small_cells_survival_validation(
        surv_dev.model,
        horizons=(90, 365),
        recalibrate="intercept",
        recalibrate_horizon=90,
    )
    surv_study = StudyResult._create(
        name="survival-study",
        developments=[surv_dev],
        validations=[surv_val],
        failures=[],
        min_cell_count=5,
    )
    (tmp_path / "surv").mkdir(exist_ok=True)
    text_s = _write(surv_study, tmp_path / "surv")
    parser_s = _check_page(text_s)
    plain_s = html.unescape(text_s)
    (overview_s,) = [
        t
        for t in parser_s.tables
        if t and t[0][:5] == ["analysis", "database", "kind", "entries", "with the outcome"]
    ]
    assert overview_s[0][5:] == [
        "Uno's C-index",
        "Brier score",
        "Calibration slope",
        "Observed / expected ratio",
    ]
    assert len(overview_s) == 4  # dev + val + recalibrated
    for row in overview_s[1:]:
        assert all(cell != "" and "not estimated" not in cell for cell in row[5:]), row
    assert "Uno's C-index with its interval, by analysis and database." in plain_s
    assert "day 90" in plain_s and "day 365" in plain_s
    assert "Calibration after recalibration, cross-fitted (at day 90)." in plain_s

    # Mixed binary + survival study.
    (tmp_path / "mixed").mkdir(exist_ok=True)
    mixed = StudyResult._create(
        name="mixed-study",
        developments=[surv_dev],
        validations=[simulated_study.validations[0], surv_val],
        failures=[],
        min_cell_count=5,
    )
    text_m = _write(mixed, tmp_path / "mixed")
    parser_m = _check_page(text_m)
    plain_m = html.unescape(text_m)
    (overview_m,) = [
        t
        for t in parser_m.tables
        if t and t[0][:5] == ["analysis", "database", "kind", "entries", "with the outcome"]
    ]
    assert overview_m[0][5] == "Discrimination (AUROC / Uno's C)"
    for row in overview_m[1:]:
        assert all(cell != "" and "not estimated" not in cell for cell in row[5:]), row
    assert (
        "Discrimination (AUROC / Uno's C) with its interval, by analysis and database." in plain_m
    )
