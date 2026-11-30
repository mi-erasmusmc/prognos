"""The HTML report of a validation: every section for every kind of validation, the same
numbers as the export of the same result, nothing an export would not show.

Simulated data for most cases (fast, no Cyclops); journey 4's published score on Eunomia
for a model built from coefficients.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import tempfile
import time
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

import prognos as pg
from prognos._errors import DataError, SpecError
from prognos._export import export_validation, shareable_validation
from prognos._report import _METRIC_TEXT, TRIPOD_AI, write_validation_report
from prognos._results import _read_validation_export
from prognos._validation import ValidationResult, _coverage, _validation_diagnostics, assembled
from prognos._validation import _same_source as same_source

from .test_export import _hand_built, validated, validation_data
from .test_journey_4 import SITE_ITEMS, model_folder, site_file  # noqa: F401 (fixtures)
from .test_report import _allowed, _int, _parse, _Strict, _tables_in
from .test_validation import Weights, draw, simulated, source

DEVELOPMENT = source("site_dev", "Development")
SECTIONS = ("validated", "population", "diagnostics", "coverage", "performance", "checklist")
EVALUATION_ITEMS = [n for _, items in TRIPOD_AI for n, _, _, kind in items if "E" in kind]
cyclops = pytest.mark.cyclops


# --- Results ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def model() -> pg.Model:
    columns, outcome = draw(2_000, 0.3, 0.4, 5.0, 0.6, seed=1)
    return pg.fit(Weights(), simulated(columns, outcome, data_source=DEVELOPMENT), preprocessing=[])


def _validate(
    model: pg.Model,
    columns: dict[int, np.ndarray],
    outcome: np.ndarray,
    where: pg.DataSource | None,
) -> ValidationResult:
    """What validate returns, with 50 bootstrap samples instead of 1,000 (fast)."""
    data = simulated(columns, outcome, data_source=where)
    predictions = pg.predict(model, data, label="validation")
    evaluation = pg.evaluate(predictions, bootstrap_samples=50)
    return ValidationResult._create(
        model=model,
        problem=data.problem,
        evaluation=evaluation,
        coverage=_coverage(model, data),
        diagnostics=_validation_diagnostics(data, evaluation.n_outcomes),
        attrition=data.attrition,
        source=where,
        same_source_as_development=same_source(model.development.source, where),
        predictions=predictions,
        data=data,
        recalibration=None,
        name="weights",
        provenance=dataclasses.replace(model.provenance, source=where),
    )


def _collected(result: ValidationResult, folder: Path, minimum: int = 5) -> ValidationResult:
    """The result as collect reads it back from an export: no data, cells suppressed."""
    export_validation(result, folder, min_cell_count=minimum)
    manifest = json.loads((folder / "manifest.json").read_text())
    return assembled(_read_validation_export(folder, manifest, minimum))


def _same_source(result: ValidationResult) -> ValidationResult:
    """The result as if it ran on the database the model was developed on."""
    return ValidationResult._create(
        model=result.model,
        problem=result.problem,
        evaluation=result.evaluation,
        coverage=result.coverage,
        diagnostics=result.diagnostics,
        attrition=result.attrition,
        source=result._source,
        same_source_as_development=True,
        predictions=result._predictions,
        data=result._data,
        recalibration=None,
        name=result._name,
        provenance=result.provenance,
    )


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, ValidationResult]:
    """Validations of the hand-built Cyclops model of test_export.py, which can be saved.

    Its development has a test set, so the report shows performance at development. The
    validation data has a covariate held by 3 entries (its mean is blanked) and one held
    by all entries but 2.
    """
    pytest.importorskip("cyclops")
    model = _hand_built(test_outcomes=20).model
    plain = validated(model, validation_data(600, 150))
    recalibrated = validated(model, validation_data(600, 150), recalibrate="slope")
    # Three entries with the outcome: everything that depends on outcomes is withheld.
    withheld = validated(model, validation_data(300, 3))
    folder = tmp_path_factory.mktemp("collected")
    return {
        "plain": plain,
        "recalibrated": recalibrated,
        "withheld": withheld,
        "not external": _same_source(plain),
        "collected": _collected(recalibrated, folder / "recalibrated"),
        "collected withheld": _collected(withheld, folder / "withheld"),
    }


@pytest.fixture(scope="module")
def results_html(results: dict[str, ValidationResult]) -> Callable[[str], str]:
    """Default (min_cell_count=5) HTML reports for ``results``, cached per worker.

    Built from the worker's own ``results`` fixture so ``provenance.created`` timestamps
    stay consistent between ``"recalibrated"`` and ``"collected"`` across minute boundaries.
    """
    cache: dict[str, str] = {}

    def _get(case: str) -> str:
        text = cache.get(case)
        if text is None:
            with tempfile.TemporaryDirectory() as folder:
                text = _write(results[case], Path(folder))
            cache[case] = text
        return text

    return _get


def _write(result: ValidationResult, folder: Path, minimum: int = 5) -> str:
    path = folder / "validation.html"
    result.report(path, min_cell_count=minimum)
    return path.read_text(encoding="utf-8")


def _section_ids(parser: _Strict) -> list[str]:
    return [
        a["id"] or ""
        for tag, a in parser.tags
        if tag == "section" and a.get("id") and not a.get("class")
    ]


# --- Structure -----------------------------------------------------------------------------------


@cyclops
@pytest.mark.parametrize(
    "case",
    ["plain", "recalibrated", "withheld", "not external", "collected", "collected withheld"],
)
def test_every_section_is_there_for_every_kind_of_validation(
    results: dict[str, ValidationResult],
    results_html: Callable[[str], str],
    case: str,
) -> None:
    result = results[case]
    text = results_html(case)
    assert text.startswith("<!DOCTYPE html>")
    parser = _parse(text)
    assert parser.errors == [] and parser.stack == []
    ids = [a["id"] for _, a in parser.tags if a.get("id")]
    assert len(ids) == len(set(ids))
    sections = _section_ids(parser)
    recalibrated = result.recalibration is not None
    expected = [*SECTIONS[:5], *(["recalibration"] if recalibrated else []), "checklist"]
    assert sections == [*expected, "reproduce"]
    # The checklist: the items that apply to an evaluation, in order, each marked.
    shown = [a["id"] for tag, a in parser.tags if tag == "section" and a.get("class") == "item"]
    assert shown == [f"item-{n}" for n in EVALUATION_ITEMS]
    assert text.count('<p class="status status-') == len(EVALUATION_ITEMS)
    assert "BMJ 2024;385:e078378" in text
    # Self-contained: no script, no request to the network, links only inside the page.
    names = {tag for tag, _ in parser.tags}
    assert not names & {"script", "link", "iframe", "object", "embed", "base", "form"}
    for _, attributes in parser.tags:
        if "src" in attributes:
            assert (attributes["src"] or "").startswith("data:image/png;base64,")
        if "href" in attributes:
            assert (attributes["href"] or "").startswith("#")
    # Every count shown directly is allowed.
    for count in parser.counts:
        assert count == "suppressed" or _allowed(int(count)), count
    # Provenance.
    assert result.provenance.spec_hash in text
    assert result.model.provenance.spec_hash in text
    assert f"prognos {result.provenance.prognos_version}" in text


@cyclops
def test_the_report_says_plainly_whether_the_validation_is_external(
    results_html: Callable[[str], str],
) -> None:
    text = results_html("not external")
    assert "This is not an external validation." in text
    text = results_html("plain")
    assert "This is not an external validation." not in text
    # The hand-built model records no development database.
    assert "records no development database" in text


def test_an_external_validation_names_the_development_database(
    model: pg.Model, tmp_path: Path
) -> None:
    columns, outcome = draw(1_000, 0.3, 0.4, 5.0, 0.6, seed=4)
    text = _write(_validate(model, columns, outcome, source("site_b", "Site B")), tmp_path)
    assert "This is an external validation" in text and "site_dev" in text
    text = _write(_validate(model, columns, outcome, DEVELOPMENT), tmp_path)
    assert "This is not an external validation." in text


@cyclops
def test_performance_sits_beside_the_development_and_the_figures_are_embedded(
    results: dict[str, ValidationResult], results_html: Callable[[str], str]
) -> None:
    pytest.importorskip("matplotlib")
    result = results["recalibrated"]
    text = results_html("recalibrated")
    parser = _parse(text)
    tables = [t for t in parser.tables if t and t[0][:1] == ["metric"]]
    # Performance, beside the development's test set, and the recalibration.
    assert tables[0][0] == ["metric", "This validation", "At development, test set"]
    assert tables[1][0] == ["metric", "Original model", "Recalibrated, cross-fitted"]
    auroc = result.evaluation.metric("auroc")
    assert auroc.value is not None
    assert f"{auroc.value:.3f}" in text
    # Six standard plots (no subgroups for this data: no age groups), then the
    # calibration before and after recalibration.
    assert text.count('<img src="data:image/png;base64,') >= 7
    assert "Calibration after recalibration, cross-fitted." in text
    assert "Cross-fitted performance." in text


def test_coverage_lists_the_absent_and_shifted_covariates_by_weight(
    model: pg.Model, tmp_path: Path
) -> None:
    # Here nobody has covariate 2 and covariate 1 is twice as common as in development.
    columns, outcome = draw(3_000, 0.6, 0.0, 5.0, 0.6, seed=2)
    text = _write(_validate(model, columns, outcome, source("site_b", "Site B")), tmp_path)
    parser = _parse(text)
    (table,) = [t for t in parser.tables if t and t[0][:1] == ["covariate"]]
    rows = table[1:]
    statuses = {r[0]: r[6] for r in rows}
    assert statuses["binary b"] == "absent"
    assert statuses["binary a"] == "shifted"
    weights = [abs(float(r[3])) for r in rows]
    assert weights == sorted(weights, reverse=True)
    assert "Of the 3 covariates the model uses, 1 is present" in text


@cyclops
def test_a_withheld_validation_shows_no_performance_and_no_figure(
    results_html: Callable[[str], str],
) -> None:
    for case in ("withheld", "collected withheld"):
        text = results_html(case)
        assert "Performance is left out" in text
        assert "<img" not in text
        parser = _parse(text)
        assert not [t for t in parser.tables if t and t[0][:1] == ["metric"]]
        assert not [t for t in parser.tables if t and t[0][:1] == ["group"]]


@cyclops
def test_a_large_minimum_withholds_the_recalibration_and_says_why(
    results: dict[str, ValidationResult], tmp_path: Path
) -> None:
    text = _write(results["recalibrated"], tmp_path, minimum=2_500)
    assert "The recalibration is withheld" in text
    parameters = results["recalibrated"].recalibration.parameters  # type: ignore[union-attr]
    assert all(f"{value:.6g}" not in text for value in parameters.values())


@cyclops
@pytest.mark.slow
def test_a_collected_validation_shows_what_the_original_shows(
    results_html: Callable[[str], str],
) -> None:
    """Applying the rules again to cells an export already suppressed changes nothing."""
    original = _parse(results_html("recalibrated"))
    collected = _parse(results_html("collected"))
    # The tables of the population, the diagnostics, the coverage, the performance and the
    # recalibration are the same, cell for cell.
    assert collected.tables == original.tables


def test_the_minimum_is_checked(model: pg.Model, tmp_path: Path) -> None:
    columns, outcome = draw(500, 0.3, 0.4, 5.0, 0.6, seed=5)
    result = _validate(model, columns, outcome, None)
    with pytest.raises(SpecError, match="negative"):
        write_validation_report(result, tmp_path / "r.html", min_cell_count=-1)
    with pytest.raises(SpecError, match="whole number"):
        write_validation_report(result, tmp_path / "r.html", min_cell_count=2.5)  # type: ignore[arg-type]
    # Missing parent folders are created automatically; a file as parent raises DataError.
    nested = tmp_path / "no" / "r.html"
    write_validation_report(result, nested)
    assert nested.is_file()
    blocker = tmp_path / "blocker"
    blocker.write_text("file", encoding="utf-8")
    with pytest.raises(DataError, match="folder"):
        write_validation_report(result, blocker / "r.html")


def test_a_name_is_escaped(model: pg.Model, tmp_path: Path) -> None:
    columns, outcome = draw(500, 0.3, 0.4, 5.0, 0.6, seed=5)
    result = _validate(model, columns, outcome, source("<b>site</b>", None))
    text = _write(result, tmp_path)
    assert "<b>site</b>" not in text and "&lt;b&gt;site&lt;/b&gt;" in text
    assert _parse(text).errors == []


# --- The same numbers as the export --------------------------------------------------------------


def _csv(folder: Path, table: str) -> list[dict[str, str]]:
    with (folder / f"{table}.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _number(text: str, digits: int = 3) -> str:
    return "missing" if text == "" else f"{float(text):.{digits}f}"


def _metric(row: dict[str, str]) -> str:
    if row["value"] == "":
        return f"not estimated: {row['reason']}"
    text = f"{float(row['value']):.3f}"
    if row["lower"] != "" and row["upper"] != "":
        text += f" ({float(row['lower']):.3f} to {float(row['upper']):.3f})"
    return text


def _check_same_numbers(text: str, folder: Path) -> None:
    """Every number of the report that the export also holds is the export's number."""
    parser = _parse(text)

    (attrition,) = [t for t in _tables_in(parser, "population") if t[0][0] == "step"]
    exported = _csv(folder, "attrition")
    assert len(attrition) - 1 == len(exported)
    for row, other in zip(attrition[1:], exported, strict=True):
        assert [_int(c) for c in row[1:5]] == [
            None if other[c] == "" else int(other[c])
            for c in ("entries", "persons", "outcomes", "removed_entries")
        ]

    evaluations = {r["label"]: r for r in _csv(folder, "evaluation")}
    (sizes,) = _tables_in(parser, "item-21")
    label_of = {"Validation": "validation", "Recalibrated, cross-fitted": "recalibrated"}
    assert len(sizes) - 1 == len(evaluations)
    for row in sizes[1:]:
        other = evaluations[label_of[row[0]]]
        assert (_int(row[1]), _int(row[2])) == tuple(
            None if other[c] == "" else int(other[c]) for c in ("n", "n_outcomes")
        )

    metrics = {(r["label"], r["metric"], r["subgroup"]): r for r in _csv(folder, "metric")}
    metric_of = {text: name for name, text in _METRIC_TEXT.items()}
    tables = [t for t in parser.tables if t and t[0][:1] == ["metric"]]
    shown = evaluations["validation"]["n_outcomes"] != ""
    assert bool(tables) == shown
    column_label = {
        "This validation": "validation",
        "Original model": "validation",
        "Recalibrated, cross-fitted": "recalibrated",
    }
    for table in tables:
        for row in table[1:]:
            for header, cell in zip(table[0][1:], row[1:], strict=True):
                if header not in column_label:
                    continue  # the development column, checked against the model below
                assert cell == _metric(metrics[(column_label[header], metric_of[row[0]], "")])

    if shown:
        (groups,) = [t for t in _tables_in(parser, "performance") if t[0][0] == "group"]
        calibration = [r for r in _csv(folder, "calibration") if r["label"] == "validation"]
        assert len(groups) - 1 == len(calibration)
        for row, other in zip(groups[1:], calibration, strict=True):
            assert row[0] == other["risk_group"]
            assert (_int(row[1]), _int(row[2])) == (int(other["n"]), int(other["n_outcomes"]))
            assert row[3] == _number(other["mean_risk"])
            assert row[4] == _number(other["observed_risk"])
        thresholds = {
            f"{float(r['threshold']):.2f}": r
            for r in _csv(folder, "threshold")
            if r["label"] == "validation"
        }
        for table in [t for t in _tables_in(parser, "performance") if t[0][0] == "threshold"]:
            for row in table[1:]:
                other = thresholds[row[0]]
                flagged = int(other["true_positives"]) + int(other["false_positives"])
                assert row[1] == f"{100 * flagged / int(evaluations['validation']['n']):.1f}"
                assert row[2] == _number(other["sensitivity"])
                assert row[6] == _number(other["net_benefit"])

    coverage = {r["name"]: r for r in _csv(folder, "coverage")}
    for table in [t for t in _tables_in(parser, "coverage") if t[0][0] == "covariate"]:
        for row in table[1:]:
            other = coverage[row[0]]
            assert row[4] == _number(other["development_mean"])
            assert row[5] == _number(other["validation_mean"])
            assert row[6] == (other["status"] or "not shown")

    checks = [t for t in parser.tables if t and t[0] == ["status", "check", "value", "message"]]
    diagnostics = _csv(folder, "diagnostic")
    appendix = checks[0]
    assert len(appendix) - 1 == len(diagnostics)
    for row, other in zip(appendix[1:], diagnostics, strict=True):
        value = "" if other["value"] == "" else f"{float(other['value']):.4g}"
        assert row == [other["status"], other["check_id"], value, other["message"]]

    recalibration = _csv(folder, "recalibration")
    fitted = [t for t in _tables_in(parser, "recalibration") if t[0][0] == "parameter"]
    assert len(fitted) == len(recalibration)
    for table in fitted:
        values = {row[0]: row[1] for row in table[1:]}
        (other,) = recalibration
        for name in values:
            assert values[name] == f"{float(other[name]):.6g}"


@cyclops
@pytest.mark.parametrize("case", ["plain", "recalibrated", "withheld", "not external"])
@pytest.mark.parametrize("minimum", [0, 5, 11])
def test_the_report_and_the_export_show_the_same_numbers(
    results: dict[str, ValidationResult],
    results_html: Callable[[str], str],
    case: str,
    minimum: int,
    tmp_path: Path,
) -> None:
    result = results[case]
    export_validation(result, tmp_path / "export", min_cell_count=minimum)
    text = results_html(case) if minimum == 5 else _write(result, tmp_path, minimum)
    _check_same_numbers(text, tmp_path / "export")
    shared = shareable_validation(result, min_cell_count=minimum)
    assert (shared.n_outcomes is None) == ("Performance is left out" in text)


@cyclops
def test_a_collected_validation_and_its_export_show_the_same_numbers(
    results: dict[str, ValidationResult],
    results_html: Callable[[str], str],
    tmp_path: Path,
) -> None:
    for case in ("collected", "collected withheld"):
        export_validation(results[case], tmp_path / case, min_cell_count=5)
        _check_same_numbers(results_html(case), tmp_path / case)


# --- Journey 4 on Eunomia: a model built from coefficients ---------------------------------------


@pytest.fixture
def cdm(site_file: Path) -> Iterator[pg.CdmDatabase]:  # noqa: F811
    database = pg.connect(site_file, name="site_a")
    try:
        yield database
    finally:
        database.close()


@pytest.mark.slow
def test_journey_4_report_of_a_published_score(
    cdm: pg.CdmDatabase,
    model_folder: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    model = pg.Model.load(model_folder)
    validation = pg.validate(
        model, cdm, target=pg.Cohort(10), outcome=pg.Cohort(11), cohorts=SITE_ITEMS
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        recalibration = pg.recalibrate(validation, method="slope")
    result = validation._with_recalibration(recalibration)
    started = time.perf_counter()
    text = _write(result, tmp_path)
    seconds = time.perf_counter() - started
    parser = _parse(text)
    assert parser.errors == [] and parser.stack == []
    assert _section_ids(parser) == [*SECTIONS[:5], "recalibration", "checklist", "reproduce"]
    assert "built from published coefficients" in text
    assert "At development, test set" not in text
    assert "No development mean is known" in text
    # Six items, all present here, under the model's names.
    (coverage,) = [t for t in parser.tables if t and t[0][:1] == ["covariate"]]
    assert len(coverage) - 1 == 6 and {r[6] for r in coverage[1:]} == {"present"}
    export_validation(result, tmp_path / "export", min_cell_count=5)
    _check_same_numbers(text, tmp_path / "export")
    # Written from the run in a few seconds at most, a few hundred kilobytes.
    assert seconds < 30
    assert len(text.encode()) < 3_000_000
    # After recalibrate, the recalibration writes the report that includes it; the
    # validation's own report has no such section.
    recalibration.report(tmp_path / "recalibration.html")
    assert (tmp_path / "recalibration.html").read_text() == text
    validation.report(tmp_path / "plain.html")
    assert 'id="recalibration"' not in (tmp_path / "plain.html").read_text()


@cyclops
@pytest.mark.slow
def test_survival_validation_html_report_and_anchored_recalibration(tmp_path: Path) -> None:
    import html
    import re

    from tests.sharing_audit import (
        small_cells_survival_development,
        small_cells_survival_validation,
    )

    pytest.importorskip("cyclops")
    dev = small_cells_survival_development(horizons=(90, 365))
    shown = small_cells_survival_validation(
        dev.model,
        horizons=(90, 365),
        recalibrate="slope",
        recalibrate_horizon=90,
    )
    (tmp_path / "shown").mkdir()
    text = _write(shown, tmp_path / "shown")
    parser = _parse(text)
    assert parser.errors == [] and parser.stack == []
    plain = html.unescape(text)
    assert "as a binary outcome" not in plain
    assert "AUROC and AUPRC" not in plain
    assert "Precision-recall curve" not in plain
    item_23a = re.search(r'id="item-23a">(.*?)</section>', plain, re.S)
    assert item_23a is not None and "Uno's C-index" in item_23a.group(1)
    assert "AUROC" not in item_23a.group(1)
    recal_sec = re.search(r'id="recalibration">(.*?)</section>', plain, re.S)
    assert recal_sec is not None
    for expected in (
        "reference horizon (days)",
        "cloglog(risk(90))",
        "Calibration before recalibration (original model) at day 90.",
        "day 90",
        "day 365",
    ):
        assert expected in recal_sec.group(1)

    withheld = small_cells_survival_validation(
        dev.model,
        horizons=(60, 365),
        outcomes=40,
        early_events=3,
        censored_count=40,
        recalibrate="intercept",
        recalibrate_horizon=60,
    )
    assert withheld.recalibration is not None
    leak_val = str(withheld.recalibration.parameters["intercept"])
    (tmp_path / "withheld").mkdir()
    text_w = _write(withheld, tmp_path / "withheld")
    plain_w = html.unescape(text_w)
    recal_w = re.search(r'id="recalibration">(.*?)</section>', plain_w, re.S)
    assert recal_w is not None
    assert "reference horizon (day 60)" in recal_w.group(1)
    assert leak_val not in recal_w.group(1)

    # Wording check: CITL is probability scale, cloglog is intercept/slope.
    assert (
        "Calibration: calibration-in-the-large, "
        "complementary log-log calibration intercept and slope" in plain
    )
    assert "method <code>slope</code>, anchored at day 90" in text
    # Unanchored (ref_h=None) survival recalibration prose omits dangling comma and "anchored)".
    from prognos._validation import Recalibration

    assert shown.recalibration is not None
    recal_none = Recalibration._create(
        validation=shown,
        model=shown.recalibration.model,
        evaluation=shown.recalibration.evaluation,
        method="intercept",
        parameters={"intercept": 0.1},
        provenance=shown.recalibration.provenance,
        reference_horizon=None,
    )
    (tmp_path / "unanchored").mkdir()
    text_un = _write(shown._with_recalibration(recal_none), tmp_path / "unanchored")
    assert "Recalibration-in-the-large (method <code>intercept</code>):" in text_un
    assert ",):" not in text_un
