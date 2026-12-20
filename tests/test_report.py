"""The HTML report: valid, self-contained, complete by TRIPOD+AI, escaped, no small counts."""

from __future__ import annotations

import csv
import importlib.util
import itertools
import math
import re
import sys
import tempfile
import warnings
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import prognos as pg
from prognos._analysis import DevelopmentResult
from prognos._errors import SpecError
from prognos._evaluation import evaluate
from prognos._export import shareable_evaluation
from prognos._model import Predictions
from prognos._report import _LABEL_TEXT, _METRIC_TEXT, _THRESHOLDS_SHOWN, TRIPOD_AI

PROBLEM = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
NASTY = "<script>alert(1)</script>"

# The 52 parts of the TRIPOD+AI checklist (Collins et al. 2024, BMJ 385:e078378), typed
# from the published checklist independently of the module.
CHECKLIST_ITEMS = (
    "1 2 3a 3b 3c 4 5a 5b 6a 6b 6c 7 8a 8b 8c 9a 9b 9c 10 11 12a 12b 12c 12d 12e 12f 12g "
    "13 14 15 16 17 18a 18b 18c 18d 18e 18f 19 20a 20b 20c 21 22 23a 23b 24 25 26 27a 27b 27c"
).split()


def _develop(
    cdm: pg.CdmDatabase,
    cdm_cache: Path,
    **options: Any,  # noqa: ANN401
) -> DevelopmentResult:
    pytest.importorskip("cyclops")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pg.develop(options.pop("problem", PROBLEM), cdm, cache=cdm_cache, **options)


@pytest.fixture(scope="module")
def journey(eunomia_development: DevelopmentResult) -> DevelopmentResult:
    return eunomia_development


@pytest.fixture(scope="module")
def journey_html(journey: DevelopmentResult, tmp_path_factory: pytest.TempPathFactory) -> str:
    from .conftest import _cached_text, _shared_root

    def _build() -> str:
        with tempfile.TemporaryDirectory() as folder:
            return _write(journey, Path(folder))

    return _cached_text(_shared_root(tmp_path_factory), "report_journey_html_5", _build)


@pytest.fixture(scope="module")
def small(
    _session_cdm: pg.CdmDatabase,
    eunomia_cache: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> DevelopmentResult:
    """A development on 300 sampled people: small groups, and a cohort with a nasty name."""
    from .conftest import _cached_development, _shared_root

    def _build() -> DevelopmentResult:
        problem = pg.Problem(
            target=pg.Cohort(1, name=NASTY),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
        )
        return _develop(_session_cdm, eunomia_cache, problem=problem, max_persons=300)

    return _cached_development(_shared_root(tmp_path_factory), "report_small", _build)


def _write(result: DevelopmentResult, tmp_path: Path, **options: Any) -> str:  # noqa: ANN401
    path = tmp_path / "report.html"
    result.report(path, **options)
    return path.read_text(encoding="utf-8")


# Parsing -----------------------------------------------------------------------------------

VOID = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "source",
    "track",
    "wbr",
}


class _Strict(HTMLParser):
    """Checks nesting and records counts, table cells, sources and links."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.doctype: str | None = None
        self.counts: list[str] = []
        self._in_count = 0
        self.tables: list[list[list[str]]] = []
        self._cell: list[str] | None = None
        self._section: list[str] = []
        self.table_sections: list[str] = []

    def handle_decl(self, decl: str) -> None:
        self.doctype = decl

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        self.tags.append((tag, attributes))
        if tag == "section" and attributes.get("id"):
            self._section.append(attributes["id"] or "")
        elif tag == "section":
            self._section.append(self._section[-1] if self._section else "")
        if tag not in VOID:
            self.stack.append(tag)
        if tag == "span" and "count" in (attributes.get("class") or "").split():
            self._in_count = 1
            self.counts.append("")
        if tag == "table":
            self.tables.append([])
            self.table_sections.append(self._section[-1] if self._section else "")
        if tag == "tr":
            self.tables[-1].append([])
        if tag in ("td", "th"):
            self._cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"</{tag}> closes {self.stack[-1:]}")
            return
        self.stack.pop()
        if tag == "section":
            self._section.pop()
        if tag == "span" and self._in_count:
            self._in_count = 0
        if tag in ("td", "th") and self._cell is not None:
            self.tables[-1][-1].append("".join(self._cell).strip())
            self._cell = None

    def handle_data(self, data: str) -> None:
        if self._in_count:
            self.counts[-1] += data
        if self._cell is not None:
            self._cell.append(data)


def _parse(text: str) -> _Strict:
    parser = _Strict()
    parser.feed(text)
    parser.close()
    return parser


def _tables_in(parser: _Strict, section: str) -> list[list[list[str]]]:
    return [t for t, s in zip(parser.tables, parser.table_sections, strict=True) if s == section]


def _int(cell: str) -> int | None:
    return None if cell == "suppressed" else int(cell)


def _allowed(value: int, minimum: int = 5) -> bool:
    return value == 0 or abs(value) >= minimum


# Structure ---------------------------------------------------------------------------------


@pytest.mark.cyclops
def test_the_report_is_valid_html5(journey_html: str) -> None:
    text = journey_html
    assert text.startswith("<!DOCTYPE html>")
    parser = _parse(text)
    assert parser.doctype == "DOCTYPE html"
    assert parser.errors == []
    assert parser.stack == []
    names = [tag for tag, _ in parser.tags]
    assert names[:2] == ["html", "head"]
    assert names.count("html") == names.count("head") == names.count("body") == 1
    assert names.count("title") == 1 and names.count("main") == 1
    assert dict(parser.tags[0][1]) == {"lang": "en"}
    assert ("meta", {"charset": "utf-8"}) in parser.tags
    ids = [a["id"] for _, a in parser.tags if a.get("id")]
    assert len(ids) == len(set(ids))
    assert all(a.get("alt") for tag, a in parser.tags if tag == "img")


@pytest.mark.cyclops
def test_the_report_makes_no_external_reference(journey_html: str) -> None:
    text = journey_html
    parser = _parse(text)
    names = {tag for tag, _ in parser.tags}
    assert not names & {"script", "link", "iframe", "object", "embed", "base", "form"}
    for _, attributes in parser.tags:
        if "src" in attributes:
            assert (attributes["src"] or "").startswith("data:image/png;base64,")
        if "href" in attributes:
            assert (attributes["href"] or "").startswith("#")
        assert not any(name.startswith("on") for name in attributes)
    stripped = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", text)
    assert "http" not in stripped.lower()
    assert "url(" not in stripped and "@import" not in stripped
    assert "<script" not in stripped.lower()


@pytest.mark.cyclops
def test_the_report_has_every_tripod_ai_item(journey_html: str) -> None:
    text = journey_html
    numbers = [number for _, items in TRIPOD_AI for number, *_ in items]
    assert numbers == CHECKLIST_ITEMS
    for _, items in TRIPOD_AI:
        for number, topic, item_text, _ in items:
            assert f'<section class="item" id="item-{number}">' in text
            assert f'<span class="num">{number}</span> {topic}</h3>' in text
            assert item_text.replace("'", "&#x27;") in text
    assert text.count('<section class="item"') == 52
    assert "BMJ 2024;385:e078378" in text


@pytest.mark.cyclops
def test_the_report_states_version_seed_and_specification_hash(
    journey: DevelopmentResult, journey_html: str
) -> None:
    text = journey_html
    provenance = journey.provenance
    assert f"prognos {provenance.prognos_version}" in text
    assert f"seed {provenance.seed}" in text
    assert provenance.spec_hash in text


@pytest.mark.cyclops
def test_the_report_embeds_the_figures(journey_html: str) -> None:
    pytest.importorskip("matplotlib")
    text = journey_html
    assert text.count('<img src="data:image/png;base64,') == 6
    assert "prognos[plots]" not in text


@pytest.mark.cyclops
def test_without_matplotlib_the_report_has_tables_and_says_how_to_get_figures(
    journey: DevelopmentResult, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in [m for m in sys.modules if m == "matplotlib" or m.startswith("matplotlib.")]:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    text = _write(journey, tmp_path)
    assert "<img" not in text
    assert (
        "pip install &quot;prognos[plots]&quot;" in text or 'pip install "prognos[plots]"' in text
    )
    assert "Calibration on the test set" in text


@pytest.mark.cyclops
def test_the_report_shows_the_test_metrics_and_the_coefficients(
    journey: DevelopmentResult, journey_html: str
) -> None:
    text = journey_html
    auroc = journey.evaluation["test"].metric("auroc")
    assert auroc.value is not None and auroc.lower is not None and auroc.upper is not None
    assert f"{auroc.value:.3f}" in text and f"({auroc.lower:.3f} to {auroc.upper:.3f})" in text
    importance = journey.model.importance
    assert importance is not None
    for row in importance.to_pylist():
        assert f"{row['value']:.6g}" in text


def test_a_negative_minimum_cell_count_is_refused(tmp_path: Path) -> None:
    from prognos._report import write_report

    with pytest.raises(SpecError, match="negative"):
        write_report(None, tmp_path / "r.html", min_cell_count=-1)  # type: ignore[arg-type]


# Escaping ----------------------------------------------------------------------------------


@pytest.mark.cyclops
def test_a_cohort_name_is_escaped(small: DevelopmentResult, tmp_path: Path) -> None:
    text = _write(small, tmp_path)
    assert NASTY not in text
    assert "<script" not in text.lower()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in text
    assert _parse(text).errors == []


# Small counts ------------------------------------------------------------------------------


def _check_no_small_count(text: str, minimum: int) -> None:
    parser = _parse(text)
    # Every count shown directly.
    assert parser.counts, "the report shows counts"
    for count in parser.counts:
        assert count == "suppressed" or _allowed(int(count), minimum), count

    # Attrition: no difference of two shown rows is small.
    (attrition,) = _tables_in(parser, "item-20a")
    rows = attrition[1:]
    for column in (1, 2, 3):
        shown = [v for r in rows if (v := _int(r[column])) is not None]
        for a in shown:
            for b in shown:
                assert _allowed(a - b, minimum)
    final_entries = _int(rows[-1][1])
    assert final_entries is not None

    # Train and test add up to the population: what is shown of them leaves no small rest.
    final_events = _int(rows[-1][3])
    (sizes,) = _tables_in(parser, "item-21")
    parts = {r[0]: (_int(r[2]), _int(r[3])) for r in sizes[1:]}
    # Without a test set, the tables of item 23a are of the cross-validated rows.
    main = "Test set" if "Test set" in parts else "Training rows, cross-validated"
    test_n, test_events = parts[main]
    train_n, train_events = parts["Training rows, apparent"]
    for n, events in parts.values():
        assert n is not None or events is None
        if n is not None and events is not None:
            assert _allowed(events, minimum) and _allowed(n - events, minimum)
    for shown in ([test_n], [train_n], [test_n, train_n]):
        if None not in shown:
            assert _allowed(final_entries - sum(v or 0 for v in shown), minimum)
    if final_events is not None:
        for pair in ([(test_n, test_events)], [(train_n, train_events)]):
            (n, events) = pair[0]
            if n is not None and events is not None:
                assert _allowed(final_events - events, minimum)
                assert _allowed((final_entries - final_events) - (n - events), minimum)

    performance = _tables_in(parser, "item-23a")
    if not performance or test_events is None:
        return
    assert test_n is not None
    for table in performance:
        header = table[0]
        if header[:3] == ["group", "entries", "with the outcome"]:
            _check_remainders([["", *r] for r in table[1:]], test_n, test_events, minimum)
        if header[:3] == ["subgroup", "entries", "with the outcome"]:
            by_variable: dict[str, list[list[str]]] = {}
            for row in table[1:]:
                by_variable.setdefault(row[0].split(":")[0], []).append(row)
            for levels in by_variable.values():
                _check_remainders([["", *r] for r in levels], test_n, test_events, minimum)
        if header[:2] == ["threshold", "% flagged"]:
            without = test_n - test_events
            cuts = [(test_events, without)]
            for row in table[1:]:
                sensitivity, specificity = float(row[2]), float(row[3])
                cuts.append((round(sensitivity * test_events), round((1 - specificity) * without)))
            cuts.append((0, 0))
            for (a, b), (c, d) in itertools.pairwise(cuts):
                assert _allowed(a - c, minimum) and _allowed(b - d, minimum)

    binary_demos = [
        t
        for t in _tables_in(parser, "item-20b")
        if t[0][:3] == ["covariate", "entries", "% of entries"]
    ]
    assert len(binary_demos) == 1
    demographics = binary_demos[0]
    sex = [["", "", r[1], r[3]] for r in demographics[1:] if r[0].startswith("sex")]
    if final_events is not None:
        _check_remainders(sex, final_entries, final_events, minimum)


def _check_remainders(rows: list[list[str]], total: int, events: int, minimum: int) -> None:
    """The blanked rows of levels that add up to a total must add up to 0 or the minimum."""
    shown_n = [_int(r[2]) for r in rows]
    shown_events = [_int(r[3]) for r in rows]
    for size, outcomes in zip(shown_n, shown_events, strict=True):
        if size is not None and outcomes is not None:
            assert _allowed(size - outcomes, minimum)
    if all(v is not None for v in shown_n):
        return
    hidden_n = total - sum(v for v in shown_n if v is not None)
    hidden_events = events - sum(v for v in shown_events if v is not None)
    assert _allowed(hidden_n, minimum)
    assert _allowed(hidden_events, minimum)
    assert _allowed(hidden_n - hidden_events, minimum)


@pytest.mark.cyclops
def test_a_result_with_small_groups_shows_no_count_from_1_to_4(
    small: DevelopmentResult, tmp_path: Path
) -> None:
    text = _write(small, tmp_path)
    assert "suppressed" in _parse(text).counts, "the sample has small groups to suppress"
    _check_no_small_count(text, 5)


@pytest.mark.cyclops
def test_journey_1_shows_no_count_below_a_large_minimum(
    journey: DevelopmentResult, tmp_path: Path
) -> None:
    text = _write(journey, tmp_path, min_cell_count=100)
    _check_no_small_count(text, 100)
    assert "Messages and values are left out" in text


@pytest.mark.cyclops
def test_too_few_outcomes_leaves_performance_out(
    cdm: pg.CdmDatabase, eunomia_cache: Path, tmp_path: Path, no_bootstrap: None
) -> None:
    result = _develop(cdm, eunomia_cache, max_persons=300)
    evaluations = result.evaluation.values()
    minimum = max(min(e.n_outcomes, e.n - e.n_outcomes) for e in evaluations) + 1
    text = _write(result, tmp_path, min_cell_count=minimum)
    assert "Performance is left out" in text
    assert "<img" not in text
    _check_no_small_count(text, minimum)
    assert "Performance by subgroup, test set:" not in text


@pytest.mark.cyclops
def test_an_exported_result_shows_its_subgroups(
    journey: DevelopmentResult, journey_html: str, tmp_path: Path
) -> None:
    exported = DevelopmentResult._create(
        analysis=journey.analysis,
        model=journey.model,
        evaluation=journey.evaluation,
        diagnostics=journey.diagnostics,
        data=None,
        partition=None,
        predictions=None,
        provenance=journey.provenance,
    )
    # The evaluation carries its subgroup sizes, so no predictions are needed to show them.
    text = _write(exported, tmp_path)
    assert "Performance by subgroup, test set:" in text
    _check_no_small_count(text, 5)
    with_predictions = _parse(journey_html)
    assert _tables_in(_parse(text), "item-23a") == _tables_in(with_predictions, "item-23a")


# The suppression of an evaluation, on simulated predictions -------------------------------


def _predictions(risk: np.ndarray[Any, Any], outcome: np.ndarray[Any, Any]) -> Predictions:
    n = risk.size
    table = pa.table(
        {
            "row_id": pa.array(np.arange(n), pa.int64()),
            "person_id": pa.array(np.arange(n), pa.int64()),
            "index_date": pa.array(np.zeros(n, dtype="datetime64[D]"), pa.date32()),
            "outcome": pa.array(outcome),
            "days_at_risk": pa.array(np.full(n, 365), pa.int32()),
            "age": pa.array(np.full(n, 50), pa.int16()),
            "sex": pa.array(np.full(n, "female")).dictionary_encode(),
            "risk": pa.array(risk),
        }
    )
    return Predictions._create(table, outcome_type="binary", horizons=[365], label="test")  # type: ignore[arg-type]


def _cumulative_from_top(groups: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Return the outcomes and others flagged at each group's lowest risk, highest first."""
    flagged, events, others = [], 0, 0
    for row in sorted(groups, key=lambda r: r["risk_group"], reverse=True):
        events += row["n_outcomes"]
        others += row["n"] - row["n_outcomes"]
        flagged.append((events, others))
    return flagged


@settings(max_examples=60, deadline=None)
@given(
    n=st.integers(20, 300),
    scale=st.sampled_from([0.02, 0.1, 0.4]),
    digits=st.integers(2, 4),
    minimum=st.integers(2, 11),
    seed=st.integers(0, 10_000),
)
def test_shared_evaluation_leaves_no_small_gap(
    n: int, scale: float, digits: int, minimum: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    risk = np.round(np.clip(rng.exponential(scale, n), 0.0, 0.99), digits)
    outcome = rng.random(n) < risk
    evaluation = evaluate(_predictions(risk, outcome), bootstrap_samples=0, subgroups=())
    # An evaluation whose own counts are small is withheld whole.
    assume(_allowed(evaluation.n_outcomes, minimum))
    assume(_allowed(evaluation.n - evaluation.n_outcomes, minimum))
    shared = shareable_evaluation(evaluation, min_cell_count=minimum)
    # Calibration groups are merged, never blanked: every group is shown and allowed, the
    # groups still add up to the total, and each merged group spans whole original groups.
    calibration = shared.calibration.to_pylist()
    original = evaluation.calibration.to_pylist()
    for row in calibration:
        for count in (row["n"], row["n_outcomes"], row["n"] - row["n_outcomes"]):
            assert count is not None and _allowed(count, minimum)
        assert row["observed_risk"] == pytest.approx(row["n_outcomes"] / row["n"])
        # Each is one person's risk.
        assert row["min_risk"] is None and row["max_risk"] is None
    assert sum(r["n"] for r in calibration) == evaluation.n
    assert sum(r["n_outcomes"] for r in calibration) == evaluation.n_outcomes
    assert [r["risk_group"] for r in calibration] == list(range(1, len(calibration) + 1))
    merged_tops = _cumulative_from_top(calibration)
    assert set(merged_tops) <= set(_cumulative_from_top(original))
    # Every cutoff a reader knows the counts at: the threshold rows shown, and each merged
    # group's lowest risk (placed here from the original groups, which the reader does
    # not see). No gap between neighbours, and so no difference of two, is small.
    lowest = {
        top: r["min_risk"]
        for top, r in zip(
            _cumulative_from_top(original),
            sorted(original, key=lambda r: r["risk_group"], reverse=True),
            strict=True,
        )
    }
    cuts = [(lowest[top], *top) for top in merged_tops]
    for row in shared.thresholds.to_pylist():
        if row["true_positives"] is not None:
            cuts.append((row["threshold"], row["true_positives"], row["false_positives"]))
    cuts.sort(key=lambda c: (c[0], -c[1] - c[2]))
    outcomes = [evaluation.n_outcomes, *(c[1] for c in cuts), 0]
    others = [evaluation.n - evaluation.n_outcomes, *(c[2] for c in cuts), 0]
    for flagged in (outcomes, others):
        assert all(_allowed(a - b, minimum) for a, b in itertools.pairwise(flagged))


def test_subgroup_metrics_are_shown_when_the_subgroup_is_large_enough() -> None:
    rng = np.random.default_rng(1)
    risk = rng.beta(1, 5, 200)
    outcome = rng.random(200) < risk
    predictions = _predictions(risk, outcome)
    table = predictions.to_arrow()
    sex = ["female"] * 120 + ["male"] * 77 + ["unknown"] * 3
    table = table.set_column(
        table.schema.get_field_index("sex"), "sex", pa.array(sex).dictionary_encode()
    )
    evaluation = evaluate(
        Predictions._create(table, outcome_type="binary", horizons=[365], label="test"),
        bootstrap_samples=0,
        subgroups=("sex",),
    )
    sizes = {r["subgroup"]: (r["n"], r["n_outcomes"]) for r in evaluation.subgroups.to_pylist()}
    assert sizes["sex=unknown"][0] == 3
    shared = shareable_evaluation(evaluation, min_cell_count=5)
    values = {
        r["subgroup"]: r["value"] for r in shared.metrics.to_pylist() if r["metric"] == "auroc"
    }
    reasons = {
        r["subgroup"]: r["reason"] for r in shared.metrics.to_pylist() if r["metric"] == "auroc"
    }
    assert values["sex=unknown"] is None and reasons["sex=unknown"] == "suppressed"
    # The 3 of unknown sex would be the total minus female and male: a second level goes.
    shown = {r["subgroup"]: r["n"] for r in shared.subgroups.to_pylist()}
    # A subgroup's metrics are shown exactly when its size is shown (milestone 3 review:
    # metrics beside a blanked size give the size back).
    for name in sizes:
        assert (values[name] is None) == (shown[name] is None), name
    assert shown["sex=unknown"] is None
    assert None in (shown["sex=female"], shown["sex=male"])


# An export and a report of the same result -------------------------------------------------
#
# Both show what prognos._export.shareable_development returns. Wherever both show a
# number they must show the same one, and neither may show or let one rebuild a small
# count: the export is checked by the auditor of tests/test_export.py, the report by
# _check_no_small_count above.


def _csv(directory: Path, table: str) -> list[dict[str, str]]:
    with (directory / f"{table}.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _csv_int(text: str) -> int | None:
    return None if text == "" else int(text)


def _same_metric(cell: str, row: dict[str, str]) -> None:
    if row["value"] == "":
        assert cell == f"not estimated: {row['reason']}", (cell, row)
        return
    text = f"{float(row['value']):.3f}"
    if row["lower"] != "" and row["upper"] != "":
        text += f" ({float(row['lower']):.3f} to {float(row['upper']):.3f})"
    assert cell == text, (cell, row)


def _same_number(cell: str, text: str, digits: int = 3) -> None:
    expected = "missing" if text == "" else f"{float(text):.{digits}f}"
    assert cell == expected, (cell, text)


def _check_same_numbers(text: str, directory: Path) -> None:
    """Every number of the report that the export also holds is the export's number."""
    parser = _parse(text)

    (attrition,) = _tables_in(parser, "item-20a")
    exported = _csv(directory, "attrition")
    assert len(attrition) - 1 == len(exported)
    columns = ("entries", "persons", "outcomes", "removed_entries")
    for row, other in zip(attrition[1:], exported, strict=True):
        assert [_int(c) for c in row[1:5]] == [_csv_int(other[c]) for c in columns]

    evaluations = {r["label"]: r for r in _csv(directory, "evaluation")}
    label_of = {text: label for label, text in _LABEL_TEXT.items()}
    (sizes,) = _tables_in(parser, "item-21")
    assert len(sizes) - 1 == len([label for label in evaluations if label in _LABEL_TEXT])
    for row in sizes[1:]:
        other = evaluations[label_of[row[0]]]
        assert (_int(row[2]), _int(row[3])) == (_csv_int(other["n"]), _csv_int(other["n_outcomes"]))

    metrics = {(r["label"], r["metric"], r["subgroup"]): r for r in _csv(directory, "metric")}
    metric_of = {text: name for name, text in _METRIC_TEXT.items()}
    performance = _tables_in(parser, "item-23a")
    shown_any = any(r["n_outcomes"] != "" for r in evaluations.values())
    assert bool(performance) == shown_any
    tables = {table[0][0]: table for table in performance}
    if performance:
        table = tables["metric"]
        labels = [label_of[h] for h in table[0][1:]]
        for row in table[1:]:
            for label, cell in zip(labels, row[1:], strict=True):
                _same_metric(cell, metrics[(label, metric_of[row[0]], "")])
    test_shown = evaluations.get("test", {}).get("n_outcomes", "") != ""
    assert ("group" in tables) == test_shown
    if test_shown:
        calibration = [r for r in _csv(directory, "calibration") if r["label"] == "test"]
        rows = tables["group"][1:]
        assert len(rows) == len(calibration)
        for row, other in zip(rows, calibration, strict=True):
            assert row[0] == other["risk_group"]
            assert (_int(row[1]), _int(row[2])) == (
                _csv_int(other["n"]),
                _csv_int(other["n_outcomes"]),
            )
            _same_number(row[3], other["mean_risk"])
            _same_number(row[4], other["observed_risk"])
            assert row[5] == f"{float(other['lower']):.3f} to {float(other['upper']):.3f}"

        thresholds = [r for r in _csv(directory, "threshold") if r["label"] == "test"]
        reported = {row[0]: row for row in tables.get("threshold", [[]])[1:]}
        test_n = int(evaluations["test"]["n"])
        for other in thresholds:
            t = float(other["threshold"])
            if not any(math.isclose(t, s) for s in _THRESHOLDS_SHOWN):
                continue
            key = f"{t:.2f}"
            if other["true_positives"] == "":
                assert key not in reported, key
                continue
            row = reported[key]
            flagged = int(other["true_positives"]) + int(other["false_positives"])
            assert row[1] == f"{100 * flagged / test_n:.1f}"
            ratios = (
                "sensitivity",
                "specificity",
                "positive_predictive_value",
                "negative_predictive_value",
                "net_benefit",
            )
            for cell, name in zip(row[2:], ratios, strict=True):
                _same_number(cell, other[name])

        subgroups = [r for r in _csv(directory, "subgroup") if r["label"] == "test"]
        rows = tables.get("subgroup", [[]])[1:]
        assert len(rows) == len(subgroups)
        for row, other in zip(rows, subgroups, strict=True):
            name = other["subgroup"]
            assert row[0] == name.replace("=", ": ").replace("_", " ")
            assert (_int(row[1]), _int(row[2])) == (
                _csv_int(other["n"]),
                _csv_int(other["n_outcomes"]),
            )
            for cell, metric in zip(
                row[3:], ("auroc", "observed_expected_ratio", "calibration_slope"), strict=True
            ):
                _same_metric(cell, metrics[("test", metric, name)])

    demo_tables = [t for t in _tables_in(parser, "item-20b") if t[0][0] == "covariate"]
    summary = [r for r in _csv(directory, "covariate_summary") if r["analysis"] == "Demographics"]
    by_name = {r["name"]: r for r in summary}
    seen_demo_rows = 0
    for demo_table in demo_tables:
        header = demo_table[0]
        seen_demo_rows += len(demo_table) - 1
        if header[2] == "% of entries":
            for row in demo_table[1:]:
                other = by_name[row[0]]
                assert [_int(row[1]), _int(row[3]), _int(row[4])] == [
                    _csv_int(other[c]) for c in ("count", "count_outcome", "count_no_outcome")
                ]
                expected = "missing" if other["mean"] == "" else f"{100 * float(other['mean']):.1f}"
                assert row[2] == expected
        else:
            for row in demo_table[1:]:
                other = by_name[row[0]]
                assert _int(row[1]) == _csv_int(other["count"])
                expected = "missing" if other["mean"] == "" else f"{float(other['mean']):.1f}"
                assert row[2] == expected
    assert seen_demo_rows == len(summary)

    # The appendix is the last table of checks; item 10 shows the sample-size ones too.
    checks = [t for t in parser.tables if t and t[0] == ["status", "check", "value", "message"]][-1]
    diagnostics = _csv(directory, "diagnostic")
    assert len(checks) - 1 == len(diagnostics)
    for row, other in zip(checks[1:], diagnostics, strict=True):
        value = "" if other["value"] == "" else f"{float(other['value']):.4g}"
        assert row == [other["status"], other["check_id"], value, other["message"]]

    tuning = _csv(directory, "tuning")
    candidates = [t for t in _tables_in(parser, "item-12c") if t[0][0] == "candidate"]
    assert len(candidates) == (1 if tuning else 0)
    for table in candidates:
        for row, other in zip(table[1:], tuning, strict=True):
            _same_number(row[2], other["score"], 4)


def _export_and_report(
    result: DevelopmentResult, tmp_path: Path, minimum: int
) -> tuple[str, Path, dict[str, list[dict[str, str]]]]:
    from tests.test_export import _population_of, _true_subgroup_sizes, audit

    result.export(tmp_path / "export", min_cell_count=minimum)
    data = audit(
        tmp_path / "export",
        minimum,
        development=True,
        population=_population_of(result),
        subgroup_sizes=_true_subgroup_sizes(result),
    )
    text = _write(result, tmp_path, min_cell_count=minimum)
    _check_no_small_count(text, minimum)
    _check_same_numbers(text, tmp_path / "export")
    return text, tmp_path / "export", data


@pytest.mark.cyclops
@pytest.mark.parametrize("minimum", [0, 5, 11, 100])
def test_journey_1_export_and_report_show_the_same_numbers(
    journey: DevelopmentResult, tmp_path: Path, minimum: int
) -> None:
    text, _, data = _export_and_report(journey, tmp_path, minimum)
    if minimum == 5:
        assert "Performance by subgroup, test set:" in text
        assert any(r["n"] != "" for r in data["subgroup"])


def _with_small_test_cells(result: DevelopmentResult) -> DevelopmentResult:
    """The result with test predictions that have 1 to 4 people in several cells.

    Of the 70 test entries (the first 20 with the outcome): 3 of unknown sex; 10 in their
    seventies, 5 with the outcome, while only 3 training entries are in their seventies;
    2 with the outcome have a risk of 0.505, between two thresholds, and 3 without it
    share the highest risk: together a calibration group of 2 with the outcome and 3
    without.
    """
    table = result.predictions["test"].to_arrow()
    n = table.num_rows
    outcome = table.column("outcome").to_pylist()
    assert n == 70 and outcome == [True] * 20 + [False] * 50
    risk = [0.505] * 2 + [0.3] * 18 + [0.1] * 31 + [0.3] * 16 + [0.97] * 3
    sex = [str(s) for s in table.column("sex").to_pylist()]
    sex[30:33] = ["unknown"] * 3
    age = table.column("age").to_pylist()
    age[0:5] = [75] * 5
    age[40:45] = [76] * 5
    for name, values, kind in (
        ("risk", risk, pa.float64()),
        ("sex", sex, pa.string()),
        ("age", age, pa.int16()),
    ):
        table = table.set_column(table.schema.get_field_index(name), name, pa.array(values, kind))
    test = Predictions._create(table, outcome_type="binary", horizons=[365], label="test")
    evaluation = dict(result.evaluation)
    evaluation["test"] = evaluate(test, bootstrap_samples=0)
    assert evaluation["test"].calibration.column("n").to_pylist() == [31, 34, 5]
    predictions = dict(result.predictions)
    predictions["test"] = test
    return DevelopmentResult._create(
        analysis=result.analysis,
        model=result.model,
        evaluation=evaluation,  # type: ignore[arg-type]
        diagnostics=result.diagnostics,
        data=result.data,
        partition=result.partition,
        predictions=predictions,  # type: ignore[arg-type]
        provenance=result.provenance,
    )


@pytest.fixture(scope="module")
def hand_built_results() -> dict[str, DevelopmentResult]:
    pytest.importorskip("cyclops")
    from tests.test_export import _hand_built

    plain = _hand_built(test_outcomes=20)
    return {
        "plain": plain,
        "small test cells": _with_small_test_cells(plain),
        "few test outcomes": _hand_built(test_outcomes=3, estimator=pg.LogisticRegression()),
    }


@pytest.mark.cyclops
@pytest.mark.parametrize("which", ["plain", "small test cells", "few test outcomes"])
@pytest.mark.parametrize("minimum", [5, 11])
def test_a_hand_built_export_and_report_show_the_same_numbers(
    hand_built_results: dict[str, DevelopmentResult], tmp_path: Path, which: str, minimum: int
) -> None:
    text, _, data = _export_and_report(hand_built_results[which], tmp_path, minimum)
    if which == "small test cells" and minimum == 5:
        # The group of 2 and 3 is merged into its neighbour; the threshold
        # rows that would count them are blanked; the small subgroups are not shown.
        calibration = [r for r in data["calibration"] if r["label"] == "test"]
        assert [(r["n"], r["n_outcomes"]) for r in calibration] == [("31", "0"), ("39", "20")]
        rows = {
            round(float(r["threshold"]), 2): r for r in data["threshold"] if r["label"] == "test"
        }
        assert rows[0.5]["true_positives"] == "" and rows[0.97]["false_positives"] == ""
        assert rows[0.3]["true_positives"] == "20"
        sizes = {r["subgroup"]: r["n"] for r in data["subgroup"] if r["label"] == "test"}
        assert sizes["sex=unknown"] == ""
        # 10 test entries in their seventies may be shown, but the population's seventies
        # minus them would be the 3 training entries.
        assert sizes["age_group=70-79"] == ""
        auroc = {
            r["subgroup"]: r["value"]
            for r in data["metric"]
            if r["label"] == "test" and r["metric"] == "auroc"
        }
        assert auroc["age_group=70-79"] == "" and auroc["sex=unknown"] == ""
        assert "Neighbouring groups with fewer than 5" in text
    if which == "few test outcomes":
        assert "Performance is left out" in text
        assert all(r["n_outcomes"] == "" for r in data["evaluation"])


@pytest.mark.cyclops
def test_a_population_with_few_entries_without_the_outcome_shows_no_outcome_count(
    hand_built_results: dict[str, DevelopmentResult], tmp_path: Path
) -> None:
    import dataclasses

    from prognos._export import shareable_development

    result = hand_built_results["plain"]
    development = result.model.development
    model = result.model._replace(
        development=dataclasses.replace(development, n_outcomes=development.n - 3)
    )
    changed = DevelopmentResult._create(
        analysis=result.analysis,
        model=model,
        evaluation=result.evaluation,
        diagnostics=result.diagnostics,
        data=result.data,
        partition=result.partition,
        predictions=result.predictions,
        provenance=result.provenance,
    )
    assert shareable_development(changed).n_outcomes is None
    text = _write(changed, tmp_path)
    _check_no_small_count(text, 5)


# Found by the milestone 3 review -----------------------------------------------------------


@pytest.fixture(scope="module")
def no_test(
    _session_cdm: pg.CdmDatabase,
    eunomia_cache: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> DevelopmentResult:
    """A development with no test set: cross-validation is the only internal validation."""
    from .conftest import _cached_development, _shared_root

    def _build() -> DevelopmentResult:
        return _develop(_session_cdm, eunomia_cache, split=pg.Split(test_fraction=0.0))

    return _cached_development(_shared_root(tmp_path_factory), "report_no_test", _build)


@pytest.fixture(scope="module")
def robust(
    _session_cdm: pg.CdmDatabase,
    eunomia_cache: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> DevelopmentResult:
    """A development whose preprocessing is the robust normalisation, not a plain scaling."""
    from .conftest import _cached_development, _shared_root, no_bootstrap_context

    def _build() -> DevelopmentResult:
        with no_bootstrap_context():
            return _develop(
                _session_cdm,
                eunomia_cache,
                preprocessing=[pg.preprocessing.Normalize(method="robust")],
            )

    return _cached_development(_shared_root(tmp_path_factory), "report_robust", _build)


@pytest.mark.cyclops
def test_a_result_without_a_test_set_does_not_speak_of_one(
    no_test: DevelopmentResult, tmp_path: Path
) -> None:
    assert set(no_test.evaluation) == {"train", "cv"}
    text = _write(no_test, tmp_path)
    for claim in (
        "held-out test set",
        "test set played no part",
        "The test set is the honest",
        "the test set comes from",
        "the test set is a random part",
        "the development and the test data",
        "on the test set",
        "Test set.",
    ):
        assert claim not in text, claim
    for item in ("4", "12c", "23a"):
        section = re.search(rf'id="item-{item}">(.*?)</section>', text, re.S)
        assert section is not None and "cross-validat" in section.group(1), item
    assert "optimistic" in re.search(r'id="item-23a">(.*?)</section>', text, re.S).group(1)  # type: ignore[union-attr]
    assert "Not applicable" in re.search(r'id="item-16">(.*?)</section>', text, re.S).group(1)  # type: ignore[union-attr]
    # The tables and figures come from the cross-validated predictions, labelled so.
    assert "Calibration on the cross-validated training rows" in text
    if importlib.util.find_spec("matplotlib") is not None:
        assert text.count('<img src="data:image/png;base64,') >= 5
        assert "Training rows, cross-validated.</figcaption>" in text
    _check_no_small_count(text, 5)


def _cell_number(pattern: str, text: str) -> float | None:
    found = re.search(pattern, text)
    return None if found is None else float(found.group(1))


_NUMBER = r"(-?[0-9.]+(?:e[-+]?[0-9]+)?)"


@pytest.fixture(scope="module")
def plp_dev(
    _session_cdm: pg.CdmDatabase,
    eunomia_cache: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> DevelopmentResult:
    """Classic PLP development (five-year age groups + max scaling)."""
    from .conftest import _cached_development, _shared_root, no_bootstrap_context

    def _build() -> DevelopmentResult:
        with no_bootstrap_context():
            return _develop(
                _session_cdm,
                eunomia_cache,
                covariates=pg.Covariates.plp(),
                preprocessing=pg.preprocessing.plp(),
            )

    return _cached_development(_shared_root(tmp_path_factory), "report_plp_dev", _build)


@pytest.mark.cyclops
@pytest.mark.parametrize("which", ["journey", "plp_dev", "robust"])
def test_a_reader_can_recompute_a_risk_from_item_22(
    which: str, request: pytest.FixtureRequest, journey_html: str, tmp_path: Path
) -> None:
    # The coefficients applied to the preprocessed covariates, whose scale factors the
    # report did not give: a reader could not apply the model.
    result: DevelopmentResult = request.getfixturevalue(which)
    text = journey_html if which == "journey" else _write(result, tmp_path)
    section = re.search(r'id="item-22">(.*?)</section>', text, re.S)
    assert section is not None
    intercept = _cell_number(rf"Intercept: {_NUMBER}\.", section.group(1))
    assert intercept is not None
    (table,) = _tables_in(_parse(text), "item-22")
    header, rows = table[0], table[1:]
    assert header[-2:] == [
        "preprocessing of the recorded value x",
        "coefficient per unit as recorded",
    ]
    importance = result.model.importance
    assert importance is not None
    id_of = dict(
        zip(
            importance.column("name").to_pylist(),
            importance.column("covariate_id").to_pylist(),
            strict=True,
        )
    )
    input_ref = result.data.covariate_data.reference
    raw_id_of = dict(
        zip(
            input_ref.column("name").to_pylist(),
            input_ref.column("covariate_id").to_pylist(),
            strict=True,
        )
    )

    predictions = result.predictions["test"].to_arrow()
    long = result.data.covariate_data.to_arrow()
    per_row: dict[int, dict[int, float]] = {}
    for r in long.to_pylist():
        per_row.setdefault(r["row_id"], {})[r["covariate_id"]] = r["value"]
    test_rows = set(predictions.column("row_id").to_pylist())
    used = {id_of[row[0]] for row in rows}
    person = max(
        (r for r in per_row if r in test_rows),
        key=lambda r: sum(cid in used for cid in per_row[r]),
    )
    values = per_row[person]
    assert len(values) >= 2

    def _apply_step(val: float, present: bool, text_step: str) -> tuple[float, bool]:
        if text_step == "sign(x) * log(1 + |x|)":
            return (math.copysign(math.log1p(abs(val)), val) if present else 0.0), present
        fill = _cell_number(rf"when not recorded, use {_NUMBER}", text_step)
        if fill is not None:
            return (val if present else fill), True
        centre = re.search(rf"z = \(x - {_NUMBER}\) / {_NUMBER}", text_step)
        if centre is not None:
            applies = present or ("when not recorded, x = 0" in text_step)
            if applies:
                z = (val - float(centre.group(1))) / float(centre.group(2))
                return z / math.sqrt(1 + (z / 3) ** 2), True
            return 0.0, False
        factor = _cell_number(rf"divide by {_NUMBER}", text_step)
        if factor is not None:
            return val / factor, present
        spline_m = re.search(
            rf"piecewise-linear bin \[{_NUMBER}, {_NUMBER}\] of .* centred at {_NUMBER}",
            text_step,
        )
        if spline_m is not None:
            lo, hi, c = float(spline_m.group(1)), float(spline_m.group(2)), float(spline_m.group(3))
            if not present:
                return 0.0, True
            ple_x = min(max((val - lo) / (hi - lo), 0.0), 1.0)
            ple_c = min(max((c - lo) / (hi - lo), 0.0), 1.0)
            return ple_x - ple_c, True
        return val, present

    linear = intercept
    recipes = set()
    for name, _, _, coefficient, recipe, per_unit in rows:
        recipes.add(recipe.split(":")[0])
        ind_m = re.match(r"^1 when (.+) is non-zero, else 0$", recipe)
        rec_m = re.match(r"^1 when (.+) has a recorded value, else 0$", recipe)
        if ind_m is not None:
            src_id = raw_id_of[ind_m.group(1)]
            linear += float(coefficient) * (1.0 if values.get(src_id, 0.0) != 0.0 else 0.0)
            continue
        if rec_m is not None:
            src_id = raw_id_of[rec_m.group(1)]
            linear += float(coefficient) * (1.0 if src_id in values else 0.0)
            continue
        spline_src = re.search(r"piecewise-linear bin \[.*?\] of (.+?) centred at ", recipe)
        src_cid = raw_id_of[spline_src.group(1)] if spline_src is not None else id_of[name]
        present = src_cid in values
        x = values.get(src_cid, 0.0)
        if per_unit != "apply the preprocessing":
            linear += float(per_unit) * x
            continue
        for step_text in recipe.split("; then "):
            x, present = _apply_step(x, present, step_text)
        linear += float(coefficient) * x
    risk = 1 / (1 + math.exp(-linear))
    expected = predictions.column("risk").to_pylist()[
        predictions.column("row_id").to_pylist().index(person)
    ]
    assert risk == pytest.approx(expected, rel=1e-4)
    if which == "plp_dev":
        assert any(recipe.startswith("divide by") for recipe in recipes)
    else:
        assert any("z = (x -" in row[4] for row in rows)


@pytest.mark.cyclops
def test_item_12c_names_the_tuning_score(journey_html: str) -> None:
    text = journey_html
    section = re.search(r'id="item-12c">(.*?)</section>', text, re.S)
    assert section is not None
    assert "mean log-likelihood per entry" in section.group(1)
    assert "higher is better" in section.group(1)


@pytest.mark.cyclops
@pytest.mark.slow
def test_index_dates_and_days_at_risk_are_given_for_enough_people(
    journey: DevelopmentResult, tmp_path: Path
) -> None:
    population = journey.data.population
    dates = sorted(population.column("index_date").to_pylist())
    assert population.num_rows == len(set(population.column("person_id").to_pylist()))
    days = np.asarray(population.column("days_at_risk").to_pylist(), dtype=np.float64)
    q25, q50, q75 = np.percentile(days, [25, 50, 75])
    for minimum in (0, 5, 11):
        text = _write(journey, tmp_path, min_cell_count=minimum)
        need = max(minimum, 1)
        first, last = dates[need - 1].year, dates[-need].year
        for item in ("5b", "20b"):
            section = re.search(rf'id="item-{item}">(.*?)</section>', text, re.S)
            assert section is not None
            assert f"run from {first} to {last}" in section.group(1), (item, minimum)
        section = re.search(r'id="item-20a">(.*?)</section>', text, re.S)
        assert section is not None
        assert f"median {q50:.0f}, interquartile range {q25:.0f} to {q75:.0f}" in section.group(1)
    # The earliest index date itself is in a year that fewer than 5 people share.
    assert dates[0].year != dates[4].year
    text = _write(journey, tmp_path, min_cell_count=population.num_rows + 1)
    assert "run from" not in text and "interquartile range" not in text


@pytest.mark.cyclops
def test_demographic_levels_are_in_order(plp_dev: DevelopmentResult, tmp_path: Path) -> None:
    text = _write(plp_dev, tmp_path)
    (table,) = [t for t in _tables_in(_parse(text), "item-20b") if t[0][0] == "covariate"]
    ages = [row[0] for row in table[1:] if row[0].startswith("age group")]
    assert ages == sorted(ages, key=lambda name: int(name.split(": ")[1].split("-")[0]))
    assert len(ages) >= 3


@pytest.mark.cyclops
def test_the_analysis_json_is_printed(journey: DevelopmentResult, journey_html: str) -> None:
    # A closed <details> does not print, while item 18f says the JSON is at the end.
    text = journey_html
    assert "<details" not in text
    found = re.search(r'<h2 id="analysis-json">.*?<pre>(.*?)</pre>', text, re.S)
    assert found is not None
    import html as html_module

    assert pg.Analysis.from_json(html_module.unescape(found.group(1))) == journey.analysis


@pytest.mark.cyclops
@pytest.mark.parametrize("minimum", [0, 1])
def test_no_suppression_is_said_plainly(
    journey: DevelopmentResult, tmp_path: Path, minimum: int
) -> None:
    text = _write(journey, tmp_path, min_cell_count=minimum)
    assert f"No counts are suppressed (minimum cell count {minimum})." in text
    assert "Counts from 1 to" not in text


@pytest.mark.parametrize("minimum", [2.5, True, "5"])
def test_a_minimum_cell_count_that_is_not_a_whole_number_is_refused(
    tmp_path: Path, minimum: object
) -> None:
    from prognos._report import write_report

    with pytest.raises(SpecError, match="not a whole number"):
        write_report(None, tmp_path / "r.html", min_cell_count=minimum)  # type: ignore[arg-type]


def test_missing_parent_folder_is_created_and_file_parent_is_refused(tmp_path: Path) -> None:
    from prognos._errors import DataError
    from prognos._report.html import _checked

    nested = tmp_path / "nodir" / "sub" / "report.html"
    assert _checked(5, nested) == 5
    assert nested.parent.is_dir()

    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file", encoding="utf-8")
    with pytest.raises(DataError, match="could not be created"):
        _checked(5, blocker / "report.html")


@pytest.mark.cyclops
def test_a_model_without_covariates_says_it_predicts_one_risk(
    cdm: pg.CdmDatabase, eunomia_cache: Path, tmp_path: Path, no_bootstrap: None
) -> None:
    result = _develop(cdm, eunomia_cache, estimator=pg.LogisticRegression(variance=1e-7))
    importance = result.model.importance
    assert importance is not None and importance.num_rows == 0
    text = _write(result, tmp_path)
    section = re.search(r'id="item-22">(.*?)</section>', text, re.S)
    assert section is not None
    assert "The model keeps no covariate" in section.group(1)
    assert "<table" not in section.group(1)
    assert "0 covariates" not in text


@pytest.mark.cyclops
@pytest.mark.slow
def test_survival_development_html_report(tmp_path: Path) -> None:
    import html

    from prognos._report.html import _tuning_score_text
    from tests.sharing_audit import small_cells_survival_development

    pytest.importorskip("cyclops")
    result = small_cells_survival_development(horizons=(90, 365))
    text = _write(result, tmp_path)
    parser = _parse(text)
    assert parser.errors == [] and parser.stack == []
    plain = html.unescape(text)
    assert "as a binary outcome" not in plain
    assert "AUROC and AUPRC" not in plain
    assert "Precision-recall curve" not in plain
    for expected in (
        "right-censored",
        "Harrell's C-index",
        "Uno's C-index",
        "AUC at horizon",
        "day 90",
        "day 365",
        "observed (KM)",
        "censored",
    ):
        assert expected in plain
    item_22 = re.search(r'id="item-22">(.*?)</section>', plain, re.S)
    assert item_22 is not None
    for expected in (
        "1 - exp(-H0(t)",
        "coefficient per unit as recorded",
        "cumulative baseline hazard H0(t)",
        "baseline_hazard.parquet",
    ):
        assert expected in item_22.group(1)
    assert (
        _tuning_score_text("auto", "survival")
        == "the mean partial log-likelihood per entry across the cross-validation folds"
    )
    assert (
        _tuning_score_text("c_index", "survival")
        == "the mean Harrell's C-index across the cross-validation folds"
    )
    assert (
        "Calibration: calibration-in-the-large, complementary log-log calibration intercept "
        "(slope fixed at 1) and slope, observed / expected ratio, integrated calibration index "
        "with E50 and E90 from a censoring-weighted loess curve" in plain
    )

    # Item 22 marks horizons beyond baseline_hazard's last day as "not defined".
    from prognos._analysis.development import DevelopmentResult
    from prognos.covariates import Covariates, Demographics

    small_dev = result
    pub_short = pg.Model.from_coefficients(
        pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
            incomplete_follow_up="keep",
        ),
        Covariates([Demographics()]),
        coefficients={("demographics", "sex:female"): 0.2},
        link="cox",
        baseline_hazard={10: 0.01, 200: 0.2},
        horizons=[90],
    )
    # Synthetic DevelopmentResult evaluating [90, 365] so item 22 sees day 365 > last_day 200.

    fake_dev = DevelopmentResult._create(
        analysis=small_dev.analysis,
        model=pub_short._replace(development=small_dev.model.development),
        evaluation=small_dev.evaluation,
        diagnostics=small_dev.diagnostics,
        data=small_dev.data,
        partition=small_dev.partition,
        predictions=small_dev._predictions,
        provenance=small_dev.provenance,
    )
    (tmp_path / "beyond").mkdir()
    text_beyond = _write(fake_dev, tmp_path / "beyond")
    assert "not defined" in text_beyond
