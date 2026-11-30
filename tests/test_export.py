"""What an export may reveal: every file and column enumerated, no small count read or rebuilt.

The auditor below reads an export as a stranger would, from its files only, plus the
population's size and outcome count (which the attrition and the covariate summary show
anyway). It checks every count column, every difference an attacker could take
(complements in a row, neighbouring threshold rows, calibration groups against the
total, evaluations against the population, demographic levels against the population),
and that values computed from counts are shown only next to their counts.

The milestone 3 review added solvers, each an attack the reviewer ran, turned into an
assertion:

- the split arithmetic: a deterministic, stratified split gives the training and test
  outcome counts from the population's (``floor(test_fraction * E + 0.5)``), so outcome
  counts are all or nothing (:func:`_check_all_or_nothing`, :func:`_solve_split`);
- the outcome rate from calibration-in-the-large with the observed / expected ratio, or
  from the Brier score with the scaled Brier score: a metric is shown only where the size
  it would give back is shown (:func:`_rate`, :func:`_check_rates`);
- the smoothed curve's support: a point is shown only where at least the minimum of
  entries lie within half a grid step (``curve_support``);
- the saved model against the export of the same result (:func:`_check_model_agrees`);
- the printed summaries (:func:`_printed_rate`).
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import itertools
import json
import math
import re
import tempfile
import warnings
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import prognos as pg
from prognos._analysis import Analysis, DevelopmentResult
from prognos._codec import spec_hash
from prognos._data import Attrition, AttritionStep, PredictionData
from prognos._errors import DataError, SpecError
from prognos._evaluation import Evaluation, MetricValue, evaluate
from prognos._export import (
    _DEVELOPMENT_TABLES,
    _EVALUATION_TABLES,
    _OUTCOME_CHECKS,
    _TABLES,
    _VALIDATION_TABLES,
    _columns,
    _diagnostic_rows,
    _shareable_thresholds,
    _Withheld,
    _withhold_across_labels,
    export_development,
    export_evaluation,
    export_validation,
    shareable_evaluation,
)
from prognos._metrics import CURVE_GRID
from prognos._model import Predictions
from prognos._provenance import capture_provenance, provenance_from_dict
from prognos._report import write_report
from prognos._split import Partition
from prognos.covariates import Covariates, Demographics

PATIENT_LEVEL = {"row_id", "person_id", "subject_id", "index_date"}
THRESHOLD_RATIOS = (
    "sensitivity",
    "specificity",
    "positive_predictive_value",
    "negative_predictive_value",
    "net_benefit",
)
SCHEMA = re.compile(r"prognos\.[a-z_]+/\d+\.\d+")
PROBLEM = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))

Rows = list[dict[str, str]]


# --- Reading an export as a stranger would ----------------------------------------------


def _read(path: Path) -> Rows:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _int(text: str) -> int | None:
    return None if text == "" else int(text)


def _ok(value: int | None, minimum: int) -> bool:
    return value is None or value == 0 or abs(value) >= minimum


def _keys(document: object) -> set[str]:
    if isinstance(document, dict):
        return set(document) | {k for v in document.values() for k in _keys(v)}
    if isinstance(document, list):
        return {k for v in document for k in _keys(v)}
    return set()


def _no_patient_level(directory: Path) -> None:
    for path in directory.rglob("*"):
        if path.suffix == ".csv":
            with path.open(newline="", encoding="utf-8") as handle:
                header = next(csv.reader(handle))
            assert not PATIENT_LEVEL & set(header), path
        elif path.suffix == ".json":
            assert not PATIENT_LEVEL & _keys(json.loads(path.read_text())), path
        elif path.suffix == ".parquet":
            assert not PATIENT_LEVEL & set(pq.read_schema(path).names), path


def _shown_pairs_ok(values: Sequence[int | None], minimum: int) -> bool:
    shown = [v for v in values if v is not None]
    return all(_ok(a - b, minimum) for a, b in itertools.combinations(shown, 2))


def _check_attrition(rows: Rows, minimum: int) -> None:
    levels: dict[str, list[int | None]] = {
        k: [] for k in ("entries", "persons", "outcomes", "beyond", "without")
    }
    for row in rows:
        entries, persons, outcomes = (_int(row[k]) for k in ("entries", "persons", "outcomes"))
        levels["entries"].append(entries)
        levels["persons"].append(persons)
        levels["outcomes"].append(outcomes)
        both = entries is not None
        levels["beyond"].append(entries - persons if both and persons is not None else None)
        levels["without"].append(entries - outcomes if both and outcomes is not None else None)
    for name, values in levels.items():
        assert all(_ok(v, minimum) for v in values), (name, values)
        assert _shown_pairs_ok(values, minimum), (name, values)


def _check_evaluation_tables(
    data: Mapping[str, Rows],
    minimum: int,
    subgroup_sizes: Mapping[tuple[str, str], tuple[int, int]] | None,
) -> None:
    for row in data["evaluation"]:
        n, e = _int(row["n"]), _int(row["n_outcomes"])
        if n is not None and e is not None:
            assert _ok(n - e, minimum), row
        if e is not None:
            continue
        # Without the outcome count nothing that adds up to it may be shown.
        for table in ("metric", "calibration", "calibration_curve", "threshold"):
            hidden = [c.name for c in _EVALUATION_TABLES[table] if c.role in ("count", "dependent")]
            for other in data[table]:
                if other["label"] == row["label"]:
                    assert all(other[c] == "" for c in hidden), (table, other)
    for row in data["metric"]:
        if row["subgroup"] and row["value"] != "":
            assert subgroup_sizes is not None, row
            n, e = subgroup_sizes[(row["label"], row["subgroup"])]
            assert _ok(n, minimum) and _ok(e, minimum) and _ok(n - e, minimum), row
        if row["value"] == "" and row["reason"] == "suppressed":
            assert row["lower"] == "" and row["upper"] == ""
    totals = {r["label"]: (_int(r["n"]), _int(r["n_outcomes"])) for r in data["evaluation"]}
    _check_subgroups(data, totals, minimum, subgroup_sizes)
    groups: dict[tuple[str, str], Rows] = {}
    for row in data["calibration"]:
        groups.setdefault((row["label"], row["horizon"]), []).append(row)
    for (label, horizon), rows in groups.items():
        n, e = totals[label]
        if n is None or e is None:
            continue
        rest_n = n - sum(_int(r["n"]) or 0 for r in rows)
        rest_e = e - sum(_int(r["n_outcomes"]) or 0 for r in rows)
        assert _ok(rest_n, minimum) and _ok(rest_e, minimum)
        if horizon == "":
            assert _ok(rest_n - rest_e, minimum)
    groups_of = groups
    lines: dict[tuple[str, str], Rows] = {}
    for row in data["threshold"]:
        lines.setdefault((row["label"], row["horizon"]), []).append(row)
    for (label, horizon), rows in lines.items():
        n, e = totals[label]
        groups = sorted(
            groups_of.get((label, horizon), []), key=lambda r: int(r["risk_group"]), reverse=True
        )
        uncensored_horizon = (
            horizon != ""
            and groups
            and all(r["n"] != "" for r in groups)
            and all(_int(r["n_censored"]) == 0 for r in groups)
        )
        for name in ("true_positives", "false_positives", "true_negatives", "false_negatives"):
            values = [_int(r[name]) for r in rows]
            assert _shown_pairs_ok(values, minimum), (label, name)
        if n is not None and e is not None and (horizon == "" or uncensored_horizon):
            assert _shown_pairs_ok([e, *(_int(r["true_positives"]) for r in rows)], minimum)
            assert _shown_pairs_ok([n - e, *(_int(r["false_positives"]) for r in rows)], minimum)
        # The calibration groups give the counts flagged at each group's lowest risk (the
        # group and those above it); a threshold row minus one of those is the number of
        # people between the two cutoffs, wherever the group's cutoff is. On survival
        # tables this applies whenever there is no censoring before the horizon.
        if (
            groups
            and all(r["n"] != "" for r in groups)
            and (horizon == "" or all(_int(r["n_censored"]) == 0 for r in groups))
        ):
            above_e, above_o, cumulative = 0, 0, []
            for group in groups:
                above_e += int(group["n_outcomes"])
                above_o += int(group["n"]) - int(group["n_outcomes"])
                cumulative.append((above_e, above_o))
            for row in rows:
                tp, fp = _int(row["true_positives"]), _int(row["false_positives"])
                if tp is None or fp is None:
                    continue
                for a, b in cumulative:
                    assert _ok(tp - a, minimum) and _ok(fp - b, minimum), (row, a, b)


def _check_subgroups(
    data: Mapping[str, Rows],
    totals: Mapping[str, tuple[int | None, int | None]],
    minimum: int,
    subgroup_sizes: Mapping[tuple[str, str], tuple[int, int]] | None,
) -> None:
    """Subgroup sizes: none small, none rebuilt from the evaluation's total or the population."""
    by_variable: dict[tuple[str, str], Rows] = {}
    for row in data["subgroup"]:
        by_variable.setdefault((row["label"], row["subgroup"].split("=")[0]), []).append(row)
        n, e = _int(row["n"]), _int(row["n_outcomes"])
        assert (n is None) == (e is None), row
        if n is not None and e is not None:
            assert _ok(n - e, minimum), row
    for (label, _), rows in by_variable.items():
        n, e = totals[label]
        if n is None or e is None:
            assert all(r["n"] == "" for r in rows), rows
            continue
        rest_n = n - sum(_int(r["n"]) or 0 for r in rows)
        rest_e = e - sum(_int(r["n_outcomes"]) or 0 for r in rows)
        assert _ok(rest_n, minimum) and _ok(rest_e, minimum) and _ok(rest_n - rest_e, minimum)
    labels = {r["label"] for r in data["evaluation"]}
    if not labels & {"train", "cv"}:
        return
    # A development: the population's level of a subgroup is known (the covariate summary),
    # so only one of the parts it splits into may show its size, and the rest of the
    # population in that level must not be small.
    assert all(r["n"] == "" for r in data["subgroup"] if r["label"] != "test")
    assert subgroup_sizes is not None
    for row in data["subgroup"]:
        if row["label"] != "test" or row["n"] == "":
            continue
        n_rest, e_rest = subgroup_sizes.get(("train", row["subgroup"]), (0, 0))
        assert _ok(n_rest, minimum) and _ok(e_rest, minimum) and _ok(n_rest - e_rest, minimum)


def _check_dependents_beside_counts(data: Mapping[str, Rows], tables: Sequence[str]) -> None:
    for table in tables:
        columns = _TABLES[table]
        counts = [c.name for c in columns if c.role == "count"]
        dependents = [c.name for c in columns if c.role == "dependent"]
        present = [c for c in counts if any(r[c] != "" for r in data[table])]
        for row in data[table]:
            if any(row[d] != "" for d in dependents):
                assert all(row[c] != "" for c in present), (table, row)


def _check_population(data: Mapping[str, Rows], population: tuple[int, int], minimum: int) -> None:
    n_pop, e_pop = population
    sizes = {r["label"]: (_int(r["n"]), _int(r["n_outcomes"])) for r in data["evaluation"]}
    parts = [label for label in ("train", "test") if label in sizes]
    for k in range(1, len(parts) + 1):
        for subset in itertools.combinations(parts, k):
            ns = [sizes[label][0] for label in subset]
            if None not in ns:
                assert _ok(n_pop - sum(n for n in ns if n is not None), minimum), subset
            es = [sizes[label] for label in subset]
            if all(n is not None and e is not None for n, e in es):
                rest_e = e_pop - sum(e or 0 for _, e in es)
                rest_non = (n_pop - e_pop) - sum((n or 0) - (e or 0) for n, e in es)
                assert _ok(rest_e, minimum) and _ok(rest_non, minimum), subset
    if "train" in sizes and "cv" in sizes:
        (n_t, e_t), (n_c, e_c) = sizes["train"], sizes["cv"]
        if None not in (n_t, n_c):
            assert _ok((n_t or 0) - (n_c or 0), minimum)
        if None not in (n_t, n_c, e_t, e_c):
            assert _ok((e_t or 0) - (e_c or 0), minimum)


def _check_levels(rows: Rows, population: tuple[int, int], minimum: int) -> None:
    n_pop, e_pop = population
    groups: dict[str, Rows] = {}
    for row in rows:
        if row["analysis"] == "Demographics":
            groups.setdefault(row["name"].split(":")[0].split(" =")[0], []).append(row)
    for group in groups.values():
        for column, total in (
            ("count", n_pop),
            ("count_outcome", e_pop),
            ("count_no_outcome", n_pop - e_pop),
        ):
            if not _ok(total, minimum):
                continue  # a small total is not shown, so nothing is subtracted from it
            rest = total - sum(_int(r[column]) or 0 for r in group)
            assert _ok(rest, minimum), (column, group)


def _metric_groups(rows: Rows) -> dict[tuple[str, str], dict[str, float]]:
    """The shown metric values of each (label, subgroup)."""
    groups: dict[tuple[str, str], dict[str, float]] = {}
    for row in rows:
        if row["value"] != "" and row["horizon"] == "":
            groups.setdefault((row["label"], row["subgroup"]), {})[row["metric"]] = float(
                row["value"]
            )
    return groups


def _rate(metrics: Mapping[str, float]) -> float | None:
    """The outcome rate the metrics give back, by either of the reviewer's two routes.

    Calibration-in-the-large is the observed minus the mean predicted risk and the
    observed / expected ratio their ratio, so the observed rate is
    ``O/E * CITL / (O/E - 1)``. The Brier score over the scaled Brier score is
    ``p (1 - p)``, which gives the rate up to ``p`` against ``1 - p``.
    """
    ome, oe = metrics.get("observed_minus_expected"), metrics.get("observed_expected_ratio")
    if ome is not None and oe is not None and abs(oe - 1) > 1e-9:
        return oe * ome / (oe - 1)
    brier, scaled = metrics.get("brier"), metrics.get("brier_scaled")
    if brier is not None and scaled is not None and scaled < 1:
        q = brier / (1 - scaled)
        if 0 <= q <= 0.25:
            return (1 - math.sqrt(1 - 4 * q)) / 2
    return None


def _check_rates(data: Mapping[str, Rows], *, development: bool) -> None:
    """A metric that gives a rate back is shown only where the size it applies to is."""
    sizes = {r["label"]: (r["n"], r["n_outcomes"]) for r in data["evaluation"]}
    subgroup_sizes = {(r["label"], r["subgroup"]): r["n"] for r in data["subgroup"]}
    for (label, subgroup), metrics in _metric_groups(data["metric"]).items():
        rate = _rate(metrics)
        if subgroup == "":
            n, e = sizes[label]
            assert n != "" and e != "", (label, metrics)
            oe = metrics.get("observed_expected_ratio")
            if rate is not None and oe is not None and abs(oe - 1) > 0.05:
                # The attack works where the counts are shown: the rate times n is E.
                assert abs(rate * int(n) - int(e)) < 1e-4 * int(n), (label, rate, n, e)
        else:
            assert subgroup_sizes.get((label, subgroup), "") != "", (label, subgroup, rate)
    if development:
        # Subgroups are shown for the test rows only.
        assert all(r["label"] == "test" for r in data["subgroup"])
        assert all(r["label"] == "test" for r in data["metric"] if r["subgroup"])


def _population_outcomes_shown(directory: Path, data: Mapping[str, Rows]) -> list[str]:
    """Where the population's outcome count, or a count by outcome, can be read."""
    places = []
    if json.loads((directory / "model" / "development.json").read_text())["n_outcomes"]:
        places.append("development.json")
    if any(r["outcomes"] != "" for r in data["attrition"]):
        places.append("attrition.csv")
    for column in ("count_outcome", "count_no_outcome", "mean_outcome", "mean_no_outcome"):
        if any(r[column] != "" for r in data["covariate_summary"]):
            places.append(f"covariate_summary.csv {column}")
    return places


def _solve_split(directory: Path) -> dict[str, tuple[int, int]] | None:
    """The training and test counts that a random split gives from the population's.

    ``None`` when the population's outcome count cannot be read, or the split is not a
    random one. For a stratified split each outcome group is split on its own:
    ``floor(test_fraction * members + 0.5)`` go to the test set.
    """
    split = json.loads((directory / "analysis.json").read_text()).get("split") or {}
    saved = json.loads((directory / "model" / "development.json").read_text())
    n, e = saved["n"], saved["n_outcomes"]
    if e is None or split.get("method") != "random" or not split.get("stratify"):
        return None
    fraction = split["test_fraction"]
    e_test = math.floor(fraction * e + 0.5)
    n_test = e_test + math.floor(fraction * (n - e) + 0.5)
    return {"test": (n_test, e_test), "train": (n - n_test, e - e_test)}


def _check_all_or_nothing(directory: Path, data: Mapping[str, Rows]) -> None:
    """Outcome counts are all or nothing: the split gives each part from the others."""
    evaluations = data["evaluation"]
    hidden = [r["label"] for r in evaluations if r["n_outcomes"] == ""]
    places = _population_outcomes_shown(directory, data)
    if not hidden and places:
        return
    assert not places, (hidden, places)
    assert all(r["n_outcomes"] == "" for r in evaluations), evaluations
    assert all(r["value"] == "" for r in data["metric"])
    assert all(r["observed_risk"] == "" for r in data["calibration_curve"])
    assert all(r["score"] == "" for r in data["tuning"])
    model = directory / "model"
    saved = json.loads((model / "development.json").read_text())
    assert saved["performance"] is None and saved["test_n_outcomes"] is None
    header = json.loads((model / "model.json").read_text())
    assert all(row["score"] is None for row in header["tuning"] or [])
    summary = pq.read_table(model / "covariate_summary.parquet")
    assert summary.column("count_outcome").null_count == summary.num_rows
    for row in data["diagnostic"]:
        if row["check_id"] in _OUTCOME_CHECKS:
            assert row["message"] == "" and row["value"] == "", row
    assert _solve_split(directory) is None


def _check_saved_performance(directory: Path, data: Mapping[str, Rows], minimum: int) -> None:
    """The model's test performance gives the test rate back: only with allowed counts."""
    saved = json.loads((directory / "model" / "development.json").read_text())
    performance = saved["performance"]
    if performance is None:
        return
    test = next(r for r in data["evaluation"] if r["label"] == "test")
    assert test["n"] != "" and test["n_outcomes"] != ""
    n, e = saved["test_n"], saved["test_n_outcomes"]
    assert (n, e) == (int(test["n"]), int(test["n_outcomes"]))
    assert _ok(e, minimum) and _ok(n - e, minimum)
    assert all(row["subgroup"] is None for row in performance)


def audit(
    directory: Path,
    minimum: int,
    *,
    development: bool,
    population: tuple[int, int] | None = None,
    subgroup_sizes: Mapping[tuple[str, str], tuple[int, int]] | None = None,
    curve_support: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Rows]:
    """Enumerate every file and column of an export, and check that no small count leaks.

    ``curve_support`` gives, by label, the true support of the smoothed curve at each grid
    point (``Evaluation.calibration_curve["n"]``), which the export does not show.
    """
    tables = list(_DEVELOPMENT_TABLES) if development else list(_EVALUATION_TABLES)
    written = {p.name for p in directory.glob("*.csv")}
    assert written == {f"{t}.csv" for t in tables} | {"resultsDataModelSpecification.csv"}
    others = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    others -= written
    expected_json = {"manifest.json"} | (
        {"analysis.json", "provenance.json"} if development else set()
    )
    assert {p for p in others if not p.startswith("model/")} == expected_json
    data: dict[str, Rows] = {}
    for table in tables:
        with (directory / f"{table}.csv").open(newline="", encoding="utf-8") as handle:
            header = next(csv.reader(handle))
        assert header == [c.name for c in _columns(table, with_ids=development)], table
        data[table] = _read(directory / f"{table}.csv")
    listed = [
        (r["table_name"], r["column_name"])
        for r in _read(directory / "resultsDataModelSpecification.csv")
    ]
    assert listed == [(t, c.name) for t in tables for c in _columns(t, with_ids=development)]
    _no_patient_level(directory)
    if minimum <= 1:
        return data
    for table in tables:
        for column in _TABLES[table]:
            if column.role == "count":
                for row in data[table]:
                    assert _ok(_int(row[column.name]), minimum), (table, column.name, row)
    _check_evaluation_tables(data, minimum, subgroup_sizes)
    _check_rates(data, development=development)
    for label, support in (curve_support or {}).items():
        rows = [r for r in data["calibration_curve"] if r["label"] == label]
        assert len(rows) == len(support)
        for row, count in zip(rows, support, strict=True):
            if row["observed_risk"] != "":
                assert count >= minimum, (label, row["risk"], count)
    _check_dependents_beside_counts(
        data,
        ["calibration", "threshold", "subgroup", *(["covariate_summary"] if development else [])],
    )
    if not development:
        return data
    assert population is not None
    _check_all_or_nothing(directory, data)
    _check_saved_performance(directory, data, minimum)
    _check_attrition(data["attrition"], minimum)
    _check_population(data, population, minimum)
    _check_levels(data["covariate_summary"], population, minimum)
    if minimum > 5:
        assert all(r["message"] == "" and r["value"] == "" for r in data["diagnostic"])
    model = directory / "model"
    saved = json.loads((model / "development.json").read_text())
    for row, step in zip(data["attrition"], saved["attrition"], strict=True):
        for name in ("entries", "persons", "outcomes", "removed_entries", "removed_persons"):
            assert _int(row[name]) == step[name]
    if saved["n_outcomes"] is not None:
        assert _ok(saved["n_outcomes"], minimum)
        assert _ok(saved["n"] - saved["n_outcomes"], minimum)
    summary = pq.read_table(model / "covariate_summary.parquet").to_pylist()
    for row, csv_row in zip(summary, data["covariate_summary"], strict=True):
        for name in ("count", "count_outcome", "count_no_outcome"):
            assert _int(csv_row[name]) == row[name], name
    return data


def _check_model_agrees(model: pg.Model, directory: Path, minimum: int) -> None:
    """``Model.save`` with the same minimum writes what the export's model directory holds."""
    with tempfile.TemporaryDirectory() as work:
        alone = Path(work) / "model"
        model.save(alone, min_cell_count=minimum)
        exported = directory / "model"
        for name in ("development.json", "model.json", "preprocessing.json"):
            assert json.loads((alone / name).read_text()) == json.loads(
                (exported / name).read_text()
            ), name
        for name in ("covariate_summary.parquet", "covariates.parquet"):
            assert pq.read_table(alone / name).equals(pq.read_table(exported / name)), name


_PRINTED_METRICS = (
    "observed_minus_expected",
    "observed_expected_ratio",
    "brier",
    "brier_scaled",
    "auprc",
)


def _printed_rate(text: str) -> float | None:
    """The outcome rate the printed metrics give back (the reviewer's solve_printed)."""
    values = {}
    for name in _PRINTED_METRICS:
        found = re.search(rf"\b{name}\s+(-?\d+\.\d+)", text)
        if found:
            values[name] = float(found.group(1))
    return _rate(values)


def _check_printed(result: DevelopmentResult, *, outcomes_small: bool) -> None:
    """Printed summaries follow the rule of an export with a minimum of 5."""
    number = re.compile(r"-?\d+\.\d{3}")
    for text in (str(result), result._repr_html_()):
        if outcomes_small:
            assert "outcomes: suppressed" in text
            assert not number.search(text), text
            assert _printed_rate(text) is None
    model = str(result.model)
    if outcomes_small:
        assert "Outcomes: suppressed" in model
    for evaluation in result.evaluation.values():
        assert not re.search(r"\d", repr(evaluation))


def check_readable(directory: Path, minimum: int, *, development: bool) -> None:
    """The files parse with the standard library and pyarrow; the JSON is as documented."""
    for path in directory.glob("*.csv"):
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        assert len({len(r) for r in rows}) == 1, path
        table = pa_csv.read_csv(path)
        assert table.num_rows == len(rows) - 1
        assert table.column_names == rows[0]
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["schema"] == "prognos.results/1.0"
    assert manifest["kind"] == ("development" if development else "evaluation")
    assert manifest["min_cell_count"] == minimum
    assert isinstance(manifest["prognos_version"], str)
    assert isinstance(manifest["created"], str)
    tables = list(_DEVELOPMENT_TABLES) if development else list(_EVALUATION_TABLES)
    assert manifest["tables"] == tables
    files = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    assert {f["path"] for f in manifest["files"]} == files - {"manifest.json"}
    for entry in manifest["files"]:
        assert SCHEMA.fullmatch(entry["schema"]), entry
        digest = hashlib.sha256((directory / entry["path"]).read_bytes()).hexdigest()
        assert entry["sha256"] == digest
    if not development:
        return
    assert isinstance(manifest["analysis_id"], str)
    assert isinstance(manifest["database_id"], str)
    text = (directory / "analysis.json").read_text()
    assert json.loads(text)["schema"] == "prognos.analysis/1.0"
    assert spec_hash(Analysis.from_json(text)) == manifest["analysis_id"]
    provenance = json.loads((directory / "provenance.json").read_text())
    assert provenance.pop("schema") == "prognos.provenance/1.0"
    assert provenance_from_dict(provenance).spec_hash == manifest["analysis_id"]
    pg.Model.load(directory / "model")


# --- Hand-built evaluations -------------------------------------------------------------


def _predictions(
    risk: Sequence[float],
    outcome: Sequence[bool],
    *,
    sex: Sequence[str] | None = None,
    age: Sequence[int] | None = None,
    label: str = "test",
    first_row: int = 0,
) -> Predictions:
    n = len(risk)
    rows = np.arange(first_row, first_row + n)
    table = pa.table(
        {
            "row_id": pa.array(rows, pa.int64()),
            "person_id": pa.array(rows + 1, pa.int64()),
            "index_date": pa.array(np.zeros(n, dtype="datetime64[D]"), pa.date32()),
            "outcome": pa.array(list(outcome), pa.bool_()),
            "days_at_risk": pa.array(np.full(n, 365), pa.int32()),
            "age": pa.array(list(age) if age is not None else [50] * n, pa.int16()),
            "sex": pa.array(list(sex) if sex is not None else ["female"] * n).dictionary_encode(),
            "risk": pa.array(list(risk), pa.float64()),
        }
    )
    return Predictions._create(table, outcome_type="binary", horizons=[365], label=label)  # type: ignore[arg-type]


def _small_cells() -> Predictions:
    """200 entries: 3 of unknown sex, 3 in their seventies, 3 sharing the highest risk."""
    rng = np.random.default_rng(1)
    n = 200
    risk = np.round(rng.uniform(0.05, 0.6, n), 3)
    risk[-3:] = 0.95
    outcome = rng.random(n) < risk
    outcome[-3:] = True
    sex = ["female"] * 100 + ["male"] * 97 + ["unknown"] * 3
    age = [40] * 100 + [55] * 97 + [72] * 3
    return _predictions(risk.tolist(), outcome.tolist(), sex=sex, age=age)


def _evaluate(predictions: Predictions) -> Evaluation:
    return evaluate(predictions, bootstrap_samples=0)


def _sizes_of(evaluation: Evaluation) -> dict[tuple[str, str], tuple[int, int]]:
    return {
        (evaluation.label, r["subgroup"]): (r["n"], r["n_outcomes"])
        for r in evaluation.subgroups.to_pylist()
    }


def test_an_evaluation_export_has_every_table_and_no_small_count(tmp_path: Path) -> None:
    evaluation = _evaluate(_small_cells())
    export_evaluation(evaluation, tmp_path / "out")
    data = audit(tmp_path / "out", 5, development=False, subgroup_sizes=_sizes_of(evaluation))
    check_readable(tmp_path / "out", 5, development=False)
    assert data["evaluation"][0]["n"] == "200"
    overall = [r for r in data["metric"] if r["subgroup"] == ""]
    assert all(r["value"] != "" for r in overall if r["metric"] == "auroc")
    # The evaluation carries its subgroup sizes: the 3 of unknown sex and the 3 in their
    # seventies are blanked, and the others are shown.
    shown = {r["subgroup"] for r in data["metric"] if r["subgroup"] and r["value"] != ""}
    assert "sex=female" in shown and "age_group=40-49" in shown
    assert not shown & {"sex=unknown", "age_group=70-79"}
    sizes = {r["subgroup"]: r["n"] for r in data["subgroup"]}
    assert sizes["sex=unknown"] == "" and sizes["age_group=70-79"] == ""
    # Female and male would give the 3 of unknown sex back from the total of 200, so one
    # of them is blanked as well.
    assert "" in (sizes["sex=female"], sizes["sex=male"])


def test_a_small_calibration_group_is_merged_with_its_neighbour(tmp_path: Path) -> None:
    # 97 entries share one risk and 3 another, so ties leave two groups of 97 and 3.
    risk = [0.1] * 97 + [0.9] * 3
    outcome = [i % 5 == 0 for i in range(97)] + [True] * 3
    evaluation = _evaluate(_predictions(risk, outcome))
    assert evaluation.calibration.column("n").to_pylist() == [97, 3]
    export_evaluation(evaluation, tmp_path / "out")
    data = audit(tmp_path / "out", 5, development=False, subgroup_sizes=_sizes_of(evaluation))
    # Blanking only the group of 3 would leave it as 100 - 97; merging keeps one group.
    (group,) = data["calibration"]
    assert (group["risk_group"], group["n"], group["n_outcomes"]) == ("1", "100", "23")
    assert float(group["observed_risk"]) == pytest.approx(0.23)
    assert float(group["mean_risk"]) == pytest.approx((97 * 0.1 + 3 * 0.9) / 100)


def test_threshold_rows_cannot_be_differenced_to_a_small_band(tmp_path: Path) -> None:
    # Two entries with the outcome have risks between 0.50 and 0.51: neighbouring rows
    # differ by 2 true positives, so one of them is blanked.
    risk = [0.2] * 50 + [0.505, 0.505] + [0.8] * 48
    outcome = [False] * 40 + [True] * 10 + [True, True] + [True] * 20 + [False] * 28
    evaluation = _evaluate(_predictions(risk, outcome))
    raw = {
        round(t, 2): tp
        for t, tp in zip(
            evaluation.thresholds.column("threshold").to_pylist(),
            evaluation.thresholds.column("true_positives").to_pylist(),
            strict=True,
        )
    }
    assert raw[0.5] - raw[0.51] == 2
    export_evaluation(evaluation, tmp_path / "out")
    data = audit(tmp_path / "out", 5, development=False, subgroup_sizes=_sizes_of(evaluation))
    shown = {float(r["threshold"]): r["true_positives"] for r in data["threshold"]}
    assert shown[0.5] == "" or shown[0.51] == ""
    blank = [r for r in data["threshold"] if r["true_positives"] == ""]
    assert blank and all(r["net_benefit"] == "" and r["sensitivity"] == "" for r in blank)


def test_few_outcomes_withhold_the_whole_evaluation(tmp_path: Path) -> None:
    risk = np.linspace(0.01, 0.5, 100).tolist()
    outcome = [False] * 97 + [True] * 3
    evaluation = _evaluate(_predictions(risk, outcome))
    export_evaluation(evaluation, tmp_path / "out")
    data = audit(tmp_path / "out", 5, development=False, subgroup_sizes=_sizes_of(evaluation))
    assert data["evaluation"][0]["n"] == "100"
    assert data["evaluation"][0]["n_outcomes"] == ""
    assert all(r["value"] == "" and r["reason"] == "suppressed" for r in data["metric"])
    assert all(r["observed_risk"] == "" for r in data["calibration_curve"])
    assert all(r["n"] == "" and r["n_outcomes"] == "" for r in data["subgroup"])
    assert all(r["n"] == "" for r in data["calibration"])


@pytest.mark.parametrize("minimum", [0, 1])
def test_a_minimum_of_zero_or_one_exports_everything(tmp_path: Path, minimum: int) -> None:
    evaluation = _evaluate(_small_cells())
    export_evaluation(evaluation, tmp_path / "out", min_cell_count=minimum)
    data = audit(tmp_path / "out", minimum, development=False)
    check_readable(tmp_path / "out", minimum, development=False)
    assert [_int(r["n"]) for r in data["calibration"]] == evaluation.calibration.column(
        "n"
    ).to_pylist()
    assert [_int(r["true_positives"]) for r in data["threshold"]] == evaluation.thresholds.column(
        "true_positives"
    ).to_pylist()
    values = evaluation.metrics.column("value").to_pylist()
    assert [None if r["value"] == "" else float(r["value"]) for r in data["metric"]] == values
    assert [_int(r["n"]) for r in data["subgroup"]] == evaluation.subgroups.column("n").to_pylist()


def test_a_negative_minimum_is_refused(tmp_path: Path) -> None:
    evaluation = _evaluate(_small_cells())
    with pytest.raises(SpecError, match="negative"):
        export_evaluation(evaluation, tmp_path / "out", min_cell_count=-1)
    assert not (tmp_path / "out").exists()


def test_an_export_replaces_an_export_and_refuses_other_content(tmp_path: Path) -> None:
    evaluation = _evaluate(_small_cells())
    export_evaluation(evaluation, tmp_path / "out")
    (tmp_path / "out" / "stale.csv").write_text("x\n")
    export_evaluation(evaluation, tmp_path / "out")
    assert not (tmp_path / "out" / "stale.csv").exists()
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "notes.txt").write_text("mine")
    with pytest.raises(DataError, match="not an export"):
        export_evaluation(evaluation, tmp_path / "mine")
    assert (tmp_path / "mine" / "notes.txt").read_text() == "mine"


def test_every_table_of_an_evaluation_is_exported_under_a_rule() -> None:
    # ADR 0011: a table is either covered by a suppression rule or not exported. A new
    # table on Evaluation fails here until export_evaluation has a rule for it.
    exported = {
        "metrics": "metric",
        "calibration": "calibration",
        "calibration_curve": "calibration_curve",
        "thresholds": "threshold",
        "subgroups": "subgroup",
    }
    tables = {
        name
        for name, member in inspect.getmembers(Evaluation)
        if isinstance(member, property)
        and "Table" in str(inspect.signature(member.fget).return_annotation)  # type: ignore[arg-type]
    }
    assert tables == set(exported)
    assert set(exported.values()) <= set(_EVALUATION_TABLES)


@settings(max_examples=40, deadline=None)
@given(
    risks=st.lists(st.integers(1, 99), min_size=5, max_size=60),
    outcomes=st.lists(st.booleans(), min_size=60, max_size=60),
    sexes=st.lists(st.sampled_from(["female", "male", "unknown"]), min_size=60, max_size=60),
    minimum=st.integers(2, 10),
)
def test_no_small_count_survives_an_evaluation_export(
    risks: list[int], outcomes: list[bool], sexes: list[str], minimum: int
) -> None:
    n = len(risks)
    predictions = _predictions(
        [r / 100 for r in risks], outcomes[:n], sex=sexes[:n], age=[r % 50 + 20 for r in risks]
    )
    evaluation = _evaluate(predictions)
    with tempfile.TemporaryDirectory() as work:
        export_evaluation(evaluation, Path(work) / "out", min_cell_count=minimum)
        audit(Path(work) / "out", minimum, development=False, subgroup_sizes=_sizes_of(evaluation))


@settings(max_examples=60, deadline=None)
@given(
    risks=st.lists(st.integers(1, 99), min_size=5, max_size=60),
    outcomes=st.lists(st.booleans(), min_size=60, max_size=60),
    sexes=st.lists(st.sampled_from(["female", "male", "unknown"]), min_size=60, max_size=60),
    minimum=st.integers(0, 10),
)
def test_an_evaluation_read_back_from_its_export_exports_to_the_same_tables(
    risks: list[int], outcomes: list[bool], sexes: list[str], minimum: int
) -> None:
    from prognos._results import _evaluations_from_export

    n = len(risks)
    predictions = _predictions(
        [r / 100 for r in risks], outcomes[:n], sex=sexes[:n], age=[r % 50 + 20 for r in risks]
    )
    evaluation = _evaluate(predictions)
    with tempfile.TemporaryDirectory() as work:
        first, second = Path(work) / "first", Path(work) / "second"
        export_evaluation(evaluation, first, min_cell_count=minimum)
        (read,) = _evaluations_from_export(first, minimum).values()
        assert str(read)  # prints although cells are missing
        export_evaluation(read, second, min_cell_count=minimum)
        for table in _EVALUATION_TABLES:
            assert (first / f"{table}.csv").read_text() == (second / f"{table}.csv").read_text()


@settings(max_examples=300, deadline=None)
@given(
    n_train=st.integers(0, 40),
    e_train=st.integers(0, 40),
    n_test=st.integers(0, 20),
    e_test=st.integers(0, 20),
    unused=st.integers(0, 8),
    e_unused=st.integers(0, 8),
    cv_gap=st.integers(0, 3),
    minimum=st.integers(2, 10),
)
def test_no_evaluation_can_be_rebuilt_from_the_population(
    n_train: int,
    e_train: int,
    n_test: int,
    e_test: int,
    unused: int,
    e_unused: int,
    cv_gap: int,
    minimum: int,
) -> None:
    e_train, e_test, e_unused = min(e_train, n_train), min(e_test, n_test), min(e_unused, unused)
    n_cv = max(n_train - cv_gap, 0)
    sizes = {
        "train": (n_train, e_train),
        "cv": (n_cv, min(e_train, n_cv)),
        "test": (n_test, e_test),
    }
    population = (n_train + n_test + unused, e_train + e_test + e_unused)
    withheld = _withhold_across_labels(sizes, population, minimum)
    data = {
        "evaluation": [
            {
                "label": label,
                "n": "" if withheld[label].n else str(n),
                "n_outcomes": "" if withheld[label].outcomes else str(e),
            }
            for label, (n, e) in sizes.items()
        ]
    }
    _check_population(data, population, minimum)
    # Outcome counts are all or nothing, and a withheld size withholds them all.
    assert len({w.outcomes for w in withheld.values()}) == 1
    if any(w.n for w in withheld.values()):
        assert all(w.outcomes for w in withheld.values())
    for row in data["evaluation"]:
        n, e = _int(row["n"]), _int(row["n_outcomes"])
        assert _ok(n, minimum)
        if e is not None:
            assert n is not None and _ok(e, minimum) and _ok(n - e, minimum)


def test_a_withheld_size_withholds_every_outcome_count() -> None:
    # The cross-validated rows are 3 fewer than the training rows (so both sizes are
    # withheld) but hold 10 more outcomes: every outcome count and every difference of
    # outcome counts is allowed. A withheld size with a shown outcome count would come
    # back from the metrics (the rate), so every outcome count is withheld.
    sizes = {"train": (100, 30), "cv": (97, 40), "test": (50, 10)}
    withheld = _withhold_across_labels(sizes, (150, 40), 5)
    assert withheld["cv"].n and withheld["train"].n and not withheld["test"].n
    assert all(w.outcomes for w in withheld.values())


def test_a_small_difference_of_train_and_cv_outcomes_withholds_every_outcome_count() -> None:
    # Each evaluation and the population are allowed, but the training rows hold 3 more
    # outcomes than the same rows cross-validated: shown side by side, 30 - 27 is 3.
    sizes = {"train": (100, 30), "cv": (100, 27), "test": (50, 10)}
    withheld = _withhold_across_labels(sizes, (150, 40), 5)
    assert not any(w.n for w in withheld.values())
    assert all(w.outcomes for w in withheld.values())
    shown = _withhold_across_labels({**sizes, "cv": (100, 30)}, (150, 40), 5)
    assert not any(w.outcomes for w in shown.values())


@settings(max_examples=200, deadline=None)
@given(
    positives=st.lists(st.integers(0, 99), max_size=40),
    negatives=st.lists(st.integers(0, 99), max_size=40),
    minimum=st.integers(2, 10),
)
def test_no_two_shown_threshold_rows_differ_by_a_small_count(
    positives: list[int], negatives: list[int], minimum: int
) -> None:
    rows = []
    for t in range(1, 100):
        tp = sum(p >= t for p in positives)
        fp = sum(q >= t for q in negatives)
        rows.append(
            {
                "threshold": t / 100,
                "true_positives": tp,
                "false_positives": fp,
                "true_negatives": len(negatives) - fp,
                "false_negatives": len(positives) - tp,
            }
        )
    calibration = pa.table(
        {
            "horizon": pa.nulls(0, pa.int64()),
            "risk_group": pa.array([], pa.int64()),
            "min_risk": pa.array([], pa.float64()),
            "n": pa.array([], pa.int64()),
            "n_outcomes": pa.array([], pa.int64()),
        }
    )
    table = pa.Table.from_pylist(
        [r | {"horizon": None} | dict.fromkeys(THRESHOLD_RATIOS, 0.5) for r in rows]
    )
    out = _shareable_thresholds(table, calibration, _Withheld(), minimum).to_pylist()
    for name in ("true_positives", "false_positives", "true_negatives", "false_negatives"):
        values = [row[name] for row in out]
        assert all(_ok(v, minimum) for v in values)
        assert _shown_pairs_ok(values, minimum)
    assert _shown_pairs_ok([len(positives), *(r["true_positives"] for r in out)], minimum)
    assert _shown_pairs_ok([len(negatives), *(r["false_positives"] for r in out)], minimum)


def _survival_evaluation(groups: Sequence[tuple[int, int, int]]) -> Evaluation:
    """A survival evaluation built by hand: calibration groups of (n, outcomes, censored)."""
    k = len(groups)
    n = sum(g[0] for g in groups)
    e = sum(g[1] for g in groups)
    calibration = pa.table(
        {
            "horizon": pa.array([365] * k, pa.int64()),
            "risk_group": pa.array(range(1, k + 1), pa.int64()),
            "min_risk": pa.array([0.1 * i for i in range(k)], pa.float64()),
            "max_risk": pa.array([0.1 * i + 0.05 for i in range(k)], pa.float64()),
            "n": pa.array([g[0] for g in groups], pa.int64()),
            "n_outcomes": pa.array([g[1] for g in groups], pa.int64()),
            "n_censored": pa.array([g[2] for g in groups], pa.int64()),
            "mean_risk": pa.array([0.1 * i + 0.02 for i in range(k)], pa.float64()),
            "observed_risk": pa.array([g[1] / g[0] for g in groups], pa.float64()),
            "lower": pa.array([0.0] * k, pa.float64()),
            "upper": pa.array([1.0] * k, pa.float64()),
        }
    )
    curve = pa.table(
        {
            "horizon": pa.array([365], pa.int64()),
            "risk": pa.array([0.5], pa.float64()),
            "observed_risk": pa.array([0.4], pa.float64()),
            "lower": pa.array([0.3], pa.float64()),
            "upper": pa.array([0.5], pa.float64()),
        }
    )
    thresholds = _evaluate(_predictions([0.5] * 10, [True] * 5 + [False] * 5)).thresholds
    thresholds = thresholds.set_column(
        0, "horizon", pa.array([365] * thresholds.num_rows, pa.int64())
    )
    return Evaluation._create(
        outcome_type="survival",
        label="test",
        n=n,
        n_outcomes=e,
        values=[],
        calibration=calibration,
        calibration_curve=curve,
        thresholds=thresholds,
        confidence_level=0.95,
    )


def test_a_small_survival_calibration_group_is_blanked_with_a_complement(tmp_path: Path) -> None:
    # Survival groups cannot be merged (their observed risk is Kaplan-Meier), so the group
    # of 3 is blanked, and with it the next smallest, since 140 - 137 would give it back.
    evaluation = _survival_evaluation([(50, 10, 5), (40, 12, 6), (3, 1, 0), (47, 20, 7)])
    export_evaluation(evaluation, tmp_path / "out")
    data = audit(tmp_path / "out", 5, development=False, subgroup_sizes={})
    shown = [r["n"] for r in data["calibration"]]
    assert shown == ["50", "", "", "47"]
    assert data["calibration"][1]["observed_risk"] == ""


def test_a_small_censored_count_blanks_a_survival_group(tmp_path: Path) -> None:
    evaluation = _survival_evaluation([(50, 10, 2), (40, 12, 6), (60, 15, 6), (47, 20, 7)])
    export_evaluation(evaluation, tmp_path / "out")
    data = audit(tmp_path / "out", 5, development=False, subgroup_sizes={})
    assert data["calibration"][0]["n"] == "" and data["calibration"][0]["n_censored"] == ""
    # Total censoring at the horizon can be shown in later horizons or diagnostics, so the
    # small censored count in group 0 also blanks a companion group to protect its sum.
    assert [r["n"] == "" for r in data["calibration"]] == [True, True, False, False]
    assert all(r["n_censored"] != "" for r in data["calibration"][2:])


def _survival_predictions_table(
    *,
    day: Sequence[int],
    event: Sequence[bool],
    risk_by_horizon: Mapping[int, Sequence[float]],
    sex: Sequence[str] | None = None,
    age: Sequence[int] | None = None,
    label: str = "test",
) -> Predictions:
    n = len(day)
    horizons = sorted(risk_by_horizon)
    cols: dict[str, Any] = {
        "row_id": pa.array(range(n), pa.int64()),
        "person_id": pa.array(range(1, n + 1), pa.int64()),
        "index_date": pa.array(np.zeros(n, dtype="datetime64[D]"), pa.date32()),
        "outcome": pa.array(list(event), pa.bool_()),
        "days_to_outcome": pa.array(
            [int(d) if o else None for d, o in zip(day, event, strict=True)], pa.int32()
        ),
        "days_at_risk": pa.array(list(day), pa.int32()),
        "age": pa.array(list(age) if age is not None else [50] * n, pa.int16()),
        "sex": pa.array(list(sex) if sex is not None else ["female"] * n).dictionary_encode(),
    }
    for h in horizons:
        cols[f"risk_{h}"] = pa.array(list(risk_by_horizon[h]), pa.float64())
    return Predictions._create(
        pa.table(cols), outcome_type="survival", horizons=horizons, label=label
    )  # type: ignore[arg-type]


def test_survival_horizon_with_small_events_is_suppressed(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n = 200
    day = np.full(n, 400, dtype=np.int64)
    event = np.zeros(n, dtype=bool)
    event[:3] = True
    day[:3] = [20, 40, 60]
    event[3:30] = True
    day[3:30] = rng.integers(150, 350, 27)
    day[30:40] = rng.integers(20, 80, 10)  # 10 censored before day 90
    risk_90 = np.clip(rng.beta(1.2, 12.0, n), 0.005, 0.4)
    risk_365 = np.clip(risk_90 * 2.5, 0.01, 0.8)
    evaluation = evaluate(
        _survival_predictions_table(
            day=day.tolist(), event=event.tolist(), risk_by_horizon={90: risk_90, 365: risk_365}
        ),
        subgroups=(),
        bootstrap_samples=0,
    )
    export_evaluation(evaluation, tmp_path / "out", min_cell_count=5)
    data = audit(tmp_path / "out", 5, development=False, subgroup_sizes={})
    assert data["evaluation"][0]["n_outcomes"] == "30"
    m90 = [r for r in data["metric"] if r["horizon"] == "90"]
    m365 = [r for r in data["metric"] if r["horizon"] == "365"]
    assert m90 and all(r["value"] == "" and r["reason"] == "suppressed" for r in m90)
    assert any(r["metric"] == "auc_at_horizon" and r["value"] != "" for r in m365)
    assert all(r["n"] == "" for r in data["calibration"] if r["horizon"] == "90")
    assert all(r["observed_risk"] == "" for r in data["calibration_curve"] if r["horizon"] == "90")
    assert all(r["true_positives"] == "" for r in data["threshold"] if r["horizon"] == "90")


def test_survival_last_horizon_small_complement_withholds_printed_and_summaries(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(12)
    n = 200
    day = np.full(n, 400, dtype=np.int64)
    event = np.zeros(n, dtype=bool)
    event[:25] = True
    day[:25] = rng.integers(10, 85, 25)
    event[25:28] = True
    day[25:28] = [150, 200, 250]  # outcomes - e(90) == 3 < 5
    risk_90 = np.clip(rng.uniform(0.05, 0.4, n), 0.01, 0.9)
    evaluation = evaluate(
        _survival_predictions_table(
            day=day.tolist(), event=event.tolist(), risk_by_horizon={90: risk_90}
        ),
        subgroups=(),
        bootstrap_samples=0,
    )
    text = str(evaluation)
    assert "suppressed (fewer than 5" in text
    assert not re.search(r"-?\d+\.\d{3}", text)
    export_evaluation(evaluation, tmp_path / "out", min_cell_count=5)
    data = audit(tmp_path / "out", 5, development=False, subgroup_sizes={})
    # Horizon 90 is the last horizon, so horizon-free summary metrics are suppressed too.
    for row in data["metric"]:
        assert row["value"] == "" and row["reason"] == "suppressed", row


def test_survival_subgroup_horizon_suppression_and_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(13)
    n = 300
    sex = ["female"] * 100 + ["male"] * 100 + ["unknown"] * 100
    day = np.full(n, 400, dtype=np.int64)
    event = np.zeros(n, dtype=bool)
    # female: 2 events by 90, 13 between 90 and 365 (15 total)
    event[:2], day[:2] = True, [20, 50]
    event[2:15], day[2:15] = True, rng.integers(150, 350, 13)
    # male: 10 events by 90, 5 between 90 and 365 (15 total)
    event[100:110], day[100:110] = True, rng.integers(15, 80, 10)
    event[110:115], day[110:115] = True, rng.integers(150, 350, 5)
    # unknown: 10 events by 90, 6 between 90 and 365 (16 total; keeps male complement >= 5)
    event[200:210], day[200:210] = True, rng.integers(15, 80, 10)
    event[210:216], day[210:216] = True, rng.integers(150, 350, 6)
    risk_90 = np.clip(rng.uniform(0.05, 0.3, n), 0.01, 0.8)
    risk_365 = np.clip(risk_90 * 1.8, 0.02, 0.9)
    evaluation = evaluate(
        _survival_predictions_table(
            day=day.tolist(),
            event=event.tolist(),
            risk_by_horizon={90: risk_90, 365: risk_365},
            sex=sex,
        ),
        subgroups=("sex",),
        bootstrap_samples=0,
    )
    export_evaluation(evaluation, tmp_path / "out", min_cell_count=5)
    data = audit(tmp_path / "out", 5, development=False, subgroup_sizes=_sizes_of(evaluation))
    assert any(r["subgroup"] == "sex=female" and r["n"] == "100" for r in data["subgroup"])
    fem_90 = [r for r in data["metric"] if r["subgroup"] == "sex=female" and r["horizon"] == "90"]
    fem_365 = [r for r in data["metric"] if r["subgroup"] == "sex=female" and r["horizon"] == "365"]
    male_90 = [r for r in data["metric"] if r["subgroup"] == "sex=male" and r["horizon"] == "90"]
    unk_90 = [r for r in data["metric"] if r["subgroup"] == "sex=unknown" and r["horizon"] == "90"]
    assert fem_90 and all(r["value"] == "" and r["reason"] == "suppressed" for r in fem_90)
    assert any(r["value"] != "" for r in fem_365)
    # Only one of (male, unknown) may stay shown at day 90, otherwise e_90 - (male + unknown) = 2
    # would leak female's 2 events.
    shown_90 = [
        any(r["value"] != "" for r in male_90),
        any(r["value"] != "" for r in unk_90),
    ]
    assert sum(shown_90) == 1
    # Round-trip subgroup horizon counts serialization used by results persistence.
    assert evaluation._subgroup_horizon_counts is not None
    reloaded = Evaluation._create(
        outcome_type="survival",
        label="test",
        n=evaluation.n,
        n_outcomes=evaluation.n_outcomes,
        values=[
            evaluation.metric(r["metric"], horizon=r["horizon"], subgroup=r["subgroup"])
            for r in evaluation.metrics.to_pylist()
        ],
        calibration=evaluation.calibration,
        calibration_curve=evaluation.calibration_curve,
        thresholds=evaluation.thresholds,
        confidence_level=evaluation.confidence_level,
        subgroups=evaluation.subgroups,
        subgroup_horizon_counts=evaluation._subgroup_horizon_counts,
    )
    export_evaluation(reloaded, tmp_path / "out2", min_cell_count=5)
    data2 = audit(tmp_path / "out2", 5, development=False, subgroup_sizes=_sizes_of(evaluation))
    fem2_90 = [r for r in data2["metric"] if r["subgroup"] == "sex=female" and r["horizon"] == "90"]
    assert fem2_90 and all(r["value"] == "" and r["reason"] == "suppressed" for r in fem2_90)

    # Full disk write/read round-trip via _results preserves _subgroup_horizon_counts too.
    from prognos._results import _evaluation as read_eval_dir
    from prognos._results import _write_evaluation as write_eval_dir

    eval_dir = tmp_path / "persisted_eval"
    about = write_eval_dir(evaluation, eval_dir)
    loaded_eval = read_eval_dir(eval_dir, "test", about)
    assert loaded_eval._subgroup_horizon_counts == evaluation._subgroup_horizon_counts
    export_evaluation(loaded_eval, tmp_path / "out3", min_cell_count=5)
    data3 = audit(tmp_path / "out3", 5, development=False, subgroup_sizes=_sizes_of(evaluation))
    fem3_90 = [r for r in data3["metric"] if r["subgroup"] == "sex=female" and r["horizon"] == "90"]
    assert fem3_90 and all(r["value"] == "" and r["reason"] == "suppressed" for r in fem3_90)


def _two_horizon_survival_eval(
    groups_180: Sequence[tuple[int, int, int]],
    groups_365: Sequence[tuple[int, int, int]],
    *,
    tp_180_override: tuple[int, int] | None = None,
) -> Evaluation:
    rows = []
    for h, grp in ((180, groups_180), (365, groups_365)):
        for k, (n_g, e_g, c_g) in enumerate(grp, start=1):
            rows.append(
                {
                    "horizon": h,
                    "risk_group": k,
                    "min_risk": 0.1 * (k - 1),
                    "max_risk": 0.1 * k,
                    "n": n_g,
                    "n_outcomes": e_g,
                    "n_censored": c_g,
                    "mean_risk": 0.1 * (k - 1) + 0.05,
                    "observed_risk": e_g / n_g,
                    "lower": 0.0,
                    "upper": 1.0,
                }
            )
    calibration = pa.Table.from_pylist(rows)
    n_tot = sum(g[0] for g in groups_365)
    e_tot = sum(g[1] for g in groups_365)
    curve = pa.table(
        {
            "horizon": pa.array([180, 365], pa.int64()),
            "risk": pa.array([0.25, 0.25], pa.float64()),
            "observed_risk": pa.array([0.2, 0.25], pa.float64()),
            "lower": pa.array([0.1, 0.15], pa.float64()),
            "upper": pa.array([0.3, 0.35], pa.float64()),
        }
    )
    e_180 = sum(g[1] for g in groups_180)
    c_180 = sum(g[2] for g in groups_180)
    c_365 = sum(g[2] for g in groups_365)
    ctrl_180 = n_tot - e_180 - c_180
    ctrl_365 = n_tot - e_tot - c_365
    t_rows = []
    for h, ev_h, ctrl_h in ((180, e_180, ctrl_180), (365, e_tot, ctrl_365)):
        for thr in (0.1, 0.5):
            tp = ev_h if thr == 0.1 else max(0, ev_h - 10)
            if h == 180 and tp_180_override is not None and thr == 0.5:
                tp, fp = tp_180_override
            else:
                fp = ctrl_h if thr == 0.1 else max(0, ctrl_h - 20)
            fn = ev_h - tp
            tn = ctrl_h - fp
            t_rows.append(
                {
                    "horizon": h,
                    "threshold": thr,
                    "true_positives": tp,
                    "false_positives": fp,
                    "true_negatives": tn,
                    "false_negatives": fn,
                    "sensitivity": tp / max(ev_h, 1),
                    "specificity": tn / max(ctrl_h, 1),
                    "positive_predictive_value": tp / max(tp + fp, 1),
                    "negative_predictive_value": tn / max(tn + fn, 1),
                    "net_benefit": 0.05,
                }
            )
    thresholds = pa.Table.from_pylist(t_rows)
    values = [
        MetricValue(metric="auc_at_horizon", value=0.7, lower=None, upper=None, horizon=180),
        MetricValue(metric="auc_at_horizon", value=0.72, lower=None, upper=None, horizon=365),
        MetricValue(metric="c_index", value=0.71, lower=None, upper=None),
    ]
    return Evaluation._create(
        outcome_type="survival",
        label="test",
        n=n_tot,
        n_outcomes=e_tot,
        values=values,
        calibration=calibration,
        calibration_curve=curve,
        thresholds=thresholds,
        confidence_level=0.95,
    )


def test_survival_cross_horizon_and_uncensored_control_suppression(tmp_path: Path) -> None:
    # 1. Cross-horizon total diff of 2 events suppresses earlier horizon 180 while keeping 365.
    small_step = _two_horizon_survival_eval(
        [(50, 10, 5), (50, 10, 5)],
        [(50, 11, 5), (50, 11, 5)],
    )
    export_evaluation(small_step, tmp_path / "step", min_cell_count=5)
    d1 = audit(tmp_path / "step", 5, development=False, subgroup_sizes={})
    assert all(r["value"] == "" for r in d1["metric"] if r["horizon"] == "180")
    assert any(r["value"] != "" for r in d1["metric"] if r["horizon"] == "365")

    # 2. Single calibration group diff of 2 events (overall diff >= 5) blanks it + companion.
    group_step = _two_horizon_survival_eval(
        [(50, 10, 5), (50, 10, 5), (50, 10, 5)],
        [(50, 12, 10), (50, 20, 10), (50, 20, 10)],
    )
    export_evaluation(group_step, tmp_path / "gstep", min_cell_count=5)
    d2 = audit(tmp_path / "gstep", 5, development=False, subgroup_sizes={})
    c180 = [r for r in d2["calibration"] if r["horizon"] == "180"]
    assert c180[0]["n"] == "" and any(r["n"] == "" for r in c180[1:])

    # 3. Single threshold row diff of 2 events between horizons blanks only that row at 180.
    thr_eval = _two_horizon_survival_eval(
        [(50, 15, 5), (50, 15, 5), (50, 15, 5)],
        [(50, 22, 12), (50, 22, 12), (50, 22, 12)],
        tp_180_override=(54, 70),  # 365 at t=0.5 has tp=66-10=56 -> diff = 2!
    )
    export_evaluation(thr_eval, tmp_path / "tstep", min_cell_count=5)
    d3 = audit(tmp_path / "tstep", 5, development=False, subgroup_sizes={})
    t180 = [r for r in d3["threshold"] if r["horizon"] == "180"]
    assert t180[1]["true_positives"] == "" and t180[0]["true_positives"] != ""

    # 4. Small uncensored control count (u = 20 - 10 - 8 = 2) blanks group + companion.
    uncensored_small = _survival_evaluation([(20, 10, 8), (40, 10, 5), (50, 10, 5), (60, 10, 5)])
    export_evaluation(uncensored_small, tmp_path / "uctrl", min_cell_count=5)
    d4 = audit(tmp_path / "uctrl", 5, development=False, subgroup_sizes={})
    assert [r["n"] == "" for r in d4["calibration"]] == [True, True, False, False]

    # 5. Zero-censoring survival horizon checks threshold rows against calibration cutoffs
    # (threshold 0.15 has tp=38, differing by 2 from group 2+ cumulative tp=40 at min_risk=0.1).
    cal_zc = _survival_evaluation([(50, 10, 0), (50, 20, 0), (50, 20, 0)])
    t_zc = pa.Table.from_pylist(
        [
            {
                "horizon": 365,
                "threshold": 0.15,
                "true_positives": 38,
                "false_positives": 50,
                "true_negatives": 50,
                "false_negatives": 12,
                "sensitivity": 38 / 50,
                "specificity": 50 / 100,
                "positive_predictive_value": 38 / 88,
                "negative_predictive_value": 50 / 62,
                "net_benefit": 0.1,
            }
        ]
    )
    zc_eval = Evaluation._create(
        outcome_type="survival",
        label="test",
        n=150,
        n_outcomes=50,
        values=[],
        calibration=cal_zc.calibration,
        calibration_curve=cal_zc.calibration_curve,
        thresholds=t_zc,
        confidence_level=0.95,
    )
    export_evaluation(zc_eval, tmp_path / "zc", min_cell_count=5)
    d5 = audit(tmp_path / "zc", 5, development=False, subgroup_sizes={})
    assert d5["threshold"][0]["true_positives"] == ""


# --- Hand-built development results -----------------------------------------------------


def _population_table(outcome: Sequence[bool], sex: Sequence[str], age: Sequence[int]) -> pa.Table:
    n = len(outcome)
    return pa.table(
        {
            "row_id": pa.array(range(n), pa.int32()),
            "person_id": pa.array(range(1, n + 1), pa.int64()),
            "index_date": pa.array([0] * n, pa.int32()).cast(pa.date32()),
            "outcome": pa.array(list(outcome), pa.bool_()),
            "days_to_outcome": pa.array([100 if o else None for o in outcome], pa.int32()),
            "days_at_risk": pa.array([100] * n, pa.int32()),
            "follow_up_complete": pa.array([True] * n, pa.bool_()),
            "days_of_prior_observation": pa.array([400] * n, pa.int32()),
            "age": pa.array(list(age), pa.int16()),
            "sex": pa.array(list(sex)),
        }
    )


def _hand_built(
    test_outcomes: int, *, seed: int = 0, estimator: pg.LogisticRegression | None = None
) -> DevelopmentResult:
    """A development of 330 training and 70 test entries, fitted with Cyclops.

    Three people have unknown sex (no sex covariate), three are in their seventies, and
    the attrition removes 3 entries at one step.
    """
    rng = np.random.default_rng(seed)
    n_train, n_test = 330, 70
    n = n_train + n_test
    signal = rng.random((n, 3)) < 0.3
    risk = 1 / (1 + np.exp(-(-1.6 + 1.2 * signal[:, 0] + 0.8 * signal[:, 1])))
    outcome = rng.random(n) < risk
    test_rows = np.arange(n_train, n)
    outcome[test_rows] = False
    outcome[test_rows[:test_outcomes]] = True
    sex = ["female" if i % 2 else "male" for i in range(n)]
    sex[5:8] = ["unknown"] * 3
    age = [40 + (i % 20) for i in range(n)]
    age[10:13] = [72, 73, 74]
    names = ["sex = female", "sex = male", "covariate a", "covariate b", "covariate c"]
    reference = pa.table(
        {
            "covariate_id": pa.array(range(1, 6), pa.int64()),
            "name": names,
            "analysis": ["Demographics", "Demographics", "Concepts", "Concepts", "Concepts"],
            "concept_id": pa.array([8532, 8507, 1, 2, 3], pa.int64()),
            "window_start": pa.array([None, None, -365, -365, -365], pa.int32()),
            "window_end": pa.array([None, None, -1, -1, -1], pa.int32()),
            "is_binary": [True] * 5,
            "missing_means_zero": [True] * 5,
        }
    )
    pairs = [(i, 1 if s == "female" else 2) for i, s in enumerate(sex) if s != "unknown"]
    pairs += [(i, 3 + j) for i in range(n) for j in range(3) if signal[i, j]]
    pairs.sort()
    covariates = pa.table(
        {
            "row_id": pa.array([r for r, _ in pairs], pa.int32()),
            "covariate_id": pa.array([c for _, c in pairs], pa.int64()),
            "value": pa.array([1.0] * len(pairs), pa.float32()),
        }
    )
    data = PredictionData.from_arrow(
        PROBLEM,
        population=_population_table(outcome.tolist(), sex, age),
        covariates=covariates,
        covariate_reference=reference,
    )
    e = int(outcome.sum())
    steps = [
        AttritionStep(
            step="target_cohort",
            description="",
            entries=n + 13,
            persons=n + 13,
            outcomes=e + 4,
            removed_entries=0,
            removed_persons=0,
        ),
        AttritionStep(
            step="in_observation",
            description="",
            entries=n + 10,
            persons=n + 10,
            outcomes=e + 4,
            removed_entries=3,
            removed_persons=3,
        ),
        AttritionStep(
            step="prior_outcome",
            description="",
            entries=n,
            persons=n,
            outcomes=e,
            removed_entries=10,
            removed_persons=10,
        ),
    ]
    data = PredictionData._create(
        problem=data.problem,
        covariates=data.covariates,
        population=data.population,
        attrition=Attrition._create(steps),
        covariate_data=data.covariate_data,
        source=data.source,
        provenance=data.provenance,
    )
    parts = [f"fold_{i % 3}" for i in range(n_train)] + ["test"] * n_test
    partition = Partition.from_arrow(
        pa.table(
            {
                "row_id": pa.array(range(n), pa.int32()),
                "person_id": pa.array(range(1, n + 1), pa.int64()),
                "part": parts,
            }
        )
    )
    estimator = estimator or pg.LogisticRegression(variance=0.1)
    model = pg.fit(estimator, data, partition)
    predictions = {
        "train": pg.predict(model, data, rows=partition.train, label="train"),
        "test": pg.predict(model, data, rows=partition.test, label="test"),
    }
    if model.cv_predictions is not None:
        predictions["cv"] = model.cv_predictions
    evaluations = {label: _evaluate(p) for label, p in predictions.items()}
    import dataclasses

    test = evaluations["test"]
    model = model._replace(
        development=dataclasses.replace(
            model.development,
            performance=test.metrics,
            test_n=test.n,
            test_n_outcomes=test.n_outcomes,
        )
    )
    analysis = Analysis(problem=PROBLEM, estimator=estimator, name="hand built")
    return DevelopmentResult._create(
        analysis=analysis,
        model=model,
        evaluation=evaluations,  # type: ignore[arg-type]
        diagnostics=pg.diagnose(data, partition),
        data=data,
        partition=partition,
        predictions=predictions,  # type: ignore[arg-type]
        provenance=capture_provenance(spec_hash=spec_hash(analysis), source=None, seed=0),
    )


def _true_subgroup_sizes(result: DevelopmentResult) -> dict[tuple[str, str], tuple[int, int]]:
    sizes: dict[tuple[str, str], tuple[int, int]] = {}
    for label, predictions in result.predictions.items():
        rows = predictions.to_arrow().to_pylist()
        for key in ("sex", "age"):
            levels: dict[str, list[bool]] = {}
            for row in rows:
                if key == "sex":
                    name = f"sex={row['sex']}"
                else:
                    lo = row["age"] // 10 * 10
                    name = f"age_group={lo}-{lo + 9}"
                levels.setdefault(name, []).append(bool(row["outcome"]))
            for name, outcome in levels.items():
                sizes[(label, name)] = (len(outcome), sum(outcome))
    return sizes


def _population_of(result: DevelopmentResult) -> tuple[int, int]:
    development = result.model.development
    assert development.n_outcomes is not None
    return development.n, development.n_outcomes


cyclops = pytest.mark.cyclops


@pytest.fixture(scope="module")
def hand_built() -> DevelopmentResult:
    pytest.importorskip("cyclops")
    return _hand_built(test_outcomes=20)


@cyclops
@pytest.mark.parametrize("minimum", [0, 5, 11])
def test_a_hand_built_development_export_leaks_no_small_count(
    hand_built: DevelopmentResult, tmp_path: Path, minimum: int
) -> None:
    export_development(hand_built, tmp_path / "out", min_cell_count=minimum)
    data = audit(
        tmp_path / "out",
        minimum,
        development=True,
        population=_population_of(hand_built),
        subgroup_sizes=_true_subgroup_sizes(hand_built),
    )
    general_audit(tmp_path / "out", hand_built, minimum)
    check_readable(tmp_path / "out", minimum, development=True)
    if minimum < 5:
        return
    # The attrition step that removed 3 entries is merged with its neighbour.
    attrition = {r["step"]: r for r in data["attrition"]}
    assert attrition["in_observation"]["entries"] == ""
    assert attrition["prior_outcome"]["removed_entries"] == ""
    # The three people in their seventies and the three of unknown sex are not shown,
    # and a subgroup's metrics are shown only where its size is.
    metric_groups = {r["subgroup"] for r in data["metric"] if r["value"] != ""}
    assert "age_group=70-79" not in metric_groups
    assert "sex=unknown" not in metric_groups
    sizes = {r["subgroup"] for r in data["subgroup"] if r["n"] != ""}
    assert metric_groups - {""} == sizes
    if minimum == 5:
        assert "sex=female" in metric_groups
    _check_model_agrees(hand_built.model, tmp_path / "out", minimum)
    # Unknown sex is the population minus the sex levels, so one level is blanked.
    sexes = [r for r in data["covariate_summary"] if r["name"].startswith("sex")]
    assert any(r["count"] == "" for r in sexes)


@cyclops
def test_a_small_test_set_withholds_every_evaluation_it_could_be_rebuilt_from(
    tmp_path: Path,
) -> None:
    # A variance search, so that the model has cross-validated tuning scores.
    result = _hand_built(test_outcomes=3, estimator=pg.LogisticRegression())
    assert result.model.tuning is not None
    export_development(result, tmp_path / "out")
    data = audit(
        tmp_path / "out",
        5,
        development=True,
        population=_population_of(result),
        subgroup_sizes=_true_subgroup_sizes(result),
    )
    # 3 test outcomes would be the population's outcomes minus the training outcomes,
    # and the split's arithmetic gives them from the population's outcomes alone: the
    # population's outcome count is withheld too, wherever it appears.
    assert all(r["n_outcomes"] == "" for r in data["evaluation"])
    assert all(r["value"] == "" for r in data["metric"])
    assert _population_outcomes_shown(tmp_path / "out", data) == []
    assert all(r["count"] != "" for r in data["covariate_summary"] if r["name"] == "covariate a")
    saved = json.loads((tmp_path / "out" / "model" / "development.json").read_text())
    assert saved["performance"] is None and saved["n_outcomes"] is None
    _check_model_agrees(result.model, tmp_path / "out", 5)
    _check_printed(result, outcomes_small=True)
    diagnostics = {r["check_id"]: r for r in data["diagnostic"]}
    assert diagnostics["sample_size.test_outcomes"]["message"] == ""
    # Cross-validated scores are computed from the withheld training outcomes.
    assert data["tuning"] and all(r["score"] == "" for r in data["tuning"])
    header = json.loads((tmp_path / "out" / "model" / "model.json").read_text())
    assert all(row["score"] is None for row in header["tuning"])


@cyclops
def test_a_zip_export_holds_the_same_files(hand_built: DevelopmentResult, tmp_path: Path) -> None:
    export_development(hand_built, tmp_path / "out.zip")
    with zipfile.ZipFile(tmp_path / "out.zip") as archive:
        archive.extractall(tmp_path / "unzipped")
    audit(
        tmp_path / "unzipped",
        5,
        development=True,
        population=_population_of(hand_built),
        subgroup_sizes=_true_subgroup_sizes(hand_built),
    )
    check_readable(tmp_path / "unzipped", 5, development=True)


@cyclops
def test_a_negative_minimum_is_refused_for_a_development(
    hand_built: DevelopmentResult, tmp_path: Path
) -> None:
    with pytest.raises(SpecError, match="negative"):
        export_development(hand_built, tmp_path / "out", min_cell_count=-1)


def _replace_train(result: DevelopmentResult, train: Evaluation) -> DevelopmentResult:
    evaluation = dict(result.evaluation)
    evaluation["train"] = train
    return DevelopmentResult._create(
        analysis=result.analysis,
        model=result.model,
        evaluation=evaluation,  # type: ignore[arg-type]
        diagnostics=result.diagnostics,
        data=result.data,
        partition=result.partition,
        predictions=result.predictions,  # type: ignore[arg-type]
        provenance=result.provenance,
    )


@cyclops
def test_test_subgroup_sizes_need_the_rest_of_the_population(
    hand_built: DevelopmentResult, tmp_path: Path
) -> None:
    export_development(hand_built, tmp_path / "plain")
    shown = [r for r in _read(tmp_path / "plain" / "subgroup.csv") if r["n"] != ""]
    assert shown and {r["label"] for r in shown} == {"test"}
    # 20 training rows left out of the training evaluation: the population minus the
    # training and test rows is 20, whose split by sex is not known, so no size is shown.
    rows = hand_built.predictions["train"].to_arrow()
    fewer = _evaluate(
        Predictions._create(
            rows.slice(0, rows.num_rows - 20), outcome_type="binary", horizons=[365], label="train"
        )  # type: ignore[arg-type]
    )
    export_development(_replace_train(hand_built, fewer), tmp_path / "unused")
    assert all(r["n"] == "" for r in _read(tmp_path / "unused" / "subgroup.csv"))
    # A training evaluation that does not record its subgroup sizes: the same.
    train = hand_built.evaluation["train"]
    unrecorded = Evaluation._create(
        outcome_type=train.outcome_type,
        label=train.label,
        n=train.n,
        n_outcomes=train.n_outcomes,
        values=[MetricValue(**row) for row in train.metrics.to_pylist()],
        calibration=train.calibration,
        calibration_curve=train.calibration_curve,
        thresholds=train.thresholds,
        confidence_level=train.confidence_level,
    )
    export_development(_replace_train(hand_built, unrecorded), tmp_path / "unrecorded")
    data = audit(
        tmp_path / "unrecorded",
        5,
        development=True,
        population=_population_of(hand_built),
        subgroup_sizes=_true_subgroup_sizes(hand_built),
    )
    assert all(r["n"] == "" for r in data["subgroup"])
    # Training subgroups are not shown at all.
    assert not [r for r in data["metric"] if r["label"] == "train" and r["subgroup"]]


@cyclops
def test_a_withheld_evaluation_shows_no_subgroup_size(
    hand_built: DevelopmentResult, tmp_path: Path
) -> None:
    # 3 training outcomes are left out of the training evaluation, so the population's
    # outcomes minus the training and test outcomes is 3 and the test outcomes are
    # withheld, though 20 is allowed by itself. Its subgroups are each large enough, but
    # the levels of one variable would add back up to those 20.
    rows = hand_built.predictions["train"].to_arrow()
    outcome = rows.column("outcome").to_pylist()
    flipped = [i for i, o in enumerate(outcome) if o][:3]
    for i in flipped:
        outcome[i] = False
    rows = rows.set_column(
        rows.schema.get_field_index("outcome"), "outcome", pa.array(outcome, pa.bool_())
    )
    train = _evaluate(
        Predictions._create(rows, outcome_type="binary", horizons=[365], label="train")  # type: ignore[arg-type]
    )
    # Without the cross-validated rows, which would withhold the training rows instead.
    replaced = _replace_train(hand_built, train)
    result = DevelopmentResult._create(
        analysis=replaced.analysis,
        model=replaced.model,
        evaluation={k: v for k, v in replaced.evaluation.items() if k != "cv"},
        diagnostics=replaced.diagnostics,
        data=replaced.data,
        partition=replaced.partition,
        predictions=replaced.predictions,  # type: ignore[arg-type]
        provenance=replaced.provenance,
    )
    export_development(result, tmp_path / "out")
    data = audit(
        tmp_path / "out",
        5,
        development=True,
        population=_population_of(result),
        subgroup_sizes=_true_subgroup_sizes(result),
    )
    test = next(r for r in data["evaluation"] if r["label"] == "test")
    assert test["n"] == "70" and test["n_outcomes"] == ""
    assert all(r["n"] == "" for r in data["subgroup"])


@cyclops
def test_a_printed_result_hides_test_metrics_when_another_part_is_small(
    hand_built: DevelopmentResult,
) -> None:
    # The test set's own counts (70 entries, 20 outcomes) are allowed, but a population of
    # 23 outcomes leaves 3 for the training rows: the printed test metrics would give the
    # test outcomes, and with them the training outcomes, back.
    import dataclasses

    development = dataclasses.replace(hand_built.model.development, n_outcomes=23)
    changed = DevelopmentResult._create(
        analysis=hand_built.analysis,
        model=hand_built.model._replace(development=development),
        evaluation=hand_built.evaluation,
        diagnostics=hand_built.diagnostics,
        data=hand_built.data,
        partition=hand_built.partition,
        predictions=hand_built.predictions,  # type: ignore[arg-type]
        provenance=hand_built.provenance,
    )
    test = hand_built.evaluation["test"]
    assert (test.n, test.n_outcomes) == (70, 20)
    assert re.search(r"-?\d+\.\d{3}", str(test))
    _check_printed(changed, outcomes_small=True)
    _check_printed(hand_built, outcomes_small=False)
    assert re.search(r"-?\d+\.\d{3}", str(hand_built))


def test_a_check_quoting_a_blanked_attrition_count_is_blanked() -> None:
    check = {
        "id": "population.outcome_before_risk",
        "status": "warn",
        "value": 0.02,
        "message": "8 entries had the outcome before the first day at risk.",
    }
    shown = [{"step": "outcome_before_risk", "removed_entries": 8}]
    blanked = [{"step": "outcome_before_risk", "removed_entries": None}]
    (kept,) = _diagnostic_rows([check], attrition=shown, outcomes_withheld=False, min_cell_count=5)
    assert kept["message"] == check["message"] and kept["value"] == 0.02
    (gone,) = _diagnostic_rows(
        [check], attrition=blanked, outcomes_withheld=False, min_cell_count=5
    )
    assert gone["message"] is None and gone["value"] is None
    assert gone["status"] == "warn"


# --- Eunomia, journey 1 -----------------------------------------------------------------


@pytest.fixture(scope="module")
def eunomia_result(eunomia_development_v005: DevelopmentResult) -> DevelopmentResult:
    return eunomia_development_v005


@cyclops
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("minimum", [0, 1, 5, 100, 400])
def test_journey_1_exports_no_small_count(
    eunomia_result: DevelopmentResult, tmp_path: Path, minimum: int
) -> None:
    eunomia_result.export(tmp_path / "out", min_cell_count=minimum)
    data = audit(
        tmp_path / "out",
        minimum,
        development=True,
        population=_population_of(eunomia_result),
        subgroup_sizes=_true_subgroup_sizes(eunomia_result),
    )
    general_audit(tmp_path / "out", eunomia_result, minimum)
    check_readable(tmp_path / "out", minimum, development=True)
    labels = [r["label"] for r in data["evaluation"]]
    assert labels == ["train", "cv", "test"]
    if minimum <= 5:
        assert all(r["n_outcomes"] != "" for r in data["evaluation"])
    if minimum == 100:
        # 89 test outcomes are fewer than 100; the training outcomes would give them back.
        assert all(r["n_outcomes"] == "" for r in data["evaluation"])


def _rows_by_column(rows: Rows, names: Sequence[str]) -> list[tuple[Any, ...]]:
    return [tuple(r[n] for n in names) for r in rows]


@cyclops
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_journey_1_with_a_minimum_of_one_exports_the_evaluations_unchanged(
    eunomia_result: DevelopmentResult, tmp_path: Path
) -> None:
    eunomia_result.export(tmp_path / "out", min_cell_count=1)
    data = audit(tmp_path / "out", 1, development=True)
    test = eunomia_result.evaluation["test"]
    rows = [r for r in data["threshold"] if r["label"] == "test"]
    assert [_int(r["false_positives"]) for r in rows] == test.thresholds.column(
        "false_positives"
    ).to_pylist()
    attrition = eunomia_result.attrition.to_arrow().column("entries").to_pylist()
    assert [_int(r["entries"]) for r in data["attrition"]] == attrition


# --- The milestone 3 review's hand-built attacks ----------------------------------------


def test_a_subgroup_whose_size_is_blanked_shows_no_metric(tmp_path: Path) -> None:
    # Reviewer's a1: 120 women and 3 men (1 outcome). Both sizes are blanked (the women
    # would give the men back from the total); the women's calibration-in-the-large and
    # observed / expected ratio gave their rate, 38/120, and with it the men's counts.
    rng = np.random.default_rng(3)
    risk = np.round(rng.uniform(0.05, 0.6, 123), 4)
    outcome = rng.random(123) < risk
    outcome[-3:] = [True, False, False]
    sex = ["female"] * 120 + ["male"] * 3
    evaluation = _evaluate(_predictions(risk.tolist(), outcome.tolist(), sex=sex, age=[45] * 123))
    export_evaluation(evaluation, tmp_path / "out")
    data = audit(tmp_path / "out", 5, development=False, subgroup_sizes=_sizes_of(evaluation))
    sizes = {r["subgroup"]: r["n"] for r in data["subgroup"]}
    assert sizes["sex=female"] == "" and sizes["sex=male"] == ""
    groups = _metric_groups(data["metric"])
    assert ("test", "sex=female") not in groups and ("test", "sex=male") not in groups
    assert _rate(groups[("test", "age_group=40-49")]) is not None


def _one_far_risk(top: float, outcome_of_top: bool) -> Evaluation:
    rng = np.random.default_rng(1)
    risk = np.round(rng.uniform(0.05, 0.6, 200), 3)
    outcome = rng.random(200) < risk
    risk[-1], outcome[-1] = top, outcome_of_top
    return _evaluate(_predictions(risk.tolist(), outcome.tolist()))


@pytest.mark.parametrize("top", [0.873, 0.75, 0.68])
def test_the_curve_shows_no_point_that_one_person_supports(tmp_path: Path, top: float) -> None:
    # Reviewer's a3: one person far above everyone else. The curve near that risk was
    # 0.936 if the person had the outcome and 0.028 if not.
    shown = []
    for outcome in (True, False):
        evaluation = _one_far_risk(top, outcome)
        support = evaluation.calibration_curve.column("n").to_pylist()
        assert max(n for r, n in zip(CURVE_GRID, support, strict=True) if r > 0.61) == 1
        target = tmp_path / str(outcome)
        export_evaluation(evaluation, target)
        data = audit(
            target,
            5,
            development=False,
            subgroup_sizes=_sizes_of(evaluation),
            curve_support={"test": support},
        )
        curve = [r for r in data["calibration_curve"] if r["observed_risk"] != ""]
        assert curve and all(float(r["risk"]) <= 0.61 for r in curve)
        assert "n" not in data["calibration_curve"][0]
        shared = shareable_evaluation(evaluation, min_cell_count=5).calibration_curve
        assert "n" not in shared.column_names
        shown.append([r["observed_risk"] for r in curve if float(r["risk"]) > 0.6])
    # Above the bulk of risks nothing shown differs with the far person's outcome.
    assert shown[0] == shown[1] == []
    # Locally the curve is still given wherever one entry supports it.
    local = _one_far_risk(top, True).calibration_curve
    near = [
        o
        for r, o in zip(CURVE_GRID, local.column("observed_risk").to_pylist(), strict=True)
        if abs(r - top) <= 0.005 + 1e-12
    ]
    assert near and all(o is not None for o in near)


def test_a_curve_without_recorded_support_is_not_shown(tmp_path: Path) -> None:
    evaluation = _evaluate(_small_cells())
    old = Evaluation._create(
        outcome_type="binary",
        label="test",
        n=evaluation.n,
        n_outcomes=evaluation.n_outcomes,
        values=[MetricValue(**row) for row in evaluation.metrics.to_pylist()],
        calibration=evaluation.calibration,
        calibration_curve=evaluation.calibration_curve.drop_columns(["n"]),
        thresholds=evaluation.thresholds,
        confidence_level=evaluation.confidence_level,
        subgroups=evaluation.subgroups,
    )
    export_evaluation(old, tmp_path / "out")
    assert all(r["observed_risk"] == "" for r in _read(tmp_path / "out" / "calibration_curve.csv"))
    export_evaluation(old, tmp_path / "all", min_cell_count=0)
    assert any(r["observed_risk"] != "" for r in _read(tmp_path / "all" / "calibration_curve.csv"))


@cyclops
def test_the_saved_model_and_the_export_agree_on_a_small_test_set(tmp_path: Path) -> None:
    # Reviewer's a2: a test set of 70 with 2 outcomes. Model.save wrote the test
    # performance (rate 2/70 from calibration-in-the-large with the observed / expected
    # ratio) while the export of the same result withheld it.
    result = _hand_built(test_outcomes=2)
    assert (result.model.development.test_n, result.model.development.test_n_outcomes) == (70, 2)
    result.model.save(tmp_path / "model", min_cell_count=5)
    saved = json.loads((tmp_path / "model" / "development.json").read_text())
    assert saved["performance"] is None and saved["n_outcomes"] is None
    export_development(result, tmp_path / "out")
    audit(
        tmp_path / "out",
        5,
        development=True,
        population=_population_of(result),
        subgroup_sizes=_true_subgroup_sizes(result),
    )
    _check_model_agrees(result.model, tmp_path / "out", 5)
    _check_printed(result, outcomes_small=True)


@cyclops
def test_an_intercept_is_kept_when_the_outcomes_are_withheld(tmp_path: Path) -> None:
    # A fitted model must stay shareable: its coefficients and intercept are written even
    # when every outcome count is withheld. ADR 0011 says that the intercept of a model
    # with no covariates gives the training outcome rate.
    result = _hand_built(test_outcomes=2)
    export_development(result, tmp_path / "out")
    loaded = pg.Model.load(tmp_path / "out" / "model")
    assert loaded.intercept == result.model.intercept
    importance, kept = loaded.importance, result.model.importance
    assert (importance is None) == (kept is None)
    if importance is not None and kept is not None:
        assert importance.equals(kept)


# --- Eunomia, the milestone 3 review's cases ---------------------------------------------

_DEMOGRAPHICS = Covariates(
    [
        Demographics(
            age="five_year_groups",
            sex=True,
            race=True,
            ethnicity=True,
            index_year=True,
            index_month=True,
        )
    ]
)
_DEMOGRAPHIC_YEARS = Covariates([Demographics(age="years", sex=True, index_year=True)])
_SHORT = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 30))
REVIEW_CASES: dict[str, dict[str, Any]] = {
    "default_30": {"max_persons": 30, "covariates": _DEMOGRAPHICS},
    "demo_60": {"max_persons": 60, "covariates": _DEMOGRAPHICS},
    "default_100": {"max_persons": 100},
    "demoyears_150": {"max_persons": 150, "covariates": _DEMOGRAPHIC_YEARS},
    "demo_200": {"max_persons": 200, "covariates": _DEMOGRAPHICS},
    "rare_30d_300": {"max_persons": 300, "covariates": _DEMOGRAPHICS, "problem": _SHORT},
    "default_400": {"max_persons": 400},
}
"""The reviewer's Eunomia runs (run_eunomia.py): sample sizes 30 to 400, demographics only
or the default covariates."""


@pytest.fixture(scope="module", params=list(REVIEW_CASES))
def review_case(
    request: pytest.FixtureRequest,
    _session_cdm: pg.CdmDatabase,
    eunomia_cache: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> DevelopmentResult:
    pytest.importorskip("cyclops")
    from .conftest import _cached_development, _shared_root

    options = dict(REVIEW_CASES[request.param])
    problem = options.pop("problem", PROBLEM)

    def _build() -> DevelopmentResult:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pg.develop(
                problem,
                _session_cdm,
                estimator=pg.LogisticRegression(variance=0.05),
                cache=eunomia_cache,
                **options,
            )

    return _cached_development(
        _shared_root(tmp_path_factory), f"export_review_case_{request.param}", _build
    )


def _small_somewhere(result: DevelopmentResult, minimum: int) -> bool:
    """Whether the population or an evaluation has a small outcome or non-outcome count."""
    development = result.model.development
    assert development.n_outcomes is not None
    counts = [(development.n, development.n_outcomes)]
    counts += [(e.n, e.n_outcomes) for e in result.evaluation.values()]
    return any(not (_ok(e, minimum) and _ok(n - e, minimum)) for n, e in counts)


@cyclops
@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_review_cases_leak_no_small_count(
    review_case: DevelopmentResult, tmp_path: Path
) -> None:
    result = review_case
    support = {
        str(label): e.calibration_curve.column("n").to_pylist()
        for label, e in result.evaluation.items()
    }
    truth = {str(label): (e.n, e.n_outcomes) for label, e in result.evaluation.items()}
    # The population's size is always shown (ADR 0011), so a minimum above it is left out.
    for minimum in (m for m in (5, 10, 100) if m <= result.model.development.n):
        directory = tmp_path / f"export_{minimum}"
        result.export(directory, min_cell_count=minimum)
        data = audit(
            directory,
            minimum,
            development=True,
            population=_population_of(result),
            subgroup_sizes=_true_subgroup_sizes(result),
            curve_support=support,
        )
        general_audit(directory, result, minimum)
        _check_model_agrees(result.model, directory, minimum)
        small = _small_somewhere(result, minimum)
        hidden = [r["label"] for r in data["evaluation"] if r["n_outcomes"] == ""]
        assert bool(hidden) == small, (minimum, truth)
        rebuilt = _solve_split(directory)
        if rebuilt is not None:
            # The split's arithmetic works, and gives nothing that is not shown.
            assert not hidden
            assert rebuilt == {k: truth[k] for k in ("train", "test")}
        report = tmp_path / f"report_{minimum}.html"
        write_report(result, report, min_cell_count=minimum)
        text = report.read_text()
        n_outcomes = result.model.development.n_outcomes
        if small:
            assert "Performance is left out" in text
            assert f"{n_outcomes} with the outcome" not in text
    _check_printed(result, outcomes_small=_small_somewhere(result, 5))


# --- Validation exports -------------------------------------------------------------------
#
# A validation export holds the attrition, the evaluation of the validation (and of the
# recalibrated model), the diagnostics, the coverage and the recalibration. The auditor
# below reads it from its files only, plus what the stranger is assumed to know: the
# population's size and outcome count, and the true counts behind the coverage (to check
# that a shown mean does not stand for a small count).

VALIDATION_SITE = pg.DataSource(
    name="site_b",
    cdm_source_name="Site B",
    cdm_version="v5.4",
    vocabulary_version=None,
    source_release_date=None,
    dialect="duckdb",
)


def validation_data(
    n: int,
    outcomes: int,
    *,
    seed: int = 3,
    reference: pa.Table | None = None,
    source: pg.DataSource | None = VALIDATION_SITE,
) -> PredictionData:
    """``n`` entries, ``outcomes`` with the outcome, with the hand-built model's covariates.

    The covariates are those of :func:`_hand_built`, or of ``reference`` (five rows in
    the same order: sex female, sex male and three binary covariates). Three entries
    have unknown sex; the third covariate is held by about 30% of entries, the fourth
    by 3 entries and the fifth by all entries but 2. The attrition removes 3 entries at
    one step and 20 at the next.
    """
    rng = np.random.default_rng(seed)
    outcome = np.zeros(n, dtype=bool)
    outcome[rng.choice(n, outcomes, replace=False)] = True
    sex = ["female" if i % 2 else "male" for i in range(n)]
    sex[0:3] = ["unknown"] * 3
    age = [45 + (i % 30) for i in range(n)]
    if reference is None:
        reference = pa.table(
            {
                "covariate_id": pa.array(range(1, 6), pa.int64()),
                "name": ["sex = female", "sex = male", "covariate a", "covariate b", "covariate c"],
                "analysis": ["Demographics", "Demographics", "Concepts", "Concepts", "Concepts"],
                "concept_id": pa.array([8532, 8507, 1, 2, 3], pa.int64()),
                "window_start": pa.array([None, None, -365, -365, -365], pa.int32()),
                "window_end": pa.array([None, None, -1, -1, -1], pa.int32()),
                "is_binary": [True] * 5,
                "missing_means_zero": [True] * 5,
            }
        )
    ids = reference.column("covariate_id").to_pylist()
    common = rng.random(n) < 0.3
    pairs = [(i, ids[0] if s == "female" else ids[1]) for i, s in enumerate(sex) if s != "unknown"]
    pairs += [(i, ids[2]) for i in range(n) if common[i]]
    pairs += [(i, ids[3]) for i in range(3)]
    pairs += [(i, ids[4]) for i in range(2, n)]
    pairs.sort()
    covariates = pa.table(
        {
            "row_id": pa.array([r for r, _ in pairs], pa.int32()),
            "covariate_id": pa.array([c for _, c in pairs], pa.int64()),
            "value": pa.array([1.0] * len(pairs), pa.float32()),
        }
    )
    data = PredictionData.from_arrow(
        PROBLEM,
        population=_population_table(outcome.tolist(), sex, age),
        covariates=covariates,
        covariate_reference=reference,
        source=source,
    )
    e = int(outcome.sum())
    steps = [
        AttritionStep(
            step="target_cohort",
            description="",
            entries=n + 23,
            persons=n + 23,
            outcomes=e + 9,
            removed_entries=0,
            removed_persons=0,
        ),
        AttritionStep(
            step="in_observation",
            description="",
            entries=n + 20,
            persons=n + 20,
            outcomes=e + 9,
            removed_entries=3,
            removed_persons=3,
        ),
        AttritionStep(
            step="prior_outcome",
            description="",
            entries=n,
            persons=n,
            outcomes=e,
            removed_entries=20,
            removed_persons=20,
        ),
    ]
    return PredictionData._create(
        problem=data.problem,
        covariates=data.covariates,
        population=data.population,
        attrition=Attrition._create(steps),
        covariate_data=data.covariate_data,
        source=data.source,
        provenance=data.provenance,
    )


def validated(
    model: pg.Model,
    data: PredictionData,
    *,
    recalibrate: str | None = None,
    name: str | None = "site b",
) -> pg.ValidationResult:
    """What validate returns, with 50 bootstrap samples instead of 1,000 (slow in tests)."""
    import warnings

    from prognos._validation import _coverage, _hash

    predictions = pg.predict(model, data, label="validation")
    result = pg.ValidationResult._create(
        model=model,
        problem=data.problem,
        evaluation=evaluate(predictions, bootstrap_samples=50),
        coverage=_coverage(model, data),
        diagnostics=pg.diagnose(data),
        attrition=data.attrition,
        source=data.source,
        same_source_as_development=False,
        predictions=predictions,
        data=data,
        recalibration=None,
        name=name,
        provenance=capture_provenance(
            spec_hash=_hash("validate", model.provenance.spec_hash, spec_hash(data.problem)),
            source=data.source,
            seed=0,
        ),
    )
    if recalibrate is None:
        return result
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        recalibration = pg.recalibrate(result, method=recalibrate, folds=3)  # type: ignore[arg-type]
    return result._with_recalibration(recalibration)


def coverage_counts(result: pg.ValidationResult) -> dict[int, int]:
    """The true number of entries with each covariate, from the validation's data."""
    assert result._data is not None
    summary = result._data.covariate_summary()
    return dict(
        zip(
            summary.column("covariate_id").to_pylist(),
            summary.column("count").to_pylist(),
            strict=True,
        )
    )


def validation_subgroups(result: pg.ValidationResult) -> dict[tuple[str, str], tuple[int, int]]:
    """The true subgroup sizes, under both labels of a validation export."""
    sizes = _sizes_of(result.evaluation)
    return {
        (label, subgroup): size
        for (_, subgroup), size in sizes.items()
        for label in ("validation", "recalibrated")
    }


def _check_coverage(
    rows: Rows, model_directory: Path, n: int, counts: Mapping[int, int], minimum: int
) -> None:
    """A shown validation mean stands for allowed counts; development means are the model's."""
    saved = pq.read_table(model_directory / "covariate_summary.parquet").to_pylist()
    development = {r["covariate_id"]: r["mean"] for r in saved}
    levels: dict[str, list[int]] = {}
    for row in rows:
        covariate_id = int(row["covariate_id"])
        mean = development.get(covariate_id)
        shown_dev = None if mean is None or not math.isfinite(mean) else mean
        assert (row["development_mean"] == "") == (shown_dev is None), row
        if shown_dev is not None:
            assert float(row["development_mean"]) == shown_dev
        else:
            assert row["status"] != "shifted", row
        count = counts.get(covariate_id, 0)
        if row["validation_mean"] == "":
            # Blanked with its status, or a covariate the preprocessing derives.
            assert row["status"] in ("", "present"), row
            continue
        assert row["status"] in ("absent", "present", "shifted"), row
        assert _ok(count, minimum) and _ok(n - count, minimum), (row, count, n)
        # The attack works where the mean is shown: the mean times n is the count.
        assert abs(float(row["validation_mean"]) * n - count) < 1e-6 * n
        if row["analysis"] == "Demographics":
            levels.setdefault(row["name"].split(":")[0].split(" =")[0], []).append(count)
    for shown in levels.values():
        assert _ok(n - sum(shown), minimum), shown


def general_audit(
    directory: Path, result: DevelopmentResult | pg.ValidationResult, minimum: int
) -> None:
    """The general check (``tests/sharing_audit.py``): no count of 1 to ``minimum - 1``
    follows from any linear combination of the counts the export shows, and no two
    cumulative counts of the risk tables differ by one, within or across labels."""
    from tests.sharing_audit import (
        audit_counts,
        check_risk_tables,
        development_truth,
        validation_truth,
    )

    if isinstance(result, DevelopmentResult):
        audit_counts(directory, development_truth(result), minimum, kind="development")
        for label in ("train", "cv", "test"):
            check_risk_tables(directory, minimum, [label])
    else:
        audit_counts(directory, validation_truth(result), minimum, kind="validation")
        check_risk_tables(directory, minimum, ["validation", "recalibrated"])


def audit_validation(
    directory: Path,
    minimum: int,
    *,
    population: tuple[int, int],
    counts: Mapping[int, int] | None,
    subgroup_sizes: Mapping[tuple[str, str], tuple[int, int]] | None = None,
) -> dict[str, Rows]:
    """Enumerate every file and column of a validation export; check that no small count leaks.

    ``counts`` is the true number of entries with each covariate (``None`` skips the
    check of the coverage, for an export of a collected validation).
    """
    tables = list(_VALIDATION_TABLES)
    written = {p.name for p in directory.glob("*.csv")}
    assert written == {f"{t}.csv" for t in tables} | {"resultsDataModelSpecification.csv"}
    data: dict[str, Rows] = {}
    for table in tables:
        with (directory / f"{table}.csv").open(newline="", encoding="utf-8") as handle:
            header = next(csv.reader(handle))
        assert header == [c.name for c in _columns(table, with_ids=True)], table
        data[table] = _read(directory / f"{table}.csv")
    listed = [
        (r["table_name"], r["column_name"])
        for r in _read(directory / "resultsDataModelSpecification.csv")
    ]
    assert listed == [(t, c.name) for t in tables for c in _columns(t, with_ids=True)]
    recalibrated = any(r["intercept"] != "" for r in data["recalibration"])
    others = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    others -= written
    expected = {"manifest.json", "problem.json", "provenance.json"}
    if recalibrated:
        expected.add("recalibration.json")
    folders = ("model/", "recalibrated_model/") if recalibrated else ("model/",)
    assert {p for p in others if not p.startswith(folders)} == expected
    assert {p.split("/")[0] + "/" for p in others if "/" in p} == set(folders)
    _no_patient_level(directory)
    (validation,) = data["validation"]
    assert validation["recalibration"] in ("", "withheld", "intercept", "slope")
    assert (validation["recalibration"] in ("intercept", "slope")) == recalibrated
    labels = [r["label"] for r in data["evaluation"]]
    assert labels == (["validation", "recalibrated"] if recalibrated else ["validation"])
    if minimum <= 1:
        return data
    for table in tables:
        for column in _TABLES[table]:
            if column.role == "count":
                for row in data[table]:
                    assert _ok(_int(row[column.name]), minimum), (table, column.name, row)
    _check_evaluation_tables(data, minimum, subgroup_sizes)
    _check_rates(data, development=False)
    _check_dependents_beside_counts(data, ["calibration", "threshold", "subgroup"])
    _check_attrition(data["attrition"], minimum)
    n_pop, e_pop = population
    for row in data["evaluation"]:
        # Every evaluation is of the whole population.
        if row["n_outcomes"] != "":
            assert (int(row["n"]), int(row["n_outcomes"])) == population
    # Outcome counts are all or nothing, and the recalibration comes with them.
    hidden = any(r["n_outcomes"] == "" for r in data["evaluation"])
    if hidden or not (_ok(e_pop, minimum) and _ok(n_pop - e_pop, minimum)):
        assert all(r["outcomes"] == "" for r in data["attrition"])
        assert not recalibrated
        assert all(r["n_outcomes"] == "" for r in data["evaluation"])
        assert all(r["value"] == "" for r in data["metric"])
        assert validation["recalibration"] in ("", "withheld")
        for row in data["diagnostic"]:
            if row["check_id"] in _OUTCOME_CHECKS:
                assert row["message"] == "" and row["value"] == "", row
    if minimum > 5:
        assert all(r["message"] == "" and r["value"] == "" for r in data["diagnostic"])
    if counts is not None:
        _check_coverage(data["coverage"], directory / "model", n_pop, counts, minimum)
    return data


def check_validation_readable(directory: Path, minimum: int) -> None:
    """The files parse; the JSON is as documented; the models load."""
    for path in directory.glob("*.csv"):
        table = pa_csv.read_csv(path)
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        assert table.num_rows == len(rows) - 1
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["schema"] == "prognos.results/1.0"
    assert manifest["kind"] == "validation"
    assert manifest["min_cell_count"] == minimum
    assert manifest["tables"] == list(_VALIDATION_TABLES)
    files = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    assert {f["path"] for f in manifest["files"]} == files - {"manifest.json"}
    for entry in manifest["files"]:
        assert SCHEMA.fullmatch(entry["schema"]), entry
        digest = hashlib.sha256((directory / entry["path"]).read_bytes()).hexdigest()
        assert entry["sha256"] == digest
        if entry["path"].startswith("recalibrated_model/"):
            assert entry["schema"] == "prognos.model/1.1"
        elif entry["path"].startswith("model/"):
            assert entry["schema"] == "prognos.model/1.0"
    problem = pg.Problem.from_json((directory / "problem.json").read_text())
    (validation,) = _read(directory / "validation.csv")
    assert pg.Problem.from_json(validation["problem"]) == problem
    provenance = json.loads((directory / "provenance.json").read_text())
    assert provenance.pop("schema") == "prognos.provenance/1.0"
    assert provenance_from_dict(provenance).spec_hash == manifest["analysis_id"]
    pg.Model.load(directory / "model")
    if (directory / "recalibrated_model").is_dir():
        recalibration = json.loads((directory / "recalibration.json").read_text())
        assert recalibration["schema"] == "prognos.recalibration/1.0"
        loaded = pg.Model.load(directory / "recalibrated_model")
        assert loaded._adjustment is not None
        assert loaded._adjustment.intercept == recalibration["parameters"]["intercept"]


@pytest.fixture(scope="module")
def validated_model() -> pg.Model:
    pytest.importorskip("cyclops")
    return _hand_built(test_outcomes=20).model


def recalibration_parameters(row: Mapping[str, str]) -> dict[str, float]:
    return {k: float(row[k]) for k in ("intercept", "slope") if row[k] != ""}


@cyclops
@pytest.mark.parametrize("minimum", [0, 5, 10])
def test_a_validation_export_with_a_recalibration_leaks_no_small_count(
    validated_model: pg.Model, tmp_path: Path, minimum: int
) -> None:
    result = validated(validated_model, validation_data(300, 60), recalibrate="slope")
    export_validation(result, tmp_path / "out", min_cell_count=minimum)
    data = audit_validation(
        tmp_path / "out",
        minimum,
        population=(300, 60),
        counts=coverage_counts(result),
        subgroup_sizes=validation_subgroups(result),
    )
    general_audit(tmp_path / "out", result, minimum)
    check_validation_readable(tmp_path / "out", minimum)
    (row,) = data["recalibration"]
    assert row["method"] == "slope"
    assert result.recalibration is not None
    assert recalibration_parameters(row) == dict(result.recalibration.parameters)


@cyclops
@pytest.mark.parametrize("minimum", [5, 10])
def test_a_validation_export_with_few_outcomes_withholds_them_everywhere(
    validated_model: pg.Model, tmp_path: Path, minimum: int
) -> None:
    result = validated(validated_model, validation_data(300, 4), recalibrate="intercept")
    export_validation(result, tmp_path / "out", min_cell_count=minimum)
    data = audit_validation(
        tmp_path / "out", minimum, population=(300, 4), counts=coverage_counts(result)
    )
    check_validation_readable(tmp_path / "out", minimum)
    assert [r["n_outcomes"] for r in data["evaluation"]] == [""]
    assert data["validation"][0]["recalibration"] == "withheld"
    # The method stays, without parameters (milestone 4 review, sharing finding 8).
    assert [(r["intercept"], r["slope"]) for r in data["recalibration"]] == [("", "")]
    assert not (tmp_path / "out" / "recalibrated_model").exists()
    assert [r["entries"] for r in data["attrition"]][-1] == "300"
