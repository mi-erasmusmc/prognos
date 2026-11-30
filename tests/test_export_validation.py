"""The sharing rules of a validation export, each with a case that would leak without it.

The validated model is the hand-built development of ``test_export.py`` (fitted with
Cyclops), validated on simulated data with its covariates (``validation_data``): three
people of unknown sex, a covariate held by three entries and one held by all entries
but two. ``audit_validation`` in ``test_export.py`` reads each export as a stranger
would; the tests here check one rule each, against counts computed from the data.
"""

from __future__ import annotations

import csv
import dataclasses
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import prognos as pg
from prognos._errors import DataError, SpecError
from prognos._export import export_validation, shareable_validation
from prognos.covariates import Concepts, Covariates, Demographics
from tests.test_export import (
    PROBLEM,
    _hand_built,
    audit_validation,
    check_validation_readable,
    coverage_counts,
    validated,
    validation_data,
    validation_subgroups,
)

pytestmark = pytest.mark.cyclops

RARE, COMMON = 4, 5
"""Covariate ids in ``validation_data``: held by 3 entries, and by all entries but 2."""


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _expit(x: np.ndarray) -> np.ndarray:  # type: ignore[type-arg]
    return np.asarray(1 / (1 + np.exp(-x)))


def _logit(p: np.ndarray) -> np.ndarray:  # type: ignore[type-arg]
    return np.asarray(np.log(p) - np.log1p(-p))


@pytest.fixture(scope="module")
def model() -> pg.Model:
    pytest.importorskip("cyclops")
    return _hand_built(test_outcomes=20).model


# --- Outcome counts are all or nothing ------------------------------------------------------


def test_few_entries_without_the_outcome_withhold_every_outcome_count(
    model: pg.Model, tmp_path: Path
) -> None:
    # 297 of 300 entries have the outcome: the 3 without could be read from either
    # evaluation, from the attrition, and from the recalibration's intercept.
    result = validated(model, validation_data(300, 297), recalibrate="intercept")
    assert result.recalibration is not None
    for evaluation in (result.evaluation, result.recalibration.evaluation):
        assert evaluation.n - evaluation.n_outcomes == 3
    export_validation(result, tmp_path / "out", min_cell_count=5)
    data = audit_validation(
        tmp_path / "out",
        5,
        population=(300, 297),
        counts=coverage_counts(result),
        subgroup_sizes=validation_subgroups(result),
    )
    diagnostics = {r["check_id"]: r for r in data["diagnostic"]}
    assert diagnostics["sample_size.overall_risk"]["value"] == ""
    # A withheld recalibration keeps its method and nothing else (this asserted no row
    # before the milestone 4 review, sharing finding 8).
    assert [(r["intercept"], r["slope"]) for r in data["recalibration"]] == [("", "")]
    assert not (tmp_path / "out" / "recalibrated_model").exists()
    assert all(r["outcomes"] == "" for r in data["attrition"])
    assert [r["n_outcomes"] for r in data["evaluation"]] == [""]
    assert all(r["value"] == "" for r in data["metric"])


def test_the_recalibrated_evaluation_is_withheld_with_the_validation(model: pg.Model) -> None:
    # The recalibrated evaluation describes the same 300 entries, 4 with the outcome.
    result = validated(model, validation_data(300, 4), recalibrate="intercept")
    shared = shareable_validation(result, min_cell_count=5)
    assert set(shared.evaluations) == {"validation"}
    assert shared.n == 300 and shared.n_outcomes is None
    assert shared.evaluations["validation"].n_outcomes is None
    assert shared.recalibration_method == "intercept"
    assert shared.recalibration_parameters is None


# --- The recalibration is shown only with the outcome counts --------------------------------


def test_the_intercept_gives_the_outcome_count_back(model: pg.Model, tmp_path: Path) -> None:
    # Why the recalibration is withheld with the outcome counts: the fitted intercept
    # makes the recalibrated risks add up to the number of outcomes.
    result = validated(model, validation_data(300, 4), recalibrate="intercept")
    assert result.recalibration is not None
    a = result.recalibration.parameters["intercept"]
    risk = result.predictions.to_arrow().column("risk").to_numpy()
    assert round(float(_expit(_logit(risk) + a).sum())) == 4
    # From the calibration table alone (group sizes and mean risks) it is close too.
    groups = result.evaluation.calibration.to_pylist()
    approximate = sum(g["n"] * float(_expit(_logit(np.array(g["mean_risk"])) + a)) for g in groups)
    assert abs(approximate - 4) < 1.5
    export_validation(result, tmp_path / "out", min_cell_count=5)
    assert not (tmp_path / "out" / "recalibration.json").exists()
    assert not (tmp_path / "out" / "recalibrated_model").exists()
    # The method is kept, without parameters, so that what is read back can say there
    # was a recalibration (milestone 4 review, sharing finding 8; this asserted no row).
    (row,) = _rows(tmp_path / "out" / "recalibration.csv")
    assert (row["method"], row["intercept"], row["slope"]) == ("intercept", "", "")
    assert _rows(tmp_path / "out" / "validation.csv")[0]["recalibration"] == "withheld"
    for path in (tmp_path / "out").rglob("*.csv"):
        assert repr(a) not in path.read_text(), path
    assert [r["label"] for r in _rows(tmp_path / "out" / "evaluation.csv")] == ["validation"]


def test_a_shown_recalibration_writes_its_model_and_evaluation(
    model: pg.Model, tmp_path: Path
) -> None:
    result = validated(model, validation_data(300, 60), recalibrate="slope")
    assert result.recalibration is not None
    result.recalibration.export(tmp_path / "out", min_cell_count=5)
    audit_validation(
        tmp_path / "out",
        5,
        population=(300, 60),
        counts=coverage_counts(result),
        subgroup_sizes=validation_subgroups(result),
    )
    check_validation_readable(tmp_path / "out", 5)
    loaded = pg.Model.load(tmp_path / "out" / "recalibrated_model")
    data = validation_data(300, 60)
    # The recalibrated model read from the export predicts what the original does.
    expected = pg.predict(result.recalibration.model, data).to_arrow().column("risk")
    assert pg.predict(loaded, data).to_arrow().column("risk").equals(expected)
    evaluation = _rows(tmp_path / "out" / "evaluation.csv")
    assert [r["label"] for r in evaluation] == ["validation", "recalibrated"]


def test_a_validation_without_a_recalibration_says_so(model: pg.Model, tmp_path: Path) -> None:
    result = validated(model, validation_data(300, 60))
    result.export(tmp_path / "out.zip", min_cell_count=5)
    import zipfile

    with zipfile.ZipFile(tmp_path / "out.zip") as archive:
        archive.extractall(tmp_path / "unzipped")
    data = audit_validation(
        tmp_path / "unzipped",
        5,
        population=(300, 60),
        counts=coverage_counts(result),
        subgroup_sizes=validation_subgroups(result),
    )
    assert data["validation"][0]["recalibration"] == ""
    assert data["validation"][0]["name"] == "site b"
    assert data["validation"][0]["model_id"] == model.provenance.spec_hash


# --- Coverage ---------------------------------------------------------------------------------


def _demographic_model() -> tuple[pg.Model, pa.Table]:
    """A model that uses both sexes and two condition covariates, with their reference."""
    covariates = Covariates(
        [
            Demographics(age="none", sex=True, name="demo"),
            Concepts(domain="condition", name="cond"),
        ]
    )
    model = pg.Model.from_coefficients(
        PROBLEM,
        covariates,
        coefficients={
            ("demo", 8532): 0.3,
            ("demo", 8507): -0.2,
            ("cond", 1): 0.5,
            ("cond", 2): 0.4,
            ("cond", 3): 0.1,
        },
        intercept=-1.5,
    )
    reference = model._input_reference
    by_concept = {r["concept_id"]: r for r in reference.to_pylist()}
    ordered = [by_concept[c] for c in (8532, 8507, 1, 2, 3)]
    columns = [
        "covariate_id",
        "name",
        "analysis",
        "concept_id",
        "window_start",
        "window_end",
        "is_binary",
        "missing_means_zero",
    ]
    table = pa.Table.from_pylist([{c: r[c] for c in columns} for r in ordered])
    return model, table.cast(
        pa.schema(
            [
                pa.field("covariate_id", pa.int64()),
                pa.field("name", pa.string()),
                pa.field("analysis", pa.string()),
                pa.field("concept_id", pa.int64()),
                pa.field("window_start", pa.int32()),
                pa.field("window_end", pa.int32()),
                pa.field("is_binary", pa.bool_()),
                pa.field("missing_means_zero", pa.bool_()),
            ]
        )
    )


def test_a_mean_that_stands_for_a_small_count_is_blanked(tmp_path: Path) -> None:
    model, reference = _demographic_model()
    data = validation_data(300, 60, reference=reference)
    result = validated(model, data)
    ids = reference.column("covariate_id").to_pylist()
    female, male, _, rare, common = ids
    counts = coverage_counts(result)
    local = {r["covariate_id"]: r for r in result.coverage.to_pylist()}
    # Without the rule: 3 entries hold the rare covariate, and all but 2 the common one.
    assert round(local[rare]["validation_mean"] * 300) == counts[rare] == 3
    assert round((1 - local[common]["validation_mean"]) * 300) == 300 - counts[common] == 2
    # The sexes add up to 297 of 300: the 3 of unknown sex.
    assert counts[female] + counts[male] == 297
    shared = {r["covariate_id"]: r for r in shareable_validation(result).coverage.to_pylist()}
    for covariate_id in (rare, common):
        assert shared[covariate_id]["validation_mean"] is None
        assert shared[covariate_id]["status"] is None
    # 300 minus the shown sexes must not be 3: at most one sex is shown. Whether the one
    # shown is safe beside the subgroup sizes is for the cross-table check, which blanks
    # the other sex and the people of unknown sex there too (sharing finding 2; since
    # review finding S5 of the second round the one-blanked-level rule no longer blanks
    # both sexes here). The audit below shows that nothing small follows.
    shown = [i for i in (female, male) if shared[i]["validation_mean"] is not None]
    assert len(shown) <= 1
    export_validation(result, tmp_path / "out")
    audit_validation(
        tmp_path / "out",
        5,
        population=(300, 60),
        counts=counts,
        subgroup_sizes=validation_subgroups(result),
    )


def test_an_absent_covariate_is_shown(model: pg.Model) -> None:
    data = validation_data(300, 60)
    # Nobody here has 'covariate b' (id 4): drop its rows.
    table = data.covariate_data.to_arrow()
    keep = pa.compute.not_equal(table.column("covariate_id"), RARE)
    stripped = pg.PredictionData.from_arrow(
        PROBLEM,
        population=data.population,
        covariates=table.filter(keep),
        covariate_reference=data.covariate_data.reference,
        source=data.source,
    )
    result = validated(model, stripped)
    shared = {r["covariate_id"]: r for r in shareable_validation(result).coverage.to_pylist()}
    assert shared[RARE]["status"] == "absent"
    assert shared[RARE]["validation_mean"] == 0.0


def test_the_development_mean_is_the_saved_models(model: pg.Model, tmp_path: Path) -> None:
    # In development 'covariate a' (id 3) was held by 3 of 400 entries: the saved model
    # blanks its mean, and the coverage says "present", not "shifted", as it does
    # locally without a development mean.
    development = model.development
    summary = development.covariate_summary.to_pylist()
    for row in summary:
        if row["covariate_id"] == 3:
            row.update(count=3, mean=3 / 400, count_outcome=1, count_no_outcome=2)
    changed = model._replace(
        development=dataclasses.replace(
            development,
            covariate_summary=pa.Table.from_pylist(summary, development.covariate_summary.schema),
        )
    )
    result = validated(changed, validation_data(300, 60))
    local = {r["covariate_id"]: r for r in result.coverage.to_pylist()}
    assert local[3]["status"] == "shifted" and math.isclose(local[3]["development_mean"], 0.0075)
    shared = {r["covariate_id"]: r for r in shareable_validation(result).coverage.to_pylist()}
    assert shared[3]["development_mean"] is None
    assert shared[3]["status"] == "present"
    assert shared[3]["validation_mean"] == local[3]["validation_mean"]
    export_validation(result, tmp_path / "out")
    audit_validation(
        tmp_path / "out",
        5,
        population=(300, 60),
        counts=coverage_counts(result),
        subgroup_sizes=validation_subgroups(result),
    )


# --- Writing ----------------------------------------------------------------------------------


def test_a_negative_minimum_is_refused_before_anything_is_written(
    model: pg.Model, tmp_path: Path
) -> None:
    result = validated(model, validation_data(300, 60))
    with pytest.raises(SpecError, match="minimum cell count is negative"):
        export_validation(result, tmp_path / "out", min_cell_count=-1)
    assert not (tmp_path / "out").exists()


def test_an_export_replaces_an_export_and_refuses_other_content(
    model: pg.Model, tmp_path: Path
) -> None:
    result = validated(model, validation_data(300, 60))
    export_validation(result, tmp_path / "out")
    export_validation(result, tmp_path / "out", min_cell_count=10)
    check_validation_readable(tmp_path / "out", 10)
    other = tmp_path / "other"
    other.mkdir()
    (other / "notes.txt").write_text("mine")
    with pytest.raises(DataError, match="not an export"):
        export_validation(result, other)
    assert (other / "notes.txt").read_text() == "mine"


def test_a_minimum_of_zero_writes_the_local_tables(model: pg.Model, tmp_path: Path) -> None:
    result = validated(model, validation_data(300, 4), recalibrate="intercept")
    export_validation(result, tmp_path / "out", min_cell_count=0)
    coverage = _rows(tmp_path / "out" / "coverage.csv")
    local = result.coverage.to_pylist()
    assert [r["validation_mean"] for r in coverage] == [repr(r["validation_mean"]) for r in local]
    evaluation = _rows(tmp_path / "out" / "evaluation.csv")
    assert [(r["n"], r["n_outcomes"]) for r in evaluation] == [("300", "4"), ("300", "4")]


def test_few_non_outcomes_blank_validation_outcomes_diagnostic(
    model: pg.Model, tmp_path: Path, no_bootstrap: None
) -> None:
    result = pg.validate(model, validation_data(100, 97))
    export_validation(result, tmp_path / "out", min_cell_count=5)
    diagnostics = {r["check_id"]: r for r in _rows(tmp_path / "out" / "diagnostic.csv")}
    assert diagnostics["sample_size.validation_outcomes"]["value"] == ""
    assert diagnostics["sample_size.validation_outcomes"]["message"] == ""


def test_survival_recalibration_at_suppressed_horizon_is_withheld_everywhere(
    tmp_path: Path,
) -> None:
    import json

    from tests.sharing_audit import (
        SITE,
        small_cells_survival_development,
        small_cells_survival_validation,
    )

    pytest.importorskip("cyclops")
    dev = small_cells_survival_development(horizons=(60, 365))
    # 3 early events by day 60 (< 5), 40 total outcomes (mostly late), and plenty censored/controls.
    early = small_cells_survival_validation(
        dev.model,
        horizons=(60, 365),
        outcomes=40,
        early_events=3,
        censored_count=40,
        recalibrate="intercept",
        recalibrate_horizon=60,
    )
    assert early.recalibration is not None
    assert "parameters suppressed" in str(early.recalibration)
    export_validation(early, tmp_path / "early", min_cell_count=5)
    assert not (tmp_path / "early" / "recalibrated_model").exists()
    assert not (tmp_path / "early" / "recalibration.json").exists()
    (row,) = _rows(tmp_path / "early" / "recalibration.csv")
    assert (row["method"], row["intercept"], row["slope"], row["reference_horizon"]) == (
        "intercept",
        "",
        "",
        "60",
    )
    assert [r["label"] for r in _rows(tmp_path / "early" / "evaluation.csv")] == ["validation"]

    # An unsuppressed horizon writes both parameters and reference_horizon.
    late = small_cells_survival_validation(
        dev.model,
        horizons=(60, 365),
        outcomes=40,
        early_events=3,
        censored_count=40,
        recalibrate="intercept",
        recalibrate_horizon=365,
    )
    assert SITE is not None
    assert late.recalibration is not None
    assert "parameters suppressed" not in str(late.recalibration)
    export_validation(late, tmp_path / "late", min_cell_count=5)
    (late_row,) = _rows(tmp_path / "late" / "recalibration.csv")
    assert late_row["intercept"] != "" and late_row["reference_horizon"] == "365"
    late_doc = json.loads((tmp_path / "late" / "recalibration.json").read_text())
    assert late_doc["parameters"] is not None
    assert late_doc["reference_horizon"] == 365
