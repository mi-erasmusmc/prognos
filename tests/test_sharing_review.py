"""The sharing findings of the milestone 4 review, each turned into a test.

S1 to S14 are the reviewers' sharing findings in design/reviews/milestone-4-findings-a.json,
in the order of that file. The general auditor (``tests/sharing_audit.py``) runs on every
kind of export at minimums 5 and 10.
"""

from __future__ import annotations

import csv
import json
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import prognos as pg
from prognos._analysis import DevelopmentResult
from prognos._errors import DataError
from prognos._evaluation import evaluate
from prognos._export import (
    export_development,
    export_study,
    export_validation,
    shareable_development,
    shareable_evaluation,
    shareable_validation,
    suppress_across_tables,
)
from prognos._provenance import capture_provenance
from prognos._results import read_study_export
from prognos._validation import assembled
from tests.sharing_audit import (
    audit_counts,
    check_risk_tables,
    check_survival_tables,
    development_truth,
    small_cells_development,
    small_cells_survival_data,
    small_cells_survival_development,
    small_cells_survival_validation,
    small_cells_validation,
    validation_truth,
)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _summary(rows: list[tuple[str, str, int | None]]) -> pa.Table:
    return pa.table(
        {
            "covariate_id": pa.array(range(1, len(rows) + 1), pa.int64()),
            "analysis": [a for a, _, _ in rows],
            "name": [n for _, n, _ in rows],
            "count": pa.array([c for _, _, c in rows], pa.int64()),
            "mean": pa.array([None if c is None else c / 400 for _, _, c in rows], pa.float64()),
        }
    )


def _subgroups(rows: list[tuple[str, int | None, int | None]]) -> pa.Table:
    return pa.table(
        {
            "subgroup": [s for s, _, _ in rows],
            "n": pa.array([n for _, n, _ in rows], pa.int64()),
            "n_outcomes": pa.array([e for _, _, e in rows], pa.int64()),
        }
    )


# --- S1, S2: two tables that count the same people ---------------------------------------


def test_a_band_minus_the_coverage_age_groups_inside_it_is_not_small() -> None:
    # S1: the band 60-69 has 98 entries, the coverage shows 60-64 (95) and has no row
    # for 65-69 (the model does not use it): 98 - 95 = 3 people aged 65-69.
    summary = _summary([("Demographics", "age group: 60-64", 95)])
    subgroups = _subgroups([("age_group=60-69", 98, 23), ("age_group=40-59", 302, 70)])
    shown, sizes = suppress_across_tables(
        summary, subgroups, population=(400, 93), part=(400, 93), min_cell_count=5
    )
    band = dict(
        zip(sizes.column("subgroup").to_pylist(), sizes.column("n").to_pylist(), strict=True)
    )
    group = shown.column("count").to_pylist()[0]
    assert band["age_group=60-69"] is None or group is None
    assert not (
        band["age_group=60-69"] is not None and 0 < band["age_group=60-69"] - (group or 0) < 5
    )


def test_a_coverage_sex_and_the_subgroup_of_unknown_sex_do_not_give_back_the_other() -> None:
    # S2: 3 women, 60 men, 337 of unknown sex. The coverage shows "sex = male"; the
    # subgroups blank both sexes but show sex=unknown: 400 - 60 - 337 = 3 women.
    summary = _summary([("Demographics", "sex = male", 60)])
    subgroups = _subgroups(
        [("sex=female", None, None), ("sex=male", None, None), ("sex=unknown", 337, 88)]
    )
    shown, sizes = suppress_across_tables(
        summary, subgroups, population=(400, 100), part=(400, 100), min_cell_count=5
    )
    male = shown.column("count").to_pylist()[0]
    unknown = sizes.column("n").to_pylist()[2]
    assert male is None or unknown is None


def test_nothing_is_blanked_when_every_group_is_large() -> None:
    summary = _summary(
        [
            ("Demographics", "sex = female", 200),
            ("Demographics", "sex = male", 190),
            ("Demographics", "age group: 60-64", 50),
            ("Demographics", "age group: 65-69", 48),
        ]
    )
    subgroups = _subgroups(
        [
            ("sex=female", 200, 50),
            ("sex=male", 190, 40),
            ("sex=unknown", 10, 0),
            ("age_group=60-69", 98, 18),
            ("age_group=50-59", 302, 72),
        ]
    )
    shown, sizes = suppress_across_tables(
        summary, subgroups, population=(400, 90), part=(400, 90), min_cell_count=10
    )
    assert shown.equals(summary) and sizes.equals(subgroups)


@settings(max_examples=200, deadline=None)
@given(
    groups=st.lists(st.integers(0, 40), min_size=2, max_size=6),
    in_table=st.lists(st.booleans(), min_size=6, max_size=6),
    unknown=st.integers(0, 12),
    test_share=st.integers(0, 100),
    minimum=st.integers(2, 10),
)
def test_suppressing_across_tables_again_changes_nothing(
    groups: list[int], in_table: list[bool], unknown: int, test_share: int, minimum: int
) -> None:
    # Five-year groups 40-44, 45-49, ... in the summary (some without a row), the bands
    # in the test rows' subgroups, the rest in the training rows.
    names = [f"age group: {40 + 5 * k}-{44 + 5 * k}" for k in range(len(groups))]
    summary = _summary(
        [
            ("Demographics", n, c)
            for n, c, keep in zip(names, groups, in_table[: len(groups)], strict=True)
            if keep
        ]
    )
    bands: dict[str, int] = {}
    for k, count in enumerate(groups):
        band = f"age_group={40 + 10 * (k // 2)}-{49 + 10 * (k // 2)}"
        bands[band] = bands.get(band, 0) + count
    test = {band: count * test_share // 100 for band, count in bands.items()}
    rest = {band: (count - test[band], 0) for band, count in bands.items()}
    subgroups = _subgroups([(band, n, 0) for band, n in test.items()])
    total = sum(groups) + unknown
    part = sum(test.values())
    arguments: dict[str, Any] = {
        "population": (total, 0),
        "part": (part, 0),
        "rest": rest,
        "min_cell_count": minimum,
    }
    once = suppress_across_tables(summary, subgroups, **arguments)
    twice = suppress_across_tables(*once, **arguments)
    assert twice[0].equals(once[0]) and twice[1].equals(once[1])


# --- S14: the general auditor on exports with small cells everywhere ----------------------


@pytest.fixture(scope="module")
def development() -> DevelopmentResult:
    pytest.importorskip("cyclops")
    return small_cells_development()


@pytest.fixture(scope="module")
def few_outcomes() -> DevelopmentResult:
    pytest.importorskip("cyclops")
    return small_cells_development(seed=2, outcomes=12)


@pytest.fixture(scope="module")
def small_test_set() -> DevelopmentResult:
    pytest.importorskip("cyclops")
    return small_cells_development(seed=3, n=500, n_test=40)


@pytest.mark.cyclops
@pytest.mark.parametrize("minimum", [5, 10])
@pytest.mark.parametrize("which", ["development", "few_outcomes", "small_test_set"])
def test_no_small_count_follows_from_a_development_export(
    which: str, minimum: int, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    result: DevelopmentResult = request.getfixturevalue(which)
    export_development(result, tmp_path / "out", min_cell_count=minimum)
    audit_counts(tmp_path / "out", development_truth(result), minimum, kind="development")
    check_risk_tables(tmp_path / "out", minimum, ["test"])
    check_risk_tables(tmp_path / "out", minimum, ["train"])


@pytest.mark.cyclops
@pytest.mark.parametrize("minimum", [5, 10])
@pytest.mark.parametrize("recalibrate", [None, "intercept", "slope"])
@pytest.mark.parametrize("outcomes", [None, 4])
def test_no_small_count_follows_from_a_validation_export(
    development: DevelopmentResult,
    recalibrate: str | None,
    outcomes: int | None,
    minimum: int,
    tmp_path: Path,
) -> None:
    result = small_cells_validation(development.model, outcomes=outcomes, recalibrate=recalibrate)
    export_validation(result, tmp_path / "out", min_cell_count=minimum)
    audit_counts(tmp_path / "out", validation_truth(result), minimum, kind="validation")
    # The calibration groups of the two labels count the same entries (S7).
    check_risk_tables(tmp_path / "out", minimum, ["validation", "recalibrated"])


@pytest.mark.cyclops
@pytest.mark.parametrize("minimum", [5, 10])
def test_no_small_count_follows_from_a_study_zip_or_its_collected_export(
    development: DevelopmentResult, minimum: int, tmp_path: Path
) -> None:
    validation = small_cells_validation(development.model, recalibrate="intercept")
    _study(tmp_path / "a.zip", [development], [validation], minimum)
    collected = read_study_export(tmp_path / "a.zip")
    developments = [DevelopmentResult._create(**parts) for parts in collected["developments"]]
    validations = [assembled(parts) for parts in collected["validations"]]
    _study(tmp_path / "b.zip", developments, validations, minimum)
    for name in ("a.zip", "b.zip"):
        folder = tmp_path / name.replace(".zip", "")
        with zipfile.ZipFile(tmp_path / name) as archive:
            archive.extractall(folder)
        (dev,) = (folder / "development").iterdir()
        (val,) = (folder / "validation").iterdir()
        audit_counts(dev, development_truth(development), minimum, kind="development")
        audit_counts(val, validation_truth(validation), minimum, kind="validation")
        check_risk_tables(val, minimum, ["validation", "recalibrated"])


def _study(path: Path, developments: list[Any], validations: list[Any], minimum: int) -> None:
    export_study(
        path,
        name="s",
        identity="abc",
        min_cell_count=minimum,
        developments=developments,
        validations=validations,
        failures=pa.table(
            {
                "analysis": pa.array([], pa.string()),
                "database": pa.array([], pa.string()),
                "kind": pa.array([], pa.string()),
                "stage": pa.array([], pa.string()),
                "error": pa.array([], pa.string()),
                "message": pa.array([], pa.string()),
            }
        ),
    )


# --- S4: a result read back cannot be suppressed at a larger minimum -----------------------


@pytest.fixture(scope="module")
def collected(
    development: DevelopmentResult, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    validation = small_cells_validation(development.model, recalibrate="intercept")
    path = tmp_path_factory.mktemp("s4") / "a.zip"
    _study(path, [development], [validation], 5)
    return read_study_export(path)


def test_a_result_read_back_refuses_a_larger_minimum(collected: dict[str, Any]) -> None:
    (parts,) = collected["developments"]
    assert parts["exported_minimum"] == 5
    result = DevelopmentResult._create(**parts)
    (validation_parts,) = collected["validations"]
    validation = assembled(validation_parts)
    assert validation._exported_minimum == 5
    for show in (
        lambda: shareable_development(result, min_cell_count=10),
        lambda: shareable_validation(validation, min_cell_count=10),
        lambda: shareable_evaluation(result.evaluation["test"], min_cell_count=10),
    ):
        with pytest.raises(DataError, match="export with a minimum cell count of 10"):
            show()
    # At the export's minimum or a smaller one, what the export showed.
    same = shareable_development(result, min_cell_count=5)
    assert same.covariate_summary.equals(result.model.development.covariate_summary)
    assert shareable_validation(validation, min_cell_count=1).coverage.equals(validation.coverage)


def test_a_collected_study_exported_again_keeps_each_items_minimum(
    collected: dict[str, Any], tmp_path: Path
) -> None:
    developments = [DevelopmentResult._create(**p) for p in collected["developments"]]
    validations = [assembled(p) for p in collected["validations"]]
    # StudyResult.export passes the largest minimum of the files collect read.
    _study(tmp_path / "b.zip", developments, validations, 10)
    with zipfile.ZipFile(tmp_path / "b.zip") as archive:
        manifest = json.loads(archive.read("manifest.json"))
    assert manifest["min_cell_count"] == 5
    assert [item["min_cell_count"] for item in manifest["items"]] == [5, 5]


# --- S7, S8: the recalibrated thresholds; a withheld recalibration ------------------------


def test_the_recalibrated_evaluation_shows_no_threshold_table(
    development: DevelopmentResult, tmp_path: Path
) -> None:
    result = small_cells_validation(development.model, recalibrate="slope")
    shared = shareable_validation(result, min_cell_count=5)
    assert shared.evaluations["recalibrated"].thresholds.num_rows == 0
    # The calibration groups too: the auditor subtracted a recalibrated group and those
    # above it from a validation threshold row and found 3 outcomes (S7, checked by
    # test_no_small_count_follows_from_a_validation_export).
    assert shared.evaluations["recalibrated"].calibration.num_rows == 0
    assert shared.evaluations["recalibrated"].metrics.num_rows > 0
    export_validation(result, tmp_path / "out", min_cell_count=5)
    labels = {r["label"] for r in _rows(tmp_path / "out" / "threshold.csv")}
    assert labels == {"validation"}


def test_a_withheld_recalibration_comes_back_and_exports_to_the_same_files(
    development: DevelopmentResult, tmp_path: Path
) -> None:
    result = small_cells_validation(development.model, outcomes=4, recalibrate="intercept")
    _study(tmp_path / "a.zip", [], [result], 5)
    (parts,) = read_study_export(tmp_path / "a.zip")["validations"]
    collected = assembled(parts)
    assert collected.recalibration is None
    assert collected._recalibration_withheld == "intercept"
    assert shareable_validation(collected, min_cell_count=5).recalibration_method == "intercept"
    _study(tmp_path / "b.zip", [], [collected], 5)
    with zipfile.ZipFile(tmp_path / "a.zip") as a, zipfile.ZipFile(tmp_path / "b.zip") as b:
        for name in a.namelist():
            if name.endswith(".csv"):
                assert a.read(name) == b.read(name), name


# --- S9: an existing file at a zip path ------------------------------------------------


def test_a_zip_path_that_is_not_an_export_is_refused(
    development: DevelopmentResult, tmp_path: Path
) -> None:
    notes = tmp_path / "notes.zip"
    notes.write_text("important notes")
    with pytest.raises(DataError, match="not an export"):
        export_development(development, notes, min_cell_count=5)
    assert notes.read_text() == "important notes"
    with pytest.raises(DataError, match="not an export"):
        _study(notes, [development], [], 5)
    export_development(development, tmp_path / "out.zip", min_cell_count=5)
    export_development(development, tmp_path / "out.zip", min_cell_count=10)
    with zipfile.ZipFile(tmp_path / "out.zip") as archive:
        assert json.loads(archive.read("manifest.json"))["min_cell_count"] == 10


# --- S10, S11, S12: damaged or hostile study zips --------------------------------------


@pytest.fixture(scope="module")
def study_zip(development: DevelopmentResult, tmp_path_factory: pytest.TempPathFactory) -> Path:
    validation = small_cells_validation(development.model)
    path = tmp_path_factory.mktemp("zip") / "a.zip"
    _study(path, [development], [validation], 5)
    return path


def _with_manifest(source: Path, target: Path, change: Any) -> None:  # noqa: ANN401
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target, "w") as new:
        for name in old.namelist():
            content = old.read(name)
            if name == "manifest.json":
                manifest = json.loads(content)
                change(manifest)
                content = json.dumps(manifest).encode()
            new.writestr(name, content)


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m.pop("min_cell_count"),
        lambda m: m.update(min_cell_count="five"),
        lambda m: m.pop("name"),
        lambda m: m.update(identity=7),
        lambda m: m.update(items="all"),
        lambda m: m["items"][0].pop("path"),
        lambda m: m["files"][0].pop("sha256"),
    ],
)
def test_a_manifest_with_a_missing_or_wrong_field_is_refused(
    study_zip: Path, tmp_path: Path, change: Callable[[dict[str, Any]], object]
) -> None:
    _with_manifest(study_zip, tmp_path / "b.zip", change)
    with pytest.raises(DataError):
        read_study_export(tmp_path / "b.zip")


def test_an_item_listed_twice_or_left_out_is_refused(study_zip: Path, tmp_path: Path) -> None:
    _with_manifest(study_zip, tmp_path / "twice.zip", lambda m: m["items"].append(m["items"][0]))
    with pytest.raises(DataError, match="twice"):
        read_study_export(tmp_path / "twice.zip")
    _with_manifest(study_zip, tmp_path / "out.zip", lambda m: m["items"].pop())
    with pytest.raises(DataError, match="does not list"):
        read_study_export(tmp_path / "out.zip")


def test_a_zip_too_large_or_with_too_many_files_is_refused_before_unpacking(
    study_zip: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import prognos._results as results

    # The limits are 100,000 files and 4 GiB; smaller ones here keep the test fast.
    assert (results._MAX_MEMBERS, results._MAX_UNPACKED) == (100_000, 4 << 30)
    bomb = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("big.bin", b"\0" * (1 << 22))
    monkeypatch.setattr(results, "_MAX_UNPACKED", 1 << 20)
    with pytest.raises(DataError, match="larger than a study export may be"):
        read_study_export(bomb)
    monkeypatch.setattr(results, "_MAX_UNPACKED", 4 << 30)
    monkeypatch.setattr(results, "_MAX_MEMBERS", 5)
    with pytest.raises(DataError, match="at most 5 files"):
        read_study_export(study_zip)


# --- Survival exports under the general auditor and cross-horizon checks ------------------


@pytest.fixture(scope="module")
def survival_development() -> DevelopmentResult:
    pytest.importorskip("cyclops")
    return small_cells_survival_development()


@pytest.mark.cyclops
@pytest.mark.parametrize("minimum", [5, 10])
def test_no_small_count_follows_from_a_survival_development_export(
    survival_development: DevelopmentResult, minimum: int, tmp_path: Path
) -> None:
    export_development(survival_development, tmp_path / "out", min_cell_count=minimum)
    audit_counts(
        tmp_path / "out", development_truth(survival_development), minimum, kind="development"
    )
    check_survival_tables(
        tmp_path / "out",
        minimum,
        ["train", "cv", "test"],
        evaluations=survival_development.evaluation,
    )


@pytest.mark.cyclops
@pytest.mark.parametrize("minimum", [5, 10])
@pytest.mark.parametrize("recalibrate", [None, "intercept"])
@pytest.mark.parametrize("early_events", [None, 3])
def test_no_small_count_follows_from_a_survival_validation_export(
    survival_development: DevelopmentResult,
    recalibrate: str | None,
    early_events: int | None,
    minimum: int,
    tmp_path: Path,
) -> None:
    result = small_cells_survival_validation(
        survival_development.model,
        outcomes=40,
        early_events=early_events,
        censored_count=40,
        recalibrate=recalibrate,
        recalibrate_horizon=90 if early_events is not None else None,
    )
    export_validation(result, tmp_path / "out", min_cell_count=minimum)
    audit_counts(tmp_path / "out", validation_truth(result), minimum, kind="validation")
    evaluations = {"validation": result.evaluation}
    if result.recalibration is not None:
        evaluations["recalibrated"] = result.recalibration.evaluation
    check_survival_tables(
        tmp_path / "out",
        minimum,
        ["validation", "recalibrated"],
        evaluations=evaluations,
    )


@pytest.mark.cyclops
def test_round2_survival_model_json_suppression_and_resave(tmp_path: Path) -> None:
    import dataclasses

    from tests.sharing_audit import small_cells_survival_validation

    pytest.importorskip("cyclops")
    dev = small_cells_survival_development(
        horizons=(45, 365), outcomes=80, early_events=12, censored_count=40
    )
    # Test set has 22 total outcomes (allowed at TAR), but day 45 has 2 events.
    export_dir = tmp_path / "export"
    export_development(dev, export_dir, min_cell_count=5)
    dev_json = json.loads((export_dir / "model" / "development.json").read_text())
    perf_45 = [r for r in dev_json["performance"] if r.get("horizon") == 45]
    assert perf_45 and all(r["value"] is None and r["reason"] == "suppressed" for r in perf_45)
    perf_365 = [r for r in dev_json["performance"] if r.get("horizon") == 365]
    assert any(r["value"] is not None for r in perf_365)

    standalone_dir = tmp_path / "standalone_model"
    dev.model.save(standalone_dir, min_cell_count=5)
    standalone_json = json.loads((standalone_dir / "development.json").read_text())
    assert all(r["value"] is None for r in standalone_json["performance"] if r.get("horizon") == 45)
    assert any(
        r["value"] is not None for r in standalone_json["performance"] if r.get("horizon") == 365
    )

    loaded_model = pg.Model.load(standalone_dir)
    val = small_cells_survival_validation(loaded_model, horizons=(45, 365))
    val.report(tmp_path / "val_report.html", min_cell_count=5)
    report_text = (tmp_path / "val_report.html").read_text()
    # Validation report reads loaded model's already-suppressed test performance at minimum 5.
    assert "At development, test set" in report_text
    # Re-saving at <= 5 preserves allowed performance; larger minimum fails closed.
    loaded_model.save(tmp_path / "resaved_5", min_cell_count=5)
    assert json.loads((tmp_path / "resaved_5" / "development.json").read_text())["performance"]
    loaded_model.save(tmp_path / "resaved_10", min_cell_count=10)
    assert (
        json.loads((tmp_path / "resaved_10" / "development.json").read_text())["performance"]
        is None
    )
    # Development whose last horizon has disallowed uncensored controls (u_365 = 2).
    dev_last_sup = dev.model._replace(
        development=dataclasses.replace(
            dev.model.development,
            _test_horizon_counts={45: (200, 10, 10), 365: (200, 20, 178)},
            test_n=200,
            test_n_outcomes=20,
        )
    )
    dev_last_sup.save(tmp_path / "last_sup", min_cell_count=5)
    last_sup_perf = json.loads((tmp_path / "last_sup" / "development.json").read_text())[
        "performance"
    ]
    assert all(r["value"] is None for r in last_sup_perf if r.get("horizon") in (None, 365))
    assert any(r["value"] is not None for r in last_sup_perf if r.get("horizon") == 45)


def test_round2_four_atoms_and_printed_and_calibration_and_thresholds_and_subgroups() -> None:
    import pyarrow as pa

    from prognos._evaluation import Evaluation, MetricValue
    from prognos._export.views import (
        _allowed_subgroup_horizons,
        _blank_calibration,
        _shareable_thresholds,
        _suppressed_horizons,
        _Withheld,
    )

    # Finding #3: 4th atom (n - e_total) - c_h = (100 - 30) - 68 = 2.
    metrics = [
        MetricValue(metric="c_index", value=0.7, lower=None, upper=None, horizon=None),
        MetricValue(metric="auc_at_horizon", value=0.75, lower=None, upper=None, horizon=180),
        MetricValue(metric="auc_at_horizon", value=0.76, lower=None, upper=None, horizon=365),
    ]
    cal = pa.table(
        {
            "horizon": pa.array([180, 180, 365, 365], pa.int64()),
            "risk_group": pa.array([1, 2, 1, 2], pa.int64()),
            "min_risk": pa.array([0.05, 0.25, 0.1, 0.3], pa.float64()),
            "max_risk": pa.array([0.2, 0.5, 0.25, 0.6], pa.float64()),
            "n": pa.array([50, 50, 50, 50], pa.int64()),
            "n_outcomes": pa.array([5, 5, 15, 15], pa.int64()),
            "n_censored": pa.array([34, 34, 15, 15], pa.int64()),  # c_180=68, a4 = 70-68 = 2
            "mean_risk": pa.array([0.1, 0.35, 0.2, 0.4], pa.float64()),
            "observed_risk": pa.array([0.1, 0.35, 0.3, 0.3], pa.float64()),
            "lower": pa.array([0.05, 0.2, 0.2, 0.2], pa.float64()),
            "upper": pa.array([0.2, 0.5, 0.4, 0.4], pa.float64()),
        }
    )
    empty_curve = pa.table(
        {
            "horizon": pa.array([], pa.int64()),
            "risk": pa.array([], pa.float64()),
            "observed_risk": pa.array([], pa.float64()),
            "lower": pa.array([], pa.float64()),
            "upper": pa.array([], pa.float64()),
            "n": pa.array([], pa.int64()),
        }
    )
    empty_thr = pa.table(
        {
            "horizon": pa.array([], pa.int64()),
            "threshold": pa.array([], pa.float64()),
            "true_positives": pa.array([], pa.int64()),
            "false_positives": pa.array([], pa.int64()),
            "true_negatives": pa.array([], pa.int64()),
            "false_negatives": pa.array([], pa.int64()),
            "sensitivity": pa.array([], pa.float64()),
            "specificity": pa.array([], pa.float64()),
            "positive_predictive_value": pa.array([], pa.float64()),
            "negative_predictive_value": pa.array([], pa.float64()),
            "net_benefit": pa.array([], pa.float64()),
        }
    )
    sub = pa.table(
        {
            "subgroup": ["sex=female", "sex=male"],
            "n": pa.array([60, 40], pa.int64()),
            "n_outcomes": pa.array([15, 15], pa.int64()),
        }
    )
    ev = Evaluation._create(
        outcome_type="survival",
        label="test",
        n=100,
        n_outcomes=30,
        values=metrics,
        calibration=cal,
        calibration_curve=empty_curve,
        thresholds=empty_thr,
        confidence_level=0.95,
        subgroups=sub,
        subgroup_horizon_counts={
            ("sex=female", 365): (60, 15, 10),
            ("sex=male", 365): (40, 15, 10),
            ("sex=female", 180): (60, 8, 37),  # (60 - 15) - 37 = 8
            ("sex=male", 180): (40, 7, 15),
        },
    )
    assert 180 in _suppressed_horizons(ev, 5)
    # If 180 is last horizon and fails 4-atom check -> Evaluation._withheld() hides metrics.
    ev_last = Evaluation._create(
        outcome_type="survival",
        label="test",
        n=100,
        n_outcomes=30,
        values=[m for m in metrics if m.horizon in (None, 180)],
        calibration=cal.filter(pa.compute.equal(cal["horizon"], 180)),
        calibration_curve=empty_curve,
        thresholds=empty_thr,
        confidence_level=0.95,
    )
    assert ev_last._withheld()[1] is True
    assert "suppressed" in str(ev_last)

    # Finding #11: _allowed_subgroup_horizons checks 4th atom and cross-horizon complements.
    # female & male shown at 90 and 365; Pop unknown sex gains 3 events between 90 and 365.
    cal_big = pa.table(
        {
            "horizon": pa.array([90, 365], pa.int64()),
            "risk_group": pa.array([1, 1], pa.int64()),
            "min_risk": pa.array([0.05, 0.1], pa.float64()),
            "max_risk": pa.array([0.5, 0.6], pa.float64()),
            "n": pa.array([120, 120], pa.int64()),
            "n_outcomes": pa.array([20, 33], pa.int64()),  # e_total=38 (5 events after 365)
            "n_censored": pa.array([10, 20], pa.int64()),
            "mean_risk": pa.array([0.2, 0.3], pa.float64()),
            "observed_risk": pa.array([0.2, 0.3], pa.float64()),
            "lower": pa.array([0.1, 0.2], pa.float64()),
            "upper": pa.array([0.3, 0.4], pa.float64()),
        }
    )
    ev_comp = Evaluation._create(
        outcome_type="survival",
        label="test",
        n=120,
        n_outcomes=38,
        values=[
            MetricValue(metric="auc_at_horizon", value=0.7, lower=None, upper=None, horizon=90),
            MetricValue(metric="auc_at_horizon", value=0.7, lower=None, upper=None, horizon=365),
        ],
        calibration=cal_big,
        calibration_curve=empty_curve,
        thresholds=empty_thr,
        confidence_level=0.95,
        subgroups=pa.table(
            {
                "subgroup": ["sex=female"],
                "n": pa.array([60], pa.int64()),
                "n_outcomes": pa.array([20], pa.int64()),
            }
        ),
        subgroup_horizon_counts={
            ("sex=female", 90): (60, 10, 5),
            ("sex=female", 365): (60, 20, 10),
        },
    )
    allowed_sh = _allowed_subgroup_horizons(ev_comp, ev_comp.subgroups, frozenset(), 5)
    # Within 90 & 365 complement (Pop \ female) is allowed (10, 8, 5, 37) and (13, 5, 10, 32),
    # so only the cross-horizon complement diff (13 - 10 = 3) forces (sex=female, 90) out.
    assert ("sex=female", 90) not in allowed_sh and ("sex=female", 365) in allowed_sh

    # Finding #4: _blank_calibration reverse direction (h2 hides {1,2}, h1 shows) + None rows.
    cal_rev = pa.table(
        {
            "horizon": pa.array([90, 90, 90, 365, 365, 365], pa.int64()),
            "risk_group": pa.array([1, 2, 3, 1, 2, 3], pa.int64()),
            "min_risk": pa.array([0.05, 0.15, 0.35, 0.1, 0.2, 0.4], pa.float64()),
            "max_risk": pa.array([0.1, 0.25, 0.6, 0.15, 0.3, 0.7], pa.float64()),
            # At 365: group 1 has e=3 (small -> hides {1,2}, together n=60, e=13, c=15, u=32).
            # At 90: group 1 has n=30, e=11?? Wait make 90 groups all >= 5 individually,
            # but sum({1,2}) differs from 365's sum({1,2}) by e_diff = 3!
            "n": pa.array([30, 30, 60, 30, 30, 60], pa.int64()),
            "n_outcomes": pa.array(
                [5, 5, 10, 2, 11, 25], pa.int64()
            ),  # {1,2}: 10 at 90, 13 at 365 -> diff 3!
            "n_censored": pa.array([5, 5, 10, 10, 10, 15], pa.int64()),
            "mean_risk": pa.array([0.1, 0.2, 0.4, 0.1, 0.3, 0.5], pa.float64()),
            "observed_risk": pa.array([0.1, 0.2, 0.4, 0.1, 0.3, 0.5], pa.float64()),
            "lower": pa.array([0.05, 0.1, 0.2, 0.05, 0.1, 0.3], pa.float64()),
            "upper": pa.array([0.2, 0.3, 0.6, 0.2, 0.5, 0.7], pa.float64()),
        }
    )
    blanked_rev = _blank_calibration(cal_rev, 5)
    rows_90 = [r for r in blanked_rev.to_pylist() if r["horizon"] == 90]
    assert any(r["n"] is None for r in rows_90 if r["risk_group"] in (1, 2))
    # None rows don't crash _blank_calibration:
    blanked_none = _blank_calibration(blanked_rev, 5)
    assert blanked_none.num_rows == cal_rev.num_rows

    # Finding #9 & #10: zero-censoring suffix/prefix cutoffs with blanked group + cross-t diffs.
    cal_zc = pa.table(
        {
            "horizon": pa.array([90, 90, 90, 365, 365, 365], pa.int64()),
            "risk_group": pa.array([1, 2, 3, 1, 2, 3], pa.int64()),
            "min_risk": pa.array([0.05, 0.2, 0.4, 0.1, 0.3, 0.5], pa.float64()),
            "max_risk": pa.array([0.15, 0.35, 0.8, 0.2, 0.4, 0.9], pa.float64()),
            "n": pa.array([40, None, 40, 40, 40, 40], pa.int64()),  # group 2 blanked at 90
            "n_outcomes": pa.array([10, None, 25, 10, 20, 30], pa.int64()),
            "n_censored": pa.array([0, None, 0, 0, 0, 0], pa.int64()),
            "mean_risk": pa.array([0.1, None, 0.6, 0.2, 0.4, 0.7], pa.float64()),
            "observed_risk": pa.array([0.25, None, 0.625, 0.25, 0.5, 0.75], pa.float64()),
            "lower": pa.array([0.1, None, 0.4, 0.1, 0.3, 0.5], pa.float64()),
            "upper": pa.array([0.4, None, 0.8, 0.4, 0.7, 0.9], pa.float64()),
        }
    )
    thr_zc = pa.table(
        {
            "horizon": pa.array([90, 365], pa.int64()),
            # At 90, t=0.4 flags (tp=28, fp=22) -> vs group 3 (events=25): de=3.
            # At 365 t=0.35 flags (tp=30, fp=22) -> vs 90: (tp2+fp2)-(tp1+fp1) = 2.
            "threshold": pa.array([0.39, 0.35], pa.float64()),
            "true_positives": pa.array([28, 30], pa.int64()),
            "false_positives": pa.array([22, 22], pa.int64()),
            "true_negatives": pa.array([48, 38], pa.int64()),
            "false_negatives": pa.array([22, 30], pa.int64()),
            "sensitivity": pa.array([0.56, 0.5], pa.float64()),
            "specificity": pa.array([0.68, 0.63], pa.float64()),
            "positive_predictive_value": pa.array([0.56, 0.58], pa.float64()),
            "negative_predictive_value": pa.array([0.68, 0.56], pa.float64()),
            "net_benefit": pa.array([0.1, 0.1], pa.float64()),
        }
    )
    # Test Finding #9 suffix cutoff (tp=28, fp=22 vs group 3 e=25, o=15 -> de=3 -> blanked!).
    thr_only90 = thr_zc.filter(pa.compute.equal(thr_zc["horizon"], 90))
    got_90 = _shareable_thresholds(
        thr_only90, cal_zc, _Withheld(), 5, horizon_totals={90: (120, 50, 0), 365: (120, 60, 0)}
    )
    assert got_90.to_pylist()[0]["true_positives"] is None
    # Test Finding #10 cross-horizon t1 != t2 with tp+fp diff = 2 -> t1 blanked!
    thr_cross = pa.table(
        {
            "horizon": pa.array([90, 365], pa.int64()),
            "threshold": pa.array([0.2, 0.35], pa.float64()),
            "true_positives": pa.array([34, 35], pa.int64()),
            "false_positives": pa.array([20, 20], pa.int64()),  # sum 54 vs 55 -> diff 1
            "true_negatives": pa.array([50, 40], pa.int64()),
            "false_negatives": pa.array([16, 25], pa.int64()),
            "sensitivity": pa.array([0.68, 0.583], pa.float64()),
            "specificity": pa.array([0.714, 0.667], pa.float64()),
            "positive_predictive_value": pa.array([0.63, 0.636], pa.float64()),
            "negative_predictive_value": pa.array([0.758, 0.615], pa.float64()),
            "net_benefit": pa.array([0.1, 0.1], pa.float64()),
        }
    )
    got_cross = _shareable_thresholds(
        thr_cross, cal_zc, _Withheld(), 5, horizon_totals={90: (120, 50, 0), 365: (120, 60, 0)}
    ).to_pylist()
    assert got_cross[0]["true_positives"] is None and got_cross[1]["true_positives"] == 35


@pytest.mark.cyclops
@pytest.mark.slow
def test_round2_double_recalibration_and_collect_and_printed_summaries(tmp_path: Path) -> None:
    from prognos._validation import _validation_diagnostics
    from tests.sharing_audit import small_cells_survival_validation

    pytest.importorskip("cyclops")
    dev = small_cells_survival_development(
        horizons=(90, 365), outcomes=80, early_events=2, censored_count=40
    )
    # 1. Printed DevelopmentResult and StudyResult hide metrics when last horizon is suppressed.
    data_last = small_cells_survival_data(
        220, seed=42, outcomes=40, early_events=38, censored_count=20
    )
    # Validate horizon=[90] where e_total=40, e_90=38 -> a2=2 suppresses last horizon metrics.
    preds_90 = pg.predict(dev.model, data_last, label="test", horizons=[90])
    # Test printed DevelopmentResult, ValidationResult, and StudyResult suppression on last horizon.
    ev_90 = evaluate(preds_90, bootstrap_samples=10)
    from prognos._validation import ValidationResult, _coverage, _hash

    dev_last_res = DevelopmentResult._create(
        analysis=dev.analysis,
        model=dev.model,
        evaluation={"test": ev_90},
        diagnostics=dev.diagnostics,
        data=dev.data,
        partition=dev._partition,
        predictions={"test": preds_90},
        provenance=dev.provenance,
    )
    assert "suppressed" in str(dev_last_res)
    val_last_sup = ValidationResult._create(
        model=dev.model,
        problem=data_last.problem,
        evaluation=ev_90,
        coverage=_coverage(dev.model, data_last),
        diagnostics=_validation_diagnostics(data_last, 40, outcome_type="survival"),
        attrition=data_last.attrition,
        source=data_last.source,
        same_source_as_development=False,
        predictions=preds_90,
        data=data_last,
        recalibration=None,
        name="last_sup",
        provenance=capture_provenance(
            spec_hash=_hash("v", "last"), source=data_last.source, seed=0
        ),
    )
    assert "suppressed" in str(val_last_sup)
    study_res = pg.StudyResult._create(
        name="s", developments=[], validations=[val_last_sup], failures=[]
    )
    assert "suppressed" in str(study_res)

    # 2. Double-recalibrated survival model: slope at day 90, then intercept at day 365.
    val1 = small_cells_survival_validation(
        dev.model, horizons=(90, 365), outcomes=80, recalibrate="slope", recalibrate_horizon=90
    )
    assert val1.recalibration is not None
    assert val1.recalibration.reference_horizon == 90
    recal_model_1 = val1.recalibration.model
    val2_base = small_cells_survival_validation(
        recal_model_1, horizons=(180, 365), outcomes=40, early_events=2, censored_count=40
    )
    recal2 = pg.recalibrate(val2_base, method="intercept", horizon=365, folds=3)
    assert recal2.reference_horizon == 365
    # Before Round-2 fix, recal2.report() crashed with SpecError ("no results by day 90")!
    recal2.report(tmp_path / "double_recal.html", min_cell_count=5)
    assert (tmp_path / "double_recal.html").is_file()

    # 3. Withheld recalibration: printed output hides metrics; collect keeps reference_horizon.
    val_w = small_cells_survival_validation(
        dev.model,
        horizons=(60, 365),
        outcomes=40,
        early_events=3,
        censored_count=40,
        recalibrate="intercept",
        recalibrate_horizon=60,
    )
    assert val_w.recalibration is not None
    assert val_w.recalibration.reference_horizon == 60
    assert "Cross-fitted performance: suppressed" in str(val_w.recalibration)
    assert "Cross-fitted performance: suppressed" in str(val_w)
    zip_w = tmp_path / "withheld_study.zip"
    _study(zip_w, [], [val_w], 5)
    collected = pg.collect([zip_w]).validations[0]
    assert collected._recalibration_withheld == "intercept"
    assert collected._recalibration_withheld_horizon == 60
    assert "day 60" in str(collected)
    reexport_dir = tmp_path / "reexport"
    export_validation(collected, reexport_dir, min_cell_count=5)
    with (reexport_dir / "recalibration.csv").open(newline="") as handle:
        re_rows = list(csv.DictReader(handle))
    assert re_rows[0]["reference_horizon"] == "60"

    # 4. Pre-M5 recalibration.csv without reference_horizon column still reads cleanly.
    from prognos._results import _csv_rows

    old_csv = tmp_path / "old_recalibration.csv"
    old_csv.write_text("method,intercept,slope\nintercept,0.2,1.0\n", encoding="utf-8")
    parsed_old = _csv_rows(old_csv, "recalibration")
    assert parsed_old == [
        {"method": "intercept", "intercept": 0.2, "slope": 1.0, "reference_horizon": None}
    ]
