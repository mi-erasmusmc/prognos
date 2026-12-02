"""Tests for prognos.bridge.meds and Option A core enhancements."""

from __future__ import annotations

import datetime
import math
import warnings
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import prognos as pg
from prognos._data import Attrition, CovariateData, PredictionData
from prognos._errors import DataError, SpecError
from prognos._model import Predictions
from prognos._provenance import capture_provenance
from prognos.bridge import meds, plp
from prognos.covariates import Concepts, Covariates, Window

BASE_PROBLEM = pg.Problem(
    target=pg.Cohort(1),
    outcome=pg.Cohort(3),
    time_at_risk=pg.TimeAtRisk(1, 365),
)


def _make_population_data(
    n: int = 80,
    *,
    problem: pg.Problem = BASE_PROBLEM,
    covariates: Covariates | None = None,
    dates: list[datetime.date] | None = None,
    person_ids: list[int] | None = None,
    outcomes: list[bool] | None = None,
    follow_up_complete: list[bool] | None = None,
) -> PredictionData:
    if person_ids is None:
        person_ids = list(range(100, 100 + n))
    if dates is None:
        base = datetime.date(2020, 1, 1)
        dates = [base + datetime.timedelta(days=i * 3) for i in range(n)]
    if outcomes is None:
        outcomes = [i % 4 == 0 for i in range(n)]
    if follow_up_complete is None:
        follow_up_complete = [True] * n

    pop = pa.table(
        {
            "row_id": pa.array(list(range(n)), pa.int32()),
            "person_id": pa.array(person_ids, pa.int64()),
            "index_date": pa.array(dates, pa.date32()),
            "outcome": pa.array(outcomes, pa.bool_()),
            "days_to_outcome": pa.array([30 if o else None for o in outcomes], pa.int32()),
            "days_at_risk": pa.array([365] * n, pa.int32()),
            "follow_up_complete": pa.array(follow_up_complete, pa.bool_()),
            "days_of_prior_observation": pa.array([400] * n, pa.int32()),
            "age": pa.array([(i % 50) + 30 for i in range(n)], pa.int16()),
            "sex": pa.array(["female" if i % 2 == 0 else "male" for i in range(n)], pa.string()),
        }
    )
    empty_ref = pa.table(
        {
            "covariate_id": pa.array([], pa.int64()),
            "name": pa.array([], pa.string()),
            "analysis": pa.array([], pa.string()),
            "concept_id": pa.array([], pa.int64()),
            "window_start": pa.array([], pa.int32()),
            "window_end": pa.array([], pa.int32()),
            "is_binary": pa.array([], pa.bool_()),
            "missing_means_zero": pa.array([], pa.bool_()),
        }
    )
    empty_cov = pa.table(
        {
            "row_id": pa.array([], pa.int32()),
            "covariate_id": pa.array([], pa.int64()),
            "value": pa.array([], pa.float64()),
            "day_offset": pa.array([], pa.int32()),
        }
    )
    return PredictionData._create(
        problem=problem,
        covariates=Covariates([]) if covariates is None else covariates,
        population=pop,
        covariate_data=CovariateData._create(empty_ref, n_rows=n, table=empty_cov),
        attrition=Attrition._create([]),
        source=None,
        provenance=capture_provenance(spec_hash="synthetic_meds_test", source=None, seed=0),
    )


def _write_fake_meds_dir(
    root: Path,
    shard_subjects: dict[str, list[int]],
    *,
    with_data_subdir: bool = True,
) -> Path:
    base = root / "data" if with_data_subdir else root
    for rel, subjects in shard_subjects.items():
        dst = base / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tbl = pa.table(
            {
                "subject_id": pa.array(subjects, pa.int64()),
                "time": pa.array(
                    [datetime.datetime(2019, 6, 1, 0, 0) for _ in subjects],
                    pa.timestamp("us"),
                ),
                "code": pa.array(["CONDITION//1234" for _ in subjects], pa.string()),
            }
        )
        pq.write_table(tbl, dst)
    return root


# ---------------------------------------------------------------------------
# BridgeReport sharing
# ---------------------------------------------------------------------------


def test_bridge_report_is_shared_between_meds_and_plp() -> None:
    assert meds.BridgeReport is plp.BridgeReport
    rep = meds.BridgeReport(transferred=("a",), dropped=("b",))
    text = str(rep)
    assert "1 transferred, 1 dropped" in text
    assert "+ a" in text
    assert "- b" in text


# ---------------------------------------------------------------------------
# export_labels: schemas, timestamps, anti-leakage, layouts, sharding
# ---------------------------------------------------------------------------


def test_export_labels_single_schema_metadata_and_pre1970_dates(tmp_path: Path) -> None:
    dates = [
        datetime.date(1965, 3, 14),
        datetime.date(1970, 1, 1),
        datetime.date(2022, 12, 31),
        datetime.date(2021, 5, 10),
    ]
    data = _make_population_data(
        n=4,
        person_ids=[40, 10, 30, 20],
        dates=dates,
        outcomes=[True, False, True, False],
    )
    out = tmp_path / "labels.parquet"
    report = meds.export_labels(data, out)

    assert out.is_file()
    tbl = pq.read_table(out)
    assert tbl.column_names == ["subject_id", "prediction_time", "boolean_value"]
    assert tbl.schema.field("subject_id").type == pa.int64()
    assert tbl.schema.field("subject_id").nullable is False
    assert tbl.schema.field("prediction_time").type == pa.timestamp("us")
    assert tbl.schema.field("prediction_time").type.tz is None
    assert tbl.schema.field("prediction_time").nullable is False
    assert tbl.schema.field("boolean_value").type == pa.bool_()
    assert tbl.schema.field("boolean_value").nullable is False

    # Sorted ascending by (subject_id, prediction_time)
    assert tbl.column("subject_id").to_pylist() == [10, 20, 30, 40]
    assert tbl.column("boolean_value").to_pylist() == [False, False, True, True]
    # Default auto policy with empty covariates -> prior_day_end = (index_date - 1d) 23:59:59.999999
    assert tbl.column("prediction_time").to_pylist() == [
        datetime.datetime(1969, 12, 31, 23, 59, 59, 999_999),
        datetime.datetime(2021, 5, 9, 23, 59, 59, 999_999),
        datetime.datetime(2022, 12, 30, 23, 59, 59, 999_999),
        datetime.datetime(1965, 3, 13, 23, 59, 59, 999_999),
    ]
    meta = tbl.schema.metadata or {}
    assert meta[b"prognos.meds.prediction_time_policy"] == b"prior_day_end"
    assert meta[b"prognos.meds.day_offset"] == b"-1"
    assert any("prior_day_end" in line for line in report.transferred)


def test_export_labels_day_zero_leakage_guards(tmp_path: Path) -> None:
    # Covariates ending on day 0 + TAR starting on day 1 -> auto selects index_day_end
    cov_day0 = Covariates([Concepts("condition", window=Window(-30, 0))])
    data_tar1 = _make_population_data(n=8, covariates=cov_day0)
    out1 = tmp_path / "tar1.parquet"
    meds.export_labels(data_tar1, out1)
    tbl1 = pq.read_table(out1)
    assert tbl1.column("prediction_time").to_pylist()[0] == datetime.datetime(
        2020, 1, 1, 23, 59, 59, 999_999
    )

    # Covariates ending on day 0 + TAR starting on day 0 -> auto raises SpecError!
    tar0_problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(0, 365),
    )
    cov_day0_allowed = Covariates(
        [Concepts("condition", window=Window(-30, 0), allow_index_day=True)]
    )
    data_tar0 = _make_population_data(n=8, problem=tar0_problem, covariates=cov_day0_allowed)
    with pytest.raises(SpecError, match="day 0"):
        meds.export_labels(data_tar0, tmp_path / "tar0_auto.parquet")

    # Explicit index_day_start / datetime.time on TAR(0, 365) warns but succeeds
    with pytest.warns(UserWarning, match="time_at_risk starts on day 0"):
        meds.export_labels(
            data_tar0, tmp_path / "tar0_explicit.parquet", prediction_time="index_day_start"
        )
    tbl0 = pq.read_table(tmp_path / "tar0_explicit.parquet")
    assert tbl0.column("prediction_time").to_pylist()[0] == datetime.datetime(2020, 1, 1, 0, 0, 0)

    # Explicit naive datetime.time works; timezone-aware datetime.time fails
    with pytest.warns(UserWarning):
        meds.export_labels(
            data_tar0,
            tmp_path / "tar0_noon.parquet",
            prediction_time=datetime.time(12, 30, 0),
        )
    tbl_noon = pq.read_table(tmp_path / "tar0_noon.parquet")
    assert tbl_noon.column("prediction_time").to_pylist()[0] == datetime.datetime(
        2020, 1, 1, 12, 30, 0
    )

    with pytest.raises(SpecError, match="timezone-aware"):
        meds.export_labels(
            data_tar1,
            tmp_path / "tz.parquet",
            prediction_time=datetime.time(12, 0, tzinfo=datetime.UTC),
        )

    # Covariates ending before day -1 -> reported in BridgeReport.dropped
    cov_gap = Covariates([Concepts("condition", window=Window(-365, -7))])
    data_gap = _make_population_data(n=8, covariates=cov_gap)
    rep_gap = meds.export_labels(data_gap, tmp_path / "gap.parquet")
    assert any("day -7" in line for line in rep_gap.dropped)


def test_export_labels_layouts_sharding_and_unused_rows(tmp_path: Path) -> None:
    # Multi-entry persons with temporal split creating "unused" rows
    person_ids = [1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
    base = datetime.date(2018, 1, 1)
    dates = [base + datetime.timedelta(days=i * 60) for i in range(len(person_ids))]
    outcomes = [i % 3 == 0 for i in range(len(person_ids))]
    prob_multi = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 90),
        first_entry_only=False,
    )
    data = _make_population_data(
        n=len(person_ids),
        problem=prob_multi,
        person_ids=person_ids,
        dates=dates,
        outcomes=outcomes,
    )
    part = pg.split(
        data,
        pg.Split(method="temporal", test_fraction=0.25, folds=3, gap_days=90),
        seed=0,
    )
    assert part.unused.size > 0

    # Auto layout with partition + directory -> by_split excluding unused
    split_dir = tmp_path / "labels_by_split"
    rep_split = meds.export_labels(data, split_dir, partition=part)
    assert (split_dir / "train" / "0.parquet").is_file()
    assert (split_dir / "tuning" / "0.parquet").is_file()
    assert (split_dir / "held_out" / "0.parquet").is_file()
    assert any("unused" in line for line in rep_split.dropped)

    total_written = sum(
        pq.read_table(split_dir / sp / "0.parquet").num_rows
        for sp in ("train", "tuning", "held_out")
    )
    assert total_written == data.population.num_rows - part.unused.size

    # Single file with include_unused=True keeps all rows
    all_out = tmp_path / "all_labels.parquet"
    meds.export_labels(data, all_out, partition=part, include_unused=True)
    assert pq.read_table(all_out).num_rows == data.population.num_rows

    # Subject-contiguous n_shards keeps both entries of multi-entry persons in same shard
    sharded_dir = tmp_path / "sharded"
    meds.export_labels(data, sharded_dir, layout="single", n_shards=4)
    seen_subjects: dict[int, int] = {}
    for s in range(4):
        tbl = pq.read_table(sharded_dir / f"{s}.parquet")
        for sid in set(tbl.column("subject_id").to_pylist()):
            assert sid not in seen_subjects, f"subject {sid} split across shards"
            seen_subjects[sid] = s
    assert len(seen_subjects) == len(set(person_ids))

    # include_unused=True with layout="by_split" is rejected
    with pytest.raises(SpecError, match="include_unused"):
        meds.export_labels(
            data, tmp_path / "bad_split", partition=part, layout="by_split", include_unused=True
        )


def test_export_labels_rejects_duplicate_subject_date(tmp_path: Path) -> None:
    same_day = [datetime.date(2020, 6, 1), datetime.date(2020, 6, 1), datetime.date(2020, 6, 2)]
    data = _make_population_data(
        n=3, person_ids=[1, 1, 2], dates=same_day, outcomes=[True, False, True]
    )
    with pytest.raises(DataError, match="duplicate"):
        meds.export_labels(data, tmp_path / "dup.parquet")


def test_export_labels_incomplete_follow_up_reported(tmp_path: Path) -> None:
    data = _make_population_data(
        n=6,
        follow_up_complete=[True, False, True, False, True, True],
    )
    rep = meds.export_labels(data, tmp_path / "censored.parquet")
    assert any("2 exported rows have incomplete follow-up" in line for line in rep.dropped)


def test_export_labels_match_meds_sharding_and_checks(tmp_path: Path) -> None:
    data = _make_population_data(n=30)
    part = pg.split(data, pg.Split(test_fraction=0.2, folds=3), seed=0)

    # Build MEDS dataset matching partition splits + an extra empty-of-cohort shard
    ptable = part.to_arrow()
    train_sids = sorted(
        {
            int(pid)
            for pid, p in zip(
                ptable.column("person_id").to_pylist(),
                ptable.column("part").to_pylist(),
                strict=True,
            )
            if p in ("fold_1", "fold_2")
        }
    )
    tuning_sids = sorted(
        {
            int(pid)
            for pid, p in zip(
                ptable.column("person_id").to_pylist(),
                ptable.column("part").to_pylist(),
                strict=True,
            )
            if p == "fold_0"
        }
    )
    held_out_sids = sorted(
        {
            int(pid)
            for pid, p in zip(
                ptable.column("person_id").to_pylist(),
                ptable.column("part").to_pylist(),
                strict=True,
            )
            if p == "test"
        }
    )

    meds_root = _write_fake_meds_dir(
        tmp_path / "meds_dataset",
        {
            "train/0.parquet": train_sids[: len(train_sids) // 2],
            "train/1.parquet": train_sids[len(train_sids) // 2 :],
            "train/2.parquet": [999901, 999902],  # non-cohort MEDS subjects -> empty label shard!
            "tuning/0.parquet": tuning_sids,
            "held_out/0.parquet": held_out_sids,
        },
    )

    labels_dir = tmp_path / "meds_labels"
    rep = meds.export_labels(data, labels_dir, partition=part, meds_dir=meds_root)
    assert any("5 mirrored shards (4 non-empty)" in line for line in rep.transferred)
    # Empty shard still exists with exact schema
    empty_tbl = pq.read_table(labels_dir / "train" / "2.parquet")
    assert empty_tbl.num_rows == 0
    assert empty_tbl.column_names == ["subject_id", "prediction_time", "boolean_value"]
    # Also works when passing meds_root / "data" directly
    labels_dir2 = tmp_path / "meds_labels_direct"
    meds.export_labels(data, labels_dir2, partition=part, meds_dir=meds_root / "data")
    assert pq.read_table(labels_dir2 / "held_out" / "0.parquet").num_rows == len(held_out_sids)

    # Split conflict detection (put held_out subject inside train/0.parquet)
    bad_split_meds = _write_fake_meds_dir(
        tmp_path / "bad_split_meds",
        {
            "train/0.parquet": [*train_sids, *held_out_sids],
            "tuning/0.parquet": tuning_sids,
        },
    )
    with pytest.raises(DataError, match="conflicting splits"):
        meds.export_labels(data, tmp_path / "bad_out", partition=part, meds_dir=bad_split_meds)

    # Missing subjects: default "error", optional "drop"
    partial_meds = _write_fake_meds_dir(
        tmp_path / "partial_meds",
        {"train/0.parquet": train_sids, "tuning/0.parquet": tuning_sids},
    )
    with pytest.raises(DataError, match="not found in meds_dir"):
        meds.export_labels(data, tmp_path / "missing_err", meds_dir=partial_meds)
    rep_drop = meds.export_labels(
        data, tmp_path / "missing_drop", meds_dir=partial_meds, on_missing_subjects="drop"
    )
    assert any("absent from meds_dir" in line for line in rep_drop.dropped)

    # Non-contiguous MEDS dataset (same subject in two shards) rejected
    dup_meds = _write_fake_meds_dir(
        tmp_path / "dup_meds",
        {"0.parquet": [100, 101], "1.parquet": [101, 102]},
    )
    with pytest.raises(DataError, match="contiguity"):
        meds.export_labels(data, tmp_path / "dup_out", meds_dir=dup_meds)


# ---------------------------------------------------------------------------
# export_splits & export_cv_splits
# ---------------------------------------------------------------------------


def test_export_splits_and_cv_splits(tmp_path: Path) -> None:
    person_ids = [1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
    base = datetime.date(2018, 1, 1)
    dates = [base + datetime.timedelta(days=i * 60) for i in range(len(person_ids))]
    outcomes = [i % 3 == 0 for i in range(len(person_ids))]
    prob = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 90),
        first_entry_only=False,
    )
    data = _make_population_data(
        n=len(person_ids), problem=prob, person_ids=person_ids, dates=dates, outcomes=outcomes
    )
    part = pg.split(
        data, pg.Split(method="temporal", test_fraction=0.25, folds=3, gap_days=90), seed=0
    )

    splits_path = tmp_path / "metadata" / "subject_splits.parquet"
    rep = meds.export_splits(part, splits_path)
    tbl = pq.read_table(splits_path)
    assert tbl.column_names == ["subject_id", "split"]
    assert tbl.schema.field("subject_id").type == pa.int64()
    assert tbl.schema.field("split").type == pa.string()
    assert tbl.schema.field("subject_id").nullable is False
    assert tbl.schema.field("split").nullable is False
    sids = tbl.column("subject_id").to_pylist()
    assert sids == sorted(set(sids))
    assert set(tbl.column("split").to_pylist()) == {"train", "tuning", "held_out"}
    assert any("Collapsed" in line for line in rep.dropped)

    # tuning_fold=None collapses all folds into train
    no_tune = tmp_path / "no_tune.parquet"
    meds.export_splits(part, no_tune, tuning_fold=None)
    assert set(pq.read_table(no_tune).column("split").to_pylist()) == {"train", "held_out"}

    # PredictionData without partition defaults to held_out (external validation)
    ext_path = tmp_path / "ext_splits.parquet"
    meds.export_splits(data, ext_path)
    ext_tbl = pq.read_table(ext_path)
    assert ext_tbl.num_rows == len(set(person_ids))
    assert set(ext_tbl.column("split").to_pylist()) == {"held_out"}

    # export_cv_splits writes K rotating folds with identical held_out
    cv_dir = tmp_path / "cv_splits"
    meds.export_cv_splits(part, cv_dir)
    held_sets = []
    tuning_sets = []
    for k in range(3):
        ftbl = pq.read_table(cv_dir / f"fold_{k}" / "subject_splits.parquet")
        held_sets.append(
            {
                s
                for s, sp in zip(
                    ftbl.column("subject_id").to_pylist(),
                    ftbl.column("split").to_pylist(),
                    strict=True,
                )
                if sp == "held_out"
            }
        )
        tuning_sets.append(
            {
                s
                for s, sp in zip(
                    ftbl.column("subject_id").to_pylist(),
                    ftbl.column("split").to_pylist(),
                    strict=True,
                )
                if sp == "tuning"
            }
        )
    assert held_sets[0] == held_sets[1] == held_sets[2]
    assert tuning_sets[0].isdisjoint(tuning_sets[1])
    assert tuning_sets[1].isdisjoint(tuning_sets[2])


# ---------------------------------------------------------------------------
# import_predictions: round-trip, metadata-stripped, errors, edge cases
# ---------------------------------------------------------------------------


def test_import_predictions_roundtrip_with_and_without_metadata(tmp_path: Path) -> None:
    data = _make_population_data(n=60)
    part = pg.split(data, pg.Split(test_fraction=0.3, folds=3), seed=42)

    labels_dir = tmp_path / "labels"
    meds.export_labels(data, labels_dir, partition=part)

    # Simulate MEDS-Tab writing predictions WITHOUT preserving prognos Parquet metadata,
    # plus extra columns and an empty shard!
    preds_dir = tmp_path / "meds_tab_preds"
    rng = np.random.default_rng(7)
    for split_name in ("train", "tuning", "held_out"):
        lbl = pq.read_table(labels_dir / split_name / "0.parquet")
        probs = np.clip(
            0.2
            + 0.5 * lbl.column("boolean_value").to_numpy().astype(float)
            + rng.normal(0, 0.1, lbl.num_rows),
            0.01,
            0.99,
        )
        # Write fresh schema WITHOUT custom metadata
        out_tbl = pa.table(
            {
                "subject_id": lbl.column("subject_id"),
                "prediction_time": lbl.column("prediction_time"),
                "boolean_value": lbl.column("boolean_value"),
                "predicted_boolean_probability": pa.array(probs, pa.float64()),
                "predicted_boolean_value": pa.array(probs >= 0.5, pa.bool_()),
            }
        )
        dst = preds_dir / split_name / "0.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(out_tbl, dst)
    # Also write an empty shard
    pq.write_table(
        pa.table(
            {
                "subject_id": pa.array([], pa.int64()),
                "prediction_time": pa.array([], pa.timestamp("us")),
                "boolean_value": pa.array([], pa.bool_()),
                "predicted_boolean_probability": pa.array([], pa.float64()),
                "predicted_boolean_value": pa.array([], pa.bool_()),
            }
        ),
        preds_dir / "held_out" / "1.parquet",
    )

    # Import held_out only from directory containing ALL splits -> cleanly filters outside rows!
    preds, rep = meds.import_predictions(preds_dir, data, rows=part.test)
    assert preds.outcome_type == "binary"
    assert preds.label == "test"
    assert preds.to_arrow().num_rows == part.test.size
    assert any("inferred from reference" in line for line in rep.transferred)
    assert any("Verified boolean_value" in line for line in rep.transferred)
    assert any("outside the requested row subset" in line for line in rep.dropped)
    assert any("predicted_boolean_value" in line for line in rep.dropped)

    # Imported predictions evaluate cleanly with subgroups
    ev = pg.evaluate(
        preds,
        subgroups=("sex", "age_group", "index_year"),
        bootstrap_samples=0,
    )
    auroc = ev.metric("auroc").value
    assert auroc is not None and auroc > 0.8


def test_import_predictions_validation_and_hints(tmp_path: Path) -> None:
    data = _make_population_data(n=20)

    # 1. Export with index_day_start (00:00:00), strip metadata -> auto refuses and hints!
    lbl_start = tmp_path / "lbl_start.parquet"
    meds.export_labels(data, lbl_start, prediction_time="index_day_start")
    raw = pq.read_table(lbl_start)
    stripped_start = tmp_path / "preds_start_stripped.parquet"
    pq.write_table(
        pa.table(
            {
                "subject_id": raw.column("subject_id"),
                "prediction_time": raw.column("prediction_time"),
                "boolean_value": raw.column("boolean_value"),
                "predicted_boolean_probability": pa.array([0.3] * raw.num_rows, pa.float64()),
            }
        ),
        stripped_start,
    )
    with pytest.raises(DataError, match="index_day_start"):
        meds.import_predictions(stripped_start, data)
    preds_ok, _ = meds.import_predictions(stripped_start, data, prediction_time="index_day_start")
    assert preds_ok.to_arrow().num_rows == 20

    # 2. Export with index_day_end (23:59:59.999999), strip metadata -> auto hints index_day_end!
    lbl_end = tmp_path / "lbl_end.parquet"
    meds.export_labels(data, lbl_end, prediction_time="index_day_end")
    raw_end = pq.read_table(lbl_end)
    stripped_end = tmp_path / "preds_end_stripped.parquet"
    pq.write_table(
        pa.table(
            {
                "subject_id": raw_end.column("subject_id"),
                "prediction_time": raw_end.column("prediction_time"),
                "predicted_boolean_probability": pa.array([0.4] * raw_end.num_rows, pa.float64()),
            }
        ),
        stripped_end,
    )
    with pytest.raises(DataError, match="index_day_end"):
        meds.import_predictions(stripped_end, data)
    preds_end, _ = meds.import_predictions(stripped_end, data, prediction_time="index_day_end")
    assert preds_end.to_arrow().num_rows == 20

    # 3. Mismatched boolean_value rejected
    bad_bool = tmp_path / "bad_bool.parquet"
    flipped = [not b for b in raw.column("boolean_value").to_pylist()]
    pq.write_table(
        pa.table(
            {
                "subject_id": raw.column("subject_id"),
                "prediction_time": raw.column("prediction_time"),
                "boolean_value": pa.array(flipped, pa.bool_()),
                "predicted_boolean_probability": pa.array([0.3] * raw.num_rows, pa.float64()),
            }
        ),
        bad_bool,
    )
    with pytest.raises(DataError, match="boolean_value disagrees"):
        meds.import_predictions(bad_bool, data, prediction_time="index_day_start")

    # 4. Out-of-range / NaN probabilities rejected
    bad_prob = tmp_path / "bad_prob.parquet"
    probs = [0.3] * raw.num_rows
    probs[0] = 1.2
    pq.write_table(
        pa.table(
            {
                "subject_id": raw.column("subject_id"),
                "prediction_time": raw.column("prediction_time"),
                "predicted_boolean_probability": pa.array(probs, pa.float64()),
            }
        ),
        bad_prob,
    )
    with pytest.raises(DataError, match="outside"):
        meds.import_predictions(bad_prob, data, prediction_time="index_day_start")

    # 5. Timezone-aware timestamps rejected
    tz_path = tmp_path / "tz_preds.parquet"
    pq.write_table(
        pa.table(
            {
                "subject_id": raw.column("subject_id"),
                "prediction_time": raw.column("prediction_time").cast(pa.timestamp("us", tz="UTC")),
                "predicted_boolean_probability": pa.array([0.3] * raw.num_rows, pa.float64()),
            }
        ),
        tz_path,
    )
    with pytest.raises(DataError, match="timezone-aware"):
        meds.import_predictions(tz_path, data, prediction_time="index_day_start")

    # 6. Missing rows rejected unless allow_subset=True
    sub_path = tmp_path / "subset.parquet"
    pq.write_table(
        pa.table(
            {
                "subject_id": raw.column("subject_id").slice(0, 10),
                "prediction_time": raw.column("prediction_time").slice(0, 10),
                "predicted_boolean_probability": pa.array([0.3] * 10, pa.float64()),
            }
        ),
        sub_path,
    )
    with pytest.raises(DataError, match="have no prediction"):
        meds.import_predictions(sub_path, data, prediction_time="index_day_start")
    sub_preds, sub_rep = meds.import_predictions(
        sub_path, data, prediction_time="index_day_start", allow_subset=True
    )
    assert sub_preds.to_arrow().num_rows == 10
    assert any("allow_subset=True" in line for line in sub_rep.dropped)

    # 7. Custom probability column + nanosecond timestamps
    ns_path = tmp_path / "ns_preds.parquet"
    pq.write_table(
        pa.table(
            {
                "subject_id": raw.column("subject_id"),
                "prediction_time": raw.column("prediction_time").cast(pa.timestamp("ns")),
                "custom_prob": pa.array([0.25] * raw.num_rows, pa.float32()),
            }
        ),
        ns_path,
    )
    ns_preds, _ = meds.import_predictions(
        ns_path,
        data,
        prediction_time="index_day_start",
        probability_column="custom_prob",
    )
    assert np.allclose(ns_preds.to_arrow().column("risk").to_numpy(), 0.25)


# ---------------------------------------------------------------------------
# Option A core enhancements: Evaluation.report / to_html, recalibrate(Predictions),
# and empty Covariates([]) extraction fast-path
# ---------------------------------------------------------------------------


def test_evaluation_report_and_to_html_binary_and_suppression(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n = 200
    logit = rng.normal(-1.0, 1.2, size=n)
    risk = 1.0 / (1.0 + np.exp(-logit))
    outcome = rng.random(n) < risk
    data = _make_population_data(n=n, outcomes=outcome.tolist())
    pop = data.population
    preds = Predictions._create(
        pop.select(
            ["row_id", "person_id", "index_date", "outcome", "days_at_risk", "age", "sex"]
        ).append_column("risk", pa.array(risk, pa.float64())),
        outcome_type="binary",
        horizons=(365,),
        label="test",
    )
    ev = pg.evaluate(preds, subgroups=("sex", "age_group"), bootstrap_samples=0)

    out_html = tmp_path / "reports" / "meds_eval.html"
    written = ev.report(out_html, title="MEDS-Tab Held-Out Evaluation", min_cell_count=5)
    assert written == out_html
    text = out_html.read_text(encoding="utf-8")
    assert "MEDS-Tab Held-Out Evaluation" in text
    assert "AUROC" in text
    assert "Performance by subgroup" in text
    assert text == ev.to_html(title="MEDS-Tab Held-Out Evaluation", min_cell_count=5)

    # Strong suppression hides outcomes & performance metrics
    suppressed = ev.to_html(min_cell_count=10_000)
    assert "Performance is left out" in suppressed
    assert "suppressed" in suppressed

    # detail="metrics_only" renders cleanly without crashing
    ev_fast = pg.evaluate(preds, detail="metrics_only", bootstrap_samples=0)
    fast_html = ev_fast.to_html(title="Fast eval")
    assert "metrics_only" in fast_html
    assert "AUROC" in fast_html

    # Invalid title or min_cell_count raises SpecError
    with pytest.raises(SpecError, match="title"):
        ev.to_html(title=123)  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="negative"):
        ev.to_html(min_cell_count=-1)


def test_recalibrate_bare_binary_predictions_and_apply(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    n = 2_000
    score = rng.normal(0.0, 1.2, size=n)
    true_a, true_b = -0.6, 0.7
    true_prob = 1.0 / (1.0 + np.exp(-(true_a + true_b * score)))
    raw_risk = 1.0 / (1.0 + np.exp(-score))
    outcome = rng.random(n) < true_prob

    data = _make_population_data(n=n, outcomes=outcome.tolist())
    pop = data.population
    preds = Predictions._create(
        pop.select(
            ["row_id", "person_id", "index_date", "outcome", "days_at_risk", "age", "sex"]
        ).append_column("risk", pa.array(raw_risk, pa.float64())),
        outcome_type="binary",
        horizons=(365,),
        label="test",
    )

    recal = pg.recalibrate(
        preds, method="slope", folds=5, seed=0, bootstrap_samples=0, subgroups=("sex",)
    )
    assert isinstance(recal, pg.PredictionRecalibration)
    assert recal.method == "slope"
    assert recal.reference_horizon is None
    assert math.isclose(recal.parameters["intercept"], true_a, abs_tol=0.2)
    assert math.isclose(recal.parameters["slope"], true_b, abs_tol=0.15)
    assert recal.predictions.label == "recalibrated"
    assert recal.predictions.to_arrow().num_rows == n
    # Cross-fitted calibration slope is much closer to 1 than original
    orig_slope = recal.original_evaluation.metric("calibration_slope").value
    new_slope = recal.evaluation.metric("calibration_slope").value
    assert orig_slope is not None and new_slope is not None
    assert abs(new_slope - 1.0) < abs(orig_slope - 1.0)

    # apply() recalibrates held-out / new predictions deterministically
    applied = recal.apply(preds)
    assert applied.label == "recalibrated"
    new_preds = Predictions._create(
        pop.select(
            ["row_id", "person_id", "index_date", "outcome", "days_at_risk", "age", "sex"]
        ).append_column("risk", pa.array(raw_risk, pa.float64())),
        outcome_type="binary",
        horizons=(365,),
        label="new",
    )
    applied_new = recal.apply(new_preds)
    assert applied_new.label == "new"

    # Rejects recalibrating unlabelled "new" predictions directly
    with pytest.raises(DataError, match="labelled 'new'"):
        pg.recalibrate(new_preds)

    # Rejects horizon on binary predictions
    with pytest.raises(SpecError, match="horizon"):
        pg.recalibrate(preds, horizon=365)

    # Standalone HTML report and text summaries work
    rep_path = tmp_path / "recal_preds.html"
    recal.report(rep_path, title="MEDS-Tab Recalibration")
    html_text = rep_path.read_text(encoding="utf-8")
    assert "MEDS-Tab Recalibration" in html_text
    assert "Original predictions" in html_text
    assert "Recalibrated, cross-fitted" in html_text
    assert "Recalibrated (method slope)" in str(recal)
    assert "<table>" in recal._repr_html_()

    # Evaluation.report on recalibrated evaluation also works cleanly
    recal_ev_html = recal.evaluation.to_html(title="Cross-fitted eval")
    assert "Cross-fitted eval" in recal_ev_html


def test_recalibrate_bare_survival_predictions(tmp_path: Path) -> None:
    rng = np.random.default_rng(17)
    n = 600
    lp = rng.normal(0.0, 0.8, size=n)
    # Mis-scaled hazards
    h180_raw = 1.0 - np.exp(-0.15 * np.exp(lp))
    h365_raw = 1.0 - np.exp(-0.30 * np.exp(lp))
    true_rate = 0.25 * np.exp(0.6 * lp)
    event_day = np.ceil(rng.exponential(365.0 / np.maximum(true_rate, 1e-4))).astype(np.int64)
    censor_day = rng.integers(60, 400, size=n)
    observed_day = np.minimum(event_day, censor_day)
    observed_day = np.clip(observed_day, 1, 365)
    outcome = (event_day <= censor_day) & (event_day <= 365)

    data = _make_population_data(n=n, outcomes=outcome.tolist())
    pop = data.population
    tbl = (
        pop.select(["row_id", "person_id", "index_date", "outcome", "age", "sex"])
        .append_column("days_at_risk", pa.array(observed_day, pa.int32()))
        .append_column("risk_180", pa.array(np.clip(h180_raw, 1e-6, 1 - 1e-6), pa.float64()))
        .append_column("risk_365", pa.array(np.clip(h365_raw, 1e-6, 1 - 1e-6), pa.float64()))
    )
    preds = Predictions._create(tbl, outcome_type="survival", horizons=(180, 365), label="test")
    recal = pg.recalibrate(
        preds, method="intercept", horizon=365, folds=3, seed=0, bootstrap_samples=0
    )
    assert isinstance(recal, pg.PredictionRecalibration)
    assert recal.reference_horizon == 365
    assert "intercept" in recal.parameters
    applied = recal.apply(preds)
    assert applied.outcome_type == "survival"
    assert applied.horizons == (180, 365)

    # Standalone survival Evaluation.report + PredictionRecalibration.report
    ev_html = recal.original_evaluation.to_html(title="Survival eval")
    assert "Day 365" in ev_html or "day 365" in ev_html
    rec_html = recal.to_html(title="Survival recal")
    assert "Survival recal" in rec_html
    assert "reference horizon" in rec_html


# ---------------------------------------------------------------------------
# End-to-end Eunomia paired workflow (label-only extraction + MEDS round-trip)
# ---------------------------------------------------------------------------


def test_eunomia_empty_covariates_and_meds_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cdm = pg.eunomia()
    problem = pg.Problem(
        target=pg.Cohort(1, name="Celecoxib"),
        outcome=pg.Cohort(3, name="GI bleed"),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )

    # Verify Covariates([]) skips scratch upload of kept_rows_table
    from prognos._db.connection import ScratchSpace

    uploaded_tables: list[str] = []
    orig_upload = ScratchSpace.upload

    def spy_upload(self: ScratchSpace, name: str, table: pa.Table, **kwargs: object) -> str:
        uploaded_tables.append(name)
        return orig_upload(self, name, table, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ScratchSpace, "upload", spy_upload)
    label_data = meds.extract_population(problem, cdm)
    assert "prognos_cohort_rows" not in uploaded_tables
    assert label_data.covariate_data.reference.num_rows == 0
    assert label_data.population.num_rows > 100
    # Diagnostics also work cleanly on label-only PredictionData
    diag = pg.diagnose(label_data)
    assert diag.checks

    # Split and export MEDS splits + labels
    part = pg.split(label_data, pg.Split(test_fraction=0.25, folds=3), seed=42)
    splits_path = tmp_path / "meds" / "metadata" / "subject_splits.parquet"
    split_rep = meds.export_splits(part, splits_path)
    assert splits_path.is_file()
    assert split_rep.transferred

    labels_dir = tmp_path / "labels"
    label_rep = meds.export_labels(label_data, labels_dir, partition=part)
    assert (labels_dir / "held_out" / "0.parquet").is_file()
    assert label_rep.transferred

    # Simulate MEDS-Tab held-out predictions (without prognos metadata)
    held_lbl = pq.read_table(labels_dir / "held_out" / "0.parquet")
    rng = np.random.default_rng(11)
    y = held_lbl.column("boolean_value").to_numpy().astype(float)
    probs = np.clip(0.15 + 0.35 * y + rng.normal(0.0, 0.12, y.size), 0.01, 0.99)
    meds_pred_path = tmp_path / "meds_tab_preds" / "held_out" / "0.parquet"
    meds_pred_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "subject_id": held_lbl.column("subject_id"),
                "prediction_time": held_lbl.column("prediction_time"),
                "boolean_value": held_lbl.column("boolean_value"),
                "predicted_boolean_probability": pa.array(probs, pa.float64()),
            }
        ),
        meds_pred_path,
    )

    # Round-trip import -> evaluate -> standalone report -> recalibrate -> report
    preds, imp_rep = meds.import_predictions(meds_pred_path.parent, label_data, rows=part.test)
    assert preds.to_arrow().num_rows == part.test.size
    assert imp_rep.transferred

    ev = pg.evaluate(preds, subgroups=("sex", "age_group", "index_year"), bootstrap_samples=0)
    assert ev.metric("auroc").value is not None
    report_path = tmp_path / "meds_tab_report.html"
    ev.report(report_path, title="MEDS-Tab on Eunomia Celecoxib -> GI bleed")
    assert report_path.is_file()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        recal = pg.recalibrate(preds, method="intercept", folds=3, seed=0, bootstrap_samples=0)
    recal_path = tmp_path / "meds_tab_recal.html"
    recal.report(recal_path, title="MEDS-Tab Recalibrated")
    assert recal_path.is_file()


@pytest.mark.cyclops
def test_eunomia_paired_development_result_workflow(tmp_path: Path) -> None:
    cdm = pg.eunomia()
    problem = pg.Problem(
        target=pg.Cohort(1, name="Celecoxib"),
        outcome=pg.Cohort(3, name="GI bleed"),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )
    dev = pg.develop(
        problem,
        cdm,
        covariates=pg.Covariates([pg.covariates.Demographics()]),
        split=pg.Split(test_fraction=0.25, folds=3),
        bootstrap_samples=0,
        seed=0,
    )

    # Export directly from DevelopmentResult
    labels_dir = tmp_path / "dev_labels"
    meds.export_labels(dev, labels_dir)
    splits_file = tmp_path / "subject_splits.parquet"
    meds.export_splits(dev, splits_file)

    # Build held-out MEDS predictions using prognos's own test predictions to verify exact parity
    pg_test = dev.predictions["test"].to_arrow()
    held_lbl = pq.read_table(labels_dir / "held_out" / "0.parquet")
    risk_by_person = dict(
        zip(
            pg_test.column("person_id").to_pylist(),
            pg_test.column("risk").to_pylist(),
            strict=True,
        )
    )
    aligned_risks = [risk_by_person[sid] for sid in held_lbl.column("subject_id").to_pylist()]
    pred_file = tmp_path / "exact_preds.parquet"
    pq.write_table(
        pa.table(
            {
                "subject_id": held_lbl.column("subject_id"),
                "prediction_time": held_lbl.column("prediction_time"),
                "boolean_value": held_lbl.column("boolean_value"),
                "predicted_boolean_probability": pa.array(aligned_risks, pa.float64()),
            }
        ),
        pred_file,
    )

    # Import directly against DevelopmentResult (defaults to dev.partition.test for label="test")
    imported, rep = meds.import_predictions(pred_file, dev)
    assert any("DevelopmentResult.partition.test" in line for line in rep.transferred)
    ev_imported = pg.evaluate(imported, bootstrap_samples=0)
    assert ev_imported.metric("auroc").value == pytest.approx(
        dev.evaluation["test"].metric("auroc").value
    )
    assert ev_imported.metric("brier").value == pytest.approx(
        dev.evaluation["test"].metric("brier").value
    )

    # Also verify ValidationResult rejects extra PredictionRecalibration kwargs
    val = pg.validate(dev.model, dev.data, bootstrap_samples=0)
    with pytest.raises(SpecError, match="ValidationResult"):
        pg.recalibrate(val, subgroups=("sex",))  # type: ignore[call-overload]

    # ValidationResult works as both export_labels/export_splits source and import_predictions ref
    val_labels = tmp_path / "val_labels.parquet"
    meds.export_labels(val, val_labels)
    val_splits = tmp_path / "val_splits.parquet"
    meds.export_splits(val, val_splits)
    assert set(pq.read_table(val_splits).column("split").to_pylist()) == {"held_out"}

    val_tbl = pq.read_table(val_labels)
    val_pred_file = tmp_path / "val_preds.parquet"
    pq.write_table(
        val_tbl.append_column(
            "predicted_boolean_probability",
            pa.array([0.2] * val_tbl.num_rows, pa.float64()),
        ),
        val_pred_file,
    )
    imp_val, _ = meds.import_predictions(val_pred_file, val, label="validation")
    assert imp_val.label == "validation"
    assert imp_val.to_arrow().num_rows == val.data.population.num_rows


def test_extract_population_caching_and_suppression_in_prediction_recalibration(
    tmp_path: Path,
) -> None:
    cdm = pg.eunomia()
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )
    cache_dir = tmp_path / "pop_cache"
    first = meds.extract_population(problem, cdm, cache=cache_dir)
    second = meds.extract_population(problem, cdm, cache=cache_dir)
    assert first.population.num_rows == second.population.num_rows
    assert second.covariate_data.reference.num_rows == 0

    # Small outcome count (3 outcomes) triggers print/HTML suppression in PredictionRecalibration
    n = 30
    outcomes = [i < 3 for i in range(n)]
    data = _make_population_data(n=n, outcomes=outcomes)
    pop = data.population
    probs = np.linspace(0.05, 0.45, n)
    preds = Predictions._create(
        pop.select(
            ["row_id", "person_id", "index_date", "outcome", "days_at_risk", "age", "sex"]
        ).append_column("risk", pa.array(probs, pa.float64())),
        outcome_type="binary",
        horizons=(365,),
        label="test",
    )
    recal = pg.recalibrate(preds, method="intercept", folds=2, seed=0, bootstrap_samples=0)
    assert "suppressed" in str(recal)
    assert "suppressed" in recal._repr_html_()
    assert "withheld" in recal.to_html(min_cell_count=5)
