"""Tests for prevalence-preserving outcome-aware subsampling (ADR 0023)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

import prognos as pg
from prognos._codec import from_json, to_json
from prognos._errors import DataError, SpecError
from prognos._split import Split, _partition
from prognos.bridge import plp
from prognos.covariates import Covariates, Demographics


def _synthetic_population(
    seed: int, n_persons: int, outcome_rate: float, max_entries: int = 1
) -> pa.Table:
    rng = np.random.default_rng(seed)
    persons = np.arange(1, n_persons + 1, dtype=np.int64)
    entries = rng.integers(1, max_entries + 1, size=n_persons)
    person = np.repeat(persons, entries)
    n = person.size
    order = rng.permutation(n)
    start = dt.date(2015, 1, 1)
    days = rng.integers(0, 2000, size=n)
    return pa.table(
        {
            "row_id": pa.array(np.arange(n, dtype=np.int32), pa.int32()),
            "person_id": pa.array(person[order], pa.int64()),
            "index_date": pa.array([start + dt.timedelta(days=int(d)) for d in days], pa.date32()),
            "outcome": pa.array(rng.random(n) < outcome_rate, pa.bool_()),
        }
    )


def test_split_max_training_outcomes_validation() -> None:
    with pytest.raises(SpecError, match="max_training_outcomes"):
        Split(folds=3, max_training_outcomes=2)
    with pytest.raises(SpecError, match="max_training_outcomes"):
        Split(folds=3, max_training_outcomes=True)
    with pytest.raises(SpecError, match="stratify=True"):
        Split(folds=3, stratify=False, max_training_outcomes=10)
    # Valid specs
    s = Split(folds=3, max_training_outcomes=100)
    assert s.max_training_outcomes == 100


def test_split_outcome_limited_random_preserves_prevalence_and_nesting() -> None:
    pop = _synthetic_population(seed=7, n_persons=4000, outcome_rate=0.10, max_entries=1)
    outcome = np.asarray(pop.column("outcome").to_numpy(zero_copy_only=False), dtype=bool)
    full_rate = float(outcome.mean())

    part = _partition(
        pop, Split(test_fraction=0.25, folds=3, max_training_outcomes=60), seed=42, tar_end=365
    )
    assert int(outcome[part.train].sum()) == 60
    assert int(outcome[part.test].sum()) == int(outcome.sum()) - 60
    # True outcome prevalence preserved in both train and test.
    assert abs(float(outcome[part.train].mean()) - full_rate) < 0.005
    assert abs(float(outcome[part.test].mean()) - full_rate) < 0.005
    # Every fold gets 20 outcomes.
    for k in range(3):
        assert int(outcome[part.fold(k)].sum()) == 20

    # Nesting property: training outcome persons at cap=60 are a subset of cap=120.
    part_bigger = _partition(
        pop, Split(test_fraction=0.25, folds=3, max_training_outcomes=120), seed=42, tar_end=365
    )
    person = np.asarray(pop.column("person_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    pos_60 = set(person[part.train][outcome[part.train]].tolist())
    pos_120 = set(person[part_bigger.train][outcome[part_bigger.train]].tolist())
    assert pos_60 < pos_120

    # Deterministic across calls.
    again = _partition(
        pop, Split(test_fraction=0.25, folds=3, max_training_outcomes=60), seed=42, tar_end=365
    )
    assert again.to_arrow().equals(part.to_arrow())


def test_split_outcome_limited_does_not_shrink_test_when_below_cap() -> None:
    pop = _synthetic_population(seed=11, n_persons=1000, outcome_rate=0.10, max_entries=1)
    outcome = np.asarray(pop.column("outcome").to_numpy(zero_copy_only=False), dtype=bool)
    # ~100 total outcomes -> 75% train (~75 outcomes) <= 90 -> ordinary 75/25 split runs.
    part = _partition(
        pop, Split(test_fraction=0.25, folds=3, max_training_outcomes=90), seed=5, tar_end=365
    )
    assert abs(part.test.size / pop.num_rows - 0.25) < 0.01
    assert int(outcome[part.train].sum()) <= 90


def test_split_outcome_limited_zero_test_fraction_marks_unsampled_unused() -> None:
    pop = _synthetic_population(seed=13, n_persons=2000, outcome_rate=0.10, max_entries=1)
    outcome = np.asarray(pop.column("outcome").to_numpy(zero_copy_only=False), dtype=bool)
    part = _partition(
        pop, Split(test_fraction=0.0, folds=3, max_training_outcomes=45), seed=9, tar_end=365
    )
    assert part.test.size == 0
    assert int(outcome[part.train].sum()) == 45
    tbl = part.to_arrow()
    unused_count = int(pc.sum(pc.equal(tbl.column("part"), "unused")).as_py())
    assert unused_count == pop.num_rows - part.train.size
    assert unused_count > 0


def test_split_outcome_limited_temporal_preserves_future_test_and_gap() -> None:
    pop = _synthetic_population(seed=19, n_persons=3000, outcome_rate=0.10, max_entries=2)
    outcome = np.asarray(pop.column("outcome").to_numpy(zero_copy_only=False), dtype=bool)
    base = _partition(
        pop, Split(test_fraction=0.25, folds=3, method="temporal", gap_days=30), seed=4, tar_end=365
    )
    capped = _partition(
        pop,
        Split(
            test_fraction=0.25,
            folds=3,
            method="temporal",
            gap_days=30,
            max_training_outcomes=45,
        ),
        seed=4,
        tar_end=365,
    )
    # Future test set is identical; unselected pre-cutoff people become unused, never test.
    assert np.array_equal(capped.test, base.test)
    assert int(outcome[capped.train].sum()) <= 45
    assert int(outcome[capped.train].sum()) >= 35
    # Person-level invariant: no person appears in two used parts.
    tbl = capped.to_arrow()
    used = tbl.filter(pc.not_equal(tbl.column("part"), "unused"))
    by_person: dict[int, set[str]] = {}
    for pid, part_name in zip(
        used.column("person_id").to_pylist(), used.column("part").to_pylist(), strict=True
    ):
        by_person.setdefault(pid, set()).add(part_name)
    assert all(len(parts) == 1 for parts in by_person.values())


def test_split_outcome_limited_multi_entry_error_when_test_would_have_no_outcomes() -> None:
    # One person owns all 10 outcome entries; cap=5 with test_fraction=0.25 leaves 0 test outcomes.
    pop = pa.table(
        {
            "row_id": pa.array(np.arange(20, dtype=np.int32), pa.int32()),
            "person_id": pa.array([1] * 10 + list(range(2, 12)), pa.int64()),
            "index_date": pa.array([dt.date(2020, 1, 1)] * 20, pa.date32()),
            "outcome": pa.array([True] * 10 + [False] * 10, pa.bool_()),
        }
    )
    with pytest.raises(DataError, match="no outcomes in the test set"):
        _partition(
            pop, Split(test_fraction=0.25, folds=3, max_training_outcomes=5), seed=1, tar_end=365
        )


def test_split_and_analysis_codec_backward_compat() -> None:
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    analysis = pg.Analysis(
        problem=problem,
        split=Split(folds=3, max_training_outcomes=250),
        max_outcomes=500,
    )
    restored = pg.Analysis.from_json(analysis.to_json())
    assert restored == analysis
    assert restored.max_outcomes == 500
    assert restored.split is not None and restored.split.max_training_outcomes == 250

    # Legacy JSON without max_training_outcomes / max_outcomes still decodes cleanly.
    legacy_split_json = json.dumps(
        {
            "schema": "prognos.split/1.0",
            "type": "Split",
            "test_fraction": 0.25,
            "folds": 3,
            "method": "random",
            "gap_days": None,
            "stratify": True,
        }
    )
    legacy_split = from_json(legacy_split_json, Split, kind="split")
    assert legacy_split == Split()
    assert legacy_split.max_training_outcomes is None
    assert to_json(Split(), kind="split")


def test_extract_and_develop_max_outcomes_on_eunomia(cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    cov = Covariates([Demographics()])

    with pytest.raises(SpecError, match="cannot both be set"):
        pg.extract(problem, cdm, covariates=cov, max_persons=100, max_outcomes=50)
    with pytest.raises(SpecError, match="cannot both be set"):
        pg.Analysis(problem=problem, covariates=cov, max_persons=100, max_outcomes=50)

    full = pg.extract(problem, cdm, covariates=cov)
    full_out = np.asarray(
        full.population.column("outcome").to_numpy(zero_copy_only=False), dtype=bool
    )
    full_rate = float(full_out.mean())
    assert int(full_out.sum()) > 100

    cache_dir = tmp_path / "cache"
    sub = pg.extract(problem, cdm, covariates=cov, max_outcomes=100, seed=42, cache=cache_dir)
    sub_out = np.asarray(
        sub.population.column("outcome").to_numpy(zero_copy_only=False), dtype=bool
    )
    assert int(sub_out.sum()) <= 100
    assert int(sub_out.sum()) >= 90
    assert abs(float(sub_out.mean()) - full_rate) < 0.015
    assert sub.attrition.steps[-1].step == "outcome_aware_sample"
    assert sub.attrition.steps[-1].removed_entries > 0

    # Cache hit returns bit-for-bit identical population, attrition, and covariates.
    sub_cached = pg.extract(
        problem, cdm, covariates=cov, max_outcomes=100, seed=42, cache=cache_dir
    )
    assert sub_cached.population.equals(sub.population)
    assert sub_cached.attrition.to_arrow().equals(sub.attrition.to_arrow())
    assert sub_cached.covariate_data.reference.equals(sub.covariate_data.reference)

    # Non-triggered cap still records the step cleanly with 0 removed.
    untriggered = pg.extract(problem, cdm, covariates=cov, max_outcomes=50_000, seed=42)
    assert untriggered.population.num_rows == full.population.num_rows
    assert untriggered.attrition.steps[-1].step == "outcome_aware_sample"
    assert untriggered.attrition.steps[-1].removed_entries == 0

    # End-to-end develop + report disclosure.
    pytest.importorskip("lightgbm")
    res = pg.develop(
        problem,
        cdm,
        covariates=cov,
        estimator=pg.LightGBM(n_trees=20, num_leaves=7),
        max_outcomes=120,
        split=Split(test_fraction=0.25, folds=3, max_training_outcomes=60),
        seed=42,
    )
    assert res.analysis.max_outcomes == 120
    assert res.analysis.split is not None and res.analysis.split.max_training_outcomes == 60
    report_path = tmp_path / "report.html"
    res.report(report_path)
    report_html = report_path.read_text(encoding="utf-8")
    assert "outcome-aware subsample of at most 120" in report_html
    assert "Training outcomes were capped at 60" in report_html


def test_bridge_imports_r_plp_outcome_limited_splitter(tmp_path: Path) -> None:
    design = {
        "targetId": 1,
        "outcomeId": 3,
        "restrictPlpDataSettings": {"firstExposureOnly": True, "washoutPeriod": 365},
        "populationSettings": {
            "riskWindowStart": 1,
            "riskWindowEnd": 365,
            "startAnchor": "cohort start",
            "endAnchor": "cohort start",
            "removeSubjectsWithPriorOutcome": True,
            "priorOutcomeLookback": 99999,
            "requireTimeAtRisk": False,
            "includeAllOutcomes": True,
        },
        "covariateSettings": {"useDemographicsGender": True, "useDemographicsAge": True},
        "modelSettings": {"fitFunction": "fitCyclopsModel", "param": {"priorType": "laplace"}},
        "splitSettings": {
            "attr_fun": "outcomeLimitedSplitter",
            "maxTrainingOutcomes": 3000,
            "nfold": 5,
            "seed": 7,
            "type": "subject",
        },
    }
    path = tmp_path / "modelDesign.json"
    path.write_text(json.dumps(design), encoding="utf-8")
    analysis, report = plp.import_analysis(path)
    assert analysis.split is not None
    assert analysis.split.max_training_outcomes == 3000
    assert analysis.split.folds == 5
    assert analysis.split.method == "random"
    assert analysis.split.stratify is True
    assert analysis.seed == 7
    assert any("outcomeLimitedSplitter" in line for line in report.transferred)
