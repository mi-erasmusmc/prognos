"""Tests for multi-seed Study.grid, Split/Partition/Study nested CV, and Predictions.concat."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import prognos as pg
from prognos._analysis.study import _analysis_hash_entries, _study_identity
from prognos._codec import encode, spec_hash
from prognos._errors import DataError, SpecError
from prognos.covariates import Covariates, Demographics
from prognos.types import LedgerStorage


def _multi_entry_data(seed: int = 11) -> pg.PredictionData:
    """Synthetic PredictionData with multiple entries per person to test person grouping."""
    rng = np.random.default_rng(seed)
    n_persons = 120
    reps = 2
    person_id = np.repeat(np.arange(1, n_persons + 1, dtype=np.int64), reps)
    n_rows = person_id.size
    person_risk = rng.uniform(0.15, 0.55, size=n_persons)
    person_y = rng.random(n_persons) < person_risk
    outcome = np.repeat(person_y, reps)
    from scipy.sparse import csr_matrix

    x = csr_matrix(rng.normal(0.0, 1.0, size=(n_rows, 5)))
    return pg.PredictionData.from_csr(
        x,
        outcome=outcome,
        person_ids=person_id,
    )


def test_study_grid_multi_seed_spec_hash_and_persistence(tmp_path: Path) -> None:
    prob = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        name="gi_bleed",
    )
    study = pg.Study.grid(
        name="repeats_study",
        problems=[prob],
        estimators={
            "lasso": pg.LogisticRegression(penalty="lasso", variance=0.5),
            "ridge": pg.LogisticRegression(penalty="ridge", variance=0.1),
        },
        covariates=[Covariates([Demographics()])],
        seeds=[0, 1, 2],
        bootstrap_samples=0,
    )
    assert len(study.analyses) == 6
    names = [a.name for a in study.analyses]
    assert names == [
        "gi_bleed/seed0/lasso",
        "gi_bleed/seed0/ridge",
        "gi_bleed/seed1/lasso",
        "gi_bleed/seed1/ridge",
        "gi_bleed/seed2/lasso",
        "gi_bleed/seed2/ridge",
    ]
    assert [a.seed for a in study.analyses] == [0, 0, 1, 1, 2, 2]
    assert study.analyses[3] == list(study.analyses)[3]
    assert study.analyses[-1] == list(study.analyses)[-1]

    # Factorized hash entries must match per-analysis spec_hash bit-for-bit.
    direct = [{"name": a.name, "spec": spec_hash(a)} for a in study.analyses]
    assert _analysis_hash_entries(study.analyses) == direct

    # Compact Study.save / Study.load round-trip preserves exact identity and analyses.
    saved = study.save(tmp_path / "repeats_study")
    reloaded = pg.Study.load(saved)
    assert _study_identity(reloaded) == _study_identity(study)
    assert list(reloaded.analyses) == list(study.analyses)

    # Validation guards.
    with pytest.raises(SpecError, match="either seed= or seeds="):
        pg.Study.grid(
            name="bad",
            problems=[prob],
            estimators=[pg.LogisticRegression()],
            seed=0,
            seeds=[0, 1],
        )
    with pytest.raises(SpecError, match="duplicate"):
        pg.Study.grid(
            name="bad",
            problems=[prob],
            estimators=[pg.LogisticRegression()],
            seeds=[1, 1],
        )
    with pytest.raises(SpecError, match="non-empty"):
        pg.Study.grid(
            name="bad",
            problems=[prob],
            estimators=[pg.LogisticRegression()],
            seeds=[],
        )


@pytest.mark.cyclops
def test_study_grid_multi_seed_runs_end_to_end_with_ledger(tmp_path: Path) -> None:
    with pg.eunomia() as cdm:
        prob = pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
            name="gi_bleed",
        )
        study = pg.Study.grid(
            name="three_seeds",
            problems=[prob],
            estimators={
                "lasso": pg.LogisticRegression(penalty="lasso", variance=0.5),
                "ridge": pg.LogisticRegression(penalty="ridge", variance=0.1),
            },
            covariates=[Covariates([Demographics()])],
            split=pg.Split(test_fraction=0.25, folds=2),
            seeds=[0, 1, 2],
            ci="none",
            detail="metrics_only",
        )
        out = tmp_path / "out"
        res = pg.run(
            study,
            cdm,
            output=out,
            storage=LedgerStorage(models="none", evaluate_labels=("test",)),
        )
        assert res.n_developments == 6
        assert res.failures.num_rows == 0
        # Distinct seeds must produce 3 distinct saved partition files (no split_hash collision).
        partition_files = list((out / "partitions").glob("*.parquet"))
        assert len(partition_files) == 3


def test_split_nested_cv_validation_and_omit_default() -> None:
    # Default Split omits outer_folds / outer_fold from encoded JSON (zero hash drift).
    encoded = encode(pg.Split())
    assert "outer_folds" not in encoded
    assert "outer_fold" not in encoded

    with pytest.raises(SpecError, match="both be set together"):
        pg.Split(outer_folds=5)
    with pytest.raises(SpecError, match="both be set together"):
        pg.Split(outer_fold=0)
    with pytest.raises(SpecError, match="at least 2"):
        pg.Split(outer_folds=1, outer_fold=0)
    with pytest.raises(SpecError, match="between 0"):
        pg.Split(outer_folds=5, outer_fold=5)
    with pytest.raises(SpecError, match="method='random'"):
        pg.Split(method="temporal", outer_folds=5, outer_fold=0)
    with pytest.raises(SpecError, match="fixed_test"):
        pg.Split(fixed_test=True, outer_folds=5, outer_fold=0)


@pytest.mark.parametrize("stratify", [True, False])
def test_partition_nested_cv_disjoint_complete_and_person_grouped(stratify: bool) -> None:
    data = _multi_entry_data(seed=17)
    outer_splits = pg.Partition.nested_cv(
        data, outer_folds=4, inner_folds=3, stratify=stratify, seed=5
    )
    assert len(outer_splits) == 4

    all_row_ids = set(data.population.column("row_id").to_pylist())
    seen_test_rows: list[int] = []
    seen_test_persons: list[int] = []
    pop_map = dict(
        zip(
            data.population.column("row_id").to_pylist(),
            data.population.column("person_id").to_pylist(),
            strict=True,
        )
    )
    for part in outer_splits:
        assert part.n_folds == 3
        assert part.unused.size == 0
        test_rows = part.test.tolist()
        train_rows = part.train.tolist()
        test_persons = {pop_map[r] for r in test_rows}
        train_persons = {pop_map[r] for r in train_rows}
        # Strictly zero person overlap between outer test and outer train.
        assert test_persons.isdisjoint(train_persons)
        # Strictly zero person overlap across inner folds.
        fold_person_sets = [{pop_map[r] for r in part.fold(f).tolist()} for f in range(3)]
        for i in range(3):
            for j in range(i + 1, 3):
                assert fold_person_sets[i].isdisjoint(fold_person_sets[j])
        seen_test_rows.extend(test_rows)
        seen_test_persons.extend(test_persons)

    # Disjoint union of outer test sets covers 100% of rows and 100% of persons exactly once.
    assert len(seen_test_rows) == len(all_row_ids)
    assert set(seen_test_rows) == all_row_ids
    assert len(seen_test_persons) == len(set(pop_map.values()))


@pytest.mark.cyclops
def test_imperative_nested_cv_and_predictions_concat_binary_and_survival() -> None:
    with pg.eunomia() as cdm:
        prob = pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
            name="gi_bleed",
        )
        data = pg.extract(prob, cdm, covariates=Covariates([Demographics()]))

    outer_splits = pg.Partition.nested_cv(data, outer_folds=3, inner_folds=2, seed=7)
    outer_preds: list[pg.Predictions] = []
    for k, part in enumerate(outer_splits):
        model = pg.fit(pg.LogisticRegression(variance=0.5), data, part, seed=k)
        outer_preds.append(pg.predict(model, data, rows=part.test))

    pooled = pg.Predictions.concat(outer_preds)
    assert pooled.label == "test"
    assert pooled.to_arrow().num_rows == len(data)
    ev = pg.evaluate(pooled, ci="analytical")
    assert ev.metric("auroc").value is not None
    assert ev.metric("calibration_in_the_large").value is not None
    assert ev.metric("observed_minus_expected").value is not None

    # Survival Predictions.concat preserves horizons and grid columns.
    surv_preds: list[pg.Predictions] = []
    for k, part in enumerate(outer_splits):
        cox = pg.fit(pg.CoxRegression(variance=0.5), data, part, horizons=[180, 365], seed=k)
        surv_preds.append(pg.predict(cox, data, rows=part.test))
    pooled_surv = pg.Predictions.concat(surv_preds)
    assert pooled_surv.outcome_type == "survival"
    assert list(pooled_surv.horizons) == [180, 365]
    ev_surv = pg.evaluate(pooled_surv, ci="none")
    assert ev_surv.metric("c_index").value is not None
    assert ev_surv.metric("integrated_brier").value is not None

    # Concat guards: overlapping rows, mismatched outcome_type, empty input.
    with pytest.raises(DataError, match="overlapping row_id"):
        pg.Predictions.concat([outer_preds[0], outer_preds[0]])
    with pytest.raises(DataError, match="binary and survival"):
        pg.Predictions.concat([outer_preds[0], surv_preds[1]])
    with pytest.raises(SpecError, match="non-empty"):
        pg.Predictions.concat([])

    # Unlabeled ('new') cannot be concatenated with labeled.
    t0 = outer_preds[0].to_arrow()
    unlabeled = pg.Predictions._create(
        t0.set_column(
            t0.column_names.index("outcome"), "outcome", pa.nulls(t0.num_rows, pa.bool_())
        ).set_column(
            t0.column_names.index("days_at_risk"),
            "days_at_risk",
            pa.nulls(t0.num_rows, pa.int32()),
        ),
        outcome_type="binary",
        horizons=outer_preds[0].horizons,
        label="new",
    )
    with pytest.raises(DataError, match="labeled and unlabeled"):
        pg.Predictions.concat([outer_preds[1], unlabeled])


@pytest.mark.cyclops
def test_study_nested_cv_round_trip_and_run(tmp_path: Path) -> None:
    prob = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        name="gi_bleed",
    )
    # Repeated 3x2 nested CV (2 seeds x 3 outer folds x 2 estimators = 12 analyses).
    repeated = pg.Study.nested_cv(
        name="repeated_ncv",
        problems=[prob],
        estimators={
            "lasso": pg.LogisticRegression(penalty="lasso", variance=0.5),
            "ridge": pg.LogisticRegression(penalty="ridge", variance=0.1),
        },
        covariates=[Covariates([Demographics()])],
        outer_folds=3,
        inner_folds=2,
        seeds=[0, 1],
        ci="none",
        detail="metrics_only",
    )
    assert len(repeated.analyses) == 12
    assert repeated.analyses[0].name == "gi_bleed/fold0/seed0/lasso"
    assert repeated.analyses[-1].name == "gi_bleed/fold2/seed1/ridge"

    # Factorized hash entries match direct spec_hash.
    direct = [{"name": a.name, "spec": spec_hash(a)} for a in repeated.analyses]
    assert _analysis_hash_entries(repeated.analyses) == direct

    # Save/load round-trip preserves exact identity & analyses.
    saved = repeated.save(tmp_path / "ncv_study")
    reloaded = pg.Study.load(saved)
    assert _study_identity(reloaded) == _study_identity(repeated)
    assert list(reloaded.analyses) == list(repeated.analyses)

    # Single-seed 3x2 nested CV executes cleanly end-to-end.
    single = pg.Study.nested_cv(
        name="single_ncv",
        problems=[prob],
        estimators={
            "lasso": pg.LogisticRegression(penalty="lasso", variance=0.5),
            "ridge": pg.LogisticRegression(penalty="ridge", variance=0.1),
        },
        covariates=[Covariates([Demographics()])],
        outer_folds=3,
        inner_folds=2,
        ci="analytical",
        detail="metrics_only",
    )
    with pg.eunomia() as cdm:
        res = pg.run(
            single,
            cdm,
            output=tmp_path / "ncv_out",
            storage=LedgerStorage(models="none", evaluate_labels=("test",)),
        )
        assert res.n_developments == 6
        assert res.failures.num_rows == 0
        assert res.compare("auroc").num_rows == 6
