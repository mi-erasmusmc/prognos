"""Tests for Phase 2: learning-curve partitions, Study.learning_curve, and select_covariates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import prognos as pg
from prognos._analysis.study import _canonical_hash, _study_identity
from prognos._codec import spec_hash
from prognos.covariates import (
    ConceptCounts,
    Concepts,
    Covariates,
    Demographics,
    Events,
    Window,
)
from prognos.types import LearningCurvePartitions


def test_split_omit_if_default_preserves_existing_spec_hash() -> None:
    """New Split fields with omit_if_default=True leave default Split() spec_hash intact."""
    s_default = pg.Split()
    s_explicit = pg.Split(
        max_training_persons=None,
        fixed_test=False,
        training_ordering_seed=None,
        training_stratify=True,
    )
    assert spec_hash(s_default) == spec_hash(s_explicit)
    # Changing any new field changes spec_hash
    assert spec_hash(pg.Split(fixed_test=True)) != spec_hash(s_default)


def test_learning_curve_strict_nesting_fixed_test_and_prevalence_unbiased() -> None:
    """Verify fixed test set, strict prefix nesting (incl. multi-entry), and unbiased prevalence."""
    with pg.eunomia() as cdm:
        prob = pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
            first_entry_only=False,
            name="gi_multi",
        )
        data = pg.extract(prob, cdm, covariates=Covariates([Demographics()]))
        base = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=0)

        # 1. Stratified learning curve (default)
        lc = base.learning_curve(
            data, outcome_budgets=[30, 60, 120, 200], orderings=4, stratify=True, seed=7
        )
        assert isinstance(lc, LearningCurvePartitions)
        assert lc.budgets == (30, 60, 120, 200)
        assert lc.budget_kind == "outcomes"
        assert len(lc) == 16
        assert lc.to_arrow().num_rows == 16

        pop = data.population
        pop_y = pop.column("outcome").to_numpy(zero_copy_only=False).astype(np.bool_)
        pop_p = pop.column("person_id").to_numpy(zero_copy_only=False).astype(np.int64)
        base_rate = float(pop_y[base.train].mean())

        rates_30: list[float] = []
        for o in range(4):
            prev_train: set[int] = set()
            for b in lc.budgets:
                part = lc[(b, o)]
                # Test set is strictly immutable
                np.testing.assert_array_equal(part.test, base.test)
                # Strict prefix nesting: train(k1) <= train(k2)
                cur_train = set(part.train.tolist())
                assert prev_train <= cur_train
                assert cur_train <= set(base.train.tolist())
                prev_train = cur_train
                # No person shared across train and test
                assert not (set(pop_p[part.train].tolist()) & set(pop_p[part.test].tolist()))
                # At least b outcomes (unless base.train has fewer)
                e_cur = int(pop_y[part.train].sum())
                e_base = int(pop_y[base.train].sum())
                assert e_cur >= min(b, e_base)
                if b == 30:
                    rates_30.append(float(pop_y[part.train].mean()))

        # Stratified prevalence matches base.train closely (zero Negative-Hypergeometric bias!)
        assert abs(float(np.mean(rates_30)) - base_rate) < 0.02

        # 2. Unstratified arrival-stream prefix (stratify=False) also nests strictly
        lc_un = base.learning_curve(
            data, outcome_budgets=[30, 60, 120], orderings=2, stratify=False, seed=7
        )
        for o in range(2):
            p30 = set(lc_un[(30, o)].train.tolist())
            p60 = set(lc_un[(60, o)].train.tolist())
            p120 = set(lc_un[(120, o)].train.tolist())
            assert p30 <= p60 <= p120
            np.testing.assert_array_equal(lc_un[(30, o)].test, base.test)

        # 3. Person budgets
        lc_p = base.learning_curve(
            data, person_budgets=[200, 500], orderings=2, stratify=True, seed=5
        )
        assert lc_p.budget_kind == "persons"
        for o in range(2):
            assert set(lc_p[(200, o)].train.tolist()) <= set(lc_p[(500, o)].train.tolist())
            np.testing.assert_array_equal(lc_p[(200, o)].test, base.test)


def test_subsample_train_respects_temporal_gap_unused_rows() -> None:
    """Under method='temporal', outcomes in base.unused are excluded from training budgets."""
    with pg.eunomia() as cdm:
        prob = pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
        )
        data = pg.extract(prob, cdm, covariates=Covariates([Demographics()]))
        base = pg.split(data, pg.Split(method="temporal", test_fraction=0.25, folds=3), seed=0)
        sub = base.subsample_train(data, max_outcomes=40, ordering_seed=1)
        np.testing.assert_array_equal(sub.test, base.test)
        # Every base.unused row stays unused
        assert set(base.unused.tolist()) <= set(sub.unused.tolist())
        assert set(sub.train.tolist()) <= set(base.train.tolist())


def test_select_covariates_subsetting_and_soundness_guards() -> None:
    """Zero-copy select_covariates drops Events, re-enables fast path, and guards unsound ops."""
    with pg.eunomia() as cdm:
        prob = pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
        )
        superset = Covariates(
            [
                Demographics(age="five_year_groups", sex=True, race=True),
                Concepts("condition", window=Window(-365, -1), ancestors=False),
                Concepts("drug", window=Window(-365, -1), ancestors=True),
                ConceptCounts("visit", window=Window(-365, -1)),
                Events(domains=("condition", "drug"), window=Window(-365, -1)),
            ],
            exclude_concepts=(12345,),
            exclude_descendants=False,
        )
        full = pg.extract(prob, cdm, covariates=superset)
        assert full.covariate_data._has_dated_events()

        # Valid subset: drop Events, Concepts(ancestors=True), ConceptCounts, and race
        tabular_spec = Covariates(
            [
                Demographics(age="five_year_groups", sex=True, race=False),
                Concepts("condition", window=Window(-365, -1), ancestors=False),
            ],
            exclude_concepts=(12345,),
            exclude_descendants=False,
        )
        sub = full.select_covariates(tabular_spec)
        # Dropping Events immediately re-enables non-dated fast path!
        assert not sub.covariate_data._has_dated_events()
        assert sub.covariate_data.shape[0] == full.covariate_data.shape[0]
        assert sub.covariate_data.shape[1] < full.covariate_data.shape[1]

        # Exact CSR parity against fresh extraction of tabular_spec
        fresh = pg.extract(prob, cdm, covariates=tabular_spec)
        np.testing.assert_array_equal(
            sub.covariate_data.reference.column("covariate_id").to_numpy(),
            fresh.covariate_data.reference.column("covariate_id").to_numpy(),
        )
        diff = sub.covariate_data.to_csr() - fresh.covariate_data.to_csr()
        assert diff.nnz == 0

        # Guard 1: cannot un-exclude concepts
        with pytest.raises(pg.SpecError, match="un-exclude"):
            full.select_covariates(Covariates([Demographics()]))

        # Guard 2: cannot add exclude_concepts with exclude_descendants=True
        with pytest.raises(pg.SpecError, match="exclude_descendants=True"):
            full.select_covariates(
                Covariates(
                    [Concepts("condition", window=Window(-365, -1))],
                    exclude_concepts=(12345, 99999),
                    exclude_descendants=True,
                )
            )

        # Guard 3: cannot add exclude_concepts when Concepts(ancestors=True) is kept
        with pytest.raises(pg.SpecError, match="ancestors=True"):
            full.select_covariates(
                Covariates(
                    [Concepts("drug", window=Window(-365, -1), ancestors=True)],
                    exclude_concepts=(12345, 99999),
                    exclude_descendants=False,
                )
            )

        # Guard 4: cannot add exclude_concepts when ConceptCounts is kept
        with pytest.raises(pg.SpecError, match="ConceptCounts"):
            full.select_covariates(
                Covariates(
                    [ConceptCounts("visit", window=Window(-365, -1))],
                    exclude_concepts=(12345, 99999),
                    exclude_descendants=False,
                )
            )

        # Guard 5: cannot narrow include_concepts on Concepts(ancestors=True)
        with pytest.raises(pg.SpecError, match="not covered"):
            full.select_covariates(
                Covariates(
                    [
                        Concepts(
                            "drug",
                            window=Window(-365, -1),
                            ancestors=True,
                            include_concepts=(111,),
                        )
                    ],
                    exclude_concepts=(12345,),
                    exclude_descendants=False,
                )
            )

        # Guard 6: cannot change Events.domains
        with pytest.raises(pg.SpecError, match="not covered"):
            full.select_covariates(
                Covariates(
                    [Events(domains=("condition",), window=Window(-365, -1))],
                    exclude_concepts=(12345,),
                    exclude_descendants=False,
                )
            )

        # Guard 7: cannot change Demographics.age encoding
        with pytest.raises(pg.SpecError, match="not covered"):
            full.select_covariates(
                Covariates(
                    [Demographics(age="years", sex=True)],
                    exclude_concepts=(12345,),
                    exclude_descendants=False,
                )
            )


def test_study_learning_curve_compact_save_load_identity_and_check(tmp_path: Path) -> None:
    """Study.learning_curve scales lazily, saves compactly, hashes identically, and dedups check."""
    problems = [
        pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 30 * i),
            name=f"task_{i}",
        )
        for i in range(1, 6)
    ]
    study = pg.Study.learning_curve(
        name="lc_bench",
        problems=problems,
        covariates=[Covariates([Demographics()])],
        estimators={
            "lasso": pg.LogisticRegression(penalty="lasso", variance=0.1),
            "ridge": pg.LogisticRegression(penalty="ridge", variance=0.1),
        },
        outcome_budgets=[50, 100, 200],
        orderings=5,
        bootstrap_samples=0,
    )
    assert len(study.analyses) == 5 * 3 * 5 * 2  # 150 analyses

    # Verify memoized _study_identity matches brute-force flat Study identity bit-for-bit!
    flat_expected = _canonical_hash(
        {
            "name": study.name,
            "analyses": [{"name": a.name, "spec": spec_hash(a)} for a in study.analyses],
            "validations": [],
        }
    )
    assert _study_identity(study) == flat_expected

    # Save writes compact components/grids JSON
    saved_dir = study.save(tmp_path / "lc_study")
    doc = json.loads((saved_dir / "study.json").read_text(encoding="utf-8"))
    assert doc["analyses"] == []
    assert "components" in doc and "grids" in doc
    assert len((saved_dir / "study.json").read_bytes()) < 30_000

    # Round-trip load preserves exact analyses & identity
    loaded = pg.Study.load(saved_dir)
    assert len(loaded.analyses) == len(study.analyses)
    assert loaded.analyses[0] == study.analyses[0]
    assert loaded.analyses[-1] == study.analyses[-1]
    assert _study_identity(loaded) == flat_expected

    # pg.check deduplicates and collapses > 50 passing specification checks into summary
    with pg.eunomia() as cdm:
        diag = pg.check(loaded, cdm)
        assert diag.ok
        ids = [c.id for c in diag.checks]
        assert "specification.summary" in ids
        assert len([i for i in ids if i.startswith("specification.")]) == 1


@pytest.mark.cyclops
def test_study_learning_curve_runs_end_to_end_sharing_fixed_test() -> None:
    """Running a Study.learning_curve shares fixed test set & PreparedSplit across comparators."""
    with pg.eunomia() as cdm:
        prob = pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
            name="gi_lc",
        )
        study = pg.Study.learning_curve(
            name="eunomia_lc",
            problems=[prob],
            covariates=[Covariates([Demographics()])],
            estimators={
                "lasso": pg.LogisticRegression(penalty="lasso", variance=0.1),
                "ridge": pg.LogisticRegression(penalty="ridge", variance=0.1),
            },
            outcome_budgets=[50, 150],
            orderings=2,
            bootstrap_samples=0,
        )
        res = pg.run(study, cdm)
        assert not res.failures
        assert len(res.developments) == 8
        # All 8 developments share the exact same held-out test rows!
        ref_test = res.developments[0].partition.test
        for dev in res.developments[1:]:
            np.testing.assert_array_equal(dev.partition.test, ref_test)
