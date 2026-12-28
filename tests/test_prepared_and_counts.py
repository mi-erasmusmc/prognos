"""Tests for Phase 1: PreparedSplit, PreparedTestSet, count_population, and study planner."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_array

import prognos as pg
from prognos._data import CovariateData
from prognos._prepared import _fold_linear_predictor_raw
from prognos.covariates import Covariates, Demographics, MeasurementValues
from prognos.extend import (
    Estimator,
    Features,
    FittedEstimator,
    LinearWeights,
    PreparedFit,
    PreparedTraining,
    TrainingData,
)
from prognos.preprocessing import Impute, Normalize, RemoveRareCovariates
from prognos.types import (
    PopulationSummary,
    PreparedSplit,
    PreparedTestSet,
    export_population_summaries,
)

cyclops = pytest.mark.skipif(
    pytest.importorskip("cyclops", reason="cyclops required") is None,
    reason="cyclops required",
)


def _synthetic_data_with_measurements(seed: int = 7) -> pg.PredictionData:
    """Build synthetic PredictionData containing binary + non-zero-missing continuous features.

    Crucially includes explicit stored ``0.0`` values in a continuous covariate alongside
    genuinely absent entries so exact Impute(add_indicator=True) linear-folding math is
    tested on the hardest case (present-zero vs missing!).
    """
    rng = np.random.default_rng(seed)
    n = 300
    rows_arr: list[int] = []
    cols_arr: list[int] = []
    vals_arr: list[float] = []

    # 3 binary covariates (ids 1, 2, 3) + 2 continuous missing_means_zero=False (ids 10, 11)
    # plus 1 rare covariate (id 99) dropped by RemoveRareCovariates
    z = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if rng.random() < 0.5:
            rows_arr.append(i)
            cols_arr.append(0)
            vals_arr.append(1.0)
            z[i] += 0.8
        if rng.random() < 0.35:
            rows_arr.append(i)
            cols_arr.append(1)
            vals_arr.append(1.0)
            z[i] -= 0.7
        if rng.random() < 0.25:
            rows_arr.append(i)
            cols_arr.append(2)
            vals_arr.append(1.0)
            z[i] += 0.4
        # Covariate 10 (col 3): 50% positive, 25% EXPLICIT stored 0.0, 25% MISSING (not stored)
        u = rng.random()
        if u < 0.50:
            v = float(rng.uniform(0.5, 5.0))
            rows_arr.append(i)
            cols_arr.append(3)
            vals_arr.append(v)
            z[i] += 0.3 * v
        elif u < 0.75:
            rows_arr.append(i)
            cols_arr.append(3)
            vals_arr.append(0.0)
            # Present zero -> NOT missing!
        # else: truly missing (not stored in CSR!)

        # Covariate 11 (col 4): 60% stored, 40% missing
        if rng.random() < 0.60:
            v2 = float(rng.uniform(-2.0, 4.0))
            rows_arr.append(i)
            cols_arr.append(4)
            vals_arr.append(v2)
            z[i] -= 0.25 * v2

    # Rare covariate present in only 1 row
    rows_arr.append(0)
    cols_arr.append(5)
    vals_arr.append(1.0)

    X = csr_array(
        (
            np.asarray(vals_arr, dtype=np.float64),
            (np.asarray(rows_arr, dtype=np.int64), np.asarray(cols_arr, dtype=np.int64)),
        ),
        shape=(n, 6),
    )
    # Keep explicit zeros!
    X.sort_indices()
    probs = 1.0 / (1.0 + np.exp(-(z - float(np.mean(z)))))
    outcome = rng.random(n) < probs

    ref = pa.table(
        {
            "covariate_id": pa.array([1, 2, 3, 10, 11, 99], type=pa.int64()),
            "name": ["b1", "b2", "b3", "lab_with_zeros", "lab_2", "rare"],
            "analysis": ["bin", "bin", "bin", "meas", "meas", "bin"],
            "concept_id": pa.array([1, 2, 3, 10, 11, 99], type=pa.int64()),
            "window_start": pa.array([-365] * 6, type=pa.int32()),
            "window_end": pa.array([-1] * 6, type=pa.int32()),
            "missing_means_zero": pa.array([True, True, True, False, False, True], type=pa.bool_()),
            "is_binary": pa.array([True, True, True, False, False, True], type=pa.bool_()),
        }
    )
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        name="synthetic_lab",
    )
    cov_table = pa.table(
        {
            "row_id": pa.array(rows_arr, type=pa.int32()),
            "covariate_id": pa.array([[1, 2, 3, 10, 11, 99][c] for c in cols_arr], type=pa.int64()),
            "value": pa.array(vals_arr, type=pa.float32()),
            "day_offset": pa.nulls(len(rows_arr), type=pa.int32()),
        }
    )
    cov_data = CovariateData._create(ref, n_rows=n, table=cov_table, all_cols_in_reference=True)
    from datetime import date

    from prognos._data import Attrition, AttritionStep
    from prognos._db.population import SEX_CATEGORIES, population_schema
    from prognos._provenance import capture_provenance

    sex_dict = pa.DictionaryArray.from_arrays(
        pa.array(np.arange(n, dtype=np.int8) % 2, type=pa.int8()),
        pa.array(SEX_CATEGORIES, type=pa.string()),
    )
    pop = pa.table(
        [
            pa.array(np.arange(n, dtype=np.int32), type=pa.int32()),
            pa.array(np.arange(1000, 1000 + n, dtype=np.int64), type=pa.int64()),
            pa.array([date(2020, 1, 1)] * n, type=pa.date32()),
            pa.array(outcome, type=pa.bool_()),
            pa.array([100 if y else None for y in outcome], type=pa.int32()),
            pa.array([365] * n, type=pa.int32()),
            pa.array([True] * n, type=pa.bool_()),
            pa.array([365] * n, type=pa.int32()),
            pa.array(rng.integers(30, 80, size=n, dtype=np.int16), type=pa.int16()),
            sex_dict,
            pa.nulls(n, type=pa.string()),
            pa.nulls(n, type=pa.string()),
        ],
        schema=population_schema(),
    )
    attrition = Attrition._create(
        (
            AttritionStep(
                step="target_cohort",
                description="Synthetic cohort",
                entries=n,
                persons=n,
                outcomes=int(outcome.sum()),
                removed_entries=0,
                removed_persons=0,
            ),
        )
    )
    return pg.PredictionData._create(
        problem=problem,
        covariates=Covariates([Demographics(), MeasurementValues()]),
        population=pop,
        attrition=attrition,
        covariate_data=cov_data,
        source=None,
        provenance=capture_provenance(spec_hash="synthetic_lab_hash", source=None, seed=seed),
    )


def test_zero_copy_linear_folding_matches_apply_steps_with_active_impute_and_stored_zeros() -> None:
    """Exact parity between _fold_linear_predictor_raw and apply_steps with Impute + stored 0.0."""
    data = _synthetic_data_with_measurements(seed=11)
    part = pg.split(data, pg.Split(test_fraction=0.3, folds=3), seed=0)
    steps = (
        RemoveRareCovariates(min_fraction=0.02),
        Normalize(method="max"),
        Impute(method="median", add_indicator=True),
    )
    est = pg.LogisticRegression(variance=0.2)
    model = pg.fit(est, data, part, preprocessing=steps, seed=0)

    # Confirm indicator columns were actually created and weights are non-trivial
    lw = model._fitted_estimator.linear_weights()
    assert lw is not None
    assert lw.covariate_ids.size > 0

    from prognos._fitting import apply_steps

    with PreparedTestSet.from_data(data, part.test) as ts:
        # Directly verify _fold_linear_predictor_raw succeeded (did not return None)
        eta = _fold_linear_predictor_raw(ts.features, model._fitted_steps, lw)
        assert eta is not None
        fast_preds = pg.predict(model, ts)
        # Exact float64 parity against apply_steps on identical raw Features
        applied = apply_steps(model._fitted_steps, ts.features)
        exact_risk = model._fitted_estimator.predict_risk(applied)

    np.testing.assert_allclose(fast_preds.risk, exact_risk, atol=1e-14, rtol=1e-14)
    # Also matches float32 raw predict(model, data, rows=part.test) within float32 precision
    ref_preds = pg.predict(model, data, rows=part.test)
    np.testing.assert_allclose(fast_preds.risk, ref_preds.risk, atol=1e-6, rtol=1e-6)


def test_zero_copy_linear_folding_falls_back_cleanly_for_robust_scaling() -> None:
    """Normalize(method='robust') is non-linear and falls back to apply_steps with exact parity."""
    data = _synthetic_data_with_measurements(seed=13)
    part = pg.split(data, pg.Split(test_fraction=0.3, folds=3), seed=0)
    steps = (
        RemoveRareCovariates(min_fraction=0.02),
        Normalize(method="robust"),
        Impute(method="median", add_indicator=True),
    )
    model = pg.fit(pg.LogisticRegression(variance=0.2), data, part, preprocessing=steps, seed=0)
    lw = model._fitted_estimator.linear_weights()
    assert lw is not None
    with PreparedTestSet.from_data(data, part.test) as ts:
        assert _fold_linear_predictor_raw(ts.features, model._fitted_steps, lw) is None
        preds = pg.predict(model, ts)
    ref = pg.predict(model, data, rows=part.test)
    np.testing.assert_allclose(preds.risk, ref.risk, atol=1e-12, rtol=1e-12)


def test_prepared_split_parity_and_warm_start_order_invariance() -> None:
    """PreparedSplit matches direct fit() and is strictly order-invariant (ADR 0018)."""
    data = _synthetic_data_with_measurements(seed=19)
    part = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=42)

    lasso = pg.LogisticRegression(penalty="lasso")
    ridge = pg.LogisticRegression(penalty="ridge")

    direct_lasso = pg.fit(lasso, data, part, seed=42)
    direct_ridge = pg.fit(ridge, data, part, seed=42)

    # Order 1: lasso then ridge
    with pg.prepare(data, part, for_estimator=lasso, seed=42) as prep:
        assert isinstance(prep, PreparedSplit)
        m1_lasso = pg.fit(lasso, prep)
        m1_ridge = pg.fit(ridge, prep)
        p1_lasso = pg.predict(m1_lasso, prep)
        p1_ridge = pg.predict(m1_ridge, prep)

    # Order 2: ridge then lasso
    with pg.prepare(data, part, for_estimator=ridge, seed=42) as prep:
        m2_ridge = pg.fit(ridge, prep)
        m2_lasso = pg.fit(lasso, prep)
        p2_lasso = pg.predict(m2_lasso, prep)
        p2_ridge = pg.predict(m2_ridge, prep)

    # Direct vs PreparedSplit parity
    np.testing.assert_allclose(
        p1_lasso.risk, pg.predict(direct_lasso, data, rows=part.test).risk, atol=1e-6, rtol=1e-6
    )
    np.testing.assert_allclose(
        p1_ridge.risk, pg.predict(direct_ridge, data, rows=part.test).risk, atol=1e-6, rtol=1e-6
    )
    # Order invariance across fits sharing CyclopsData handles
    np.testing.assert_allclose(p1_lasso.risk, p2_lasso.risk, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(p1_ridge.risk, p2_ridge.risk, atol=1e-12, rtol=1e-12)

    # Closed PreparedSplit rejects subsequent use
    with pytest.raises(pg.DataError, match="closed"):
        pg.fit(lasso, prep)


def test_prepared_split_cox_regression_and_test_set_parity() -> None:
    """Survival CoxRegression works end-to-end with PreparedSplit and PreparedTestSet."""
    data = _synthetic_data_with_measurements(seed=23)
    part = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=7)
    cox = pg.CoxRegression(variance=0.2)

    direct = pg.fit(cox, data, part, horizons=[180, 365], seed=7)
    with pg.prepare(data, part, for_estimator=cox, seed=7) as prep:
        via_prep = pg.fit(cox, prep, horizons=[180, 365])
        preds_prep = pg.predict(via_prep, prep)

    preds_direct = pg.predict(direct, data, rows=part.test)
    np.testing.assert_allclose(preds_prep.risk, preds_direct.risk, atol=1e-6, rtol=1e-6)


def test_prepared_split_preprocessing_guards() -> None:
    """Verify SpecError / UserWarning guards on prepare() and fit(est, prepared)."""
    data = _synthetic_data_with_measurements(seed=29)
    part = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=0)

    # Neither preprocessing nor for_estimator -> SpecError
    with pytest.raises(pg.SpecError, match="exactly one"):
        pg.prepare(data, part)

    # Both preprocessing and for_estimator -> SpecError
    with pytest.raises(pg.SpecError, match="exactly one"):
        pg.prepare(data, part, preprocessing=(), for_estimator=pg.LogisticRegression())

    # Prepared without Impute + non-zero-missing data + LogisticRegression -> SpecError
    with pg.prepare(data, part, preprocessing=[RemoveRareCovariates()]) as prep_no_impute:
        with pytest.raises(pg.SpecError, match="Impute"):
            pg.fit(pg.LogisticRegression(variance=0.2), prep_no_impute)

        # Passing partition or preprocessing to fit(est, prepared) -> SpecError
        with pytest.raises(pg.SpecError, match="partition"):
            pg.fit(pg.LogisticRegression(variance=0.2), prep_no_impute, part)
        with pytest.raises(pg.SpecError, match="preprocessing"):
            pg.fit(
                pg.LogisticRegression(variance=0.2),
                prep_no_impute,
                preprocessing=[Impute()],
            )

    # Different non-critical preprocessing -> UserWarning
    with pg.prepare(
        data,
        part,
        preprocessing=[RemoveRareCovariates(min_fraction=0.05), Normalize(), Impute()],
    ) as prep_custom:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pg.fit(pg.LogisticRegression(variance=0.2), prep_custom)
        assert any(
            "differs from LogisticRegression.default_preprocessing" in str(w.message)
            for w in caught
        )


@dataclass(frozen=True, slots=True)
class _DummyLinearFitted(FittedEstimator):
    ids: Any
    coefs: Any
    bias: float

    def linear_weights(self) -> LinearWeights:
        return LinearWeights(covariate_ids=self.ids, coefficients=self.coefs, intercept=self.bias)

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        eta = self.bias + features.to_csr() @ self.coefs
        return np.asarray(1.0 / (1.0 + np.exp(-eta)), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class _CustomPreparedEstimator(Estimator):
    scale: float = 1.0

    def fit(self, training: TrainingData) -> FittedEstimator:
        raise AssertionError("Should use fit_prepared on PreparedSplit")

    def fit_prepared(
        self,
        training: PreparedTraining,
        *,
        tuning: pg.Tuning,
        horizons: Sequence[int] | None,
        seed: int,
        threads: int,
    ) -> PreparedFit:
        # Verify PreparedTraining is strictly training-only (no test leakage!)
        assert not hasattr(training, "test_set")
        assert len(training.folds) >= 2

        # Shared order-independent memoization across estimators
        stats = training.cached(
            "col_means",
            lambda tr: np.asarray(tr.full_train.features.to_csr().mean(axis=0)).ravel(),
        )
        ids = np.asarray(
            training.full_train.features.reference.column("covariate_id").to_numpy(),
            dtype=np.int64,
        )
        coefs = stats * self.scale * 0.1
        bias = -0.5
        # Verify cyclops_data hook loads immutable CyclopsData cleanly
        cd = training.cyclops_data(0, model="lr")
        assert cd is not None
        return PreparedFit(fitted_estimator=_DummyLinearFitted(ids=ids, coefs=coefs, bias=bias))


def test_custom_estimator_fit_prepared_cached_and_linear_weights() -> None:
    """Custom Estimator.fit_prepared uses cached(), cyclops_data(), and LinearWeights."""
    data = _synthetic_data_with_measurements(seed=31)
    part = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=0)

    factory_calls = 0

    with pg.prepare(data, part, for_estimator=pg.LogisticRegression()) as prep:

        def _count_factory(tr: PreparedTraining) -> int:
            nonlocal factory_calls
            factory_calls += 1
            return tr.full_train.features.n_rows

        assert prep.cached("row_count", _count_factory) == len(part.train)
        assert prep.cached("row_count", _count_factory) == len(part.train)
        assert factory_calls == 1

        m1 = pg.fit(_CustomPreparedEstimator(scale=1.0), prep)
        m2 = pg.fit(_CustomPreparedEstimator(scale=2.0), prep)
        p1_fast = pg.predict(m1, prep)
        p2_fast = pg.predict(m2, prep)

    p1_ref = pg.predict(m1, data, rows=part.test)
    p2_ref = pg.predict(m2, data, rows=part.test)
    np.testing.assert_allclose(p1_fast.risk, p1_ref.risk, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(p2_fast.risk, p2_ref.risk, atol=1e-12, rtol=1e-12)


def test_count_population_single_batch_zero_outcomes_and_export(tmp_path: Path) -> None:
    """count_population screens tasks without extracting covariates and exports safely."""
    with pg.eunomia() as cdm:
        p_gi = pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
            name="gi_bleed_365",
        )
        p_short = pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 7),
            name="gi_bleed_7d",
        )
        p_zero = pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(999999),
            time_at_risk=pg.TimeAtRisk(1, 365),
            name="no_outcomes",
        )

        # Single mode matches extract() exactly
        single = pg.count_population(p_gi, cdm)
        assert isinstance(single, PopulationSummary)
        data = pg.extract(p_gi, cdm, covariates=Covariates([Demographics()]))
        assert single.n == data.population.num_rows
        assert single.n_outcomes == int(data.population.column("outcome").to_numpy().sum())
        assert single.error is None
        # Count-free __repr__
        assert str(single.n) not in repr(single)
        assert str(single.n_outcomes) not in repr(single)

        # Batch mode shares target & outcome fetches and never fails on n_outcomes == 0
        batch = pg.count_population([p_gi, p_short, p_zero], cdm)
        assert len(batch) == 3
        assert batch[0].n == single.n
        assert batch[0].n_outcomes == single.n_outcomes
        assert batch[1].n_outcomes <= batch[0].n_outcomes
        assert batch[2].n > 0
        assert batch[2].n_outcomes == 0

        # Small-cell & complement suppression in export_population_summaries
        tiny_summary = PopulationSummary(
            problem=p_zero,
            source=single.source,
            attrition=single.attrition,
            n=100,
            n_outcomes=3,  # < 5 -> must suppress!
            n_persons=100,
            n_outcome_persons=3,
            n_incomplete_follow_up=98,  # complement 2 < 5 -> must suppress!
            max_days_at_risk=365,
        )
        pq_path = export_population_summaries([single, tiny_summary], tmp_path / "pop.parquet")
        tbl = pq.read_table(pq_path).to_pylist()
        assert tbl[0]["n"] == single.n
        assert tbl[0]["n_outcomes"] == single.n_outcomes
        assert tbl[1]["n"] == 100
        assert tbl[1]["n_outcomes"] is None
        assert tbl[1]["n_outcome_persons"] is None
        assert tbl[1]["n_incomplete_follow_up"] is None

        csv_path = export_population_summaries([single, tiny_summary], tmp_path / "pop.csv")
        assert csv_path.is_file()


def test_study_runner_hierarchical_sharing_matches_develop_and_preserves_order() -> None:
    """pg.run() shares PreparedSplit & PreparedTestSet across comparators while preserving order."""
    with pg.eunomia() as cdm:
        prob = pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
            name="gi_bleed",
        )
        covs = Covariates([Demographics()])
        study = pg.Study(
            name="multi_comp",
            analyses=[
                pg.Analysis(
                    problem=prob,
                    covariates=covs,
                    estimator=pg.LogisticRegression(penalty="lasso", variance=0.1),
                    split=pg.Split(test_fraction=0.25, folds=3),
                    bootstrap_samples=0,
                    name="gi_bleed__lasso",
                ),
                pg.Analysis(
                    problem=prob,
                    covariates=covs,
                    estimator=pg.LogisticRegression(penalty="ridge", variance=0.1),
                    split=pg.Split(test_fraction=0.25, folds=3),
                    bootstrap_samples=0,
                    name="gi_bleed__ridge",
                ),
                pg.Analysis(
                    problem=prob,
                    covariates=covs,
                    estimator=pg.CoxRegression(variance=0.1),
                    split=pg.Split(test_fraction=0.25, folds=3),
                    bootstrap_samples=0,
                    name="gi_bleed__cox",
                ),
            ],
        )
        res = pg.run(study, cdm)
        assert not res.failures
        assert [d.analysis.name for d in res.developments] == [
            "gi_bleed__lasso",
            "gi_bleed__ridge",
            "gi_bleed__cox",
        ]
        # Verify exact metric parity with standalone pg.develop()
        dev_ridge = pg.develop(
            prob,
            cdm,
            covariates=covs,
            estimator=pg.LogisticRegression(penalty="ridge", variance=0.1),
            split=pg.Split(test_fraction=0.25, folds=3),
            bootstrap_samples=0,
        )
        auroc_study = res.developments[1].evaluation["test"].metric("auroc").value
        auroc_dev = dev_ridge.evaluation["test"].metric("auroc").value
        assert auroc_study is not None and auroc_dev is not None
        assert abs(auroc_study - auroc_dev) < 1e-10


class _SurvivalLinearWeightsNoBaselineFitted(FittedEstimator):
    """Custom survival fitted estimator exposing LinearWeights without a .baseline attribute."""

    def __init__(self, ids: NDArray[np.int64], weights: NDArray[np.float64]) -> None:
        self._ids = ids
        self._weights = weights

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        lp = np.asarray(features.to_csr() @ self._weights, dtype=np.float64).ravel()
        base = 1.0 - np.exp(-0.1 * np.exp(np.clip(lp, -20.0, 20.0)))
        if horizons is None:
            return base
        return np.column_stack(
            [1.0 - np.exp(-0.1 * (h / 365.0) * np.exp(np.clip(lp, -20.0, 20.0))) for h in horizons]
        )

    def linear_weights(self) -> LinearWeights:
        return LinearWeights(covariate_ids=self._ids, coefficients=self._weights, intercept=0.0)


@dataclass(frozen=True)
class _SurvivalLinearWeightsNoBaselineEstimator(Estimator):
    outcome_type = "survival"

    def fit(self, data: TrainingData) -> _SurvivalLinearWeightsNoBaselineFitted:
        ids = np.asarray(
            data.features.reference.column("covariate_id").to_numpy(),
            dtype=np.int64,
        )
        weights = np.full(len(ids), 0.05, dtype=np.float64)
        return _SurvivalLinearWeightsNoBaselineFitted(ids=ids, weights=weights)


def test_prepared_test_set_survival_linear_weights_without_baseline_falls_back() -> None:
    """Custom survival estimators exposing LinearWeights without .baseline fall back cleanly."""
    data = _synthetic_data_with_measurements(seed=19)
    part = pg.split(data, pg.Split(test_fraction=0.25, folds=2))
    with pg.prepare(data, part, preprocessing=()) as prep:
        model = pg.fit(_SurvivalLinearWeightsNoBaselineEstimator(), prep)
        pred_prep = pg.predict(model, prep)
    pred_ref = pg.predict(model, data, rows=part.test)
    np.testing.assert_allclose(pred_prep.risk, pred_ref.risk, atol=1e-12, rtol=1e-12)


def _synthetic_sparse_binary_data(
    seed: int = 41, *, repeated_persons: bool = False
) -> pg.PredictionData:
    """Build synthetic PredictionData with both dense and sparse (<10 nnz) binary covariates."""
    from datetime import date

    from prognos._data import Attrition, AttritionStep
    from prognos._db.population import SEX_CATEGORIES, population_schema
    from prognos._provenance import capture_provenance

    rng = np.random.default_rng(seed)
    n = 300
    n_dense = 8
    n_sparse = 12
    n_cols = n_dense + n_sparse
    rows_arr: list[int] = []
    cols_arr: list[int] = []
    vals_arr: list[float] = []
    z = np.zeros(n, dtype=np.float64)
    weights = rng.normal(0.0, 0.7, size=n_dense)
    for j in range(n_dense):
        present = np.flatnonzero(rng.random(n) < 0.35)
        for i in present.tolist():
            rows_arr.append(i)
            cols_arr.append(j)
            vals_arr.append(1.0)
        z[present] += weights[j]
    # Sparse features with 4..7 non-zeros each: survive RemoveRareCovariates(min_fraction=0.005)
    # but have strictly fewer than min_child_samples=10 non-zeros so feature_pre_filter matters.
    for s in range(n_sparse):
        col = n_dense + s
        count = 4 + (s % 4)
        chosen = rng.choice(n, size=count, replace=False)
        for i in sorted(chosen.tolist()):
            rows_arr.append(i)
            cols_arr.append(col)
            vals_arr.append(1.0)

    probs = 1.0 / (1.0 + np.exp(-(z - float(np.mean(z)))))
    outcome = rng.random(n) < probs
    cov_ids = [100 + j for j in range(n_cols)]
    ref = pa.table(
        {
            "covariate_id": pa.array(cov_ids, type=pa.int64()),
            "name": [f"f_{j}" for j in range(n_cols)],
            "analysis": ["bin"] * n_cols,
            "concept_id": pa.array(cov_ids, type=pa.int64()),
            "window_start": pa.array([-365] * n_cols, type=pa.int32()),
            "window_end": pa.array([-1] * n_cols, type=pa.int32()),
            "missing_means_zero": pa.array([True] * n_cols, type=pa.bool_()),
            "is_binary": pa.array([True] * n_cols, type=pa.bool_()),
        }
    )
    cov_table = pa.table(
        {
            "row_id": pa.array(rows_arr, type=pa.int32()),
            "covariate_id": pa.array([cov_ids[c] for c in cols_arr], type=pa.int64()),
            "value": pa.array(vals_arr, type=pa.float32()),
            "day_offset": pa.nulls(len(rows_arr), type=pa.int32()),
        }
    )
    cov_data = CovariateData._create(ref, n_rows=n, table=cov_table, all_cols_in_reference=True)
    person_ids = (
        np.repeat(np.arange(1000, 1000 + n // 2, dtype=np.int64), 2)
        if repeated_persons
        else np.arange(1000, 1000 + n, dtype=np.int64)
    )
    sex_dict = pa.DictionaryArray.from_arrays(
        pa.array(np.arange(n, dtype=np.int8) % 2, type=pa.int8()),
        pa.array(SEX_CATEGORIES, type=pa.string()),
    )
    pop = pa.table(
        [
            pa.array(np.arange(n, dtype=np.int32), type=pa.int32()),
            pa.array(person_ids, type=pa.int64()),
            pa.array([date(2020, 1, 1)] * n, type=pa.date32()),
            pa.array(outcome, type=pa.bool_()),
            pa.array([int(rng.integers(10, 360)) if y else None for y in outcome], type=pa.int32()),
            pa.array([365] * n, type=pa.int32()),
            pa.array([True] * n, type=pa.bool_()),
            pa.array([365] * n, type=pa.int32()),
            pa.array(rng.integers(30, 80, size=n, dtype=np.int16), type=pa.int16()),
            sex_dict,
            pa.nulls(n, type=pa.string()),
            pa.nulls(n, type=pa.string()),
        ],
        schema=population_schema(),
    )
    attrition = Attrition._create(
        (
            AttritionStep(
                step="target_cohort",
                description="Synthetic sparse binary cohort",
                entries=n,
                persons=int(np.unique(person_ids).size),
                outcomes=int(outcome.sum()),
                removed_entries=0,
                removed_persons=0,
            ),
        )
    )
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        name="synthetic_sparse_binary",
    )
    return pg.PredictionData._create(
        problem=problem,
        covariates=Covariates([Demographics()]),
        population=pop,
        attrition=attrition,
        covariate_data=cov_data,
        source=None,
        provenance=capture_provenance(
            spec_hash="synthetic_sparse_binary_hash", source=None, seed=seed
        ),
    )


def test_prepared_split_lightgbm_feature_pre_filter_parity() -> None:
    """PreparedSplit matches fit() for LightGBM when features have < min_child_samples nnz."""
    pytest.importorskip("lightgbm")
    data = _synthetic_sparse_binary_data(seed=41)
    part = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=42)

    est = pg.LightGBM(
        n_trees=15,
        num_leaves=15,
        learning_rate=0.1,
        reg_lambda=1.0,
        min_child_weight=1.0,
        bagging_folds=1,
        calibrate="none",
        colsample_bytree=0.5,
        min_child_samples=10,
    )
    direct = pg.fit(est, data, part, seed=42)
    with pg.prepare(data, part, for_estimator=est, seed=42) as prep:
        # Confirm sparse (< min_child_samples) features survived preprocessing into LightGBM.
        full_csr = prep.training.full_train.features.to_csr()
        col_nnz = np.diff(full_csr.tocsc().indptr)
        assert int(np.count_nonzero((col_nnz > 0) & (col_nnz < 10))) >= 6
        via_prep = pg.fit(est, prep)
        pred_prep = pg.predict(via_prep, prep)

    pred_direct = pg.predict(direct, data, rows=part.test)
    assert direct.cv_predictions is not None and via_prep.cv_predictions is not None
    np.testing.assert_allclose(
        via_prep.cv_predictions.risk, direct.cv_predictions.risk, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(pred_prep.risk, pred_direct.risk, atol=1e-12, rtol=1e-12)

    # Multi-candidate grid tuning min_child_samples also preserves exact parity.
    est_grid = pg.LightGBM(
        n_trees=15,
        num_leaves=15,
        learning_rate=0.1,
        reg_lambda=1.0,
        min_child_weight=1.0,
        bagging_folds=1,
        calibrate="none",
        colsample_bytree=0.5,
        min_child_samples=pg.Choice([10, 20]),
    )
    direct_grid = pg.fit(est_grid, data, part, seed=42)
    with pg.prepare(data, part, for_estimator=est_grid, seed=42) as prep:
        via_prep_grid = pg.fit(est_grid, prep)
        pred_prep_grid = pg.predict(via_prep_grid, prep)

    pred_direct_grid = pg.predict(direct_grid, data, rows=part.test)
    assert direct_grid.cv_predictions is not None and via_prep_grid.cv_predictions is not None
    np.testing.assert_allclose(
        via_prep_grid.cv_predictions.risk, direct_grid.cv_predictions.risk, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(pred_prep_grid.risk, pred_direct_grid.risk, atol=1e-12, rtol=1e-12)

    # SurvivalLightGBM also preserves exact parity on PreparedSplit.
    surv_est = pg.SurvivalLightGBM(
        method="cox",
        n_trees=10,
        num_leaves=15,
        learning_rate=0.1,
        reg_lambda=1.0,
        colsample_bytree=0.5,
        min_child_samples=10,
    )
    direct_surv = pg.fit(surv_est, data, part, horizons=[180, 365], seed=42)
    with pg.prepare(data, part, for_estimator=surv_est, seed=42) as prep:
        via_prep_surv = pg.fit(surv_est, prep, horizons=[180, 365])
        pred_prep_surv = pg.predict(via_prep_surv, prep)

    pred_direct_surv = pg.predict(direct_surv, data, rows=part.test)
    assert direct_surv.cv_predictions is not None and via_prep_surv.cv_predictions is not None
    np.testing.assert_allclose(
        via_prep_surv.cv_predictions.risk, direct_surv.cv_predictions.risk, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(pred_prep_surv.risk, pred_direct_surv.risk, atol=1e-12, rtol=1e-12)


def test_prepared_split_propagates_person_ids_to_folds_and_validation_splits() -> None:
    """PreparedSplit attaches aligned person_ids to fold TrainingData and validation splits."""
    data = _synthetic_sparse_binary_data(seed=53, repeated_persons=True)
    part = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=7)
    row_to_person = dict(
        zip(
            data.population.column("row_id").to_pylist(),
            data.population.column("person_id").to_pylist(),
            strict=True,
        )
    )
    with pg.prepare(data, part, preprocessing=(), seed=7) as prep:
        assert prep.training.full_train.person_ids is not None
        for fold in prep.training.folds:
            assert fold.train.person_ids is not None
            np.testing.assert_array_equal(fold.train.person_ids, fold.train_person_ids)
            split_td = fold.validation_split(0.2, 99)
            assert split_td.person_ids is not None
            expected_train_pids = np.array(
                [row_to_person[int(r)] for r in split_td.features.row_ids.tolist()],
                dtype=np.int64,
            )
            np.testing.assert_array_equal(split_td.person_ids, expected_train_pids)
            assert split_td.validation is not None
            assert split_td.validation.person_ids is not None
            expected_val_pids = np.array(
                [row_to_person[int(r)] for r in split_td.validation.features.row_ids.tolist()],
                dtype=np.int64,
            )
            np.testing.assert_array_equal(split_td.validation.person_ids, expected_val_pids)
            assert not (
                set(split_td.person_ids.tolist()) & set(split_td.validation.person_ids.tolist())
            )
