"""The Cyclops backend against R's Cyclops, on R's own preprocessed training data."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from prognos._backends.cyclops import fit_linear
from prognos._errors import DataError

pytest.importorskip("cyclops")
pytestmark = pytest.mark.cyclops

FIXTURES = Path(__file__).parent / "fixtures/eunomia-p1a"


def _column(name: str, column: str) -> NDArray[np.float64]:
    values: NDArray[np.float64] = (
        pq.read_table(FIXTURES / f"{name}.parquet").column(column).to_numpy()
    )
    return values


def _r_training_data() -> tuple[csr_matrix, NDArray[np.bool_], list[int], NDArray[np.float64]]:
    """R's training rows, its preprocessed covariates, and its coefficients."""
    population = pq.read_table(FIXTURES / "population_binary.parquet").to_pydict()
    split = dict(
        zip(
            _column("lasso_split", "rowId").tolist(),
            _column("lasso_split", "index").tolist(),
            strict=True,
        )
    )
    rows = sorted(r for r in population["rowId"] if split[r] > 0)
    outcome_by_row = dict(zip(population["rowId"], population["outcomeCount"], strict=True))
    outcome = np.array([outcome_by_row[r] > 0 for r in rows])

    reference = pq.read_table(FIXTURES / "lasso_cyclops_fixed_variance_coefficients.parquet")
    labels = reference.column("covariateId").to_pylist()
    r_coefficients = np.asarray(reference.column("coefficient").to_numpy(), dtype=np.float64)
    columns = [int(float(label)) for label in labels if label != "(Intercept)"]

    covariates = pq.read_table(FIXTURES / "lasso_train_covariates_preprocessed.parquet")
    row_index = {r: i for i, r in enumerate(rows)}
    column_index = {c: j for j, c in enumerate(columns)}
    i, j, v = [], [], []
    for row, covariate, value in zip(
        covariates.column("rowId").to_pylist(),
        covariates.column("covariateId").to_pylist(),
        covariates.column("covariateValue").to_pylist(),
        strict=True,
    ):
        if row in row_index and covariate in column_index:
            i.append(row_index[row])
            j.append(column_index[covariate])
            v.append(float(value))
    matrix = csr_matrix((v, (i, j)), shape=(len(rows), len(columns)))
    return matrix, outcome, columns, r_coefficients


def test_logistic_fit_at_fixed_variance_matches_r_cyclops() -> None:
    matrix, outcome, _, r_coefficients = _r_training_data()
    settings = json.loads((FIXTURES / "lasso_cyclops_fixed_variance_fit.json").read_text())
    variance = float(np.ravel(settings["variance"])[0])

    # Exact parity with R Cyclops 3.7 under the legacy gradient criterion.
    legacy = fit_linear(
        matrix,
        outcome,
        variance=variance,
        tolerance=2e-6,
        max_iterations=3000,
        threads=1,
        convergence="gradient",
    )
    ours_legacy = np.concatenate([[legacy.intercept], legacy.coefficients])
    assert np.max(np.abs(ours_legacy - r_coefficients)) < 1e-12
    assert int(np.sum(ours_legacy != 0)) == int(np.sum(r_coefficients != 0))

    # Default convergence="gap" (Cyclops 4 algorithm="auto") uses fewer iterations, merges
    # duplicate covariates onto one representative, and reaches an equal-or-better optimum.
    fitted = fit_linear(
        matrix, outcome, variance=variance, tolerance=1e-6, max_iterations=5000, threads=1
    )
    assert fitted.iterations < legacy.iterations
    assert fitted.intercept is not None
    assert abs(fitted.intercept - float(r_coefficients[0])) < 1e-4
    assert abs(fitted.log_likelihood - float(settings["logLikelihood"])) < 1e-3
    lam = float(np.sqrt(2.0 / variance))
    obj_default = fitted.log_likelihood - lam * float(np.sum(np.abs(fitted.coefficients)))
    obj_legacy = legacy.log_likelihood - lam * float(np.sum(np.abs(legacy.coefficients)))
    assert obj_default >= obj_legacy - 1e-7


def test_fit_does_not_depend_on_thread_count() -> None:
    matrix, outcome, _, _ = _r_training_data()
    one = fit_linear(matrix, outcome, variance=0.1, tolerance=1e-6, max_iterations=5000, threads=1)
    four = fit_linear(matrix, outcome, variance=0.1, tolerance=1e-6, max_iterations=5000, threads=4)
    assert np.array_equal(one.coefficients, four.coefficients)


def test_starting_from_a_previous_fit_reaches_the_same_likelihood() -> None:
    # With correlated covariates the lasso solution is nearly flat in some directions: a
    # warm start reaches the same likelihood at slightly different coefficients. That is why
    # the final model is always fitted from a cold start.
    matrix, outcome, _, _ = _r_training_data()
    cold = fit_linear(matrix, outcome, variance=0.05, tolerance=1e-6, max_iterations=5000)
    near = fit_linear(matrix, outcome, variance=0.04, tolerance=1e-6, max_iterations=5000)
    warm = fit_linear(
        matrix, outcome, variance=0.05, tolerance=1e-6, max_iterations=5000, start=near
    )
    assert abs(warm.log_likelihood - cold.log_likelihood) < 1e-5
    assert warm.iterations < cold.iterations


@pytest.mark.parametrize("variance", [0.0, -1.0, float("nan"), float("inf")])
def test_a_variance_that_is_not_positive_is_rejected(variance: float) -> None:
    matrix, outcome, _, _ = _r_training_data()
    with pytest.raises(DataError, match="variance"):
        fit_linear(matrix, outcome, variance=variance, tolerance=1e-6, max_iterations=5000)


def test_a_missing_covariate_value_is_rejected() -> None:
    matrix, outcome, _, _ = _r_training_data()
    broken = matrix.copy()
    broken.data[0] = np.nan
    with pytest.raises(DataError, match="missing or infinite"):
        fit_linear(broken, outcome, variance=0.1, tolerance=1e-6, max_iterations=5000)


def test_training_rows_without_outcomes_are_rejected() -> None:
    matrix, outcome, _, _ = _r_training_data()
    with pytest.raises(DataError, match="No row has the outcome"):
        fit_linear(
            matrix, np.zeros_like(outcome), variance=0.1, tolerance=1e-6, max_iterations=5000
        )


def test_predictions_on_the_test_rows_match_r() -> None:
    # R's coefficients come from its own search; here the fit is repeated at R's selected
    # variance, and the test rows are scaled with R's normalisation factors.
    matrix, outcome, columns, _ = _r_training_data()
    settings = json.loads((FIXTURES / "lasso_cyclops_fixed_variance_fit.json").read_text())
    variance = float(np.ravel(settings["variance"])[0])
    factors = pq.read_table(FIXTURES / "lasso_preprocess_norm_factors.parquet").to_pydict()
    scale = dict(zip(factors["covariateId"], factors["maxValue"], strict=True))
    raw = pq.read_table(FIXTURES / "covariates.parquet").to_pydict()
    predicted = pq.read_table(FIXTURES / "lasso_prediction_test.parquet").to_pydict()
    r_risks = np.array(predicted["value"])

    def _risks(fitted: object) -> NDArray[np.float64]:
        from prognos._backends.cyclops import LinearFit

        assert isinstance(fitted, LinearFit)
        assert fitted.intercept is not None
        weight = dict(zip(columns, fitted.coefficients.tolist(), strict=True))
        linear: dict[int, float] = {}
        for row, covariate, value in zip(
            raw["rowId"], raw["covariateId"], raw["covariateValue"], strict=True
        ):
            if covariate in weight:
                linear[row] = linear.get(row, 0.0) + weight[covariate] * value / scale.get(
                    covariate, 1.0
                )
        return np.array(
            [
                1 / (1 + np.exp(-(fitted.intercept + linear.get(row, 0.0))))
                for row in predicted["rowId"]
            ]
        )

    legacy = fit_linear(
        matrix,
        outcome,
        variance=variance,
        tolerance=2e-6,
        max_iterations=3000,
        convergence="gradient",
    )
    assert np.max(np.abs(_risks(legacy) - r_risks)) < 1e-12

    default = fit_linear(matrix, outcome, variance=variance, tolerance=1e-6, max_iterations=5000)
    assert np.max(np.abs(_risks(default) - r_risks)) < 1e-4


def test_column_chunks_cover_every_column_once_with_bounded_non_zeros() -> None:
    from prognos._backends.cyclops import column_chunks

    matrix, _, _, _ = _r_training_data()
    chunks = column_chunks(matrix, 500)
    assert chunks[0][0] == 0
    assert chunks[-1][1] == matrix.shape[1]
    assert all(a[1] == b[0] for a, b in itertools.pairwise(chunks))
    per_column = np.bincount(matrix.indices, minlength=matrix.shape[1])
    for first, last in chunks:
        assert last - first == 1 or per_column[first:last].sum() <= 500
    assert column_chunks(csr_matrix((3, 0)), 10) == []


def test_logistic_regression_is_loaded_by_column_chunks_with_the_same_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cyclops

    import prognos._backends.cyclops as backend

    matrix, outcome, _, _ = _r_training_data()
    # The reference: what fit_linear did before, one matrix through from_arrays.
    data = cyclops.CyclopsData.from_arrays(
        matrix,
        outcome.astype(np.float64),
        "lr",
        covariate_ids=list(range(1, matrix.shape[1] + 1)),
        add_intercept=True,
    )
    prior = cyclops.Prior("laplace", 0.1, exclude=[0])
    control = cyclops.Control(tolerance=1e-6, max_iterations=5000, threads=1, convergence="gap")
    result = cyclops.CyclopsModel(data, prior=prior, control=control).fit()
    by_id = dict(zip(result.covariate_ids.tolist(), result.coefficients.tolist(), strict=True))
    expected = np.array([by_id.get(i, 0.0) for i in range(matrix.shape[1] + 1)])

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("fit_linear loaded the whole matrix through from_arrays")

    monkeypatch.setattr(cyclops.CyclopsData, "from_arrays", refuse)
    monkeypatch.setattr(backend, "CHUNK_NON_ZEROS", 300)
    chunked = backend.load_by_column_chunks(cyclops, matrix, outcome, non_zeros=300)
    assert chunked.covariate_formats == data.covariate_formats
    fitted = fit_linear(matrix, outcome, variance=0.1, tolerance=1e-6, max_iterations=5000)
    ours = np.concatenate([[fitted.intercept], fitted.coefficients])
    assert np.array_equal(ours, expected)


def test_gap_solver_handles_collinear_cox_and_honors_tolerance() -> None:
    # Intercept-less Cox with nearly-complete one-hot indicator groups has a near-null
    # constant shift that stalls pure CCD; algorithm="auto" (via convergence="gap") breaks
    # it in a handful of Newton steps. Also verify tolerance is honoured directly.
    rng = np.random.default_rng(17)
    n = 2000
    age_band = rng.integers(0, 8, size=n)
    age_onehot = np.eye(8, dtype=np.float64)[age_band]
    age_onehot[rng.random(n) < 0.02, :] = 0.0  # rare band dropped -> nearly-complete sum
    extra = (rng.random((n, 10)) < 0.15).astype(np.float64)
    x_cox = csr_matrix(np.hstack([age_onehot, extra]))
    beta_true = np.array([0.4, 0.2, 0.0, -0.2, -0.4, -0.3, 0.1, 0.3] + [0.25] * 3 + [0.0] * 7)
    eta = x_cox @ beta_true
    event_time = np.ceil(200.0 * np.exp(-eta) * rng.weibull(1.4, n)).astype(np.int64)
    censor_time = rng.integers(1, 365, n, dtype=np.int64)
    days = np.minimum(event_time, censor_time).clip(1, None)
    y_cox = event_time <= censor_time

    variance = 0.05
    gap_fit = fit_linear(
        x_cox,
        y_cox,
        model="cox",
        days_at_risk=days,
        penalty="lasso",
        variance=variance,
        tolerance=1e-6,
        max_iterations=5000,
    )
    grad_fit = fit_linear(
        x_cox,
        y_cox,
        model="cox",
        days_at_risk=days,
        penalty="lasso",
        variance=variance,
        tolerance=2e-7,
        max_iterations=5000,
        convergence="gradient",
    )
    assert gap_fit.iterations < 50
    assert gap_fit.iterations < grad_fit.iterations
    lam = float(np.sqrt(2.0 / variance))
    pen_gap = gap_fit.log_likelihood - lam * float(np.sum(np.abs(gap_fit.coefficients)))
    pen_grad = grad_fit.log_likelihood - lam * float(np.sum(np.abs(grad_fit.coefficients)))
    assert pen_gap >= pen_grad - 1e-7

    # Tolerance sensitivity on ridge logistic regression: verify caller tolerance is honoured.
    matrix, outcome, _, _ = _r_training_data()
    ridge_var = 0.5
    loose = fit_linear(
        matrix, outcome, penalty="ridge", variance=ridge_var, tolerance=1e-2, max_iterations=5000
    )
    tight = fit_linear(
        matrix, outcome, penalty="ridge", variance=ridge_var, tolerance=1e-10, max_iterations=5000
    )

    def _ridge_kkt(fit: object) -> float:
        from prognos._backends.cyclops import LinearFit

        assert isinstance(fit, LinearFit)
        assert fit.intercept is not None
        lp = fit.intercept + matrix @ fit.coefficients
        prob = 1.0 / (1.0 + np.exp(-lp))
        g0 = float(np.sum(outcome.astype(np.float64) - prob))
        g = matrix.T @ (outcome.astype(np.float64) - prob) - fit.coefficients / ridge_var
        return max(abs(g0), float(np.max(np.abs(g))))

    assert _ridge_kkt(tight) < 1e-7
    assert _ridge_kkt(tight) < _ridge_kkt(loose)


def test_cyclops_fold_cache_warm_starts_and_parallel_folds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pyarrow as pa

    import prognos as pg
    import prognos._backends.cyclops as backend
    from prognos._data import PredictionData
    from prognos._fitting import Candidate, cross_validate, survival_log_likelihood

    rng = np.random.default_rng(19)
    n = 240
    row_ids = np.arange(n, dtype=np.int64)
    person_ids = np.arange(1, n + 1, dtype=np.int64)
    covs = (rng.random((n, 6)) < 0.35).astype(np.float64)
    beta = np.array([0.8, -0.6, 0.5, 0.0, -0.4, 0.3])
    logit = -1.1 + covs @ beta
    prob = 1.0 / (1.0 + np.exp(-logit))
    outcome = rng.random(n) < prob
    days = rng.integers(1, 365, size=n, dtype=np.int64)
    age = (30 + rng.integers(0, 45, size=n)).astype(np.int16)
    sex = rng.choice(["female", "male"], size=n)

    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        incomplete_follow_up="keep",
    )
    population = pa.table(
        {
            "row_id": pa.array(row_ids, pa.int64()),
            "person_id": pa.array(person_ids, pa.int64()),
            "index_date": pa.array(np.full(n, 18_500, dtype=np.int32), pa.int32()),
            "outcome": pa.array(outcome, pa.bool_()),
            "days_to_outcome": pa.array(np.where(outcome, days, 0).astype(np.int32), pa.int32()),
            "days_at_risk": pa.array(days, pa.int64()),
            "follow_up_complete": pa.array(np.ones(n, dtype=bool), pa.bool_()),
            "days_of_prior_observation": pa.array(np.full(n, 365, dtype=np.int32), pa.int32()),
            "age": pa.array(age, pa.int16()),
            "sex": pa.array(sex.tolist(), pa.string()),
            "race": pa.array(["unknown"] * n, pa.string()),
            "ethnicity": pa.array(["unknown"] * n, pa.string()),
        }
    )
    nz_r, nz_c = np.nonzero(covs)
    cov_table = pa.table(
        {
            "row_id": pa.array(nz_r.astype(np.int32), pa.int32()),
            "covariate_id": pa.array((1000 + nz_c).astype(np.int64), pa.int64()),
            "value": pa.array(np.ones(nz_r.size, dtype=np.float64), pa.float64()),
            "day_offset": pa.nulls(nz_r.size, pa.int32()),
        }
    )
    ref_table = pa.table(
        {
            "covariate_id": pa.array(range(1000, 1006), pa.int64()),
            "name": [f"c{i}" for i in range(6)],
            "analysis": ["ConditionOccurrence"] * 6,
            "concept_id": pa.array(range(100, 106), pa.int64()),
            "is_binary": [True] * 6,
            "missing_means_zero": [True] * 6,
            "unit_concept_id": pa.nulls(6, pa.int64()),
            "value_concept_id": pa.nulls(6, pa.int64()),
            "window_start": pa.nulls(6, pa.int32()),
            "window_end": pa.nulls(6, pa.int32()),
        }
    )
    data = PredictionData.from_arrow(
        problem,
        population=population,
        covariates=cov_table,
        covariate_reference=ref_table,
    )
    partition = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=0)

    load_calls = 0
    orig_load = backend.load_by_column_chunks

    def counting_load(*args: object, **kwargs: object) -> object:
        nonlocal load_calls
        load_calls += 1
        return orig_load(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(backend, "load_by_column_chunks", counting_load)

    for est in (
        pg.LogisticRegression(variance=pg.Choice((0.05, 0.2, 1.0))),
        pg.CoxRegression(variance=pg.Choice((0.05, 0.2, 1.0))),
    ):
        load_calls = 0
        m1 = pg.fit(est, data, partition, seed=0, threads=1)
        # 3 folds (once per fold instead of 3x3) + 1 final fit = 4 loads instead of 10.
        assert load_calls == 4
        assert getattr(backend._CYCLOPS_CACHE, "entries", None) is None

        load_calls = 0
        m3 = pg.fit(est, data, partition, seed=0, threads=3)
        assert load_calls == 4
        assert getattr(backend._CYCLOPS_CACHE, "entries", None) is None

        assert m1.tuning is not None and m3.tuning is not None
        assert m1.tuning.column("score").to_pylist() == pytest.approx(
            m3.tuning.column("score").to_pylist(), abs=1e-12
        )
        assert m1.tuning.column("selected").to_pylist() == m3.tuning.column("selected").to_pylist()
        assert m1.importance == m3.importance
        p1 = pg.predict(m1, data, rows=partition.test).to_arrow()
        p3 = pg.predict(m3, data, rows=partition.test).to_arrow()
        for col in p1.column_names:
            if col.startswith("risk"):
                assert np.array_equal(p1.column(col).to_numpy(), p3.column(col).to_numpy())

    # Recovery after a failing candidate inside cyclops_fold_cache (e.g. max_iterations=1).
    from prognos.extend import Features

    feat = Features.from_csr(csr_matrix(covs), ref_table, row_ids=row_ids)
    folds = [np.arange(0, n // 2, dtype=np.int64), np.arange(n // 2, n, dtype=np.int64)]
    opts = [
        Candidate(pg.CoxRegression(penalty="ridge", variance=0.05, max_iterations=1), {"v": 0.05}),
        Candidate(pg.CoxRegression(penalty="ridge", variance=0.2, max_iterations=5000), {"v": 0.2}),
    ]
    cv_fail_recover = cross_validate(
        opts,
        (),
        feat,
        outcome,
        days,
        person_ids,
        folds,
        scorer=survival_log_likelihood,
        seed=0,
        threads=1,
        horizons=[180],
    )
    assert cv_fail_recover.scores[0] == -np.inf
    assert np.isfinite(cv_fail_recover.scores[1]) and cv_fail_recover.selected == 1
    assert getattr(backend._CYCLOPS_CACHE, "entries", None) is None


def test_null_model_variance_exact_kkt_threshold_for_logistic_and_cox() -> None:
    from prognos._backends.cyclops import null_model_variance

    rng = np.random.default_rng(42)
    n, p = 320, 20
    matrix = csr_matrix((rng.random((n, p)) < 0.2).astype(np.float64))
    outcome = rng.random(n) < 0.22
    days = rng.integers(1, 366, size=n, dtype=np.int64)

    v_null_lr = null_model_variance(matrix, outcome, model="lr")
    assert v_null_lr is not None and v_null_lr > 0.0
    below_lr = fit_linear(
        matrix,
        outcome,
        model="lr",
        penalty="lasso",
        variance=0.99 * v_null_lr,
        tolerance=1e-9,
        max_iterations=5000,
    )
    above_lr = fit_linear(
        matrix,
        outcome,
        model="lr",
        penalty="lasso",
        variance=1.01 * v_null_lr,
        tolerance=1e-9,
        max_iterations=5000,
    )
    assert int(np.count_nonzero(below_lr.coefficients)) == 0
    assert int(np.count_nonzero(above_lr.coefficients)) >= 1

    v_null_cox = null_model_variance(matrix, outcome, model="cox", days_at_risk=days)
    assert v_null_cox is not None and v_null_cox > 0.0
    below_cox = fit_linear(
        matrix,
        outcome,
        model="cox",
        days_at_risk=days,
        penalty="lasso",
        variance=0.99 * v_null_cox,
        tolerance=1e-9,
        max_iterations=5000,
    )
    above_cox = fit_linear(
        matrix,
        outcome,
        model="cox",
        days_at_risk=days,
        penalty="lasso",
        variance=1.01 * v_null_cox,
        tolerance=1e-9,
        max_iterations=5000,
    )
    assert int(np.count_nonzero(below_cox.coefficients)) == 0
    assert int(np.count_nonzero(above_cox.coefficients)) >= 1


def test_adaptive_variance_search_threads_and_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pyarrow as pa

    import prognos as pg
    import prognos._backends.cyclops as backend
    from prognos._data import PredictionData

    rng = np.random.default_rng(123)
    n, p = 360, 12
    row_ids = np.arange(n, dtype=np.int64)
    person_ids = np.arange(1, n + 1, dtype=np.int64)
    covs = (rng.random((n, p)) < 0.25).astype(np.float64)
    beta = np.array([0.9, -0.7, 0.5, -0.4] + [0.0] * (p - 4))
    logit = -1.2 + covs @ beta
    prob = 1.0 / (1.0 + np.exp(-logit))
    outcome = rng.random(n) < prob
    days = rng.integers(5, 365, size=n, dtype=np.int64)
    age = (35 + rng.integers(0, 40, size=n)).astype(np.int16)
    sex = rng.choice(["female", "male"], size=n)

    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        incomplete_follow_up="keep",
    )
    population = pa.table(
        {
            "row_id": pa.array(row_ids, pa.int64()),
            "person_id": pa.array(person_ids, pa.int64()),
            "index_date": pa.array(np.full(n, 18_500, dtype=np.int32), pa.int32()),
            "outcome": pa.array(outcome, pa.bool_()),
            "days_to_outcome": pa.array(np.where(outcome, days, 0).astype(np.int32), pa.int32()),
            "days_at_risk": pa.array(days, pa.int64()),
            "follow_up_complete": pa.array(np.ones(n, dtype=bool), pa.bool_()),
            "days_of_prior_observation": pa.array(np.full(n, 365, dtype=np.int32), pa.int32()),
            "age": pa.array(age, pa.int16()),
            "sex": pa.array(sex.tolist(), pa.string()),
            "race": pa.array(["unknown"] * n, pa.string()),
            "ethnicity": pa.array(["unknown"] * n, pa.string()),
        }
    )
    nz_r, nz_c = np.nonzero(covs)
    cov_table = pa.table(
        {
            "row_id": pa.array(nz_r.astype(np.int32), pa.int32()),
            "covariate_id": pa.array((1000 + nz_c).astype(np.int64), pa.int64()),
            "value": pa.array(np.ones(nz_r.size, dtype=np.float64), pa.float64()),
            "day_offset": pa.nulls(nz_r.size, pa.int32()),
        }
    )
    ref_table = pa.table(
        {
            "covariate_id": pa.array(range(1000, 1000 + p), pa.int64()),
            "name": [f"c{i}" for i in range(p)],
            "analysis": ["ConditionOccurrence"] * p,
            "concept_id": pa.array(range(100, 100 + p), pa.int64()),
            "is_binary": [True] * p,
            "missing_means_zero": [True] * p,
            "unit_concept_id": pa.nulls(p, pa.int64()),
            "value_concept_id": pa.nulls(p, pa.int64()),
            "window_start": pa.nulls(p, pa.int32()),
            "window_end": pa.nulls(p, pa.int32()),
        }
    )
    data = PredictionData.from_arrow(
        problem, population=population, covariates=cov_table, covariate_reference=ref_table
    )
    partition = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=0)

    # 1. Logistic LASSO/Ridge and Cox LASSO adaptive search + grid still tries 10 points.
    load_calls = 0
    orig_load = backend.load_by_column_chunks

    def count_load(*args: object, **kwargs: object) -> object:
        nonlocal load_calls
        load_calls += 1
        return orig_load(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(backend, "load_by_column_chunks", count_load)

    for est in (
        pg.LogisticRegression(penalty="lasso"),
        pg.LogisticRegression(penalty="ridge"),
        pg.CoxRegression(penalty="lasso"),
    ):
        load_calls = 0
        m1 = pg.fit(est, data, partition, seed=0, threads=1)
        assert load_calls == 4  # 3 cached fold loads + 1 final cold fit
        assert m1.tuning is not None
        assert 2 <= m1.tuning.num_rows <= 15

        load_calls = 0
        m2 = pg.fit(est, data, partition, seed=0, threads=2)
        assert load_calls == 4
        assert m2.tuning is not None
        assert m2.tuning.column("score").to_pylist() == pytest.approx(
            m1.tuning.column("score").to_pylist(), abs=1e-12
        )
        assert m2.estimator == m1.estimator
        assert m2.importance == m1.importance

    grid_model = pg.fit(
        pg.LogisticRegression(penalty="lasso"),
        data,
        partition,
        tuning=pg.Tuning(strategy="grid", candidates=10),
        seed=0,
        threads=2,
    )
    assert grid_model.tuning is not None and grid_model.tuning.num_rows == 10

    # 2. Non-auto metrics (auroc, c_index) run through adaptive search cleanly.
    auroc_model = pg.fit(
        pg.LogisticRegression(penalty="lasso"),
        data,
        partition,
        tuning=pg.Tuning(metric="auroc"),
        seed=0,
    )
    cindex_model = pg.fit(
        pg.CoxRegression(penalty="lasso"),
        data,
        partition,
        tuning=pg.Tuning(metric="c_index"),
        seed=0,
    )
    assert auroc_model.tuning is not None and auroc_model.tuning.num_rows >= 2
    assert cindex_model.tuning is not None and cindex_model.tuning.num_rows >= 2

    # 3. Null-model plateau escape on pure-noise covariates where v_null > low.
    noise_covs = (rng.random((n, 4)) < 0.05).astype(np.float64)
    nr, nc = np.nonzero(noise_covs)
    noise_data = PredictionData.from_arrow(
        problem,
        population=population,
        covariates=pa.table(
            {
                "row_id": pa.array(nr.astype(np.int32), pa.int32()),
                "covariate_id": pa.array((2000 + nc).astype(np.int64), pa.int64()),
                "value": pa.array(np.ones(nr.size, dtype=np.float64), pa.float64()),
                "day_offset": pa.nulls(nr.size, pa.int32()),
            }
        ),
        covariate_reference=pa.table(
            {
                "covariate_id": pa.array(range(2000, 2004), pa.int64()),
                "name": [f"n{i}" for i in range(4)],
                "analysis": ["ConditionOccurrence"] * 4,
                "concept_id": pa.array(range(200, 204), pa.int64()),
                "is_binary": [True] * 4,
                "missing_means_zero": [True] * 4,
                "unit_concept_id": pa.nulls(4, pa.int64()),
                "value_concept_id": pa.nulls(4, pa.int64()),
                "window_start": pa.nulls(4, pa.int32()),
                "window_end": pa.nulls(4, pa.int32()),
            }
        ),
    )
    noise_part = pg.split(noise_data, pg.Split(test_fraction=0.25, folds=3), seed=0)
    noise_model = pg.fit(
        pg.LogisticRegression(penalty="lasso", variance=pg.LogUniform(0.001, 50.0)),
        noise_data,
        noise_part,
        seed=0,
    )
    assert isinstance(noise_model.estimator, pg.LogisticRegression)
    assert isinstance(noise_model.estimator.variance, float)
    assert 0.001 <= noise_model.estimator.variance <= 50.0


def test_load_by_column_chunks_multi_chunk_matches_single_chunk_lr_and_cox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import prognos._backends.cyclops as cyclops_backend

    rng = np.random.default_rng(11)
    n_rows, n_cols = 120, 30
    mat = csr_matrix((rng.random((n_rows, n_cols)) < 0.25).astype(np.float64))
    # Leave an empty column (col 5) and an empty row (row 0) to test chunk boundary edge cases.
    dense = mat.toarray()
    dense[0, :] = 0.0
    dense[:, 5] = 0.0
    mat = csr_matrix(dense)
    outcome = (rng.random(n_rows) < 0.3).astype(np.bool_)
    outcome[1] = True
    days = rng.integers(1, 365, size=n_rows, dtype=np.int64)

    monkeypatch.setattr(cyclops_backend, "_supports_fast_csr", lambda _d: False)
    monkeypatch.setattr(cyclops_backend, "CHUNK_NON_ZEROS", 10_000_000)
    lr_single = fit_linear(
        mat, outcome, model="lr", penalty="lasso", variance=0.2, tolerance=1e-6, max_iterations=1000
    )
    cox_single = fit_linear(
        mat,
        outcome,
        model="cox",
        days_at_risk=days,
        penalty="lasso",
        variance=0.2,
        tolerance=1e-6,
        max_iterations=1000,
    )

    monkeypatch.setattr(cyclops_backend, "CHUNK_NON_ZEROS", 40)
    lr_multi = fit_linear(
        mat, outcome, model="lr", penalty="lasso", variance=0.2, tolerance=1e-6, max_iterations=1000
    )
    cox_multi = fit_linear(
        mat,
        outcome,
        model="cox",
        days_at_risk=days,
        penalty="lasso",
        variance=0.2,
        tolerance=1e-6,
        max_iterations=1000,
    )

    assert lr_multi.intercept == pytest.approx(lr_single.intercept, abs=1e-12)
    np.testing.assert_allclose(lr_multi.coefficients, lr_single.coefficients, atol=1e-12)
    assert lr_multi.log_likelihood == pytest.approx(lr_single.log_likelihood, abs=1e-12)

    np.testing.assert_allclose(cox_multi.coefficients, cox_single.coefficients, atol=1e-12)
    assert cox_multi.log_likelihood == pytest.approx(cox_single.log_likelihood, abs=1e-12)


def test_fast_csr_matches_legacy_chunked_fallback_lr_and_cox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cyclops

    import prognos._backends.cyclops as backend

    rng = np.random.default_rng(31)
    n_rows, n_cols = 140, 24

    # Mixed binary (empty cols 3 & 18, empty row 0, explicit stored 0.0 in binary col 2) + numeric.
    dense = np.zeros((n_rows, n_cols), dtype=np.float64)
    for j in range(n_cols):
        if j in (3, 18):
            continue
        if j < 15:
            dense[:, j] = (rng.random(n_rows) < 0.25).astype(np.float64)
        else:
            vals = rng.normal(0.5, 1.2, size=n_rows)
            vals[rng.random(n_rows) < 0.7] = 0.0
            dense[:, j] = vals
    dense[0, :] = 0.0

    mixed_f64 = csr_matrix(dense)
    lil = mixed_f64.tolil()
    lil[5, 2] = 1.0
    mixed_with_explicit_zero = lil.tocsr()
    zero_pos = int(
        np.flatnonzero(
            mixed_with_explicit_zero.indices[
                mixed_with_explicit_zero.indptr[5] : mixed_with_explicit_zero.indptr[6]
            ]
            == 2
        )[0]
    )
    mixed_with_explicit_zero.data[mixed_with_explicit_zero.indptr[5] + zero_pos] = 0.0

    mixed_ro = mixed_with_explicit_zero.copy()
    for arr in (mixed_ro.data, mixed_ro.indices, mixed_ro.indptr):
        arr.flags.writeable = False
    mixed_f32 = mixed_with_explicit_zero.astype(np.float32)

    pure_bin = csr_matrix((rng.random((n_rows, n_cols)) < 0.2).astype(np.float64))

    outcome = (rng.random(n_rows) < 0.3).astype(np.bool_)
    outcome[1] = True
    days_tied = rng.integers(1, 25, size=n_rows, dtype=np.int64) * 10
    order = np.lexsort((outcome, -days_tied))
    days_sorted = days_tied[order]
    outcome_sorted = outcome[order]

    cases = [
        ("mixed_explicit_zero", mixed_with_explicit_zero, outcome, days_tied),
        ("mixed_readonly", mixed_ro, outcome, days_tied),
        ("mixed_float32", mixed_f32, outcome, days_tied),
        ("pure_binary", pure_bin, outcome, days_tied),
        ("already_sorted_cox", pure_bin[order].tocsr(), outcome_sorted, days_sorted),
    ]

    for name, mat, y_case, d_case in cases:
        monkeypatch.setattr(backend, "_supports_fast_csr", lambda _d: True)
        fast_lr_data = backend.load_by_column_chunks(
            cyclops,
            mat,
            y_case,
            model="lr",
            is_indicator=None,
            all_ones=(name == "pure_binary"),
        )
        fast_cox_data = backend.load_by_column_chunks(
            cyclops,
            mat,
            y_case,
            model="cox",
            days_at_risk=d_case,
            is_indicator=None,
            all_ones=(name == "pure_binary"),
        )
        fast_lr_fit = fit_linear(
            mat,
            y_case,
            model="lr",
            penalty="lasso",
            variance=0.15,
            tolerance=1e-7,
            max_iterations=2000,
        )
        fast_cox_fit = fit_linear(
            mat,
            y_case,
            model="cox",
            days_at_risk=d_case,
            penalty="lasso",
            variance=0.15,
            tolerance=1e-7,
            max_iterations=2000,
        )

        monkeypatch.setattr(backend, "_supports_fast_csr", lambda _d: False)
        monkeypatch.setattr(backend, "CHUNK_NON_ZEROS", 120)
        mat_f64 = mat.astype(np.float64)
        leg_lr_data = backend.load_by_column_chunks(
            cyclops, mat_f64, y_case, model="lr", non_zeros=120
        )
        leg_cox_data = backend.load_by_column_chunks(
            cyclops, mat_f64, y_case, model="cox", days_at_risk=d_case, non_zeros=120
        )
        leg_lr_fit = fit_linear(
            mat_f64,
            y_case,
            model="lr",
            penalty="lasso",
            variance=0.15,
            tolerance=1e-7,
            max_iterations=2000,
        )
        leg_cox_fit = fit_linear(
            mat_f64,
            y_case,
            model="cox",
            days_at_risk=d_case,
            penalty="lasso",
            variance=0.15,
            tolerance=1e-7,
            max_iterations=2000,
        )

        assert fast_lr_data.covariate_formats == leg_lr_data.covariate_formats, name
        assert fast_cox_data.covariate_formats == leg_cox_data.covariate_formats, name
        atol = 1e-6 if mat.dtype == np.float32 else 1e-12
        assert fast_lr_fit.intercept == pytest.approx(leg_lr_fit.intercept, abs=atol), name
        np.testing.assert_allclose(fast_lr_fit.coefficients, leg_lr_fit.coefficients, atol=atol)
        assert fast_lr_fit.log_likelihood == pytest.approx(leg_lr_fit.log_likelihood, abs=atol), (
            name
        )
        np.testing.assert_allclose(fast_cox_fit.coefficients, leg_cox_fit.coefficients, atol=atol)
        assert fast_cox_fit.log_likelihood == pytest.approx(leg_cox_fit.log_likelihood, abs=atol), (
            name
        )
        if mat.dtype == np.float64:
            assert fast_lr_fit.iterations == leg_lr_fit.iterations, name
            assert fast_cox_fit.iterations == leg_cox_fit.iterations, name


@pytest.mark.cyclops
def test_preload_cyclops_training_releases_csr_and_matches_direct_fit() -> None:
    """preload_cyclops_training drops the Python CSR before fit() and matches direct fits."""
    import sys

    import pyarrow as pa
    from scipy.sparse import csr_matrix

    import prognos as pg
    from prognos._fitting import fit_preloaded, preload_cyclops_training
    from prognos.extend import Features, TrainingData

    rng = np.random.default_rng(77)
    n_rows, n_cols = 300, 20
    dense = (rng.random((n_rows, n_cols)) < 0.25).astype(np.float32)
    dense[:, 0] = rng.uniform(0.5, 3.0, size=n_rows).astype(np.float32)
    y = rng.random(n_rows) < (1.0 / (1.0 + np.exp(-(dense[:, 0] * 0.6 + dense[:, 1] - 1.5))))
    days = rng.integers(10, 365, size=n_rows, dtype=np.int64)
    ref = pa.table(
        {
            "covariate_id": pa.array(np.arange(1, n_cols + 1, dtype=np.int64)),
            "name": pa.array([f"c_{i}" for i in range(n_cols)]),
            "analysis": pa.array(["sim"] * n_cols),
            "concept_id": pa.array(np.arange(1, n_cols + 1, dtype=np.int64)),
            "window_start": pa.array(np.full(n_cols, -365, dtype=np.int32)),
            "window_end": pa.array(np.full(n_cols, -1, dtype=np.int32)),
            "is_binary": pa.array([i != 0 for i in range(n_cols)]),
            "missing_means_zero": pa.array([True] * n_cols),
            "unit_concept_id": pa.nulls(n_cols, type=pa.int64()),
            "value_concept_id": pa.nulls(n_cols, type=pa.int64()),
        }
    )

    for est in (
        pg.LogisticRegression(penalty="lasso", variance=0.1),
        pg.CoxRegression(penalty="lasso", variance=0.1),
    ):
        feats_direct = Features.from_csr(csr_matrix(dense), ref)
        td_direct = TrainingData(
            features=feats_direct,
            outcome=y,
            days_at_risk=days,
            validation=None,
            seed=0,
            threads=1,
        )
        direct = est.fit(td_direct)

        feats_pre = Features.from_csr(csr_matrix(dense), ref)
        raw_data_arr = feats_pre._data
        rc_with_features = sys.getrefcount(raw_data_arr)
        td_pre = TrainingData(
            features=feats_pre,
            outcome=y,
            days_at_risk=days,
            validation=None,
            seed=0,
            threads=1,
        )
        del feats_pre
        cache, td_pre = preload_cyclops_training(est, td_pre)
        assert cache
        assert td_pre.features.to_csr().nnz == 0
        # Original Features and its CSR data array were released immediately on rebinding td_pre.
        assert sys.getrefcount(raw_data_arr) == rc_with_features - 1
        preloaded = fit_preloaded(est, td_pre, cache)
        assert preloaded.importance() == direct.importance()


@pytest.mark.cyclops
def test_parquet_to_cyclops_streaming_single_and_multi_band_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parquet->Cyclops streaming matches in-memory CSR for logistic & Cox (1 and N bands)."""
    from datetime import date

    import pyarrow as pa
    import pyarrow.parquet as pq

    import prognos as pg
    import prognos._backends.cyclops as cyc_mod
    from prognos._data import Attrition, AttritionStep, CovariateData, PredictionData
    from prognos._db.covariates import covariates_schema, reference_schema
    from prognos._db.population import SEX_CATEGORIES, population_schema
    from prognos._provenance import capture_provenance

    rng = np.random.default_rng(2026)
    n_rows, n_cols = 400, 35
    cov_ids = np.arange(101, 101 + n_cols, dtype=np.int64)
    is_binary = (np.arange(n_cols) % 4) != 0
    # Make column 0 very rare so RemoveRareCovariates drops it; leave others active.
    raw_r: list[int] = []
    raw_c: list[int] = []
    raw_v: list[float] = []
    for r in range(n_rows):
        for j in range(n_cols):
            prob = 0.002 if j == 0 else (0.35 if j < 10 else 0.15)
            if rng.random() < prob:
                cid = int(cov_ids[j])
                if is_binary[j]:
                    raw_r.append(r)
                    raw_c.append(cid)
                    raw_v.append(1.0)
                    # Inject occasional duplicate binary records across rows/batches
                    if rng.random() < 0.15:
                        raw_r.append(r)
                        raw_c.append(cid)
                        raw_v.append(1.0)
                else:
                    val = float(rng.uniform(0.5, 8.0))
                    raw_r.append(r)
                    raw_c.append(cid)
                    raw_v.append(val)
                    # Inject duplicate numeric records (canonical rule: sum) and explicit 0.0
                    if rng.random() < 0.2:
                        raw_r.append(r)
                        raw_c.append(cid)
                        raw_v.append(float(rng.uniform(0.1, 2.0)))
                    elif rng.random() < 0.1:
                        raw_r.append(r)
                        raw_c.append(cid)
                        raw_v.append(0.0)

    order = np.lexsort((np.asarray(raw_c, dtype=np.int64), np.asarray(raw_r, dtype=np.int32)))
    cov_tbl = pa.table(
        {
            "row_id": pa.array(np.asarray(raw_r, dtype=np.int32)[order], type=pa.int32()),
            "covariate_id": pa.array(np.asarray(raw_c, dtype=np.int64)[order], type=pa.int64()),
            "value": pa.array(np.asarray(raw_v, dtype=np.float64)[order], type=pa.float64()),
            "day_offset": pa.nulls(len(raw_r), type=pa.int32()),
        },
        schema=covariates_schema(),
    )
    pq_path = tmp_path / "sorted_covs.parquet"
    pq.write_table(cov_tbl, pq_path, row_group_size=120)

    ref_tbl = pa.table(
        {
            "covariate_id": pa.array(cov_ids, type=pa.int64()),
            "name": pa.array([f"c_{i}" for i in range(n_cols)], type=pa.string()),
            "analysis": pa.array(["bin" if b else "num" for b in is_binary], type=pa.string()),
            "concept_id": pa.array(cov_ids, type=pa.int64()),
            "window_start": pa.array(np.full(n_cols, -365, dtype=np.int32), type=pa.int32()),
            "window_end": pa.array(np.full(n_cols, -1, dtype=np.int32), type=pa.int32()),
            "is_binary": pa.array(is_binary, type=pa.bool_()),
            "missing_means_zero": pa.array(np.ones(n_cols, dtype=np.bool_), type=pa.bool_()),
            "unit_concept_id": pa.nulls(n_cols, type=pa.int64()),
            "value_concept_id": pa.nulls(n_cols, type=pa.int64()),
        },
        schema=reference_schema(),
    )

    eta = np.zeros(n_rows, dtype=np.float64)
    for r, c, v in zip(raw_r, raw_c, raw_v, strict=True):
        if c in (102, 105):
            eta[r] += 0.5 * min(v, 3.0)
        elif c in (103, 108):
            eta[r] -= 0.4 * min(v, 3.0)
    outcome = rng.random(n_rows) < (1.0 / (1.0 + np.exp(-(eta - 1.2))))
    follow_up = rng.integers(30, 366, size=n_rows, dtype=np.int32)
    days_to_out = np.where(outcome, rng.integers(1, follow_up, dtype=np.int32), 0)
    days_at_risk = np.where(outcome, days_to_out, follow_up).astype(np.int32)
    epoch = (date(2020, 1, 1) - date(1970, 1, 1)).days
    pop_tbl = pa.table(
        {
            "row_id": pa.array(np.arange(n_rows, dtype=np.int32), type=pa.int32()),
            "person_id": pa.array(np.arange(1, n_rows + 1, dtype=np.int64), type=pa.int64()),
            "index_date": pa.array(np.full(n_rows, epoch, dtype=np.int32), type=pa.date32()),
            "outcome": pa.array(outcome, type=pa.bool_()),
            "days_to_outcome": pa.array(days_to_out, mask=~outcome, type=pa.int32()),
            "days_at_risk": pa.array(days_at_risk, type=pa.int32()),
            "follow_up_complete": pa.array(np.ones(n_rows, dtype=np.bool_), type=pa.bool_()),
            "days_of_prior_observation": pa.array(
                np.full(n_rows, 730, dtype=np.int32), type=pa.int32()
            ),
            "age": pa.array(rng.integers(30, 80, size=n_rows, dtype=np.int16), type=pa.int16()),
            "sex": pa.DictionaryArray.from_arrays(
                pa.array(rng.integers(0, 2, size=n_rows, dtype=np.int8), type=pa.int8()),
                pa.array(SEX_CATEGORIES, type=pa.string()),
            ),
            "race": pa.nulls(n_rows, type=pa.string()),
            "ethnicity": pa.nulls(n_rows, type=pa.string()),
        },
        schema=population_schema(),
    )
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(2), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    attrition = Attrition._create(
        (
            AttritionStep(
                step="supplied",
                description="test",
                entries=n_rows,
                persons=n_rows,
                outcomes=int(outcome.sum()),
                removed_entries=0,
                removed_persons=0,
            ),
        )
    )
    prov = capture_provenance(spec_hash="stream-test", source=None, seed=0)
    in_mem = PredictionData._create(
        problem=problem,
        covariates=pg.Covariates(()),
        population=pop_tbl,
        attrition=attrition,
        covariate_data=CovariateData._create(
            ref_tbl, n_rows=n_rows, table=cov_tbl, all_cols_in_reference=True
        ),
        source=None,
        provenance=prov,
    )
    disk = PredictionData._create(
        problem=problem,
        covariates=pg.Covariates(()),
        population=pop_tbl,
        attrition=attrition,
        covariate_data=CovariateData._create(
            ref_tbl, n_rows=n_rows, path=pq_path, all_cols_in_reference=True
        ),
        source=None,
        provenance=prov,
    )
    part = pg.split(in_mem, pg.Split(test_fraction=0.25, folds=3), seed=7)

    # Verify parallel Rust Parquet covariate_summary matches in-memory across row-group seams.
    sum_mem = in_mem.covariate_summary()
    sum_disk = disk.covariate_summary()
    assert sum_disk.column("covariate_id").to_pylist() == sum_mem.column("covariate_id").to_pylist()
    for col_name in ("count", "mean", "sd", "count_outcome", "mean_outcome", "sd_outcome"):
        np.testing.assert_allclose(
            np.asarray(sum_disk.column(col_name), dtype=np.float64),
            np.asarray(sum_mem.column(col_name), dtype=np.float64),
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        )

    # Test both single-band (in-memory CSC) and multi-band (disk spill, ~6 bands) + small batches
    # that split duplicate rows across Parquet batch boundaries.
    orig_preload = cyc_mod.preload_cyclops_from_parquet
    for target_band_nnz in (1_000_000, 350):
        stream_hits = 0

        def _wrapped_preload(
            *args: object, _band: int = target_band_nnz, **kwargs: object
        ) -> cyc_mod.ParquetPreloadResult | None:
            nonlocal stream_hits
            kwargs["target_band_nnz"] = _band
            kwargs["batch_rows"] = 100
            res = orig_preload(*args, **kwargs)  # type: ignore[arg-type]
            if res is not None:
                stream_hits += 1
            return res

        monkeypatch.setattr(cyc_mod, "preload_cyclops_from_parquet", _wrapped_preload)
        monkeypatch.setattr(
            pg._fitting,  # type: ignore[attr-defined]
            "preload_cyclops_from_parquet",
            _wrapped_preload,
        )
        monkeypatch.setattr(
            pg._model,  # type: ignore[attr-defined]
            "preload_cyclops_from_parquet",
            _wrapped_preload,
        )

        for est in (
            pg.LogisticRegression(penalty="lasso", variance=0.05),
            pg.LogisticRegression(penalty="lasso"),
            pg.CoxRegression(penalty="lasso", variance=0.05),
            pg.CoxRegression(penalty="lasso"),
        ):
            stream_hits = 0
            plp_prep = pg.preprocessing.plp()
            m_mem = pg.fit(est, in_mem, part, preprocessing=plp_prep, seed=11, threads=1)
            m_disk = pg.fit(est, disk, part, preprocessing=plp_prep, seed=11, threads=1)
            assert stream_hits >= 4, (est, target_band_nnz, stream_hits)
            t_mem = pg.predict(m_mem, in_mem, rows=part.test).to_arrow()
            t_disk = pg.predict(m_disk, disk, rows=part.test).to_arrow()
            risk_cols = [c for c in t_mem.column_names if c.startswith("risk")]
            assert risk_cols
            for rc in risk_cols:
                r_mem = np.asarray(t_mem.column(rc), dtype=np.float64)
                r_disk = np.asarray(t_disk.column(rc), dtype=np.float64)
                np.testing.assert_allclose(r_disk, r_mem, rtol=1e-6, atol=1e-6)
            # Verify fitted preprocessing, selected variance, intercept, and coefficients match.
            assert m_disk.importance is not None and m_mem.importance is not None
            assert (
                m_disk.importance.column("covariate_id").to_pylist()
                == m_mem.importance.column("covariate_id").to_pylist()
            )
            np.testing.assert_allclose(
                np.asarray(m_disk.importance.column("value"), dtype=np.float64),
                np.asarray(m_mem.importance.column("value"), dtype=np.float64),
                rtol=1e-5,
                atol=1e-6,
            )
            if m_mem.intercept is not None:
                assert m_disk.intercept is not None
                np.testing.assert_allclose(m_disk.intercept, m_mem.intercept, rtol=1e-6, atol=1e-6)
            # Also verify streaming prediction with non-monotonic / duplicate row_ids.
            rev_rows = np.concatenate([part.test[::-1][:20], part.test[:10]])
            t_mem_rev = pg.predict(m_mem, in_mem, rows=rev_rows).to_arrow()
            t_disk_rev = pg.predict(m_disk, disk, rows=rev_rows).to_arrow()
            for rc in risk_cols:
                np.testing.assert_allclose(
                    np.asarray(t_disk_rev.column(rc), dtype=np.float64),
                    np.asarray(t_mem_rev.column(rc), dtype=np.float64),
                    rtol=1e-6,
                    atol=1e-6,
                )

    # Fallback check: unsorted Parquet returns None from streamer and pg.fit still succeeds via CSR.
    monkeypatch.undo()
    unsorted_path = tmp_path / "unsorted_covs.parquet"
    rev = np.arange(cov_tbl.num_rows - 1, -1, -1, dtype=np.int64)
    pq.write_table(cov_tbl.take(rev), unsorted_path)
    unsorted_res = cyc_mod.preload_cyclops_from_parquet(
        unsorted_path,
        row_ids=np.arange(n_rows, dtype=np.int64),
        reference=ref_tbl,
        outcome=outcome,
        model="lr",
        steps=pg.LogisticRegression().default_preprocessing(),
    )
    assert unsorted_res is None
    # Unsorted Parquet also falls back cleanly in stream_linear_predictor_from_parquet, and
    # pg.predict matches in-memory CSR via Tier 2 active-column CSR.
    m_lr_mem = pg.fit(
        pg.LogisticRegression(penalty="lasso", variance=0.05), in_mem, part, seed=11, threads=1
    )
    assert (
        cyc_mod.stream_linear_predictor_from_parquet(
            unsorted_path,
            row_ids=part.test,
            data_reference=ref_tbl,
            fitted_estimator=m_lr_mem._fitted_estimator,
            fitted_steps=m_lr_mem._fitted_steps,
        )
        is None
    )
    unsorted_disk = PredictionData._create(
        problem=problem,
        covariates=pg.Covariates(()),
        population=pop_tbl,
        attrition=attrition,
        covariate_data=CovariateData._create(
            ref_tbl, n_rows=n_rows, path=unsorted_path, all_cols_in_reference=True
        ),
        source=None,
        provenance=prov,
    )
    r_unsorted = np.asarray(
        pg.predict(m_lr_mem, unsorted_disk, rows=part.test).to_arrow().column("risk"),
        dtype=np.float64,
    )
    r_ref = np.asarray(
        pg.predict(m_lr_mem, in_mem, rows=part.test).to_arrow().column("risk"),
        dtype=np.float64,
    )
    np.testing.assert_allclose(r_unsorted, r_ref, rtol=1e-6, atol=1e-6)

    # Recalibrated logistic & Cox models must also match identically through streaming predict.
    m_lr_recal = m_lr_mem._recalibrated(method="slope", intercept=0.25, slope=1.15, source=None)
    np.testing.assert_allclose(
        np.asarray(pg.predict(m_lr_recal, disk, rows=part.test).to_arrow().column("risk")),
        np.asarray(pg.predict(m_lr_recal, in_mem, rows=part.test).to_arrow().column("risk")),
        rtol=1e-6,
        atol=1e-6,
    )
    m_cox_mem = pg.fit(
        pg.CoxRegression(penalty="lasso", variance=0.05), in_mem, part, seed=11, threads=1
    )
    h0 = m_cox_mem.horizons[0]
    m_cox_recal = m_cox_mem._recalibrated(
        method="slope", intercept=-0.15, slope=0.9, source=None, reference_horizon=h0
    )
    p_cox_disk = pg.predict(m_cox_recal, disk, rows=part.test).to_arrow()
    p_cox_mem = pg.predict(m_cox_recal, in_mem, rows=part.test).to_arrow()
    for rc in [c for c in p_cox_mem.column_names if c.startswith("risk")]:
        np.testing.assert_allclose(
            np.asarray(p_cox_disk.column(rc), dtype=np.float64),
            np.asarray(p_cox_mem.column(rc), dtype=np.float64),
            rtol=1e-6,
            atol=1e-6,
        )

    # Fallback check: Impute when a kept column has missing_means_zero=False returns None.
    mmz_false = np.ones(n_cols, dtype=np.bool_)
    mmz_false[4] = False
    ref_unknown = ref_tbl.set_column(
        ref_tbl.schema.get_field_index("missing_means_zero"),
        "missing_means_zero",
        pa.array(mmz_false, type=pa.bool_()),
    )
    impute_res = cyc_mod.preload_cyclops_from_parquet(
        pq_path,
        row_ids=np.arange(n_rows, dtype=np.int64),
        reference=ref_unknown,
        outcome=outcome,
        model="lr",
        steps=pg.LogisticRegression().default_preprocessing(),
    )
    assert impute_res is None
