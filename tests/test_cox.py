"""The Cox model: fitting, the Breslow baseline hazard and risks by horizon.

The oracles are scikit-survival (its Breslow estimator and its ridge Cox fit, with
Breslow ties) on simulated data, and hand computation. Parity with R is in
``tests/test_cox_parity.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

import prognos as pg
from prognos._backends.survival import BaselineHazard, CoxFitted, breslow, partial_log_likelihood
from prognos._errors import DataError, SpecError
from prognos._fitting import cloglog, survival_log_likelihood
from prognos.extend import Features, TrainingData


def _survival_data(
    n: int, seed: int, *, columns: int = 4, censor_at: int = 400
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.int64]]:
    """Covariates, outcomes and whole days at risk from a Weibull proportional hazards model."""
    rng = np.random.default_rng(seed)
    x = (rng.random((n, columns)) < 0.4).astype(np.float64)
    beta = np.linspace(0.8, -0.6, columns)
    scale = np.exp(-(x @ beta) / 1.5)
    event_time = np.ceil(300.0 * scale * rng.weibull(1.5, n)).astype(np.int64)
    censor_time = rng.integers(1, censor_at + 1, n)
    days = np.minimum(event_time, censor_time).clip(1, None)
    return x, event_time <= censor_time, days


def _features(x: NDArray[np.float64]) -> Features:
    reference = pa.table({"covariate_id": pa.array(range(101, 101 + x.shape[1]), pa.int64())})
    return Features.from_csr(csr_matrix(x), reference, row_ids=np.arange(x.shape[0]))


# --- The Breslow baseline hazard -------------------------------------------------------


def test_breslow_matches_scikit_survival() -> None:
    # scikit-survival's BreslowEstimator is the same estimator, written independently;
    # whole days give many ties. Agreement to 1e-12 (rounding of the sums).
    pytest.importorskip("sksurv")
    from sksurv.linear_model.coxph import BreslowEstimator

    x, outcome, days = _survival_data(500, 1)
    linear = x @ np.array([0.5, -0.3, 0.2, 0.0])
    ours = breslow(days, outcome, linear)
    theirs = BreslowEstimator().fit(linear, outcome, days)
    steps = theirs.cum_baseline_hazard_
    assert np.max(np.abs(ours.at(steps.x.astype(np.int64).tolist()) - steps.y)) < 1e-12
    survival = theirs.get_survival_function(linear[:20])
    horizons = [30, 100, int(days.max())]
    risk = ours.risk(linear[:20], horizons)
    expected = np.array([[1 - fn(h) for h in horizons] for fn in survival])
    assert np.max(np.abs(risk - expected)) < 1e-12


def test_breslow_by_hand_with_ties() -> None:
    # Days 2 (two outcomes, one censored), 3 (censored), 5 (one outcome).
    days = np.array([2, 2, 2, 3, 5, 6])
    outcome = np.array([True, True, False, False, True, False])
    linear = np.log(np.array([1.0, 2.0, 1.0, 1.0, 3.0, 1.0]))
    ours = breslow(days, outcome, linear)
    first = 2 / (1 + 2 + 1 + 1 + 3 + 1)
    second = first + 1 / (3 + 1)
    assert ours.days.tolist() == [2, 5, 6]
    assert ours.cumulative.tolist() == pytest.approx([first, second, second], abs=1e-15)
    assert ours.at([1, 2, 4, 5, 6]).tolist() == pytest.approx(
        [0.0, first, first, second, second], abs=1e-15
    )


def test_a_horizon_beyond_the_follow_up_is_refused_in_plain_words() -> None:
    baseline = BaselineHazard(np.array([10, 20]), np.array([0.1, 0.2]))
    with pytest.raises(DataError, match=r"by day 21 at risk, beyond the follow-up.*day 20"):
        baseline.at([5, 21])


@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(0, 10_000),
    n=st.integers(2, 60),
    shift=st.floats(-30, 30),
)
def test_risks_are_probabilities_that_never_fall_along_a_row(
    seed: int, n: int, shift: float
) -> None:
    rng = np.random.default_rng(seed)
    days = rng.integers(1, 50, n)
    outcome = rng.random(n) < 0.5
    outcome[0] = True
    linear = rng.normal(0, 2, n) + shift
    baseline = breslow(days, outcome, linear)
    horizons = sorted(set(rng.integers(1, baseline.last_day + 1, 5).tolist()))
    risk = baseline.risk(linear, horizons)
    assert risk.shape == (n, len(horizons))
    assert np.all((risk >= 0) & (risk <= 1))
    assert np.all(np.diff(risk, axis=1) >= 0)
    # Adding a constant to every linear predictor moves the baseline, not the risks.
    moved = breslow(days, outcome, linear + 3.0).risk(linear + 3.0, horizons)
    assert np.allclose(moved, risk, rtol=1e-9, atol=1e-12)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(2, 80), shift=st.floats(-50, 50))
def test_partial_likelihood_ignores_a_constant_and_matches_scikit_survival(
    seed: int, n: int, shift: float
) -> None:
    pytest.importorskip("sksurv")
    from sksurv.linear_model.coxph import CoxPHOptimizer

    rng = np.random.default_rng(seed)
    days = rng.integers(1, 20, n)
    outcome = rng.random(n) < 0.6
    score = rng.normal(0, 1, n)
    ours = partial_log_likelihood(score, outcome, days)
    assert partial_log_likelihood(score + shift, outcome, days) == pytest.approx(
        ours, rel=1e-9, abs=1e-9
    )
    # scikit-survival's optimizer expects rows sorted by decreasing time, as its fit does.
    order = np.argsort(-days, kind="mergesort")
    optimizer = CoxPHOptimizer(
        score[order, None], outcome[order], days[order].astype(float), np.zeros(1), "breslow"
    )
    theirs = -optimizer.nlog_likelihood(np.array([1.0])) * n
    assert ours == pytest.approx(theirs, rel=1e-9, abs=1e-9)


def test_cloglog_of_a_cox_risk_is_the_linear_predictor_plus_a_constant() -> None:
    baseline = BaselineHazard(np.array([10, 30]), np.array([0.01, 0.05]))
    linear = np.array([-2.0, 0.0, 1.5])
    risk = baseline.risk(linear, [30])[:, 0]
    assert cloglog(risk) == pytest.approx(linear + np.log(0.05), abs=1e-12)


def test_the_survival_score_is_the_sum_of_fold_partial_likelihoods_per_row() -> None:
    x, outcome, days = _survival_data(90, 2)
    linear = x @ np.array([0.5, -0.3, 0.2, 0.0])
    group = np.repeat([0, 1, 2], 30)
    # Each fold gets its own baseline: a constant per fold, which the score ignores.
    offsets = np.array([0.01, 0.03, 0.02])[group]
    risk = -np.expm1(-offsets * np.exp(linear))
    by_hand = sum(
        partial_log_likelihood(linear[group == k], outcome[group == k], days[group == k])
        for k in range(3)
    )
    score = survival_log_likelihood(risk[:, None], outcome, days, group)
    assert score == pytest.approx(by_hand / 90, rel=1e-9)


# --- Fitting through the estimator -----------------------------------------------------


@pytest.mark.cyclops
def test_ridge_cox_fit_matches_scikit_survival() -> None:
    # Cyclops' normal prior with variance v is the penalty sum(b^2) / (2 v) on the total
    # log partial likelihood; scikit-survival's alpha is the same penalty with alpha =
    # 1 / v (both with Breslow ties). The two solvers stop at their own tolerances, so
    # the coefficients agree to 1e-5 and the baseline hazards to 1e-5 relative.
    pytest.importorskip("cyclops")
    pytest.importorskip("sksurv")
    from sksurv.linear_model import CoxPHSurvivalAnalysis

    x, outcome, days = _survival_data(800, 3)
    variance = 0.5
    training = TrainingData(
        features=_features(x),
        outcome=outcome,
        days_at_risk=days,
        validation=None,
        seed=1,
        threads=1,
    )
    fitted = pg.CoxRegression(penalty="ridge", variance=variance, tolerance=1e-10).fit(training)
    assert isinstance(fitted, CoxFitted)
    target = np.array(
        list(zip(outcome, days.astype(float), strict=True)),
        dtype=[("event", bool), ("time", float)],
    )
    theirs = CoxPHSurvivalAnalysis(alpha=1 / variance, ties="breslow", tol=1e-12).fit(x, target)
    ours = np.array([fitted.importance().get(101 + j, 0.0) for j in range(x.shape[1])])
    assert np.max(np.abs(ours - theirs.coef_)) < 1e-5
    steps = theirs.cum_baseline_hazard_
    hazard = fitted.baseline.at(steps.x.astype(np.int64).tolist())
    rising = steps.y > 0  # scikit-survival also lists days before the first outcome
    assert np.all(hazard[~rising] == 0)
    assert np.max(np.abs(hazard[rising] / steps.y[rising] - 1)) < 1e-5


@pytest.mark.cyclops
def test_a_cox_fit_without_outcomes_is_refused() -> None:
    pytest.importorskip("cyclops")
    x, outcome, days = _survival_data(50, 4)
    training = TrainingData(
        features=_features(x),
        outcome=np.zeros_like(outcome),
        days_at_risk=days,
        validation=None,
        seed=1,
        threads=1,
    )
    with pytest.raises(DataError, match="No row has the outcome"):
        pg.CoxRegression(variance=0.1).fit(training)


def test_predict_risk_needs_horizons() -> None:
    fitted = CoxFitted(
        covariate_ids=np.array([101]),
        coefficients=np.array([0.5]),
        baseline=BaselineHazard(np.array([10]), np.array([0.1])),
    )
    with pytest.raises(SpecError, match="without horizons"):
        fitted.predict_risk(_features(np.ones((2, 1))))
    risk = fitted.predict_risk(_features(np.array([[0.0], [1.0]])), horizons=[5, 10])
    expected = np.array([[0.0, 1 - np.exp(-0.1)], [0.0, 1 - np.exp(-0.1 * np.exp(0.5))]])
    assert np.max(np.abs(risk - expected)) < 1e-15


@pytest.mark.cyclops
def test_chunked_cox_loading_matches_unchunked(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("cyclops")
    x, outcome, days = _survival_data(80, 7, columns=10, censor_at=200)
    training = TrainingData(
        features=_features(x),
        outcome=outcome,
        days_at_risk=days,
        validation=None,
        seed=1,
        threads=1,
    )
    baseline_fit = pg.CoxRegression(variance=0.5).fit(training)
    monkeypatch.setattr("prognos._backends.cyclops.CHUNK_NON_ZEROS", 50)
    chunked_fit = pg.CoxRegression(variance=0.5).fit(training)
    assert dict(chunked_fit.importance()) == pytest.approx(
        dict(baseline_fit.importance()), abs=1e-12
    )
    assert np.allclose(
        chunked_fit.baseline.cumulative, baseline_fit.baseline.cumulative, atol=1e-12
    )


@pytest.mark.cyclops
def test_fit_records_requested_horizons_on_model_and_cv(eunomia_file: object) -> None:
    pytest.importorskip("cyclops")
    from prognos.covariates import Covariates, Demographics

    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    with pg.eunomia() as cdm:
        data = pg.extract(problem, cdm, covariates=Covariates([Demographics()]))
    partition = pg.split(data, seed=3)
    model = pg.fit(pg.CoxRegression(), data, partition, horizons=[180, 30, 90], seed=3)
    assert tuple(model.horizons) == (30, 90, 180)
    assert model.cv_predictions is not None
    assert tuple(model.cv_predictions.horizons) == (30, 90, 180)


@pytest.mark.cyclops
def test_develop_survival_populates_horizons_without_follow_up_warning(
    cdm: pg.CdmDatabase, no_bootstrap: None
) -> None:
    import warnings

    from prognos.covariates import Covariates, Demographics

    pytest.importorskip("cyclops")
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 1825)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = pg.develop(
            problem,
            cdm,
            covariates=Covariates([Demographics()]),
            estimator=pg.CoxRegression(),
            horizons=[30, 90, 180],
            seed=3,
        )
    assert tuple(result.model.horizons) == (30, 90, 180)
    for label in ("train", "cv", "test"):
        cols = set(result.predictions[label].to_arrow().column_names)
        assert {"risk_30", "risk_90", "risk_180"} <= cols
    assert not any("counts as no outcome" in str(w.message) for w in caught)


@pytest.mark.cyclops
@pytest.mark.parametrize("rule", ["drop", "drop_non_outcomes"])
def test_survival_refuses_non_keep_follow_up_rules(eunomia_file: object, rule: str) -> None:
    from prognos.covariates import Covariates, Demographics

    pytest.importorskip("cyclops")
    bad = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        incomplete_follow_up=rule,  # type: ignore[arg-type]
    )
    with pytest.raises(SpecError, match="incomplete_follow_up='keep'"):
        pg.Analysis(problem=bad, estimator=pg.CoxRegression())
    with pytest.raises(SpecError, match="incomplete_follow_up='keep'"):
        pg.Model.from_coefficients(
            bad,
            Covariates([Demographics()]),
            coefficients={("Demographics", "age"): 0.1},
            link="cox",
            baseline_hazard={10: 0.01},
        )
    with pg.eunomia() as cdm:
        data = pg.extract(bad, cdm, covariates=Covariates([Demographics()]))
    with pytest.raises(SpecError, match="incomplete_follow_up='keep'"):
        pg.fit(pg.CoxRegression(), data)


@pytest.mark.cyclops
def test_strict_check_format_refuses_incompatible_estimator_versions(tmp_path: object) -> None:
    import json
    from pathlib import Path

    from prognos.covariates import Covariates, Demographics

    pytest.importorskip("cyclops")
    root = Path(str(tmp_path))
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    cov = Covariates([Demographics()])
    with pg.eunomia() as cdm:
        data = pg.extract(problem, cdm, covariates=cov, max_persons=300, seed=1)
    cox = pg.fit(pg.CoxRegression(), data, seed=1)
    log = pg.fit(pg.LogisticRegression(), data, seed=1)
    pub = pg.Model.from_coefficients(problem, cov, coefficients={("demographics", "female"): 0.1})

    for idx, (model, bad_tag) in enumerate(
        [
            (cox, "prognos.cox/2.0"),
            (log, "prognos.logistic/1.1"),
            (pub, "prognos.coefficients/2.0"),
        ]
    ):
        folder = root / f"m_{idx}"
        model.save(folder, min_cell_count=0)
        est_file = folder / "estimator" / "estimator.json"
        header = json.loads(est_file.read_text())
        header["format"] = bad_tag
        est_file.write_text(json.dumps(header))
        with pytest.raises(DataError):
            pg.Model.load(folder)


def test_log_risk_set_handles_extreme_linear_predictor_spread() -> None:
    import math

    days = np.array([1, 1, 2, 2], dtype=np.int64)
    outcome = np.array([True, False, True, False])
    # Spread of 1000 breaks global-shift exp(score - max) underflow (< -745), while remaining
    # representable for Breslow exp(-log_at_risk).
    score = np.array([500.0, 0.0, -500.0, -500.0])
    assert partial_log_likelihood(score, outcome, days) == pytest.approx(-math.log(2.0), abs=1e-12)
    base = breslow(days, outcome, score)
    assert np.all(np.isfinite(base.cumulative))
    assert base.cumulative[1] > base.cumulative[0] >= 0.0


def test_baseline_hazard_and_cox_loading_validation(tmp_path: object) -> None:
    from pathlib import Path

    import pyarrow.parquet as pq

    from prognos._backends.cyclops import fit_linear, load_logistic
    from prognos._backends.survival import load_cox

    root = Path(str(tmp_path))
    hazard = BaselineHazard(np.array([10]), np.array([0.1]))
    for bad in ([0], [-1], [1.5], [True]):
        with pytest.raises(SpecError, match="days at risk"):
            hazard.at(bad)  # type: ignore[arg-type]

    extreme_risk = hazard.risk(np.array([-1000.0, 0.0, 1000.0]), horizons=[5, 10])
    assert np.all(extreme_risk[:, 0] == 0.0)
    assert np.all(np.isfinite(extreme_risk))
    with pytest.raises(DataError, match="one-dimensional"):
        hazard.risk(np.ones((2, 1)), horizons=[10])

    # BaselineHazard.from_mapping rejects nan/invalid pairs without ValueError.
    with pytest.raises(SpecError, match="invalid baseline_hazard"):
        BaselineHazard.from_mapping({"x": float("nan")})  # type: ignore[dict-item]

    # BaselineHazard.from_arrow rejects missing cols, nulls, floats, empty, unsorted/decreasing.
    with pytest.raises(DataError):
        BaselineHazard.from_arrow(pa.table({"day": pa.array([10], pa.int64())}))
    with pytest.raises(DataError):
        BaselineHazard.from_arrow(
            pa.table(
                {
                    "day": pa.array([None], pa.int64()),
                    "cumulative_hazard": pa.array([0.1], pa.float64()),
                }
            )
        )
    with pytest.raises(DataError):
        BaselineHazard.from_arrow(
            pa.table(
                {
                    "day": pa.array([10.5], pa.float64()),
                    "cumulative_hazard": pa.array([0.1], pa.float64()),
                }
            )
        )
    for bad_days, bad_hazards in (
        ([], []),
        ([0], [0.1]),
        ([10, 10], [0.1, 0.2]),
        ([20, 10], [0.1, 0.2]),
        ([10], [-0.1]),
        ([10], [float("nan")]),
        ([10, 20], [0.2, 0.1]),
    ):
        with pytest.raises(DataError):
            BaselineHazard.from_arrow(
                pa.table(
                    {
                        "day": pa.array(bad_days, pa.int64()),
                        "cumulative_hazard": pa.array(bad_hazards, pa.float64()),
                    }
                )
            )

    # Corrupt parquet columns inside load_cox and load_logistic raise DataError.
    cox_dir = root / "bad_cox"
    fitted_cox = CoxFitted(
        covariate_ids=np.array([101]),
        coefficients=np.array([0.5]),
        baseline=hazard,
    )
    fitted_cox.save(cox_dir)
    pq.write_table(
        pa.table({"covariate_id": pa.array([101], pa.int64()), "coefficient": [float("nan")]}),
        cox_dir / "coefficients.parquet",
    )
    with pytest.raises(DataError):
        load_cox(cox_dir)

    from prognos._backends.cyclops import LogisticFitted

    log_dir = root / "bad_log"
    LogisticFitted(
        intercept=0.0,
        covariate_ids=np.array([101]),
        coefficients=np.array([0.5]),
    ).save(log_dir)
    pq.write_table(
        pa.table({"covariate_id": pa.array([101], pa.int64())}),
        log_dir / "coefficients.parquet",
    )
    with pytest.raises(DataError):
        load_logistic(log_dir)
    # Silence unused import check when Cyclops isn't installed in non-cyclops test runs.
    assert fit_linear is not None


@pytest.mark.cyclops
def test_null_cox_fit_days_at_risk_and_chunk_error(monkeypatch: pytest.MonkeyPatch) -> None:
    cyclops = pytest.importorskip("cyclops")
    from prognos._backends.cyclops import fit_linear

    days = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    outcome = np.array([True, False, True, False, True])
    empty_features = _features(np.empty((5, 0), dtype=np.float64))
    null_fit = pg.CoxRegression(variance=0.1).fit(
        TrainingData(
            features=empty_features,
            outcome=outcome,
            days_at_risk=days,
            validation=None,
            seed=1,
            threads=1,
        )
    )
    assert null_fit.importance() == {}
    assert null_fit.baseline.last_day == 50

    x = csr_matrix(np.ones((5, 2), dtype=np.float64))
    for bad_days in (None, np.array([10, 20]), np.array([0, 10, 20, 30, 40])):
        with pytest.raises(DataError):
            fit_linear(
                x,
                outcome,
                model="cox",
                days_at_risk=bad_days,
                variance=0.1,
                tolerance=1e-6,
                max_iterations=100,
            )

    def _boom(*args: object, **kwargs: object) -> object:
        raise cyclops.CyclopsError("chunk failure")

    monkeypatch.setattr("prognos._backends.cyclops.load_by_column_chunks", _boom)
    with pytest.raises(DataError, match="Cyclops could not fit"):
        fit_linear(
            x,
            outcome,
            model="cox",
            days_at_risk=days,
            variance=0.1,
            tolerance=1e-6,
            max_iterations=100,
        )


@pytest.mark.cyclops
def test_survival_cv_uses_linear_predictor_directly() -> None:
    pytest.importorskip("cyclops")
    from prognos._fitting import Candidate, cross_validate

    # Extreme linear predictors saturate risk=1.0 via cloglog clipping, whereas linear_predictor
    # scores exact partial log-likelihood.
    outcome = np.array([True, False, True, False, True, False])
    days = np.array([5, 10, 15, 20, 25, 30], dtype=np.int64)
    group = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    lp = np.array([30.0, 20.0, 10.0, 30.0, 20.0, 10.0])
    saturated_risk = np.ones((6, 1), dtype=np.float64)
    exact = survival_log_likelihood(saturated_risk, outcome, days, group, linear_predictor=lp)
    expected = (
        partial_log_likelihood(lp[:3], outcome[:3], days[:3])
        + partial_log_likelihood(lp[3:], outcome[3:], days[3:])
    ) / 6.0
    assert exact == pytest.approx(expected, abs=1e-12)
    assert exact > survival_log_likelihood(saturated_risk, outcome, days, group)

    x = np.array([[0.0], [1.0], [2.0], [0.0], [1.0], [2.0], [3.0], [4.0]], dtype=np.float64)
    y = np.array([True, False, True, False, True, False, True, False])
    d = np.array([5, 10, 15, 20, 5, 10, 15, 20], dtype=np.int64)
    pids = np.arange(1, 9, dtype=np.int64)
    folds = [np.array([0, 1, 2, 3], dtype=np.int64), np.array([4, 5, 6, 7], dtype=np.int64)]
    cv = cross_validate(
        [Candidate(pg.CoxRegression(variance=0.5), {"variance": 0.5})],
        (),
        _features(x),
        y,
        d,
        pids,
        folds,
        scorer=survival_log_likelihood,
        seed=1,
        threads=1,
        horizons=[1],  # zero baseline hazard on day 1 in one or both folds
    )
    assert np.isfinite(cv.scores[0])


@pytest.mark.cyclops
def test_cohort_end_survival_model_save_load_and_from_coefficients_horizon_clamping(
    tmp_path: Path,
) -> None:
    pytest.importorskip("cyclops")
    from prognos._data import PredictionData
    from prognos.covariates import Covariates, Demographics
    from tests.sharing_audit import small_cells_survival_data

    cohort_end_prob = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(0, 0, end_anchor="cohort_end"),
        incomplete_follow_up="keep",
    )
    raw_surv = small_cells_survival_data(120, seed=11, outcomes=30)
    data = PredictionData.from_arrow(
        cohort_end_prob,
        population=raw_surv.population,
        covariates=raw_surv.covariate_data.to_arrow(),
        covariate_reference=raw_surv.covariate_data.reference,
    )
    covs = Covariates([Demographics(age="none", sex=True)])
    fitted = pg.fit(pg.CoxRegression(variance=1.0), data)
    assert list(fitted.horizons) == []
    fitted.save(tmp_path / "cox_cohort_end")
    loaded = pg.Model.load(tmp_path / "cox_cohort_end")
    assert list(loaded.horizons) == []

    # Model.from_coefficients preserves fixed TAR horizons by default and accepts explicit horizons.
    fixed_prob = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        incomplete_follow_up="keep",
    )
    pub_default = pg.Model.from_coefficients(
        fixed_prob,
        covs,
        coefficients={("demographics", "sex:female"): 0.2},
        link="cox",
        baseline_hazard={10: 0.01, 120: 0.15},
    )
    assert list(pub_default.horizons) == [365]
    pub = pg.Model.from_coefficients(
        fixed_prob,
        covs,
        coefficients={("demographics", "sex:female"): 0.2},
        link="cox",
        baseline_hazard={10: 0.01, 120: 0.15},
        horizons=[120],
    )
    assert list(pub.horizons) == [120]
    pub_ce = pg.Model.from_coefficients(
        cohort_end_prob,
        covs,
        coefficients={("demographics", "sex:female"): 0.2},
        link="cox",
        baseline_hazard={10: 0.01, 120: 0.15},
    )
    assert list(pub_ce.horizons) == []
    pub_ce.save(tmp_path / "pub_cohort_end")
    assert list(pg.Model.load(tmp_path / "pub_cohort_end").horizons) == []


@pytest.mark.cyclops
def test_cox_cv_defers_multi_horizon_risk_and_matches_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("cyclops")
    from prognos._fitting import Candidate, cross_validate
    from prognos._model import _survival_scorer

    x, outcome, days = _survival_data(180, seed=5, columns=4, censor_at=365)
    features = _features(x)
    pids = np.arange(1, 181, dtype=np.int64)
    folds = [np.arange(0, 90, dtype=np.int64), np.arange(90, 180, dtype=np.int64)]
    horizons = [60, 120, 180, 240, 300]
    opts = [Candidate(pg.CoxRegression(variance=v), {"variance": v}) for v in (0.01, 0.2, 5.0)]

    risk_calls: list[tuple[tuple[int, ...], int]] = []
    orig_risk = BaselineHazard.risk

    def spy_risk(
        self: BaselineHazard, linear: NDArray[np.float64], asked: list[int] | tuple[int, ...]
    ) -> NDArray[np.float64]:
        risk_calls.append((tuple(int(h) for h in asked), int(linear.size)))
        return orig_risk(self, linear, asked)

    monkeypatch.setattr(BaselineHazard, "risk", spy_risk)

    # 1. Default survival_log_likelihood defers all 5-horizon predictions to the 1 winner (2 calls).
    risk_calls.clear()
    cv_deferred = cross_validate(
        opts,
        (),
        features,
        outcome,
        days,
        pids,
        folds,
        scorer=survival_log_likelihood,
        seed=0,
        threads=1,
        horizons=horizons,
    )
    assert len(risk_calls) == 2
    assert all(h_tup == tuple(horizons) for h_tup, _ in risk_calls)

    # Compare against an eager custom SurvivalScorer (same math without linear_predictor bypass).
    def custom_ll_scorer(
        risk: NDArray[np.float64],
        y: NDArray[np.bool_],
        d: NDArray[np.int64],
        group: NDArray[np.int64],
    ) -> float:
        return survival_log_likelihood(risk, y, d, group)

    risk_calls.clear()
    cv_eager = cross_validate(
        opts,
        (),
        features,
        outcome,
        days,
        pids,
        folds,
        scorer=custom_ll_scorer,
        seed=0,
        threads=1,
        horizons=horizons,
    )
    # 3 candidates * 2 folds = 6 eager 5-horizon BaselineHazard.risk calls.
    assert len(risk_calls) == 6
    assert all(h_tup == tuple(horizons) for h_tup, _ in risk_calls)
    assert cv_deferred.selected == cv_eager.selected
    assert np.array_equal(cv_deferred.risk, cv_eager.risk)

    # 2. _last_horizon_only scorer (c_index) evaluates only 1 horizon for scoring, 5 for the winner.
    risk_calls.clear()
    cv_cindex = cross_validate(
        opts,
        (),
        features,
        outcome,
        days,
        pids,
        folds,
        scorer=_survival_scorer("c_index", last_horizon=300),
        seed=0,
        threads=1,
        horizons=horizons,
    )
    single_calls = [c for c in risk_calls if c[0] == (300,)]
    full_calls = [c for c in risk_calls if c[0] == tuple(horizons)]
    assert len(single_calls) == 6
    assert len(full_calls) == 2
    assert cv_cindex.risk.shape == (180, len(horizons))


def test_breslow_and_partial_log_likelihood_fast_path_and_fallbacks() -> None:
    from prognos._backends.survival import _log_risk_set

    x, outcome, days = _survival_data(300, seed=11, columns=4, censor_at=365)
    linear = x @ np.array([0.6, -0.4, 0.3, -0.2]) - 1.2

    def _oracle_pll(
        score: NDArray[np.float64], ev: NDArray[np.bool_], d: NDArray[np.int64]
    ) -> float:
        sd, lr = _log_risk_set(d, score)
        return float(np.sum(score[ev] - lr[np.searchsorted(sd, d[ev], side="left")]))

    # Fast bincount path (days <= 100_000, span < 600).
    h_fast = breslow(days, outcome, linear)
    pll_fast = partial_log_likelihood(linear, outcome, days)
    assert pll_fast == pytest.approx(_oracle_pll(linear, outcome, days), abs=1e-11)

    # Large days (> 100_000) fallback matches exact shifted fast path.
    days_large = days + 100_005
    h_large = breslow(days_large, outcome, linear)
    pll_large = partial_log_likelihood(linear, outcome, days_large)
    assert np.allclose(h_large.cumulative, h_fast.cumulative, atol=1e-12, rtol=1e-12)
    assert np.array_equal(h_large.days - 100_005, h_fast.days)
    assert pll_large == pytest.approx(pll_fast, abs=1e-11)

    # Extreme linear predictor span (> 600, including mid < -710) falls back cleanly.
    extreme = np.linspace(-1500.0, -100.0, linear.size)
    h_ext = breslow(days, outcome, extreme)
    pll_ext = partial_log_likelihood(extreme, outcome, days)
    assert np.all(np.isfinite(h_ext.cumulative))
    assert np.isfinite(pll_ext)
    assert pll_ext == pytest.approx(_oracle_pll(extreme, outcome, days), abs=1e-9)
