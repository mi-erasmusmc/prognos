"""recalibrate on simulated data whose miscalibration is known.

A model whose risk is ``expit(score)`` is validated on people whose true risk is
``expit(a + b * score)``: the model is off by intercept ``a`` and slope ``b`` on the
logit scale, so a recalibration should recover them. The fits are checked against an
independent maximum-likelihood fit with SciPy, and against the truth within sampling
error.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import warnings
from collections.abc import Sequence

import numpy as np
import pyarrow as pa
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy.optimize import brentq, minimize

import prognos as pg
from prognos._data import PredictionData
from prognos._errors import DataError, SpecError
from prognos._metrics import adjusted_risk
from prognos._validation import _coverage, _person_folds
from prognos.extend import Estimator, Features, FittedEstimator, TrainingData

PROBLEM = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
SITE = pg.DataSource(
    name="site_b",
    cdm_source_name="Site B",
    cdm_version="v5.4",
    vocabulary_version=None,
    source_release_date=None,
    dialect="duckdb",
)


class _ScoreRisk(FittedEstimator):
    """Risk is the logistic function of the one covariate's value."""

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        score = np.asarray(features.to_csr().toarray()[:, 0], dtype=np.float64)
        return np.asarray(1.0 / (1.0 + np.exp(-score)))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ScoreModel(Estimator):
    """A model family with nothing to fit: its risk is ``expit(score)``."""

    def fit(self, training: TrainingData) -> FittedEstimator:
        return _ScoreRisk()


def _expit(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(1.0 / (1.0 + np.exp(-x)))


def simulated(
    score: NDArray[np.float64],
    outcome: NDArray[np.bool_],
    *,
    persons: NDArray[np.int64] | None = None,
    source: pg.DataSource | None = SITE,
) -> PredictionData:
    """Data with one numeric covariate, the score, for every entry."""
    n = score.size
    person_id = np.arange(1, n + 1) if persons is None else persons
    population = pa.table(
        {
            "row_id": pa.array(range(n), pa.int32()),
            "person_id": pa.array(person_id, pa.int64()),
            "index_date": pa.array([0] * n, pa.int32()).cast(pa.date32()),
            "outcome": pa.array(outcome, pa.bool_()),
            "days_to_outcome": pa.array([10 if o else None for o in outcome], pa.int32()),
            "days_at_risk": pa.array([365] * n, pa.int32()),
            "follow_up_complete": pa.array([True] * n, pa.bool_()),
            "days_of_prior_observation": pa.array([400] * n, pa.int32()),
            "age": pa.array((np.arange(n) % 60 + 20).tolist(), pa.int16()),
            "sex": pa.array(["female" if i % 2 else "male" for i in range(n)]),
        }
    )
    reference = pa.table(
        {
            "covariate_id": pa.array([1], pa.int64()),
            "name": ["score"],
            "analysis": ["Score"],
            "concept_id": pa.array([0], pa.int64()),
            "window_start": pa.array([-365], pa.int32()),
            "window_end": pa.array([-1], pa.int32()),
            "is_binary": [False],
            "missing_means_zero": [True],
        }
    )
    covariates = pa.table(
        {
            "row_id": pa.array(range(n), pa.int32()),
            "covariate_id": pa.array([1] * n, pa.int64()),
            "value": pa.array(score, pa.float32()),
        }
    )
    return PredictionData.from_arrow(
        PROBLEM,
        population=population,
        covariates=covariates,
        covariate_reference=reference,
        source=source,
    )


def draw(n: int, a: float, b: float, seed: int) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    rng = np.random.default_rng(seed)
    # float32, as stored in the covariate table, so the model sees exactly this score.
    score = rng.normal(-1.5, 1.0, n).astype(np.float32).astype(np.float64)
    outcome = rng.random(n) < _expit(a + b * score)
    return score, outcome


@pytest.fixture(scope="module")
def model() -> pg.Model:
    score, outcome = draw(400, 0.0, 1.0, seed=1)
    data = simulated(score, outcome, source=None)
    return pg.fit(ScoreModel(), data, preprocessing=[])


def validation_on(
    model: pg.Model, data: PredictionData, *, bootstrap: int = 0
) -> pg.ValidationResult:
    """What validate returns, with fewer bootstrap samples than its 1,000 (slow in tests).

    recalibrate takes its number of bootstrap samples from the validation's evaluation.
    validate itself is tested in test_validation.py.
    """
    predictions = pg.predict(model, data, label="validation")
    return pg.ValidationResult._create(
        model=model,
        problem=data.problem,
        evaluation=pg.evaluate(predictions, bootstrap_samples=bootstrap),
        coverage=_coverage(model, data),
        diagnostics=pg.diagnose(data),
        attrition=data.attrition,
        source=data.source,
        same_source_as_development=False,
        predictions=predictions,
        data=data,
        recalibration=None,
        name=None,
        provenance=model.provenance,
    )


def validation_of(
    model: pg.Model, n: int, a: float, b: float, seed: int = 7, bootstrap: int = 0
) -> pg.ValidationResult:
    score, outcome = draw(n, a, b, seed)
    return validation_on(model, simulated(score, outcome), bootstrap=bootstrap)


def logit(p: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(np.log(p) - np.log1p(-p))


def scipy_fit(
    risk: NDArray[np.float64], outcome: NDArray[np.bool_], method: str
) -> tuple[float, float]:
    """Maximum-likelihood logistic recalibration by another route."""
    x = logit(risk)
    y = outcome.astype(float)
    if method == "intercept":
        root = brentq(lambda a: float(np.sum(y - _expit(a + x))), -20, 20, xtol=1e-14)
        return float(root), 1.0

    def loss(theta: NDArray[np.float64]) -> float:
        eta = theta[0] + theta[1] * x
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta))

    found = minimize(loss, np.array([0.0, 1.0]), method="BFGS", options={"gtol": 1e-10})
    return float(found.x[0]), float(found.x[1])


def risks_of(predictions: pg.Predictions) -> NDArray[np.float64]:
    return np.asarray(predictions.to_arrow().column("risk").to_numpy())


@pytest.mark.parametrize(("a", "b"), [(0.8, 1.0), (-0.6, 1.0), (0.5, 0.6), (-0.4, 1.5)])
def test_the_fitted_adjustment_recovers_a_known_miscalibration(
    model: pg.Model, a: float, b: float
) -> None:
    validation = validation_of(model, 20_000, a, b)
    risk = risks_of(validation.predictions)
    outcome = validation.predictions.to_arrow().column("outcome").to_numpy(zero_copy_only=False)

    slope_fit = pg.recalibrate(validation, method="slope")
    intercept_fit = pg.recalibrate(validation, method="intercept")

    # Against an independent maximum-likelihood fit: the same numbers.
    a_hat, b_hat = scipy_fit(risk, outcome, "slope")
    assert slope_fit.parameters["intercept"] == pytest.approx(a_hat, abs=1e-6)
    assert slope_fit.parameters["slope"] == pytest.approx(b_hat, abs=1e-6)
    a_only, _ = scipy_fit(risk, outcome, "intercept")
    assert intercept_fit.parameters["intercept"] == pytest.approx(a_only, abs=1e-8)
    assert set(intercept_fit.parameters) == {"intercept"}
    # They are the calibration fits of the validation's own evaluation.
    evaluation = validation.evaluation
    assert intercept_fit.parameters["intercept"] == pytest.approx(
        evaluation.metric("calibration_in_the_large").value, abs=1e-9
    )
    assert slope_fit.parameters["slope"] == pytest.approx(
        evaluation.metric("calibration_slope").value, abs=1e-9
    )
    # Against the truth: within sampling error (about 0.03 for the intercept and the
    # slope with 20,000 people; 0.12 is four standard errors).
    assert slope_fit.parameters["intercept"] == pytest.approx(a, abs=0.12)
    assert slope_fit.parameters["slope"] == pytest.approx(b, abs=0.12)
    if b == 1.0:
        assert intercept_fit.parameters["intercept"] == pytest.approx(a, abs=0.12)


@pytest.mark.parametrize("method", ["intercept", "slope"])
def test_the_recalibrated_model_predicts_the_adjusted_risks(model: pg.Model, method: str) -> None:
    validation = validation_of(model, 3_000, 0.7, 0.8)
    recalibration = pg.recalibrate(validation, method=method)  # type: ignore[arg-type]
    intercept = recalibration.parameters["intercept"]
    slope = recalibration.parameters.get("slope", 1.0)
    # On other data, the recalibrated model gives the original risks, adjusted.
    score, outcome = draw(500, 0.0, 1.0, seed=99)
    other = simulated(score, outcome)
    before = risks_of(pg.predict(model, other, label="validation"))
    after = risks_of(pg.predict(recalibration.model, other, label="validation"))
    assert np.allclose(after, adjusted_risk(before, intercept, slope), rtol=0, atol=1e-15)
    assert np.allclose(before, _expit(score), atol=1e-12)
    assert recalibration.method == method
    assert recalibration.model._adjustment is not None
    assert recalibration.model._adjustment.source == SITE
    assert validation.model._adjustment is None


def test_after_recalibration_the_apparent_calibration_is_perfect(model: pg.Model) -> None:
    validation = validation_of(model, 5_000, 0.9, 0.7)
    before = validation.evaluation
    assert before.metric("observed_expected_ratio").value == pytest.approx(
        float(np.exp(0.9)), rel=0.5
    )
    for method in ("intercept", "slope"):
        recalibration = pg.recalibrate(validation, method=method)  # type: ignore[arg-type]
        data = validation._data
        assert data is not None
        apparent = pg.evaluate(
            pg.predict(recalibration.model, data, label="validation"), bootstrap_samples=0
        )
        # The score equation of the intercept makes observed equal expected exactly.
        assert apparent.metric("observed_expected_ratio").value == pytest.approx(1.0, abs=1e-9)
        assert apparent.metric("calibration_in_the_large").value == pytest.approx(0.0, abs=1e-7)
        if method == "slope":
            assert apparent.metric("calibration_slope").value == pytest.approx(1.0, abs=1e-7)
        # Ranking is unchanged, so the apparent AUROC is the original's.
        assert apparent.metric("auroc").value == pytest.approx(
            before.metric("auroc").value, abs=1e-12
        )


def test_the_cross_fitted_estimate_is_not_the_apparent_one(model: pg.Model) -> None:
    validation = validation_of(model, 2_000, 0.5, 0.6)
    recalibration = pg.recalibrate(validation, method="slope", folds=5, seed=3)
    crossed = recalibration.evaluation
    assert crossed.label == "recalibrated"
    assert crossed.n == validation.evaluation.n
    assert crossed.n_outcomes == validation.evaluation.n_outcomes
    # The apparent slope after "slope" is 1 exactly; the cross-fitted one is not.
    slope = crossed.metric("calibration_slope").value
    assert slope is not None and abs(slope - 1.0) > 1e-4
    # It is the slope of the pooled out-of-fold risks, recomputed here by hand.
    data = validation._data
    assert data is not None
    table = validation.predictions.to_arrow()
    risk = risks_of(validation.predictions)
    outcome = table.column("outcome").to_numpy(zero_copy_only=False)
    people, index = np.unique(table.column("person_id").to_numpy(), return_inverse=True)
    fold = _person_folds(people, index, outcome, 5, 3)[index]
    pooled = np.empty_like(risk)
    for k in range(5):
        a_k, b_k = scipy_fit(risk[fold != k], outcome[fold != k], "slope")
        pooled[fold == k] = _expit(a_k + b_k * logit(risk[fold == k]))
    _, expected_slope = scipy_fit(pooled, outcome, "slope")
    assert slope == pytest.approx(expected_slope, abs=1e-5)
    # Its AUROC pools different adjustments, so it can differ a little from the original.
    original = validation.evaluation.metric("auroc").value
    assert crossed.metric("auroc").value == pytest.approx(original, abs=0.02)


@pytest.mark.slow
def test_the_interval_is_the_bootstrap_of_the_cross_fitted_risks(model: pg.Model) -> None:
    # The cross-fitted risks are held-out risks, and are evaluated as such: people are
    # drawn, their risks are kept. Refitting the folds in every bootstrap sample was
    # tried and measured in simulation: its intervals under-covered the truth and often
    # missed their own estimate.
    validation = validation_of(model, 1_500, 0.5, 0.6, bootstrap=200)
    recalibration = pg.recalibrate(validation, method="slope", seed=3)
    evaluation = recalibration.evaluation
    assert evaluation.bootstrap_samples == 200
    for name in ("calibration_slope", "observed_expected_ratio", "brier", "auroc"):
        value = evaluation.metric(name)
        assert value.lower is not None and value.upper is not None
        assert value.lower < value.value < value.upper, name
    # The estimate of the ratio is 1 by construction; the interval says how far the
    # truth may be, and is as wide as the interval of the ratio before recalibration.
    ratio = evaluation.metric("observed_expected_ratio")
    before = validation.evaluation.metric("observed_expected_ratio")
    assert ratio.value == pytest.approx(1.0, abs=0.01)
    relative = (ratio.upper - ratio.lower) / ratio.value
    assert relative == pytest.approx((before.upper - before.lower) / before.value, rel=0.2)
    assert relative > 0.1


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    intercept=st.floats(-5, 5),
    slope=st.floats(0.01, 5),
    risk=st.lists(st.floats(1e-6, 1 - 1e-6), min_size=2, max_size=50),
)
def test_a_positive_slope_never_changes_the_ranking(
    intercept: float, slope: float, risk: list[float]
) -> None:
    before = np.asarray(risk)
    after = adjusted_risk(before, intercept, slope)
    # Strictly increasing where the risks differ (up to floating point ties), never reversed.
    i, j = np.triu_indices(before.size, k=1)
    reversed_pairs = (before[i] < before[j]) & (after[i] > after[j])
    reversed_pairs |= (before[i] > before[j]) & (after[i] < after[j])
    assert not reversed_pairs.any()


@settings(max_examples=30, deadline=None)
@given(
    entries=st.lists(st.integers(1, 40), min_size=10, max_size=120),
    with_outcome=st.lists(st.booleans(), min_size=120, max_size=120),
    folds=st.integers(2, 7),
    seed=st.integers(0, 1000),
)
def test_every_entry_of_a_person_is_in_one_fold(
    entries: list[int], with_outcome: list[bool], folds: int, seed: int
) -> None:
    persons = np.asarray(entries, dtype=np.int64)
    outcome = np.asarray(with_outcome[: persons.size])
    people, index = np.unique(persons, return_inverse=True)
    fold = _person_folds(people, index, outcome, folds, seed)
    row_fold = fold[index]
    for person in people:
        assert len(set(row_fold[persons == person].tolist())) == 1
    # Folds are balanced: people with the outcome, and people without, differ by at
    # most one between any two folds.
    has = np.bincount(index, weights=outcome, minlength=people.size) > 0
    for group in (has, ~has):
        sizes = np.bincount(fold[group], minlength=folds)
        assert sizes.max() - sizes.min() <= 1
    # A person's fold does not depend on the order of the rows.
    shuffled = np.random.default_rng(seed).permutation(persons.size)
    people2, index2 = np.unique(persons[shuffled], return_inverse=True)
    assert np.array_equal(_person_folds(people2, index2, outcome[shuffled], folds, seed), fold)


def test_several_entries_per_person_stay_together_in_recalibrate(model: pg.Model) -> None:
    score, outcome = draw(1_200, 0.4, 0.8, seed=5)
    persons = np.repeat(np.arange(1, 401), 3)
    validation = validation_on(model, simulated(score, outcome, persons=persons))
    recalibration = pg.recalibrate(validation, method="slope", folds=4, seed=11)
    table = validation.predictions.to_arrow()
    risk = risks_of(validation.predictions)
    people, index = np.unique(table.column("person_id").to_numpy(), return_inverse=True)
    fold = _person_folds(people, index, outcome, 4, 11)[index]
    # Each person's three entries are in one fold, and every fold is used.
    assert len(set(zip(index.tolist(), fold.tolist(), strict=True))) == 400
    assert np.bincount(fold, minlength=4).min() > 0
    # The cross-fitted Brier score is that of person folds, recomputed by hand; folds
    # by entry would give another number.
    pooled = np.empty_like(risk)
    for k in range(4):
        a_k, b_k = scipy_fit(risk[fold != k], outcome[fold != k], "slope")
        pooled[fold == k] = _expit(a_k + b_k * logit(risk[fold == k]))
    brier = float(np.mean((pooled - outcome) ** 2))
    assert recalibration.evaluation.metric("brier").value == pytest.approx(brier, abs=1e-9)
    by_entry = np.arange(risk.size) % 4
    pooled_by_entry = np.empty_like(risk)
    for k in range(4):
        a_k, b_k = scipy_fit(risk[by_entry != k], outcome[by_entry != k], "slope")
        pooled_by_entry[by_entry == k] = _expit(a_k + b_k * logit(risk[by_entry == k]))
    assert abs(float(np.mean((pooled_by_entry - outcome) ** 2)) - brier) > 1e-9


def test_few_outcomes_warn_for_a_slope(model: pg.Model, no_bootstrap: None) -> None:
    validation = validation_of(model, 400, -1.5, 1.0)
    outcomes = validation.evaluation.n_outcomes
    assert outcomes < 100
    with pytest.warns(UserWarning, match="method='intercept'"):
        pg.recalibrate(validation, method="slope")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pg.recalibrate(validation, method="intercept")


def test_a_collected_validation_cannot_be_recalibrated(model: pg.Model, no_bootstrap: None) -> None:
    validation = validation_of(model, 500, 0.0, 1.0)
    collected = pg.ValidationResult._create(
        model=validation.model,
        problem=validation.problem,
        evaluation=validation.evaluation,
        coverage=validation.coverage,
        diagnostics=validation.diagnostics,
        attrition=validation.attrition,
        source=SITE,
        same_source_as_development=False,
        predictions=None,
        data=None,
        recalibration=None,
        name="site_b",
        provenance=validation.provenance,
    )
    with pytest.raises(DataError, match="no predictions"):
        collected.predictions  # noqa: B018
    with pytest.raises(DataError, match="no predictions"):
        pg.recalibrate(collected)


def test_no_outcomes_cannot_be_recalibrated(model: pg.Model, no_bootstrap: None) -> None:
    validation = validation_of(model, 500, 0.0, 1.0)
    table = validation.predictions.to_arrow()
    none = pg.Predictions._create(
        table.set_column(
            table.column_names.index("outcome"), "outcome", pa.array([False] * table.num_rows)
        ),
        outcome_type="binary",
        horizons=validation.predictions.horizons,
        label="validation",
    )
    without = pg.ValidationResult._create(
        model=validation.model,
        problem=validation.problem,
        evaluation=validation.evaluation,
        coverage=validation.coverage,
        diagnostics=validation.diagnostics,
        attrition=validation.attrition,
        source=SITE,
        same_source_as_development=False,
        predictions=none,
        data=None,
        recalibration=None,
        name=None,
        provenance=validation.provenance,
    )
    with pytest.raises(DataError, match="no outcomes"):
        pg.recalibrate(without, method="intercept")


def test_bad_arguments_are_refused(model: pg.Model, no_bootstrap: None) -> None:
    validation = validation_of(model, 500, 0.0, 1.0)
    with pytest.raises(SpecError, match="method"):
        pg.recalibrate(validation, method="isotonic")  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="folds"):
        pg.recalibrate(validation, folds=1)
    with pytest.raises(SpecError):
        pg.recalibrate(validation.evaluation)  # type: ignore[arg-type]


def test_printed_recalibration_shows_parameters_and_metrics(
    model: pg.Model, no_bootstrap: None
) -> None:
    validation = validation_of(model, 2_000, 0.5, 0.6)
    recalibration = pg.recalibrate(validation, method="slope")
    text = str(recalibration)
    assert "method slope" in text
    assert f"{recalibration.parameters['slope']:.4g}" in text
    assert "Cross-fitted performance" in text and "calibration_slope" in text
    assert "<table>" in recalibration._repr_html_()
    carried = validation._with_recalibration(recalibration)
    assert carried.recalibration is recalibration and validation.recalibration is None
    assert "Recalibrated (method slope)" in str(carried)
    assert "Recalibrated" not in str(validation)


def test_a_printed_recalibration_hides_metrics_under_suppressed_counts(
    model: pg.Model, no_bootstrap: None
) -> None:
    # Three outcomes: the counts are suppressed, and so is every metric under them.
    score = np.linspace(-3, 0, 300)
    outcome = np.zeros(300, dtype=bool)
    outcome[[50, 150, 250]] = True
    validation = validation_on(model, simulated(score, outcome))
    recalibration = pg.recalibrate(validation, method="intercept", folds=3)
    for text in (str(recalibration), str(validation._with_recalibration(recalibration))):
        assert "suppressed" in text
        assert " 3 with the outcome" not in text
        for line in text.splitlines():
            if line.strip().startswith(("auroc", "brier", "calibration", "observed", "ici")):
                assert "suppressed" in line, line


def test_printed_parameters_follow_the_outcome_count(model: pg.Model, no_bootstrap: None) -> None:
    # The intercept is fitted so that the recalibrated risks add up to the outcome
    # count, so printing it gives a withheld count back (review finding S3).
    score = np.linspace(-3, 0, 300)
    outcome = np.zeros(300, dtype=bool)
    outcome[[50, 150, 250]] = True
    validation = validation_on(model, simulated(score, outcome))
    for method in ("intercept", "slope"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            recalibration = pg.recalibrate(validation, method=method, folds=3)  # type: ignore[arg-type]
        carried = validation._with_recalibration(recalibration)
        intercept = f"{recalibration.parameters['intercept']:.4g}"
        for text in (str(recalibration), str(carried), carried._repr_html_()):
            assert f"Recalibrated (method {method}): parameters suppressed" in text
            assert intercept not in text
    # A recalibration an export withheld is said to exist.
    withheld = pg.ValidationResult._create(
        model=validation.model,
        problem=validation.problem,
        evaluation=validation.evaluation,
        coverage=validation.coverage,
        diagnostics=validation.diagnostics,
        attrition=validation.attrition,
        source=SITE,
        same_source_as_development=False,
        predictions=None,
        data=None,
        recalibration=None,
        name="site_b",
        provenance=validation.provenance,
        recalibration_withheld="slope",
    )
    assert "Recalibrated (method slope): withheld" in str(withheld)


def _with_extreme_risks(n: int, extreme: Sequence[int], seed: int = 31) -> PredictionData:
    """Simulated data whose model risk is exactly 0 (score -800) or 1 (+800) at ``extreme``."""
    score, outcome = draw(n, 0.0, 1.0, seed)
    for k, row in enumerate(extreme):
        score[row] = -800.0 if k % 2 == 0 else 800.0
        outcome[row] = k % 2 == 1
    return simulated(score, outcome)


def test_risks_of_exactly_0_or_1_leave_the_calibration_fits_undefined(model: pg.Model) -> None:
    # A risk of 0 or 1 has no logit; the slope fitted with such risks clipped at 1e-12
    # depends on the clip, not on the data (review finding T4).
    with np.errstate(over="ignore"):
        validation = validation_on(model, _with_extreme_risks(3_000, list(range(10))))
    risk = risks_of(validation.predictions)
    assert int(np.sum((risk == 0.0) | (risk == 1.0))) == 10
    evaluation = validation.evaluation
    for name in ("calibration_slope", "calibration_in_the_large"):
        assert evaluation.metric(name).value is None
        assert "Some entries have a risk of exactly 0 or 1" in (
            evaluation.metric(name).reason or ""
        )
    # Metrics on the risk scale are unaffected.
    assert evaluation.metric("auroc").value is not None
    assert evaluation.metric("ici").value is not None
    with pytest.raises(DataError, match=r"Some entries have a risk of exactly 0 or 1.*'intercept'"):
        pg.recalibrate(validation, method="slope")
    recalibration = pg.recalibrate(validation, method="intercept")
    assert math.isfinite(recalibration.parameters["intercept"])


def test_the_reason_for_risks_of_0_or_1_gives_no_count(model: pg.Model) -> None:
    # The reason is printed and exported; under a minimum above 5 any count in it
    # could be a small one, so it gives none.
    for extreme in ([3, 4], list(range(7))):
        with np.errstate(over="ignore"):
            validation = validation_on(model, _with_extreme_risks(1_000, extreme))
        reason = validation.evaluation.metric("calibration_slope").reason or ""
        assert reason.startswith("Some entries have a risk of exactly 0 or 1")
        with pytest.raises(DataError, match="Some entries have") as raised:
            pg.recalibrate(validation, method="slope")
        assert f"{len(extreme)} entries" not in reason and "ewer than" not in reason
        assert f" {len(extreme)} " not in str(raised.value)


def test_a_slope_on_equal_risks_says_the_risks_are_equal(model: pg.Model) -> None:
    rng = np.random.default_rng(5)
    data = simulated(np.full(500, -1.0), rng.random(500) < 0.3)
    validation = validation_on(model, data)
    with pytest.raises(DataError, match="Every entry has the same risk") as raised:
        pg.recalibrate(validation, method="slope")
    assert "threshold" not in str(raised.value)


def test_coverage_of_a_model_without_importance_lists_every_input(
    model: pg.Model, no_bootstrap: None
) -> None:
    score, outcome = draw(500, 0.0, 1.0, seed=12)
    validation = pg.validate(model, simulated(score, outcome))
    coverage = validation.coverage.to_pylist()
    assert model.importance is None
    assert [(r["covariate_id"], r["name"], r["importance"]) for r in coverage] == [
        (1, "score", None)
    ]
    # The score is numeric and everyone has it: its mean here is the mean score.
    assert coverage[0]["validation_mean"] == pytest.approx(float(score.mean()), rel=1e-6)
    # Its standardised mean difference from the development scores, by hand (sample
    # standard deviations); with these draws it is 0.101, just above 0.1.
    developed, _ = draw(400, 0.0, 1.0, seed=1)
    pooled = np.sqrt((developed.var(ddof=1) + score.var(ddof=1)) / 2)
    smd = abs(score.mean() - developed.mean()) / pooled
    assert coverage[0]["development_mean"] == pytest.approx(float(developed.mean()), rel=1e-6)
    assert coverage[0]["status"] == ("shifted" if smd > 0.1 else "present")


def test_logs_show_no_count_from_1_to_4(caplog: pytest.LogCaptureFixture) -> None:
    # prognos run turns INFO on to stderr; the fit log printed the outcome count
    # unsuppressed (review finding S13).
    score = np.linspace(-3, 0, 300)
    outcome = np.zeros(300, dtype=bool)
    outcome[[50, 150, 250]] = True
    with caplog.at_level(logging.INFO, logger="prognos"):
        pg.fit(ScoreModel(), simulated(score, outcome, source=None), preprocessing=[])
    fitted = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Fitted")]
    assert fitted == [
        "Fitted ScoreModel on 300 rows with a suppressed number of outcomes and 1 covariates"
    ]
    caplog.clear()
    outcome[:] = True
    outcome[[7, 8]] = False
    with caplog.at_level(logging.INFO, logger="prognos"):
        pg.fit(ScoreModel(), simulated(score, outcome, source=None), preprocessing=[])
    assert "298" not in caplog.text and "suppressed number of outcomes" in caplog.text
