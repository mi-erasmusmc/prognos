"""The survival metric kernels against values computed independently.

Oracles: scikit-survival (concordance, time-dependent AUC, Brier and integrated Brier
scores), Kaplan-Meier by hand, SciPy for the complementary log-log fits, simulated data
with known truth for calibration, and the R PatientLevelPrediction fixture P1a (Cox).

scikit-survival's conventions and how the tests line them up with prognos':

- Time. prognos counts whole days at risk; an entry censored on day d was followed to
  the end of day d, so on one day outcomes come before censoring. scikit-survival takes
  real times and treats an outcome and a censoring at the same time by its own rules.
  The tests give scikit-survival a censored entry's time as ``day + 0.5``, which states
  prognos' order, and ask for horizon ``h`` at time ``h`` (cases ``T <= h``, controls
  ``T > h``, so an entry censored on day ``h`` is a control, as in prognos).
- The censoring distribution. scikit-survival estimates it from ``survival_train``; the
  tests pass the evaluated data there, which is what prognos does. scikit-survival's G is
  right-continuous at the time asked; with the half-day shift its value at an outcome on
  day d counts censoring on days before d, which is prognos' left limit G(d-).
- Tied risks. scikit-survival counts risks within ``tied_tol`` (1e-8) as tied; the tests
  pass ``tied_tol=0``, so only equal risks are tied, as in prognos.
- Uno's C truncation. prognos counts outcomes on or before the last horizon; the tests
  pass ``tau = h + 0.25`` (scikit-survival keeps outcomes before ``tau``).

With those, the numbers agree to rounding error (1e-10 relative is used throughout).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy.optimize import minimize

from prognos._metrics import (
    HORIZON_METRICS,
    BinaryKernel,
    SmoothedCalibration,
    SurvivalKernel,
    _Concordance,
    bootstrap_counts,
    calibration_by_risk_group,
    censoring_curves,
    kaplan_meier_risk,
    survival_calibration_by_risk_group,
    survival_threshold_table,
    threshold_table,
)

FIXTURES = Path(__file__).parent / "fixtures/eunomia-p1a"


def _simulate(
    n: int,
    *,
    seed: int = 0,
    scale: float = 1500.0,
    censor: tuple[float, float] = (60.0, 900.0),
    last: int = 730,
) -> tuple[NDArray[np.int64], NDArray[np.bool_], NDArray[np.float64]]:
    """Exponential times with hazard exp(lp) / scale, uniform censoring, cut at ``last``."""
    rng = np.random.default_rng(seed)
    lp = rng.normal(scale=0.8, size=n)
    t_event = rng.exponential(scale / np.exp(lp))
    t_censor = rng.uniform(*censor, n)
    day = np.maximum(1, np.ceil(np.minimum(t_event, t_censor))).astype(np.int64)
    event = (t_event <= t_censor) & (day <= last)
    return np.minimum(day, last), event, lp


def _risk(lp: NDArray[np.float64], days: int, scale: float = 1500.0) -> NDArray[np.float64]:
    """The true risk by ``days`` of the simulation: 1 - exp(-H)."""
    return -np.expm1(-(days / scale) * np.exp(lp))


def _sksurv(day: NDArray[np.int64], event: NDArray[np.bool_]) -> NDArray[np.void]:
    """scikit-survival's target, with censored entries half a day later (see the module)."""
    pytest.importorskip("sksurv")
    from sksurv.util import Surv

    return Surv.from_arrays(event, np.where(event, day, day + 0.5).astype(np.float64))


def _metric(kernel: SurvivalKernel, values: NDArray[np.float64], name: str, h: int | None) -> float:
    return float(values[kernel.names.index((name, h))])


# --- Kaplan-Meier and the censoring distribution, by hand -------------------------------


def test_censoring_curves_by_hand() -> None:
    # Days 2 (outcome), 2 (censored), 3 (censored), 4 (outcome), 4 (censored), 6 (censored).
    day = np.array([2, 2, 3, 4, 4, 6])
    event = np.array([True, False, False, True, False, False])
    survival, censoring, at_risk = censoring_curves(day, event, np.ones(6), 8)
    # Kaplan-Meier: day 2, 1 outcome of 6 at risk; day 4, 1 of 3.
    assert survival[1] == 1.0
    assert survival[2] == pytest.approx(5 / 6)
    assert survival[3] == pytest.approx(5 / 6)
    assert survival[4] == pytest.approx(5 / 6 * 2 / 3)
    assert survival[6] == pytest.approx(5 / 6 * 2 / 3)
    # Reverse Kaplan-Meier, outcomes first on a day: on day 2, 1 censored of the 5 still
    # without the outcome; day 3, 1 of 4; day 4, 1 of 2; day 6, 1 of 1. G(d-) counts the
    # days before d.
    assert censoring[1] == 1.0
    assert censoring[2] == 1.0
    assert censoring[3] == pytest.approx(4 / 5)
    assert censoring[4] == pytest.approx(4 / 5 * 3 / 4)
    assert censoring[5] == pytest.approx(4 / 5 * 3 / 4 * 1 / 2)
    assert censoring[6] == pytest.approx(4 / 5 * 3 / 4 * 1 / 2)
    assert censoring[7] == 0.0
    assert list(at_risk[1:8]) == [6, 6, 4, 3, 1, 1, 0]


def test_kaplan_meier_risk_and_greenwood_by_hand() -> None:
    day = np.array([2, 2, 3, 4, 4, 6])
    event = np.array([True, False, False, True, False, False])
    risk, variance, known = kaplan_meier_risk(day, event, 5)
    s = 5 / 6 * 2 / 3
    assert risk == pytest.approx(1 - s, abs=1e-15)
    # Greenwood: S^2 * (1 / (6 * 5) + 1 / (3 * 2)).
    assert variance == pytest.approx(s * s * (1 / 30 + 1 / 6), abs=1e-15)
    # Known at day 5: the two outcomes and the one followed to day 6.
    assert known == 3
    # Nobody is followed to day 7 and the curve has not reached 0: not estimable.
    assert math.isnan(kaplan_meier_risk(day, event, 7)[0])


def test_kaplan_meier_matches_scikit_survival() -> None:
    pytest.importorskip("sksurv")
    from sksurv.nonparametric import kaplan_meier_estimator

    day, event, _ = _simulate(500, seed=4)
    times, survival = kaplan_meier_estimator(event, day.astype(np.float64))
    mine, _, _ = censoring_curves(day, event, np.ones(day.size), int(day.max()) + 2)
    for t, s in zip(times, survival, strict=True):
        assert mine[int(t)] == pytest.approx(s, rel=1e-12)


@settings(max_examples=60, deadline=None)
@given(
    days=st.lists(st.integers(1, 30), min_size=2, max_size=40),
    flags=st.lists(st.booleans(), min_size=40, max_size=40),
    horizon=st.integers(1, 30),
)
def test_censoring_weights_add_up_to_the_kaplan_meier_risk(
    days: list[int], flags: list[bool], horizon: int
) -> None:
    """Weighted cases are n F(h) and the weights add up to n, for any data followed to h."""
    day = np.array(days)
    event = np.array(flags[: day.size])
    if day.max() < horizon:
        return
    survival, censoring, _ = censoring_curves(day, event, np.ones(day.size), 32)
    case = event & (day <= horizon)
    control = ~case & (day >= horizon)
    cases = float(np.sum(1.0 / censoring[day[case]]))
    controls = float(np.sum(control)) / censoring[horizon]
    assert cases == pytest.approx(day.size * (1.0 - survival[horizon]), rel=1e-12, abs=1e-12)
    assert cases + controls == pytest.approx(day.size, rel=1e-12)


# --- Concordance --------------------------------------------------------------------------


def _brute_force_harrell(
    day: NDArray[np.int64], event: NDArray[np.bool_], risk: NDArray[np.float64], last: int
) -> float:
    """Every pair, by the definition in prognos' docstring: the oracle of last resort."""
    numerator = denominator = 0.0
    for i in range(day.size):
        if not (event[i] and day[i] <= last):
            continue
        for j in range(day.size):
            if day[j] > day[i] or (day[j] == day[i] and not event[j]):
                denominator += 1
                numerator += 1.0 if risk[i] > risk[j] else 0.5 if risk[i] == risk[j] else 0.0
    return numerator / denominator


@settings(max_examples=80, deadline=None)
@given(
    days=st.lists(st.integers(1, 12), min_size=3, max_size=50),
    flags=st.lists(st.booleans(), min_size=50, max_size=50),
    risks=st.lists(st.integers(0, 6), min_size=50, max_size=50),
)
def test_harrell_and_uno_match_scikit_survival(
    days: list[int], flags: list[bool], risks: list[int]
) -> None:
    """For any data, with many tied days and tied risks."""
    pytest.importorskip("sksurv")
    from sksurv.exceptions import NoComparablePairException
    from sksurv.metrics import concordance_index_censored, concordance_index_ipcw

    day = np.array(days)
    n = day.size
    event = np.array(flags[:n])
    risk = np.array(risks[:n]) / 10.0 + 0.05
    last = int(day.max())
    if not event.any() or np.unique(risk).size < 2:
        return
    kernel = SurvivalKernel(day, event, risk[:, None], (last,))
    values = kernel.metrics().values
    harrell = _metric(kernel, values, "c_index", None)
    try:
        expected = concordance_index_censored(
            event, np.where(event, day, day + 0.5), risk, tied_tol=0.0
        )[0]
    except NoComparablePairException:  # prognos says so too
        expected = math.nan
    if math.isnan(expected):
        assert math.isnan(harrell)
        assert "no pair" in kernel.metrics().reasons[0]
        return
    assert harrell == pytest.approx(expected, rel=1e-10)
    assert harrell == pytest.approx(_brute_force_harrell(day, event, risk, last), rel=1e-10)
    y = _sksurv(day, event)
    uno = concordance_index_ipcw(y, y, risk, tau=last + 0.25, tied_tol=0.0)[0]
    assert _metric(kernel, values, "c_index_uno", None) == pytest.approx(uno, rel=1e-10)


def test_concordance_is_truncated_at_the_last_horizon() -> None:
    pytest.importorskip("sksurv")
    from sksurv.metrics import concordance_index_censored, concordance_index_ipcw

    day, event, lp = _simulate(800, seed=2)
    risk = _risk(lp, 365)
    kernel = SurvivalKernel(day, event, risk[:, None], (365,))
    values = kernel.metrics().values
    # Truncating means outcomes after day 365 are censored there.
    truncated_event = event & (day <= 365)
    truncated_day = np.minimum(day, 365)
    expected = concordance_index_censored(
        truncated_event,
        np.where(truncated_event, truncated_day, truncated_day + 0.5),
        risk,
        tied_tol=0.0,
    )[0]
    assert _metric(kernel, values, "c_index", None) == pytest.approx(expected, rel=1e-10)
    assert _metric(kernel, values, "c_index", None) == pytest.approx(
        _brute_force_harrell(day, event, risk, 365), rel=1e-10
    )
    y = _sksurv(day, event)
    uno = concordance_index_ipcw(y, y, risk, tau=365.25, tied_tol=0.0)[0]
    assert _metric(kernel, values, "c_index_uno", None) == pytest.approx(uno, rel=1e-10)


def test_weighted_concordance_equals_concordance_of_the_repeated_rows() -> None:
    """A bootstrap sample as weights gives the same C as the rows drawn, copied."""
    day, event, lp = _simulate(300, seed=5)
    risk = np.round(_risk(lp, 730), 2)
    kernel = SurvivalKernel(day, event, risk[:, None], (730,))
    kernel.metrics()
    counts = bootstrap_counts(300, np.random.default_rng(1))
    weighted = kernel.metrics(counts).values
    rows = np.repeat(np.arange(300), counts.astype(np.int64))
    copied = SurvivalKernel(day[rows], event[rows], risk[rows, None], (730,))
    again = copied.metrics().values
    for name in ("c_index", "c_index_uno"):
        assert _metric(kernel, weighted, name, None) == pytest.approx(
            _metric(copied, again, name, None), rel=1e-12
        )
    for name in ("auc_at_horizon", "brier", "brier_scaled", "observed_expected_ratio"):
        assert _metric(kernel, weighted, name, 730) == pytest.approx(
            _metric(copied, again, name, 730), rel=1e-12
        )


def test_concordance_is_not_quadratic() -> None:
    """300,000 entries: 4.5e10 pairs could not be visited in this time."""
    day, event, lp = _simulate(300_000, seed=6, last=1825, censor=(30.0, 2500.0))
    start = time.perf_counter()
    concordance = _Concordance(day, event, lp, 1825)
    lower, later = concordance.sums(np.ones(day.size))
    elapsed = time.perf_counter() - start
    assert lower.size == concordance.events.size and later.size == lower.size
    assert elapsed < 20.0


# --- Time-dependent AUC, Brier and integrated Brier ----------------------------------------


def test_auc_brier_and_integrated_brier_match_scikit_survival() -> None:
    pytest.importorskip("sksurv")
    from sksurv.metrics import brier_score, cumulative_dynamic_auc, integrated_brier_score

    day, event, lp = _simulate(2000, seed=1)
    horizons = (90, 365, 600)
    grid = tuple(sorted({round(k * 600 / 20) for k in range(1, 21)}))
    risks = np.column_stack([_risk(lp, h) for h in horizons])
    grid_risks = np.column_stack([_risk(lp, g) for g in grid])
    kernel = SurvivalKernel(day, event, risks, horizons, grid_risks, grid)
    values = kernel.metrics().values
    y = _sksurv(day, event)
    auc, _ = cumulative_dynamic_auc(y, y, risks, list(horizons), tied_tol=0.0)
    _, brier = brier_score(y, y, 1.0 - risks, list(horizons))
    for k, h in enumerate(horizons):
        assert _metric(kernel, values, "auc_at_horizon", h) == pytest.approx(auc[k], rel=1e-10)
        assert _metric(kernel, values, "brier", h) == pytest.approx(brier[k], rel=1e-10)
    integrated = integrated_brier_score(y, y, 1.0 - grid_risks, list(grid))
    assert _metric(kernel, values, "integrated_brier", None) == pytest.approx(integrated, rel=1e-10)


def test_auc_with_tied_risks_matches_scikit_survival() -> None:
    pytest.importorskip("sksurv")
    from sksurv.metrics import cumulative_dynamic_auc

    day, event, lp = _simulate(1500, seed=7)
    risks = np.round(np.column_stack([_risk(lp, 180), _risk(lp, 365)]), 2)
    kernel = SurvivalKernel(day, event, risks, (180, 365))
    values = kernel.metrics().values
    y = _sksurv(day, event)
    auc, _ = cumulative_dynamic_auc(y, y, risks, [180, 365], tied_tol=0.0)
    assert _metric(kernel, values, "auc_at_horizon", 180) == pytest.approx(auc[0], rel=1e-10)
    assert _metric(kernel, values, "auc_at_horizon", 365) == pytest.approx(auc[1], rel=1e-10)


def test_scaled_brier_is_against_the_kaplan_meier_risk() -> None:
    pytest.importorskip("sksurv")
    from sksurv.metrics import brier_score
    from sksurv.nonparametric import kaplan_meier_estimator

    day, event, lp = _simulate(1000, seed=8)
    risk = _risk(lp, 365)
    kernel = SurvivalKernel(day, event, risk[:, None], (365,))
    values = kernel.metrics().values
    y = _sksurv(day, event)
    times, survival = kaplan_meier_estimator(event, day.astype(np.float64))
    f = 1.0 - survival[np.searchsorted(times, 365, side="right") - 1]
    # The Brier score of everyone given the Kaplan-Meier risk, by scikit-survival.
    _, null = brier_score(y, y, np.full((day.size, 1), 1.0 - f), [365])
    assert null[0] == pytest.approx(f * (1 - f), rel=1e-10)
    brier = _metric(kernel, values, "brier", 365)
    assert _metric(kernel, values, "brier_scaled", 365) == pytest.approx(
        1 - brier / null[0], rel=1e-10
    )
    assert _metric(kernel, values, "observed_minus_expected", 365) == pytest.approx(
        f - risk.mean(), abs=1e-12
    )
    assert _metric(kernel, values, "observed_expected_ratio", 365) == pytest.approx(
        f * day.size / risk.sum(), rel=1e-12
    )


# --- Calibration fits ------------------------------------------------------------------


def _scipy_cloglog_fit(
    risk: NDArray[np.float64], case: NDArray[np.bool_], weight: NDArray[np.float64], *, slope: bool
) -> tuple[float, float]:
    """Weighted binomial regression with the cloglog link, by SciPy's optimiser."""
    x = np.log(-np.log1p(-risk))

    def negative_log_likelihood(theta: NDArray[np.float64]) -> float:
        a, b = (theta[0], theta[1]) if slope else (theta[0], 1.0)
        mu = np.exp(a + b * x)
        ll = np.where(case, np.log(-np.expm1(-mu)), -mu)
        return -float(np.sum(weight * ll))

    start = np.array([0.0, 1.0]) if slope else np.array([0.0])
    result = minimize(
        negative_log_likelihood,
        start,
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000},
    )
    return float(result.x[0]), float(result.x[1]) if slope else 1.0


def test_calibration_fits_match_a_scipy_fit_with_scikit_survival_weights() -> None:
    pytest.importorskip("sksurv")
    from sksurv.nonparametric import CensoringDistributionEstimator

    day, event, lp = _simulate(3000, seed=9)
    h = 365
    risk = -np.expm1(-1.3 * (h / 1500.0) * np.exp(0.8 * lp))  # off on purpose
    kernel = SurvivalKernel(day, event, risk[:, None], (h,))
    values = kernel.metrics().values
    # Censoring weights from scikit-survival's reverse Kaplan-Meier on the evaluated data.
    y = _sksurv(day, event)
    censoring = CensoringDistributionEstimator().fit(y)
    case = event & (day <= h)
    control = ~case & (day >= h)
    g_day = censoring.predict_proba(np.where(case, day, h).astype(np.float64))
    g_h = censoring.predict_proba(np.array([float(h)]))[0]
    weight = np.where(case, 1.0 / g_day, np.where(control, 1.0 / g_h, 0.0))
    intercept, _ = _scipy_cloglog_fit(risk, case, weight, slope=False)
    a, b = _scipy_cloglog_fit(risk, case, weight, slope=True)
    assert _metric(kernel, values, "calibration_in_the_large", h) == pytest.approx(
        intercept, abs=1e-6
    )
    assert _metric(kernel, values, "calibration_slope", h) == pytest.approx(b, abs=1e-6)
    assert kernel.recalibration(0, method="slope")[:2] == pytest.approx((a, b), abs=1e-6)


def test_calibration_with_known_truth() -> None:
    """True risks: observed over expected near 1, slope near 1. Off by known factors: seen.

    20,000 people, about a third censored before the last horizon. A model whose
    cumulative hazard is twice the true one has cloglog intercept -log 2 and slope 1; one
    whose linear predictor is 1.25 times the true one has slope 1 / 1.25. Tolerances are
    about three standard errors at this size (from the bootstrap of the same data: 0.02
    for the ratio, 0.025 for the slope, 0.02 for the intercept).
    """
    day, event, lp = _simulate(20_000, seed=10, censor=(30.0, 1500.0))
    h = 600
    truth = _risk(lp, h)
    doubled = -np.expm1(-2.0 * (h / 1500.0) * np.exp(lp))
    steep = -np.expm1(-(h / 1500.0) * np.exp(1.25 * lp))
    risks = np.column_stack([truth, doubled, steep])
    for k, risk in enumerate(risks.T):
        kernel = SurvivalKernel(day, event, risk[:, None], (h,), smoothed=True)
        values = kernel.metrics().values
        got = {name: _metric(kernel, values, name, h) for name in HORIZON_METRICS}
        if k == 0:
            assert got["observed_expected_ratio"] == pytest.approx(1.0, abs=0.06)
            assert got["calibration_slope"] == pytest.approx(1.0, abs=0.075)
            assert got["calibration_in_the_large"] == pytest.approx(0.0, abs=0.06)
            assert _metric(kernel, values, "ici", h) < 0.02
        elif k == 1:
            assert got["calibration_in_the_large"] == pytest.approx(-math.log(2.0), abs=0.06)
            assert got["calibration_slope"] == pytest.approx(1.0, abs=0.075)
            assert got["observed_expected_ratio"] < 0.75
            assert _metric(kernel, values, "ici", h) > 0.05
        else:
            assert got["calibration_slope"] == pytest.approx(1 / 1.25, abs=0.06)


# --- Equal to the binary metrics without censoring before the horizon ----------------------


def test_without_censoring_before_the_horizon_survival_metrics_are_binary_metrics() -> None:
    rng = np.random.default_rng(11)
    n = 1500
    lp = rng.normal(size=n)
    t_event = rng.exponential(900 / np.exp(lp))
    # Censoring only on or after the horizon (day 365): status at 365 is known for all.
    t_censor = rng.uniform(365, 800, n)
    day = np.maximum(1, np.ceil(np.minimum(t_event, t_censor))).astype(np.int64)
    event = t_event <= t_censor
    h = 365
    risk = _risk(lp, h, scale=900.0)
    outcome = event & (day <= h)
    kernel = SurvivalKernel(day, event, risk[:, None], (h,), smoothed=True)
    values = kernel.metrics().values
    binary, _ = BinaryKernel(risk, outcome).metrics()
    pairs = {
        "auc_at_horizon": "auroc",
        "brier": "brier",
        "brier_scaled": "brier_scaled",
        "observed_minus_expected": "observed_minus_expected",
        "observed_expected_ratio": "observed_expected_ratio",
    }
    names = (
        "auroc",
        "auprc",
        "brier",
        "brier_scaled",
        "observed_minus_expected",
        "calibration_in_the_large",
        "calibration_slope",
        "observed_expected_ratio",
    )
    for survival_name, binary_name in pairs.items():
        assert _metric(kernel, values, survival_name, h) == pytest.approx(
            binary[names.index(binary_name)], rel=1e-12, abs=1e-14
        )
    smoothed, curve, _ = SmoothedCalibration(risk, outcome).estimate()
    for j, name in enumerate(("ici", "e50", "e90")):
        assert _metric(kernel, values, name, h) == pytest.approx(smoothed[j], rel=1e-10)
    np.testing.assert_allclose(kernel.metrics().curves[0], curve, rtol=1e-10)
    # The cloglog fits are binary cloglog regressions then (not the logistic ones).
    intercept, _ = _scipy_cloglog_fit(risk, outcome, np.ones(n), slope=False)
    _, b = _scipy_cloglog_fit(risk, outcome, np.ones(n), slope=True)
    assert _metric(kernel, values, "calibration_in_the_large", h) == pytest.approx(
        intercept, abs=1e-6
    )
    assert _metric(kernel, values, "calibration_slope", h) == pytest.approx(b, abs=1e-6)
    # The tables too.
    case = outcome
    control = ~outcome
    survival_grid = survival_threshold_table(risk, case, control, np.ones(n))
    binary_grid = threshold_table(risk, outcome)
    for name, column in binary_grid.items():
        np.testing.assert_allclose(survival_grid[name], column, rtol=1e-12, equal_nan=True)
    survival_groups = survival_calibration_by_risk_group(risk, day, event, h, 0.95)
    binary_groups = calibration_by_risk_group(risk, outcome, 0.95)
    for name, column in binary_groups.items():
        np.testing.assert_allclose(survival_groups[name], column, rtol=1e-10)


# --- Thresholds under censoring -------------------------------------------------------------


def test_threshold_table_is_censoring_weighted_and_lies_on_the_roc_curve() -> None:
    day, event, lp = _simulate(2000, seed=12)
    h = 365
    risk = _risk(lp, h)
    kernel = SurvivalKernel(day, event, risk[:, None], (h,))
    values = kernel.metrics().values
    survival, censoring, _ = censoring_curves(day, event, np.ones(day.size), int(day.max()) + 2)
    case = event & (day <= h)
    control = ~case & (day >= h)
    weight = np.where(case, 1 / censoring[day], np.where(control, 1 / censoring[h], 0.0))
    table = survival_threshold_table(risk, case, control, weight, np.sort(np.unique(risk)))
    # The (1 - specificity, sensitivity) points at every distinct risk trace the ROC curve
    # whose area is auc_at_horizon (trapezoids, from (0, 0) to (1, 1)).
    fpr = np.concatenate([[0.0], (1 - table["specificity"])[::-1], [1.0]])
    tpr = np.concatenate([[0.0], table["sensitivity"][::-1], [1.0]])
    area = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    assert area == pytest.approx(_metric(kernel, values, "auc_at_horizon", h), rel=1e-10)
    # The four estimated counts add up to everyone; cases to n times the Kaplan-Meier risk.
    total = table["true_positives"] + table["false_negatives"]
    assert np.all(total == round(day.size * (1 - survival[h])))
    everyone = total + table["false_positives"] + table["true_negatives"]
    assert np.all(np.abs(everyone - day.size) <= 1)


# --- Missing with a reason -------------------------------------------------------------


def test_undefined_metrics_are_missing_with_reasons() -> None:
    day, event, _ = _simulate(200, seed=13)
    kernel = SurvivalKernel(day, event, np.full((200, 1), 0.3), (365,))
    estimate = kernel.metrics()
    for name in ("c_index", "c_index_uno"):
        j = kernel.names.index((name, None))
        assert math.isnan(estimate.values[j]) and "same risk" in estimate.reasons[j]
    j = kernel.names.index(("auc_at_horizon", 365))
    assert math.isnan(estimate.values[j]) and "same risk" in estimate.reasons[j]
    assert not math.isnan(_metric(kernel, estimate.values, "brier", 365))
    j = kernel.names.index(("integrated_brier", None))
    assert "grid" in estimate.reasons[j]

    # No outcome before the horizon.
    late = np.full(200, 700)
    events = np.ones(200, dtype=bool)
    kernel = SurvivalKernel(late, events, np.linspace(0.1, 0.5, 200)[:, None], (365,))
    estimate = kernel.metrics()
    for name in ("auc_at_horizon", "brier_scaled", "calibration_slope", "calibration_in_the_large"):
        j = kernel.names.index((name, 365))
        assert math.isnan(estimate.values[j])
        assert "No entry has the outcome by day 365" in estimate.reasons[j]
    assert _metric(kernel, estimate.values, "observed_expected_ratio", 365) == 0.0

    # Everyone censored before the horizon (as in a subgroup; evaluate refuses it for all).
    early = np.full(200, 100)
    kernel = SurvivalKernel(early, np.zeros(200, bool), np.linspace(0.1, 0.5, 200)[:, None], (365,))
    estimate = kernel.metrics()
    j = kernel.names.index(("brier", 365))
    assert math.isnan(estimate.values[j]) and "followed to day 365" in estimate.reasons[j]


# --- The R fixture (P1a, Cox, test and training sets) ------------------------------------


_PREDICTIONS = {"Test": "cox_prediction_test.parquet", "Train": "cox_prediction_train_cv.parquet"}


def _fixture(kind: str) -> tuple[NDArray[np.int64], NDArray[np.bool_], NDArray[np.float64]]:
    table = pq.read_table(FIXTURES / _PREDICTIONS[kind])
    day = table["survivalTime"].to_numpy().astype(np.int64)
    event = table["outcomeCount"].to_numpy() > 0
    return day, event, table["value"].to_numpy().astype(np.float64)


def _r_statistic(kind: str, name: str) -> float:
    rows = pq.read_table(FIXTURES / "cox_eval_evaluationStatistics.parquet").to_pylist()
    return float(next(r["value"] for r in rows if r["evaluation"] == kind and r["metric"] == name))


@pytest.mark.parametrize("kind", ["Test", "Train"])
def test_r_fixture_harrell_c_and_kaplan_meier(kind: str) -> None:
    """Where R's definition is prognos': Harrell's C and the Kaplan-Meier risk at 365 days.

    R stores the C-statistic rounded to 5 digits; its time-at-risk ends on day 365, so
    truncating at 365 changes nothing. R's "Survival" at 365 is the Kaplan-Meier risk
    (1 - S), stored unrounded. Not compared: R's E-statistic and E90 (from polspline's
    hare, not a censoring-weighted loess), its C-statistic interval (not a bootstrap over
    people), and its net benefit (Kaplan-Meier within the flagged entries, where prognos
    weighs by the censoring distribution of everyone).
    """
    day, event, risk = _fixture(kind)
    kernel = SurvivalKernel(day, event, risk[:, None], (365,))
    values = kernel.metrics().values
    assert day.size == int(_r_statistic(kind, "populationSize"))
    assert int(event.sum()) == int(_r_statistic(kind, "outcomeCount"))
    assert round(_metric(kernel, values, "c_index", None), 5) == pytest.approx(
        _r_statistic(kind, "C-statistic"), abs=1e-12
    )
    observed = _metric(kernel, values, "observed_minus_expected", 365) + risk.mean()
    assert observed == pytest.approx(_r_statistic(kind, "Survival"), abs=1e-12)


@pytest.mark.parametrize("kind", ["Test", "Train"])
def test_r_fixture_kaplan_meier_by_risk_group(kind: str) -> None:
    """R's calibration groups (consecutive risks, sizes PersonCountAtRisk): same KM risk."""
    day, event, risk = _fixture(kind)
    groups = [
        r
        for r in pq.read_table(FIXTURES / "cox_eval_calibrationSummary.parquet").to_pylist()
        if r["evaluation"] == kind
    ]
    order = np.argsort(risk, kind="stable")
    start = 0
    for group in groups:
        rows = order[start : start + int(group["PersonCountAtRisk"])]
        start += rows.size
        assert risk[rows].mean() == pytest.approx(group["averagePredictedProbability"], rel=1e-12)
        observed, _, _ = kaplan_meier_risk(day[rows], event[rows], 365)
        assert observed == pytest.approx(group["observedIncidence"], abs=1e-12)
    assert start == day.size


def test_cloglog_controls_and_extreme_risk_recalibration_guards() -> None:
    # A control with risk 0.999999 pushes a + cloglog(r) above the old 5.0 clip during
    # survival cloglog calibration/recalibration fits (MLE intercept is ~2.6567 vs biased ~3.312).
    day = np.full(500, 365, dtype=np.int64)
    event = np.array([True] * 250 + [False] * 250)
    risk = np.array([0.01] * 499 + [0.999999], dtype=np.float64)
    kernel = SurvivalKernel(day, event, risk[:, None], (365,))
    intercept, slope, reason = kernel.recalibration(0, method="intercept")
    assert reason is None and slope == 1.0
    assert intercept == pytest.approx(2.656728, abs=1e-4)

    # Extreme risks (0 or 1 within 1e-12) on known rows refuse slope AND intercept recalibration.
    day_s = np.array([10, 10, 10, 10, 10, 10], dtype=np.int64)
    event_s = np.array([True, True, True, False, False, False])
    extreme_risk = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    extreme_kernel = SurvivalKernel(day_s, event_s, extreme_risk[:, None], (10,))
    for method in ("slope", "intercept"):
        a, b, why = extreme_kernel.recalibration(0, method=method)
        assert math.isnan(a) and math.isnan(b)
        assert why is not None and "0 or 1" in why
    est = extreme_kernel.metrics()
    for m in ("calibration_in_the_large", "calibration_slope"):
        assert math.isnan(_metric(extreme_kernel, est.values, m, 10))

    # A row censored before the horizon with extreme risk does not block known rows.
    mixed_day = np.array([2, 10, 10, 10, 10, 10], dtype=np.int64)
    mixed_event = np.array([False, True, True, False, False, False])
    mixed_risk = np.array([0.0, 0.2, 0.4, 0.3, 0.5, 0.6])
    mixed_kernel = SurvivalKernel(mixed_day, mixed_event, mixed_risk[:, None], (10,))
    est_mixed = mixed_kernel.metrics()
    assert math.isfinite(_metric(mixed_kernel, est_mixed.values, "calibration_in_the_large", 10))
    assert math.isfinite(_metric(mixed_kernel, est_mixed.values, "calibration_slope", 10))
    a_mix, b_mix, why_mix = mixed_kernel.recalibration(0, method="intercept")
    assert why_mix is None and math.isfinite(a_mix) and b_mix == 1.0


def test_kernel_grid_beyond_horizon_and_zero_survival_at_risk_zero() -> None:
    day, event, lp = _simulate(120, seed=7, last=200)
    risk_h = _risk(lp, 100)[:, None]
    grid = (50, 150)
    grid_risks = np.column_stack([_risk(lp, g) for g in grid])
    kernel = SurvivalKernel(day, event, risk_h, (100,), grid_risks=grid_risks, grid=grid)
    est = kernel.metrics()
    assert math.isfinite(_metric(kernel, est.values, "integrated_brier", None))

    # Everyone experiences the outcome before horizon 20 (at_risk[20] == 0, survival[20] == 0).
    all_dead_day = np.array([5, 10, 12, 15], dtype=np.int64)
    all_dead_event = np.array([True, True, True, True])
    all_dead_risk = np.array([[0.2], [0.4], [0.6], [0.8]])
    k_dead = SurvivalKernel(all_dead_day, all_dead_event, all_dead_risk, (20,))
    dead_est = k_dead.metrics()
    assert _metric(k_dead, dead_est.values, "brier", 20) == pytest.approx(
        float(np.mean((1.0 - all_dead_risk[:, 0]) ** 2))
    )
    assert _metric(k_dead, dead_est.values, "observed_minus_expected", 20) == pytest.approx(
        1.0 - float(np.mean(all_dead_risk[:, 0]))
    )
    assert math.isnan(_metric(k_dead, dead_est.values, "auc_at_horizon", 20))

    # Same survival == 0 and at_risk == 0 on the final grid day still computes integrated_brier.
    k_dead_grid = SurvivalKernel(
        all_dead_day,
        all_dead_event,
        all_dead_risk,
        (20,),
        grid_risks=np.column_stack([all_dead_risk[:, 0] * 0.5, all_dead_risk[:, 0]]),
        grid=(10, 20),
    )
    assert math.isfinite(
        _metric(k_dead_grid, k_dead_grid.metrics().values, "integrated_brier", None)
    )
