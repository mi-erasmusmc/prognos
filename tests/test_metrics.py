from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from prognos._metrics import (
    BINARY_METRICS,
    CURVE_GRID,
    THRESHOLD_GRID,
    BinaryKernel,
    SmoothedCalibration,
    bootstrap_counts,
    calibration_by_risk_group,
    percentile_interval,
    threshold_table,
    wilson_interval,
)

AUROC, AUPRC, BRIER, SCALED, OME, CITL, SLOPE, OE, LOG_LOSS = range(len(BINARY_METRICS))


def _data(
    seed: int, n: int, *, ties: bool, extremes: bool
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    rng = np.random.default_rng(seed)
    risk = rng.beta(0.7, 3.0, n)
    if ties:
        risk = np.round(risk, 2)
    if extremes:
        risk[: n // 20] = 0.0
        risk[n // 20 : n // 10] = 1.0
    outcome = rng.random(n) < np.clip(risk, 0.02, 0.98)
    return risk, outcome


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("extremes", [False, True])
def test_kernel_matches_scikit_learn(seed: int, ties: bool, extremes: bool) -> None:
    risk, outcome = _data(seed, 3000, ties=ties, extremes=extremes)
    values, reasons = BinaryKernel(risk, outcome).metrics()
    if np.any((risk == 0.0) | (risk == 1.0)):
        # A risk of exactly 0 or 1 (given, or from rounding to ties) has no logit, so
        # the logistic calibration fits are not made (milestone 4 review, T4); the
        # other metrics are.
        assert set(reasons) == {"calibration_in_the_large", "calibration_slope"}
        assert all("risk of exactly 0 or 1" in why for why in reasons.values())
    else:
        assert reasons == {}
    assert values[AUROC] == pytest.approx(roc_auc_score(outcome, risk), abs=1e-12)
    assert values[AUPRC] == pytest.approx(average_precision_score(outcome, risk), abs=1e-12)
    assert values[BRIER] == pytest.approx(brier_score_loss(outcome, risk), abs=1e-12)


def test_scaled_brier_ome_and_observed_expected_follow_their_definitions() -> None:
    risk, outcome = _data(7, 2000, ties=False, extremes=False)
    values, _ = BinaryKernel(risk, outcome).metrics()
    prevalence = outcome.mean()
    brier = np.mean((risk - outcome) ** 2)
    assert values[SCALED] == pytest.approx(1 - brier / (prevalence * (1 - prevalence)))
    assert values[OME] == pytest.approx(prevalence - risk.mean())
    assert values[OE] == pytest.approx(outcome.sum() / risk.sum())


def test_calibration_slope_matches_unpenalised_logistic_regression() -> None:
    from sklearn.linear_model import LogisticRegression

    risk, outcome = _data(3, 4000, ties=False, extremes=False)
    values, _ = BinaryKernel(risk, outcome).metrics()
    logit = np.log(risk) - np.log1p(-risk)
    reference = LogisticRegression(C=np.inf, tol=1e-12, max_iter=10_000)
    reference.fit(logit.reshape(-1, 1), outcome)
    assert values[SLOPE] == pytest.approx(reference.coef_[0, 0], abs=1e-6)


def test_calibration_in_the_large_solves_the_score_equation_with_slope_one() -> None:
    risk, outcome = _data(4, 4000, ties=False, extremes=False)
    values, _ = BinaryKernel(risk, outcome).metrics()
    logit = np.log(risk) - np.log1p(-risk)
    fitted = 1.0 / (1.0 + np.exp(-(values[CITL] + logit)))
    assert np.sum(outcome - fitted) == pytest.approx(0.0, abs=1e-8)


def test_calibrated_risks_have_intercept_zero_and_slope_one() -> None:
    rng = np.random.default_rng(5)
    risk = rng.uniform(0.05, 0.6, 200_000)
    outcome = rng.random(risk.size) < risk
    values, _ = BinaryKernel(risk, outcome).metrics()
    assert values[CITL] == pytest.approx(0.0, abs=0.02)
    assert values[SLOPE] == pytest.approx(1.0, abs=0.03)


def test_integer_weights_equal_repeating_rows() -> None:
    risk, outcome = _data(9, 500, ties=True, extremes=False)
    counts = np.random.default_rng(1).integers(0, 4, risk.size).astype(np.float64)
    kernel = BinaryKernel(risk, outcome)
    kernel.metrics()
    weighted, _ = kernel.metrics(counts)
    repeat = counts.astype(np.int64)
    expanded, _ = BinaryKernel(np.repeat(risk, repeat), np.repeat(outcome, repeat)).metrics()
    np.testing.assert_allclose(weighted[:5], expanded[:5], rtol=0, atol=1e-12)
    np.testing.assert_allclose(weighted[OE], expanded[OE], rtol=0, atol=1e-12)
    # The bootstrap fits stop once a Newton step is small; what is left is far smaller.
    np.testing.assert_allclose(weighted[[CITL, SLOPE]], expanded[[CITL, SLOPE]], atol=1e-4)


def test_one_class_gives_missing_metrics_with_reasons() -> None:
    risk = np.linspace(0.1, 0.9, 50)
    values, reasons = BinaryKernel(risk, np.zeros(50, dtype=bool)).metrics()
    for name in (
        "auroc",
        "auprc",
        "brier_scaled",
        "calibration_in_the_large",
        "calibration_slope",
    ):
        assert math.isnan(values[BINARY_METRICS.index(name)])
        assert "no entries with the outcome" in reasons[name]
    assert values[BRIER] == pytest.approx(np.mean(risk**2))


def test_constant_risk_leaves_auroc_and_slope_missing() -> None:
    risk = np.full(100, 0.3)
    outcome = np.arange(100) < 30
    values, reasons = BinaryKernel(risk, outcome).metrics()
    assert math.isnan(values[AUROC]) and "same risk" in reasons["auroc"]
    assert math.isnan(values[SLOPE]) and "same risk" in reasons["calibration_slope"]
    assert values[CITL] == pytest.approx(0.0, abs=1e-9)
    assert values[AUPRC] == pytest.approx(0.3)


def test_perfect_separation_leaves_slope_missing() -> None:
    risk = np.linspace(0.01, 0.99, 40)
    outcome = risk > 0.5
    values, reasons = BinaryKernel(risk, outcome).metrics()
    assert values[AUROC] == 1.0
    assert math.isnan(values[SLOPE])
    assert "did not converge" in reasons["calibration_slope"]
    assert "separates" in reasons["calibration_slope"]


def test_no_rows_gives_every_metric_missing() -> None:
    values, reasons = BinaryKernel(np.zeros(0), np.zeros(0, dtype=bool)).metrics()
    assert np.isnan(values).all()
    assert set(reasons) == set(BINARY_METRICS)


def test_bootstrap_counts_draw_as_many_people_as_there_are() -> None:
    counts = bootstrap_counts(1000, np.random.default_rng(0))
    assert counts.shape == (1000,)
    assert counts.sum() == 1000
    assert (counts >= 0).all()


def test_percentile_interval_ignores_undefined_samples() -> None:
    samples = np.column_stack([np.arange(101.0), np.full(101, np.nan)])
    samples[0, 0] = np.nan
    lower, upper = percentile_interval(samples, 0.9)
    assert lower[0] == pytest.approx(np.quantile(np.arange(1.0, 101.0), 0.05))
    assert upper[0] == pytest.approx(np.quantile(np.arange(1.0, 101.0), 0.95))
    assert math.isnan(lower[1]) and math.isnan(upper[1])


def test_wilson_interval_matches_known_value() -> None:
    lower, upper = wilson_interval(np.array([10.0]), np.array([100.0]), 0.95)
    assert lower[0] == pytest.approx(0.0552, abs=1e-4)
    assert upper[0] == pytest.approx(0.1744, abs=1e-4)


def test_calibration_by_risk_group_partitions_the_rows() -> None:
    risk, outcome = _data(2, 1000, ties=True, extremes=False)
    table = calibration_by_risk_group(risk, outcome, 0.95)
    assert table["n"].sum() == risk.size
    assert table["n_outcomes"].sum() == outcome.sum()
    assert np.all(np.diff(table["mean_risk"]) > 0)
    assert np.all(table["lower"] <= table["observed_risk"])
    assert np.all(table["observed_risk"] <= table["upper"])


def test_calibration_groups_merged_by_ties_are_numbered_without_gaps() -> None:
    risk = np.repeat([0.1, 0.2], [700, 300])
    table = calibration_by_risk_group(risk, np.zeros(1000, dtype=bool), 0.95)
    assert list(table["n"]) == [700, 300]
    assert list(table["risk_group"]) == [1, 2]
    assert list(table["min_risk"]) == [0.1, 0.2] and list(table["max_risk"]) == [0.1, 0.2]


def test_calibration_groups_cover_disjoint_increasing_risk_ranges() -> None:
    risk, outcome = _data(3, 1000, ties=True, extremes=True)
    table = calibration_by_risk_group(risk, outcome, 0.95)
    assert np.all(table["min_risk"] <= table["max_risk"])
    assert np.all(table["max_risk"][:-1] < table["min_risk"][1:])


def test_threshold_table_counts_and_net_benefit() -> None:
    risk, outcome = _data(6, 800, ties=True, extremes=True)
    table = threshold_table(risk, outcome)
    assert np.array_equal(table["threshold"], THRESHOLD_GRID)
    i = int(np.flatnonzero(np.isclose(THRESHOLD_GRID, 0.2))[0])
    flagged = risk >= 0.2
    tp = int(np.sum(flagged & outcome))
    fp = int(np.sum(flagged & ~outcome))
    assert table["true_positives"][i] == tp
    assert table["false_positives"][i] == fp
    assert table["true_negatives"][i] + table["false_negatives"][i] == np.sum(~flagged)
    assert table["net_benefit"][i] == pytest.approx(tp / 800 - fp / 800 * 0.2 / 0.8)
    assert table["sensitivity"][i] == pytest.approx(tp / outcome.sum())


# Risks on a grid of thousandths, so that a transform cannot merge two risks by rounding.
risks = st.lists(st.integers(1, 999).map(lambda k: k / 1000), min_size=10, max_size=60)


@settings(max_examples=60, deadline=None)
@given(risks, st.integers(0, 2**32 - 1))
def test_auroc_is_unchanged_by_a_monotone_transform(risk_list: list[float], seed: int) -> None:
    risk = np.array(risk_list)
    outcome = np.random.default_rng(seed).random(risk.size) < 0.4
    if outcome.all() or not outcome.any() or np.ptp(risk) == 0:
        return
    before = BinaryKernel(risk, outcome).metrics()[0][AUROC]
    after = BinaryKernel(risk**3, outcome).metrics()[0][AUROC]
    assert after == pytest.approx(before, abs=1e-12)


@settings(max_examples=60, deadline=None)
@given(risks, st.integers(0, 2**32 - 1), st.floats(1.5, 4.0))
def test_multiplying_the_odds_changes_calibration_in_the_large_not_auroc(
    risk_list: list[float], seed: int, factor: float
) -> None:
    risk = np.array(risk_list)
    outcome = np.random.default_rng(seed).random(risk.size) < 0.4
    if outcome.all() or not outcome.any() or np.ptp(risk) == 0:
        return
    odds = risk / (1 - risk) * factor
    shifted = odds / (1 + odds)
    before = BinaryKernel(risk, outcome).metrics()[0]
    after = BinaryKernel(shifted, outcome).metrics()[0]
    assert after[AUROC] == pytest.approx(before[AUROC], abs=1e-12)
    # Higher odds for everyone raise every risk, so both O-E and CITL fall.
    assert after[OME] < before[OME]
    assert after[CITL] < before[CITL]


def test_quantile_with_counts_equals_quantile_of_repeated_values() -> None:
    from prognos._metrics import _quantile_with_counts

    rng = np.random.default_rng(0)
    values = rng.random(40)
    counts = rng.integers(1, 5, 40).astype(np.float64)
    expanded = np.repeat(values, counts.astype(np.int64))
    result = _quantile_with_counts(values, counts, (0.5, 0.9))
    np.testing.assert_allclose(result, np.quantile(expanded, [0.5, 0.9]), atol=1e-15)


def test_smoothed_calibration_with_counts_equals_repeating_rows() -> None:
    risk, outcome = _data(11, 300, ties=True, extremes=False)
    counts = np.random.default_rng(2).integers(0, 3, risk.size).astype(np.float64)
    repeat = counts.astype(np.int64)
    weighted = SmoothedCalibration(risk, outcome).estimate(counts)
    expanded = SmoothedCalibration(np.repeat(risk, repeat), np.repeat(outcome, repeat)).estimate()
    np.testing.assert_allclose(weighted[0], expanded[0], atol=1e-12)
    np.testing.assert_allclose(weighted[1], expanded[1], atol=1e-12)


def test_smoothed_calibration_is_small_for_calibrated_risks() -> None:
    rng = np.random.default_rng(8)
    risk = rng.uniform(0.05, 0.6, 100_000)
    outcome = rng.random(risk.size) < risk
    metrics, curve, reason = SmoothedCalibration(risk, outcome).estimate()
    assert reason is None
    assert metrics[0] < 0.01
    assert metrics[1] <= metrics[2]
    inside = (CURVE_GRID > 0.05) & (CURVE_GRID < 0.6)
    np.testing.assert_allclose(curve[inside], CURVE_GRID[inside], atol=0.03)
    assert np.isnan(curve[CURVE_GRID > 0.6]).all()


def test_binning_many_risks_changes_the_ici_very_little() -> None:
    rng = np.random.default_rng(9)
    risk = rng.beta(1.0, 5.0, 6000)
    outcome = rng.random(risk.size) < np.clip(risk * 1.3, 0, 1)
    binned = SmoothedCalibration(risk, outcome).estimate()[0]
    exact = SmoothedCalibration(np.round(risk, 3), outcome).estimate()[0]
    np.testing.assert_allclose(binned, exact, atol=2e-3)


def test_the_smoothed_curve_stays_between_0_and_1_and_is_not_drawn_between_clusters() -> None:
    # Found while integrating milestone 3: a model with a few distinct risks gave smoothed
    # observed risks of -0.23 between clusters of risks, where nobody was predicted.
    from prognos._metrics import CURVE_GRID

    rng = np.random.default_rng(3)
    risk = rng.choice([0.05, 0.06, 0.2, 0.21, 0.22, 0.6, 0.61, 0.9], size=400)
    outcome = rng.random(400) < risk
    metrics, curve, reason = SmoothedCalibration(risk, outcome).estimate()
    assert reason is None and np.isfinite(metrics).all()
    shown = np.isfinite(curve)
    assert ((curve[shown] >= 0.0) & (curve[shown] <= 1.0)).all()
    seen = np.unique(risk)
    distance = np.abs(CURVE_GRID[:, None] - seen[None, :]).min(axis=1)
    np.testing.assert_array_equal(shown, distance <= 0.005 + 1e-12)
    assert not shown[40]  # nobody has a risk near 0.40


def _under_predicting(factor: float) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    # The milestone 3 reviewer's case: true risks Beta(2, 40), predictions a fraction.
    rng = np.random.default_rng(7)
    true = rng.beta(2, 40, 5000)
    outcome = rng.random(true.size) < true
    return np.clip(true / factor, 1e-6, 0.999), outcome


@pytest.mark.parametrize("factor", [0.25, 0.5, 3.0, 6.0, 8.0, 20.0])
def test_recalibration_fits_converge_for_strongly_miscalibrated_risks(factor: float) -> None:
    from scipy.optimize import minimize_scalar
    from sklearn.linear_model import LogisticRegression

    risk, outcome = _under_predicting(factor)
    values, reasons = BinaryKernel(risk, outcome).metrics()
    assert "calibration_in_the_large" not in reasons
    assert "calibration_slope" not in reasons
    logit = np.log(risk) - np.log1p(-risk)
    y = outcome.astype(np.float64)
    reference = minimize_scalar(
        lambda a: -np.sum(y * (a + logit) - np.logaddexp(0.0, a + logit)),
        bounds=(-20, 20),
        method="bounded",
        options={"xatol": 1e-10},
    )
    assert values[CITL] == pytest.approx(reference.x, abs=1e-6)
    free = LogisticRegression(C=np.inf, tol=1e-12, max_iter=10_000)
    free.fit(logit.reshape(-1, 1), outcome)
    assert values[SLOPE] == pytest.approx(free.coef_[0, 0], abs=1e-5)


def test_bootstrap_recalibration_fits_converge_for_strongly_miscalibrated_risks() -> None:
    risk, outcome = _under_predicting(8.0)
    kernel = BinaryKernel(risk, outcome)
    point, _ = kernel.metrics()
    rng = np.random.default_rng(3)
    for _ in range(20):
        values, reasons = kernel.metrics(bootstrap_counts(risk.size, rng))
        assert reasons == {}
        assert abs(values[CITL] - point[CITL]) < 1.0


def test_a_slope_fit_without_separation_is_not_called_separated() -> None:
    risk = np.linspace(0.01, 0.99, 40)
    outcome = (risk > 0.5) | (np.arange(40) == 0)
    kernel = BinaryKernel(risk, outcome)
    assert not kernel._separated(np.ones(40))
    assert kernel._separated(np.where(np.arange(40) == 0, 0.0, 1.0))
    values, reasons = kernel.metrics()
    assert "calibration_slope" not in reasons and values[SLOPE] > 0


def test_the_smoothed_curve_carries_its_support() -> None:
    # Milestone 3 review: an export shows the curve only where enough entries support
    # it, so the curve records how many entries lie within half a grid step of each point.
    risk = np.array([0.1, 0.1, 0.104, 0.105, 0.2, 0.5, 0.873])
    outcome = np.array([True, False, False, True, False, True, True])
    smoother = SmoothedCalibration(risk, outcome)
    support = smoother.support()
    assert support.shape == CURVE_GRID.shape
    by_point = dict(zip(np.round(CURVE_GRID, 2).tolist(), support.tolist(), strict=True))
    # 0.105 lies exactly between 0.10 and 0.11 and counts for both.
    assert by_point[0.1] == 4 and by_point[0.11] == 1
    assert by_point[0.2] == 1 and by_point[0.87] == 1 and by_point[0.88] == 0
    assert int(support.sum()) == 8
    _, curve, _ = smoother.estimate()
    np.testing.assert_array_equal(np.isfinite(curve), support > 0)


def test_the_curve_is_given_where_its_support_is_positive_when_risks_are_binned() -> None:
    rng = np.random.default_rng(2)
    risk = np.concatenate([rng.uniform(0.05, 0.3, 3000), [0.6, 0.9]])
    outcome = rng.random(risk.size) < risk
    smoother = SmoothedCalibration(risk, outcome)
    _, curve, _ = smoother.estimate()
    support = smoother.support()
    np.testing.assert_array_equal(np.isfinite(curve), support > 0)
    assert support[np.isclose(CURVE_GRID, 0.9)].item() == 1


def test_loess_matches_local_reference_on_skewed_clustered_and_edge_cases() -> None:
    from prognos._metrics import _LOESS_SPAN, _loess, _loess_dgemm, _loess_local

    def _ref_radius(
        x: NDArray[np.float64], n: NDArray[np.float64], at: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        q = math.floor(_LOESS_SPAN * float(n.sum()))
        cum = np.concatenate([[0.0], np.cumsum(n)])
        lo = np.zeros(at.size)
        hi = np.maximum(np.abs(at - x[0]), np.abs(at - x[-1])) * (1.0 + 1e-12) + 1e-300
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            within = (
                cum[np.searchsorted(x, at + mid, side="right")]
                - cum[np.searchsorted(x, at - mid, side="left")]
            )
            enough = within >= q
            hi = np.where(enough, mid, hi)
            lo = np.where(enough, lo, mid)
        return hi

    rng = np.random.default_rng(17)
    # 1. Extreme right-skewed rare-outcome distribution: 95% in [1e-4, 2e-3], 5% in [0.2, 0.8].
    x_skew = np.sort(np.concatenate([rng.uniform(1e-4, 2e-3, 190), rng.uniform(0.2, 0.8, 10)]))
    y_skew = (rng.random(x_skew.size) < x_skew).astype(np.float64)
    n_skew = rng.integers(1, 5, size=x_skew.size).astype(np.float64)
    at_skew = np.concatenate([x_skew, np.linspace(0.0, 0.8, 41)])
    got_skew = _loess(x_skew, y_skew, n_skew, at_skew)
    rad_skew = _ref_radius(x_skew, n_skew, at_skew)
    ref_skew = _loess_local(x_skew, y_skew, n_skew, at_skew, rad_skew)
    # On data points and on clipped [0, 1] curve values, exact radius matches 64-step bisection.
    np.testing.assert_allclose(
        got_skew[: x_skew.size], ref_skew[: x_skew.size], rtol=0.0, atol=1e-11, equal_nan=True
    )
    np.testing.assert_allclose(
        np.clip(got_skew, 0.0, 1.0),
        np.clip(ref_skew, 0.0, 1.0),
        rtol=0.0,
        atol=1e-11,
        equal_nan=True,
    )
    # Where DGEMM runs (rad >= 0.25 * span_x), it matches local coordinates to <= 1e-11.
    span_skew = float(x_skew[-1] - x_skew[0])
    wide = rad_skew >= 0.25 * span_skew
    assert wide.any() and (~wide).any()
    np.testing.assert_allclose(
        _loess_dgemm(x_skew, y_skew, n_skew, at_skew[wide], rad_skew[wide], span_skew),
        _loess_local(x_skew, y_skew, n_skew, at_skew[wide], rad_skew[wide]),
        rtol=0.0,
        atol=1e-11,
        equal_nan=True,
    )

    # 2. Tightly clustered distribution around 0.5 ± 1e-4.
    x_clust = np.sort(0.5 + rng.uniform(-1e-4, 1e-4, 80))
    y_clust = (rng.random(x_clust.size) < x_clust).astype(np.float64)
    n_clust = np.ones(x_clust.size, dtype=np.float64)
    got_clust = _loess(x_clust, y_clust, n_clust, x_clust)
    rad_clust = _ref_radius(x_clust, n_clust, x_clust)
    ref_clust = _loess_local(x_clust, y_clust, n_clust, x_clust, rad_clust)
    np.testing.assert_allclose(got_clust, ref_clust, rtol=0.0, atol=1e-11, equal_nan=True)

    # 3. Edge cases: empty at, q == 0 (tiny fractional weights), and zero-radius dominant tie.
    assert _loess(x_clust, y_clust, n_clust, np.empty(0, dtype=np.float64)).size == 0
    tiny_n = np.full(5, 0.1, dtype=np.float64)
    x_small = np.linspace(0.1, 0.5, 5)
    y_small = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    out_q0 = _loess(x_small, y_small, tiny_n, x_small)
    assert out_q0.shape == (5,)
    # Dominant single point (weight >= q -> zero radius at that point).
    dom_n = np.array([1.0, 100.0, 1.0, 1.0], dtype=np.float64)
    x_dom = np.array([0.1, 0.2, 0.3, 0.4])
    y_dom = np.array([0.0, 0.5, 1.0, 1.0])
    out_dom = _loess(x_dom, y_dom, dom_n, x_dom)
    ref_dom = _loess_local(x_dom, y_dom, dom_n, x_dom, _ref_radius(x_dom, dom_n, x_dom))
    np.testing.assert_allclose(out_dom, ref_dom, rtol=0.0, atol=1e-11, equal_nan=True)

    # 4. Out-of-range extrapolation (|a| > 2) falls back to _loess_local at machine precision.
    x_narrow = np.linspace(0.01, 0.011, 60)
    y_narrow = (rng.random(x_narrow.size) < 0.5).astype(np.float64)
    n_narrow = np.ones(x_narrow.size, dtype=np.float64)
    at_far = np.array([0.005, 0.0105, 0.016, 0.02])
    rad_far = _ref_radius(x_narrow, n_narrow, at_far)
    span_narrow = float(x_narrow[-1] - x_narrow[0])
    np.testing.assert_allclose(
        _loess_dgemm(x_narrow, y_narrow, n_narrow, at_far, rad_far, span_narrow),
        _loess_local(x_narrow, y_narrow, n_narrow, at_far, rad_far),
        rtol=0.0,
        atol=1e-12,
        equal_nan=True,
    )
