"""The Cox model against R PatientLevelPrediction and Cyclops, stage by stage, on fixture P1a.

Each stage starts from R's own output of the stage before: the coefficients from R's
preprocessed training covariates at R's selected variance, the baseline hazard from R's
coefficients, and the test risks from R's coefficients and R's baseline survival.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from prognos._backends.survival import BaselineHazard, breslow, partial_log_likelihood

FIXTURES = Path(__file__).parent / "fixtures/eunomia-p1a"
FIT = json.loads((FIXTURES / "cox_fit.json").read_text())
VARIANCE = float(FIT["finalModelParameters"]["variance"])


def _table(name: str) -> dict[str, list[object]]:
    table: dict[str, list[object]] = pq.read_table(FIXTURES / f"{name}.parquet").to_pydict()
    return table


def _coefficients() -> tuple[list[int], NDArray[np.float64]]:
    """R's covariates in R's order, and its coefficients."""
    table = _table("cox_coefficients")
    columns = [int(float(str(label))) for label in table["covariateIds"]]
    return columns, np.asarray(table["betas"], dtype=np.float64)


def _training() -> tuple[csr_matrix, NDArray[np.bool_], NDArray[np.int64], NDArray[np.int64]]:
    """R's training rows: preprocessed covariates, outcomes, survival times and folds."""
    split = _table("cox_split")
    fold = {
        int(float(str(r))): int(float(str(i)))
        for r, i in zip(split["rowId"], split["index"], strict=True)
    }
    population = _table("population_cox")
    rows = sorted(int(float(str(r))) for r in population["rowId"] if fold[int(float(str(r)))] > 0)
    by_row = {
        int(float(str(r))): (float(str(o)) > 0, int(float(str(t))))
        for r, o, t in zip(
            population["rowId"], population["outcomeCount"], population["survivalTime"], strict=True
        )
    }
    outcome = np.array([by_row[r][0] for r in rows], dtype=np.bool_)
    days = np.array([by_row[r][1] for r in rows], dtype=np.int64)
    columns, _ = _coefficients()
    row_index = {r: i for i, r in enumerate(rows)}
    column_index = {c: j for j, c in enumerate(columns)}
    covariates = _table("cox_train_covariates_preprocessed")
    i, j, v = [], [], []
    for row, covariate, value in zip(
        covariates["rowId"], covariates["covariateId"], covariates["covariateValue"], strict=True
    ):
        r, c = int(float(str(row))), int(float(str(covariate)))
        if r in row_index and c in column_index:
            i.append(row_index[r])
            j.append(column_index[c])
            v.append(float(str(value)))
    matrix = csr_matrix((v, (i, j)), shape=(len(rows), len(columns)))
    return matrix, outcome, days, np.array([fold[r] for r in rows], dtype=np.int64)


def _baseline_from_r() -> BaselineHazard:
    """R's baseline survival as prognos' cumulative baseline hazard.

    R stores ``S0(t)`` at the mean linear predictor (``offset``) and predicts
    ``1 - S0(t) ^ exp(lp - offset)``; that is ``1 - exp(-H0(t) exp(lp))`` with
    ``H0(t) = -log(S0(t)) exp(-offset)``.
    """
    baseline = FIT["baselineSurvival"]
    days = np.asarray(baseline["time"], dtype=np.int64)
    hazard = -np.log(np.asarray(baseline["surv"], dtype=np.float64)) * np.exp(-baseline["offset"])
    return BaselineHazard(days, hazard)


@pytest.mark.cyclops
def test_coefficients_at_r_variance_match_r() -> None:
    # Cyclops in Python and in R run the same C++ with the same tolerance (2e-7, the
    # gradient criterion, one thread) on the same matrix in the same column order, so the
    # coefficients agree to rounding (1.5e-14 reached); 1e-12 leaves room for summation
    # order only.
    pytest.importorskip("cyclops")
    from prognos._backends.cyclops import fit_linear

    matrix, outcome, days, _ = _training()
    _, r_coefficients = _coefficients()
    legacy = fit_linear(
        matrix,
        outcome,
        model="cox",
        days_at_risk=days,
        variance=VARIANCE,
        tolerance=2e-7,
        max_iterations=3000,
        threads=1,
        convergence="gradient",
    )
    assert np.max(np.abs(legacy.coefficients - r_coefficients)) < 1e-12
    assert np.array_equal(np.abs(legacy.coefficients) > 1e-12, np.abs(r_coefficients) > 1e-12)
    assert legacy.log_likelihood == pytest.approx(
        FIT["finalModelParameters"]["log_likelihood"], abs=1e-8
    )

    # Under default convergence="gap" (Cyclops 4 algorithm="auto"), the fit converges in
    # fewer iterations and removes the 7.9e-16 numerical-noise coefficient left by R 3.7.
    fitted = fit_linear(
        matrix,
        outcome,
        model="cox",
        days_at_risk=days,
        variance=VARIANCE,
        tolerance=1e-6,
        max_iterations=5000,
        threads=1,
    )
    assert fitted.iterations < legacy.iterations
    assert np.max(np.abs(fitted.coefficients - r_coefficients)) < 1e-6
    assert fitted.log_likelihood == pytest.approx(
        FIT["finalModelParameters"]["log_likelihood"], abs=1e-6
    )


def test_partial_log_likelihood_matches_cyclops_at_r_coefficients() -> None:
    # An independent check of prognos' Breslow partial likelihood (the kernel of the
    # cross-validated score): at R's coefficients it is R's reported log-likelihood.
    matrix, outcome, days, _ = _training()
    _, r_coefficients = _coefficients()
    ours = partial_log_likelihood(matrix @ r_coefficients, outcome, days)
    assert ours == pytest.approx(FIT["finalModelParameters"]["log_likelihood"], abs=1e-8)


def test_breslow_baseline_matches_r_baseline_survival() -> None:
    # From R's coefficients and R's training rows. R's survfit(type = "aalen") on the
    # Cyclops fit is the Breslow estimate, so the two agree to rounding (1e-12).
    matrix, outcome, days, _ = _training()
    _, r_coefficients = _coefficients()
    linear = matrix @ r_coefficients
    assert float(np.mean(linear)) == pytest.approx(FIT["baselineSurvival"]["offset"], abs=1e-12)
    ours = breslow(days, outcome, linear)
    r = _baseline_from_r()
    assert np.max(np.abs(ours.at(r.days.tolist()) - r.cumulative)) < 1e-12
    assert ours.last_day == r.last_day == 365


def test_r_lists_days_without_outcomes_where_prognos_does_not() -> None:
    # By construction: survfit lists every day someone's follow-up ended, with a flat
    # step where nobody had the outcome; prognos lists the days the hazard rises, and
    # the last day of follow-up so that the table shows how far the hazard is known.
    matrix, outcome, days, _ = _training()
    _, r_coefficients = _coefficients()
    ours = breslow(days, outcome, matrix @ r_coefficients)
    r = _baseline_from_r()
    event_days = set(np.unique(days[outcome]).tolist())
    rises = np.diff(np.concatenate([[0.0], r.cumulative])) > 0
    assert set(r.days[rises].tolist()) == event_days
    assert set(ours.days.tolist()) == event_days | {365}
    assert len(r.days) > len(ours.days)


def _r_test_linear_predictor() -> NDArray[np.float64]:
    """The linear predictor of R's test rows from R's coefficients and normalisation."""
    columns, r_coefficients = _coefficients()
    weight = dict(zip(columns, r_coefficients.tolist(), strict=True))
    factors = _table("cox_preprocess_norm_factors")
    scale = {
        int(float(str(c))): float(str(m))
        for c, m in zip(factors["covariateId"], factors["maxValue"], strict=True)
    }
    linear: dict[int, float] = {}
    raw = _table("covariates")
    for row, covariate, value in zip(
        raw["rowId"], raw["covariateId"], raw["covariateValue"], strict=True
    ):
        r, c = int(float(str(row))), int(float(str(covariate)))
        if c in weight:
            linear[r] = linear.get(r, 0.0) + weight[c] * float(str(value)) / scale.get(c, 1.0)
    rows = [int(float(str(r))) for r in _table("cox_prediction_test")["rowId"]]
    return np.array([linear.get(r, 0.0) for r in rows])


def test_test_risks_match_r_from_r_coefficients_and_baseline() -> None:
    # R's value is 1 - S0(365) ^ exp(lp - offset) (R/CyclopsModels.R); prognos computes
    # 1 - exp(-H0(365) exp(lp)) from the same numbers. Equal to rounding (1e-12).
    linear = _r_test_linear_predictor()
    predicted = _table("cox_prediction_test")
    meta = json.loads((FIXTURES / "cox_prediction_test_meta.json").read_text())
    horizon = int(meta["timepoint"])
    assert np.max(np.abs(linear - np.asarray(predicted["rawValue"], dtype=np.float64))) < 1e-12
    risk = _baseline_from_r().risk(linear, [horizon])[:, 0]
    assert np.max(np.abs(risk - np.asarray(predicted["value"], dtype=np.float64))) < 1e-12


@pytest.mark.cyclops
def test_r_selected_variance_is_the_best_of_a_grid_by_prognos_score_on_r_folds() -> None:
    # R gives no cross-validation table for Cox (hyperParamSearch is empty), and Cyclops
    # chose its own random folds, not the split's, so its selection cannot be repeated
    # exactly. With the split's three folds and R's preprocessed covariates, prognos'
    # cross-validated partial log-likelihood ranks R's variance above its neighbours on
    # a coarse grid (on a fine grid of 41 points the best is 0.040, next to R's 0.047).
    pytest.importorskip("cyclops")
    from prognos._backends.cyclops import fit_linear
    from prognos._fitting import survival_log_likelihood

    assert FIT["hyperParamSearch"] == []
    matrix, outcome, days, folds = _training()
    grid = [0.01, 0.02, VARIANCE, 0.1, 0.2]
    scores = []
    for variance in grid:
        risk = np.zeros((len(outcome), 1))
        for k in (1, 2, 3):
            held = folds == k
            fitted = fit_linear(
                matrix[~held],
                outcome[~held],
                model="cox",
                days_at_risk=days[~held],
                variance=variance,
                tolerance=1e-6,
                max_iterations=5000,
            )
            baseline = breslow(days[~held], outcome[~held], matrix[~held] @ fitted.coefficients)
            risk[held] = baseline.risk(matrix[held] @ fitted.coefficients, [365])
        scores.append(survival_log_likelihood(risk, outcome, days, folds))
    assert int(np.argmax(scores)) == 2
