"""Parity of the binary battery with R PatientLevelPrediction on Eunomia (fixture P1a).

The predictions are R's own test-set predictions, so every difference is a difference
in the metric, not in the model. Tolerances are about 1e-6 for AUROC and the Brier
score, which have one definition everywhere.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from prognos._evaluation import Evaluation, evaluate
from prognos._metrics import BinaryKernel, threshold_table
from prognos._model import Predictions

P1A = Path(__file__).resolve().parent / "fixtures" / "eunomia-p1a"
TOLERANCE = 1e-6

pytestmark = pytest.mark.skipif(not P1A.exists(), reason="the R fixtures are not present")


def _r_predictions() -> pa.Table:
    return pq.read_table(P1A / "lasso_prediction_test.parquet")


def _r_metrics() -> dict[str, float]:
    table = pq.read_table(P1A / "lasso_eval_evaluationStatistics.parquet")
    table = table.filter(pc.equal(table["evaluation"], "Test"))
    return {row["metric"]: float(row["value"]) for row in table.to_pylist()}


def _predictions() -> Predictions:
    r = _r_predictions()
    gender = r["gender"].to_numpy()
    table = pa.table(
        {
            "row_id": r["rowId"].cast(pa.int64()),
            "person_id": r["subjectId"].cast(pa.int64()),
            "index_date": r["cohortStartDate"],
            "outcome": pc.greater(r["outcomeCount"], 0),
            "days_at_risk": r["survivalTime"].cast(pa.int32()),
            "age": r["ageYear"].cast(pa.int16()),
            "sex": pa.array(np.where(gender == 8507, "male", "female")),
            "risk": r["value"],
        }
    )
    return Predictions._create(table, outcome_type="binary", horizons=[365], label="test")


@pytest.fixture(scope="module")
def evaluation() -> Evaluation:
    return evaluate(_predictions(), bootstrap_samples=1000, seed=42)


def _value(evaluation: Evaluation, name: str) -> float:
    value = evaluation.metric(name).value
    assert value is not None
    return value


def test_counts_match_r(evaluation: Evaluation) -> None:
    r = _r_metrics()
    assert evaluation.n == r["populationSize"]
    assert evaluation.n_outcomes == r["outcomeCount"]


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        ("auroc", "AUROC"),
        ("brier", "brier score"),
        ("brier_scaled", "brier score scaled"),
        # R names it "weak calibration gradient": glm(outcome ~ logit(risk)).
        ("calibration_slope", "weak calibration gradient"),
    ],
)
def test_metric_with_the_same_definition_matches_r(
    evaluation: Evaluation, ours: str, theirs: str
) -> None:
    assert _value(evaluation, ours) == pytest.approx(_r_metrics()[theirs], abs=TOLERANCE)


def test_observed_minus_expected_matches_r_observed_minus_predicted(
    evaluation: Evaluation,
) -> None:
    r = _r_metrics()
    expected = r["calibrationInLarge observed risk"] - r["calibrationInLarge mean prediction"]
    assert _value(evaluation, "observed_minus_expected") == pytest.approx(expected, abs=TOLERANCE)


def test_observed_expected_ratio_matches_r_observed_over_predicted(
    evaluation: Evaluation,
) -> None:
    r = _r_metrics()
    expected = r["calibrationInLarge observed risk"] / r["calibrationInLarge mean prediction"]
    assert _value(evaluation, "observed_expected_ratio") == pytest.approx(expected, abs=TOLERANCE)


def test_auprc_is_average_precision_not_r_interpolated_area(evaluation: Evaluation) -> None:
    # prognos' auprc is the average precision (the step-wise area). R's "AUPRC" is
    # PRROC's interpolated integral, a different estimator; R's "Average Precision"
    # is the same definition as prognos'.
    r = _r_metrics()
    ours = _value(evaluation, "auprc")
    assert ours == pytest.approx(r["Average Precision"], abs=TOLERANCE)
    assert abs(ours - r["AUPRC"]) > 1e-3


def test_calibration_in_the_large_is_slope_fixed_not_r_weak_intercept(
    evaluation: Evaluation,
) -> None:
    # prognos' calibration_in_the_large fixes the slope at 1 (logit(risk) as an offset),
    # matching Cox (1958), Steyerberg (2019), and Van Calster et al. (2019).
    # R's "weak calibration intercept" (and its "calibrationInLarge intercept") is the
    # intercept of the model with a free slope, which prognos does not report.
    r = _r_metrics()
    ours = _value(evaluation, "calibration_in_the_large")
    assert abs(ours - r["weak calibration intercept"]) > 1e-3
    table = _predictions().to_arrow()
    risk = table["risk"].to_numpy()
    outcome = table["outcome"].to_numpy(zero_copy_only=False)
    logit = np.log(risk) - np.log1p(-risk)
    score = np.sum(outcome - 1.0 / (1.0 + np.exp(-(ours + logit))))
    assert score == pytest.approx(0.0, abs=1e-8)
    kernel = BinaryKernel(risk, outcome)
    kernel.metrics()
    free_intercept, free_slope = kernel._slope
    assert free_intercept == pytest.approx(r["weak calibration intercept"], abs=TOLERANCE)
    assert free_slope == pytest.approx(r["weak calibration gradient"], abs=TOLERANCE)


def test_calibration_slope_is_not_r_decile_line(evaluation: Evaluation) -> None:
    # ADR 0015: PLP's Hosmer-Lemeshow line through the deciles is not the calibration
    # slope; prognos reports the logistic recalibration slope instead.
    r = _r_metrics()
    assert (
        abs(_value(evaluation, "calibration_slope") - r["Hosmer-Lemeshow calibration gradient"])
        > 1e-3
    )


def test_auroc_bootstrap_interval_is_close_to_r_delong_interval(evaluation: Evaluation) -> None:
    # R gives a DeLong interval and prognos a bootstrap interval over people; they
    # estimate the same thing, so they agree to within bootstrap noise.
    r = _r_metrics()
    auroc = evaluation.metric("auroc")
    assert auroc.lower is not None and auroc.upper is not None
    assert auroc.lower == pytest.approx(r["95% lower AUROC"], abs=0.015)
    assert auroc.upper == pytest.approx(r["95% upper AUROC"], abs=0.015)


def _rscript(code: str, table: pa.Table, tmp_path: Path) -> list[float]:
    import csv
    import subprocess

    data = tmp_path / "predictions.csv"
    with data.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["p", "y"])
        writer.writerows(
            zip(table["risk"].to_pylist(), map(int, table["outcome"].to_pylist()), strict=True)
        )
    script = f'd <- read.csv("{data.as_posix()}"); p <- d$p; y <- d$y; {code}'
    result = subprocess.run(
        ["Rscript", "-e", script], capture_output=True, text=True, check=True, timeout=120
    )
    return [float(v) for v in result.stdout.split()]


needs_r = pytest.mark.skipif(shutil.which("Rscript") is None, reason="R is not installed")


@needs_r
def test_smoothed_metrics_match_r_loess(evaluation: Evaluation, tmp_path: Path) -> None:
    # prognos smooths with loess (degree 2, span 0.75), evaluated exactly at each
    # risk: R's loess(y ~ p) with surface = "direct". R's default surface
    # interpolates between vertices and differs from it by about 1e-4.
    r = _rscript(
        'f <- loess(y ~ p, control = loess.control(surface = "direct")); '
        "d <- abs(p - predict(f, newdata = p)); "
        'cat(sprintf("%.12f", c(mean(d), quantile(d, 0.5), quantile(d, 0.9))))',
        _predictions().to_arrow(),
        tmp_path,
    )
    for name, expected in zip(("ici", "e50", "e90"), r, strict=True):
        assert _value(evaluation, name) == pytest.approx(expected, abs=1e-8), name


@needs_r
def test_ici_differs_from_r_eavg_only_by_the_smoother(
    evaluation: Evaluation, tmp_path: Path
) -> None:
    # PLP stores Eavg and E90 from lowess (degree 1, span 2/3, no robustness steps),
    # not loess (research A03). The R recipe below reproduces the stored values, so
    # the gap to prognos' ICI is the choice of smoother and nothing else.
    r_metrics = _r_metrics()
    eavg, e90 = _rscript(
        "s <- lowess(p, y, iter = 0); fn <- approxfun(s$x, s$y, ties = mean); "
        'd <- abs(p - fn(p)); cat(sprintf("%.12f", c(mean(d), quantile(d, 0.9))))',
        _predictions().to_arrow(),
        tmp_path,
    )
    assert eavg == pytest.approx(r_metrics["Eavg"], abs=TOLERANCE)
    assert e90 == pytest.approx(r_metrics["E90"], abs=TOLERANCE)
    assert abs(_value(evaluation, "ici") - r_metrics["Eavg"]) > 1e-3


# --- Metric by metric: Train and CV, and the PLP tables (milestone 3) -----------------
#
# Every metric and table in the lasso fixtures, and where it is compared:
#
# evaluationStatistics (Test, Train and CV each)
#   populationSize, outcomeCount              exact               test_counts_*
#   AUROC                                     1e-6                test_metric_*
#   95% lower / upper AUROC                   0.015 (Test)        bootstrap against DeLong
#   AUPRC                                     differs on purpose  test_auprc_*
#   Average Precision                         1e-6                test_auprc_*, *_train_and_cv
#   brier score, brier score scaled           1e-6
#   Eavg, E90                                 differs on purpose  test_ici_differs_*
#   Emax                                      not reported by prognos (ADR 0015)
#   calibrationInLarge mean prediction,
#   calibrationInLarge observed risk          1e-6, as their difference and ratio
#   calibrationInLarge intercept,
#   weak calibration intercept                differs on purpose; R's kernel value at 1e-6
#   weak calibration gradient                 1e-6 (calibration_slope)
#   Hosmer-Lemeshow calibration gradient      differs on purpose  test_calibration_slope_*
#   Hosmer-Lemeshow calibration intercept     not reported by prognos (ADR 0015)
# thresholdSummary                            counts exact, ratios 1e-12, net benefit 1e-12,
#                                             at R's thresholds; prognos' own table uses a
#                                             fixed grid (ADR 0015)
# calibrationSummary                          totals exact, mean risk 1e-12; R's groups are
#                                             not prognos' ten groups (ADR 0015)
# demographicSummary                          per sex and ten-year age band: observed minus
#                                             and over predicted risk at 1e-6
# predictionDistribution                      not compared: prognos has no risk
#                                             distribution table yet (ADR 0015)
# covariate_summary                           not compared here: it is a model summary in
#                                             FeatureExtraction's covariate ids
# cox_eval_*                                  survival, milestone 5


_TYPES = ("Test", "Train", "CV")


def _r_metrics_of(evaluation_type: str) -> dict[str, float]:
    table = pq.read_table(P1A / "lasso_eval_evaluationStatistics.parquet")
    table = table.filter(pc.equal(table["evaluation"], evaluation_type))
    return {row["metric"]: float(row["value"]) for row in table.to_pylist()}


def _r_table(name: str, evaluation_type: str) -> pa.Table:
    table = pq.read_table(P1A / f"lasso_eval_{name}.parquet")
    return table.filter(pc.equal(table["evaluation"], evaluation_type))


def _predictions_of(evaluation_type: str) -> Predictions:
    if evaluation_type == "Test":
        return _predictions()
    r = pq.read_table(P1A / "lasso_prediction_train_cv.parquet")
    r = r.filter(pc.equal(r["evaluationType"], evaluation_type))
    gender = r["gender"].to_numpy()
    table = pa.table(
        {
            "row_id": r["rowId"].cast(pa.int64()),
            "person_id": r["subjectId"].cast(pa.int64()),
            "index_date": r["cohortStartDate"],
            "outcome": pc.greater(r["outcomeCount"], 0),
            "days_at_risk": r["survivalTime"].cast(pa.int32()),
            "age": r["ageYear"].cast(pa.int16()),
            "sex": pa.array(np.where(gender == 8507, "male", "female")),
            "risk": r["value"],
        }
    )
    label = "train" if evaluation_type == "Train" else "cv"
    return Predictions._create(table, outcome_type="binary", horizons=[365], label=label)


@pytest.fixture(scope="module")
def evaluations() -> dict[str, Evaluation]:
    return {t: evaluate(_predictions_of(t), bootstrap_samples=0) for t in _TYPES}


@pytest.mark.parametrize("evaluation_type", _TYPES)
def test_counts_and_same_definition_metrics_match_r_for_train_and_cv_too(
    evaluations: dict[str, Evaluation], evaluation_type: str
) -> None:
    ours = evaluations[evaluation_type]
    r = _r_metrics_of(evaluation_type)
    assert ours.n == r["populationSize"]
    assert ours.n_outcomes == r["outcomeCount"]
    observed = r["calibrationInLarge observed risk"]
    predicted = r["calibrationInLarge mean prediction"]
    expected = {
        "auroc": r["AUROC"],
        "auprc": r["Average Precision"],
        "brier": r["brier score"],
        "brier_scaled": r["brier score scaled"],
        "calibration_slope": r["weak calibration gradient"],
        "observed_minus_expected": observed - predicted,
        "observed_expected_ratio": observed / predicted,
    }
    for name, value in expected.items():
        assert _value(ours, name) == pytest.approx(value, abs=TOLERANCE), name


@pytest.mark.parametrize("evaluation_type", _TYPES)
def test_threshold_counts_match_r_at_r_thresholds(evaluation_type: str) -> None:
    # R's threshold summary is taken at predicted risks; prognos' table uses a fixed grid.
    # At R's own thresholds prognos' kernel gives R's counts and ratios: both flag an
    # entry when its risk is at least the threshold.
    r = _r_table("thresholdSummary", evaluation_type)
    table = _predictions_of(evaluation_type).to_arrow()
    risk = table["risk"].to_numpy()
    outcome = table["outcome"].to_numpy(zero_copy_only=False)
    t = r["predictionThreshold"].to_numpy()
    ours = threshold_table(risk, outcome, t)
    for mine, theirs in [
        ("true_positives", "truePositiveCount"),
        ("false_positives", "falsePositiveCount"),
        ("true_negatives", "trueNegativeCount"),
        ("false_negatives", "falseNegativeCount"),
    ]:
        assert np.array_equal(ours[mine], r[theirs].to_numpy()), mine
    for mine, theirs in [
        ("sensitivity", "sensitivity"),
        ("specificity", "specificity"),
        ("positive_predictive_value", "positivePredictiveValue"),
        ("negative_predictive_value", "negativePredictiveValue"),
    ]:
        np.testing.assert_allclose(ours[mine], r[theirs].to_numpy(), atol=1e-12, err_msg=mine)
    # R has no net benefit; it follows from R's counts.
    n = risk.size
    tp = r["truePositiveCount"].to_numpy()
    fp = r["falsePositiveCount"].to_numpy()
    np.testing.assert_allclose(ours["net_benefit"], tp / n - fp / n * t / (1 - t), atol=1e-12)


@pytest.mark.parametrize("evaluation_type", _TYPES)
def test_calibration_table_totals_match_r(
    evaluations: dict[str, Evaluation], evaluation_type: str
) -> None:
    # R groups by up to 100 quantiles of risk and prognos by ten (ADR 0015), so the rows
    # differ; the totals and the overall mean risk are the same.
    r = _r_table("calibrationSummary", evaluation_type)
    ours = evaluations[evaluation_type].calibration
    r_n = r["PersonCountAtRisk"].to_numpy().astype(np.int64)
    assert int(pc.sum(ours["n"]).as_py()) == int(r_n.sum())
    assert int(pc.sum(ours["n_outcomes"]).as_py()) == int(
        r["PersonCountWithOutcome"].to_numpy().sum()
    )
    r_mean = float(np.sum(r["averagePredictedProbability"].to_numpy() * r_n) / r_n.sum())
    our_n = ours["n"].to_numpy()
    our_mean = float(np.sum(ours["mean_risk"].to_numpy() * our_n) / our_n.sum())
    assert our_mean == pytest.approx(r_mean, abs=1e-12)
    assert len(ours) <= 10 < r.num_rows


def _r_band(age_group: str) -> int:
    # "Age group: 30-34" -> 30; prognos' bands are ten years wide.
    low = int(age_group.split(": ")[1].split("-")[0])
    return low // 10 * 10


@pytest.mark.parametrize("evaluation_type", _TYPES)
def test_subgroup_calibration_matches_r_demographic_summary(evaluation_type: str) -> None:
    # R's demographic summary is by five-year age group and gender; prognos' subgroups
    # are by sex and by ten-year age band. Pooling R's rows gives each subgroup's observed
    # and mean predicted risk, so its calibration in the large and observed to expected
    # ratio.
    ours = evaluate(
        _predictions_of(evaluation_type), bootstrap_samples=0, subgroups=("sex", "age_group")
    )
    groups: dict[str, list[tuple[float, float, float]]] = {}
    for row in _r_table("demographicSummary", evaluation_type).to_pylist():
        entry = (
            float(row["PersonCountAtRisk"]),
            float(row["PersonCountWithOutcome"]),
            float(row["averagePredictedProbability"]),
        )
        band = _r_band(row["ageGroup"])
        groups.setdefault(f"sex={row['genGroup'].lower()}", []).append(entry)
        groups.setdefault(f"age_group={band}-{band + 9}", []).append(entry)
    assert groups
    for subgroup, rows in groups.items():
        n = sum(count for count, _, _ in rows)
        observed = sum(events for _, events, _ in rows) / n
        predicted = sum(count * mean for count, _, mean in rows) / n
        ome = ours.metric("observed_minus_expected", subgroup=subgroup).value
        ratio = ours.metric("observed_expected_ratio", subgroup=subgroup).value
        assert ome == pytest.approx(observed - predicted, abs=TOLERANCE), subgroup
        assert ratio == pytest.approx(observed / predicted, abs=TOLERANCE), subgroup
