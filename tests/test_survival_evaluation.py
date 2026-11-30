"""evaluate for survival predictions: the battery, intervals, subgroups and tables.

The metric values themselves are checked against independent oracles in
tests/test_survival_metrics.py; here the checks are of what evaluate builds around them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pyarrow as pa
import pytest
from numpy.typing import NDArray

from prognos._errors import DataError
from prognos._evaluation import evaluate
from prognos._metrics import (
    CURVE_GRID,
    HORIZON_METRICS,
    SMOOTHED_METRICS,
    SURVIVAL_SCALARS,
    THRESHOLD_GRID,
    SurvivalKernel,
    bootstrap_counts,
    percentile_interval,
)
from prognos._model import Predictions
from prognos._seeds import derive_seed
from prognos.extend import Metric, OutcomeType

HORIZONS = (180, 365, 730)


def _grid(last: int) -> tuple[int, ...]:
    return tuple(sorted({round(k * last / 20) for k in range(1, 21)}))


def _simulate(
    n: int, *, seed: int = 0, censor: tuple[float, float] = (60.0, 1000.0), last: int = 730
) -> tuple[NDArray[np.int64], NDArray[np.bool_], NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    lp = rng.normal(scale=0.8, size=n)
    t_event = rng.exponential(1500.0 / np.exp(lp))
    t_censor = rng.uniform(*censor, n)
    day = np.maximum(1, np.ceil(np.minimum(t_event, t_censor))).astype(np.int64)
    event = (t_event <= t_censor) & (day <= last)
    return np.minimum(day, last), event, lp


def _predictions(
    day: NDArray[np.int64],
    event: NDArray[np.bool_],
    risks: NDArray[np.float64],
    horizons: tuple[int, ...] = HORIZONS,
    *,
    grid: tuple[int, ...] = (),
    grid_risks: NDArray[np.float64] | None = None,
    persons: NDArray[np.int64] | None = None,
    seed: int = 0,
) -> Predictions:
    n = day.size
    rng = np.random.default_rng(seed + 100)
    columns: dict[str, pa.Array] = {
        "row_id": pa.array(np.arange(n), pa.int64()),
        "person_id": pa.array(np.arange(n) if persons is None else persons, pa.int64()),
        "index_date": pa.array(np.zeros(n, dtype="datetime64[D]"), pa.date32()),
        "outcome": pa.array(event),
        "days_at_risk": pa.array(day, pa.int32()),
        "age": pa.array(rng.integers(30, 80, n), pa.int16()),
        "sex": pa.array(rng.choice(["female", "male"], n)).dictionary_encode(),
    }
    for k, h in enumerate(horizons):
        columns[f"risk_{h}"] = pa.array(risks[:, k])
    for k, g in enumerate(grid):
        assert grid_risks is not None
        columns[f"risk_grid_{g}"] = pa.array(grid_risks[:, k])
    return Predictions._create(
        pa.table(columns), outcome_type="survival", horizons=horizons, label="test", grid=grid
    )


def _risk(lp: NDArray[np.float64], days: int) -> NDArray[np.float64]:
    return -np.expm1(-(days / 1500.0) * np.exp(lp))


def _standard(n: int = 800, seed: int = 0) -> Predictions:
    day, event, lp = _simulate(n, seed=seed)
    grid = _grid(HORIZONS[-1])
    return _predictions(
        day,
        event,
        np.column_stack([_risk(lp, h) for h in HORIZONS]),
        grid=grid,
        grid_risks=np.column_stack([_risk(lp, g) for g in grid]),
        seed=seed,
    )


def test_evaluate_reports_the_survival_battery_with_intervals() -> None:
    predictions = _standard()
    evaluation = evaluate(predictions, bootstrap_samples=60)
    events = predictions.to_arrow()["outcome"].to_numpy(zero_copy_only=False)
    assert evaluation.outcome_type == "survival"
    assert evaluation.n == 800 and evaluation.n_outcomes == int(events.sum())
    names = [(m, None) for m in SURVIVAL_SCALARS]
    names += [(m, h) for h in HORIZONS for m in (*HORIZON_METRICS, *SMOOTHED_METRICS)]
    for name, horizon in names:
        value = evaluation.metric(name, horizon=horizon)
        assert value.horizon == horizon
        assert value.value is not None, (name, horizon, value.reason)
        assert value.lower is not None and value.upper is not None
        assert value.lower <= value.upper
    table = evaluation.metrics
    subgroups = evaluation.subgroups.num_rows
    per_group = len(SURVIVAL_SCALARS) + len(HORIZONS) * len(HORIZON_METRICS)
    assert table.num_rows == per_group * (1 + subgroups) + len(HORIZONS) * len(SMOOTHED_METRICS)
    assert set(table["horizon"].to_pylist()) == {None, *HORIZONS}


def test_metric_defaults_to_the_last_horizon() -> None:
    evaluation = evaluate(_standard(), bootstrap_samples=0)
    assert evaluation.metric("brier") == evaluation.metric("brier", horizon=730)
    assert evaluation.metric("c_index").horizon is None
    assert evaluation.metric("brier", horizon=180).horizon == 180
    with pytest.raises(Exception, match="horizon"):
        evaluation.metric("brier", horizon=200)


def test_a_horizon_beyond_the_follow_up_is_a_data_error() -> None:
    day, event, lp = _simulate(300)
    day = np.minimum(day, 500)
    predictions = _predictions(day, event, np.column_stack([_risk(lp, h) for h in HORIZONS]))
    with pytest.raises(DataError, match="longest follow-up is 500 days") as raised:
        evaluate(predictions, bootstrap_samples=0)
    assert "horizon 730" in str(raised.value)


def test_days_at_risk_below_one_are_a_data_error() -> None:
    day, event, lp = _simulate(100)
    day[0] = 0
    predictions = _predictions(day, event, np.column_stack([_risk(lp, h) for h in HORIZONS]))
    with pytest.raises(DataError, match="day 1"):
        evaluate(predictions, bootstrap_samples=0)


def test_integrated_brier_is_missing_without_a_grid() -> None:
    day, event, lp = _simulate(300)
    predictions = _predictions(day, event, np.column_stack([_risk(lp, h) for h in HORIZONS]))
    value = evaluate(predictions, bootstrap_samples=10).metric("integrated_brier")
    assert value.value is None and value.lower is None
    assert value.reason is not None and "grid" in value.reason


def test_bootstrap_uses_the_binary_seeds_and_re_estimates_censoring() -> None:
    """The intervals are those of SurvivalKernel over the binary path's bootstrap draws.

    The same step name (``evaluate.bootstrap``), one stream per sample, people drawn with
    bootstrap_counts; the kernel re-estimates the censoring distribution from each
    sample's weights (tests/test_survival_metrics.py shows a weighted call equals the
    rows drawn, copied, evaluated afresh).
    """
    predictions = _standard(400, seed=2)
    evaluation = evaluate(predictions, bootstrap_samples=40, seed=7, subgroups=())
    table = predictions.to_arrow()
    day = table["days_at_risk"].to_numpy(zero_copy_only=False).astype(np.int64)
    event = table["outcome"].to_numpy(zero_copy_only=False)
    risks = np.column_stack([table[f"risk_{h}"].to_numpy(zero_copy_only=False) for h in HORIZONS])
    kernel = SurvivalKernel(day, event, risks, HORIZONS)
    kernel.metrics()
    streams = np.random.SeedSequence(derive_seed(7, "evaluate.bootstrap")).spawn(40)
    samples = np.stack(
        [kernel.metrics(bootstrap_counts(400, np.random.default_rng(s))).values for s in streams]
    )
    lower, upper = percentile_interval(samples, 0.95)
    for j, (name, horizon) in enumerate(kernel.names):
        if name == "integrated_brier":
            continue
        value = evaluation.metric(name, horizon=horizon)
        assert value.lower == pytest.approx(lower[j], rel=1e-9), (name, horizon)
        assert value.upper == pytest.approx(upper[j], rel=1e-9), (name, horizon)


def test_bootstrap_resamples_people_not_rows() -> None:
    # Every person appears twice with identical rows: resampling people is then the same
    # as resampling the single rows with weight 2, so the intervals are identical.
    n = 300
    day, event, lp = _simulate(n, seed=4)
    risks = np.column_stack([_risk(lp, h) for h in HORIZONS])
    single = _predictions(day, event, risks)
    doubled = _predictions(
        np.repeat(day, 2),
        np.repeat(event, 2),
        np.repeat(risks, 2, axis=0),
        persons=np.repeat(np.arange(n), 2),
    )
    a = evaluate(single, bootstrap_samples=100, seed=3, subgroups=())
    b = evaluate(doubled, bootstrap_samples=100, seed=3, subgroups=())
    names = [(m, None) for m in ("c_index", "c_index_uno")]
    names += [(m, h) for h in HORIZONS for m in HORIZON_METRICS]
    for name, horizon in names:
        left, right = a.metric(name, horizon=horizon), b.metric(name, horizon=horizon)
        assert left.value == pytest.approx(right.value, abs=1e-9), name
        assert left.lower == pytest.approx(right.lower, abs=1e-6), name
        assert left.upper == pytest.approx(right.upper, abs=1e-6), name


def test_intervals_are_reproducible_for_a_seed() -> None:
    predictions = _standard(300)
    first = evaluate(predictions, bootstrap_samples=50, seed=1).metric("c_index_uno")
    again = evaluate(predictions, bootstrap_samples=50, seed=1).metric("c_index_uno")
    other = evaluate(predictions, bootstrap_samples=50, seed=2).metric("c_index_uno")
    assert (first.lower, first.upper) == (again.lower, again.upper)
    assert (first.lower, first.upper) != (other.lower, other.upper)


def test_subgroup_metrics_equal_evaluating_the_subgroup_alone() -> None:
    predictions = _standard(600, seed=5)
    evaluation = evaluate(predictions, bootstrap_samples=0, subgroups=("sex",))
    table = predictions.to_arrow()
    sex = table["sex"].cast(pa.string()).to_numpy(zero_copy_only=False)
    rows = np.flatnonzero(sex == "female")
    alone = Predictions._create(
        table.take(pa.array(rows)),
        outcome_type="survival",
        horizons=HORIZONS,
        label="test",
        grid=predictions._grid,
    )
    by_itself = evaluate(alone, bootstrap_samples=0, subgroups=())
    for name in (*SURVIVAL_SCALARS, *HORIZON_METRICS):
        horizon = None if name in SURVIVAL_SCALARS else 365
        assert evaluation.metric(name, horizon=horizon, subgroup="sex=female").value == (
            pytest.approx(by_itself.metric(name, horizon=horizon).value, rel=1e-12)
        )
    sizes = evaluation.subgroups.to_pylist()
    female = next(s for s in sizes if s["subgroup"] == "sex=female")
    assert female["n"] == rows.size
    assert female["n_outcomes"] == by_itself.n_outcomes


def test_tables_have_one_set_of_rows_per_horizon() -> None:
    predictions = _standard(700, seed=6)
    evaluation = evaluate(predictions, bootstrap_samples=30)
    table = predictions.to_arrow()
    day = table["days_at_risk"].to_numpy(zero_copy_only=False)
    event = table["outcome"].to_numpy(zero_copy_only=False)

    calibration = evaluation.calibration
    assert calibration.column_names == [
        "horizon", "risk_group", "min_risk", "max_risk", "n", "n_outcomes", "n_censored",
        "mean_risk", "observed_risk", "lower", "upper",
    ]  # fmt: skip
    for h in HORIZONS:
        rows = calibration.filter(pa.compute.equal(calibration["horizon"], h)).to_pylist()
        assert [r["risk_group"] for r in rows] == list(range(1, len(rows) + 1))
        assert sum(r["n"] for r in rows) == 700
        assert sum(r["n_outcomes"] for r in rows) == int(np.sum(event & (day <= h)))
        assert sum(r["n_censored"] for r in rows) == int(np.sum(~event & (day < h)))
        for r in rows:
            assert r["lower"] <= r["observed_risk"] <= r["upper"]

    curve = evaluation.calibration_curve
    assert curve.num_rows == len(HORIZONS) * CURVE_GRID.size
    for h in HORIZONS:
        part = curve.filter(pa.compute.equal(curve["horizon"], h))
        assert part["risk"].to_pylist() == list(CURVE_GRID)
        support = np.array(part["n"].to_pylist())
        observed = np.array(part["observed_risk"].to_pylist(), dtype=float)
        assert np.all(np.isnan(observed[support == 0]))
        assert np.all(np.isfinite(observed[support > 0]))

    thresholds = evaluation.thresholds
    assert thresholds.num_rows == len(HORIZONS) * THRESHOLD_GRID.size
    for h in HORIZONS:
        part = thresholds.filter(pa.compute.equal(thresholds["horizon"], h)).to_pylist()
        assert [r["threshold"] for r in part] == list(THRESHOLD_GRID)
        tp = [r["true_positives"] for r in part]
        assert tp == sorted(tp, reverse=True)


def test_wilson_interval_exact_boundary_ordering() -> None:
    """Zero-event and all-event groups never invert bounds by 1 ULP on any platform."""
    from prognos._metrics import wilson_interval

    ns = np.arange(1, 501, dtype=np.float64)
    lo0, hi0 = wilson_interval(np.zeros_like(ns), ns, 0.95)
    assert bool(np.all(lo0 == 0.0))
    assert bool(np.all((hi0 >= 0.0) & (hi0 <= 1.0)))
    lo1, hi1 = wilson_interval(ns, ns, 0.95)
    assert bool(np.all(hi1 == 1.0))
    assert bool(np.all((lo1 >= 0.0) & (lo1 <= 1.0)))


def test_without_censoring_before_the_horizon_evaluate_equals_binary_evaluate() -> None:
    """Point estimates, intervals and tables: the same draws give the same numbers."""
    rng = np.random.default_rng(8)
    n = 600
    lp = rng.normal(size=n)
    t_event = rng.exponential(900 / np.exp(lp))
    day = np.maximum(1, np.ceil(np.minimum(t_event, 365.0))).astype(np.int64)
    event = t_event <= 365.0
    risk = -np.expm1(-(365 / 900) * np.exp(lp))
    survival = _predictions(day, event, risk[:, None], (365,), seed=1)
    table = survival.to_arrow().drop_columns(["risk_365"]).append_column("risk", pa.array(risk))
    binary = Predictions._create(table, outcome_type="binary", horizons=[365], label="test")
    a = evaluate(survival, bootstrap_samples=80, seed=4)
    b = evaluate(binary, bootstrap_samples=80, seed=4)
    pairs = [
        ("auc_at_horizon", "auroc"),
        ("brier", "brier"),
        ("brier_scaled", "brier_scaled"),
        ("observed_minus_expected", "observed_minus_expected"),
        ("observed_expected_ratio", "observed_expected_ratio"),
        ("ici", "ici"),
        ("e50", "e50"),
        ("e90", "e90"),
    ]
    for survival_name, binary_name in pairs:
        left, right = a.metric(survival_name, horizon=365), b.metric(binary_name)
        for part in ("value", "lower", "upper"):
            assert getattr(left, part) == pytest.approx(
                getattr(right, part), rel=1e-9, abs=1e-12
            ), (survival_name, part)
    for subgroup in ("sex=female", "age_group=50-59"):
        assert a.metric("brier", horizon=365, subgroup=subgroup).value == pytest.approx(
            b.metric("brier", subgroup=subgroup).value, rel=1e-12
        )
    for name in ("n", "n_outcomes", "mean_risk", "observed_risk", "lower", "upper"):
        np.testing.assert_allclose(
            np.array(a.calibration[name].to_pylist(), dtype=float),
            np.array(b.calibration[name].to_pylist(), dtype=float),
            rtol=1e-10,
        )
    assert a.calibration["n_censored"].to_pylist() == [0] * a.calibration.num_rows
    for name in b.thresholds.column_names[1:]:
        np.testing.assert_allclose(
            np.array(a.thresholds[name].to_pylist(), dtype=float),
            np.array(b.thresholds[name].to_pylist(), dtype=float),
            rtol=1e-12,
        )


def test_constant_risks_are_missing_with_reasons_never_zero() -> None:
    day, event, _ = _simulate(300, seed=9)
    predictions = _predictions(day, event, np.full((300, 3), 0.2))
    evaluation = evaluate(predictions, bootstrap_samples=20)
    for name, horizon in (("c_index", None), ("c_index_uno", None), ("auc_at_horizon", 365)):
        value = evaluation.metric(name, horizon=horizon)
        assert value.value is None and value.lower is None
        assert value.reason is not None and "same risk" in value.reason
    assert evaluation.metric("calibration_slope").value is None
    assert evaluation.metric("brier").value is not None


def test_a_printed_survival_evaluation_shows_the_main_metrics() -> None:
    evaluation = evaluate(_standard(), bootstrap_samples=20)
    text = str(evaluation)
    assert "survival outcome" in text
    for name in ("c_index_uno", "integrated_brier", "auc_at_horizon (730 days)", "ici (730 days)"):
        assert name in text
    assert "c_index_uno" in evaluation._repr_html_()


@dataclass(frozen=True)
class _EventShare(Metric):
    name: ClassVar[str] = "event_share"
    outcome_type: ClassVar[OutcomeType] = "survival"

    def compute(
        self,
        risk: NDArray[np.float64],
        outcome: NDArray[np.bool_],
        days_at_risk: NDArray[np.int64],
        *,
        horizon: int | None = None,
    ) -> float:
        assert horizon is not None
        return float(np.mean(outcome & (days_at_risk <= horizon)))


def test_extra_survival_metrics_are_computed_at_each_horizon() -> None:
    predictions = _standard(300)
    evaluation = evaluate(predictions, bootstrap_samples=20, extra_metrics=[_EventShare()])
    table = predictions.to_arrow()
    day = table["days_at_risk"].to_numpy(zero_copy_only=False)
    event = table["outcome"].to_numpy(zero_copy_only=False)
    for h in HORIZONS:
        value = evaluation.metric("event_share", horizon=h)
        assert value.value == pytest.approx(float(np.mean(event & (day <= h))))
        assert value.lower is not None and value.upper is not None


def test_threaded_survival_bootstrap_matches_serial_bit_for_bit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import prognos._evaluation as eval_module

    predictions = _standard(500, seed=5)
    monkeypatch.setattr(eval_module, "_bootstrap_workers", lambda _n, _b: 1)
    serial = evaluate(predictions, bootstrap_samples=40, seed=7)
    monkeypatch.setattr(eval_module, "_bootstrap_workers", lambda _n, _b: 4)
    parallel = evaluate(predictions, bootstrap_samples=40, seed=7)
    assert parallel.metrics.equals(serial.metrics)
    assert parallel.calibration_curve.equals(serial.calibration_curve)


def test_concordance_and_integrated_brier_match_naive_across_edge_cases() -> None:
    from prognos._metrics import _Concordance

    def _naive_c(
        day: NDArray[np.int64],
        event: NDArray[np.bool_],
        risk: NDArray[np.float64],
        w: NDArray[np.float64],
        censoring: NDArray[np.float64],
        last: int,
    ) -> tuple[float, float]:
        num_h = den_h = num_u = den_u = 0.0
        for i in range(day.size):
            if not (event[i] and day[i] <= last) or w[i] == 0.0:
                continue
            g = float(censoring[day[i]])
            inv_g2 = 1.0 / (g * g) if g > 0 else 0.0
            for j in range(day.size):
                if day[j] > day[i] or (day[j] == day[i] and not event[j]):
                    pair_w = w[i] * w[j]
                    score = 1.0 if risk[j] < risk[i] else (0.5 if risk[j] == risk[i] else 0.0)
                    num_h += pair_w * score
                    den_h += pair_w
                    num_u += pair_w * inv_g2 * score
                    den_u += pair_w * inv_g2
        return num_h / den_h, num_u / den_u

    rng = np.random.default_rng(11)
    cases = [
        # Heavy complete-follow-up mass on day 365 (tests top key power-of-two remap) + ties.
        (
            np.where(rng.random(120) < 0.7, 365, rng.integers(1, 365, 120)).astype(np.int64),
            rng.random(120) < 0.25,
            np.round(rng.uniform(0.05, 0.85, 120), 1),
        ),
        # All events on shared days + exact day ties with censored controls.
        (
            rng.integers(5, 12, 80, dtype=np.int64),
            rng.random(80) < 0.5,
            rng.uniform(0.1, 0.9, 80),
        ),
        # Single distinct day (all follow-up ends on day 10, mix of events and censored).
        (
            np.full(50, 10, dtype=np.int64),
            rng.random(50) < 0.4,
            rng.uniform(0.1, 0.9, 50),
        ),
    ]
    horizons = (180, 365)
    grid = (100, 200, 300)
    for idx, (day, event, last_risk) in enumerate(cases):
        if idx == 0:
            h_tup: tuple[int, ...] = horizons
            g_tup: tuple[int, ...] = grid
            risks = np.column_stack([0.6 * last_risk, last_risk])
            grid_risks = np.column_stack([0.3 * last_risk, 0.7 * last_risk, 0.85 * last_risk])
        elif idx == 1:
            h_tup = (6, 11)
            g_tup = (5, 10)
            risks = np.column_stack([0.6 * last_risk, last_risk])
            grid_risks = np.column_stack([0.4 * last_risk, 0.9 * last_risk])
        else:
            # Ensure horizons cover day 10 cleanly for single-day test.
            h_tup = (10,)
            g_tup = (5, 10)
            risks = last_risk[:, None]
            grid_risks = np.column_stack([0.5 * last_risk, last_risk])

        kernel = SurvivalKernel(day, event, risks, h_tup, grid_risks, g_tup, smoothed=False)
        conc = _Concordance(day, event, last_risk, h_tup[-1])
        size = max(int(day.max()), h_tup[-1], max(g_tup)) + 2
        for seed in (None, 0, 1):
            counts = (
                None if seed is None else bootstrap_counts(day.size, np.random.default_rng(seed))
            )
            est = kernel.metrics(counts)
            w = np.ones(day.size) if counts is None else counts
            # Check concordance against O(n^2) oracle.
            from prognos._metrics import censoring_curves

            _, cens, _ = censoring_curves(day, event, w, size)
            lo, la = conc.sums(w)
            we = w[conc.events]
            g = cens[day[conc.events]]
            v = np.divide(we, g * g, out=np.zeros_like(we), where=g > 0)
            harrell_ours = float(np.dot(we, lo) / np.dot(we, la))
            uno_ours = float(np.dot(v, lo) / np.dot(v, la))
            harrell_ref, uno_ref = _naive_c(day, event, last_risk, w, cens, h_tup[-1])
            assert est.values[0] == pytest.approx(harrell_ours, rel=1e-12, abs=1e-12)
            assert est.values[1] == pytest.approx(uno_ours, rel=1e-12, abs=1e-12)
            assert harrell_ours == pytest.approx(harrell_ref, rel=1e-12, abs=1e-12)
            assert uno_ours == pytest.approx(uno_ref, rel=1e-12, abs=1e-12)

            # Check integrated Brier (restricted _grid_case) against explicit full-n formula.
            inv = np.divide(1.0, cens[day], out=np.zeros(day.size), where=cens[day] > 0)
            g_arr = np.asarray(g_tup)
            expected_ibs_scores = []
            for gi, gd in enumerate(g_tup):
                c_mask = event & (day <= gd)
                ctrl_mask = (~c_mask) & (day >= gd)
                b_scores = np.where(
                    c_mask,
                    (1.0 - grid_risks[:, gi]) ** 2 * inv,
                    np.where(ctrl_mask, grid_risks[:, gi] ** 2 / cens[gd], 0.0),
                )
                expected_ibs_scores.append(float(np.dot(w, b_scores) / np.sum(w)))
            ibs_arr = np.asarray(expected_ibs_scores)
            ibs_ref = float(
                np.sum((ibs_arr[1:] + ibs_arr[:-1]) / 2.0 * np.diff(g_arr))
                / float(g_arr[-1] - g_arr[0])
            )
            assert est.values[2] == pytest.approx(ibs_ref, rel=1e-12, abs=1e-12)
