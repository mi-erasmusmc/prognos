"""The standard plots: every kind draws, and what is drawn equals the evaluation's tables."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pyarrow as pa
import pytest
from numpy.typing import NDArray

import prognos as pg
from prognos._errors import MissingDependencyError, SpecError
from prognos._evaluation import Evaluation, MetricValue, PlotKind, evaluate
from prognos._model import Predictions

matplotlib = pytest.importorskip("matplotlib")
from matplotlib.figure import Figure  # noqa: E402

KINDS: tuple[str, ...] = get_args(PlotKind)


def _predictions(
    n: int = 400,
    *,
    seed: int = 0,
    risk: NDArray[np.float64] | None = None,
    outcome: NDArray[np.bool_] | None = None,
) -> Predictions:
    rng = np.random.default_rng(seed)
    if risk is None:
        risk = rng.beta(1.0, 6.0, n)
    if outcome is None:
        outcome = rng.random(n) < risk
    table = pa.table(
        {
            "row_id": pa.array(np.arange(n), pa.int64()),
            "person_id": pa.array(np.arange(n), pa.int64()),
            "index_date": pa.array(np.zeros(n, dtype="datetime64[D]"), pa.date32()),
            "outcome": pa.array(outcome),
            "days_at_risk": pa.array(np.full(n, 365), pa.int32()),
            "age": pa.array(rng.integers(30, 80, n), pa.int16()),
            "sex": pa.array(rng.choice(["female", "male"], n)).dictionary_encode(),
            "risk": pa.array(risk),
        }
    )
    return Predictions._create(table, outcome_type="binary", horizons=[365], label="test")  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def tiny() -> Evaluation:
    """A small evaluation from simulated predictions, with subgroups by sex and age."""
    return evaluate(_predictions(), bootstrap_samples=30)


@pytest.fixture(scope="module")
def journey(eunomia_development: pg.DevelopmentResult) -> Evaluation:
    """The test evaluation of journey 1 on Eunomia."""
    return eunomia_development.evaluation["test"]


def _artists(figure: Figure, gid: str) -> list[Any]:
    found: list[Any] = []
    for axes in figure.axes:
        for artist in [*axes.get_lines(), *axes.patches, *axes.collections, *axes.texts]:
            if artist.get_gid() == gid:
                found.append(artist)
    return found


def _line(figure: Figure, gid: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    (line,) = _artists(figure, gid)
    return (
        np.asarray(line.get_xdata(), dtype=np.float64),
        np.asarray(line.get_ydata(), dtype=np.float64),
    )


def _column(table: pa.Table, name: str) -> NDArray[np.float64]:
    return np.array(
        [np.nan if v is None else v for v in table.column(name).to_pylist()], dtype=np.float64
    )


def _contains_points(
    x: NDArray[np.float64], y: NDArray[np.float64], px: NDArray[np.float64], py: NDArray[np.float64]
) -> bool:
    drawn = np.column_stack([x, y])
    return all(
        np.isclose(drawn, [a, b], atol=1e-12).all(axis=1).any() for a, b in zip(px, py, strict=True)
    )


def _all_text(figure: Figure) -> str:
    texts = [t.get_text() for t in figure.findobj(matplotlib.text.Text)]
    return "\n".join(texts)


# Every kind on both evaluations -----------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_draws_on_the_hand_built_evaluation(tiny: Evaluation, kind: str) -> None:
    figure = tiny.plot(kind)  # type: ignore[arg-type]
    assert isinstance(figure, Figure)
    text = _all_text(figure)
    assert f"{tiny.n} entries, {tiny.n_outcomes} with the outcome" in text
    assert "Test set" in text


@pytest.mark.cyclops
@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_draws_on_journey_1(journey: Evaluation, kind: str, tmp_path: Path) -> None:
    figure = journey.plot(kind)  # type: ignore[arg-type]
    assert isinstance(figure, Figure)
    assert f"{journey.n} entries, {journey.n_outcomes} with the outcome" in _all_text(figure)
    figure.savefig(tmp_path / f"{kind}.png")
    assert (tmp_path / f"{kind}.png").stat().st_size > 1000


@pytest.mark.cyclops
def test_journey_1_curves_equal_its_tables(journey: Evaluation) -> None:
    _check_roc(journey)
    _check_precision_recall(journey)
    _check_calibration(journey)
    _check_decision_curve(journey)
    _check_distribution(journey)
    _check_subgroups(journey)


def test_hand_built_curves_equal_their_tables(tiny: Evaluation) -> None:
    _check_roc(tiny)
    _check_precision_recall(tiny)
    _check_calibration(tiny)
    _check_decision_curve(tiny)
    _check_distribution(tiny)
    _check_subgroups(tiny)


# What each plot must show --------------------------------------------------------------


def _check_roc(evaluation: Evaluation) -> None:
    figure = evaluation.plot("roc")
    x, y = _line(figure, "model")
    thresholds = evaluation.thresholds
    sensitivity = _column(thresholds, "sensitivity")
    specificity = _column(thresholds, "specificity")
    assert _contains_points(x, y, 1 - specificity, sensitivity)
    calibration = evaluation.calibration.to_pylist()
    without = evaluation.n - evaluation.n_outcomes
    for k in range(len(calibration)):
        above = calibration[k:]
        tpr = sum(g["n_outcomes"] for g in above) / evaluation.n_outcomes
        fpr = sum(g["n"] - g["n_outcomes"] for g in above) / without
        assert _contains_points(x, y, np.array([fpr]), np.array([tpr]))
    assert (x[0], y[0]) == (0.0, 0.0) and (x[-1], y[-1]) == (1.0, 1.0)
    assert np.all(np.diff(x) >= 0) and np.all(np.diff(y) >= 0)
    assert _line(figure, "chance") == (pytest.approx([0, 1]), pytest.approx([0, 1]))
    auroc = evaluation.metric("auroc")
    assert auroc.value is not None
    assert f"AUROC {auroc.value:.3f}" in _all_text(figure)


def _check_precision_recall(evaluation: Evaluation) -> None:
    figure = evaluation.plot("precision_recall")
    x, y = _line(figure, "model")
    thresholds = evaluation.thresholds
    sensitivity = _column(thresholds, "sensitivity")
    ppv = _column(thresholds, "positive_predictive_value")
    defined = np.isfinite(ppv)
    assert _contains_points(x, y, sensitivity[defined], ppv[defined])
    prevalence = evaluation.n_outcomes / evaluation.n
    assert (x[-1], y[-1]) == (1.0, pytest.approx(prevalence))
    _, reference = _line(figure, "prevalence")
    assert reference == pytest.approx([prevalence, prevalence])


def _check_calibration(evaluation: Evaluation) -> None:
    figure = evaluation.plot("calibration")
    x, y = _line(figure, "risk_groups")
    assert x == pytest.approx(_column(evaluation.calibration, "mean_risk"))
    assert y == pytest.approx(_column(evaluation.calibration, "observed_risk"))
    curve = evaluation.calibration_curve
    observed = _column(curve, "observed_risk")
    if np.isfinite(observed).sum() < 10:
        # Too few distinct risks to smooth: the curve is left out, and a note says why.
        assert not _artists(figure, "smoothed") and not _artists(figure, "smoothed_points")
        (note,) = _artists(figure, "curve_note")
        assert "too few distinct" in note.get_text().replace("\n", " ")
    else:
        cx, cy = _line(figure, "smoothed")
        assert cx == pytest.approx(_column(curve, "risk"))
        drawn = np.isfinite(cy)
        assert drawn.any()
        assert cy[drawn] == pytest.approx(observed[drawn])
        # Drawn only near observed risks: within half a grid step of a risk group's range.
        low = _column(evaluation.calibration, "min_risk")
        high = _column(evaluation.calibration, "max_risk")
        for risk in cx[drawn]:
            assert any(lo - 0.0151 <= risk <= hi + 0.0151 for lo, hi in zip(low, high, strict=True))
    _check_calibration_axes_hold_everything(figure)
    assert _line(figure, "ideal") == (pytest.approx([0, 1]), pytest.approx([0, 1]))
    # The distribution of predicted risk is drawn underneath.
    assert len(figure.axes) == 2
    assert _artists(figure, "outcome") and _artists(figure, "no_outcome")


def _check_calibration_axes_hold_everything(figure: Figure) -> None:
    top = figure.axes[0]
    x_high, y_high = top.get_xlim()[1], top.get_ylim()[1]
    for gid in ("smoothed", "smoothed_points", "risk_groups"):
        for line in _artists(figure, gid):
            x = np.asarray(line.get_xdata(), dtype=np.float64)
            y = np.asarray(line.get_ydata(), dtype=np.float64)
            seen = np.isfinite(x) & np.isfinite(y)
            assert np.all(x[seen] <= x_high) and np.all(y[seen] <= y_high)
    for gid in ("smoothed_interval", "risk_group_intervals", "smoothed_point_intervals"):
        for collection in _artists(figure, gid):
            for path in collection.get_paths():
                vertices = path.vertices[np.isfinite(path.vertices).all(axis=1)]
                if vertices.size:
                    assert vertices[:, 0].max() <= x_high + 1e-12
                    assert vertices[:, 1].max() <= y_high + 1e-12


def _check_decision_curve(evaluation: Evaluation) -> None:
    figure = evaluation.plot("decision_curve")
    thresholds = evaluation.thresholds
    t = _column(thresholds, "threshold")
    benefit = _column(thresholds, "net_benefit")
    x, y = _line(figure, "model")
    finite = np.isfinite(benefit)
    assert x == pytest.approx(t[finite])
    assert y == pytest.approx(benefit[finite])
    p = evaluation.n_outcomes / evaluation.n
    ax_, ay = _line(figure, "treat_all")
    assert ax_ == pytest.approx(t)
    assert ay == pytest.approx(p - (1 - p) * t / (1 - t))
    _, none = _line(figure, "treat_none")
    assert none == pytest.approx([0.0, 0.0])
    # Where everyone is flagged, the model's net benefit is treat-all's.
    everyone = _column(thresholds, "true_negatives") + _column(thresholds, "false_negatives") == 0
    assert benefit[everyone] == pytest.approx(ay[everyone])


def _check_distribution(evaluation: Evaluation) -> None:
    figure = evaluation.plot("risk_distribution")
    (outcome,) = _artists(figure, "outcome")
    (other,) = _artists(figure, "no_outcome")
    shares, edges = outcome.get_data().values, outcome.get_data().edges
    other_shares, other_edges = other.get_data().values, other.get_data().edges
    assert edges == pytest.approx(other_edges)
    widths = np.diff(edges) / 0.01
    # The shares of each outcome class add up to 100%.
    assert float(np.sum(shares * widths)) == pytest.approx(100.0)
    assert float(np.sum(other_shares * widths)) == pytest.approx(100.0)
    # On the grid, the entries in a bin are the difference of two true-positive counts.
    thresholds = evaluation.thresholds
    t = _column(thresholds, "threshold")
    tp = _column(thresholds, "true_positives")
    fp = _column(thresholds, "false_positives")
    for i in range(len(t) - 1):
        (k,) = np.flatnonzero(np.isclose(edges, t[i]))
        assert np.isclose(edges[k + 1], t[i + 1])
        assert shares[k] * widths[k] / 100 * evaluation.n_outcomes == pytest.approx(
            tp[i] - tp[i + 1]
        )
        without = evaluation.n - evaluation.n_outcomes
        assert other_shares[k] * widths[k] / 100 * without == pytest.approx(fp[i] - fp[i + 1])


def _check_subgroups(evaluation: Evaluation) -> None:
    figure = evaluation.plot("subgroups")
    metrics = evaluation.metrics.to_pylist()
    names: list[str | None] = [None]
    names += list(dict.fromkeys(r["subgroup"] for r in metrics if r["subgroup"] is not None))
    for metric in ("auroc", "observed_expected_ratio"):
        x, y = _line(figure, metric)
        expected = [evaluation.metric(metric, subgroup=name).value for name in names]
        assert x == pytest.approx([np.nan if v is None else v for v in expected], nan_ok=True)
        assert y == pytest.approx(-np.arange(len(names)))
    labels = [t.get_text() for t in figure.axes[0].get_yticklabels()]
    assert labels[0] == "Everyone"
    assert "Sex: female" in labels


# Edge cases -------------------------------------------------------------------------------


def test_one_risk_group_and_a_metric_that_could_not_be_estimated() -> None:
    n = 120
    outcome = np.arange(n) % 4 == 0
    evaluation = evaluate(
        _predictions(n, risk=np.full(n, 0.25), outcome=outcome), bootstrap_samples=0
    )
    assert evaluation.calibration.num_rows == 1
    assert evaluation.metric("auroc").value is None
    for kind in KINDS:
        assert isinstance(evaluation.plot(kind), Figure)  # type: ignore[arg-type]
    figure = evaluation.plot("roc")
    assert "AUROC not estimated" in _all_text(figure)
    x, y = _line(figure, "model")
    assert set(zip(x.tolist(), y.tolist(), strict=True)) == {(0.0, 0.0), (1.0, 1.0)}
    calibration = evaluation.plot("calibration")
    gx, gy = _line(calibration, "risk_groups")
    assert gx == pytest.approx([0.25]) and gy == pytest.approx([0.25])


def test_no_outcomes_explains_why_the_curve_is_missing() -> None:
    n = 80
    evaluation = evaluate(_predictions(n, outcome=np.zeros(n, dtype=np.bool_)), bootstrap_samples=0)
    for kind in KINDS:
        assert isinstance(evaluation.plot(kind), Figure)  # type: ignore[arg-type]
    figure = evaluation.plot("roc")
    assert not _artists(figure, "model")
    (note,) = _artists(figure, "note")
    reason = evaluation.metric("auroc").reason
    assert reason is not None and reason in note.get_text()


def test_no_subgroups_says_so() -> None:
    evaluation = evaluate(_predictions(), bootstrap_samples=0, subgroups=())
    figure = evaluation.plot("subgroups")
    (note,) = _artists(figure, "note")
    assert note.get_text() == "No subgroups were evaluated."


def test_a_subgroup_metric_that_could_not_be_estimated_is_marked() -> None:
    base = evaluate(_predictions(), bootstrap_samples=20, subgroups=("sex",))
    values = [
        MetricValue(
            metric=v.metric, value=None, lower=None, upper=None, subgroup=v.subgroup, reason="few"
        )
        if v.subgroup == "sex=male" and v.metric == "auroc"
        else v
        for v in (
            base.metric(r["metric"], subgroup=r["subgroup"]) for r in base.metrics.to_pylist()
        )
    ]
    evaluation = Evaluation._create(
        outcome_type="binary",
        label="test",
        n=base.n,
        n_outcomes=base.n_outcomes,
        values=values,
        calibration=base.calibration,
        calibration_curve=base.calibration_curve,
        thresholds=base.thresholds,
        confidence_level=0.9,
    )
    figure = evaluation.plot("subgroups")
    x, _ = _line(figure, "auroc")
    assert np.isnan(x[2]) and np.isfinite(x[1])
    assert "not estimated" in _all_text(figure)
    assert "90% CI" in _all_text(figure)


# Contract with Matplotlib ------------------------------------------------------------------


def test_plotting_leaves_the_backend_rcparams_and_pyplot_alone(tiny: Evaluation) -> None:
    import matplotlib.pyplot as plt

    backend = matplotlib.get_backend()
    before = dict(matplotlib.rcParams)
    open_figures = plt.get_fignums()
    for kind in KINDS:
        tiny.plot(kind)  # type: ignore[arg-type]
    assert matplotlib.get_backend() == backend
    assert dict(matplotlib.rcParams) == before
    assert plt.get_fignums() == open_figures


def test_an_unknown_kind_is_refused(tiny: Evaluation) -> None:
    with pytest.raises(SpecError, match="no standard plot called 'histogram'"):
        tiny.plot("histogram")  # type: ignore[arg-type]


def test_a_missing_matplotlib_gives_the_install_command(
    tiny: Evaluation, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in [m for m in sys.modules if m == "matplotlib" or m.startswith("matplotlib.")]:
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(MissingDependencyError, match=r'pip install "prognos\[plots\]"'):
        tiny.plot("roc")


def test_a_dollar_sign_in_a_subgroup_is_not_read_as_mathematical_text() -> None:
    base = evaluate(_predictions(), bootstrap_samples=0, subgroups=())
    values = [
        base.metric("auroc"),
        MetricValue(metric="auroc", value=0.6, lower=0.5, upper=0.7, subgroup="race=$x$"),
    ]
    evaluation = Evaluation._create(
        outcome_type="binary",
        label="test",
        n=base.n,
        n_outcomes=base.n_outcomes,
        values=values,
        calibration=base.calibration,
        calibration_curve=base.calibration_curve,
        thresholds=base.thresholds,
        confidence_level=0.95,
    )
    figure = evaluation.plot("subgroups")
    labels = [t.get_text() for t in figure.axes[0].get_yticklabels()]
    assert labels == ["Everyone", r"Race: \$x\$"]
    figure.canvas.draw()


# Found by the milestone 3 review ----------------------------------------------------------


def _with_tables(evaluation: Evaluation, **tables: pa.Table) -> Evaluation:
    """The same evaluation with some of its tables replaced."""
    values = [
        evaluation.metric(r["metric"], subgroup=r["subgroup"])
        for r in evaluation.metrics.to_pylist()
    ]
    return Evaluation._create(
        outcome_type="binary",
        label=evaluation.label,
        n=evaluation.n,
        n_outcomes=evaluation.n_outcomes,
        values=values,
        calibration=tables.get("calibration", evaluation.calibration),
        calibration_curve=tables.get("calibration_curve", evaluation.calibration_curve),
        thresholds=tables.get("thresholds", evaluation.thresholds),
        confidence_level=0.95,
        subgroups=evaluation.subgroups,
    )


def _replace_column(table: pa.Table, name: str, values: NDArray[np.float64]) -> pa.Table:
    column = pa.array([None if np.isnan(v) else float(v) for v in values], pa.float64())
    return table.set_column(table.column_names.index(name), name, column)


def _occupied_bins(figure: Figure, gid: str) -> list[tuple[float, float]]:
    (stairs,) = _artists(figure, gid)
    values, edges = stairs.get_data().values, stairs.get_data().edges
    return [(float(edges[k]), float(edges[k + 1])) for k in np.flatnonzero(values > 0)]


@pytest.mark.parametrize("risk", [0.005, 0.0123, 0.05, 0.07, 0.2, 0.205, 0.29, 0.57, 0.9])
def test_a_constant_risk_fills_one_bin_that_holds_it(risk: float) -> None:
    # Risks on the 0.01 grid were spread over two bins, half of them below the risk.
    n = 400
    evaluation = evaluate(
        _predictions(n, risk=np.full(n, risk), outcome=np.arange(n) % 5 == 0),
        bootstrap_samples=0,
    )
    figure = evaluation.plot("risk_distribution")
    for gid in ("outcome", "no_outcome"):
        ((low, high),) = _occupied_bins(figure, gid)
        assert low <= risk < high and high - low <= 0.01 + 1e-12


def test_a_perfect_model_puts_each_class_in_the_bin_of_its_risk() -> None:
    n = 400
    outcome = np.arange(n) % 5 == 0
    risk = np.where(outcome, 0.9, 0.05)
    evaluation = evaluate(_predictions(n, risk=risk, outcome=outcome), bootstrap_samples=0)
    figure = evaluation.plot("risk_distribution")
    assert _occupied_bins(figure, "outcome") == [pytest.approx((0.9, 0.91))]
    assert _occupied_bins(figure, "no_outcome") == [pytest.approx((0.05, 0.06))]


def test_few_distinct_risks_leave_out_the_smoothed_curve_and_say_why() -> None:
    n = 800
    rng = np.random.default_rng(4)
    risk = rng.choice([0.11, 0.23, 0.26, 0.27, 0.42, 0.46], size=n)
    evaluation = evaluate(_predictions(n, risk=risk), bootstrap_samples=20)
    assert 0 < np.isfinite(_column(evaluation.calibration_curve, "observed_risk")).sum() < 10
    figure = evaluation.plot("calibration")
    assert not _artists(figure, "smoothed") and not _artists(figure, "smoothed_interval")
    (note,) = _artists(figure, "curve_note")
    assert "Smoothed curve not shown" in note.get_text().replace("\n", " ")
    assert "Smoothed" not in [t.get_text() for t in figure.axes[0].get_legend().get_texts()]
    _check_calibration(evaluation)


def test_an_isolated_smoothed_estimate_is_drawn_as_a_marker_with_its_interval() -> None:
    rng = np.random.default_rng(6)
    risk = np.concatenate([rng.uniform(0.05, 0.3, 600), np.full(60, 0.8)])
    evaluation = evaluate(_predictions(risk.size, risk=risk), bootstrap_samples=20)
    curve = evaluation.calibration_curve
    observed = _column(curve, "observed_risk")
    figure = evaluation.plot("calibration")
    x, y = _line(figure, "smoothed_points")
    assert x == pytest.approx([0.8]) and y == pytest.approx([observed[80]])
    (interval,) = _artists(figure, "smoothed_point_intervals")
    ((low_vertex, high_vertex),) = [p.vertices for p in interval.get_paths()]
    assert low_vertex[1] == pytest.approx(_column(curve, "lower")[80])
    assert high_vertex[1] == pytest.approx(_column(curve, "upper")[80])
    _, cy = _line(figure, "smoothed")
    assert np.isnan(cy[80]) and np.isfinite(cy).sum() >= 10
    _check_calibration_axes_hold_everything(figure)


def test_the_calibration_axes_hold_the_smoothed_curve_and_its_band(tiny: Evaluation) -> None:
    # The limit came from the risk groups only, so a higher curve and band were cut off.
    curve = tiny.calibration_curve
    observed = _column(curve, "observed_risk")
    high = np.where(np.isfinite(observed), np.minimum(observed + 0.6, 1.0), np.nan)
    evaluation = _with_tables(tiny, calibration_curve=_replace_column(curve, "upper", high))
    figure = evaluation.plot("calibration")
    assert figure.axes[0].get_ylim()[1] >= np.nanmax(high)
    _check_calibration_axes_hold_everything(figure)


def test_suppressed_risk_ranges_keep_the_risk_axis_near_the_risks(tiny: Evaluation) -> None:
    # A report draws from tables without the groups' risk range; its axis ran to 1.
    calibration = tiny.calibration
    missing = np.full(calibration.num_rows, np.nan)
    hidden = _replace_column(_replace_column(calibration, "max_risk", missing), "min_risk", missing)
    direct = tiny.plot("risk_distribution").axes[0].get_xlim()[1]
    shared = _with_tables(tiny, calibration=hidden).plot("risk_distribution").axes[0].get_xlim()[1]
    highest = float(np.max(_column(calibration, "max_risk")))
    assert highest < shared <= direct + 0.05 + 1e-12 and shared < 1.0


def test_a_constant_risk_gives_the_reason_in_the_roc_legend() -> None:
    n = 120
    evaluation = evaluate(
        _predictions(n, risk=np.full(n, 0.25), outcome=np.arange(n) % 4 == 0),
        bootstrap_samples=0,
    )
    reason = evaluation.metric("auroc").reason
    assert reason is not None
    legend = evaluation.plot("roc").axes[0].get_legend()
    texts = [t.get_text().replace("\n", " ") for t in legend.get_texts()]
    assert any(reason in text for text in texts)


def test_the_outline_without_the_outcome_is_drawn_above_the_filled_bars(tiny: Evaluation) -> None:
    figure = tiny.plot("risk_distribution")
    (other,) = _artists(figure, "no_outcome")
    (fill,) = _artists(figure, "outcome_fill")
    (outline,) = _artists(figure, "outcome")
    assert other.get_zorder() > max(fill.get_zorder(), outline.get_zorder())


def test_subgroup_axes_name_an_interval_only_when_one_is_drawn() -> None:
    without = evaluate(_predictions(), bootstrap_samples=0, subgroups=("sex",))
    labels = [a.get_xlabel() for a in without.plot("subgroups").axes]
    assert labels == ["AUROC", "Observed / expected"]
    with_ = evaluate(_predictions(), bootstrap_samples=20, subgroups=("sex",))
    labels = [a.get_xlabel() for a in with_.plot("subgroups").axes]
    assert labels == ["AUROC, 95% CI", "Observed / expected, 95% CI"]


def test_the_precision_recall_legend_calls_auprc_average_precision(tiny: Evaluation) -> None:
    assert "Average precision (AUPRC)" in _all_text(tiny.plot("precision_recall"))


@pytest.mark.parametrize("kind", KINDS)
def test_long_subtitles_fit_inside_the_figure(kind: str) -> None:
    evaluation = evaluate(_predictions(13_500, seed=2), bootstrap_samples=0)
    evaluation = Evaluation._create(
        outcome_type="binary",
        label="cv",
        n=evaluation.n,
        n_outcomes=evaluation.n_outcomes,
        values=[
            evaluation.metric(r["metric"], subgroup=r["subgroup"])
            for r in evaluation.metrics.to_pylist()
        ],
        calibration=evaluation.calibration,
        calibration_curve=evaluation.calibration_curve,
        thresholds=evaluation.thresholds,
        confidence_level=0.95,
    )
    figure = evaluation.plot(kind)  # type: ignore[arg-type]
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110)  # as the report does
    buffer.seek(0)
    image = matplotlib.image.imread(buffer, format="png")
    # The titles are in the top fifth; no ink may touch the left or right edge there.
    band = image[: image.shape[0] // 5, :, :3]
    edges = np.concatenate([band[:, :4], band[:, -4:]], axis=1)
    assert edges.min() > 0.95


# --- An evaluation collected from an export that withheld its counts -----------------------------


def _withheld(evaluation: Evaluation, minimum: int) -> Evaluation:
    """The evaluation as collect reads it back from an export with this minimum."""
    from prognos._export import shareable_evaluation
    from prognos._report import _drawable

    return _drawable(shareable_evaluation(evaluation, min_cell_count=minimum))


@pytest.mark.parametrize("kind", KINDS)
def test_a_collected_evaluation_without_its_outcome_count_says_what_cannot_be_drawn(
    kind: str,
) -> None:
    # Three entries with the outcome: the export withholds the outcome count and every
    # count and value computed from it, but shows the number of entries.
    outcome = np.zeros(400, dtype=bool)
    outcome[:3] = True
    evaluation = _withheld(evaluate(_predictions(outcome=outcome), bootstrap_samples=0), 5)
    assert evaluation._counts() == (400, None)
    assert evaluation.n == 400
    assert evaluation.n_outcomes is None
    figure = evaluation.plot(kind)  # type: ignore[arg-type]
    figure.savefig(io.BytesIO(), format="png")
    text = " ".join(_all_text(figure).split())
    assert "400 entries, outcome count withheld" in text
    if kind in ("roc", "precision_recall", "decision_curve", "risk_distribution", "calibration"):
        assert "number of entries with the outcome was withheld" in text
    assert not _artists(figure, "model")


@pytest.mark.parametrize("kind", KINDS)
def test_a_collected_evaluation_without_any_count_still_draws(kind: str) -> None:
    # Three entries in all: the number of entries is withheld too.
    evaluation = evaluate(
        _predictions(3, risk=np.array([0.1, 0.2, 0.3]), outcome=np.array([True, False, True])),
        bootstrap_samples=0,
    )
    withheld = _withheld(evaluation, 5)
    assert withheld._counts() == (None, None)
    figure = withheld.plot(kind)  # type: ignore[arg-type]
    figure.savefig(io.BytesIO(), format="png")
    text = " ".join(_all_text(figure).split())
    assert "counts withheld" in text
    if kind in ("roc", "precision_recall", "decision_curve", "risk_distribution"):
        assert "the number of entries was withheld" in text


def test_a_collected_calibration_draws_the_groups_the_export_shows(tiny: Evaluation) -> None:
    """With the counts shown, a collected evaluation draws as the local one does."""
    collected = _withheld(tiny, 5)
    assert collected._counts() == tiny._counts()
    figure = collected.plot("calibration")
    assert _artists(figure, "risk_groups")
    assert "withheld" not in _all_text(figure)


def test_a_forest_plot_marks_estimates_apart_and_says_why_one_is_missing() -> None:
    from prognos._plots import ForestRow, plot_forest

    rows = [
        ForestRow("lasso, site_a", 0.71, 0.65, 0.77),
        ForestRow("lasso, site_b", 0.68, 0.60, 0.75, hollow=True),
        ForestRow("lasso, site_c", None, reason="suppressed"),
    ]
    figure = plot_forest(rows, title="AUROC", axis="AUROC", reference=0.5, note="Open: apart.")
    figure.savefig(io.BytesIO(), format="png")
    (solid,) = _artists(figure, "estimates")
    assert list(solid.get_xdata()) == [0.71]
    (apart,) = _artists(figure, "estimates_apart")
    assert list(apart.get_xdata()) == [0.68]
    assert "not estimated: suppressed" in _all_text(figure)
    (reference,) = _artists(figure, "reference")
    assert list(reference.get_xdata()) == [0.5, 0.5]
    labels = [t.get_text() for t in figure.axes[0].get_yticklabels()]
    assert labels == ["lasso, site_a", "lasso, site_b", "lasso, site_c"]


# --- Survival plots (C8) ------------------------------------------------------------------


SURVIVAL_KINDS = ("roc", "calibration", "decision_curve", "risk_distribution", "subgroups")


def _survival_eval(
    n: int = 400,
    *,
    seed: int = 10,
    horizons: tuple[int, ...] = (90, 365),
    censor_rate: float = 0.3,
    early_events: int | None = None,
    low_risk_early: bool = False,
) -> Evaluation:
    rng = np.random.default_rng(seed)
    lp = rng.normal(scale=0.9, size=n)
    day = np.full(n, 400, dtype=np.int64)
    event = np.zeros(n, dtype=bool)
    if early_events is not None:
        # Fixed number of early events, late events, and substantial censoring before day 90.
        if early_events > 0:
            event[:early_events] = True
            day[:early_events] = rng.integers(10, 75, early_events)
        event[early_events : early_events + 60] = True
        day[early_events : early_events + 60] = rng.integers(140, 350, 60)
        n_cens = max(1, int(n * censor_rate))
        start = early_events + 60
        day[start : start + n_cens] = rng.integers(20, 85, n_cens)
    else:
        t_event = rng.exponential(800.0 / np.exp(lp))
        t_censor = rng.uniform(30.0, 500.0 / max(censor_rate, 0.05), n)
        day = np.maximum(1, np.ceil(np.minimum(t_event, t_censor))).astype(np.int64)
        event = (t_event <= t_censor) & (day <= horizons[-1])
        day = np.minimum(day, horizons[-1])
    sex = rng.choice(["female", "male"], n)
    age = rng.integers(40, 75, n)
    cols: dict[str, Any] = {
        "row_id": pa.array(np.arange(n), pa.int64()),
        "person_id": pa.array(np.arange(n), pa.int64()),
        "index_date": pa.array(np.zeros(n, dtype="datetime64[D]"), pa.date32()),
        "outcome": pa.array(event),
        "days_at_risk": pa.array(day, pa.int32()),
        "age": pa.array(age, pa.int16()),
        "sex": pa.array(sex).dictionary_encode(),
    }
    for h in horizons:
        scale = h / 800.0
        rate = np.clip(-np.expm1(-scale * np.exp(lp)), 1e-4, 0.99)
        if low_risk_early and h == horizons[0]:
            low = rng.uniform(0.001, 0.009, n // 4)
            rest = rng.uniform(0.01, 0.15, n - n // 4)
            rate = np.concatenate([low, rest])
            rng.shuffle(rate)
        cols[f"risk_{h}"] = pa.array(rate, pa.float64())
    preds = Predictions._create(
        pa.table(cols), outcome_type="survival", horizons=list(horizons), label="test"
    )
    return evaluate(preds, subgroups=("sex",), bootstrap_samples=20)


def test_precision_recall_is_refused_for_survival_evaluations() -> None:
    ev = _survival_eval()
    with pytest.raises(SpecError, match="precision-recall curve is not defined for survival"):
        ev.plot("precision_recall")


@pytest.mark.parametrize("kind", SURVIVAL_KINDS)
@pytest.mark.parametrize("horizon", [90, 365])
def test_every_survival_plot_draws_across_horizons_and_renders_to_png(
    kind: str, horizon: int, tmp_path: Path
) -> None:
    ev = _survival_eval(n=500, censor_rate=0.45)
    figure = ev.plot(kind, horizon=horizon)  # type: ignore[arg-type]
    assert isinstance(figure, Figure)
    out = tmp_path / f"{kind}_{horizon}.png"
    figure.savefig(out, format="png")
    assert out.stat().st_size > 1000


def test_survival_roc_calibration_decision_distribution_and_subgroups_use_horizon_tables() -> None:
    ev = _survival_eval(n=500, censor_rate=0.45)
    for h in (90, 365):
        # 1. ROC uses censoring-weighted thresholds and horizon AUC label.
        roc = ev.plot("roc", horizon=h)
        rx, ry = _line(roc, "model")
        assert (rx[0], ry[0]) == (0.0, 0.0) and (rx[-1], ry[-1]) == (1.0, 1.0)
        assert np.all(np.diff(rx) >= -1e-12) and np.all(np.diff(ry) >= -1e-12)
        assert np.all((rx >= 0.0) & (rx <= 1.0)) and np.all((ry >= 0.0) & (ry <= 1.0))
        assert f"AUC at day {h}" in _all_text(roc)
        assert "AUROC not estimated" not in _all_text(roc)

        # 2. Risk distribution has strictly non-negative bars despite heavy censoring.
        dist = ev.plot("risk_distribution", horizon=h)
        for gid in ("outcome", "no_outcome"):
            (stairs,) = _artists(dist, gid)
            vals = stairs.get_data().values
            assert np.all(np.isfinite(vals)) and np.all(vals >= 0.0)

        # 3. Calibration uses Kaplan-Meier y-axis and per-horizon events in subtitle.
        cal = ev.plot("calibration", horizon=h)
        assert cal.axes[0].get_ylabel() == "Observed risk (Kaplan-Meier)"
        events_h = sum(
            int(r["n_outcomes"]) for r in ev.calibration.to_pylist() if r["horizon"] == h
        )
        cal_text = " ".join(_all_text(cal).split())
        assert f"{events_h} with the outcome, by day {h} at risk" in cal_text

        # 4. Decision curve treat_all at t=0 matches KM risk F(h), both locally and collected.
        ome = ev.metric("observed_minus_expected", horizon=h).value
        assert ome is not None
        groups_h = [r for r in ev.calibration.to_pylist() if r["horizon"] == h]
        mean_risk = sum(r["n"] * r["mean_risk"] for r in groups_h) / sum(r["n"] for r in groups_h)
        expected_km = mean_risk + ome
        for shown_ev in (ev, _withheld(ev, 5)):
            dc = shown_ev.plot("decision_curve", horizon=h)
            tx, ty = _line(dc, "treat_all")
            implied_base = float(ty[0] + (1.0 - ty[0]) * tx[0])  # at t=0.01: F(h) = y*(1-t) + t
            # Exact check: treat_all = p - (1 - p) * t / (1 - t) -> p = (ty*(1-t) + t)
            implied_km = float(ty[0] * (1.0 - tx[0]) + tx[0])
            assert implied_km == pytest.approx(expected_km, abs=1e-6), implied_base

        # 5. Subgroups panel uses auc_at_horizon with finite estimates.
        sub = ev.plot("subgroups", horizon=h)
        sx, _ = _line(sub, "auc_at_horizon")
        assert np.isfinite(sx).all()
        assert f"AUC at day {h}" in _all_text(sub)


def test_survival_low_risk_cluster_keeps_loess_curve_visible() -> None:
    # Regression for Reviewer B's finding: when an early-horizon risk cluster lies below 0.01,
    # _near_risks must keep loess points near 0.01 visible rather than dropping them.
    ev = _survival_eval(n=500, early_events=20, censor_rate=0.25, low_risk_early=True)
    cal = ev.plot("calibration", horizon=90)
    assert _artists(cal, "smoothed")
    cx, cy = _line(cal, "smoothed")
    idx_01 = int(np.argmin(np.abs(cx - 0.01)))
    assert np.isfinite(cy[idx_01])


def test_survival_zero_event_early_horizon_plots_cleanly() -> None:
    ev = _survival_eval(n=300, early_events=0, censor_rate=0.25)
    roc = ev.plot("roc", horizon=90)
    assert not _artists(roc, "model") and _artists(roc, "note")
    for kind in ("calibration", "decision_curve", "risk_distribution", "subgroups"):
        fig = ev.plot(kind, horizon=90)  # type: ignore[arg-type]
        fig.savefig(io.BytesIO(), format="png")


def test_exported_survival_suppressed_horizon_shows_withheld_notes_and_keeps_late() -> None:
    ev = _survival_eval(n=400, early_events=3, censor_rate=0.2)
    collected = _withheld(ev, 5)
    for kind in SURVIVAL_KINDS:
        fig_90 = collected.plot(kind, horizon=90)  # type: ignore[arg-type]
        fig_90.savefig(io.BytesIO(), format="png")
        text_90 = " ".join(_all_text(fig_90).split())
        assert "outcome count withheld" in text_90
        if kind in ("roc", "decision_curve", "risk_distribution", "calibration"):
            assert "counts by day 90 were withheld" in text_90
    roc_365 = collected.plot("roc", horizon=365)
    assert _artists(roc_365, "model")


def test_survival_roc_blanked_thresholds_and_metrics_only_horizon() -> None:
    ev = _survival_eval(n=400, early_events=20, censor_rate=0.2)
    blanked_thr = pa.Table.from_pylist(
        [
            dict(
                r,
                true_positives=None,
                false_positives=None,
                true_negatives=None,
                false_negatives=None,
                sensitivity=None,
                specificity=None,
                positive_predictive_value=None,
                negative_predictive_value=None,
                net_benefit=None,
            )
            if r["horizon"] == 90
            else r
            for r in ev.thresholds.to_pylist()
        ],
        schema=pa.schema([f.with_nullable(True) for f in ev.thresholds.schema]),
    )
    ev_blank = Evaluation._create(
        outcome_type="survival",
        label="test",
        n=ev.n,
        n_outcomes=ev.n_outcomes,
        values=[
            ev.metric(r["metric"], horizon=r["horizon"], subgroup=r["subgroup"])
            for r in ev.metrics.to_pylist()
        ],
        calibration=ev.calibration,
        calibration_curve=ev.calibration_curve,
        thresholds=blanked_thr,
        confidence_level=ev.confidence_level,
    )
    fig = ev_blank.plot("roc", horizon=90)
    assert "No threshold rows are available to draw the ROC curve." in _all_text(fig)

    # _view discovers horizons present only in evaluation.metrics.
    from prognos._plots import _view

    metrics_only = Evaluation._create(
        outcome_type="survival",
        label="test",
        n=ev.n,
        n_outcomes=ev.n_outcomes,
        values=[
            MetricValue(metric="auc_at_horizon", value=0.72, lower=None, upper=None, horizon=180)
        ],
        calibration=ev.calibration.slice(0, 0),
        calibration_curve=ev.calibration_curve.slice(0, 0),
        thresholds=ev.thresholds.slice(0, 0),
        confidence_level=0.95,
    )
    assert _view(metrics_only, 180).horizon == 180
