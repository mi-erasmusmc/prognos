"""The standard plots, drawn from the aggregate tables of an evaluation (ADR 0019).

Every plot reads only the tables an `Evaluation` holds (``metrics``,
``calibration``, ``calibration_curve`` and ``thresholds``) and its counts, never
predictions, so a plot can be redrawn from an export.

Matplotlib is the optional extra ``prognos[plots]`` and is imported inside the functions.
Figures are built on the Agg canvas directly, so the user's backend, ``rcParams`` and
pyplot's list of open figures are left alone.

Curves of discrimination use every cutoff the tables give: the thresholds of the fixed grid
(0.01 to 0.99) and the lowest risk of each calibration group. For an entry to be flagged at
a cutoff its risk must be at least the cutoff, so the entries flagged at the lowest risk of
a group are that group and every group above it. The groups follow the deciles of the
risks, so they add points where the fixed grid has none, such as below 0.01 for a rare
outcome.

An evaluation collected from an export can lack its counts: the export withheld the number
of entries with the outcome (and perhaps of entries) because it, or a count it would give
back, was below the minimum cell count, and blanked every count and value computed from
counts with it. A plot that needs a missing count then says so in the figure instead of
failing; what the tables still hold is drawn.

`plot_forest` draws one metric with its interval for several results, one row each,
for the report of a study.
"""

from __future__ import annotations

import math
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from prognos._errors import MissingDependencyError, SpecError, message

if TYPE_CHECKING:
    import pyarrow as pa
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    from prognos._evaluation import Evaluation

__all__ = ["Cutoffs", "ForestRow", "plot_evaluation", "plot_forest", "risk_cutoffs"]

# Okabe and Ito's colours, safe for colour-blind readers. The two data colours also differ
# in lightness, and every series has its own line style, so the plots survive greyscale.
_BLUE = "#0072B2"
_ORANGE = "#E69F00"
_INK = "#222222"
_GREY = "#767676"

_STYLE: dict[str, Any] = {
    "font.size": 9.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.5,
    "axes.edgecolor": _INK,
    "axes.labelcolor": _INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "xtick.color": _INK,
    "ytick.color": _INK,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "lines.linewidth": 1.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "text.usetex": False,
}

_LABELS = {
    "train": "Training rows (apparent)",
    "cv": "Training rows (cross-validated)",
    "test": "Test set",
    "validation": "Validation",
    "recalibrated": "Recalibrated",
    "new": "New entries",
}

_TITLES = {
    "roc": "ROC curve",
    "precision_recall": "Precision-recall curve",
    "calibration": "Calibration",
    "decision_curve": "Decision curve",
    "risk_distribution": "Distribution of predicted risk",
    "subgroups": "Performance by subgroup",
}

_RISK_AXIS = "Predicted risk (probability)"

# A subtitle longer than this is broken after the evaluation's name, so it fits the
# narrowest figure (ROC and precision-recall) at any resolution.
_SUBTITLE_WIDTH = 52

# With fewer grid points than this having a smoothed estimate, the predicted risks take
# only a few distinct values: the loess then interpolates between clusters, and at each
# cluster it says no more than the risk group there, so the curve is left out.
_MIN_CURVE_POINTS = 10


@dataclass(frozen=True, slots=True)
class Cutoffs:
    """The entries flagged at each risk cutoff: everyone whose risk is at least ``cutoff``.

    Attributes:
        cutoff: The cutoffs, ascending and distinct.
        outcomes: Flagged entries with the outcome at each cutoff (true positives).
        others: Flagged entries without the outcome (false positives).
        from_groups: True where the cutoff is the lowest risk of a calibration group rather
            than a threshold of the grid.
    """

    cutoff: NDArray[np.float64]
    outcomes: NDArray[np.float64]
    others: NDArray[np.float64]
    from_groups: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class _View:
    """The parts of an evaluation one plot needs, at one horizon, with nulls as NaN."""

    label: str
    outcome_type: str
    horizon: int | None
    n: int | None
    n_outcomes: int | None
    level: float | None
    calibration: dict[str, NDArray[np.float64]]
    curve: dict[str, NDArray[np.float64]]
    thresholds: dict[str, NDArray[np.float64]]
    metrics: list[dict[str, Any]]

    @property
    def is_survival(self) -> bool:
        """Whether the evaluation is for a survival outcome."""
        return self.outcome_type == "survival"

    @property
    def counted(self) -> bool:
        """Whether both counts are known (not withheld by an export)."""
        return self.n is not None and self.n_outcomes is not None

    @property
    def horizon_suppressed(self) -> bool:
        """Whether this view's overall outcome counts were suppressed."""
        if not self.counted:
            return True
        if self.is_survival and self.horizon is not None:
            return any(
                r["subgroup"] is None
                and r.get("horizon") == self.horizon
                and r["value"] is None
                and r["reason"] == "suppressed"
                for r in self.metrics
            )
        return False

    @property
    def horizon_events(self) -> int | None:
        """Observed events by the horizon when all calibration groups show them."""
        if not self.is_survival:
            return self.n_outcomes
        events = self.calibration["n_outcomes"]
        if events.size and np.isfinite(events).all():
            return round(float(events.sum()))
        return None

    @property
    def horizon_risk(self) -> float:
        """Kaplan-Meier outcome risk by the horizon (or binary prevalence)."""
        if not self.is_survival:
            return self.prevalence
        ome = self.metric("observed_minus_expected")
        if ome is not None and ome["value"] is not None:
            n_arr = self.calibration["n"]
            mr_arr = self.calibration["mean_risk"]
            if (
                n_arr.size
                and np.isfinite(n_arr).all()
                and np.isfinite(mr_arr).all()
                and float(n_arr.sum()) > 0
            ):
                mean_risk = float(np.dot(n_arr, mr_arr) / n_arr.sum())
                return float(np.clip(mean_risk + float(ome["value"]), 0.0, 1.0))
            oe = self.metric("observed_expected_ratio")
            if oe is not None and oe["value"] is not None:
                oe_v, ome_v = float(oe["value"]), float(ome["value"])
                if oe_v == 0.0:
                    return 0.0
                if abs(oe_v - 1.0) > 1e-6:
                    return float(np.clip(oe_v * ome_v / (oe_v - 1.0), 0.0, 1.0))
        tp = self.thresholds["true_positives"]
        fp = self.thresholds["false_positives"]
        tn = self.thresholds["true_negatives"]
        fn = self.thresholds["false_negatives"]
        finite = np.isfinite(tp) & np.isfinite(fp) & np.isfinite(tn) & np.isfinite(fn)
        for k in np.flatnonzero(finite):
            total = float(tp[k] + fp[k] + tn[k] + fn[k])
            if total > 0:
                return float(np.clip((tp[k] + fn[k]) / total, 0.0, 1.0))
        return math.nan

    @property
    def subtitle(self) -> str:
        label = _LABELS.get(self.label, self.label)
        if self.n is None:
            text = f"{label}: counts withheld"
        elif self.n_outcomes is None or self.horizon_suppressed:
            text = f"{label}: {self.n} entries, outcome count withheld"
        elif self.is_survival:
            if self.horizon_events is not None:
                text = f"{label}: {self.n} entries, {self.horizon_events} with the outcome"
            else:
                text = f"{label}: {self.n} entries"
        else:
            text = f"{label}: {self.n} entries, {self.n_outcomes} with the outcome"
        if self.horizon is not None:
            text += f", by day {self.horizon} at risk"
        if len(text) > _SUBTITLE_WIDTH:
            text = text.replace(": ", ":\n", 1)
        return _plain(text)

    @property
    def prevalence(self) -> float:
        if self.n is None or self.n_outcomes is None or self.n == 0:
            return math.nan
        return self.n_outcomes / self.n

    def metric(self, name: str, subgroup: str | None = None) -> dict[str, Any] | None:
        for row in self.metrics:
            if row["metric"] == name and row["subgroup"] == subgroup:
                return row
        return None

    @property
    def interval_name(self) -> str:
        return "CI" if self.level is None else f"{self.level:.0%} CI"


def _check_figsize(figsize: tuple[float, float] | None) -> tuple[float, float] | None:
    if figsize is None:
        return None
    if isinstance(figsize, (str, bytes)) or not isinstance(figsize, Sequence) or len(figsize) != 2:
        raise SpecError(
            message(
                "figsize must be a (width, height) pair of positive numbers.",
                "It sets the size of the Matplotlib figure in inches.",
                "Pass a 2-tuple such as (6.0, 4.5) or None.",
                figsize,
            )
        )
    w, h = figsize[0], figsize[1]
    if (
        isinstance(w, bool)
        or isinstance(h, bool)
        or not isinstance(w, (int, float))
        or not isinstance(h, (int, float))
        or not math.isfinite(float(w))
        or not math.isfinite(float(h))
        or float(w) <= 0
        or float(h) <= 0
    ):
        raise SpecError(
            message(
                "figsize dimensions must be positive finite numbers.",
                "Matplotlib requires strictly positive width and height in inches.",
                "Pass a pair of positive numbers such as (6.0, 4.5).",
                figsize,
            )
        )
    return (float(w), float(h))


def _is_axes(obj: object) -> bool:
    return (
        callable(getattr(obj, "plot", None))
        and callable(getattr(obj, "set_xlabel", None))
        and getattr(obj, "figure", None) is not None
    )


def _resolve_single_axes(ax: object, *, what: str) -> Axes:
    if _is_axes(ax):
        return cast("Axes", ax)
    raise SpecError(
        message(
            f"{what} expects a single Matplotlib Axes for ax.",
            f"Got {type(ax).__name__}, which is not a Matplotlib Axes instance.",
            "Pass a single Matplotlib Axes (e.g. from fig.add_subplot()), or leave ax=None.",
            type(ax).__name__,
        )
    )


def _resolve_pair_axes(ax: object, *, what: str, panels: str) -> tuple[Axes, Axes]:
    if _is_axes(ax):
        raise SpecError(
            message(
                f"{what} draws two panels ({panels}) and cannot draw into a single Axes.",
                "Passing one Axes would drop the second panel.",
                "Pass a pair of Axes (ax1, ax2), or leave ax=None and pass figsize=(w, h).",
                type(ax).__name__,
            )
        )
    if isinstance(ax, np.ndarray):
        items: list[object] = list(ax.ravel())
    elif isinstance(ax, Sequence) and not isinstance(ax, (str, bytes)):
        items = list(ax)
    else:
        items = []
    if len(items) == 2 and all(_is_axes(item) for item in items):
        return (cast("Axes", items[0]), cast("Axes", items[1]))
    raise SpecError(
        message(
            f"{what} draws two panels ({panels}) and requires a pair of Matplotlib Axes.",
            "Pass two Axes instances (for example from fig.subplots(1, 2) or fig.subplots(2, 1)).",
            "Pass a 2-element sequence of Axes, or leave ax=None.",
            type(ax).__name__,
        )
    )


def plot_evaluation(
    evaluation: Evaluation,
    kind: str,
    *,
    horizon: int | None = None,
    ax: Axes | Sequence[Axes] | None = None,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Return a Matplotlib figure of one of the standard plots.

    The figure is drawn only from the aggregate tables of the evaluation. It is not shown;
    save it with ``figure.savefig(path)``, or let a notebook display it.

    Args:
        evaluation: The evaluation to draw.
        kind: One of ``"roc"``, ``"precision_recall"`` (binary evaluations only),
            ``"calibration"``, ``"decision_curve"``, ``"risk_distribution"`` and
            ``"subgroups"``.
        horizon: For survival evaluations, the horizon in days at risk. Defaults to the
            last. Ignored for binary evaluations.
        ax: Optional Matplotlib ``Axes`` (or pair of ``Axes`` for two-panel plots
            ``"calibration"`` and ``"subgroups"``) to draw into instead of creating a new
            figure. Cannot be combined with ``figsize``.
        figsize: Optional ``(width, height)`` in inches for a new figure.

    Returns:
        A ``matplotlib.figure.Figure`` (``ax.figure`` when ``ax`` is supplied, otherwise a
        new figure on the Agg canvas).

    Raises:
        MissingDependencyError: If Matplotlib is not installed.
        SpecError: If ``kind`` is not a standard plot, ``"precision_recall"`` is
            asked for a survival evaluation, ``horizon`` was not evaluated, ``ax`` and
            ``figsize`` are both passed, or ``ax``/``figsize`` is invalid.
    """
    if not isinstance(kind, str) or kind not in _DRAW:
        raise SpecError(
            message(
                f"There is no standard plot called {kind!r}.",
                f"The standard plots are {', '.join(repr(k) for k in _DRAW)}.",
                "Pass one of those names.",
                kind,
            )
        )
    if evaluation.outcome_type == "binary" and horizon is not None:
        raise SpecError(
            message(
                "A binary evaluation cannot be plotted at a specific horizon.",
                "A binary evaluation covers the whole time-at-risk, not separate days at risk.",
                "Leave horizon out, or plot a survival evaluation.",
                horizon,
            )
        )
    if kind == "precision_recall" and evaluation.outcome_type == "survival":
        raise SpecError(
            message(
                "The precision-recall curve is not defined for survival evaluations.",
                "Survival evaluations support ROC, calibration, decision curve, risk "
                "distribution and subgroup plots.",
                "Pass 'roc', 'calibration', 'decision_curve', 'risk_distribution' or 'subgroups'.",
                kind,
            )
        )
    checked_size = _check_figsize(figsize)
    if ax is not None and checked_size is not None:
        raise SpecError(
            message(
                "Cannot pass both ax and figsize to plot().",
                "An existing Axes already belongs to a figure with its own size.",
                "Pass either ax or figsize, not both.",
                checked_size,
            )
        )
    figure_class, canvas_class, rc_context = _matplotlib()
    view = _view(evaluation, horizon)
    if ax is not None:
        if kind in ("calibration", "subgroups"):
            pair = _resolve_pair_axes(
                ax,
                what=f"plot({kind!r})",
                panels=(
                    "calibration curve and risk distribution"
                    if kind == "calibration"
                    else "discrimination and calibration"
                ),
            )
            figure = cast("Figure", pair[0].figure)
            with rc_context(_STYLE):
                _DRAW[kind](figure, view, pair)
            return figure
        single = _resolve_single_axes(ax, what=f"plot({kind!r})")
        figure = cast("Figure", single.figure)
        with rc_context(_STYLE):
            _DRAW[kind](figure, view, single)
        return figure
    with rc_context(_STYLE):
        size = checked_size if checked_size is not None else _SIZES[kind](view)
        figure = figure_class(figsize=size, layout="constrained")
        canvas_class(figure)
        _DRAW[kind](figure, view, None)
    return figure


def _matplotlib() -> tuple[Any, Any, Any]:
    """Return Matplotlib's ``Figure``, the Agg canvas and ``rc_context``."""
    try:
        from matplotlib import rc_context
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as error:
        raise MissingDependencyError(
            message(
                "Matplotlib is not installed.",
                "prognos draws its plots with Matplotlib, an optional dependency.",
                'Install it with: pip install "prognos[plots]".',
                "import matplotlib",
            )
        ) from error
    return Figure, FigureCanvasAgg, rc_context


def _plain(text: str) -> str:
    """Escape the characters Matplotlib would read as mathematical text."""
    return text.replace("$", r"\$")


def _floats(table: pa.Table, name: str) -> NDArray[np.float64]:
    values = table.column(name).to_pylist()
    return np.array([math.nan if v is None else float(v) for v in values], dtype=np.float64)


def _floats_optional(table: pa.Table, name: str) -> NDArray[np.float64]:
    if name not in table.column_names:
        return np.full(table.num_rows, math.nan, dtype=np.float64)
    return _floats(table, name)


def _rows_at(table: pa.Table, horizon: int | None) -> pa.Table:
    if "horizon" not in table.column_names:
        return table
    keep = [h == horizon for h in table.column("horizon").to_pylist()]
    import pyarrow as pa

    return table.filter(pa.array(keep, pa.bool_()))


def _view(evaluation: Evaluation, horizon: int | None) -> _View:
    calibration = evaluation.calibration
    thresholds = evaluation.thresholds
    curve = evaluation.calibration_curve
    if evaluation.outcome_type == "binary":
        horizon = None
    else:
        known = sorted(
            {
                h
                for table in (calibration, thresholds, curve, evaluation.metrics)
                for h in table.column("horizon").to_pylist()
                if h is not None
            }
        )
        if horizon is None:
            horizon = known[-1] if known else None
        elif horizon not in known:
            raise SpecError(
                message(
                    f"The evaluation has no results by day {horizon} at risk.",
                    f"It was evaluated at the horizons {known}.",
                    "Pass one of those horizons, or None for the last.",
                    horizon,
                )
            )
    calibration = _rows_at(calibration, horizon)
    thresholds = _rows_at(thresholds, horizon)
    curve = _rows_at(curve, horizon)
    metrics = [
        row
        for row in evaluation.metrics.to_pylist()
        if row["horizon"] is None or row["horizon"] == horizon
    ]
    level = evaluation.confidence_level
    # An evaluation collected from an export may lack its counts (withheld there).
    n, n_outcomes = evaluation._counts()
    return _View(
        label=str(evaluation.label),
        outcome_type=str(evaluation.outcome_type),
        horizon=horizon,
        n=None if n is None else int(n),
        n_outcomes=None if n_outcomes is None else int(n_outcomes),
        level=None if level is None else float(level),
        calibration={name: _floats_optional(calibration, name) for name in _CALIBRATION_COLUMNS},
        curve={name: _floats(curve, name) for name in ("risk", "observed_risk", "lower", "upper")},
        thresholds={name: _floats_optional(thresholds, name) for name in _THRESHOLD_COLUMNS},
        metrics=metrics,
    )


_CALIBRATION_COLUMNS = (
    "risk_group",
    "min_risk",
    "max_risk",
    "n",
    "n_outcomes",
    "n_censored",
    "mean_risk",
    "observed_risk",
    "lower",
    "upper",
)
_THRESHOLD_COLUMNS = (
    "threshold",
    "true_positives",
    "false_positives",
    "true_negatives",
    "false_negatives",
    "sensitivity",
    "specificity",
    "net_benefit",
)


def risk_cutoffs(
    calibration: Mapping[str, NDArray[np.float64]],
    thresholds: Mapping[str, NDArray[np.float64]],
    *,
    n: int,
    n_outcomes: int,
) -> Cutoffs:
    """Merge the cutoffs of the threshold table and of the calibration groups.

    A group's cutoff is its lowest risk; the entries flagged there are the group and the
    groups above it. A group whose counts are missing (suppressed) leaves out the cutoffs
    that would need its counts, and so does a threshold row with missing counts.

    Args:
        calibration: Columns ``risk_group``, ``min_risk``, ``n`` and ``n_outcomes``, NaN
            where missing.
        thresholds: Columns ``threshold``, ``true_positives`` and ``false_positives``.
        n: Entries evaluated.
        n_outcomes: Entries with the outcome.

    Returns:
        The cutoffs in ascending order. Where a group's lowest risk equals a threshold,
        the cutoff appears once, as a threshold of the grid (the counts are the same).
    """
    values: list[tuple[float, float, float, bool]] = []
    order = np.argsort(np.asarray(calibration["risk_group"], dtype=np.float64), kind="stable")
    low = np.asarray(calibration["min_risk"], dtype=np.float64)[order]
    size = np.asarray(calibration["n"], dtype=np.float64)[order]
    events = np.asarray(calibration["n_outcomes"], dtype=np.float64)[order]
    others = size - events
    known = np.isfinite(size) & np.isfinite(events)
    groups = len(order)
    for k in range(groups):
        if not math.isfinite(low[k]):
            continue
        if known[k:].all():
            flagged = (float(events[k:].sum()), float(others[k:].sum()))
        elif known[:k].all():
            flagged = (
                float(n_outcomes - events[:k].sum()),
                float(n - n_outcomes - others[:k].sum()),
            )
        else:
            continue
        values.append((float(low[k]), *flagged, True))
    grid = np.asarray(thresholds["threshold"], dtype=np.float64)
    tp = np.asarray(thresholds["true_positives"], dtype=np.float64)
    fp = np.asarray(thresholds["false_positives"], dtype=np.float64)
    for t, a, b in zip(grid.tolist(), tp.tolist(), fp.tolist(), strict=True):
        if math.isfinite(t) and math.isfinite(a) and math.isfinite(b):
            values.append((t, a, b, False))
    values.sort(key=lambda v: (v[0], v[3]))
    merged: list[tuple[float, float, float, bool]] = []
    for value in values:
        if merged and merged[-1][0] == value[0]:
            continue
        merged.append(value)
    return Cutoffs(
        cutoff=np.array([v[0] for v in merged], dtype=np.float64),
        outcomes=np.array([v[1] for v in merged], dtype=np.float64),
        others=np.array([v[2] for v in merged], dtype=np.float64),
        from_groups=np.array([v[3] for v in merged], dtype=np.bool_),
    )


def _cutoffs(view: _View) -> Cutoffs:
    assert view.n is not None and view.n_outcomes is not None  # callers check counted
    return risk_cutoffs(view.calibration, view.thresholds, n=view.n, n_outcomes=view.n_outcomes)


def _withheld_text(view: _View, what: str) -> str:
    """Say plainly that a plot, or part of one, cannot be drawn without a withheld count."""
    if not view.counted:
        count = "number of entries" if view.n is None else "number of entries with the outcome"
        return textwrap.fill(
            f"{what} cannot be drawn: the {count} was withheld when these results were "
            "exported, because it or a count it would give back was below the minimum cell "
            "count, and every count computed from it was withheld with it.",
            48,
        )
    return textwrap.fill(
        f"{what} cannot be drawn: the counts by day {view.horizon} were withheld when these "
        "results were exported, because a count or difference at this horizon was below the "
        "minimum cell count.",
        48,
    )


def _highest_risk(view: _View) -> float:
    """Return the highest predicted risk, or an upper bound on it from the threshold table.

    An export or report suppresses the risk range of the calibration groups; the lowest
    threshold above the last one at which anybody is flagged is then above every risk.
    """
    high = view.calibration["max_risk"]
    if high.size and np.isfinite(high).any():
        return float(np.nanmax(high))
    t = view.thresholds["threshold"]
    flagged = view.thresholds["true_positives"] + view.thresholds["false_positives"]
    some = np.isfinite(t) & (flagged > 0)
    last = float(np.max(t[some])) if some.any() else 0.0
    above = t[np.isfinite(t) & (flagged == 0) & (t > last)]
    return float(np.min(above)) if above.size else 1.0


def _risk_limit(view: _View, *extra: NDArray[np.float64]) -> float:
    """Return the upper end of a risk axis: a little above the highest value drawn, at most 1.

    Args:
        view: The evaluation; its highest predicted risk is always inside.
        *extra: Other values drawn on the axis (NaN where nothing is drawn).
    """
    finite = [_highest_risk(view)]
    finite += [float(np.nanmax(c)) for c in extra if c.size and np.isfinite(c).any()]
    top = max(finite) * 1.1 + 0.01
    return float(min(1.0, math.ceil(top * 20) / 20))


def _note(axes: Axes, text: str) -> None:
    """Write a plain message in the middle of an axes, for something that cannot be drawn."""
    axes.text(
        0.5,
        0.5,
        _plain(text),
        transform=axes.transAxes,
        ha="center",
        va="center",
        wrap=True,
        color=_INK,
        gid="note",
        # Over any reference line already drawn, such as the diagonal.
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.0},
    )


def _missing_reason(view: _View, metric: str, fallback: str) -> str:
    row = view.metric(metric)
    if row is not None and row["value"] is None and row["reason"]:
        return str(row["reason"])
    return fallback


def _titles(figure: Figure, axes: Axes, kind: str, view: _View, *, embedded: bool = False) -> None:
    if embedded:
        axes.set_title(f"{_TITLES[kind]}\n{view.subtitle}", color=_INK)
    else:
        figure.suptitle(_TITLES[kind], fontweight="bold", fontsize=11, color=_INK)
        axes.set_title(view.subtitle, color=_INK)


def _interval_text(row: dict[str, Any] | None, name: str, view: _View) -> str:
    if row is None or row["value"] is None:
        text = f"{name} not estimated"
        if row is not None and row["reason"]:
            text += f": {row['reason']}"
        return textwrap.fill(text, 44)
    text = f"{name} {row['value']:.3f}"
    if row["lower"] is not None and row["upper"] is not None:
        text += f" ({view.interval_name} {row['lower']:.3f} to {row['upper']:.3f})"
    return text


def _draw_roc(figure: Figure, view: _View, ax: Axes | None = None) -> None:
    embedded = ax is not None
    axes = ax if ax is not None else figure.add_subplot()
    _titles(figure, axes, "roc", view, embedded=embedded)
    axes.plot(
        [0, 1], [0, 1], color=_GREY, linestyle=":", linewidth=1.2, label="Chance", gid="chance"
    )
    if view.horizon_suppressed:
        _note(axes, _withheld_text(view, "The ROC curve"))
    elif view.is_survival:
        t = view.thresholds["threshold"]
        sens = view.thresholds["sensitivity"]
        spec = view.thresholds["specificity"]
        valid = np.isfinite(t) & np.isfinite(sens) & np.isfinite(spec)
        if valid.any():
            order = np.argsort(t[valid], kind="stable")
            # From the highest threshold (nobody flagged) to the lowest (everyone flagged).
            fpr = np.clip(
                np.concatenate([[0.0], (1.0 - spec[valid][order])[::-1], [1.0]]), 0.0, 1.0
            )
            tpr = np.clip(np.concatenate([[0.0], sens[valid][order][::-1], [1.0]]), 0.0, 1.0)
            name = f"AUC at day {view.horizon}" if view.horizon is not None else "AUC"
            label = _interval_text(view.metric("auc_at_horizon"), name, view)
            axes.plot(fpr, tpr, color=_BLUE, linestyle="-", label=_plain(label), gid="model")
            axes.legend(loc="lower right")
        else:
            auc = view.metric("auc_at_horizon")
            auc_val = None if auc is None else auc.get("value")
            if auc_val is not None and math.isfinite(float(auc_val)):
                _note(axes, "No threshold rows are available to draw the ROC curve.")
            else:
                _note(
                    axes,
                    _missing_reason(
                        view,
                        "auc_at_horizon",
                        "The ROC curve needs entries with and without the outcome at this horizon.",
                    ),
                )
    elif view.n_outcomes and view.n is not None and view.n - view.n_outcomes > 0:
        without = view.n - view.n_outcomes
        cuts = _cutoffs(view)
        # From the highest cutoff (nobody flagged) to the lowest (everyone flagged).
        fpr = np.concatenate([[0.0], (cuts.others / without)[::-1], [1.0]])
        tpr = np.concatenate([[0.0], (cuts.outcomes / view.n_outcomes)[::-1], [1.0]])
        label = _interval_text(view.metric("auroc"), "AUROC", view)
        axes.plot(fpr, tpr, color=_BLUE, linestyle="-", label=_plain(label), gid="model")
        axes.legend(loc="lower right")
    else:
        _note(
            axes,
            _missing_reason(
                view, "auroc", "The ROC curve needs entries with and without the outcome."
            ),
        )
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1)
    axes.set_aspect("equal")
    axes.set_xlabel("1 - specificity (false positive rate, proportion)")
    axes.set_ylabel("Sensitivity (true positive rate, proportion)")


def _draw_precision_recall(figure: Figure, view: _View, ax: Axes | None = None) -> None:
    embedded = ax is not None
    axes = ax if ax is not None else figure.add_subplot()
    _titles(figure, axes, "precision_recall", view, embedded=embedded)
    if not view.counted:
        _note(axes, _withheld_text(view, "The precision-recall curve"))
    elif view.n_outcomes:
        prevalence = view.prevalence
        axes.axhline(
            prevalence,
            color=_GREY,
            linestyle=":",
            linewidth=1.2,
            label=f"Outcome proportion ({prevalence:.3f})",
            gid="prevalence",
        )
        cuts = _cutoffs(view)
        flagged = cuts.outcomes + cuts.others
        keep = flagged > 0
        recall = np.concatenate([(cuts.outcomes[keep] / view.n_outcomes)[::-1], [1.0]])
        precision = np.concatenate([(cuts.outcomes[keep] / flagged[keep])[::-1], [prevalence]])
        label = _interval_text(view.metric("auprc"), "Average precision (AUPRC)", view)
        axes.plot(
            recall,
            precision,
            color=_BLUE,
            linestyle="-",
            drawstyle="steps-pre",
            label=_plain(label),
            gid="model",
        )
        axes.legend(loc="upper right")
    else:
        _note(axes, _missing_reason(view, "auprc", "The curve needs entries with the outcome."))
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1)
    axes.set_aspect("equal")
    axes.set_xlabel("Recall (sensitivity, proportion)")
    axes.set_ylabel("Precision (positive predictive value, proportion)")


def _survival_distribution(
    view: _View,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return censoring-weighted risk distribution edges and shares from threshold rows."""
    t = view.thresholds["threshold"]
    tp = view.thresholds["true_positives"]
    fp = view.thresholds["false_positives"]
    tn = view.thresholds["true_negatives"]
    fn = view.thresholds["false_negatives"]
    valid = np.isfinite(t) & np.isfinite(tp) & np.isfinite(fp) & np.isfinite(tn) & np.isfinite(fn)
    if not valid.any():
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty
    order = np.argsort(t[valid], kind="stable")
    t, tp, fp, tn, fn = (
        t[valid][order],
        tp[valid][order],
        fp[valid][order],
        tn[valid][order],
        fn[valid][order],
    )
    cases_total = float(tp[0] + fn[0])
    controls_total = float(fp[0] + tn[0])
    if cases_total <= 0.0 and controls_total <= 0.0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty
    tp = np.minimum.accumulate(np.clip(tp, 0.0, cases_total))
    fp = np.minimum.accumulate(np.clip(fp, 0.0, controls_total))
    keep = (t > 0.0) & (t < 1.0)
    t_k, tp_k, fp_k = t[keep], tp[keep], fp[keep]
    if t_k.size > 1:
        distinct = np.concatenate([[True], np.diff(t_k) > 0.0])
        t_k, tp_k, fp_k = t_k[distinct], tp_k[distinct], fp_k[distinct]
    edges = np.concatenate([[0.0], t_k, [1.0]])
    cumulative_cases = np.concatenate([[cases_total], tp_k, [0.0]])
    cumulative_controls = np.concatenate([[controls_total], fp_k, [0.0]])
    widths = np.diff(edges) / 0.01
    outcome_share = (
        -np.diff(cumulative_cases) / cases_total / widths * 100.0
        if cases_total > 0.0
        else np.zeros(widths.size, dtype=np.float64)
    )
    other_share = (
        -np.diff(cumulative_controls) / controls_total / widths * 100.0
        if controls_total > 0.0
        else np.zeros(widths.size, dtype=np.float64)
    )
    return edges, outcome_share, other_share


def _distribution(
    view: _View,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return bin edges and the share of entries with and without the outcome per 0.01 of risk.

    The bins are cut at the thresholds of the grid, and below the lowest threshold at the
    lowest risks of the calibration groups (binary) or across finite IPCW threshold rows
    (survival). Each share is the proportion of the entries in that outcome class whose
    risk falls in the bin, divided by the bin's width in units of 0.01, so bins of
    different widths compare.
    """
    if view.is_survival:
        return _survival_distribution(view)
    assert view.n is not None and view.n_outcomes is not None  # callers check counted
    cuts = _cutoffs(view)
    grid = ~cuts.from_groups
    lowest = float(np.min(cuts.cutoff[grid])) if grid.any() else math.inf
    keep = grid | (cuts.cutoff < lowest)
    cutoff = cuts.cutoff[keep]
    above_outcomes = cuts.outcomes[keep]
    above_others = cuts.others[keep]
    if cutoff.size and cutoff[0] <= 0.0:
        cutoff, above_outcomes, above_others = cutoff[1:], above_outcomes[1:], above_others[1:]
    edges = np.concatenate([[0.0], cutoff, [1.0]])
    without = view.n - view.n_outcomes
    cumulative_outcomes = np.concatenate([[view.n_outcomes], above_outcomes, [0.0]])
    cumulative_others = np.concatenate([[without], above_others, [0.0]])
    widths = np.diff(edges) / 0.01
    outcome_share = -np.diff(cumulative_outcomes) / max(view.n_outcomes, 1) / widths * 100
    other_share = -np.diff(cumulative_others) / max(without, 1) / widths * 100
    return edges, outcome_share, other_share


def _draw_distribution(axes: Axes, view: _View, *, legend: bool = True) -> None:
    edges, outcome_share, other_share = _distribution(view)
    axes.stairs(
        other_share,
        edges,
        fill=False,
        color=_ORANGE,
        linestyle="--",
        linewidth=1.6,
        label="Without the outcome",
        gid="no_outcome",
        zorder=3,
    )
    axes.stairs(
        outcome_share,
        edges,
        fill=True,
        facecolor=_BLUE,
        alpha=0.35,
        edgecolor=_BLUE,
        label="With the outcome",
        gid="outcome_fill",
        zorder=1,
    )
    axes.stairs(
        outcome_share, edges, fill=False, color=_BLUE, linewidth=1.6, gid="outcome", zorder=2
    )
    axes.set_ylim(bottom=0)
    axes.set_ylabel("% of group per 0.01 of risk")
    if legend:
        axes.legend(loc="upper right")


def _near_risks(view: _View, grid: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Return which grid points have a predicted risk within 0.005, by the distribution.

    Between clusters of predicted risks the smoothed curve is an extrapolation of the
    loess fit and can leave the range 0 to 1, so it is drawn only near observed risks.
    """
    if view.horizon_suppressed or not view.counted:
        # Without the counts the distribution is unknown: draw wherever there is an estimate.
        return np.ones(grid.size, dtype=np.bool_)
    if view.n == 0:
        return np.zeros(grid.size, dtype=np.bool_)
    edges, outcome_share, other_share = _distribution(view)
    if edges.size == 0:
        return np.ones(grid.size, dtype=np.bool_)
    occupied = (outcome_share + other_share) > 0
    if not occupied.any():
        return np.ones(grid.size, dtype=np.bool_)
    left, right = edges[:-1][occupied], edges[1:][occupied]
    near = (left[None, :] <= grid[:, None] + 0.005) & (right[None, :] >= grid[:, None] - 0.005)
    result: NDArray[np.bool_] = np.asarray(near.any(axis=1), dtype=np.bool_)
    return result


def _draw_risk_distribution(figure: Figure, view: _View, ax: Axes | None = None) -> None:
    embedded = ax is not None
    axes = ax if ax is not None else figure.add_subplot()
    _titles(figure, axes, "risk_distribution", view, embedded=embedded)
    if view.horizon_suppressed:
        _note(axes, _withheld_text(view, "The distribution of predicted risk"))
        axes.set_xlabel(_RISK_AXIS)
        return
    if view.n == 0:
        _note(axes, "There are no entries to draw.")
        return
    if _distribution(view)[0].size == 0:
        _note(
            axes,
            "The distribution of predicted risk cannot be drawn: threshold counts are not "
            "available.",
        )
        axes.set_xlabel(_RISK_AXIS)
        return
    _draw_distribution(axes, view)
    axes.set_xlim(0, _risk_limit(view))
    axes.set_xlabel(_RISK_AXIS)


def _isolated(drawn: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Return which drawn grid points have no drawn neighbour (a line cannot show them)."""
    left = np.concatenate([[False], drawn[:-1]])
    right = np.concatenate([drawn[1:], [False]])
    result: NDArray[np.bool_] = drawn & ~left & ~right
    return result


def _subplots(
    figure: Figure,
    nrows: int,
    ncols: int,
    *,
    sharex: bool = False,
    sharey: bool = False,
    height_ratios: Sequence[float] | None = None,
) -> list[Axes]:
    """Return created subplots as a flat list of `Axes` (compatible with matplotlib 3.8+ stubs)."""
    raw = figure.subplots(
        nrows,
        ncols,
        sharex=sharex,
        sharey=sharey,
        height_ratios=height_ratios,
    )
    if isinstance(raw, np.ndarray):
        return [cast("Axes", axis) for axis in raw.ravel()]
    return [cast("Axes", raw)]


def _draw_calibration(figure: Figure, view: _View, ax: tuple[Axes, Axes] | None = None) -> None:
    embedded = ax is not None
    top, bottom = (
        ax if ax is not None else _subplots(figure, 2, 1, sharex=True, height_ratios=[3, 1])
    )
    _titles(figure, top, "calibration", view, embedded=embedded)
    groups = view.calibration
    curve = view.curve
    top.plot([0, 1], [0, 1], color=_GREY, linestyle=":", linewidth=1.2, label="Ideal", gid="ideal")
    drawn = np.isfinite(curve["observed_risk"]) & _near_risks(view, curve["risk"])
    if 0 < int(drawn.sum()) < _MIN_CURVE_POINTS:
        top.text(
            0.98,
            0.02,
            textwrap.fill(
                "Smoothed curve not shown: the predicted risks take too few distinct "
                "values to smooth; the risk groups show the calibration.",
                46,
            ),
            transform=top.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
            color=_GREY,
            gid="curve_note",
        )
        drawn = np.zeros_like(drawn)
    band = drawn & np.isfinite(curve["lower"]) & np.isfinite(curve["upper"])
    alone = _isolated(drawn)
    if drawn.any():
        if (band & ~alone).any():
            top.fill_between(
                curve["risk"],
                np.where(band, curve["lower"], np.nan),
                np.where(band, curve["upper"], np.nan),
                where=band & ~alone,
                color=_ORANGE,
                alpha=0.2,
                linewidth=0,
                label=f"Smoothed, {view.interval_name}",
                gid="smoothed_interval",
            )
        # Breaks (NaN) where no predicted risk is near, so gaps are not bridged.
        top.plot(
            curve["risk"],
            np.where(drawn & ~alone, curve["observed_risk"], np.nan),
            color=_ORANGE,
            linestyle="--",
            label="Smoothed (loess)",
            gid="smoothed",
        )
        if alone.any():
            # A line through one point between gaps draws nothing; a marker shows it.
            middle = curve["observed_risk"][alone]
            low = np.where(band, curve["lower"], curve["observed_risk"])[alone]
            high = np.where(band, curve["upper"], curve["observed_risk"])[alone]
            top.vlines(
                curve["risk"][alone],
                low,
                high,
                color=_ORANGE,
                linewidth=1.0,
                gid="smoothed_point_intervals",
            )
            top.plot(
                curve["risk"][alone],
                middle,
                "D",
                color=_ORANGE,
                markersize=4,
                gid="smoothed_points",
            )
    shown = np.isfinite(groups["mean_risk"]) & np.isfinite(groups["observed_risk"])
    if shown.any():
        x = groups["mean_risk"][shown]
        y = groups["observed_risk"][shown]
        # Intervals are drawn as their own lines: they need not contain the estimate.
        top.vlines(
            x,
            groups["lower"][shown],
            groups["upper"][shown],
            color=_BLUE,
            linewidth=1.2,
            gid="risk_group_intervals",
        )
        top.plot(
            x,
            y,
            "o",
            color=_BLUE,
            markersize=5,
            label=f"Risk groups, {view.interval_name}",
            gid="risk_groups",
        )
    if not shown.any() and not drawn.any():
        if view.horizon_suppressed:
            _note(top, _withheld_text(view, "The risk groups and the smoothed curve"))
        else:
            _note(top, "No risk group or smoothed curve could be drawn.")
    # The axes hold everything drawn: risk groups, their intervals, the curve and band.
    limit = _risk_limit(
        view,
        np.where(shown, groups["mean_risk"], np.nan),
        np.where(shown, groups["observed_risk"], np.nan),
        np.where(shown, groups["upper"], np.nan),
        np.where(drawn, curve["risk"], np.nan),
        np.where(drawn, curve["observed_risk"], np.nan),
        np.where(band, curve["upper"], np.nan),
    )
    top.set_xlim(0, limit)
    top.set_ylim(0, limit)
    top.set_ylabel(
        "Observed risk (Kaplan-Meier)" if view.is_survival else "Observed risk (proportion)"
    )
    top.legend(loc="best")
    if view.horizon_suppressed:
        bottom.text(
            0.5,
            0.5,
            "Distribution not drawn: counts withheld.",
            transform=bottom.transAxes,
            ha="center",
            va="center",
            fontsize=8,
            color=_INK,
            gid="distribution_note",
        )
        bottom.set_yticks([])
    elif view.n:
        if _distribution(view)[0].size == 0:
            bottom.text(
                0.5,
                0.5,
                "Distribution not drawn: threshold counts are not available.",
                transform=bottom.transAxes,
                ha="center",
                va="center",
                fontsize=8,
                color=_INK,
                gid="distribution_note",
            )
            bottom.set_yticks([])
        else:
            _draw_distribution(bottom, view, legend=False)
            handles, labels = bottom.get_legend_handles_labels()
            bottom.legend(handles, labels, loc="upper right", fontsize=7.5)
    bottom.set_xlim(0, limit)
    bottom.set_xlabel(_RISK_AXIS)
    bottom.set_ylabel("% per 0.01", fontsize=8.5)


def _draw_decision_curve(figure: Figure, view: _View, ax: Axes | None = None) -> None:
    embedded = ax is not None
    axes = ax if ax is not None else figure.add_subplot()
    _titles(figure, axes, "decision_curve", view, embedded=embedded)
    t = view.thresholds["threshold"]
    benefit = view.thresholds["net_benefit"]
    limit = _risk_limit(view)
    if view.horizon_suppressed:
        _note(axes, _withheld_text(view, "The decision curve"))
        axes.set_xlabel("Threshold probability (risk at which to treat)")
        return
    if view.n == 0 or t.size == 0:
        _note(axes, "There are no entries to draw.")
        return
    base_risk = view.horizon_risk
    if not math.isfinite(base_risk):
        _note(
            axes,
            "The decision curve cannot be drawn: the observed risk at this horizon is not "
            "available.",
        )
        axes.set_xlabel("Threshold probability (risk at which to treat)")
        return
    treat_all = base_risk - (1 - base_risk) * t / (1 - t)
    axes.axhline(
        0.0, color=_INK, linestyle=":", linewidth=1.2, label="Treat none", gid="treat_none"
    )
    axes.plot(
        t, treat_all, color=_GREY, linestyle="-.", linewidth=1.4, label="Treat all", gid="treat_all"
    )
    drawn = np.isfinite(benefit)
    if drawn.any():
        axes.plot(t[drawn], benefit[drawn], color=_BLUE, linestyle="-", label="Model", gid="model")
    else:
        _note(axes, "No threshold rows are available to draw the model curve.")
    visible = (t <= limit) & drawn
    top = max(base_risk, float(np.max(benefit[visible])) if visible.any() else 0.0)
    top = top * 1.15 if top > 0 else 0.05
    axes.set_xlim(0, limit)
    axes.set_ylim(-0.25 * top, top)
    axes.set_xlabel("Threshold probability (risk at which to treat)")
    axes.set_ylabel("Net benefit (true positives per entry)")
    axes.legend(loc="upper right")


_SUBGROUP_METRICS = (
    ("auroc", "AUROC (discrimination)"),
    ("observed_expected_ratio", "Observed / expected (calibration)"),
)


def _subgroup_metrics(view: _View) -> tuple[tuple[str, str], ...]:
    if view.is_survival:
        title = (
            f"AUC at day {view.horizon} (discrimination)"
            if view.horizon is not None
            else "AUC at horizon (discrimination)"
        )
        return (
            ("auc_at_horizon", title),
            ("observed_expected_ratio", "Observed / expected (calibration)"),
        )
    return _SUBGROUP_METRICS


def _subgroup_name(subgroup: str | None) -> str:
    if subgroup is None:
        return "Everyone"
    variable, _, level = subgroup.partition("=")
    return _plain(f"{variable.replace('_', ' ').capitalize()}: {level}")


def _draw_subgroups(figure: Figure, view: _View, ax: tuple[Axes, Axes] | None = None) -> None:
    embedded = ax is not None
    names: list[str | None] = [None]
    for row in view.metrics:
        if row["subgroup"] is not None and row["subgroup"] not in names:
            names.append(row["subgroup"])
    if len(names) == 1:
        if ax is not None:
            left_ax, right_ax = ax
            _titles(figure, left_ax, "subgroups", view, embedded=True)
            _note(left_ax, "No subgroups were evaluated.")
            left_ax.set_axis_off()
            right_ax.set_axis_off()
        else:
            axes = figure.add_subplot()
            _titles(figure, axes, "subgroups", view)
            _note(axes, "No subgroups were evaluated.")
            axes.set_axis_off()
        return
    metrics = _subgroup_metrics(view)
    panels = list(ax) if ax is not None else _subplots(figure, 1, len(metrics), sharey=True)
    if not embedded:
        figure.suptitle(f"{_TITLES['subgroups']}\n{view.subtitle}", fontsize=10.5, color=_INK)
    y = -np.arange(len(names), dtype=np.float64)
    for axes, (metric, title) in zip(panels, metrics, strict=True):
        rows = [view.metric(metric, name) for name in names]
        value = np.array([_value(r, "value") for r in rows])
        lower = np.array([_value(r, "lower") for r in rows])
        upper = np.array([_value(r, "upper") for r in rows])
        reference = 1.0 if metric == "observed_expected_ratio" else value[0]
        if math.isfinite(reference):
            axes.axvline(reference, color=_GREY, linestyle=":", linewidth=1.2, gid="reference")
        axes.hlines(y, lower, upper, color=_BLUE, linewidth=1.2, gid=f"{metric}_intervals")
        axes.plot(value, y, "s", color=_BLUE, markersize=5, gid=metric)
        finite = np.concatenate([value, lower, upper])
        finite = finite[np.isfinite(finite)]
        low, high = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        pad = max(0.05, 0.1 * (high - low))
        axes.set_xlim(low - pad, high + pad)
        middle = (low + high) / 2
        for position, row, v in zip(y, rows, value, strict=True):
            if not math.isfinite(v):
                reason = None if row is None else row.get("reason")
                note_text = "suppressed" if reason == "suppressed" else "not estimated"
                axes.text(
                    middle,
                    position,
                    note_text,
                    ha="center",
                    va="center",
                    color=_GREY,
                    fontsize=8,
                )
        axes.set_title(title, color=_INK)
        name = title.split(" (")[0]
        intervals = bool((np.isfinite(lower) & np.isfinite(upper)).any())
        axes.set_xlabel(f"{name}, {view.interval_name}" if intervals else name)
    panels[0].set_yticks(y, [_subgroup_name(n) for n in names])
    panels[0].set_ylim(y[-1] - 0.7, 0.7)


def _value(row: dict[str, Any] | None, key: str) -> float:
    if row is None or row[key] is None:
        return math.nan
    return float(row[key])


@dataclass(frozen=True, slots=True)
class ForestRow:
    """One row of a forest plot: a result's estimate of one metric with its interval.

    Attributes:
        label: The row's name, such as ``"lasso, site_a"``.
        value: The estimate, or ``None`` when there is none.
        lower: The lower end of the interval, or ``None``.
        upper: The upper end of the interval, or ``None``.
        hollow: Draw the estimate as an open marker, for a result that is set apart
            (a validation on the development database, which is not external).
        reason: Why there is no estimate, written in place of the marker.
    """

    label: str
    value: float | None
    lower: float | None = None
    upper: float | None = None
    hollow: bool = False
    reason: str | None = None


def plot_forest(
    rows: Sequence[ForestRow],
    *,
    title: str,
    axis: str,
    reference: float | None = None,
    note: str | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Return a forest plot of one metric: an estimate and interval per row, top to bottom.

    Args:
        rows: The rows, in the order to draw them.
        title: The figure's title.
        axis: The label of the value axis.
        reference: A value to mark with a dotted line, such as 1 for an observed to
            expected ratio; ``None`` for none.
        note: A line under the axis, such as what an open marker means.
        ax: Optional Matplotlib ``Axes`` to draw into instead of creating a new figure.
        figsize: Optional ``(width, height)`` in inches for a new figure.

    Returns:
        A ``matplotlib.figure.Figure`` (``ax.figure`` when ``ax`` is supplied, otherwise a
        new figure on the Agg canvas).

    Raises:
        MissingDependencyError: If Matplotlib is not installed.
        SpecError: If ``ax`` and ``figsize`` are both passed, or either is invalid.
    """
    checked_size = _check_figsize(figsize)
    if ax is not None and checked_size is not None:
        raise SpecError(
            message(
                "Cannot pass both ax and figsize to plot_forest().",
                "An existing Axes already belongs to a figure with its own size.",
                "Pass either ax or figsize, not both.",
                checked_size,
            )
        )
    figure_class, canvas_class, rc_context = _matplotlib()
    height = 1.3 + 0.32 * max(len(rows), 1) + (0.3 if note else 0.0)
    with rc_context(_STYLE):
        if ax is not None:
            axes = _resolve_single_axes(ax, what="plot_forest()")
            figure: Figure = cast("Figure", axes.figure)
            axes.set_title(_plain(title), fontweight="bold", fontsize=11, color=_INK)
        else:
            size = checked_size if checked_size is not None else (7.4, height)
            figure = figure_class(figsize=size, layout="constrained")
            canvas_class(figure)
            axes = figure.add_subplot()
            figure.suptitle(_plain(title), fontweight="bold", fontsize=11, color=_INK)
        y = -np.arange(len(rows), dtype=np.float64)
        value = np.array([math.nan if r.value is None else float(r.value) for r in rows])
        lower = np.array([math.nan if r.lower is None else float(r.lower) for r in rows])
        upper = np.array([math.nan if r.upper is None else float(r.upper) for r in rows])
        finite = np.concatenate([value, lower, upper])
        finite = finite[np.isfinite(finite)]
        if reference is not None:
            finite = np.append(finite, reference)
        low, high = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        pad = max(0.02, 0.08 * (high - low))
        if reference is not None:
            axes.axvline(reference, color=_GREY, linestyle=":", linewidth=1.2, gid="reference")
        both = np.isfinite(lower) & np.isfinite(upper)
        axes.hlines(y[both], lower[both], upper[both], color=_BLUE, linewidth=1.4, gid="intervals")
        solid = np.isfinite(value) & ~np.array([r.hollow for r in rows], dtype=np.bool_)
        hollow = np.isfinite(value) & np.array([r.hollow for r in rows], dtype=np.bool_)
        axes.plot(value[solid], y[solid], "s", color=_BLUE, markersize=6, gid="estimates")
        if hollow.any():
            axes.plot(
                value[hollow],
                y[hollow],
                "s",
                markerfacecolor="white",
                markeredgecolor=_BLUE,
                markersize=6,
                gid="estimates_apart",
            )
        middle = (low + high) / 2
        for position, row, v in zip(y, rows, value, strict=True):
            if not math.isfinite(v):
                text = "not estimated" if not row.reason else f"not estimated: {row.reason}"
                axes.text(
                    middle,
                    position,
                    _plain(textwrap.shorten(text, 60, placeholder="...")),
                    ha="center",
                    va="center",
                    color=_GREY,
                    fontsize=8,
                )
        axes.set_xlim(low - pad, high + pad)
        axes.set_yticks(y, [_plain(textwrap.shorten(r.label, 48, placeholder="...")) for r in rows])
        axes.set_ylim((y[-1] if len(rows) else 0.0) - 0.7, 0.7)
        axes.set_xlabel(_plain(axis if note is None else f"{axis}\n{note}"))
    return figure


_DRAW: dict[str, Callable[[Figure, _View, Any], None]] = {
    "roc": _draw_roc,
    "precision_recall": _draw_precision_recall,
    "calibration": _draw_calibration,
    "decision_curve": _draw_decision_curve,
    "risk_distribution": _draw_risk_distribution,
    "subgroups": _draw_subgroups,
}

_SIZES: dict[str, Callable[[_View], tuple[float, float]]] = {
    "roc": lambda view: (5.0, 5.4),
    "precision_recall": lambda view: (5.0, 5.4),
    "calibration": lambda view: (5.4, 6.6),
    "decision_curve": lambda view: (6.4, 4.6),
    "risk_distribution": lambda view: (6.4, 4.2),
    "subgroups": lambda view: (
        8.0,
        1.8 + 0.3 * (1 + len({r["subgroup"] for r in view.metrics if r["subgroup"]})),
    ),
}
