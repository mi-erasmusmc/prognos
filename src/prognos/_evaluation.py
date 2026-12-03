"""Evaluating predictions: one battery of metrics for every kind of evaluation."""

from __future__ import annotations

import contextlib
import ctypes
import html
import logging
import math
import os
import threading
import time
import warnings
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, get_args

import numpy as np

from prognos._engine.native import native_module
from prognos._errors import DataError, SpecError, expect, expect_count, expect_path, message
from prognos._metrics import (
    BINARY_METRICS,
    CURVE_GRID,
    SMOOTHED_METRICS,
    BinaryKernel,
    SmoothedCalibration,
    SurvivalKernel,
    bootstrap_counts,
    calibration_by_risk_group,
    censoring_curves,
    percentile_interval,
    survival_calibration_by_risk_group,
    survival_threshold_table,
    threshold_table,
)
from prognos._model import Label, Predictions
from prognos._progress import progress_scope, safe_log_count
from prognos._seeds import derive_seed
from prognos.extend import Metric, OutcomeType

if TYPE_CHECKING:
    import pyarrow as pa
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

__all__ = [
    "CiMethod",
    "Evaluation",
    "EvaluationDetail",
    "MetricName",
    "MetricValue",
    "PlotKind",
    "Subgroup",
    "evaluate",
    "validate_extra_metrics",
]

logger = logging.getLogger("prognos")

CiMethod = Literal["bootstrap", "analytical", "none"]
"""How confidence intervals are computed by `evaluate`."""

EvaluationDetail = Literal["full", "metrics_only"]
"""How much aggregate detail `evaluate` computes."""

MetricName = Literal[
    "auroc",
    "auprc",
    "brier",
    "brier_scaled",
    "observed_minus_expected",
    "calibration_in_the_large",
    "calibration_slope",
    "observed_expected_ratio",
    "log_loss",
    "ici",
    "e50",
    "e90",
    "c_index",
    "c_index_uno",
    "auc_at_horizon",
    "integrated_brier",
]
"""The metrics prognos computes itself.

Binary outcomes get ``auroc`` to ``e90``. Survival outcomes get ``c_index``,
``c_index_uno``, ``integrated_brier`` and, at each horizon, ``auc_at_horizon``,
``brier``, ``brier_scaled``, the calibration metrics, ``ici``, ``e50`` and ``e90``.
Survival metrics account for censoring with inverse probability of censoring weights
estimated by Kaplan-Meier on the data being evaluated.

- ``auroc``: area under the ROC curve; the probability that a random entry with the
  outcome has a higher risk than a random entry without.
- ``auprc``: area under the precision-recall curve (average precision).
- ``brier``: mean squared difference between risk and outcome. Lower is better.
- ``brier_scaled``: ``1 - brier / brier_of_the_mean_risk``; 0 for a model that gives
  everyone the observed risk, 1 for a perfect model.
- ``calibration_in_the_large``: calibration intercept from a logistic regression of the
  outcome on the logit of the risk with the slope fixed at 1 (Van Calster et al. 2019;
  Steyerberg 2019); 0 when calibrated, positive when predicted risks are too low.
- ``calibration_slope``: the slope of a logistic regression of the outcome on the logit
  of the risk; 1 when calibrated, below 1 when risks are too extreme.
- ``observed_expected_ratio``: number of observed outcomes divided by the sum of risks
  (1 when calibrated).
- ``observed_minus_expected``: mean observed risk minus mean predicted risk on the
  probability scale (0 when calibrated).
- ``log_loss``: mean binary cross-entropy (negative log-likelihood), clipped at ``1e-15``.
  Lower is better.
- ``ici``: integrated calibration index, the mean absolute difference between the risk
  and a smoothed observed risk.
- ``e50``, ``e90``: the median and the 90th percentile of that difference.
- ``c_index``: Harrell's concordance index, truncated at the last horizon.
- ``c_index_uno``: Uno's concordance index, weighted for censoring and truncated at
  the last horizon.
- ``auc_at_horizon``: time-dependent area under the ROC curve at a horizon
  (cumulative cases against those still without the outcome).
- ``integrated_brier``: the Brier score integrated over the fixed grid of 20 days at
  risk carried by survival predictions, divided by the length of the grid.

Both concordance metrics rank people on the risk at the last horizon. A metric that is
undefined for the data (for example ``auroc`` when every risk is the same) is returned
with ``value=None`` and a ``reason``.

For survival outcomes, at a horizon ``h`` (the end of the ``h``-th day at risk) an
entry is a case if it had the outcome on day ``h`` or before, a control if it was
followed to day ``h`` without it, and of unknown status if it was censored before.
Cases weigh ``1 / G(day-)`` and controls ``1 / G(h-)``, where ``G(t-)`` is the reverse
Kaplan-Meier probability of not being censored before day ``t``; entries of unknown
status weigh 0, and their share is carried by those with longer follow-up (the weights
add up to the number of entries). The observed risk is the Kaplan-Meier risk ``F``.
So ``brier`` is the weighted mean squared difference, ``brier_scaled`` is against
``F (1 - F)``, ``observed_minus_expected`` is ``F`` minus the mean risk,
``observed_expected_ratio`` is ``n F`` over the sum of risks, ``calibration_in_the_large``
(slope fixed at 1) and ``calibration_slope`` are from a weighted binomial regression on
the complementary log-log of the risk with the complementary log-log link (the scale
``recalibrate`` adjusts), and ``ici``, ``e50`` and ``e90`` come from a weighted loess
curve. Without censoring before ``h`` every weight is 1 and these are the binary metrics
of the outcome by ``h``, except ``calibration_in_the_large`` and ``calibration_slope``,
which keep the complementary log-log scale.
Concordance pairs an entry with the outcome on or before the last horizon with every
entry followed longer, or censored on the same day; two outcomes on one day are not a
pair.
"""

PlotKind = Literal[
    "roc", "precision_recall", "calibration", "decision_curve", "risk_distribution", "subgroups"
]
"""The standard plots. ``"calibration"`` draws the smoothed curve with the risk groups."""

Subgroup = Literal["sex", "age_group", "race", "ethnicity", "index_year"]
"""A variable to report subgroup performance by.

``"age_group"`` uses ten-year bands; ``"index_year"`` groups entries by calendar year of
``index_date``.
"""

_SUMMARY = (
    "auroc",
    "auprc",
    "brier",
    "brier_scaled",
    "log_loss",
    "calibration_in_the_large",
    "calibration_slope",
    "observed_expected_ratio",
    "observed_minus_expected",
    "ici",
)
_SURVIVAL_SUMMARY_SCALARS = ("c_index", "c_index_uno", "integrated_brier")
_SURVIVAL_SUMMARY = (
    "auc_at_horizon",
    "brier",
    "brier_scaled",
    "calibration_in_the_large",
    "calibration_slope",
    "observed_expected_ratio",
    "observed_minus_expected",
    "ici",
)


@dataclass(frozen=True, slots=True, kw_only=True)
class MetricValue:
    """One metric with its confidence interval.

    Attributes:
        metric: The metric's name.
        value: The estimate. ``None`` if it cannot be estimated; ``reason`` says why.
        lower: Lower confidence limit, or ``None``.
        upper: Upper confidence limit, or ``None``.
        horizon: For survival metrics at a horizon, the horizon in days at risk.
        subgroup: The subgroup the metric is for, or ``None`` for everyone.
        reason: Why the value is missing, if it is.
    """

    metric: str
    value: float | None
    lower: float | None
    upper: float | None
    horizon: int | None = None
    subgroup: str | None = None
    reason: str | None = None

    def __str__(self) -> str:
        """Return a concise human-readable metric summary."""
        parts = [self.metric]
        if self.horizon is not None:
            parts.append(f"@ day {self.horizon}")
        if self.subgroup is not None:
            parts.append(f"[{self.subgroup}]")
        prefix = " ".join(parts)
        if self.value is None:
            detail = f" ({self.reason})" if self.reason else ""
            return f"{prefix}: missing{detail}"
        if self.lower is not None and self.upper is not None:
            return f"{prefix}: {self.value:.3f} ({self.lower:.3f} to {self.upper:.3f})"
        return f"{prefix}: {self.value:.3f}"


class Evaluation:
    """The performance of a set of predictions.

    Holds aggregates only. Tables that could show small counts are suppressed when the
    evaluation is exported or reported, not before, so local inspection sees everything.
    Printing an evaluation is the exception: its text and HTML summaries are often pasted
    elsewhere, so they show no count from 1 to 4, and no metric when the outcomes are
    hidden (see `__str__`); its repr shows no counts.

    Besides the metrics and tables, an evaluation records what produced its intervals
    (`confidence_level`, `bootstrap_samples`) and the size of every subgroup
    it was evaluated in (`subgroups`), so that an exported or loaded evaluation,
    without its predictions, can still show its subgroups.

    Example:
        >>> import prognos as pg
        >>> evaluation = pg.evaluate(predictions)  # doctest: +SKIP
        >>> print(evaluation)  # doctest: +SKIP
    """

    __slots__ = (
        "_bootstrap_samples",
        "_calibration",
        "_calibration_curve",
        "_ci_method",
        "_confidence_level",
        "_detail",
        "_exported_minimum",
        "_horizon_counts",
        "_index",
        "_label",
        "_metrics_cache",
        "_n",
        "_n_outcomes",
        "_outcome_type",
        "_subgroup_horizon_counts",
        "_subgroups",
        "_thresholds",
        "_values",
    )

    _calibration: pa.Table
    _calibration_curve: pa.Table
    _ci_method: CiMethod | None
    _confidence_level: float
    _detail: EvaluationDetail
    _exported_minimum: int | None
    _horizon_counts: Mapping[int, tuple[int, int, int]] | None
    _index: dict[tuple[str, int | None, str | None], MetricValue]
    _label: Label
    _metrics_cache: pa.Table | None
    _n: int | None
    _n_outcomes: int | None
    _outcome_type: OutcomeType
    _subgroup_horizon_counts: Mapping[tuple[str, int], tuple[int, int, int]] | None
    _subgroups: pa.Table
    _bootstrap_samples: int | None
    _thresholds: pa.Table
    _values: tuple[MetricValue, ...]

    @classmethod
    def _create(
        cls,
        *,
        outcome_type: OutcomeType,
        label: Label,
        n: int | None,
        n_outcomes: int | None,
        values: Sequence[MetricValue],
        calibration: pa.Table,
        calibration_curve: pa.Table,
        thresholds: pa.Table,
        confidence_level: float,
        subgroups: pa.Table | None = None,
        bootstrap_samples: int | None = None,
        ci_method: CiMethod | None = None,
        detail: EvaluationDetail = "full",
        exported_minimum: int | None = None,
        horizon_counts: Mapping[int, tuple[int, int, int]] | None = None,
        subgroup_horizon_counts: Mapping[tuple[str, int], tuple[int, int, int]] | None = None,
    ) -> Evaluation:
        """Build an evaluation from computed aggregates. Used by `evaluate`.

        ``subgroups`` defaults to an empty table: no subgroup sizes are known, and an
        export or report then shows no subgroup result. ``bootstrap_samples`` defaults
        to ``None``: not recorded.

        ``n`` and ``n_outcomes`` are ``None`` only on an evaluation read back from an
        export that suppressed them (``prognos._results.read_study_export``); its
        tables then hold missing values where the export blanked them.
        ``exported_minimum`` is set only on such an evaluation: the minimum cell count
        the export was written with. Its tables cannot be suppressed at a larger
        minimum, because the counts that would need are not in the export.
        """
        self = object.__new__(cls)
        self._outcome_type = outcome_type
        self._label = label
        self._n = n
        self._n_outcomes = n_outcomes
        self._values = tuple(values)
        self._index = {(v.metric, v.horizon, v.subgroup): v for v in self._values}
        self._calibration = calibration
        self._thresholds = thresholds
        self._calibration_curve = calibration_curve
        self._confidence_level = confidence_level
        self._subgroups = _subgroup_table([]) if subgroups is None else subgroups
        self._horizon_counts = None if horizon_counts is None else dict(horizon_counts)
        self._subgroup_horizon_counts = (
            None if subgroup_horizon_counts is None else dict(subgroup_horizon_counts)
        )
        self._bootstrap_samples = bootstrap_samples
        if ci_method is not None:
            self._ci_method = ci_method
        elif bootstrap_samples is not None:
            self._ci_method = "bootstrap" if bootstrap_samples > 0 else "none"
        else:
            self._ci_method = None
        self._detail = detail
        self._exported_minimum = exported_minimum
        self._metrics_cache = None
        return self

    @property
    def outcome_type(self) -> OutcomeType:
        """Whether a binary or a time-to-event outcome was evaluated."""
        return self._outcome_type

    @property
    def label(self) -> Label:
        """Which rows were evaluated."""
        return self._label

    @property
    def n(self) -> int | None:
        """The number of cohort entries evaluated, or ``None`` if suppressed in an export."""
        return self._n

    @property
    def n_outcomes(self) -> int | None:
        """The number of entries with the outcome, or ``None`` if suppressed in an export."""
        return self._n_outcomes

    def _counts(self) -> tuple[int | None, int | None]:
        """Return the number of entries and of outcomes, ``None`` where suppressed."""
        return self._n, self._n_outcomes

    @property
    def confidence_level(self) -> float:
        """The coverage of the confidence intervals, such as 0.95."""
        return self._confidence_level

    @property
    def bootstrap_samples(self) -> int | None:
        """The number of bootstrap samples behind the intervals; ``0`` if there are none.

        ``None`` if it was not recorded, for an evaluation built by hand.
        """
        return self._bootstrap_samples

    @property
    def ci_method(self) -> CiMethod | None:
        """Confidence-interval method: ``"bootstrap"``, ``"analytical"``, or ``"none"``."""
        return self._ci_method

    @property
    def detail(self) -> EvaluationDetail:
        """Evaluation detail: ``"full"`` or ``"metrics_only"``."""
        return self._detail

    def metric(
        self, name: MetricName | str, *, horizon: int | None = None, subgroup: str | None = None
    ) -> MetricValue:
        """Return one metric.

        Args:
            name: The metric.
            horizon: For survival metrics at a horizon. Defaults to the last horizon.
            subgroup: A subgroup as ``"<subgroup>=<value>"``, for example
                ``"sex=female"`` or ``"age_group=60-69"``. Defaults to everyone.

        Returns:
            The metric, possibly with a missing value and a reason.

        Raises:
            SpecError: If the metric was not computed for this evaluation, or not for
                ``subgroup`` or ``horizon``. The message lists what was computed.
        """
        if self._outcome_type == "binary" and horizon is not None:
            raise SpecError(
                message(
                    "A binary evaluation has no per-horizon metrics.",
                    "A binary evaluation covers the whole time-at-risk, not separate days at risk.",
                    "Leave horizon out, or evaluate a survival model.",
                    horizon,
                )
            )
        if not isinstance(name, str):
            names = sorted({v.metric for v in self._values})
            raise SpecError(
                message(
                    f"The metric name must be a string, got {type(name).__name__}.",
                    f"The metrics computed are {', '.join(names)}.",
                    "Pass one of those metric names as a string.",
                    name,
                )
            )
        if subgroup is not None and not isinstance(subgroup, str):
            raise SpecError(
                message(
                    f"The subgroup name must be a string or None, got {type(subgroup).__name__}.",
                    "Subgroups are addressed as '<variable>=<value>', such as 'sex=female'.",
                    "Pass a subgroup string or None for the whole population.",
                    subgroup,
                )
            )
        if horizon is not None and (isinstance(horizon, bool) or not isinstance(horizon, int)):
            raise SpecError(
                message(
                    f"The horizon must be a whole number of days, got {type(horizon).__name__}.",
                    "Survival horizons are positive whole numbers of days at risk.",
                    "Pass an integer horizon such as 365, or leave horizon out.",
                    horizon,
                )
            )
        found = self._index.get((name, horizon, subgroup))
        if found is None and horizon is None and self._outcome_type == "survival":
            last = self._last_horizon()
            if last is not None:
                found = self._index.get((name, last, subgroup))
        if found is not None:
            return found
        names = sorted({v.metric for v in self._values})
        if name not in names:
            raise SpecError(
                message(
                    f"The metric {name!r} was not computed for this {self._outcome_type} "
                    "evaluation.",
                    f"The metrics computed are {', '.join(names)}.",
                    "Pass one of those names, or compute your own metric with "
                    "evaluate(..., extra_metrics=[...]).",
                    name,
                )
            )
        groups = sorted({v.subgroup for v in self._values if v.subgroup is not None})
        horizons = sorted({v.horizon for v in self._values if v.horizon is not None})
        raise SpecError(
            message(
                f"The metric {name!r} was not computed for subgroup {subgroup!r} and "
                f"horizon {horizon!r}.",
                f"The subgroups evaluated are {groups}, and the horizons {horizons}.",
                "Pass one of those, or None for everyone.",
                (subgroup, horizon),
            )
        )

    @property
    def metrics(self) -> pa.Table:
        """Every metric, one row each.

        Columns: ``metric``, ``value``, ``lower``, ``upper``, ``horizon``, ``subgroup`` and
        ``reason``. The rows for everyone come first and have no ``subgroup``; the rows
        after them are for one subgroup each, such as ``"sex=female"``.
        """
        if self._metrics_cache is not None:
            return self._metrics_cache
        import pyarrow as pa

        rows = sorted(self._values, key=lambda v: v.subgroup is not None)
        table = pa.table(
            {
                "metric": pa.array([v.metric for v in rows], pa.string()),
                "value": pa.array([v.value for v in rows], pa.float64()),
                "lower": pa.array([v.lower for v in rows], pa.float64()),
                "upper": pa.array([v.upper for v in rows], pa.float64()),
                "horizon": pa.array([v.horizon for v in rows], pa.int64()),
                "subgroup": pa.array([v.subgroup for v in rows], pa.string()),
                "reason": pa.array([v.reason for v in rows], pa.string()),
            }
        )
        self._metrics_cache = table
        return table

    @property
    def calibration(self) -> pa.Table:
        """Observed against predicted risk in groups of predicted risk.

        The groups are cut at the deciles of the predicted risk, and entries with the
        same risk always share a group, so ties can merge groups: there are at most ten,
        and fewer when many entries share a risk. ``risk_group`` numbers the groups that
        remain from 1 (lowest risks) without gaps; ``min_risk`` and ``max_risk`` give the
        range of risks in each.

        Columns: ``horizon`` (null for binary models), ``risk_group``, ``min_risk``,
        ``max_risk``, ``n``, ``n_outcomes``,
        ``n_censored`` (survival only; people censored before the horizon),
        ``mean_risk``, ``observed_risk`` (Kaplan-Meier for survival), ``lower`` and
        ``upper``. Survival evaluations have one set of rows per horizon, and ``n`` is
        the number at risk at the start of the time-at-risk. For survival,
        ``n_outcomes`` counts the outcomes by the horizon, and ``lower`` and ``upper``
        are a Wilson interval at the Kaplan-Meier risk's effective sample size
        (``F (1 - F)`` over its Greenwood variance), which is the binary interval when
        nobody is censored before the horizon. A group in which nobody is followed to
        the horizon has no observed risk.
        """
        return self._calibration

    @property
    def calibration_curve(self) -> pa.Table:
        """A smoothed calibration curve on a fixed grid of predicted risks.

        Columns: ``horizon`` (null for binary models), ``risk`` (the grid point),
        ``observed_risk``, ``lower``, ``upper`` and ``n``, the curve's support: the
        number of entries whose risk lies within half a grid step of the point (for
        survival, of the entries whose status at the horizon is known: with the
        outcome by then, or followed to it). The curve is given where ``n`` is at
        least 1. The grid is the same for every
        evaluation, so curves from different databases line up. An export or report
        shows the curve only where ``n`` is at least its minimum cell count, and never
        shows ``n``.
        """
        return self._calibration_curve

    @property
    def subgroups(self) -> pa.Table:
        """The size of each subgroup the metrics were computed for, one row each.

        Columns: ``subgroup`` (named as in `metrics`, such as ``"sex=female"``),
        ``n`` (entries in the subgroup) and ``n_outcomes`` (of them, with the outcome).
        Empty when no subgroups were evaluated. These are counts: an export or report
        suppresses them like the other counts.
        """
        return self._subgroups

    @property
    def thresholds(self) -> pa.Table:
        """Sensitivity, specificity, predictive values and net benefit by risk threshold.

        Columns: ``horizon`` (null for binary models), ``threshold``,
        ``true_positives``, ``false_positives``, ``true_negatives``,
        ``false_negatives``, ``sensitivity``, ``specificity``,
        ``positive_predictive_value``, ``negative_predictive_value`` and
        ``net_benefit``. The thresholds are a fixed grid, the same for every evaluation,
        so tables from different databases line up.

        For survival evaluations there is one grid per horizon, and an entry is flagged
        when its risk by the horizon is at least the threshold. Its outcome status at
        the horizon is weighted for censoring as in the metrics, so the four counts are
        estimated numbers of entries: true and false positives rounded to whole
        entries, false negatives and true negatives the rounded totals of cases and
        controls minus them. Each row adds up to the number of entries (to rounding),
        the cases to that number times the Kaplan-Meier risk. The ratios and net
        benefit use the unrounded estimates, and the sensitivity and specificity trace
        the ROC curve whose area is ``auc_at_horizon``. Without censoring before the
        horizon the table is the binary table of the outcome by the horizon.
        """
        return self._thresholds

    def plot(
        self,
        kind: PlotKind = "calibration",
        *,
        horizon: int | None = None,
        ax: Axes | Sequence[Axes] | None = None,
        figsize: tuple[float, float] | None = None,
    ) -> Figure:
        """Draw one of the standard plots. Needs the ``prognos[plots]`` extra.

        The figure is drawn from the evaluation's aggregate tables only, so it can be
        redrawn from an export. It is not shown and not added to pyplot's figures.

        Args:
            kind: ``"calibration"`` (risk groups, the smoothed curve when there are
                enough distinct risks, and the distribution of risks underneath),
                ``"roc"``, ``"precision_recall"`` (binary evaluations only),
                ``"decision_curve"``, ``"risk_distribution"`` or ``"subgroups"``.
            horizon: For survival evaluations, the horizon to draw. Defaults to the last.
            ax: Optional Matplotlib ``Axes`` (or pair of ``Axes`` for ``"calibration"``
                and ``"subgroups"``) to draw into instead of creating a new figure.
            figsize: Optional ``(width, height)`` in inches for a new figure.

        Returns:
            A Matplotlib figure; save it with ``figure.savefig(...)``.

        Raises:
            MissingDependencyError: If Matplotlib is not installed.
            DataError: If the evaluation was computed with ``detail="metrics_only"`` and
                ``kind != "subgroups"``.
            SpecError: If ``kind`` is not one of the plots, ``"precision_recall"`` is
                asked on a survival evaluation, ``horizon`` was not evaluated, or
                ``ax``/``figsize`` is invalid.

        Example:
            >>> figure = result.evaluation["test"].plot("calibration")  # doctest: +SKIP
            >>> figure.savefig("calibration.png", dpi=300)  # doctest: +SKIP
        """
        from prognos._plots import plot_evaluation

        if self._detail == "metrics_only" and kind != "subgroups":
            raise DataError(
                message(
                    f"Cannot draw {kind!r} plot for an evaluation computed with "
                    "detail='metrics_only'.",
                    "detail='metrics_only' skips risk-group calibration, smoothed calibration "
                    "curves, and threshold tables to accelerate large-scale studies.",
                    "Re-evaluate with pg.evaluate(predictions, detail='full') before plotting.",
                    kind,
                )
            )
        return plot_evaluation(self, kind, horizon=horizon, ax=ax, figsize=figsize)

    def export(self, path: str | os.PathLike[str], *, min_cell_count: int = 5) -> Path:
        """Write the evaluation as CSV files that are safe to share.

        Any count below ``min_cell_count``, and every value that would give such a count
        back, is replaced by a missing value. An evaluation labelled ``"recalibrated"``
        (``Recalibration.evaluation``) is written without its threshold table and its
        calibration groups, at any minimum: beside the validation's tables they count
        the people between two known risks. Its metrics and smoothed curve are written.
        To share a recalibration, use ``Recalibration.export``.

        Args:
            path: The directory to write, or a zip file when the path ends in ``.zip``.
            min_cell_count: The smallest count that may be written.

        Returns:
            The path written.

        Raises:
            SpecError: If ``min_cell_count`` is negative.

        Example:
            >>> result.evaluation["test"].export("test_evaluation")  # doctest: +SKIP
        """
        from prognos._export import export_evaluation

        target = expect_path(path, function="Evaluation.export", argument="path")
        export_evaluation(self, target, min_cell_count=min_cell_count)
        return target

    def report(
        self,
        path: str | os.PathLike[str],
        *,
        title: str | None = None,
        min_cell_count: int | None = None,
    ) -> Path:
        """Write a self-contained HTML report for this evaluation.

        Useful for standalone or externally imported predictions (such as MEDS models)
        where no `DevelopmentResult` or `ValidationResult` exists. Counts below
        ``min_cell_count`` are suppressed before rendering.

        Args:
            path: The file to write. Missing parent folders are created automatically.
            title: Optional heading for the report. Defaults to a label-based title.
            min_cell_count: Counts below this are suppressed in the report. Defaults to
                the evaluation's exported minimum, or ``5`` for a local evaluation.

        Returns:
            The report file path written.

        Raises:
            SpecError: If ``min_cell_count`` is negative or not a whole number, or
                ``title`` is not a string or ``None``.
            DataError: If the parent directory cannot be created.

        Example:
            >>> ev = pg.evaluate(predictions)  # doctest: +SKIP
            >>> ev.report("meds_tab_report.html", title="MEDS-Tab held-out")  # doctest: +SKIP
        """
        from prognos._report import write_evaluation_report

        target = expect_path(path, function="Evaluation.report", argument="path")
        effective = (
            (self._exported_minimum if self._exported_minimum is not None else 5)
            if min_cell_count is None
            else min_cell_count
        )
        write_evaluation_report(self, target, title=title, min_cell_count=effective)
        return target

    def to_html(
        self,
        *,
        title: str | None = None,
        min_cell_count: int | None = None,
    ) -> str:
        """Return the self-contained HTML report for this evaluation as a string.

        Args:
            title: Optional heading for the report. Defaults to a label-based title.
            min_cell_count: Counts below this are suppressed in the report. Defaults to
                the evaluation's exported minimum, or ``5`` for a local evaluation.

        Returns:
            The complete HTML document.

        Raises:
            SpecError: If ``min_cell_count`` is negative or not a whole number, or
                ``title`` is not a string or ``None``.
        """
        from prognos._report import render_evaluation_report

        effective = (
            (self._exported_minimum if self._exported_minimum is not None else 5)
            if min_cell_count is None
            else min_cell_count
        )
        return render_evaluation_report(self, title=title, min_cell_count=effective)

    def _last_horizon(self) -> int | None:
        horizons = [v.horizon for v in self._values if v.horizon is not None]
        return max(horizons) if horizons else None

    def _summary_keys(self) -> list[tuple[str, int | None, str]]:
        """Return (metric, horizon, label) of the metrics a printed summary shows."""
        builtin_names = set(get_args(MetricName))
        if self._outcome_type == "binary":
            keys: list[tuple[str, int | None, str]] = [(name, None, name) for name in _SUMMARY]
            seen = {name for name, _, _ in keys}
            for v in self._values:
                if v.subgroup is None and v.metric not in builtin_names and v.metric not in seen:
                    seen.add(v.metric)
                    keys.append((v.metric, None, v.metric))
            return keys
        keys = [(name, None, name) for name in _SURVIVAL_SUMMARY_SCALARS]
        last = self._last_horizon()
        if last is not None:
            keys += [(name, last, f"{name} ({last} days)") for name in _SURVIVAL_SUMMARY]
        seen_pairs = {(name, h) for name, h, _ in keys}
        for v in self._values:
            if v.subgroup is not None or v.metric in builtin_names:
                continue
            if v.horizon is None and (v.metric, None) not in seen_pairs:
                seen_pairs.add((v.metric, None))
                keys.append((v.metric, None, v.metric))
            elif last is not None and v.horizon == last and (v.metric, last) not in seen_pairs:
                seen_pairs.add((v.metric, last))
                keys.append((v.metric, last, f"{v.metric} ({last} days)"))
        return keys

    def _summary_rows(self, *, suppressed: bool = False) -> list[tuple[str, str, str]]:
        rows = []
        for metric, horizon, name in self._summary_keys():
            value = self._index.get((metric, horizon, None))
            if value is None:
                continue
            if suppressed:
                rows.append((name, "suppressed", ""))
                continue
            if value.value is None:
                rows.append((name, "missing", value.reason or ""))
                continue
            interval = ""
            if value.lower is not None and value.upper is not None:
                interval = f"{value.lower:.3f} to {value.upper:.3f}"
            rows.append((name, f"{value.value:.3f}", interval))
        return rows

    def _withheld(self) -> tuple[bool, bool]:
        """Return whether a printed summary hides the number of entries, and the outcomes.

        A printed summary is often pasted elsewhere, so no count from 1 to 4 is shown,
        neither directly nor as the difference of the two counts shown, nor through the
        metrics, which give the outcome rate back (calibration-in-the-large with the
        observed / expected ratio, or the Brier score with the scaled Brier score).
        """
        n, outcomes = self._n, self._n_outcomes
        if n is None or outcomes is None:
            # Collected from an export that suppressed them.
            return n is None or 0 < n < 5, True
        small_n = 0 < n < 5
        hide_outcomes = small_n or 0 < outcomes < 5 or 0 < n - outcomes < 5
        if (
            not hide_outcomes
            and self._outcome_type == "survival"
            and self._exported_minimum is None
        ):
            from prognos._export import _allowed_four_atoms

            last = self._last_horizon()
            if last is not None:
                if self._horizon_counts is not None and last in self._horizon_counts:
                    n_h, e_h, c_h = self._horizon_counts[last]
                    if not _allowed_four_atoms(n_h, e_h, c_h, outcomes, 5):
                        hide_outcomes = True
                elif self._calibration.num_rows > 0:
                    rows = [r for r in self._calibration.to_pylist() if r.get("horizon") == last]
                    if rows and all(
                        r.get("n") is not None
                        and r.get("n_outcomes") is not None
                        and r.get("n_censored") is not None
                        for r in rows
                    ):
                        n_h = sum(int(r["n"]) for r in rows)
                        e_h = sum(int(r["n_outcomes"]) for r in rows)
                        c_h = sum(int(r["n_censored"]) for r in rows)
                        if not _allowed_four_atoms(n_h, e_h, c_h, outcomes, 5):
                            hide_outcomes = True
        return small_n, hide_outcomes

    def _heading(self, *, hide_n: bool, hide_outcomes: bool) -> str:
        exported_min = self._exported_minimum
        minimum = (
            exported_min
            if (
                (self._n is None or self._n_outcomes is None)
                and exported_min is not None
                and exported_min > 0
            )
            else 5
        )
        if self._n is None:
            entries = "suppressed"
        else:
            entries = f"fewer than {minimum}" if hide_n else str(self._n)
        if hide_outcomes:
            shown = f"suppressed (fewer than {minimum} with or without the outcome)"
        else:
            shown = f"{self._n_outcomes} with the outcome"
        return (
            f"Evaluation of {self._label} predictions ({self._outcome_type} outcome): "
            f"{entries} entries, {shown}"
        )

    def _summary_footer(self, *, hide_outcomes: bool) -> str | None:
        notes: list[str] = []
        if self._outcome_type == "survival":
            horizons = sorted({v.horizon for v in self._values if v.horizon is not None})
            if len(horizons) > 1:
                notes.append(
                    f"Showing horizon day {horizons[-1]} ({len(horizons)} horizons total; "
                    "see .metrics)"
                )
        if not hide_outcomes and self._subgroups.num_rows > 0:
            notes.append("Subgroups available (see .subgroups)")
        return "; ".join(notes) if notes else None

    def _summary_third_header(self, summary_rows: Sequence[tuple[str, str, str]]) -> str | None:
        if any(val != "missing" and detail for _, val, detail in summary_rows):
            return f"{self._confidence_level:.0%} CI"
        if any(detail for _, _, detail in summary_rows):
            return "note"
        return None

    def _text(self, *, hide_n: bool, hide_outcomes: bool) -> str:
        """Return the plain-text summary, with the counts and metrics hidden as told."""
        summary_rows = self._summary_rows(suppressed=hide_outcomes)
        third_header = self._summary_third_header(summary_rows)
        rows = [("metric", "value", third_header or ""), *summary_rows]
        width = max(len(r[0]) for r in rows)
        val_width = max(8, *(len(r[1]) for r in rows))
        lines = [self._heading(hide_n=hide_n, hide_outcomes=hide_outcomes)]
        if third_header is not None:
            lines += [f"  {a:<{width}}  {b:>{val_width}}  {c}".rstrip() for a, b, c in rows]
        else:
            lines += [f"  {a:<{width}}  {b:>{val_width}}".rstrip() for a, b, _ in rows]
        footer = self._summary_footer(hide_outcomes=hide_outcomes)
        if footer is not None:
            lines.append(f"  ({footer})")
        return "\n".join(lines)

    def _html_block(self, *, hide_n: bool, hide_outcomes: bool) -> str:
        """Return a structured HTML summary table following the given suppression flags."""
        summary_rows = self._summary_rows(suppressed=hide_outcomes)
        third_header = self._summary_third_header(summary_rows)
        heading = self._heading(hide_n=hide_n, hide_outcomes=hide_outcomes)
        if third_header is not None:
            head = (
                f"<tr><th>metric</th><th style='text-align:right'>value</th>"
                f"<th>{html.escape(third_header)}</th></tr>"
            )
            cells = "".join(
                f"<tr><td>{html.escape(a)}</td>"
                f"<td style='text-align:right'>{html.escape(b)}</td>"
                f"<td>{html.escape(c)}</td></tr>"
                for a, b, c in summary_rows
            )
        else:
            head = "<tr><th>metric</th><th style='text-align:right'>value</th></tr>"
            cells = "".join(
                f"<tr><td>{html.escape(a)}</td>"
                f"<td style='text-align:right'>{html.escape(b)}</td></tr>"
                for a, b, _ in summary_rows
            )
        out = (
            f"<p>{html.escape(heading)}</p>"
            f"<table><thead>{head}</thead><tbody>{cells}</tbody></table>"
        )
        footer = self._summary_footer(hide_outcomes=hide_outcomes)
        if footer is not None:
            out += f"<p><small>{html.escape(footer)}</small></p>"
        return out

    def __str__(self) -> str:
        """Return the main metrics as a plain-text table.

        The heading shows the number of entries and of outcomes, except a count from 1
        to 4: fewer than 5 entries are shown as "fewer than 5", and fewer than 5 entries
        with or without the outcome as "suppressed". When the outcomes are suppressed
        the metrics are too, since they give the outcome rate back.
        """
        hide_n, hide_outcomes = self._withheld()
        return self._text(hide_n=hide_n, hide_outcomes=hide_outcomes)

    def __repr__(self) -> str:
        # No counts: a repr ends up in logs and pasted tracebacks.
        return f"Evaluation(label={self._label!r}, outcome_type={self._outcome_type!r})"

    def _repr_html_(self) -> str:
        hide_n, hide_outcomes = self._withheld()
        return self._html_block(hide_n=hide_n, hide_outcomes=hide_outcomes)


def _resolve_ci_options(
    bootstrap_samples: int | None,
    ci: CiMethod | None,
    detail: EvaluationDetail,
) -> tuple[CiMethod, int]:
    """Validate and resolve ``(ci, bootstrap_samples, detail)`` consistently."""
    if detail not in ("full", "metrics_only"):
        raise SpecError(
            message(
                f"Unknown evaluation detail {detail!r}.",
                "detail must be 'full' (metrics plus curves/thresholds) or 'metrics_only'.",
                "Pass detail='full' or detail='metrics_only'.",
                detail,
            )
        )
    if ci is not None and ci not in ("bootstrap", "analytical", "none"):
        raise SpecError(
            message(
                f"Unknown ci method {ci!r}.",
                "Confidence intervals support 'bootstrap', 'analytical', or 'none'.",
                "Pass ci='bootstrap', ci='analytical', ci='none', or leave ci=None.",
                ci,
            )
        )
    if bootstrap_samples is not None and (
        isinstance(bootstrap_samples, bool)
        or not isinstance(bootstrap_samples, int)
        or bootstrap_samples < 0
    ):
        raise SpecError(
            message(
                "The number of bootstrap samples is not a whole number of 0 or more.",
                "Each sample resamples people once; 0 turns intervals off.",
                "Pass an integer such as 1000, or 0.",
                bootstrap_samples,
            )
        )
    if ci is None:
        if bootstrap_samples is None:
            return "bootstrap", 1000
        return ("none", 0) if bootstrap_samples == 0 else ("bootstrap", bootstrap_samples)
    if ci == "bootstrap":
        if bootstrap_samples == 0:
            raise SpecError(
                message(
                    "ci='bootstrap' conflicts with bootstrap_samples=0.",
                    "Bootstrap confidence intervals require at least one bootstrap replicate.",
                    "Pass ci='none' (or bootstrap_samples=0 alone), or set bootstrap_samples >= 1.",
                    {"ci": ci, "bootstrap_samples": bootstrap_samples},
                )
            )
        return "bootstrap", 1000 if bootstrap_samples is None else bootstrap_samples
    if bootstrap_samples is not None and bootstrap_samples > 0:
        raise SpecError(
            message(
                f"ci={ci!r} conflicts with bootstrap_samples={bootstrap_samples}.",
                "Bootstrap replicates are only used when ci='bootstrap'.",
                f"Omit bootstrap_samples (or set it to 0) when using ci={ci!r}.",
                {"ci": ci, "bootstrap_samples": bootstrap_samples},
            )
        )
    return ci, 0


def evaluate(
    predictions: Predictions,
    *,
    subgroups: Sequence[Subgroup] = ("sex", "age_group"),
    extra_metrics: Sequence[Metric] = (),
    confidence_level: float = 0.95,
    bootstrap_samples: int | None = None,
    ci: CiMethod | None = None,
    detail: EvaluationDetail = "full",
    seed: int = 0,
) -> Evaluation:
    """Compute the standard battery of metrics for a set of predictions.

    The same function evaluates training, cross-validated, test, and external-validation
    predictions.

    Args:
        predictions: Predictions with observed outcomes (``label != "new"``).
        subgroups: Demographic variables to stratify metrics by (default
            ``("sex", "age_group")``). Pass ``()`` to skip subgroup evaluation.
        extra_metrics: Custom `Metric` instances to compute alongside built-in metrics.
        confidence_level: Coverage for confidence intervals (default ``0.95``).
        bootstrap_samples: Number of person-level bootstrap resamples when
            ``ci="bootstrap"`` (defaults to ``1000``). Pass ``0`` to turn intervals off.
            Cannot be positive when ``ci="analytical"`` or ``ci="none"``.
        ci: Confidence-interval method: ``"bootstrap"`` (default), ``"analytical"`` (fast
            O(N) person-clustered Wald intervals for binary ``auroc``, ``brier``,
            ``log_loss``, ``observed_minus_expected``, ``observed_expected_ratio``,
            ``calibration_in_the_large``, and ``calibration_slope``; ``auprc``,
            ``brier_scaled``, smoothed metrics, and survival metrics leave ``lower`` and
            ``upper`` as ``None``), or ``"none"``.
        detail: ``"full"`` (default) computes smoothed calibration (``ici``, ``e50``,
            ``e90``), risk-decile calibration tables, and threshold tables.
            ``"metrics_only"`` skips them for large-scale sweeps (plots other than
            ``"subgroups"`` then raise `DataError`).
        seed: Seed for bootstrap resampling.

    Returns:
        An `Evaluation` containing metrics, subgroups, and (for ``detail="full"``)
        calibration and threshold tables.

    Raises:
        DataError: If ``predictions`` has no observed outcomes.
        SpecError: If ``ci`` and ``bootstrap_samples`` conflict or an option is invalid.
    """
    expect(predictions, Predictions, function="evaluate", argument="predictions")
    expect_count(seed, function="evaluate", argument="seed", minimum=0)
    ci_method, used_boot = _resolve_ci_options(bootstrap_samples, ci, detail)
    _check_arguments(subgroups, extra_metrics, confidence_level, used_boot)
    if not predictions.has_outcomes:
        raise DataError(
            message(
                "These predictions cannot be evaluated.",
                "They were made for new people, whose outcomes are not known.",
                "Evaluate predictions for people with observed outcomes, such as test "
                "or validation predictions.",
                predictions.label,
            )
        )
    t_eval0 = time.perf_counter()
    scope_cm = (
        progress_scope(f"Evaluating {predictions.label} predictions ({used_boot:,} bootstraps)")
        if used_boot > 0
        else contextlib.nullcontext()
    )
    with scope_cm:
        if predictions.outcome_type == "survival":
            if ci_method == "analytical":
                warnings.warn(
                    "Analytical confidence intervals are only available for binary outcomes; "
                    "survival confidence intervals will be omitted.",
                    UserWarning,
                    stacklevel=2,
                )
            result = _evaluate_survival(
                predictions,
                subgroups=subgroups,
                extra_metrics=extra_metrics,
                confidence_level=confidence_level,
                bootstrap_samples=used_boot,
                ci_method=ci_method,
                detail=detail,
                seed=seed,
            )
        else:
            result = _evaluate_binary(
                predictions,
                subgroups=subgroups,
                extra_metrics=extra_metrics,
                confidence_level=confidence_level,
                bootstrap_samples=used_boot,
                ci_method=ci_method,
                detail=detail,
                seed=seed,
            )
    elapsed = time.perf_counter() - t_eval0
    n_rows = predictions.to_arrow().num_rows
    if used_boot > 0:
        logger.info(
            "Evaluated %s predictions (%s entries, %s bootstraps) in %.1fs",
            predictions.label,
            safe_log_count(n_rows),
            f"{used_boot:,}",
            elapsed,
        )
    else:
        logger.debug(
            "Evaluated %s predictions (%s entries) in %.1fs",
            predictions.label,
            safe_log_count(n_rows),
            elapsed,
        )
    return result


def _check_arguments(
    subgroups: Sequence[Subgroup],
    extra_metrics: Sequence[Metric],
    confidence_level: float,
    bootstrap_samples: int,
) -> None:
    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, (int, float))
        or not math.isfinite(float(confidence_level))
        or not 0.0 < float(confidence_level) < 1.0
    ):
        raise SpecError(
            message(
                "The confidence level is not between 0 and 1.",
                "It is the coverage of the confidence intervals.",
                "Pass a value such as 0.95.",
                confidence_level,
            )
        )
    if isinstance(bootstrap_samples, bool) or not (
        isinstance(bootstrap_samples, int) and bootstrap_samples >= 0
    ):
        raise SpecError(
            message(
                "The number of bootstrap samples is not a whole number of 0 or more.",
                "Each sample resamples people once; 0 turns intervals off.",
                "Pass an integer such as 1000, or 0.",
                bootstrap_samples,
            )
        )
    known = get_args(Subgroup)
    if isinstance(subgroups, (str, bytes)) or not isinstance(subgroups, Sequence):
        raise SpecError(
            message(
                "subgroups must be a sequence of subgroup variable names.",
                f"Subgroups can be reported by {list(known)}.",
                "Pass a sequence such as ('sex', 'age_group') or () for none.",
                subgroups,
            )
        )
    unknown = [s for s in subgroups if s not in known]
    if unknown:
        raise SpecError(
            message(
                "Unknown subgroup variables were requested.",
                f"Subgroups can be reported by {list(known)}.",
                "Remove or correct them.",
                unknown,
            )
        )
    validate_extra_metrics(extra_metrics)


def validate_extra_metrics(extra_metrics: Sequence[object]) -> tuple[Metric, ...]:
    """Validate custom ``Metric`` instances, their metadata, and uniqueness against built-ins."""
    if isinstance(extra_metrics, (str, bytes)) or not isinstance(extra_metrics, Sequence):
        raise SpecError(
            message(
                "extra_metrics must be a sequence of Metric instances.",
                "Each custom metric passed to evaluate() or Analysis() must be in a list or tuple.",
                "Pass a sequence such as [MyMetric()] or () for none.",
                type(extra_metrics).__name__,
            )
        )
    bad = [m for m in extra_metrics if not isinstance(m, Metric)]
    if bad:
        raise SpecError(
            message(
                "Extra metrics must be Metric instances.",
                "Each custom metric passed to evaluate() or Analysis() must subclass "
                "prognos.extend.Metric.",
                "Remove invalid entries or subclass prognos.extend.Metric.",
                bad,
            )
        )
    validated: list[Metric] = []
    names: list[str] = []
    for item in extra_metrics:
        assert isinstance(item, Metric)
        metric_name = getattr(item, "name", None)
        if not isinstance(metric_name, str) or not metric_name.strip():
            raise SpecError(
                message(
                    f"The extra metric {type(item).__name__} has an invalid name.",
                    "Every Metric subclass must define a non-empty string class attribute 'name'.",
                    "Set name: ClassVar[str] = 'my_metric' on the Metric subclass.",
                    metric_name,
                )
            )
        metric_outcome_type = getattr(item, "outcome_type", None)
        if metric_outcome_type not in ("binary", "survival"):
            raise SpecError(
                message(
                    f"The extra metric {metric_name!r} has an invalid outcome_type.",
                    "A Metric's outcome_type must be 'binary' or 'survival'.",
                    "Set outcome_type: ClassVar[OutcomeType] = 'binary' (or 'survival').",
                    metric_outcome_type,
                )
            )
        validated.append(item)
        names.append(metric_name)
    builtin = set(get_args(MetricName))
    clash = sorted({n for n in names if n in builtin or names.count(n) > 1})
    if clash:
        raise SpecError(
            message(
                "Extra metrics have names that are already taken.",
                "Each metric in an evaluation is looked up by its name.",
                "Give each extra metric a unique name that does not clash with built-in metrics.",
                clash,
            )
        )
    return tuple(validated)


def _subgroup_levels(table: pa.Table, variable: str) -> list[tuple[str, NDArray[np.intp]]]:
    """Return ``("<variable>=<value>", row positions)`` for each recorded value."""
    import pyarrow as pa

    if variable == "age_group":
        column = table["age"]
        if column.null_count == len(column):
            return []
        if pa.types.is_integer(column.type) and column.null_count == 0:
            age_i = column.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            band_i = (age_i // 10) * 10
            lo_min, lo_max = int(np.min(band_i)), int(np.max(band_i))
            if lo_max - lo_min <= 2_000:
                levels: list[tuple[str, NDArray[np.intp]]] = []
                for lo_v in range(lo_min, lo_max + 1, 10):
                    rows = np.flatnonzero(band_i == lo_v)
                    if rows.size:
                        levels.append((f"age_group={lo_v}-{lo_v + 9}", rows))
                return levels
        age = column.cast(pa.float64()).to_numpy(zero_copy_only=False)
        known = np.isfinite(age)
        band = np.where(known, np.floor(np.where(known, age, 0.0) / 10.0) * 10.0, -1.0)
        levels = []
        for lo in np.unique(band[known]):
            rows = np.flatnonzero(band == lo)
            levels.append((f"age_group={int(lo)}-{int(lo) + 9}", rows))
        return levels
    if variable == "index_year":
        if "index_date" not in table.column_names:
            return []
        column = table["index_date"]
        if column.null_count == len(column):
            return []
        if not (pa.types.is_date(column.type) or pa.types.is_timestamp(column.type)):
            return []
        import pyarrow.compute as pc

        years = pc.year(column)
        assert isinstance(years, pa.Array | pa.ChunkedArray)
        recorded = np.asarray(years.is_valid().to_numpy(zero_copy_only=False), dtype=bool)
        if not bool(np.any(recorded)):
            return []
        vals = np.asarray(
            years.fill_null(pa.scalar(0, type=years.type)).to_numpy(zero_copy_only=False),
            dtype=np.int64,
        )
        levels = []
        for yr in np.unique(vals[recorded]):
            rows = np.flatnonzero(recorded & (vals == yr))
            levels.append((f"index_year={int(yr)}", rows))
        return levels
    if variable not in table.column_names:
        return []
    column = table[variable]
    if column.null_count == len(column):
        return []
    enc: pa.DictionaryArray[Any, Any] | None = None
    if pa.types.is_dictionary(column.type) and (
        pa.types.is_string(column.type.value_type)
        or pa.types.is_large_string(column.type.value_type)
    ):
        cand = column.unify_dictionaries().combine_chunks()
        if isinstance(cand, pa.DictionaryArray):
            raw_dict = cand.dictionary.to_pylist()
            if all(v is not None for v in raw_dict) and len(set(raw_dict)) == len(raw_dict):
                enc = cand
    if enc is None:
        if pa.types.is_dictionary(column.type):
            column = column.cast(column.type.value_type)
        if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
            column = column.cast(pa.string())
        enc = column.combine_chunks().dictionary_encode()
    dict_vals = [str(v) for v in enc.dictionary.to_pylist()]
    if not dict_vals:
        return []
    indices = enc.indices
    if indices.null_count > 0:
        indices = indices.fill_null(pa.scalar(-1, type=indices.type))
    codes = np.asarray(indices.to_numpy(zero_copy_only=False), dtype=np.int32)
    order = sorted(range(len(dict_vals)), key=lambda i: dict_vals[i])
    result: list[tuple[str, NDArray[np.intp]]] = []
    for i in order:
        rows = np.flatnonzero(codes == i)
        if rows.size:
            result.append((f"{variable}={dict_vals[i]}", rows))
    return result


_BOOTSTRAP_WORK_THRESHOLD = 50_000_000
_MAX_BOOTSTRAP_WORKERS = 4
_NATIVE_BOOTSTRAP_WORK_THRESHOLD = 5_000_000
_NATIVE_BOOTSTRAP_WORKERS = 16
_BOOTSTRAP_BATCH_SIZE = 16
_T = TypeVar("_T")

_BLAS_SYMBOL_PAIRS: tuple[tuple[str, str], ...] = (
    ("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"),
    ("scipy_openblas_get_num_threads_64_", "scipy_openblas_set_num_threads_64_"),
    ("scipy_openblas_get_num_threads", "scipy_openblas_set_num_threads"),
    ("openblas_get_num_threads", "openblas_set_num_threads"),
    ("MKL_Get_Max_Threads", "MKL_Set_Num_Threads"),
)


class _BlasPoolState:
    __slots__ = ("controls", "depth", "lock", "saved")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.controls: list[tuple[Callable[[], int], Callable[[int], object]]] | None = None
        self.depth = 0
        self.saved: list[tuple[Callable[[int], object], int]] = []


_BLAS_STATE = _BlasPoolState()


def _discover_blas_controls() -> list[tuple[Callable[[], int], Callable[[int], object]]]:
    """Find thread-count getter/setter pairs on loaded OpenBLAS/BLIS/MKL shared libraries."""
    controls: list[tuple[Callable[[], int], Callable[[int], object]]] = []
    paths: set[str] = set()
    try:
        with open("/proc/self/maps", encoding="utf-8") as maps:
            for line in maps:
                parts = line.strip().split()
                if not parts:
                    continue
                candidate = parts[-1]
                base = os.path.basename(candidate).lower()
                if (
                    ".so" in base
                    and any(token in base for token in ("openblas", "blis", "mkl"))
                    and os.path.isfile(candidate)
                ):
                    paths.add(candidate)
    except OSError:
        return controls

    for path in sorted(paths):
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for get_sym, set_sym in _BLAS_SYMBOL_PAIRS:
            getter = getattr(lib, get_sym, None)
            setter = getattr(lib, set_sym, None)
            if callable(getter) and callable(setter):
                getter.restype = ctypes.c_int
                setter.argtypes = [ctypes.c_int]
                controls.append((getter, setter))
                break
    return controls


@contextlib.contextmanager
def _single_thread_blas() -> Generator[None, None, None]:
    """Temporarily cap loaded BLAS thread pools to 1 thread while refcounted active."""
    state = _BLAS_STATE
    with state.lock:
        if state.controls is None:
            try:
                state.controls = _discover_blas_controls()
            except Exception:
                state.controls = []
        if state.depth == 0:
            for getter, setter in state.controls:
                with contextlib.suppress(Exception):
                    prev = int(getter())
                    if prev > 1:
                        setter(1)
                        state.saved.append((setter, prev))
        state.depth += 1
    try:
        yield
    finally:
        with state.lock:
            state.depth -= 1
            if state.depth == 0:
                for setter, prev in reversed(state.saved):
                    with contextlib.suppress(Exception):
                        setter(prev)
                state.saved.clear()


def _bootstrap_workers(n_persons: int, bootstrap_samples: int) -> int:
    """Return the thread count for built-in bootstrap evaluation."""
    has_native = native_module() is not None
    threshold = _NATIVE_BOOTSTRAP_WORK_THRESHOLD if has_native else _BOOTSTRAP_WORK_THRESHOLD
    if bootstrap_samples < 32 or n_persons * bootstrap_samples < threshold:
        return 1
    cap = _NATIVE_BOOTSTRAP_WORKERS if has_native else _MAX_BOOTSTRAP_WORKERS
    return max(1, min(cap, os.cpu_count() or 1, bootstrap_samples))


def _run_bootstrap(
    one_sample: Callable[[int], _T],
    n_persons: int,
    bootstrap_samples: int,
    *,
    workers: int | None = None,
) -> list[_T]:
    """Run ``one_sample(0..bootstrap_samples-1)`` in exact index order."""
    n_workers = (
        _bootstrap_workers(n_persons, bootstrap_samples) if workers is None else max(1, workers)
    )
    with _single_thread_blas():
        if n_workers <= 1:
            return [one_sample(b) for b in range(bootstrap_samples)]
        chunk = (bootstrap_samples + n_workers - 1) // n_workers
        ranges = [
            range(start, min(start + chunk, bootstrap_samples))
            for start in range(0, bootstrap_samples, chunk)
        ]

        def run_chunk(indices: range) -> list[_T]:
            return [one_sample(b) for b in indices]

        with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
            parts = list(pool.map(run_chunk, ranges))
        return [item for part in parts for item in part]


def _pcg64_states(
    streams: Sequence[np.random.SeedSequence],
) -> tuple[NDArray[np.uint64], NDArray[np.uint64], NDArray[np.uint64], NDArray[np.uint64]] | None:
    """Extract NumPy PCG64 ``(state_hi, state_lo, inc_hi, inc_lo)`` for each stream, or ``None``."""
    if not streams:
        empty = np.zeros(0, dtype=np.uint64)
        return empty, empty, empty, empty
    probe = np.random.default_rng(streams[0]).bit_generator
    if not isinstance(probe, np.random.PCG64) or probe.state.get("bit_generator") != "PCG64":
        return None
    n = len(streams)
    s_hi = np.empty(n, dtype=np.uint64)
    s_lo = np.empty(n, dtype=np.uint64)
    i_hi = np.empty(n, dtype=np.uint64)
    i_lo = np.empty(n, dtype=np.uint64)
    mask = 0xFFFF_FFFF_FFFF_FFFF
    for idx, stream in enumerate(streams):
        st = np.random.PCG64(stream).state["state"]
        s = int(st["state"])
        inc = int(st["inc"])
        s_hi[idx] = s >> 64
        s_lo[idx] = s & mask
        i_hi[idx] = inc >> 64
        i_lo[idx] = inc & mask
    return s_hi, s_lo, i_hi, i_lo


def _bootstrap_counts_batch(
    streams: Sequence[np.random.SeedSequence], n_persons: int
) -> NDArray[Any]:
    """Draw a compact contiguous ``(batch_b, n_persons)`` matrix of bootstrap counts."""
    out: NDArray[Any] = np.empty((len(streams), n_persons), dtype=np.uint8)
    limit = 255
    for idx, stream in enumerate(streams):
        rng = np.random.default_rng(stream)
        drawn = np.bincount(rng.integers(0, n_persons, n_persons), minlength=n_persons)
        if drawn.size:
            peak = int(np.max(drawn))
            if peak > limit:
                new_dtype: Any = np.uint16 if peak <= 65535 else np.uint32
                out = out.astype(new_dtype)
                limit = 65535 if peak <= 65535 else 2**32 - 1
        out[idx] = drawn
    return out


def _run_native_batches(
    n_persons: int,
    bootstrap_samples: int,
    run_range: Callable[[int, int], None],
) -> None:
    """Split ``0..bootstrap_samples`` across native bootstrap workers in index order."""
    n_workers = _bootstrap_workers(n_persons, bootstrap_samples)
    with _single_thread_blas():
        if n_workers <= 1:
            run_range(0, bootstrap_samples)
            return
        chunk = (bootstrap_samples + n_workers - 1) // n_workers
        spans = [
            (start, min(start + chunk, bootstrap_samples))
            for start in range(0, bootstrap_samples, chunk)
        ]
        with ThreadPoolExecutor(max_workers=len(spans)) as pool:
            list(pool.map(lambda span: run_range(span[0], span[1]), spans))


def _empty_calibration_table() -> pa.Table:
    import pyarrow as pa

    return pa.table(
        {
            "horizon": pa.array([], pa.int64()),
            "risk_group": pa.array([], pa.int64()),
            "min_risk": pa.array([], pa.float64()),
            "max_risk": pa.array([], pa.float64()),
            "n": pa.array([], pa.int64()),
            "n_outcomes": pa.array([], pa.int64()),
            "n_censored": pa.array([], pa.int64()),
            "mean_risk": pa.array([], pa.float64()),
            "observed_risk": pa.array([], pa.float64()),
            "lower": pa.array([], pa.float64()),
            "upper": pa.array([], pa.float64()),
        }
    )


def _empty_calibration_curve_table() -> pa.Table:
    import pyarrow as pa

    return pa.table(
        {
            "horizon": pa.array([], pa.int64()),
            "risk": pa.array([], pa.float64()),
            "observed_risk": pa.array([], pa.float64()),
            "lower": pa.array([], pa.float64()),
            "upper": pa.array([], pa.float64()),
            "n": pa.array([], pa.int64()),
        }
    )


def _empty_thresholds_table() -> pa.Table:
    import pyarrow as pa

    return pa.table(
        {
            "horizon": pa.array([], pa.int64()),
            "threshold": pa.array([], pa.float64()),
            "true_positives": pa.array([], pa.int64()),
            "false_positives": pa.array([], pa.int64()),
            "true_negatives": pa.array([], pa.int64()),
            "false_negatives": pa.array([], pa.int64()),
            "sensitivity": pa.array([], pa.float64()),
            "specificity": pa.array([], pa.float64()),
            "positive_predictive_value": pa.array([], pa.float64()),
            "negative_predictive_value": pa.array([], pa.float64()),
            "net_benefit": pa.array([], pa.float64()),
        }
    )


def _person_index(person_ids: NDArray[Any]) -> tuple[NDArray[np.intp], int]:
    """Map person IDs to dense ``0..n_persons - 1`` indices matching ``np.unique``."""
    n = int(person_ids.size)
    if n == 0:
        return np.zeros(0, dtype=np.intp), 0
    if n == 1:
        return np.zeros(1, dtype=np.intp), 1
    if np.issubdtype(person_ids.dtype, np.integer):
        if bool(np.all(person_ids[1:] > person_ids[:-1])):
            return np.arange(n, dtype=np.intp), n
        if bool(np.all(person_ids[1:] >= person_ids[:-1])):
            idx = np.empty(n, dtype=np.intp)
            idx[0] = 0
            np.cumsum(person_ids[1:] != person_ids[:-1], out=idx[1:])
            return idx, int(idx[-1]) + 1
    _, inv = np.unique(person_ids, return_inverse=True)
    idx = inv.reshape(-1).astype(np.intp)
    return idx, int(np.max(idx)) + 1


def _evaluate_binary(
    predictions: Predictions,
    *,
    subgroups: Sequence[Subgroup],
    extra_metrics: Sequence[Metric],
    confidence_level: float,
    bootstrap_samples: int,
    ci_method: CiMethod,
    detail: EvaluationDetail,
    seed: int,
) -> Evaluation:
    import pyarrow as pa

    table = predictions.to_arrow()
    risk = table["risk"].to_numpy(zero_copy_only=False).astype(np.float64)
    outcome = table["outcome"].to_numpy(zero_copy_only=False).astype(bool)
    person_ids = table["person_id"].to_numpy(zero_copy_only=False)
    person_index, n_persons = _person_index(person_ids)

    sub_levels: list[tuple[str, NDArray[np.intp]]] = []
    for variable in dict.fromkeys(subgroups):
        sub_levels.extend(_subgroup_levels(table, variable))

    def _build_binary_item(
        item: tuple[str | None, NDArray[np.intp] | None],
    ) -> tuple[str | None, BinaryKernel, tuple[NDArray[np.float64], dict[str, str]]]:
        name, rows = item
        k = (
            BinaryKernel(risk, outcome, person_index)
            if rows is None
            else BinaryKernel(risk[rows], outcome[rows], person_index[rows])
        )
        return name, k, k.metrics()

    work_items: list[tuple[str | None, NDArray[np.intp] | None]] = [(None, None), *sub_levels]
    init_blas_cm = (
        contextlib.nullcontext() if native_module() is not None else _single_thread_blas()
    )
    with init_blas_cm:
        if len(work_items) >= 2 and risk.size >= 20_000:
            n_init_workers = min(len(work_items), os.cpu_count() or 1, 8)
            with ThreadPoolExecutor(max_workers=n_init_workers) as pool:
                built = list(pool.map(_build_binary_item, work_items))
        else:
            built = [_build_binary_item(item) for item in work_items]

    groups: list[tuple[str | None, BinaryKernel]] = [(name, k) for name, k, _ in built]
    points = [pt for _, _, pt in built]
    group_rows: list[NDArray[np.intp]] = [
        np.arange(risk.size, dtype=np.intp),
        *(rows for _, rows in sub_levels),
    ]
    sizes: list[tuple[str, int, int]] = [
        (name, int(rows.size), int(outcome[rows].sum())) for name, rows in sub_levels
    ]

    full_detail = detail == "full"
    smoother: SmoothedCalibration | None = None
    smoothed = np.full(len(SMOOTHED_METRICS), np.nan)
    curve = np.full(CURVE_GRID.size, np.nan)
    smoothed_reason: str | None = None
    main = groups[0][1]
    if full_detail:
        smoother = SmoothedCalibration._from_sorted(
            main._risk, main._y, main._person, order=None, starts=main._starts
        )
        smoothed, curve, smoothed_reason = smoother.estimate()

    days_at_risk = table["days_at_risk"].to_numpy(zero_copy_only=False).astype(np.int64)
    extras = [m for m in extra_metrics if m.outcome_type == "binary"]
    extra_points = [
        [_extra_metric(m, risk[r], outcome[r], days_at_risk[r]) for m in extras] for r in group_rows
    ]

    n_metrics = len(BINARY_METRICS)
    lower = [np.full(n_metrics, np.nan) for _ in groups]
    upper = [np.full(n_metrics, np.nan) for _ in groups]
    extra_lower = [np.full(len(extras), np.nan) for _ in groups]
    extra_upper = [np.full(len(extras), np.nan) for _ in groups]
    smoothed_lower = np.full(len(SMOOTHED_METRICS), np.nan)
    smoothed_upper = np.full(len(SMOOTHED_METRICS), np.nan)
    curve_lower = np.full(CURVE_GRID.size, np.nan)
    curve_upper = np.full(CURVE_GRID.size, np.nan)

    if ci_method == "analytical":
        for g, ((_, kernel), (point, _)) in enumerate(zip(groups, points, strict=True)):
            lower[g], upper[g] = kernel.analytical_intervals(point, confidence_level)
    elif ci_method == "bootstrap" and bootstrap_samples > 0 and n_persons > 0:
        root = np.random.SeedSequence(derive_seed(seed, "evaluate.bootstrap"))
        streams = root.spawn(bootstrap_samples)
        native = native_module()
        pcg = (
            _pcg64_states(streams)
            if (
                native is not None
                and n_persons <= 0xFFFF_FFFF
                and hasattr(native, "binary_bootstrap_pcg64")
            )
            else None
        )
        if native is not None and pcg is not None:
            group_specs = [kernel._native_spec() for _, kernel in groups]
            smooth_spec = None if smoother is None else smoother._native_spec()
            n_groups = len(groups)
            s_hi, s_lo, i_hi, i_lo = pcg
            out_values, out_smoothed, out_curve = native.binary_bootstrap_pcg64(
                s_hi, s_lo, i_hi, i_lo, n_persons, group_specs, smooth_spec, CURVE_GRID
            )
            for g in range(n_groups):
                lower[g], upper[g] = percentile_interval(out_values[g], confidence_level)
            if smoother is not None:
                smoothed_lower, smoothed_upper = percentile_interval(out_smoothed, confidence_level)
                curve_lower, curve_upper = percentile_interval(out_curve, confidence_level)
        elif native is not None and smoother is not None:
            group_specs = [kernel._native_spec() for _, kernel in groups]
            smooth_spec = smoother._native_spec()
            n_groups = len(groups)
            out_values = np.empty((n_groups, bootstrap_samples, n_metrics), dtype=np.float64)
            out_smoothed = np.empty((bootstrap_samples, len(SMOOTHED_METRICS)), dtype=np.float64)
            out_curve = np.empty((bootstrap_samples, CURVE_GRID.size), dtype=np.float64)
            ll_totals = [kernel.log_loss_person_totals(n_persons) for _, kernel in groups]
            ll_mat = np.column_stack([ll_s for ll_s, _ in ll_totals])
            cnt_mat = np.column_stack([cnt_s for _, cnt_s in ll_totals])

            def run_native_binary(start: int, stop: int) -> None:
                for b0 in range(start, stop, _BOOTSTRAP_BATCH_SIZE):
                    b1 = min(b0 + _BOOTSTRAP_BATCH_SIZE, stop)
                    counts_batch = _bootstrap_counts_batch(streams[b0:b1], n_persons)
                    g_vals, sm_vals, c_vals = native.binary_bootstrap_batch(
                        counts_batch, group_specs, smooth_spec, CURVE_GRID
                    )
                    out_values[:, b0:b1, :8] = g_vals
                    counts_f = counts_batch.astype(np.float64, copy=False)
                    dens = counts_f @ cnt_mat
                    nums = counts_f @ ll_mat
                    with np.errstate(divide="ignore", invalid="ignore"):
                        out_values[:, b0:b1, 8] = np.where(dens > 0.0, nums / dens, np.nan).T
                    out_smoothed[b0:b1, :] = sm_vals
                    out_curve[b0:b1, :] = c_vals

            _run_native_batches(n_persons, bootstrap_samples, run_native_binary)
            for g in range(n_groups):
                lower[g], upper[g] = percentile_interval(out_values[g], confidence_level)
            smoothed_lower, smoothed_upper = percentile_interval(out_smoothed, confidence_level)
            curve_lower, curve_upper = percentile_interval(out_curve, confidence_level)
        else:

            def one_sample(b: int) -> list[NDArray[np.float64]]:
                counts = bootstrap_counts(n_persons, np.random.default_rng(streams[b]))
                sample = [kernel.metrics(counts)[0] for _, kernel in groups]
                if smoother is not None:
                    return [*sample, *smoother.estimate(counts)[:2]]
                return sample

            results = _run_bootstrap(one_sample, n_persons, bootstrap_samples)
            for g in range(len(groups)):
                samples = np.stack([r[g] for r in results])
                lower[g], upper[g] = percentile_interval(samples, confidence_level)
            if smoother is not None:
                smoothed_lower, smoothed_upper = percentile_interval(
                    np.stack([r[-2] for r in results]), confidence_level
                )
                curve_lower, curve_upper = percentile_interval(
                    np.stack([r[-1] for r in results]), confidence_level
                )
        if extras:
            extra_samples = np.full((len(groups), bootstrap_samples, len(extras)), np.nan)
            for b in range(bootstrap_samples):
                counts = bootstrap_counts(n_persons, np.random.default_rng(streams[b]))
                for g, r in enumerate(group_rows):
                    sub_rows = np.repeat(r, counts[person_index[r]].astype(np.int64))
                    if sub_rows.size == 0:
                        continue
                    for j, extra in enumerate(extras):
                        result, _ = _extra_metric(
                            extra, risk[sub_rows], outcome[sub_rows], days_at_risk[sub_rows]
                        )
                        extra_samples[g, b, j] = np.nan if result is None else result
            for g in range(len(groups)):
                extra_lower[g], extra_upper[g] = percentile_interval(
                    extra_samples[g], confidence_level
                )

    values: list[MetricValue] = []
    for g, ((subgroup, _), (point, reasons)) in enumerate(zip(groups, points, strict=True)):
        for j, name in enumerate(BINARY_METRICS):
            values.append(
                _metric_value(name, point[j], lower[g][j], upper[g][j], subgroup, reasons.get(name))
            )
    if full_detail:
        for j, name in enumerate(SMOOTHED_METRICS):
            values.append(
                _metric_value(
                    name, smoothed[j], smoothed_lower[j], smoothed_upper[j], None, smoothed_reason
                )
            )
    for g, (subgroup, _) in enumerate(groups):
        for j, extra in enumerate(extras):
            value, reason = extra_points[g][j]
            values.append(
                _metric_value(
                    extra.name,
                    np.nan if value is None else value,
                    extra_lower[g][j],
                    extra_upper[g][j],
                    subgroup,
                    reason,
                )
            )
    for extra in extra_metrics:
        if extra.outcome_type != "binary":
            values.append(
                MetricValue(
                    metric=extra.name,
                    value=None,
                    lower=None,
                    upper=None,
                    reason=f"The metric is for {extra.outcome_type} outcomes, and these "
                    "predictions are binary.",
                )
            )

    if full_detail:
        assert smoother is not None
        binned = calibration_by_risk_group(
            risk, outcome, confidence_level, _sorted=(main._risk, main._y)
        )
        n_rows = len(binned["risk_group"])
        calibration = pa.table(
            {
                "horizon": pa.nulls(n_rows, pa.int64()),
                "risk_group": pa.array(binned["risk_group"], pa.int64()),
                "min_risk": pa.array(binned["min_risk"], pa.float64()),
                "max_risk": pa.array(binned["max_risk"], pa.float64()),
                "n": pa.array(binned["n"], pa.int64()),
                "n_outcomes": pa.array(binned["n_outcomes"], pa.int64()),
                "n_censored": pa.nulls(n_rows, pa.int64()),
                "mean_risk": pa.array(binned["mean_risk"], pa.float64()),
                "observed_risk": pa.array(binned["observed_risk"], pa.float64()),
                "lower": pa.array(binned["lower"], pa.float64()),
                "upper": pa.array(binned["upper"], pa.float64()),
            }
        )
        defined = np.isfinite(curve)
        calibration_curve = pa.table(
            {
                "horizon": pa.nulls(CURVE_GRID.size, pa.int64()),
                "risk": pa.array(CURVE_GRID, pa.float64()),
                "observed_risk": pa.array(np.where(defined, curve, np.nan), from_pandas=True),
                "lower": pa.array(np.where(defined, curve_lower, np.nan), from_pandas=True),
                "upper": pa.array(np.where(defined, curve_upper, np.nan), from_pandas=True),
                "n": pa.array(smoother.support(), pa.int64()),
            }
        )
        grid = threshold_table(risk, outcome, _sorted=(main._risk, main._y))
        thresholds = pa.table(
            {
                "horizon": pa.nulls(len(grid["threshold"]), pa.int64()),
                **{name: pa.array(column, from_pandas=True) for name, column in grid.items()},
            }
        )
    else:
        calibration = _empty_calibration_table()
        calibration_curve = _empty_calibration_curve_table()
        thresholds = _empty_thresholds_table()

    return Evaluation._create(
        outcome_type="binary",
        label=predictions.label,
        n=int(risk.size),
        n_outcomes=int(outcome.sum()),
        values=values,
        calibration=calibration,
        calibration_curve=calibration_curve,
        thresholds=thresholds,
        confidence_level=confidence_level,
        subgroups=_subgroup_table(sizes),
        bootstrap_samples=bootstrap_samples,
        ci_method=ci_method,
        detail=detail,
    )


def _check_follow_up(day: NDArray[np.int64], horizons: Sequence[int], label: Label) -> None:
    """Refuse horizons beyond the follow-up of the evaluated data, before any metric."""
    if day.size and int(np.min(day)) < 1:
        raise DataError(
            message(
                "Some days at risk are below 1.",
                "Days at risk count from the first day at risk, which is day 1.",
                "Pass days at risk of 1 or more.",
                int(np.min(day)),
            )
        )
    longest = int(np.max(day)) if day.size else 0
    beyond = [h for h in horizons if h > longest]
    if beyond:
        raise DataError(
            message(
                f"The {label} predictions cannot be evaluated at horizon {beyond[0]} days.",
                f"Nobody in them is followed that long: the longest follow-up is {longest} "
                "days at risk, so the censoring distribution, and every metric at that "
                "horizon, cannot be estimated there.",
                f"Predict at horizons of at most {longest} days, or evaluate data with "
                "longer follow-up.",
                list(beyond),
            )
        )


def _evaluate_survival(
    predictions: Predictions,
    *,
    subgroups: Sequence[Subgroup],
    extra_metrics: Sequence[Metric],
    confidence_level: float,
    bootstrap_samples: int,
    ci_method: CiMethod,
    detail: EvaluationDetail,
    seed: int,
) -> Evaluation:
    import pyarrow as pa

    table = predictions.to_arrow()
    horizons = tuple(int(h) for h in predictions.horizons)
    grid = tuple(int(g) for g in predictions._grid)
    day = table["days_at_risk"].to_numpy(zero_copy_only=False).astype(np.int64)
    event = table["outcome"].to_numpy(zero_copy_only=False).astype(bool)
    _check_follow_up(day, horizons, predictions.label)

    def column(name: str) -> NDArray[np.float64]:
        return table[name].to_numpy(zero_copy_only=False).astype(np.float64)

    risks = np.column_stack([column(f"risk_{h}") for h in horizons])
    grid_risks = np.column_stack([column(f"risk_grid_{g}") for g in grid]) if grid else None
    person_ids = table["person_id"].to_numpy(zero_copy_only=False)
    person_index, n_persons = _person_index(person_ids)

    def kernel(rows: NDArray[np.intp] | None, *, smoothed: bool) -> SurvivalKernel:
        if rows is None:
            return SurvivalKernel(
                day, event, risks, horizons, grid_risks, grid, person_index, smoothed=smoothed
            )
        return SurvivalKernel(
            day[rows],
            event[rows],
            risks[rows],
            horizons,
            None if grid_risks is None else grid_risks[rows],
            grid,
            person_index[rows],
            smoothed=smoothed,
        )

    full_detail = detail == "full"
    sub_levels_s: list[tuple[str, NDArray[np.intp]]] = []
    for variable in dict.fromkeys(subgroups):
        sub_levels_s.extend(_subgroup_levels(table, variable))

    def _build_surv_item(
        item: tuple[str | None, NDArray[np.intp] | None, bool],
    ) -> tuple[str | None, SurvivalKernel, Any]:
        name, rows, do_smooth = item
        k = kernel(rows, smoothed=do_smooth)
        return name, k, k.metrics()

    surv_work: list[tuple[str | None, NDArray[np.intp] | None, bool]] = [
        (None, None, full_detail),
        *((name, rows, False) for name, rows in sub_levels_s),
    ]
    init_blas_cm = (
        contextlib.nullcontext() if native_module() is not None else _single_thread_blas()
    )
    with init_blas_cm:
        if len(surv_work) >= 2 and day.size >= 20_000:
            n_init_workers = min(len(surv_work), os.cpu_count() or 1, 8)
            with ThreadPoolExecutor(max_workers=n_init_workers) as pool:
                built_s = list(pool.map(_build_surv_item, surv_work))
        else:
            built_s = [_build_surv_item(item) for item in surv_work]

    groups: list[tuple[str | None, SurvivalKernel]] = [(name, k) for name, k, _ in built_s]
    points = [pt for _, _, pt in built_s]
    group_rows: list[NDArray[np.intp]] = [
        np.arange(day.size, dtype=np.intp),
        *(rows for _, rows in sub_levels_s),
    ]
    sizes: list[tuple[str, int, int]] = []
    sub_h_counts: dict[tuple[str, int], tuple[int, int, int]] = {}
    for name, rows in sub_levels_s:
        ev_r = event[rows]
        day_r = day[rows]
        sizes.append((name, int(rows.size), int(ev_r.sum())))
        for h in horizons:
            ev_h = int(np.count_nonzero(ev_r & (day_r <= h)))
            cen_h = int(np.count_nonzero(~ev_r & (day_r < h)))
            sub_h_counts[(name, int(h))] = (int(rows.size), ev_h, cen_h)
    main = groups[0][1]

    extras = [m for m in extra_metrics if m.outcome_type == "survival"]
    extra_slots: list[tuple[Metric, int, int | None]] = []
    for extra in extras:
        if bool(getattr(extra, "per_horizon", True)):
            for k_h, h in enumerate(horizons):
                extra_slots.append((extra, k_h, h))
        elif horizons:
            extra_slots.append((extra, len(horizons) - 1, None))
    extra_points = [
        [
            _extra_metric(extra, risks[r, k_h], event[r], day[r], h_arg)
            for extra, k_h, h_arg in extra_slots
        ]
        for r in group_rows
    ]

    lower = [np.full(len(k.names), np.nan) for _, k in groups]
    upper = [np.full(len(k.names), np.nan) for _, k in groups]
    curve_lower = np.full((len(horizons), CURVE_GRID.size), np.nan)
    curve_upper = np.full((len(horizons), CURVE_GRID.size), np.nan)
    extra_lower = [np.full(len(extra_slots), np.nan) for _ in groups]
    extra_upper = [np.full(len(extra_slots), np.nan) for _ in groups]
    if ci_method == "bootstrap" and bootstrap_samples > 0 and n_persons > 0:
        root = np.random.SeedSequence(derive_seed(seed, "evaluate.bootstrap"))
        streams = root.spawn(bootstrap_samples)
        native = native_module()
        raw_specs = [k._native_spec() for _, k in groups] if native is not None else []
        pcg_s = (
            _pcg64_states(streams)
            if (
                native is not None
                and n_persons <= 0xFFFF_FFFF
                and all(spec is not None for spec in raw_specs)
                and hasattr(native, "survival_bootstrap_pcg64")
            )
            else None
        )
        if native is not None and pcg_s is not None:
            surv_specs = [spec for spec in raw_specs if spec is not None]
            n_groups = len(groups)
            s_hi, s_lo, i_hi, i_lo = pcg_s
            out_values, out_curves = native.survival_bootstrap_pcg64(
                s_hi, s_lo, i_hi, i_lo, n_persons, surv_specs, CURVE_GRID
            )
            for g in range(n_groups):
                lower[g], upper[g] = percentile_interval(out_values[g], confidence_level)
            if full_detail:
                flat_lower, flat_upper = percentile_interval(
                    out_curves.reshape(bootstrap_samples, -1), confidence_level
                )
                curve_lower = flat_lower.reshape(len(horizons), CURVE_GRID.size)
                curve_upper = flat_upper.reshape(len(horizons), CURVE_GRID.size)
        elif native is not None and full_detail and all(spec is not None for spec in raw_specs):
            surv_specs = [spec for spec in raw_specs if spec is not None]
            n_groups = len(groups)
            out_values = [
                np.empty((bootstrap_samples, len(k.names)), dtype=np.float64) for _, k in groups
            ]
            out_curves = np.empty(
                (bootstrap_samples, len(horizons), CURVE_GRID.size), dtype=np.float64
            )

            def run_native_survival(start: int, stop: int) -> None:
                for b0 in range(start, stop, _BOOTSTRAP_BATCH_SIZE):
                    b1 = min(b0 + _BOOTSTRAP_BATCH_SIZE, stop)
                    counts_batch = _bootstrap_counts_batch(streams[b0:b1], n_persons)
                    g_vals, c_vals = native.survival_bootstrap_batch(
                        counts_batch, surv_specs, CURVE_GRID
                    )
                    for g in range(n_groups):
                        out_values[g][b0:b1, :] = g_vals[g]
                    out_curves[b0:b1, :, :] = c_vals

            _run_native_batches(n_persons, bootstrap_samples, run_native_survival)
            for g in range(n_groups):
                lower[g], upper[g] = percentile_interval(out_values[g], confidence_level)
            flat_lower, flat_upper = percentile_interval(
                out_curves.reshape(bootstrap_samples, -1), confidence_level
            )
            curve_lower = flat_lower.reshape(len(horizons), CURVE_GRID.size)
            curve_upper = flat_upper.reshape(len(horizons), CURVE_GRID.size)
        else:

            def one_sample(b: int) -> list[NDArray[np.float64]]:
                counts = bootstrap_counts(n_persons, np.random.default_rng(streams[b]))
                estimates = [k.metrics(counts) for _, k in groups]
                if full_detail:
                    return [*(e.values for e in estimates), estimates[0].curves.reshape(-1)]
                return [e.values for e in estimates]

            results = _run_bootstrap(one_sample, n_persons, bootstrap_samples)
            for g in range(len(groups)):
                lower[g], upper[g] = percentile_interval(
                    np.stack([r[g] for r in results]), confidence_level
                )
            if full_detail:
                flat_lower, flat_upper = percentile_interval(
                    np.stack([r[-1] for r in results]), confidence_level
                )
                curve_lower = flat_lower.reshape(len(horizons), CURVE_GRID.size)
                curve_upper = flat_upper.reshape(len(horizons), CURVE_GRID.size)
        if extra_slots:
            samples = np.full((len(groups), bootstrap_samples, len(extra_slots)), np.nan)
            for b in range(bootstrap_samples):
                counts = bootstrap_counts(n_persons, np.random.default_rng(streams[b]))
                for g, r in enumerate(group_rows):
                    sub_rows = np.repeat(r, counts[person_index[r]].astype(np.int64))
                    if sub_rows.size == 0:
                        continue
                    for s_idx, (extra, k_h, h_arg) in enumerate(extra_slots):
                        result, _ = _extra_metric(
                            extra, risks[sub_rows, k_h], event[sub_rows], day[sub_rows], h_arg
                        )
                        samples[g, b, s_idx] = np.nan if result is None else result
            for g in range(len(groups)):
                extra_lower[g], extra_upper[g] = percentile_interval(samples[g], confidence_level)

    values: list[MetricValue] = []
    for g, ((subgroup, group), estimate) in enumerate(zip(groups, points, strict=True)):
        for j, (name, horizon) in enumerate(group.names):
            values.append(
                _metric_value(
                    name,
                    estimate.values[j],
                    lower[g][j],
                    upper[g][j],
                    subgroup,
                    estimate.reasons.get(j),
                    horizon,
                )
            )
    for g, (subgroup, _) in enumerate(groups):
        for s_idx, (extra, _, h_arg) in enumerate(extra_slots):
            value, reason = extra_points[g][s_idx]
            values.append(
                _metric_value(
                    extra.name,
                    np.nan if value is None else value,
                    extra_lower[g][s_idx],
                    extra_upper[g][s_idx],
                    subgroup,
                    reason,
                    h_arg,
                )
            )
    for extra in extra_metrics:
        if extra.outcome_type != "survival":
            values.append(
                MetricValue(
                    metric=extra.name,
                    value=None,
                    lower=None,
                    upper=None,
                    reason=f"The metric is for {extra.outcome_type} outcomes, and these "
                    "predictions are survival.",
                )
            )

    h_counts: dict[int, tuple[int, int, int]] = {
        int(h): (
            int(day.size),
            int(np.count_nonzero(event & (day <= h))),
            int(np.count_nonzero(~event & (day < h))),
        )
        for h in horizons
    }
    if full_detail:
        calibration = _survival_calibration(
            risks,
            day,
            event,
            horizons,
            confidence_level,
            orders=[p.order for p in main._prepared],
        )
        curve = points[0].curves
        defined = np.isfinite(curve)
        n_curve = len(horizons) * CURVE_GRID.size
        calibration_curve = pa.table(
            {
                "horizon": pa.array(np.repeat(horizons, CURVE_GRID.size), pa.int64()),
                "risk": pa.array(np.tile(CURVE_GRID, len(horizons)), pa.float64()),
                "observed_risk": pa.array(
                    np.where(defined, curve, np.nan).reshape(n_curve), from_pandas=True
                ),
                "lower": pa.array(
                    np.where(defined, curve_lower, np.nan).reshape(n_curve), from_pandas=True
                ),
                "upper": pa.array(
                    np.where(defined, curve_upper, np.nan).reshape(n_curve), from_pandas=True
                ),
                "n": pa.array(
                    np.concatenate([main.support(k) for k in range(len(horizons))]), pa.int64()
                ),
            }
        )
        thresholds = _survival_thresholds(risks, day, event, horizons)
    else:
        calibration = _empty_calibration_table()
        calibration_curve = _empty_calibration_curve_table()
        thresholds = _empty_thresholds_table()

    return Evaluation._create(
        outcome_type="survival",
        label=predictions.label,
        n=int(day.size),
        n_outcomes=int(event.sum()),
        values=values,
        calibration=calibration,
        calibration_curve=calibration_curve,
        thresholds=thresholds,
        confidence_level=confidence_level,
        subgroups=_subgroup_table(sizes),
        bootstrap_samples=bootstrap_samples,
        ci_method=ci_method,
        detail=detail,
        horizon_counts=h_counts,
        subgroup_horizon_counts=sub_h_counts,
    )


def _survival_calibration(
    risks: NDArray[np.float64],
    day: NDArray[np.int64],
    event: NDArray[np.bool_],
    horizons: Sequence[int],
    confidence_level: float,
    *,
    orders: Sequence[NDArray[np.int32 | np.intp]] | None = None,
) -> pa.Table:
    """Return the calibration table of a survival evaluation: one set of groups per horizon."""
    import pyarrow as pa

    parts = []
    for k, h in enumerate(horizons):
        order_k = None if orders is None else orders[k]
        binned = survival_calibration_by_risk_group(
            risks[:, k], day, event, h, confidence_level, _order=order_k
        )
        n_rows = len(binned["risk_group"])
        parts.append(
            pa.table(
                {
                    "horizon": pa.array(np.full(n_rows, h), pa.int64()),
                    "risk_group": pa.array(binned["risk_group"], pa.int64()),
                    "min_risk": pa.array(binned["min_risk"], pa.float64()),
                    "max_risk": pa.array(binned["max_risk"], pa.float64()),
                    "n": pa.array(binned["n"], pa.int64()),
                    "n_outcomes": pa.array(binned["n_outcomes"], pa.int64()),
                    "n_censored": pa.array(binned["n_censored"], pa.int64()),
                    "mean_risk": pa.array(binned["mean_risk"], pa.float64()),
                    "observed_risk": pa.array(binned["observed_risk"], from_pandas=True),
                    "lower": pa.array(binned["lower"], from_pandas=True),
                    "upper": pa.array(binned["upper"], from_pandas=True),
                }
            )
        )
    return pa.concat_tables(parts)


def _survival_thresholds(
    risks: NDArray[np.float64],
    day: NDArray[np.int64],
    event: NDArray[np.bool_],
    horizons: Sequence[int],
) -> pa.Table:
    """Return the threshold table of a survival evaluation: one grid per horizon."""
    import pyarrow as pa

    size = max(int(np.max(day)), horizons[-1]) + 2
    _, censoring, _ = censoring_curves(day, event, np.ones(day.size), size)
    inverse = 1.0 / censoring[day]
    parts = []
    for k, h in enumerate(horizons):
        case = event & (day <= h)
        control = ~case & (day >= h)
        weight = np.where(case, inverse, np.where(control, 1.0 / censoring[h], 0.0))
        grid = survival_threshold_table(risks[:, k], case, control, weight)
        n_rows = len(grid["threshold"])
        parts.append(
            pa.table(
                {
                    "horizon": pa.array(np.full(n_rows, h), pa.int64()),
                    **{name: pa.array(values, from_pandas=True) for name, values in grid.items()},
                }
            )
        )
    return pa.concat_tables(parts)


def _subgroup_table(sizes: Sequence[tuple[str, int, int]]) -> pa.Table:
    """Return the table of `Evaluation.subgroups` from (name, n, n_outcomes)."""
    import pyarrow as pa

    return pa.table(
        {
            "subgroup": pa.array([s[0] for s in sizes], pa.string()),
            "n": pa.array([s[1] for s in sizes], pa.int64()),
            "n_outcomes": pa.array([s[2] for s in sizes], pa.int64()),
        }
    )


def _finite(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


def _metric_value(
    name: str,
    value: float,
    lower: float,
    upper: float,
    subgroup: str | None,
    reason: str | None,
    horizon: int | None = None,
) -> MetricValue:
    point = _finite(value)
    if point is None:
        return MetricValue(
            metric=name,
            value=None,
            lower=None,
            upper=None,
            horizon=horizon,
            subgroup=subgroup,
            reason=reason or "The metric is not finite for these data.",
        )
    return MetricValue(
        metric=name,
        value=point,
        lower=_finite(lower),
        upper=_finite(upper),
        horizon=horizon,
        subgroup=subgroup,
    )


def _extra_metric(
    metric: Metric,
    risk: NDArray[np.float64],
    outcome: NDArray[np.bool_],
    days_at_risk: NDArray[np.int64],
    horizon: int | None = None,
) -> tuple[float | None, str | None]:
    """Compute a user's metric; a DataError makes it missing with the message as reason."""
    try:
        value = float(metric.compute(risk, outcome, days_at_risk, horizon=horizon))
    except DataError as error:
        return None, str(error)
    if not math.isfinite(value):
        return None, "The metric returned a value that is not finite."
    return value, None
