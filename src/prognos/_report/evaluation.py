"""Self-contained HTML reports for standalone evaluations and prediction recalibrations."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from prognos._errors import SpecError, message
from prognos._evaluation import Evaluation, MetricValue
from prognos._export import ShareableEvaluation, _suppressed_horizons, shareable_evaluation
from prognos._provenance import prognos_version
from prognos._report.html import (
    _EVALUATION_LABELS,
    _FIGURES,
    _SURVIVAL_FIGURES,
    _calibration_table,
    _check_min_cell_count,
    _checked,
    _code,
    _count,
    _e,
    _extra_binary_metrics,
    _extra_survival_metrics,
    _figure_html,
    _figures_of,
    _horizons_of,
    _last_horizon_of,
    _lookup,
    _metrics_table,
    _p,
    _page,
    _plain_number,
    _subgroups_table,
    _suppression_text,
    _survival_metrics_table,
    _table,
    _thresholds_table,
)

if TYPE_CHECKING:
    from prognos._validation import PredictionRecalibration


def _check_title(title: str | None) -> str | None:
    if title is not None and not isinstance(title, str):
        raise SpecError(
            message(
                f"report title must be a string or None, got {type(title).__name__}.",
                "The title is used as the heading of the HTML document.",
                "Pass a string title, or leave title=None for the default heading.",
                title,
            )
        )
    return title


def render_evaluation_report(
    evaluation: Evaluation,
    *,
    title: str | None = None,
    min_cell_count: int = 5,
) -> str:
    """Render a self-contained HTML report string for a standalone `Evaluation`."""
    return _EvaluationReport(
        evaluation,
        _check_min_cell_count(min_cell_count),
        title=_check_title(title),
    ).render()


def write_evaluation_report(
    evaluation: Evaluation,
    path: str | os.PathLike[str],
    *,
    title: str | None = None,
    min_cell_count: int = 5,
) -> None:
    """Write a self-contained HTML report for a standalone `Evaluation`."""
    checked_title = _check_title(title)
    checked_min = _checked(min_cell_count, path)
    report = _EvaluationReport(evaluation, checked_min, title=checked_title)
    Path(path).write_text(report.render(), encoding="utf-8")


def render_prediction_recalibration_report(
    recalibration: PredictionRecalibration,
    *,
    title: str | None = None,
    min_cell_count: int = 5,
) -> str:
    """Render a self-contained HTML report string for a `PredictionRecalibration`."""
    return _PredictionRecalibrationReport(
        recalibration,
        _check_min_cell_count(min_cell_count),
        title=_check_title(title),
    ).render()


def write_prediction_recalibration_report(
    recalibration: PredictionRecalibration,
    path: str | os.PathLike[str],
    *,
    title: str | None = None,
    min_cell_count: int = 5,
) -> None:
    """Write a self-contained HTML report for a `PredictionRecalibration`."""
    checked_title = _check_title(title)
    checked_min = _checked(min_cell_count, path)
    report = _PredictionRecalibrationReport(recalibration, checked_min, title=checked_title)
    Path(path).write_text(report.render(), encoding="utf-8")


def _interval_sentence(evaluation: ShareableEvaluation, ci_method: str | None) -> str:
    level = evaluation.confidence_level
    samples = evaluation.bootstrap_samples
    if ci_method == "none" or samples == 0:
        return "Point estimates without confidence intervals."
    if ci_method == "analytical":
        return f"Estimates with {level:.0%} analytical confidence intervals."
    resampling = "" if samples is None else f", {samples} samples resampling people"
    return f"Estimates with {level:.0%} percentile bootstrap intervals{resampling}."


def _available_plot_kinds(
    shared: ShareableEvaluation,
    *,
    detail: str,
    base_figures: Sequence[tuple[str, str]],
) -> list[str]:
    has_thresholds = shared.thresholds.num_rows > 0
    has_calibration = shared.calibration.num_rows > 0 or shared.calibration_curve.num_rows > 0
    kinds: list[str] = []
    for kind, _ in base_figures:
        if detail == "metrics_only" and kind != "subgroups":
            continue
        if kind == "calibration" and not has_calibration:
            continue
        if kind in ("roc", "precision_recall", "decision_curve", "risk_distribution") and (
            not has_thresholds
        ):
            continue
        kinds.append(kind)
    return kinds


def _render_figures_section(
    shared: ShareableEvaluation,
    *,
    detail: str,
    where: str,
) -> str:
    survival = shared.outcome_type == "survival"
    base_figures = _SURVIVAL_FIGURES if survival else _FIGURES
    kinds = _available_plot_kinds(shared, detail=detail, base_figures=base_figures)
    if not kinds:
        return ""
    body = ""
    if survival:
        horizons = _horizons_of(shared)
        if horizons:
            figure_note: str | None = None
            survival_figures: dict[tuple[int, str], str] = {}
            for h in horizons:
                figs, note = _figures_of(shared, kinds, horizon=h)
                if note:
                    figure_note = note
                    break
                for kind, png in figs.items():
                    survival_figures[(h, kind)] = png
            if figure_note:
                return _p(f'<span class="note">{figure_note}</span>')
            for h in horizons:
                if len(horizons) > 1:
                    body += f"<h3>Day {h} at risk</h3>"
                for kind, caption in _SURVIVAL_FIGURES:
                    if kind not in kinds:
                        continue
                    shown_caption = (
                        f"{caption[:-1]}, by day {h} at risk." if caption.endswith(".") else caption
                    )
                    body += _figure_html(
                        survival_figures.get((h, kind)),
                        f"{shown_caption} {where.capitalize()}.",
                    )
            return body
    figs, figure_note = _figures_of(shared, kinds)
    if figure_note:
        return _p(f'<span class="note">{figure_note}</span>')
    for kind, caption in base_figures:
        if kind not in kinds:
            continue
        body += _figure_html(figs.get(kind), f"{caption} {where.capitalize()}.")
    return body


class _EvaluationReport:
    """Builds the HTML of a standalone `Evaluation` report."""

    def __init__(
        self,
        evaluation: Evaluation,
        min_cell_count: int,
        *,
        title: str | None,
    ) -> None:
        self.evaluation = evaluation
        self.m = min_cell_count
        self.shared = shareable_evaluation(evaluation, min_cell_count=min_cell_count)
        self.shown = self.shared if self.shared.n_outcomes is not None else None
        self.label_text = _EVALUATION_LABELS.get(evaluation.label, evaluation.label)
        if title is not None:
            self.title = _e(title)
        else:
            self.title = f"Evaluation report: {_e(self.label_text)}"

    def _hidden_note(self) -> str:
        return _p(
            f'<span class="note">Performance is left out: the population has fewer than '
            f"{self.m} entries with or without the outcome, or a number shown would give "
            "such a count back, so every number that depends on outcomes is withheld.</span>"
        )

    def section_performance(self) -> str:
        if self.shown is None:
            return self._hidden_note()
        where = f"{self.label_text.lower()} predictions"
        body = _p(_interval_sentence(self.shared, self.evaluation.ci_method))
        if self.evaluation.outcome_type == "survival":
            horizons = _horizons_of(self.shared)
            cols_s: list[tuple[str, Callable[[str, int | None], MetricValue | None]]] = [
                (
                    self.label_text,
                    lambda name, horizon: _lookup(self.shared, name, horizon=horizon),
                )
            ]
            extra_s, extra_h = _extra_survival_metrics([self.shared.metrics])
            body += _survival_metrics_table(
                cols_s, horizons, extra_scalar=extra_s, extra_horizon=extra_h
            )
        else:
            cols_b: list[tuple[str, Callable[[str], MetricValue | None]]] = [
                (self.label_text, lambda name: _lookup(self.shared, name))
            ]
            extra_b = _extra_binary_metrics([self.shared.metrics])
            body += _metrics_table(cols_b, extra=extra_b)
        if self.evaluation.detail == "metrics_only":
            body += _p(
                '<span class="note">Computed with <code>detail="metrics_only"</code>: '
                "calibration groups, smoothed calibration curves, and risk-threshold tables "
                "were omitted.</span>"
            )
        else:
            if self.shared.calibration.num_rows > 0:
                body += _calibration_table(
                    self.shown,
                    where=where,
                    original=self.evaluation,
                    min_cell_count=self.m,
                )
            elif self.evaluation.label == "recalibrated":
                body += _p(
                    '<span class="note">Risk-group calibration and threshold tables are left out '
                    "for recalibrated evaluations so counts between two known risks are never "
                    "disclosed.</span>"
                )
            if self.shared.thresholds.num_rows > 0:
                body += _thresholds_table(self.shown, where=where)
        if self.shared.subgroups.num_rows > 0:
            body += _subgroups_table(self.shown, where=where)
        body += _render_figures_section(
            self.shown,
            detail=self.evaluation.detail,
            where=where,
        )
        return body

    def render(self) -> str:
        n, e = self.shared.n, self.shared.n_outcomes
        without = None if n is None or e is None else n - e
        kind_desc = "time-to-event" if self.evaluation.outcome_type == "survival" else "binary"
        summary = _p(
            f"Standalone {kind_desc} evaluation ({_code(self.evaluation.label)}): "
            f"{_count(n)} entries, {_count(e)} with the outcome and {_count(without)} without."
        )
        meta = _p(f'<span class="meta">{_suppression_text(self.m)}</span>')
        body = (
            f"<h1>{self.title}</h1>"
            + summary
            + meta
            + '<h2 id="performance">Performance</h2>'
            + self.section_performance()
            + f'<p class="meta">Generated by prognos {_e(prognos_version())}.</p>'
        )
        return _page(self.title, body)


class _PredictionRecalibrationReport:
    """Builds the HTML of a standalone `PredictionRecalibration` report."""

    def __init__(
        self,
        recalibration: PredictionRecalibration,
        min_cell_count: int,
        *,
        title: str | None,
    ) -> None:
        self.recalibration = recalibration
        self.m = min_cell_count
        self.original = shareable_evaluation(
            recalibration.original_evaluation, min_cell_count=min_cell_count
        )
        self.recalibrated = shareable_evaluation(
            recalibration.evaluation, min_cell_count=min_cell_count
        )
        self.outcome_type = recalibration.evaluation.outcome_type
        self.ref_h = recalibration.reference_horizon
        self.withheld = self.original.n_outcomes is None or self.recalibrated.n_outcomes is None
        if (
            not self.withheld
            and self.outcome_type == "survival"
            and self.ref_h is not None
            and self.ref_h
            in _suppressed_horizons(recalibration.original_evaluation, min_cell_count)
        ):
            self.withheld = True
        if title is not None:
            self.title = _e(title)
        else:
            self.title = f"Prediction recalibration report (method {_e(recalibration.method)})"

    def section_recalibration(self) -> str:
        method = self.recalibration.method
        survival = self.outcome_type == "survival"
        scale = "complementary log-log" if survival else "logit"
        ref_h = self.ref_h
        if method == "intercept":
            if survival:
                anchor = f", anchored at day {ref_h}" if ref_h is not None else ""
                how = (
                    f"Recalibration-in-the-large (method {_code(method)}{anchor}): the new risk "
                    "at horizon t satisfies cloglog(risk_new(t)) = a + cloglog(risk(t)), scaling "
                    "the cumulative hazard by exp(a) proportionally across horizons. The ranking "
                    "of people is unchanged."
                )
            else:
                how = (
                    f"Recalibration-in-the-large (method {_code(method)}): one number is added to "
                    f"every predicted risk on the {scale} scale, so that the risks add up to the "
                    "number of outcomes here. The ranking of people is unchanged."
                )
        elif survival:
            ref_expr = f"risk({ref_h})" if ref_h is not None else "risk(t_ref)"
            anchor = f", anchored at day {ref_h}" if ref_h is not None else ""
            how = (
                f"Proportional-hazards recalibration (method {_code(method)}{anchor}): "
                "the new risk at horizon t satisfies "
                f"cloglog(risk_new(t)) = a + b &#215; cloglog({ref_expr}) + "
                f"(cloglog(risk(t)) - cloglog({ref_expr})), preserving proportional hazards and "
                "non-decreasing risks across horizons; a corrects the level at the reference "
                "horizon and b the spread. With b above 0 the ranking of people is unchanged."
            )
        else:
            how = (
                f"Logistic recalibration (method {_code(method)}): the new risk is "
                f"a + b &#215; {scale}(risk), taken back to a risk; a corrects the overall "
                "level and b the spread of the risks. With b above 0 the ranking of people is "
                "unchanged."
            )
        body = _p(how)
        if self.withheld:
            if survival and self.original.n_outcomes is not None and ref_h is not None:
                return body + _p(
                    '<span class="note">The recalibration is withheld: counts or cross-horizon '
                    f"differences at the reference horizon (day {ref_h}) are below the minimum "
                    "cell count, and the fitted parameters would reveal small counts at that "
                    "horizon.</span>"
                )
            return body + _p(
                '<span class="note">The recalibration is withheld: the outcome counts are '
                "withheld, and the fitted intercept would give the number of outcomes back.</span>"
            )
        param_rows = [
            (_e(name), _plain_number(value))
            for name, value in self.recalibration.parameters.items()
        ]
        if survival and ref_h is not None:
            param_rows.append(("reference horizon (days)", str(ref_h)))
        body += _table(("parameter", "fitted value"), param_rows, numeric=(1,))
        body += _p(
            "<strong>Cross-fitted performance.</strong> People were divided into folds by person "
            "(all entries of one person in one fold), and each person's recalibrated risk comes "
            "from an adjustment fitted on the other folds. "
            + _interval_sentence(self.recalibrated, self.recalibration.evaluation.ci_method)
        )
        if survival:
            extra_s, extra_h = _extra_survival_metrics(
                [self.original.metrics, self.recalibrated.metrics]
            )
            body += _survival_metrics_table(
                [
                    (
                        "Original predictions",
                        lambda name, horizon: _lookup(self.original, name, horizon=horizon),
                    ),
                    (
                        "Recalibrated, cross-fitted",
                        lambda name, horizon: _lookup(self.recalibrated, name, horizon=horizon),
                    ),
                ],
                _horizons_of(self.original),
                extra_scalar=extra_s,
                extra_horizon=extra_h,
            )
        else:
            extra_b = _extra_binary_metrics([self.original.metrics, self.recalibrated.metrics])
            body += _metrics_table(
                [
                    ("Original predictions", lambda name: _lookup(self.original, name)),
                    (
                        "Recalibrated, cross-fitted",
                        lambda name: _lookup(self.recalibrated, name),
                    ),
                ],
                extra=extra_b,
            )
        target_h = ref_h if survival and ref_h is not None else _last_horizon_of(self.original)
        before_figs, fig_note = _figures_of(
            self.original, ["calibration"], horizon=target_h if survival else None
        )
        if fig_note:
            body += _p(f'<span class="note">{fig_note}</span>')
        else:
            after_figs, _ = _figures_of(
                self.recalibrated, ["calibration"], horizon=target_h if survival else None
            )
            at_ref = f" at day {target_h}" if survival and target_h is not None else ""
            body += _figure_html(
                before_figs.get("calibration"),
                f"Calibration before recalibration (original predictions){at_ref}.",
            )
            body += _figure_html(
                after_figs.get("calibration"),
                f"Calibration after recalibration, cross-fitted{at_ref}.",
            )
        if self.recalibrated.subgroups.num_rows > 0:
            body += _subgroups_table(self.recalibrated, where="recalibrated predictions")
        return body

    def render(self) -> str:
        n, e = self.original.n, self.original.n_outcomes
        without = None if n is None or e is None else n - e
        kind_desc = "time-to-event" if self.outcome_type == "survival" else "binary"
        summary = _p(
            f"Standalone {kind_desc} prediction recalibration: "
            f"{_count(n)} entries, {_count(e)} with the outcome and {_count(without)} without."
        )
        meta = _p(f'<span class="meta">{_suppression_text(self.m)}</span>')
        body = (
            f"<h1>{self.title}</h1>"
            + summary
            + meta
            + '<h2 id="recalibration">Recalibration</h2>'
            + self.section_recalibration()
            + f'<p class="meta">Generated by prognos {_e(prognos_version())}.</p>'
        )
        return _page(self.title, body)
