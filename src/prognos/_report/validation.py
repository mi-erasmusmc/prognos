"""Self-contained HTML report for a validation result."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prognos._codec import to_json
from prognos._coefficients import is_from_coefficients
from prognos._evaluation import MetricValue
from prognos._export import model_outcomes_withheld, shareable_validation
from prognos._persistence import _shareable_performance
from prognos._report.html import (
    _CITATION,
    _EVALUATION_LABELS,
    _FIGURES,
    _STATUS_TEXT,
    _SURVIVAL_FIGURES,
    TRIPOD_AI,
    Status,
    _analysis_labels,
    _attrition_table,
    _calibration_table,
    _check_min_cell_count,
    _checked,
    _checks_table,
    _code,
    _cohort,
    _count,
    _covariate_kinds,
    _e,
    _extra_binary_metrics,
    _extra_survival_metrics,
    _figure_html,
    _figures_of,
    _find,
    _horizons_of,
    _last_horizon_of,
    _lookup,
    _metric_cell,
    _metrics_table,
    _number,
    _p,
    _page,
    _plain_number,
    _rules,
    _slug,
    _software,
    _source_text,
    _study_period_sentence,
    _subgroups_table,
    _suppression_text,
    _survival_metrics_table,
    _table,
    _thresholds_table,
    _time_at_risk,
    _ul,
)

if TYPE_CHECKING:
    import pyarrow as pa

    from prognos._model import Model
    from prognos._provenance import DataSource
    from prognos._validation import ValidationResult


def render_validation_report(result: ValidationResult, *, min_cell_count: int = 5) -> str:
    """Render a self-contained HTML validation report string."""
    return _ValidationReport(result, _check_min_cell_count(min_cell_count)).render()


def write_validation_report(
    result: ValidationResult, path: str | os.PathLike[str], *, min_cell_count: int = 5
) -> None:
    """Write a self-contained HTML report of a validation, with its recalibration if any.

    Called by ``ValidationResult.report``. It shows what
    `shareable_validation` returns, the tables an export of the
    same result writes, and works on a result read back by ``collect`` (no data, no
    predictions, cells already suppressed).

    Args:
        result: The validation to report.
        path: The file to write. An existing file is replaced.
        min_cell_count: The smallest count the report may show, directly or by
            arithmetic on the numbers it shows.

    Raises:
        SpecError: If ``min_cell_count`` is not a whole number or is negative.
        DataError: If the folder that should hold the file cannot be created.
    """
    report = _ValidationReport(result, _checked(min_cell_count, path))
    Path(path).write_text(report.render(), encoding="utf-8")


@dataclass(frozen=True, slots=True)
class _DevelopmentFacts:
    """What a shared copy of a model shows of its development (``Model.save``)."""

    from_coefficients: bool
    source: DataSource | None
    n: int
    n_outcomes: int | None
    test_n: int | None
    test_n_outcomes: int | None
    performance: list[dict[str, Any]] | None


def _development_facts(model: Model, min_cell_count: int) -> _DevelopmentFacts:
    """Return the model's development summary as its directory, saved with this minimum, has it.

    The report has no rule of its own: these are the rules ``Model.save`` and the model
    directory of an export apply (`model_outcomes_withheld` and
    `_shareable_performance`). On a model read back from an
    export they were applied already and change nothing.
    """
    development = model.development
    withheld = model_outcomes_withheld(development, min_cell_count=min_cell_count)
    known = development.test_n is not None and development.test_n_outcomes is not None
    performance = _shareable_performance(
        development.performance,
        withheld=withheld,
        test_known=known,
        min_cell_count=min_cell_count,
        outcome_type=model.outcome_type,
        test_n_outcomes=development.test_n_outcomes,
        test_horizon_counts=development._test_horizon_counts,
        exported_minimum=development._exported_minimum,
    )
    test_shown = performance is not None or min_cell_count <= 1
    return _DevelopmentFacts(
        from_coefficients=is_from_coefficients(model),
        source=development.source,
        n=development.n,
        n_outcomes=None if withheld else development.n_outcomes,
        test_n=development.test_n if test_shown else None,
        test_n_outcomes=development.test_n_outcomes if test_shown else None,
        performance=performance,
    )


_COVERAGE_ROWS_IN_FULL = 30
"""A model with at most this many covariates has its whole coverage table in the report."""


_COVERAGE_LISTED = 40
"""Otherwise at most this many absent and shifted covariates are listed."""


def _weight_order(row: Mapping[str, Any]) -> tuple[int, float]:
    value = row["importance"]
    return (1, 0.0) if value is None else (0, -abs(float(value)))


def _coverage_counts(coverage: pa.Table) -> dict[str, int]:
    counts = {"present": 0, "shifted": 0, "absent": 0, "not shown": 0}
    for status in coverage.column("status").to_pylist():
        counts[status if status in counts else "not shown"] += 1
    return counts


def _coverage_sentence(coverage: pa.Table) -> str:
    counts = _coverage_counts(coverage)
    total = coverage.num_rows
    # "As in development" only where some development mean is known to compare with.
    compared = any(m is not None for m in coverage.column("development_mean").to_pylist())
    text = (
        f"Of the {total} covariate{'s' if total != 1 else ''} the model uses, "
        f"{counts['present']} {'are' if counts['present'] != 1 else 'is'} present here"
        f"{' as in development' if compared else ''}, "
        f"{counts['shifted']} shifted (standardised mean difference above "
        f"0.1) and {counts['absent']} absent (nobody here has them)"
    )
    if counts["not shown"]:
        text += (
            f"; for {counts['not shown']} the status is not shown, because the mean here "
            "would give a small count back"
        )
    return text + "."


def _coverage_rows(
    rows: Iterable[Mapping[str, Any]], label: Callable[[str, str], str]
) -> list[tuple[str, ...]]:
    return [
        (
            _e(r["name"]),
            _e(label(r["analysis"], r["name"])),
            _e(r["concept_id"]),
            "" if r["importance"] is None else f"{float(r['importance']):.4g}",
            _number(r["development_mean"]),
            _number(r["validation_mean"]),
            _e(r["status"]) if r["status"] is not None else '<span class="note">not shown</span>',
        )
        for r in rows
    ]


_COVERAGE_HEADERS = (
    "covariate",
    "analysis",
    "concept id",
    "weight",
    "mean in development",
    "mean here",
    "status",
)


def _named_apart(coverage: pa.Table, limit: int) -> str:
    """Name the absent and shifted covariates with the largest weight, as text."""
    rows = sorted(
        (r for r in coverage.to_pylist() if r["status"] in ("absent", "shifted")),
        key=_weight_order,
    )
    if not rows:
        return ""
    named = ", ".join(f"{_e(r['name'])} ({_e(r['status'])})" for r in rows[:limit])
    more = f", and {len(rows) - limit} more" if len(rows) > limit else ""
    return f" Absent or shifted, largest weight first: {named}{more}."


class _ValidationReport:
    """Builds the HTML of the report of one validation."""

    def __init__(self, result: ValidationResult, min_cell_count: int) -> None:
        self.result = result
        self.m = min_cell_count
        self.model = result.model
        self.problem = result.problem
        self.provenance = result.provenance
        self.source = result._source or result.provenance.source
        # Everything below is shown from the shareable tables only.
        self.shared = shareable_validation(result, min_cell_count=min_cell_count)
        self.main = self.shared.evaluations["validation"]
        self.main_shown = self.main if self.main.n_outcomes is not None else None
        self.recalibrated = self.shared.evaluations.get("recalibrated")
        self.development = _development_facts(self.model, min_cell_count)
        # A model built from coefficients (or with no development recorded): how it was
        # developed is not known to prognos, only what this evaluation did.
        self.no_development = self.development.from_coefficients or self.model.development.n == 0
        self.coverage = self.shared.coverage
        ref_h = self.shared.recalibration_reference_horizon
        self.figures: dict[str, str] = {}
        self.survival_figures: dict[tuple[int, str], str] = {}
        self.figure_note: str | None = None
        if self.model.outcome_type == "survival":
            kinds = [k for k, _ in _SURVIVAL_FIGURES]
            horizons = _horizons_of(self.main_shown)
            if horizons:
                for h in horizons:
                    figs, fig_note = _figures_of(self.main_shown, kinds, horizon=h)
                    if fig_note:
                        self.figure_note = fig_note
                        break
                    for kind, png in figs.items():
                        self.survival_figures[(h, kind)] = png
            else:
                self.figures, self.figure_note = _figures_of(self.main_shown, kinds)
        else:
            self.figures, self.figure_note = _figures_of(self.main_shown, [k for k, _ in _FIGURES])
        self.recalibrated_figures, _ = _figures_of(
            self.recalibrated, ["calibration"], horizon=ref_h
        )
        if self.model.outcome_type == "survival":
            target_h = ref_h if ref_h is not None else _last_horizon_of(self.main_shown)
            if target_h is not None and (target_h, "calibration") in self.survival_figures:
                self.before_recalibration_figure = self.survival_figures[(target_h, "calibration")]
            elif target_h is not None and self.figure_note is None:
                before_figs, _ = _figures_of(self.main_shown, ["calibration"], horizon=target_h)
                self.before_recalibration_figure = before_figs.get("calibration")
            else:
                self.before_recalibration_figure = self.figures.get("calibration")
        else:
            self.before_recalibration_figure = self.figures.get("calibration")

    # Facts ------------------------------------------------------------------------------

    @property
    def model_name(self) -> str:
        if self.model.problem.name:
            return _e(self.model.problem.name)
        return (
            f"the model for {_cohort(self.model.problem.outcome)} in "
            f"{_cohort(self.model.problem.target)}"
        )

    @property
    def database(self) -> str:
        return _e(self.source.name) if self.source is not None else "a database not recorded"

    @property
    def title(self) -> str:
        text = f"Validation of {self.model_name} on {self.database}"
        if self.result._name:
            return f"{_e(self.result._name)}: {text[0].lower()}{text[1:]}"
        return text

    @property
    def external(self) -> bool:
        return not self.result.same_source_as_development

    def _external_text(self) -> str:
        if not self.external:
            return (
                '<p class="flag"><strong>This is not an external validation.</strong> The model '
                "was developed on this database (the same CDM source name, or the same "
                "connection name), so the same people are likely behind both. Its performance "
                "here says how well it fits the data it came from, not how well it transports "
                "to other data. A study leaves it out of its comparisons by default.</p>"
            )
        if self.development.source is None:
            return _p(
                "The model records no development database, so this validation is taken to "
                "be external: prognos cannot tell whether the same people were behind it."
            )
        return _p(
            "This is an external validation: the database is not the one the model was "
            f"developed on ({_e(self.development.source.name)})."
        )

    def _where_developed(self) -> str:
        facts = self.development
        if facts.from_coefficients:
            return _p(
                "The model was built from published coefficients or a points score "
                "(<code>Model.from_coefficients</code>). prognos did not see its development "
                "data, so there is no development population, performance or covariate mean "
                "to compare with."
            )
        size = (
            f" The development population had {_count(facts.n)} entries, "
            f"{_count(facts.n_outcomes)} with the outcome."
            if facts.n
            else ""
        )
        if facts.source is None:
            return _p(f"The development database was not recorded.{size}")
        return _p(f"Developed on {_e(facts.source.name)}. {_source_text(facts.source)}{size}")

    def _problem_text(self) -> str:
        here, there = self.problem, self.model.problem
        target = _cohort(here.target)
        if here.target != there.target:
            target += f" (in the model: {_cohort(there.target)})"
        outcome = _cohort(here.outcome)
        if here.outcome != there.outcome:
            outcome += f" (in the model: {_cohort(there.outcome)})"
        covariates = (
            "The covariates and their windows are the model's."
            if not self.model.preprocessing
            else "The covariates, their windows and the preprocessing are the model's, the "
            "preprocessing replayed as fitted in development."
        )
        items = [
            f"Target: {target}.",
            f"Outcome: {outcome}, within the time-at-risk {_time_at_risk(here)}.",
            covariates,
        ]
        differing = [
            f"{field}: {_e(getattr(here, field))} (in the model: {_e(getattr(there, field))})"
            for field in (
                "min_prior_observation",
                "first_entry_only",
                "prior_outcome",
                "prior_outcome_lookback",
                "incomplete_follow_up",
                "start_date",
                "end_date",
            )
            if getattr(here, field) != getattr(there, field)
        ]
        if differing:
            items.append("Eligibility rules differ from development: " + "; ".join(differing) + ".")
        return _ul(items)

    # Sections ---------------------------------------------------------------------------

    def section_validated(self) -> str:
        body = _p(
            f"Model: {_code(repr(self.model.estimator))}, specification hash "
            f"{_code(self.model.provenance.spec_hash)}. It uses {self.coverage.num_rows} "
            f"covariate{'s' if self.coverage.num_rows != 1 else ''}."
        )
        body += self._where_developed()
        body += _p("The problem as applied here:") + self._problem_text()
        body += _p(f"The database: {_source_text(self.source)}")
        body += self._external_text()
        return body

    def section_population(self) -> str:
        n, e = self.shared.n, self.shared.n_outcomes
        without = None if n is None or e is None else n - e
        body = _p(
            "Everyone in the target cohort here was used, with no sample. How the population "
            "shrank from the target cohort, step by step:"
        )
        body += _attrition_table(self.shared.attrition)
        body += _p(
            f"Final population: {_count(n)} entries, {_count(e)} with the outcome and "
            f"{_count(without)} without."
        )
        return body

    def section_diagnostics(self) -> str:
        checks = self.shared.diagnostics.to_pylist()
        heading = str(self.result.diagnostics).splitlines()[0]
        return _p(
            "The design diagnostics of the problem on this data, with the check of a "
            "validation's sample size (fewer than 100 entries with the outcome fails, "
            f"fewer than 200 warns). {_e(heading)}."
        ) + _checks_table(checks, self.m)

    def section_coverage(self) -> str:
        body = _p(_coverage_sentence(self.coverage))
        if self.model.defaults:
            fill_phrase = "filled in with the fixed fallback default defined on the model"
        else:
            fill_phrase = "filled in with the value learned in development"
        body += _p(
            "An absent covariate is zero for everyone here, or, for a value whose absence "
            f"does not mean zero (such as a laboratory value), {fill_phrase}; either way "
            "the model still runs, and the risk it gives "
            "leaves that covariate out of account. A covariate with a large weight that is "
            "absent or shifted is the first place to look when performance or calibration "
            "here differ from development. Means are shares for a covariate that is present "
            "or not, and averages of the recorded values otherwise."
        )
        rows = self.coverage.to_pylist()
        if self.development.from_coefficients or all(r["development_mean"] is None for r in rows):
            body += _p(
                "No development mean is known, so no covariate can be judged shifted: each "
                "is absent or present."
            )
        if len(rows) <= _COVERAGE_ROWS_IN_FULL:
            ordered = sorted(rows, key=_weight_order)
            if ordered:
                body += _p("Every covariate the model uses, largest weight first:")
                body += _table(
                    _COVERAGE_HEADERS,
                    _coverage_rows(ordered, _analysis_labels(self.model)),
                    numeric=(3, 4, 5),
                )
            return body
        apart = sorted((r for r in rows if r["status"] in ("absent", "shifted")), key=_weight_order)
        if apart:
            body += _p("The absent and shifted covariates, largest weight first:")
            body += _table(
                _COVERAGE_HEADERS,
                _coverage_rows(apart[:_COVERAGE_LISTED], _analysis_labels(self.model)),
                numeric=(3, 4, 5),
            )
            if len(apart) > _COVERAGE_LISTED:
                body += _p(
                    f'<span class="note">{len(apart) - _COVERAGE_LISTED} more are in the '
                    "export's coverage table.</span>"
                )
        return body

    def _hidden_note(self) -> str:
        return _p(
            f'<span class="note">Performance is left out: the population has fewer than '
            f"{self.m} entries with or without the outcome, or a number shown would give "
            "such a count back, so every number that depends on outcomes is withheld, the "
            "recalibration included.</span>"
        )

    def section_performance(self) -> str:
        if self.main_shown is None:
            return self._hidden_note()
        level = self.main.confidence_level
        performance = self.development.performance
        samples = self.main.bootstrap_samples
        resampling = "" if samples is None else f", {samples} samples resampling people"
        body = _p(
            f"Estimates with {level:.0%} percentile bootstrap intervals{resampling}, on every "
            "entry of the population here."
            + (
                " The development column is the model's performance on its held-out test set, "
                "as the model records it."
                if performance is not None
                else ""
            )
        )
        if performance is None and not self.development.from_coefficients:
            body += _p(
                '<span class="note">The model carries no development performance that may be '
                "shown (none was recorded, or its counts were withheld when it was "
                "saved).</span>"
            )
        if performance is not None and self.development.test_n is not None:
            body += _p(
                f"The development test set had {_count(self.development.test_n)} entries, "
                f"{_count(self.development.test_n_outcomes)} with the outcome."
            )
        if self.model.outcome_type == "survival":
            horizons = _horizons_of(self.main)
            cols_s: list[tuple[str, Callable[[str, int | None], MetricValue | None]]] = [
                (
                    "This validation",
                    lambda name, horizon: _lookup(self.main, name, horizon=horizon),
                )
            ]
            if performance is not None:
                cols_s.append(
                    (
                        "At development, test set",
                        lambda name, horizon, perf=performance: _find(perf, name, horizon=horizon),
                    )
                )
            extra_s, extra_h = _extra_survival_metrics([self.main.metrics])
            body += _survival_metrics_table(
                cols_s, horizons, extra_scalar=extra_s, extra_horizon=extra_h
            )
        else:
            columns: list[tuple[str, Callable[[str], MetricValue | None]]] = [
                ("This validation", lambda name: _lookup(self.main, name))
            ]
            if performance is not None:
                columns.append(
                    ("At development, test set", lambda name, perf=performance: _find(perf, name))
                )
            extra_b = _extra_binary_metrics([self.main.metrics])
            body += _metrics_table(columns, extra=extra_b)
        where = "validation population"
        original = self.result.evaluation
        body += _calibration_table(
            self.main_shown, where=where, original=original, min_cell_count=self.m
        )
        body += _thresholds_table(self.main_shown, where=where)
        body += _subgroups_table(self.main_shown, where=where)
        if self.figure_note:
            body += _p(f'<span class="note">{self.figure_note}</span>')
        if self.model.outcome_type == "survival":
            fig_horizons = _horizons_of(self.main_shown)
            if fig_horizons:
                for h in fig_horizons:
                    if len(fig_horizons) > 1:
                        body += f"<h3>Day {h} at risk</h3>"
                    for kind, caption in _SURVIVAL_FIGURES:
                        shown_caption = (
                            f"{caption[:-1]}, by day {h} at risk."
                            if caption.endswith(".")
                            else caption
                        )
                        body += _figure_html(
                            self.survival_figures.get((h, kind)),
                            f"{shown_caption} Validation population.",
                        )
            else:
                for kind, caption in _SURVIVAL_FIGURES:
                    body += _figure_html(
                        self.figures.get(kind), f"{caption} Validation population."
                    )
        else:
            for kind, caption in _FIGURES:
                body += _figure_html(self.figures.get(kind), f"{caption} Validation population.")
        return body

    def section_recalibration(self) -> str:
        method = self.shared.recalibration_method
        parameters = self.shared.recalibration_parameters
        ref_h = self.shared.recalibration_reference_horizon
        assert method is not None
        survival = self.model.outcome_type == "survival"
        scale = "complementary log-log" if survival else "logit"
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
        if parameters is None or self.recalibrated is None:
            if survival and self.main.n_outcomes is not None and ref_h is not None:
                return body + _p(
                    '<span class="note">The recalibration is withheld: counts or cross-horizon '
                    f"differences at the reference horizon (day {ref_h}) are below the minimum "
                    "cell count, and the fitted parameters would reveal small counts at that "
                    "horizon.</span>"
                )
            return body + _p(
                '<span class="note">The recalibration is withheld: the outcome counts are '
                "withheld, and the fitted intercept, with the group sizes and mean risks of "
                "the calibration table, would give the number of outcomes back.</span>"
            )
        param_rows = [(_e(name), _plain_number(value)) for name, value in parameters.items()]
        if survival and ref_h is not None:
            param_rows.append(("reference horizon (days)", str(ref_h)))
        body += _table(("parameter", "fitted value"), param_rows, numeric=(1,))
        disc_name = "censoring-weighted discrimination" if survival else "AUROC"
        body += _p(
            "<strong>Cross-fitted performance.</strong> The recalibration was fitted on the "
            "same people it is evaluated on, so its apparent performance would flatter it: "
            "after fitting, the observed and expected numbers of outcomes agree by "
            "construction. The performance below is cross-fitted instead: people were divided "
            "into folds (all entries of one person in one fold), and each person's "
            "recalibrated risk comes from an adjustment fitted on the other folds, without "
            "them. It estimates how the recalibrated model would do on new people from this "
            "database. Even so, calibration-in-the-large and the observed / expected ratio "
            "are close to 0 and 1 almost by construction; read their intervals. The "
            f"recalibrated model itself ranks people as the original does, so its {disc_name} "
            f"on new data is the original's; the cross-fitted {disc_name} can differ slightly "
            "because the folds pool different adjustments."
        )
        recalibrated = self.recalibrated
        if survival:
            extra_s, extra_h = _extra_survival_metrics([self.main.metrics, recalibrated.metrics])
            body += _survival_metrics_table(
                [
                    (
                        "Original model",
                        lambda name, horizon: _lookup(self.main, name, horizon=horizon),
                    ),
                    (
                        "Recalibrated, cross-fitted",
                        lambda name, horizon, ev=recalibrated: _lookup(ev, name, horizon=horizon),
                    ),
                ],
                _horizons_of(self.main),
                extra_scalar=extra_s,
                extra_horizon=extra_h,
            )
        else:
            extra_b = _extra_binary_metrics([self.main.metrics, recalibrated.metrics])
            body += _metrics_table(
                [
                    ("Original model", lambda name: _lookup(self.main, name)),
                    (
                        "Recalibrated, cross-fitted",
                        lambda name, ev=recalibrated: _lookup(ev, name),
                    ),
                ],
                extra=extra_b,
            )
        at_ref = f" at day {ref_h}" if survival and ref_h is not None else ""
        body += _figure_html(
            self.before_recalibration_figure,
            f"Calibration before recalibration (original model){at_ref}.",
        )
        body += _figure_html(
            self.recalibrated_figures.get("calibration"),
            f"Calibration after recalibration, cross-fitted{at_ref}.",
        )
        return body

    def section_reproduce(self) -> str:
        p = self.provenance
        created = p.created.strftime("%Y-%m-%d %H:%M UTC")
        rows = [
            ("validation specification hash", _code(p.spec_hash)),
            ("model specification hash", _code(self.model.provenance.spec_hash)),
            ("database", self.database),
            ("seed (bootstrap)", _e(p.seed)),
            ("created", _e(created)),
        ]
        recalibration = self.result.recalibration
        if recalibration is not None:
            rows.append(("recalibration seed", _e(recalibration.provenance.seed)))
        body = _p(
            "To reproduce the validation, load the same model and run "
            "<code>prognos.validate</code> on the same database with the cohorts below and the "
            "same seed"
            + (", then <code>prognos.recalibrate</code>" if recalibration is not None else "")
            + "."
        )
        body += _table(("", ""), rows)
        body += _software(p)
        body += _p("The problem as applied here, as JSON:")
        body += "<pre>" + _e(to_json(self.problem, kind="problem")) + "</pre>"
        return body

    # Checklist --------------------------------------------------------------------------

    def item(self, number: str) -> tuple[Status, str]:
        method: Callable[[], tuple[Status, str]] | None = getattr(self, f"item_{number}", None)
        if method is None:
            return "open", ""
        return method()

    def item_1(self) -> tuple[Status, str]:
        return "partly", _p(
            f"This run evaluated the performance of an existing model for predicting "
            f"{_cohort(self.problem.outcome)} among {_cohort(self.problem.target)}, "
            f"{_time_at_risk(self.problem)}, on {self.database}. The authors write the title."
        )

    def item_4(self) -> tuple[Status, str]:
        kind = "an external validation" if self.external else "a validation that is not external"
        return "partly", _p(
            f"This run is {kind} of an existing model"
            + (" with its recalibration" if self.shared.recalibration_method else "")
            + ". The authors state the objectives."
        )

    def item_5a(self) -> tuple[Status, str]:
        facts = self.development
        developed = (
            "The model was built from published coefficients; its development data are "
            "described where it was published."
            if facts.from_coefficients
            else f"Development data: {_source_text(facts.source)}"
        )
        return "partly", _p(
            f"Evaluation data: {_source_text(self.source)} {developed} The rationale and the "
            "representativeness of the data are for the authors."
        )

    def item_5b(self) -> tuple[Status, str]:
        release = (
            f" The database's source release date is {_e(self.source.source_release_date)}."
            if self.source is not None and self.source.source_release_date is not None
            else ""
        )
        return "partly", _p(
            f"{_study_period_sentence(self.problem)}{release} The dates of accrual and of "
            "the end of follow-up are for the authors."
        )

    def item_6a(self) -> tuple[Status, str]:
        return "partly", _p(
            f"One database ({self.database}). The setting, and the number and location of "
            "centres, are for the authors."
        )

    def item_6b(self) -> tuple[Status, str]:
        return "filled", _ul(_rules(self.problem, outcome_type=self.model.outcome_type)) + _p(
            "The rules are the model's, applied to this database's cohorts, in this order; "
            'the <a href="#population">population</a> counts what each removed. No sample '
            "was drawn."
        )

    def item_7(self) -> tuple[Status, str]:
        steps = [_code(repr(step)) for step in self.model.preprocessing]
        if steps:
            prepared = (
                "The model's preprocessing, replayed with the state fitted in development: "
                + ", ".join(steps)
                + "."
            )
        else:
            prepared = "The model has no preprocessing: its covariates are used as extracted."
        if self.no_development:
            prepared += (
                " How the data were prepared when the model was developed is for the authors."
            )
        body = _p(
            prepared + ' The <a href="#diagnostics">design diagnostics</a> check the data here. '
            "Whether quality checks were similar across sociodemographic groups is for the "
            "authors."
        )
        return "partly", body

    def item_8a(self) -> tuple[Status, str]:
        if self.model.outcome_type == "survival":
            horizons = ", ".join(str(h) for h in _horizons_of(self.main))
            horizon_note = f" by days at risk ({horizons})" if horizons else ""
            return "partly", _p(
                f"Outcome: time-to-event entry into {_cohort(self.problem.outcome)} within the "
                f"time-at-risk, {_time_at_risk(self.problem)}, with right-censoring at the end "
                f"of observation{horizon_note}. How the outcome cohort was defined here, and "
                "whether it matches the definition in development, are for the authors."
            )
        return "partly", _p(
            f"Outcome: entry into {_cohort(self.problem.outcome)} within the time-at-risk, "
            f"{_time_at_risk(self.problem)}, as a binary outcome. How the outcome cohort was "
            "defined here, and whether it matches the definition in development, are for the "
            "authors."
        )

    def item_9b(self) -> tuple[Status, str]:
        return "filled", _p(
            "The covariates are the model's, each defined by its analysis and window of days "
            "relative to the index date, read from coded records with no assessor. The "
            '<a href="#coverage">covariate coverage</a> lists how each appears here.'
        )

    def item_10(self) -> tuple[Status, str]:
        body = _p(
            f"Every eligible entry in the database: {_count(self.shared.n)} entries, "
            f"{_count(self.shared.n_outcomes)} with the outcome."
        )
        checks = [
            c
            for c in self.shared.diagnostics.to_pylist()
            if c["check_id"].startswith("sample_size.")
        ]
        if checks:
            body += _p("The sample-size checks of the design diagnostics:")
            body += _checks_table(checks, self.m)
        body += _p("Whether this size is sufficient for the research question is for the authors.")
        return "partly", body

    def item_11(self) -> tuple[Status, str]:
        fill_how = (
            "filled in using fixed fallback defaults defined on the model"
            if self.model.defaults
            else "filled in by the model's preprocessing"
        )
        absent = (
            "A covariate the model uses that nobody here has is zero for everyone, or, for a "
            f"value whose absence does not mean zero, {fill_how} "
            "(see the coverage)."
        )
        body = (
            f"In this evaluation, covariates are read from coded records. "
            f"{_covariate_kinds(self.model)} {absent} The follow-up rule "
            f"{_code(self.problem.incomplete_follow_up)} says how entries not observed for the "
            "whole time-at-risk were handled."
        )
        if self.no_development:
            return "partly", _p(
                body + " How missing data were handled when the model was developed is for "
                "the authors."
            )
        return "filled", _p(body)

    def item_12d(self) -> tuple[Status, str]:
        return "filled", _p("Not examined: the model was evaluated on one database.")

    def item_12e(self) -> tuple[Status, str]:
        level = self.main.confidence_level
        if self.model.outcome_type == "survival":
            return "partly", _p(
                "Discrimination: Harrell's C-index, Uno's C-index and censoring-weighted "
                "time-dependent AUC at each horizon. Overall accuracy: integrated Brier score "
                "and Brier score and scaled Brier score at each horizon. Calibration: "
                "calibration-in-the-large, complementary log-log calibration intercept and slope, "
                "observed / expected ratio, integrated calibration index with E50 and E90 from a "
                "censoring-weighted loess curve, and Kaplan-Meier observed against predicted risk "
                "by group of predicted risk. Clinical utility: censoring-weighted net benefit on a "
                "fixed grid of thresholds. Plots: calibration, ROC, decision curve, risk "
                "distribution and "
                f"subgroups. Intervals: {level:.0%} percentile bootstrap intervals. The rationale "
                "is for the authors."
            )
        return "partly", _p(
            "Discrimination: AUROC and AUPRC (average precision). Overall accuracy: Brier score "
            "and scaled Brier score. Calibration: calibration-in-the-large, calibration "
            "intercept and slope, observed / expected ratio, integrated calibration index with "
            "E50 and E90, and observed against predicted risk by group of predicted risk. "
            "Clinical utility: net benefit on a fixed grid of thresholds. Plots: calibration, "
            "ROC, precision-recall, decision curve, risk distribution and subgroups. "
            f"Intervals: {level:.0%} percentile bootstrap intervals. The rationale is for the "
            "authors."
        )

    def item_12f(self) -> tuple[Status, str]:
        method = self.shared.recalibration_method
        if method is None:
            return "filled", _p("No model updating: the model was evaluated as it was received.")
        if self.shared.recalibration_parameters is None:
            return "filled", _p(
                f"A recalibration with the method {_code(method)} was fitted on this database; "
                "its parameters and performance are withheld, because they would give back "
                'outcome counts that may not be shown (see <a href="#recalibration">'
                "recalibration</a>)."
            )
        return "filled", _p(
            f"The model was recalibrated with the method {_code(method)} on this database; its "
            'performance was estimated by cross-fitting (see <a href="#recalibration">'
            "recalibration</a>)."
        )

    def item_12g(self) -> tuple[Status, str]:
        received = (
            "the published coefficients as entered"
            if self.development.from_coefficients
            else "the model as received"
        )
        replay = ", after replaying its fitted preprocessing" if self.model.preprocessing else ""
        return "filled", _p(
            f"Predictions were calculated by prognos {_e(self.provenance.prognos_version)} "
            f"from {received} (specification hash "
            f"{_code(self.model.provenance.spec_hash)}){replay}."
        )

    def item_13(self) -> tuple[Status, str]:
        if self.no_development:
            return "open", _p(
                "This evaluation applied no class imbalance method. Whether one was used when "
                "the model was developed, and how the model or its predictions were "
                "recalibrated afterwards, is not known to the run and is for the authors."
            )
        return "filled", _p(
            "No class imbalance method was used, in the development or in this evaluation."
        )

    def item_14(self) -> tuple[Status, str]:
        developed = (
            " Whether the model's development addressed fairness is for the authors."
            if self.no_development
            else ""
        )
        return "partly", _p(
            "This evaluation applied no method to address fairness. Performance by subgroup "
            f"is reported under performance where it may be shown.{developed} Any other "
            "approach is for the authors."
        )

    def item_16(self) -> tuple[Status, str]:
        place = (
            "a different database from the one the model was developed on"
            if self.external
            else "the database the model was developed on (not external)"
        )
        if self.development.from_coefficients:
            place = "a database; the model was built from published coefficients"
        elif self.no_development:
            place = "a database; the model records no development data"
        return "partly", _p(
            f"The evaluation data come from {place}. The time-at-risk, covariates and "
            "population rules are the model's; the target and outcome are this database's "
            "cohorts. " + _coverage_sentence(self.coverage) + " Differences in healthcare "
            "setting and in the definitions of the cohorts are for the authors."
        )

    def item_18f(self) -> tuple[Status, str]:
        return "partly", _p(
            f"The validation was run with prognos {_e(self.provenance.prognos_version)} "
            f"(specification hash {_code(self.provenance.spec_hash)}); see how to reproduce. "
            "Where the code is available is for the authors."
        )

    def item_20a(self) -> tuple[Status, str]:
        return "filled", _p(
            'The <a href="#population">population</a> gives the flow of entries from the '
            f"target cohort: {_count(self.shared.n)} entries in the end, "
            f"{_count(self.shared.n_outcomes)} with the outcome."
        )

    def item_20b(self) -> tuple[Status, str]:
        return "partly", _p(
            f"Evaluation population: {_count(self.shared.n)} entries, "
            f"{_count(self.shared.n_outcomes)} with the outcome. Characteristics, key dates, "
            "treatments and differences across demographic groups are for the authors."
        )

    def item_20c(self) -> tuple[Status, str]:
        if self.no_development:
            built = (
                "was built from published coefficients"
                if self.development.from_coefficients
                else "records no development data"
            )
            return "partly", _p(
                f"The model {built}, so prognos has no "
                "development distribution to compare with; the covariate coverage gives each "
                "covariate's distribution here. The comparison is for the authors."
            )
        return "partly", _p(
            'The <a href="#coverage">covariate coverage</a> compares each covariate the model '
            "uses with its development mean, where both may be shown. Demographics and the "
            "outcome beyond that are for the authors."
        )

    def item_21(self) -> tuple[Status, str]:
        rows = [
            (
                _e(_EVALUATION_LABELS.get(label, label)),
                _count(evaluation.n),
                _count(evaluation.n_outcomes),
            )
            for label, evaluation in self.shared.evaluations.items()
        ]
        return "filled", _table(("analysis", "entries", "with the outcome"), rows, numeric=(1, 2))

    def item_23a(self) -> tuple[Status, str]:
        if self.main_shown is None:
            return "filled", self._hidden_note()
        if self.model.outcome_type == "survival":
            uno = _lookup(self.main, "c_index_uno")
            return "filled", _p(
                f"Uno's C-index {_metric_cell(uno)}; the other estimates, with intervals, and the "
                'plots are under <a href="#performance">performance</a>.'
            )
        auroc = _lookup(self.main, "auroc")
        return "filled", _p(
            f"AUROC {_metric_cell(auroc)}; the other estimates, with intervals, and the plots "
            'are under <a href="#performance">performance</a>.'
        )

    def item_23b(self) -> tuple[Status, str]:
        return "filled", _p("Not examined: one database.")

    def item_24(self) -> tuple[Status, str]:
        if self.shared.recalibration_method is None:
            return "filled", _p("No model updating.")
        if self.shared.recalibration_parameters is None:
            return "filled", _p(
                "A recalibration was fitted, but the updated model and its performance are "
                "withheld with the outcome counts (see "
                '<a href="#recalibration">recalibration</a>).'
            )
        return "filled", _p(
            'The updated model and its cross-fitted performance are under <a href="'
            '#recalibration">recalibration</a>.'
        )

    def item_26(self) -> tuple[Status, str]:
        return "open", _p(
            "The design diagnostics and the covariate coverage list what the data say about "
            "sample size, follow-up and covariates that are missing here."
        )

    def checklist(self) -> tuple[str, dict[Status, int]]:
        parts = []
        tally: dict[Status, int] = {"filled": 0, "partly": 0, "open": 0}
        development_only = []
        for section, items in TRIPOD_AI:
            shown = [item for item in items if "E" in item[3]]
            development_only += [item[0] for item in items if "E" not in item[3]]
            if not shown:
                continue
            parts.append(f'<section><h3 id="{_e(_slug(section))}">{_e(section)}</h3>')
            for number, topic, text, kind in shown:
                status, body = self.item(number)
                tally[status] += 1
                parts.append(
                    f'<section class="item" id="item-{number}">'
                    f'<h3><span class="num">{number}</span> {_e(topic)}</h3>'
                    f'<p class="item-text">{_e(text)} ({_e(kind)})</p>'
                    f'<p class="status status-{status}">{_STATUS_TEXT[status]}</p>'
                    f"{body}</section>"
                )
            parts.append("</section>")
        intro = _p(
            f"Organised by the TRIPOD+AI checklist: {_e(_CITATION)} This report evaluates an "
            f"existing model, so it lists the {sum(tally.values())} items that apply to an "
            f"evaluation (marked E): {tally['filled']} are filled in from the run, "
            f"{tally['partly']} partly, and {tally['open']} are for the authors. The items for "
            f"development only ({', '.join(development_only)}) belong to the model's "
            "development report. Item texts are quoted from the checklist."
        )
        return intro + "".join(parts), tally

    # Whole page -------------------------------------------------------------------------

    def render(self) -> str:
        sections: list[tuple[str, str, str]] = [
            ("validated", "What was validated", self.section_validated()),
            ("population", "Population", self.section_population()),
            ("diagnostics", "Design diagnostics", self.section_diagnostics()),
            ("coverage", "Covariate coverage", self.section_coverage()),
            ("performance", "Performance", self.section_performance()),
        ]
        if self.shared.recalibration_method is not None:
            sections.append(("recalibration", "Recalibration", self.section_recalibration()))
        checklist, _ = self.checklist()
        sections.append(("checklist", "TRIPOD+AI checklist", checklist))
        sections.append(("reproduce", "How to reproduce", self.section_reproduce()))
        created = self.provenance.created.strftime("%Y-%m-%d %H:%M UTC")
        header = (
            f"<header><h1>{self.title}</h1>"
            f'<p class="meta">Validation report written by prognos '
            f"{_e(self.provenance.prognos_version)}. Result created {_e(created)}; seed "
            f"{_e(self.provenance.seed)}; specification hash "
            f"{_code(self.provenance.spec_hash)}.</p>"
            + ("" if self.external else self._external_text())
            + f"<p>{_suppression_text(self.m)} Nothing in this report is about one person.</p>"
            + "<nav><ul>"
            + "".join(f'<li><a href="#{key}">{_e(name)}</a></li>' for key, name, _ in sections)
            + "</ul></nav></header>"
        )
        body = "".join(
            f'<section id="{key}"><h2>{_e(name)}</h2>{html_}</section>'
            for key, name, html_ in sections
        )
        return _page(self.title, header + body)
