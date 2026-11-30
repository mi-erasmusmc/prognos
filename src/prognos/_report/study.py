"""Self-contained HTML report for a study result."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from prognos._errors import MissingDependencyError
from prognos._evaluation import MetricValue
from prognos._export import (
    ShareableDevelopment,
    ShareableEvaluation,
    ShareableValidation,
    shareable_development,
    shareable_validation,
)
from prognos._plots import ForestRow, plot_forest
from prognos._provenance import prognos_version
from prognos._report.html import (
    _EVALUATION_LABELS,
    _NO_MATPLOTLIB,
    _check_min_cell_count,
    _checked,
    _checks_table,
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
    _metric_cell,
    _metrics_table,
    _p,
    _page,
    _plain_number,
    _png,
    _suppression_text,
    _survival_metrics_table,
    _table,
)
from prognos._report.validation import _coverage_sentence, _named_apart

if TYPE_CHECKING:
    import pyarrow as pa

    from prognos._analysis import DevelopmentResult, StudyResult
    from prognos._validation import ValidationResult


def render_study_report(result: StudyResult, *, min_cell_count: int | None = None) -> str:
    """Render a self-contained HTML report string for a study result."""
    effective = result._min_cell_count if min_cell_count is None else min_cell_count
    return _StudyReport(result, _check_min_cell_count(effective)).render()


def write_study_report(
    result: StudyResult, path: str | os.PathLike[str], *, min_cell_count: int | None = None
) -> None:
    """Write a self-contained HTML report of every result of a study.

    Called by ``StudyResult.report``, for a result of ``run`` (one database) or of
    ``collect`` (many). Every number comes from
    `shareable_development` and
    `shareable_validation` with ``min_cell_count``. A collected
    result holds what the sites' exports showed: it is reported as exported when
    ``min_cell_count`` is at or below the minimum each item was exported with, and
    refused above it, because the counts a larger minimum would need are not in the
    files.

    Args:
        result: The study result to report.
        path: The file to write. An existing file is replaced.
        min_cell_count: The smallest count the report may show. Defaults to the
            study's own minimum cell count.

    Raises:
        SpecError: If ``min_cell_count`` is not a whole number or is negative.
        DataError: If the folder that should hold the file cannot be created, or if
            ``min_cell_count`` is larger than the minimum an item of a collected
            result was exported with.
    """
    effective = result._min_cell_count if min_cell_count is None else min_cell_count
    report = _StudyReport(result, _checked(effective, path))
    Path(path).write_text(report.render(), encoding="utf-8")


@dataclass(frozen=True, slots=True)
class _StudyItem:
    """One finished development or validation of a study, with what may be shown of it."""

    anchor: str
    kind: Literal["development", "validation"]
    name: str
    database: str
    main: ShareableEvaluation | None
    main_label: str
    same_source: bool
    development: DevelopmentResult | None = None
    validation: ValidationResult | None = None
    developed: ShareableDevelopment | None = None
    validated: ShareableValidation | None = None

    @property
    def recalibrated(self) -> ShareableEvaluation | None:
        if self.validated is None:
            return None
        return self.validated.evaluations.get("recalibrated")

    @property
    def shown(self) -> bool:
        return self.main is not None and self.main.n_outcomes is not None


def _study_metric(evaluation: ShareableEvaluation | None, slot: str) -> MetricValue | None:
    if evaluation is None:
        return None
    if evaluation.outcome_type == "survival":
        if slot == "discrimination":
            return _lookup(evaluation, "c_index_uno")
        return _lookup(evaluation, slot, horizon=_last_horizon_of(evaluation))
    metric = "auroc" if slot == "discrimination" else slot
    return _lookup(evaluation, metric)


def _main_slots(items: Sequence[_StudyItem]) -> tuple[tuple[str, str, float | None], ...]:
    kinds = {item.main.outcome_type for item in items if item.main is not None}
    if kinds == {"survival"}:
        disc = "Uno's C-index"
    elif kinds == {"binary", "survival"}:
        disc = "Discrimination (AUROC / Uno's C)"
    else:
        disc = "AUROC"
    return (
        ("discrimination", disc, 0.5),
        ("brier", "Brier score", None),
        ("calibration_slope", "Calibration slope", 1.0),
        ("observed_expected_ratio", "Observed / expected ratio", 1.0),
    )


class _StudyReport:
    """Builds the HTML of the report of a study, from run or from collect."""

    def __init__(self, result: StudyResult, min_cell_count: int) -> None:
        self.result = result
        self.m = min_cell_count
        self.items: list[_StudyItem] = []
        for k, development in enumerate(result.developments, start=1):
            developed = shareable_development(development, min_cell_count=min_cell_count)
            label = "test" if "test" in developed.evaluations else "cv"
            source = development.provenance.source
            self.items.append(
                _StudyItem(
                    anchor=f"development-{k}",
                    kind="development",
                    name=development.analysis.name or development.provenance.spec_hash[:12],
                    database="" if source is None else source.name,
                    main=developed.evaluations.get(label),
                    main_label=label,
                    same_source=True,
                    development=development,
                    developed=developed,
                )
            )
        for k, validation in enumerate(result.validations, start=1):
            validated = shareable_validation(validation, min_cell_count=min_cell_count)
            source = validation.provenance.source
            self.items.append(
                _StudyItem(
                    anchor=f"validation-{k}",
                    kind="validation",
                    name=validation._name or validation.provenance.spec_hash[:12],
                    database="" if source is None else source.name,
                    main=validated.evaluations.get("validation"),
                    main_label="validation",
                    same_source=validation.same_source_as_development,
                    validation=validation,
                    validated=validated,
                )
            )
        self.main_slots = _main_slots(self.items)
        self.databases = sorted({item.database for item in self.items} | self._failed_databases())
        self.forest, self.forest_note = self._forest()
        self.calibration: dict[str, str] = {}
        self.calibration_note: str | None = None
        for item in self.items:
            ref_h = (
                None if item.validated is None else item.validated.recalibration_reference_horizon
            )
            for key, evaluation, fig_horizon in (
                (item.anchor, item.main, None),
                (f"{item.anchor}-r", item.recalibrated, ref_h),
            ):
                figures, note = _figures_of(evaluation, ["calibration"], horizon=fig_horizon)
                if note:
                    self.calibration_note = note
                if "calibration" in figures:
                    self.calibration[key] = figures["calibration"]

    def _failed_databases(self) -> set[str]:
        return {str(d) for d in self.result.failures.column("database").to_pylist() if d}

    # Overview ---------------------------------------------------------------------------

    def _kind_text(self, item: _StudyItem) -> str:
        if item.kind == "development":
            return f"development, {_EVALUATION_LABELS[item.main_label].lower()}"
        return "validation" if not item.same_source else "validation, <strong>not external</strong>"

    def overview(self) -> str:
        rows: list[tuple[str, ...]] = []
        for item in self.items:
            main = item.main
            rows.append(
                (
                    f'<a href="#{item.anchor}">{_e(item.name)}</a>',
                    _e(item.database),
                    self._kind_text(item),
                    _count(None if main is None else main.n),
                    _count(None if main is None else main.n_outcomes),
                    *(_metric_cell(_study_metric(main, slot)) for slot, _, _ in self.main_slots),
                )
            )
            recalibrated = item.recalibrated
            if recalibrated is not None:
                rows.append(
                    (
                        f'<a href="#{item.anchor}">{_e(item.name)}</a>',
                        _e(item.database),
                        "recalibrated, cross-fitted",
                        _count(recalibrated.n),
                        _count(recalibrated.n_outcomes),
                        *(
                            _metric_cell(_study_metric(recalibrated, slot))
                            for slot, _, _ in self.main_slots
                        ),
                    )
                )
        if not rows:
            return _p("No development or validation finished.")
        not_external = [
            item for item in self.items if item.kind == "validation" and item.same_source
        ]
        has_survival = any(
            item.main is not None and item.main.outcome_type == "survival" for item in self.items
        )
        survival_note = (
            " For survival models, Brier score, calibration slope and observed / expected ratio "
            "are at each analysis's last evaluated horizon."
            if has_survival
            else ""
        )
        body = _p(
            "Each finished development and validation by database, with its main metrics and "
            "their bootstrap intervals: for a development on its test set (on the "
            "cross-validated rows when no test set was held out), for a validation on every "
            "entry of the database. A metric shown as suppressed depends on outcome counts "
            f"that may not be shown.{survival_note}"
        )
        if not_external:
            body += _p(
                f"{len(not_external)} validation{'s are' if len(not_external) != 1 else ' is'} "
                "on the database the model was developed on, marked not external: the same "
                "people are likely behind the development and the validation, so it does not "
                "show how the model transports. Open squares mark them in the plots."
            )
        body += _table(
            (
                "analysis",
                "database",
                "kind",
                "entries",
                "with the outcome",
                *(heading for _, heading, _ in self.main_slots),
            ),
            rows,
            numeric=(3, 4),
        )
        if self.forest_note or self.calibration_note:
            note = self.forest_note or self.calibration_note
            body += _p(f'<span class="note">{note}</span>')
        for slot, heading, _ in self.main_slots:
            body += _figure_html(
                self.forest.get(slot),
                f"{heading} with its interval, by analysis and database.",
            )
        return body

    def _forest(self) -> tuple[dict[str, str], str | None]:
        if not self.items:
            return {}, None
        figures: dict[str, str] = {}
        apart = any(item.kind == "validation" and item.same_source for item in self.items)
        for slot, heading, reference in self.main_slots:
            rows = []
            for item in self.items:
                value = _study_metric(item.main, slot)
                suffix = ", not external" if item.kind == "validation" and item.same_source else ""
                rows.append(
                    ForestRow(
                        label=f"{item.name}, {item.database}{suffix}",
                        value=None if value is None else value.value,
                        lower=None if value is None else value.lower,
                        upper=None if value is None else value.upper,
                        hollow=item.kind == "validation" and item.same_source,
                        reason=None if value is None else value.reason,
                    )
                )
            try:
                figure = plot_forest(
                    rows,
                    title=f"{heading} by analysis and database",
                    axis=heading,
                    reference=reference,
                    note="Open squares: validations on the development database (not external)."
                    if apart
                    else None,
                )
            except MissingDependencyError:
                return {}, _NO_MATPLOTLIB
            figures[slot] = _png(figure)
        return figures, None

    def failures(self) -> str:
        table = self.result.failures
        if table.num_rows == 0:
            return _p("None: every development and validation finished.")
        rows = [
            (_e(r["analysis"]), _e(r["database"]), _e(r["kind"]), _e(r["stage"]), _e(r["error"]))
            for r in table.to_pylist()
        ]
        return _table(("analysis", "database", "kind", "stage", "error"), rows) + _p(
            '<span class="note">Error messages are left out, as in an export: a message can '
            "hold schema names or values from the database. The site that ran the study has "
            "them in <code>StudyResult.failures</code>.</span>"
        )

    # Items ------------------------------------------------------------------------------

    def _attrition_summary(self, attrition: pa.Table) -> str:
        rows = attrition.to_pylist()
        if not rows:
            return ""
        first, last = rows[0], rows[-1]
        return (
            f"The population went from {_count(first['entries'])} entries "
            f"({_count(first['persons'])} people) in the target cohort to "
            f"{_count(last['entries'])} entries ({_count(last['persons'])} people) after "
            f"{len(rows) - 1} step{'s' if len(rows) != 2 else ''}."
        )

    def development_section(self, item: _StudyItem) -> str:
        assert item.development is not None and item.developed is not None
        result, shared = item.development, item.developed
        body = _p(
            f"Development of {_e(item.name)} on {_e(item.database)}. Model: "
            f"{_code(repr(result.model.estimator))}; specification hash "
            f"{_code(result.provenance.spec_hash)}."
        )
        body += _p(
            f"{self._attrition_summary(shared.attrition)} Population: {_count(shared.n)} "
            f"entries, {_count(shared.n_outcomes)} with the outcome."
        )
        sizes = [
            (_e(_EVALUATION_LABELS.get(label, label)), _count(e.n), _count(e.n_outcomes))
            for label, e in shared.evaluations.items()
        ]
        if sizes:
            body += _table(("rows", "entries", "with the outcome"), sizes, numeric=(1, 2))
        body += self._diagnostics(shared.diagnostics)
        body += self._performance(item, item.main_label)
        return body

    def validation_section(self, item: _StudyItem) -> str:
        assert item.validation is not None and item.validated is not None
        result, shared = item.validation, item.validated
        developed = result.model.development.source
        where = (
            f"developed on {_e(developed.name)}"
            if developed is not None
            else "with no recorded development database"
        )
        body = _p(
            f"Validation of the model {_code(result.model.provenance.spec_hash[:12])} ({where}) "
            f"on {_e(item.database)}."
        )
        if item.same_source:
            body += (
                '<p class="flag"><strong>Not external:</strong> the model was developed on this '
                "database.</p>"
            )
        body += _p(
            f"{self._attrition_summary(shared.attrition)} Population: {_count(shared.n)} "
            f"entries, {_count(shared.n_outcomes)} with the outcome."
        )
        body += _p(
            "Covariate coverage: "
            + _coverage_sentence(shared.coverage)
            + _named_apart(shared.coverage, 5)
        )
        body += self._diagnostics(shared.diagnostics)
        body += self._performance(item, "validation")
        method = shared.recalibration_method
        if method is not None:
            parameters = shared.recalibration_parameters
            ref_h = shared.recalibration_reference_horizon
            at_day = (
                f" (at day {ref_h})"
                if result.model.outcome_type == "survival" and ref_h is not None
                else ""
            )
            if parameters is None:
                body += _p(
                    f"Recalibration (method {_code(method)}{at_day}): withheld, with the outcome "
                    "counts."
                )
            else:
                fitted = ", ".join(
                    f"{_e(name)} {_plain_number(value)}" for name, value in parameters.items()
                )
                body += _p(
                    f"Recalibration (method {_code(method)}{at_day}): {fitted}. Its performance is "
                    "cross-fitted: each person's recalibrated risk comes from an adjustment "
                    "fitted without them, so it estimates performance on new people here."
                )
                body += _figure_html(
                    self.calibration.get(f"{item.anchor}-r"),
                    f"Calibration after recalibration, cross-fitted{at_day}.",
                )
        return body

    def _diagnostics(self, diagnostics: pa.Table) -> str:
        """The design diagnostics that warn or fail, as the item's own report shows them.

        ``diagnostics`` comes from ``shareable_development`` or ``shareable_validation``,
        so a message or value that could give back a small count is already left out.
        Such checks (``covariates.index_day`` among them) must reach the coordinator,
        who reads this report rather than each item's.
        """
        flagged = [c for c in diagnostics.to_pylist() if c["status"] in ("warn", "fail")]
        if not flagged:
            return _p("Design diagnostics: none warns or fails.")
        return _p(
            f"Design diagnostics that warn or fail ({len(flagged)} of {diagnostics.num_rows}; "
            "the item's own report lists them all):"
        ) + _checks_table(flagged, self.m)

    def _performance(self, item: _StudyItem, label: str) -> str:
        main = item.main
        if main is None:
            return _p('<span class="note">No evaluation to show.</span>')
        if main.n_outcomes is None:
            return _p(
                f'<span class="note">Performance is left out: fewer than {self.m} entries '
                "with or without the outcome somewhere in it, or a number that would give "
                "such a count back, so every number that depends on outcomes is "
                "withheld.</span>"
            )
        if main.outcome_type == "survival":
            horizons = _horizons_of(main)
            columns_s: list[tuple[str, Callable[[str, int | None], MetricValue | None]]] = [
                (
                    _EVALUATION_LABELS.get(label, label),
                    lambda name, horizon, ev=main: _lookup(ev, name, horizon=horizon),
                )
            ]
            recalibrated = item.recalibrated
            if recalibrated is not None:
                columns_s.append(
                    (
                        _EVALUATION_LABELS["recalibrated"],
                        lambda name, horizon, ev=recalibrated: _lookup(ev, name, horizon=horizon),
                    )
                )
            tables_s = [main.metrics] + ([recalibrated.metrics] if recalibrated is not None else [])
            extra_s, extra_h = _extra_survival_metrics(tables_s)
            level = main.confidence_level
            body = _p(f"Performance, with {level:.0%} bootstrap intervals:")
            body += _survival_metrics_table(
                columns_s, horizons, extra_scalar=extra_s, extra_horizon=extra_h
            )
        else:
            columns: list[tuple[str, Callable[[str], MetricValue | None]]] = [
                (
                    _EVALUATION_LABELS.get(label, label),
                    lambda name, ev=main: _lookup(ev, name),
                )
            ]
            recalibrated = item.recalibrated
            if recalibrated is not None:
                columns.append(
                    (
                        _EVALUATION_LABELS["recalibrated"],
                        lambda name, ev=recalibrated: _lookup(ev, name),
                    )
                )
            tables_b = [main.metrics] + ([recalibrated.metrics] if recalibrated is not None else [])
            extra_b = _extra_binary_metrics(tables_b)
            level = main.confidence_level
            body = _p(f"Performance, with {level:.0%} bootstrap intervals:")
            body += _metrics_table(columns, extra=extra_b)
        body += _figure_html(
            self.calibration.get(item.anchor),
            f"Calibration, {_EVALUATION_LABELS.get(label, label).lower()}.",
        )
        return body

    # Whole page -------------------------------------------------------------------------

    def render(self) -> str:
        result = self.result
        title = f"Study {_e(result._name)}"
        developments = [i for i in self.items if i.kind == "development"]
        validations = [i for i in self.items if i.kind == "validation"]
        versions = sorted(
            {i.development.provenance.prognos_version for i in developments if i.development}
            | {i.validation.provenance.prognos_version for i in validations if i.validation}
        )
        count = len(self.databases)
        header = (
            f"<header><h1>{title}</h1>"
            f'<p class="meta">Study report written by prognos {_e(prognos_version())}. '
            f"{len(developments)} development{'s' if len(developments) != 1 else ''} and "
            f"{len(validations)} validation{'s' if len(validations) != 1 else ''} finished, "
            f"{result.failures.num_rows} failed, on {count} database"
            f"{'s' if count != 1 else ''}"
            + (": " + ", ".join(_e(d) for d in self.databases) if self.databases else "")
            + ".</p>"
            f"<p>{_suppression_text(self.m)} The study's own minimum cell count is "
            f"{_e(result._min_cell_count)}; results collected from sites keep what their "
            "exports suppressed. Nothing in this report is about one person.</p>"
        )
        nav = [("overview", "Overview"), ("failures", "Failures")]
        nav += [(i.anchor, f"{i.name}, {i.database}") for i in self.items]
        nav.append(("software", "Software"))
        header += (
            "<nav><ul>"
            + "".join(f'<li><a href="#{key}">{_e(name)}</a></li>' for key, name in nav)
            + "</ul></nav></header>"
        )
        body = f'<section id="overview"><h2>Overview</h2>{self.overview()}</section>'
        body += f'<section id="failures"><h2>Failures</h2>{self.failures()}</section>'
        if developments:
            body += '<section id="developments"><h2>Developments</h2>'
            for item in developments:
                body += (
                    f'<section id="{item.anchor}"><h3>{_e(item.name)}, {_e(item.database)}</h3>'
                    f"{self.development_section(item)}</section>"
                )
            body += "</section>"
        if validations:
            body += '<section id="validations"><h2>Validations</h2>'
            for item in validations:
                body += (
                    f'<section id="{item.anchor}"><h3>{_e(item.name)}, {_e(item.database)}</h3>'
                    f"{self.validation_section(item)}</section>"
                )
            body += "</section>"
        software = _p(
            "prognos versions that produced the results: "
            + (", ".join(_e(v) for v in versions) if versions else "none")
            + ". The per-item reports (<code>DevelopmentResult.report</code> and "
            "<code>ValidationResult.report</code>) give the full TRIPOD+AI checklist and the "
            "specification of each."
        )
        body += f'<section id="software"><h2>Software</h2>{software}</section>'
        return _page(title, header + body)
