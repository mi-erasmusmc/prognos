"""Self-contained HTML report for a development result."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from prognos._coefficients import is_from_coefficients
from prognos._errors import DataError, SpecError
from prognos._evaluation import MetricValue
from prognos._export import ShareableEvaluation, shareable_development
from prognos._report.html import (
    _CITATION,
    _FIGURES,
    _LABEL_TEXT,
    _STATUS_TEXT,
    _SURVIVAL_FIGURES,
    TRIPOD_AI,
    Status,
    _analysis_labels,
    _calibration_table,
    _check_min_cell_count,
    _checked,
    _checks_table,
    _code,
    _cohort,
    _count,
    _covariate_kinds,
    _days,
    _e,
    _extra_binary_metrics,
    _extra_survival_metrics,
    _figures_of,
    _horizons_of,
    _lookup,
    _metric_cell,
    _metrics_table,
    _natural,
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
    _tuning_score_text,
    _ul,
)
from prognos.preprocessing import (
    Impute,
    LogTransform,
    Normalize,
    PresenceIndicators,
    QuantileSplines,
    RemoveRareCovariates,
    RemoveRedundantCovariates,
    ScreenedInteractions,
)

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray

    from prognos._analysis import DevelopmentResult
    from prognos._model import Model


def render_report(result: DevelopmentResult, *, min_cell_count: int = 5) -> str:
    """Render one self-contained HTML report string with small-cell suppression."""
    return _Report(result, _check_min_cell_count(min_cell_count)).render()


def write_report(
    result: DevelopmentResult, path: str | os.PathLike[str], *, min_cell_count: int = 5
) -> None:
    """Write one self-contained HTML file. Counts below ``min_cell_count`` are suppressed.

    Args:
        result: The development result to report.
        path: The file to write. An existing file is replaced.
        min_cell_count: The smallest count the report may show, directly or by
            arithmetic on the numbers it shows.

    Raises:
        SpecError: If ``min_cell_count`` is not a whole number or is negative.
        DataError: If the folder that should hold the file cannot be created.
    """
    report = _Report(result, _checked(min_cell_count, path))
    Path(path).write_text(report.render(), encoding="utf-8")


def _population(result: DevelopmentResult) -> pa.Table | None:
    """The development population, or ``None`` on a result without patient-level data."""
    try:
        return result.data.population
    except DataError:
        return None


def _covariate_names(model: Model) -> dict[int, str]:
    """Return display names for every input and feature covariate id on ``model``."""
    reference = model._input_reference
    names: dict[int, str] = {
        int(cid): str(cname)
        for cid, cname in zip(
            reference.column("covariate_id").to_pylist(),
            reference.column("name").to_pylist(),
            strict=True,
        )
        if cid is not None
    }
    feat_ref = model._feature_reference
    for cid, cname in zip(
        feat_ref.column("covariate_id").to_pylist(),
        feat_ref.column("name").to_pylist(),
        strict=True,
    ):
        if cid is not None:
            names.setdefault(int(cid), str(cname))
    return names


def _recipe_text(steps: Sequence[tuple[Any, ...]]) -> str:
    """Format a sequence of per-covariate preprocessing operations as plain text."""
    parts = []
    for step in steps:
        if step[0] == "scale":
            parts.append(f"divide by {_plain_number(step[1])}")
        elif step[0] == "log1p":
            parts.append("sign(x) * log(1 + |x|)")
        elif step[0] == "fill":
            parts.append(f"when not recorded, use {_plain_number(step[1])}")
        else:
            median, iqr = _plain_number(step[1]), _plain_number(step[2])
            mmz = bool(step[3]) if len(step) > 3 else False
            if mmz:
                parts.append(
                    f"z = (x - {median}) / {iqr}, and the covariate is "
                    "z / sqrt(1 + (z / 3)^2) (when not recorded, x = 0)"
                )
            else:
                parts.append(
                    f"when a value is stored (recorded or filled in): "
                    f"z = (x - {median}) / {iqr}, and the covariate is "
                    "z / sqrt(1 + (z / 3)^2); when no value is stored, the covariate is 0"
                )
    return "; then ".join(parts)


def _format_interaction_text(
    src_a: int,
    recipe_a: str,
    src_b: int,
    recipe_b: str,
    scale: float,
    names: Mapping[int, str],
) -> str:
    """Format an interaction product with its operands' upstream preprocessing recipes."""
    name_a = names.get(src_a, str(src_a))
    name_b = names.get(src_b, str(src_b))
    part_a = f"({name_a}: {recipe_a})" if recipe_a else name_a
    part_b = f"({name_b}: {recipe_b})" if recipe_b else name_b
    prod_text = f"product of {part_a} and {part_b}"
    if scale != 1.0:
        prod_text = f"{_plain_number(scale)} * ({prod_text})"
    return prod_text


def _operand_recipe_text(
    cid: int,
    names: Mapping[int, str],
    operations: Mapping[int, Sequence[tuple[Any, ...]]],
    indicators: Mapping[int, tuple[int, str]],
    splines: Mapping[int, tuple[int, float, float, float, tuple[tuple[Any, ...], ...]]],
    interactions: Mapping[int, tuple[int, str, int, str, float]],
) -> str:
    """Return the plain-text upstream preprocessing recipe of one interaction operand."""
    steps = operations.get(cid, ())
    if cid in indicators:
        source_id, ind_kind = indicators[cid]
        source = names.get(source_id, str(source_id))
        if ind_kind == "present":
            base = f"1 when {source} is non-zero, else 0"
        elif ind_kind == "recorded":
            base = f"1 when {source} has a recorded value, else 0"
        else:
            base = f"1 when {source} has no recorded value, else 0"
        return f"{base}; then {_recipe_text(steps)}" if steps else base
    if cid in splines:
        source_id, lo, hi, center, src_steps = splines[cid]
        source = names.get(source_id, str(source_id))
        bin_text = (
            f"piecewise-linear bin [{_plain_number(lo)}, {_plain_number(hi)}] "
            f"of {source} centred at {_plain_number(center)}"
        )
        parts: list[str] = []
        if src_steps:
            parts.append(_recipe_text(src_steps))
        parts.append(bin_text)
        if steps:
            parts.append(_recipe_text(steps))
        return "; then ".join(parts)
    if cid in interactions:
        src_a, recipe_a, src_b, recipe_b, inter_scale = interactions[cid]
        base = _format_interaction_text(src_a, recipe_a, src_b, recipe_b, inter_scale, names)
        return f"{base}; then {_recipe_text(steps)}" if steps else base
    return _recipe_text(steps)


def _recipes(
    model: Model,
    names: dict[int, str] | None = None,
) -> tuple[
    dict[int, list[tuple[Any, ...]]],
    dict[int, tuple[int, str]],
    dict[int, tuple[int, float, float, float, tuple[tuple[Any, ...], ...]]],
    dict[int, tuple[int, str, int, str, float]],
    list[str],
]:
    """What the fitted preprocessing does to each covariate, in order.

    Returns:
        The operations per covariate id (``("scale", factor)``, ``("robust", median,
        iqr, missing_means_zero)``, ``("log1p",)`` or ``("fill", value)``), the
        ``(source_id, kind)`` of each derived indicator (``"missing"``, ``"present"``, or
        ``"recorded"``), the ``(source_id, lo, hi, center, prior_ops)`` of each spline
        bin, the ``(source_a_id, recipe_a, source_b_id, recipe_b, scale)`` of each
        screened interaction, and the steps that are not built in (described only by
        their specification).
    """
    if names is None:
        names = _covariate_names(model)
    operations: dict[int, list[tuple[Any, ...]]] = {}
    indicators: dict[int, tuple[int, str]] = {}
    splines: dict[int, tuple[int, float, float, float, tuple[tuple[Any, ...], ...]]] = {}
    interactions: dict[int, tuple[int, str, int, str, float]] = {}
    other: list[str] = []
    for spec, fitted in zip(model.preprocessing, model._fitted_steps, strict=True):
        state = fitted.state()
        if isinstance(spec, Normalize) and spec.method == "max":
            for covariate, factor in zip(state["covariate_ids"], state["factors"], strict=True):
                if float(factor) != 1.0:
                    operations.setdefault(int(covariate), []).append(("scale", float(factor)))
        elif isinstance(spec, Normalize):
            mmz_list = state.get("missing_means_zero") or [False] * len(state["covariate_ids"])
            for covariate, median, iqr, mmz in zip(
                state["covariate_ids"],
                state["medians"],
                state["iqrs"],
                mmz_list,
                strict=True,
            ):
                operations.setdefault(int(covariate), []).append(
                    ("robust", float(median), float(iqr), bool(mmz))
                )
        elif isinstance(spec, LogTransform):
            for covariate in state["covariate_ids"]:
                operations.setdefault(int(covariate), []).append(("log1p",))
        elif isinstance(spec, Impute):
            for covariate, value in zip(state["covariate_ids"], state["values"], strict=True):
                operations.setdefault(int(covariate), []).append(("fill", float(value)))
            for row in state["indicators"]:
                ind_cid = int(row["covariate_id"])
                if "name" in row:
                    names.setdefault(ind_cid, str(row["name"]))
                indicators[ind_cid] = (
                    int(row["source_covariate_id"]),
                    "missing",
                )
        elif isinstance(spec, PresenceIndicators):
            for row in state["indicators"]:
                ind_cid = int(row["covariate_id"])
                if "name" in row:
                    names.setdefault(ind_cid, str(row["name"]))
                indicators[ind_cid] = (
                    int(row["source_covariate_id"]),
                    str(row["kind"]),
                )
        elif isinstance(spec, QuantileSplines):
            for entry in state["splines"]:
                source_id = int(entry["covariate_id"])
                prior = tuple(operations.get(source_id, ()))
                edges = entry["edges"]
                center = float(entry["center"])
                for idx, bin_row in enumerate(entry["bins"]):
                    bin_cid = int(bin_row["covariate_id"])
                    if "name" in bin_row:
                        names.setdefault(bin_cid, str(bin_row["name"]))
                    splines[bin_cid] = (
                        source_id,
                        float(edges[idx]),
                        float(edges[idx + 1]),
                        center,
                        prior,
                    )
        elif isinstance(spec, ScreenedInteractions):
            scale = float(state.get("scale", 1.0))
            for row in state["pairs"]:
                inter_cid = int(row["covariate_id"])
                if "name" in row:
                    names.setdefault(inter_cid, str(row["name"]))
                src_a = int(row["source_a_covariate_id"])
                src_b = int(row["source_b_covariate_id"])
                recipe_a = _operand_recipe_text(
                    src_a, names, operations, indicators, splines, interactions
                )
                recipe_b = _operand_recipe_text(
                    src_b, names, operations, indicators, splines, interactions
                )
                interactions[inter_cid] = (src_a, recipe_a, src_b, recipe_b, scale)
        elif not isinstance(spec, RemoveRareCovariates | RemoveRedundantCovariates):
            other.append(repr(spec))
    return operations, indicators, splines, interactions, other


def _coefficient_table(model: Model, importance: pa.Table) -> str:
    """Build the linear-model coefficient and preprocessing recipe table."""
    names = _covariate_names(model)
    operations, indicators, splines, interactions, other = _recipes(model, names)
    rows: list[tuple[str, ...]] = []
    label = _analysis_labels(model)
    for r in importance.to_pylist():
        covariate = int(r["covariate_id"])
        steps = operations.get(covariate, [])
        coefficient = float(r["value"])
        if covariate in indicators:
            source_id, ind_kind = indicators[covariate]
            source = names.get(source_id, str(source_id))
            if ind_kind == "present":
                recipe = f"1 when {_e(source)} is non-zero, else 0"
            elif ind_kind == "recorded":
                recipe = f"1 when {_e(source)} has a recorded value, else 0"
            else:
                recipe = f"1 when {_e(source)} has no recorded value, else 0"
            per_unit = _plain_number(coefficient)
        elif covariate in splines:
            source_id, lo, hi, center, src_steps = splines[covariate]
            source = names.get(source_id, str(source_id))
            bin_text = (
                f"piecewise-linear bin [{_plain_number(lo)}, {_plain_number(hi)}] "
                f"of {source} centred at {_plain_number(center)}"
            )
            parts: list[str] = []
            if src_steps:
                parts.append(_recipe_text(src_steps))
            parts.append(bin_text)
            if steps:
                parts.append(_recipe_text(steps))
            recipe = _e("; then ".join(parts))
            per_unit = '<span class="note">apply the preprocessing</span>'
        elif covariate in interactions:
            src_a, recipe_a, src_b, recipe_b, inter_scale = interactions[covariate]
            prod_text = _format_interaction_text(
                src_a, recipe_a, src_b, recipe_b, inter_scale, names
            )
            parts = [prod_text]
            if steps:
                parts.append(_recipe_text(steps))
            recipe = _e("; then ".join(parts))
            per_unit = '<span class="note">apply the preprocessing</span>'
        elif all(step[0] == "scale" for step in steps):
            recipe = _e(_recipe_text(steps)) if steps else "none"
            factor = math.prod(step[1] for step in steps)
            per_unit = _plain_number(coefficient / factor)
        else:
            recipe = _e(_recipe_text(steps))
            per_unit = '<span class="note">apply the preprocessing</span>'
        rows.append(
            (
                _e(r["name"]),
                _e(label(r["analysis"], r["name"])),
                _e(r["concept_id"]),
                f"{coefficient:.6g}",
                recipe,
                per_unit,
            )
        )
    count = len(rows)
    body = _p(
        f"{count} covariate{'s have' if count != 1 else ' has'} a coefficient other than "
        "zero. The coefficient applies to the covariate after preprocessing. Where the "
        "preprocessing only divides by a factor, the last column is the coefficient per "
        "unit of the covariate as recorded (the coefficient divided by the factor) and can "
        "be used directly; otherwise apply the preprocessing, in the order given, to the "
        "recorded value x and multiply the result by the coefficient."
    )
    body += _table(
        (
            "covariate",
            "analysis",
            "concept id",
            "coefficient",
            "preprocessing of the recorded value x",
            "coefficient per unit as recorded",
        ),
        rows,
        numeric=(3, 5),
    )
    if other:
        body += _p(
            "The preprocessing also has steps that are not built into prognos ("
            + ", ".join(_code(step) for step in other)
            + "); their fitted state is in the saved model directory."
        )
    return body


class _Report:
    """Builds the HTML of one report."""

    def __init__(self, result: DevelopmentResult, min_cell_count: int) -> None:
        self.result = result
        self.m = min_cell_count
        self.analysis = result.analysis
        self.problem = result.analysis.problem
        self.model = result.model
        self.provenance = result.provenance
        self.development = result.model.development
        # Everything below is shown from the shareable tables only.
        self.shared = shareable_development(result, min_cell_count=min_cell_count)
        self.attrition = self.shared.attrition
        self.n = self.shared.n
        self.n_outcomes = self.shared.n_outcomes
        self.evaluations = {k: v for k, v in self.shared.evaluations.items() if k in _LABEL_TEXT}
        self.evaluations_shown = any(e.n_outcomes is not None for e in self.evaluations.values())
        test = self.evaluations.get("test")
        self.test = test
        # Without a test set, the cross-validated rows are the internal validation: the
        # tables and figures of item 23a come from them, labelled as such.
        self.main = test if test is not None else self.evaluations.get("cv")
        self.main_shown = (
            self.main if self.main is not None and self.main.n_outcomes is not None else None
        )
        self.where = (
            "test set"
            if test is not None
            else "cross-validated training rows (no test set was held out)"
        )
        self.population = _population(result)
        self.figures, self.survival_figures, self.figure_note = self._figures()

    # Figures --------------------------------------------------------------------------

    def _figures(self) -> tuple[dict[str, str], dict[tuple[int, str], str], str | None]:
        if self.model.outcome_type == "survival":
            kinds = [kind for kind, _ in _SURVIVAL_FIGURES]
            horizons = _horizons_of(self.main_shown)
            if not horizons:
                figs, note = _figures_of(self.main_shown, kinds)
                return figs, {}, note
            by_horizon: dict[tuple[int, str], str] = {}
            note: str | None = None
            for h in horizons:
                figs, fig_note = _figures_of(self.main_shown, kinds, horizon=h)
                if fig_note:
                    note = fig_note
                    break
                for kind, png in figs.items():
                    by_horizon[(h, kind)] = png
            return {}, by_horizon, note
        figs, note = _figures_of(self.main_shown, [kind for kind, _ in _FIGURES])
        return figs, {}, note

    def _figure(self, kind: str, caption: str, *, horizon: int | None = None) -> str:
        data = (
            self.survival_figures.get((horizon, kind))
            if horizon is not None
            else self.figures.get(kind)
        )
        if data is None or self.main is None:
            return ""
        where = _LABEL_TEXT.get(self.main.label, self.main.label)
        return (
            f'<figure><img src="data:image/png;base64,{data}" alt="{_e(caption)}">'
            f"<figcaption>{_e(caption)} {_e(where)}.</figcaption></figure>"
        )

    # Shared facts ---------------------------------------------------------------------

    @property
    def title(self) -> str:
        name = self.analysis.name or self.problem.name
        if name:
            return _e(name)
        return f"Predicting {_cohort(self.problem.outcome)} in {_cohort(self.problem.target)}"

    def _time_at_risk(self) -> str:
        return _time_at_risk(self.problem)

    def _source(self) -> str:
        return _source_text(self.development.source or self.provenance.source)

    def _metric_cell(self, value: MetricValue | None) -> str:
        return _metric_cell(value)

    @staticmethod
    def _lookup(
        evaluation: ShareableEvaluation, name: str, subgroup: str | None = None
    ) -> MetricValue | None:
        return _lookup(evaluation, name, subgroup)

    def _hidden_evaluation_note(self) -> str:
        return _p(
            f'<span class="note">Performance is left out: the population or the training, '
            f"cross-validated or test rows have fewer than {self.m} entries with or without "
            "the outcome, or their numbers would give such a count back. The split gives the "
            "outcome counts of each part from the others, so every number that depends on "
            "outcomes is left out together.</span>"
        )

    def _index_years(self) -> str:
        """The calendar years of the index dates, each end standing for at least m people."""
        population = self.population
        if population is None or population.num_rows == 0:
            return ""
        dates = np.asarray(population.column("index_date").to_numpy(zero_copy_only=False))
        persons = np.asarray(population.column("person_id").to_numpy(zero_copy_only=False))
        valid = ~np.isnat(dates)
        if not bool(np.any(valid)):
            return ""
        dates = dates[valid]
        persons = persons[valid]
        need = max(self.m, 1)
        if np.unique(persons).size < need:
            return ""
        order = np.argsort(dates, kind="stable")

        def year_of_person(indices: NDArray[np.intp]) -> int:
            seen: set[int] = set()
            for i in indices.tolist():
                seen.add(int(persons[i]))
                if len(seen) >= need:
                    return int(str(dates[i].astype("datetime64[Y]")))
            raise AssertionError  # not reached: there are enough people

        first, last = year_of_person(order), year_of_person(order[::-1])
        if need == 1:
            return f"Index dates (cohort entry) run from {first} to {last}."
        return (
            f"Index dates (cohort entry) run from {first} to {last}, as calendar years. So "
            f"that no year shown stands for fewer than {need} people, the range starts in the "
            f"year by which {need} people had entered and ends in the year from which the "
            f"last {need} entered; a few entries may lie outside it."
        )

    def _days_at_risk(self) -> str:
        """The median and interquartile range of days at risk, if enough people are behind."""
        population = self.population
        if population is None or population.num_rows == 0:
            return ""
        persons = population.column("person_id").to_numpy(zero_copy_only=False)
        if np.unique(persons).size < max(self.m, 1):
            return ""
        days = np.asarray(
            population.column("days_at_risk").to_numpy(zero_copy_only=False), dtype=np.float64
        )
        q25, q50, q75 = np.percentile(days, [25.0, 50.0, 75.0])
        tar = self.problem.time_at_risk
        length = (
            f" (the time-at-risk is {tar.end - tar.start + 1} days long)"
            if tar.start_anchor == tar.end_anchor
            else ""
        )
        return (
            "Days at risk in the development population, counted from the first day at risk "
            f"(day 1) to the end of follow-up: median {_days(q50)}, interquartile range "
            f"{_days(q25)} to {_days(q75)}{length}."
        )

    # Items ----------------------------------------------------------------------------

    def item(self, number: str) -> tuple[Status, str]:
        method: Callable[[], tuple[Status, str]] | None = getattr(self, f"item_{number}", None)
        if method is None:
            return "open", ""
        return method()

    def item_1(self) -> tuple[Status, str]:
        return "partly", _p(
            f"This run developed a prediction model for {_cohort(self.problem.outcome)} "
            f"among {_cohort(self.problem.target)}, {self._time_at_risk()}. The authors "
            "write the title."
        )

    def item_4(self) -> tuple[Status, str]:
        if self.test is None:
            return "partly", _p(
                "This run developed a model and validated it internally by cross-validation "
                "only: no data were held out as a test set. It did not validate the model "
                "externally. The authors state the objectives."
            )
        return "partly", _p(
            "This run developed a model and evaluated it internally on a held-out test set "
            "of people from the same database. It did not validate the model externally. "
            "The authors state the objectives."
        )

    def item_5a(self) -> tuple[Status, str]:
        return "partly", _p(
            self._source()
            + (
                " The same database gave the development and the test data. "
                if self.test is not None
                else " All data came from this database; none were held out for testing. "
            )
            + "The rationale for using these data and their representativeness are for the "
            "authors."
        )

    def item_5b(self) -> tuple[Status, str]:
        source = self.development.source or self.provenance.source
        release = (
            f" The database's source release date is {_e(source.source_release_date)}."
            if source is not None and source.source_release_date is not None
            else ""
        )
        dates = self._index_years()
        return "partly", _p(
            f"{_study_period_sentence(self.problem)}{release}"
            + (f" {dates}" if dates else "")
            + " Follow-up ends at the end of the time-at-risk or of the observation period, "
            "whichever comes first (item 20a summarises it). Anything more about accrual and "
            "the end of follow-up is for the authors."
        )

    def item_6a(self) -> tuple[Status, str]:
        source = self.development.source or self.provenance.source
        name = _e(source.name) if source is not None else "one database"
        return "partly", _p(
            f"One database ({name}). The setting, and the number and location of centres, "
            "are for the authors."
        )

    def item_6b(self) -> tuple[Status, str]:
        rules = _rules(self.problem, outcome_type=self.model.outcome_type)
        if self.analysis.max_persons is not None:
            sample = (
                f" The development used a random sample of at most {self.analysis.max_persons} "
                "people from the target cohort."
            )
        elif self.analysis.max_outcomes is not None:
            sample = (
                " The development used a prevalence-preserving outcome-aware subsample of at "
                f"most {self.analysis.max_outcomes} outcome-positive entries."
            )
        else:
            sample = ""
        # The rules are fixed text; the one name from the user is escaped by _cohort.
        return "filled", _ul(rules) + _p(
            f"The rules run in this order; item 20a counts what each removed.{sample}"
        )

    def item_7(self) -> tuple[Status, str]:
        steps = [_code(repr(step)) for step in self.model.preprocessing]
        body = _p("Preprocessing steps, fitted on the training rows and applied in this order:")
        body += _ul(steps) if steps else _p("None.")
        body += _p(
            "The design diagnostics at the end of this report check the data (sample size, "
            "follow-up, observed history, outcomes on the first day at risk). Whether "
            "preprocessing and quality checks were similar across sociodemographic groups is "
            "for the authors."
        )
        return "partly", body

    def item_8a(self) -> tuple[Status, str]:
        if self.model.outcome_type == "survival":
            horizons = ", ".join(str(h) for h in self.model.horizons)
            return "partly", _p(
                f"Outcome: time-to-event entry into {_cohort(self.problem.outcome)} within the "
                f"time-at-risk, {self._time_at_risk()}. Only the outcome cohort's earliest entry "
                "date is used, with right-censoring at the end of observation. The model predicts "
                f"cumulative outcome risk by days at risk ({horizons}). How the outcome cohort was "
                "defined and why, and whether its definition works equally across "
                "sociodemographic groups, are for the authors."
            )
        return "partly", _p(
            f"Outcome: entry into {_cohort(self.problem.outcome)} within the time-at-risk, "
            f"{self._time_at_risk()}. Only the outcome cohort's entry dates are used. The model "
            "predicts the probability of the outcome in that window, as a binary outcome. How "
            "the outcome cohort was defined and why, and whether its definition works equally "
            "across sociodemographic groups, are for the authors."
        )

    def item_9a(self) -> tuple[Status, str]:
        covariates = self.analysis.covariates
        analyses = [] if covariates is None else [_code(repr(a)) for a in covariates.analyses]
        body = _p(
            "Candidate covariates came from these analyses of the database, without selection "
            "by the outcome before modelling:"
        )
        body += _ul(analyses) if analyses else _p("None recorded.")
        if covariates is not None and covariates.exclude_concepts:
            body += _p(
                "Concepts excluded"
                + (" with their descendants" if covariates.exclude_descendants else "")
                + ": "
                + ", ".join(_e(c) for c in covariates.exclude_concepts)
                + "."
            )
        body += _p("Why these covariates were chosen is for the authors.")
        return "partly", body

    def item_9b(self) -> tuple[Status, str]:
        return "filled", _p(
            "Each covariate is defined by its analysis (item 9a), with its window of days "
            "relative to the index date, both ends included; no covariate uses a record after "
            "its window ends. The covariates the model uses are listed by name under item 22. "
            "Covariates are read from coded records, with no assessor."
        )

    def item_10(self) -> tuple[Status, str]:
        if self.analysis.max_persons is not None:
            sample = (
                f"a random sample of at most {self.analysis.max_persons} people from the "
                "target cohort"
            )
        elif self.analysis.max_outcomes is not None:
            sample = (
                "a prevalence-preserving outcome-aware subsample of at most "
                f"{self.analysis.max_outcomes} outcome-positive entries"
            )
        else:
            sample = "every eligible entry in the database"
        split = self.analysis.split
        split_note = (
            " Training outcomes were capped at "
            f"{split.max_training_outcomes} via prevalence-preserving outcome-aware splitting."
            if split is not None and split.max_training_outcomes is not None
            else ""
        )
        body = _p(
            f"The study size is {sample}: {_count(self.n)} entries, "
            f"{_count(self.n_outcomes)} with the outcome.{split_note}"
        )
        checks = [
            c
            for c in self.shared.diagnostics.to_pylist()
            if c["check_id"].startswith("sample_size.")
        ]
        if checks:
            body += _p("The sample-size checks of the design diagnostics:")
            body += self._checks_table(checks)
        body += _p("Whether this size is sufficient for the research question is for the authors.")
        return "partly", body

    def item_11(self) -> tuple[Status, str]:
        imputes = [s for s in self.model.preprocessing if isinstance(s, Impute)]
        robust_norms = [
            s for s in self.model.preprocessing if isinstance(s, Normalize) and s.method == "robust"
        ]
        presence = [s for s in self.model.preprocessing if isinstance(s, PresenceIndicators)]
        if imputes:
            impute = (
                "Measurement values that are missing are filled in by "
                + ", ".join(_code(repr(s)) for s in imputes)
                + ", fitted on the training rows."
            )
        elif robust_norms:
            extra = (
                " with sparse recorded-value indicators from "
                + ", ".join(_code(repr(s)) for s in presence)
                if presence
                else ""
            )
            impute = (
                "Measurement values that are missing stay at 0 (the training median after "
                + ", ".join(_code(repr(s)) for s in robust_norms)
                + f"{extra}), fitted on the training rows without dense imputation."
            )
        else:
            impute = "No imputation step was used."
        return "filled", _p(
            f"Covariates are read from coded records. {_covariate_kinds(self.model)} "
            f"{impute} The outcome is unobserved after the observation period ends; the "
            f"follow-up rule {_code(self.problem.incomplete_follow_up)} (item 6b) says how "
            "those entries were handled, and item 20a gives their share."
        )

    def item_12a(self) -> tuple[Status, str]:
        split = self.analysis.split
        if split is None:
            return "open", ""
        if self.test is None:
            return "filled", _p(
                f"No test set was held out: every person is in one of {split.folds} folds for "
                "cross-validation, split by person"
                + (", stratified by outcome" if split.stratify else "")
                + ". The model was fitted on all of them, and the same folds chose the "
                "hyperparameters and give the cross-validated performance."
            )
        if split.split_date is not None:
            gap = self.problem.time_at_risk.end if split.gap_days is None else split.gap_days
            text = (
                "The population was split temporally by person at calendar date "
                f"{_e(split.split_date)}: people with an index date on or after "
                f"{_e(split.split_date)} went into the test set, and earlier people into "
                f"{split.folds} folds for cross-validation (with a {gap}-day temporal leakage "
                "gap before the cutoff). No person is in both. The model was fitted on the "
                "training rows; the test set played no part in fitting or tuning."
            )
        else:
            gap_note = ""
            if split.method == "temporal":
                gap = self.problem.time_at_risk.end if split.gap_days is None else split.gap_days
                gap_note = f", with a {gap}-day temporal leakage gap"
            text = (
                f"The population was split by person: {split.test_fraction:.0%} of people into a "
                f"test set ({_e(split.method)} split"
                + (", stratified by outcome" if split.stratify and split.method == "random" else "")
                + f"{gap_note}), and the rest into {split.folds} folds for cross-validation. No "
                "person is in both. The model was fitted on the training rows; the test set "
                "played no part in fitting or tuning."
            )
        return "filled", _p(text)

    def item_12b(self) -> tuple[Status, str]:
        from prognos.models import (
            MLP,
            CoxRegression,
            LightGBM,
            LogisticRegression,
            ResNet,
            SklearnClassifier,
            SurvivalLightGBM,
            SurvivalXGBoost,
            Transformer,
            XGBoost,
        )

        steps = ", ".join(_code(repr(s)) for s in self.model.preprocessing) or "none"
        estimator = self.model.estimator
        if is_from_coefficients(self.model) or isinstance(
            estimator, (LogisticRegression, CoxRegression)
        ):
            return "filled", _p(
                f"Covariates enter the model linearly after the preprocessing steps ({steps}). "
                "Coefficients apply to the preprocessed covariates."
            )
        if isinstance(estimator, (XGBoost, LightGBM, SurvivalXGBoost, SurvivalLightGBM)):
            missing_note = (
                " Missing values were imputed in preprocessing."
                if any(isinstance(s, Impute) for s in self.model.preprocessing)
                else " Missing values are handled natively by the trees without imputation."
            )
            return "filled", _p(
                f"Covariates enter gradient-boosted decision trees after the preprocessing steps "
                f"({steps}).{missing_note}"
            )
        if isinstance(estimator, MLP):
            return "filled", _p(
                f"Covariates are embedded and mean-pooled into a multilayer perceptron "
                f"({_code('MLP')}) after the preprocessing steps ({steps})."
            )
        if isinstance(estimator, ResNet):
            return "filled", _p(
                f"Covariates are embedded and mean-pooled into a residual neural network "
                f"({_code('ResNet')}) after the preprocessing steps ({steps})."
            )
        if isinstance(estimator, Transformer):
            return "filled", _p(
                f"Covariates enter a Transformer ({_code('Transformer')}) as value-scaled "
                f"token embeddings after the preprocessing steps ({steps}); dated events "
                "include sinusoidal time encodings of their day offset from the index date."
            )
        if isinstance(estimator, SklearnClassifier):
            clf_name = type(estimator.classifier).__name__
            return "filled", _p(
                f"Covariates enter {_code(clf_name)} (via {_code('SklearnClassifier')}) after "
                f"the preprocessing steps ({steps})."
            )
        return "filled", _p(
            f"Covariates enter {_code(type(estimator).__name__)} after the preprocessing steps "
            f"({steps})."
        )

    def item_12c(self) -> tuple[Status, str]:
        body = _p(
            f"Model: {_code(repr(self.model.estimator))}, with the selected hyperparameters. "
            f"Specification as given: {_code(repr(self.analysis.estimator))}. Tuning: "
            f"{_code(repr(self.analysis.tuning))}."
        )
        tuning = self.shared.tuning
        if tuning is not None:
            rows = [
                (
                    _e(r["candidate"]),
                    _code(r["hyperparameters"]),
                    _number(r["score"], 4),
                    "selected" if r["selected"] else "",
                )
                for r in tuning.to_pylist()
            ]
            metric = self.analysis.tuning.metric if self.analysis.tuning is not None else "auto"
            score = _tuning_score_text(metric, self.model.outcome_type)
            body += _p(
                f"Candidates, each scored by {score} (higher is better; tuning metric "
                f"{_code(metric)}):"
            )
            body += _table(("candidate", "hyperparameters", "score", ""), rows, numeric=(2,))
        if self.test is None:
            body += _p(
                "Internal validation: cross-validated performance only, as no data were held "
                "out. It is optimistic, because the same folds chose the hyperparameters; "
                "apparent performance is shown alongside (item 23a). The rationale for the "
                "model type is for the authors."
            )
        else:
            body += _p(
                "Internal validation: performance on the held-out test set, with "
                "cross-validated and apparent performance alongside (item 23a). The rationale "
                "for the model type is for the authors."
            )
        return "partly", body

    def item_12d(self) -> tuple[Status, str]:
        return "filled", _p("Not examined: the model was developed and tested on one database.")

    def item_12e(self) -> tuple[Status, str]:
        level = self.main.confidence_level if self.main is not None else 0.95
        samples = self.main.bootstrap_samples if self.main is not None else None
        resampling = (
            "resampling people" if samples is None else f"{samples} samples resampling people"
        )
        if self.model.outcome_type == "survival":
            return "partly", _p(
                "Discrimination: Harrell's C-index, Uno's C-index and censoring-weighted "
                "time-dependent AUC at each horizon. Overall accuracy: integrated Brier score "
                "and Brier score and scaled Brier score at each horizon. Calibration: "
                "calibration-in-the-large, complementary log-log calibration intercept (slope "
                "fixed at 1) and slope, observed / expected ratio, integrated calibration index "
                "with E50 and E90 from a censoring-weighted loess curve, and Kaplan-Meier observed "
                "against predicted risk in up to ten groups of predicted risk. Clinical utility: "
                "censoring-weighted net benefit on a fixed grid of thresholds. Plots: calibration, "
                f"ROC, decision curve, risk distribution and subgroups. Intervals: {level:.0%} "
                f"percentile bootstrap intervals, {resampling}. The rationale is for the authors."
            )
        return "partly", _p(
            "Discrimination: AUROC and AUPRC (average precision). Overall accuracy: Brier score "
            "and scaled Brier score. Calibration: calibration-in-the-large, calibration "
            "intercept (slope fixed at 1) and slope, observed / expected ratio, integrated "
            "calibration index with E50 and E90 from a loess curve, and observed against "
            "predicted risk in up to ten groups of predicted risk. Clinical utility: net benefit "
            "on a fixed grid of thresholds. Plots: calibration, ROC, precision-recall, decision "
            f"curve, risk distribution and subgroups. Intervals: {level:.0%} percentile "
            f"bootstrap intervals, {resampling}. The rationale is for the authors."
        )

    def item_12f(self) -> tuple[Status, str]:
        return "filled", _p("No model updating: this run developed a model.")

    def item_12g(self) -> tuple[Status, str]:
        return "filled", _p(
            f"Predictions were calculated by prognos {_e(self.provenance.prognos_version)} from "
            "the fitted model (item 22), after replaying the fitted preprocessing."
        )

    def item_13(self) -> tuple[Status, str]:
        return "filled", _p("No class imbalance method was used.")

    def item_14(self) -> tuple[Status, str]:
        return "partly", _p(
            "No method to address fairness was applied in this run. Performance by subgroup "
            "is reported under item 23a. Any other approach is for the authors."
        )

    def item_15(self) -> tuple[Status, str]:
        if self.model.outcome_type == "survival":
            return "filled", _p(
                "The model gives the predicted cumulative probability of the outcome by each "
                "horizon in days at risk. It does not classify; no threshold was chosen. "
                "Censoring-weighted sensitivity, specificity, predictive values and net benefit at "
                "a range of thresholds are reported under item 23a."
            )
        return "filled", _p(
            "The model gives the predicted probability of the outcome in the time-at-risk. It "
            "does not classify; no threshold was chosen. Sensitivity, specificity, predictive "
            "values and net benefit at a range of thresholds are reported under item 23a."
        )

    def item_16(self) -> tuple[Status, str]:
        if self.test is None:
            return "filled", _p(
                "Not applicable: there is no separate evaluation data. The cross-validation "
                "folds are parts of the development population."
            )
        return "filled", _p(
            "None: the test set comes from the same database, population rules, outcome and "
            "covariates as the training rows."
        )

    def _analysis_json(self) -> str | None:
        try:
            return self.analysis.to_json()
        except SpecError:
            return None

    def item_18f(self) -> tuple[Status, str]:
        spec_note = (
            "its full specification is given as JSON at the end of this report"
            if self._analysis_json() is not None
            else "this analysis uses a local estimator or unregistered extension, so a text "
            "summary of its specification is given at the end of this report"
        )
        return "partly", _p(
            f"The analysis was run with prognos {_e(self.provenance.prognos_version)}; "
            f"{spec_note} (specification hash {_code(self.provenance.spec_hash)}). Where the "
            "code is available is for the authors."
        )

    def item_20a(self) -> tuple[Status, str]:
        rows = []
        for r in self.attrition.to_pylist():
            rows.append(
                (
                    _e(r["description"] or r["step"]),
                    _count(r["entries"]),
                    _count(r["persons"]),
                    _count(r["outcomes"]),
                    _count(r["removed_entries"]),
                )
            )
        body = _table(
            ("step", "entries", "persons", "entries with the outcome", "entries removed"),
            rows,
            numeric=(1, 2, 3, 4),
        )
        without = None if self.n_outcomes is None else self.n - self.n_outcomes
        body += _p(
            f"Final population: {_count(self.n)} entries, {_count(self.n_outcomes)} with the "
            f"outcome and {_count(without)} without."
        )
        follow = next(
            (
                c
                for c in self.shared.diagnostics.to_pylist()
                if c["check_id"] == "follow_up.incomplete_share"
            ),
            None,
        )
        if follow is not None and follow["message"]:
            body += _p(f"Follow-up: {_e(follow['message'])}")
        days = self._days_at_risk()
        if days:
            body += _p(days)
        return "filled", body

    def item_20b(self) -> tuple[Status, str]:
        summary = self.shared.covariate_summary
        body = _p(
            f"Development population: {_count(self.n)} entries, {_count(self.n_outcomes)} with "
            "the outcome."
        )
        demographics = sorted(
            (r for r in summary.to_pylist() if r["analysis"] == "Demographics"),
            key=lambda r: _natural(str(r["name"])),
        )
        continuous_demo = [
            r
            for r in demographics
            if r["name"] == "age in years" or (r["mean"] is not None and float(r["mean"]) > 1.0)
        ]
        binary_demo = [r for r in demographics if r not in continuous_demo]
        if binary_demo:
            rows = [
                (
                    _e(r["name"]),
                    _count(r["count"]),
                    _number(None if r["mean"] is None else 100 * r["mean"], 1),
                    _count(r["count_outcome"]),
                    _count(r["count_no_outcome"]),
                )
                for r in binary_demo
            ]
            body += _table(
                ("covariate", "entries", "% of entries", "with the outcome", "without"),
                rows,
                numeric=(1, 2, 3, 4),
            )
        if continuous_demo:
            cont_rows = [
                (
                    _e(r["name"]),
                    _count(r["count"]),
                    _number(r["mean"], 1),
                    _number(r["sd"], 1),
                    _number(r["mean_outcome"], 1),
                    _number(r["mean_no_outcome"], 1),
                )
                for r in continuous_demo
            ]
            body += _table(
                ("covariate", "entries", "mean", "SD", "mean (outcome)", "mean (no outcome)"),
                cont_rows,
                numeric=(1, 2, 3, 4, 5),
            )
        known = [text for text in (self._index_years(), self._days_at_risk()) if text]
        if known:
            body += _p(" ".join(known))
        body += _p(
            "Other key dates, treatments received, and differences across demographic groups "
            "are for the authors."
        )
        return "partly", body

    def item_20c(self) -> tuple[Status, str]:
        if self.test is None:
            return "filled", _p(
                "Not applicable: there is no separate evaluation data; performance was "
                "estimated by cross-validation on the development population."
            )
        split = self.analysis.split
        how = "a random" if split is None or split.method == "random" else "a later"
        return "filled", _p(
            f"Not applicable: the test set is {how} part of the development population."
        )

    def item_21(self) -> tuple[Status, str]:
        if not self.evaluations:
            return "filled", ""
        use = {
            "train": "fitting the final model",
            "cv": "choosing hyperparameters (pooled out-of-fold predictions)",
            "test": "evaluating the model",
        }
        rows = [
            (
                _e(_LABEL_TEXT[label]),
                _e(use[label]),
                _count(evaluation.n),
                _count(evaluation.n_outcomes),
            )
            for label, evaluation in self.evaluations.items()
        ]
        body = _table(("rows", "used for", "entries", "with the outcome"), rows, numeric=(2, 3))
        if not self.evaluations_shown:
            body += self._hidden_evaluation_note()
        return "filled", body

    def _importance_table(self, importance: pa.Table) -> str:
        label = _analysis_labels(self.model)
        gains = [
            (
                _e(r["name"]),
                _e(label(r["analysis"], r["name"])),
                _e(r["concept_id"]),
                f"{r['value']:.6g}",
            )
            for r in importance.to_pylist()
        ]
        return _p("Importance of each covariate the model uses:") + _table(
            ("covariate", "analysis", "concept id", "importance"), gains, numeric=(3,)
        )

    def item_22(self) -> tuple[Status, str]:
        from prognos.models import SklearnClassifier

        intercept = self.model.intercept
        importance = self.model.importance
        baseline_hazard = self.model.baseline_hazard
        closing = _p(
            (
                "The saved model directory (<code>Model.save</code>) stores the classifier "
                "locally with <code>skops</code> and is marked unshareable."
                if isinstance(self.model.estimator, SklearnClassifier)
                else "The saved model directory (<code>Model.save</code>) holds the full model, "
                "including the fitted preprocessing, as JSON and portable weight files."
            )
            + " Restrictions on access or re-use are for the authors."
        )
        if self.model.outcome_type == "survival" and baseline_hazard is not None:
            is_linear_cox = (
                self.model.fitted_estimator.linear_weights() is not None
                or is_from_coefficients(self.model)
            )
            if is_linear_cox and importance is not None:
                body = _p(
                    f"Model: {_code(repr(self.model.estimator))}. The predicted risk by day t at "
                    "risk is 1 - exp(-H0(t) &#215; exp(LP)), where H0(t) is the Breslow "
                    "cumulative baseline hazard and the linear predictor LP is the sum, over the "
                    "covariates below, of each log-hazard coefficient times the covariate after "
                    "the preprocessing shown for it. A covariate not listed has a coefficient of "
                    "zero."
                )
                if importance.num_rows == 0:
                    body += _p(
                        "The model keeps no covariate: every entry has linear predictor 0, so it "
                        "predicts the baseline risk 1 - exp(-H0(t))."
                    )
                else:
                    body += _coefficient_table(self.model, importance)
            else:
                body = _p(
                    f"Model: {_code(repr(self.model.estimator))}. The predicted risk by day t at "
                    "risk is 1 - exp(-H0(t) &#215; exp(f(x))), where H0(t) is the Breslow "
                    "cumulative baseline hazard and f(x) is the non-linear log-partial-hazard "
                    "score predicted from the preprocessed covariates."
                )
                if importance is not None and importance.num_rows:
                    body += self._importance_table(importance)
            horizons = _horizons_of(self.main) or list(self.model.horizons)
            if horizons:
                days = np.asarray(baseline_hazard.column("day").to_numpy(), dtype=np.int64)
                cum = np.asarray(
                    baseline_hazard.column("cumulative_hazard").to_numpy(), dtype=np.float64
                )
                h_rows = []
                for h in horizons:
                    if len(days) == 0 or h > int(days[-1]):
                        h_rows.append(
                            (
                                f"day {h}",
                                '<span class="note">not defined</span>',
                                '<span class="note">not defined</span>',
                            )
                        )
                        continue
                    pos = int(np.searchsorted(days, h, side="right")) - 1
                    h0 = 0.0 if pos < 0 else float(cum[pos])
                    h_rows.append((f"day {h}", _plain_number(h0), _number(-math.expm1(-h0), 4)))
                body += _p(
                    "Breslow cumulative baseline hazard H0(t) and baseline risk 1 - exp(-H0(t)) "
                    "at the evaluated horizons (the full step function is stored in "
                    "<code>baseline_hazard.parquet</code> in the saved model directory, and "
                    "records the baseline hazard at training event days):"
                )
                body += _table(
                    (
                        "horizon (days)",
                        "cumulative baseline hazard H0(t)",
                        "baseline risk 1 - exp(-H0(t))",
                    ),
                    h_rows,
                    numeric=(1, 2),
                )
            return "partly", body + closing
        if intercept is None or importance is None:
            body = _p(f"Model: {_code(repr(self.model.estimator))}.")
            if importance is not None and importance.num_rows:
                body += self._importance_table(importance)
            return "partly", body + closing
        body = _p(
            f"Model: {_code(repr(self.model.estimator))}. The predicted risk is "
            "1 / (1 + exp(-LP)), where the linear predictor LP is the intercept plus the sum, "
            "over the covariates below, of each coefficient times the covariate after the "
            "preprocessing shown for it. A covariate not listed has a coefficient of zero."
        )
        body += _p(f"Intercept: {_plain_number(intercept)}.")
        if importance.num_rows == 0:
            risk = 1.0 / (1.0 + math.exp(-intercept))
            body += _p(
                "The model keeps no covariate: it predicts the same risk for everyone, the "
                f"inverse logit of the intercept ({risk:.4g})."
            )
            return "partly", body + closing
        body += _coefficient_table(self.model, importance)
        return "partly", body + closing

    def item_23a(self) -> tuple[Status, str]:
        if not self.evaluations_shown:
            return "filled", self._hidden_evaluation_note()
        labels = list(self.evaluations)
        level = self.main.confidence_level if self.main is not None else 0.95
        if self.test is None:
            intro = (
                f"Estimates with {level:.0%} bootstrap intervals. No test set was held out: "
                "cross-validated performance is the internal validation, and it is optimistic "
                "because the same folds chose the hyperparameters; apparent performance is "
                "more so. The tables and figures below are of the cross-validated predictions."
            )
        else:
            intro = (
                f"Estimates with {level:.0%} bootstrap intervals. The test set is the honest "
                "estimate; cross-validated performance is optimistic after tuning and apparent "
                "performance more so."
            )
        if self.model.outcome_type == "survival":
            horizons = _horizons_of(self.main)
            if not horizons:
                seen: set[int] = set()
                for ev in self.evaluations.values():
                    seen.update(_horizons_of(ev))
                horizons = sorted(seen)
            cols_s: list[tuple[str, Callable[[str, int | None], MetricValue | None]]] = [
                (
                    _LABEL_TEXT[label],
                    lambda name, horizon, ev=self.evaluations[label]: _lookup(
                        ev, name, horizon=horizon
                    ),
                )
                for label in labels
            ]
            extra_s, extra_h = _extra_survival_metrics(
                [self.evaluations[label].metrics for label in labels]
            )
            body = _p(intro)
            body += _survival_metrics_table(
                cols_s, horizons, extra_scalar=extra_s, extra_horizon=extra_h
            )
            if self.main_shown is not None:
                body += self._calibration_table(self.main_shown)
                body += self._thresholds_table(self.main_shown)
                body += self._subgroups_table(self.main_shown)
                if self.figure_note:
                    body += _p(f'<span class="note">{self.figure_note}</span>')
                fig_horizons = _horizons_of(self.main_shown)
                if fig_horizons:
                    for h in fig_horizons:
                        if len(fig_horizons) > 1:
                            body += f"<h4>Day {h} at risk</h4>"
                        for kind, caption in _SURVIVAL_FIGURES:
                            shown_caption = (
                                f"{caption[:-1]}, by day {h} at risk."
                                if caption.endswith(".")
                                else caption
                            )
                            body += self._figure(kind, shown_caption, horizon=h)
                else:
                    for kind, caption in _SURVIVAL_FIGURES:
                        body += self._figure(kind, caption)
            return "filled", body
        cols_b: list[tuple[str, Callable[[str], MetricValue | None]]] = [
            (
                _LABEL_TEXT[label],
                lambda name, ev=self.evaluations[label]: _lookup(ev, name),
            )
            for label in labels
        ]
        extra_b = _extra_binary_metrics([self.evaluations[label].metrics for label in labels])
        body = _p(intro)
        body += _metrics_table(cols_b, extra=extra_b)
        if self.main_shown is not None:
            body += self._calibration_table(self.main_shown)
            body += self._thresholds_table(self.main_shown)
            body += self._subgroups_table(self.main_shown)
            if self.figure_note:
                body += _p(f'<span class="note">{self.figure_note}</span>')
            for kind, caption in _FIGURES:
                body += self._figure(kind, caption)
        return "filled", body

    def item_23b(self) -> tuple[Status, str]:
        return "filled", _p("Not examined: one database.")

    def item_24(self) -> tuple[Status, str]:
        return "filled", _p("No model updating in this run.")

    def item_26(self) -> tuple[Status, str]:
        return "open", _p(
            "The design diagnostics at the end of this report list what the data say about "
            "sample size, follow-up and observed history."
        )

    # Tables ---------------------------------------------------------------------------

    def _calibration_table(self, evaluation: ShareableEvaluation) -> str:
        original = dict(self.result.evaluation).get(evaluation.label)  # type: ignore[call-overload]
        return _calibration_table(
            evaluation, where=self.where, original=original, min_cell_count=self.m
        )

    def _thresholds_table(self, evaluation: ShareableEvaluation) -> str:
        return _thresholds_table(evaluation, where=self.where)

    def _subgroups_table(self, evaluation: ShareableEvaluation) -> str:
        return _subgroups_table(evaluation, where=self.where)

    def _checks_table(self, checks: Sequence[Mapping[str, Any]]) -> str:
        return _checks_table(checks, self.m)

    # Whole page -----------------------------------------------------------------------

    def render(self) -> str:
        sections = []
        tally: dict[Status, int] = {"filled": 0, "partly": 0, "open": 0}
        for section, items in TRIPOD_AI:
            parts = [f'<section><h2 id="{_e(_slug(section))}">{_e(section)}</h2>']
            for number, topic, text, kind in items:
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
            sections.append("".join(parts))
        created = self.provenance.created.strftime("%Y-%m-%d %H:%M UTC")
        analysis_json = self._analysis_json()
        if analysis_json is None:
            analysis_heading = "The analysis specification"
            analysis_body = (
                _p(
                    "This analysis uses a local estimator or unregistered extension that cannot "
                    "be written as portable JSON:"
                )
                + "<pre>"
                + _e(repr(self.analysis))
                + "</pre>"
            )
        else:
            analysis_heading = "The analysis as JSON"
            analysis_body = (
                _p("The full specification of this run (item 18f), as Analysis.to_json writes it:")
                + "<pre>"
                + _e(analysis_json)
                + "</pre>"
            )
        nav_items = [(_slug(section), section) for section, _ in TRIPOD_AI] + [
            ("diagnostics", "Design diagnostics"),
            ("specification", "Specification and software"),
            ("analysis-json", analysis_heading),
        ]
        header = (
            f"<header><h1>{self.title}</h1>"
            f'<p class="meta">Model development report written by prognos '
            f"{_e(self.provenance.prognos_version)}. Result created {_e(created)}; seed "
            f"{_e(self.provenance.seed)}; specification hash "
            f"{_code(self.provenance.spec_hash)}.</p>"
            f"<p>Organised by the TRIPOD+AI checklist: {_e(_CITATION)} Of its "
            f"{sum(tally.values())} items, {tally['filled']} are filled in from the run, "
            f"{tally['partly']} partly, and {tally['open']} are for the authors. Item texts are "
            "quoted from the checklist; D marks items for development, E for evaluation.</p>"
            f"<p>{self._suppression_text()}</p>"
            "<nav><ul>"
            + "".join(f'<li><a href="#{_e(key)}">{_e(label)}</a></li>' for key, label in nav_items)
            + "</ul></nav></header>"
        )
        appendix = (
            '<section><h2 id="diagnostics">Design diagnostics</h2>'
            + _p(_e(str(self.result.diagnostics).splitlines()[0]) + ".")
            + self._checks_table(self.shared.diagnostics.to_pylist())
            + "</section>"
            + '<section><h2 id="specification">Specification and software</h2>'
            + self._software()
            + "</section>"
            + f'<section><h2 id="analysis-json">{analysis_heading}</h2>'
            + analysis_body
            + "</section>"
        )
        return _page(self.title, header + "".join(sections) + appendix)

    def _suppression_text(self) -> str:
        return _suppression_text(self.m)

    def _software(self) -> str:
        return _software(self.provenance)
