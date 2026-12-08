"""Shared HTML rendering, table formatting and TRIPOD+AI checklist pieces."""

from __future__ import annotations

import base64
import html
import io
import math
import numbers
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

from prognos._errors import DataError, MissingDependencyError, SpecError, message
from prognos._evaluation import Evaluation, MetricValue
from prognos._export import ShareableEvaluation
from prognos._plots import plot_evaluation

if TYPE_CHECKING:
    import pyarrow as pa

    from prognos._model import Model
    from prognos._problem import Cohort
    from prognos._provenance import DataSource, Provenance


Status = Literal["filled", "partly", "open"]


_STATUS_TEXT: dict[Status, str] = {
    "filled": "From the run",
    "partly": "Partly from the run: the authors complete it",
    "open": "For the authors",
}


_SUPPRESSED = '<span class="count suppressed">suppressed</span>'


_CITATION = (
    "Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for "
    "reporting clinical prediction models that use regression or machine learning methods. "
    "BMJ 2024;385:e078378. doi:10.1136/bmj-2023-078378. Checklist version 11 January 2024."
)


# (item, topic, checklist text, D = development / E = evaluation / D;E = both)
TRIPOD_AI: tuple[tuple[str, tuple[tuple[str, str, str, str], ...]], ...] = (
    (
        "Title",
        (
            (
                "1",
                "Title",
                "Identify the study as developing or evaluating the performance of a "
                "multivariable prediction model, the target population, and the outcome to "
                "be predicted",
                "D;E",
            ),
        ),
    ),
    ("Abstract", (("2", "Abstract", "See TRIPOD+AI for Abstracts checklist", "D;E"),)),
    (
        "Introduction",
        (
            (
                "3a",
                "Background",
                "Explain the healthcare context (including whether diagnostic or prognostic) "
                "and rationale for developing or evaluating the prediction model, including "
                "references to existing models",
                "D;E",
            ),
            (
                "3b",
                "Background",
                "Describe the target population and the intended purpose of the prediction "
                "model in the context of the care pathway, including its intended users (e.g., "
                "healthcare professionals, patients, public)",
                "D;E",
            ),
            (
                "3c",
                "Background",
                "Describe any known health inequalities between sociodemographic groups",
                "D;E",
            ),
            (
                "4",
                "Objectives",
                "Specify the study objectives, including whether the study describes the "
                "development or validation of a prediction model (or both)",
                "D;E",
            ),
        ),
    ),
    (
        "Methods",
        (
            (
                "5a",
                "Data",
                "Describe the sources of data separately for the development and evaluation "
                "datasets (e.g., randomised trial, cohort, routine care or registry data), the "
                "rationale for using these data, and representativeness of the data",
                "D;E",
            ),
            (
                "5b",
                "Data",
                "Specify the dates of the collected participant data, including start and end "
                "of participant accrual; and, if applicable, end of follow-up",
                "D;E",
            ),
            (
                "6a",
                "Participants",
                "Specify key elements of the study setting (e.g., primary care, secondary care, "
                "general population) including the number and location of centres",
                "D;E",
            ),
            (
                "6b",
                "Participants",
                "Describe the eligibility criteria for study participants",
                "D;E",
            ),
            (
                "6c",
                "Participants",
                "Give details of any treatments received, and how they were handled during "
                "model development or evaluation, if relevant",
                "D;E",
            ),
            (
                "7",
                "Data preparation",
                "Describe any data pre-processing and quality checking, including whether this "
                "was similar across relevant sociodemographic groups",
                "D;E",
            ),
            (
                "8a",
                "Outcome",
                "Clearly define the outcome that is being predicted and the time horizon, "
                "including how and when assessed, the rationale for choosing this outcome, and "
                "whether the method of outcome assessment is consistent across sociodemographic "
                "groups",
                "D;E",
            ),
            (
                "8b",
                "Outcome",
                "If outcome assessment requires subjective interpretation, describe the "
                "qualifications and demographic characteristics of the outcome assessors",
                "D;E",
            ),
            (
                "8c",
                "Outcome",
                "Report any actions to blind assessment of the outcome to be predicted",
                "D;E",
            ),
            (
                "9a",
                "Predictors",
                "Describe the choice of initial predictors (e.g., literature, previous models, "
                "all available predictors) and any pre-selection of predictors before model "
                "building",
                "D",
            ),
            (
                "9b",
                "Predictors",
                "Clearly define all predictors, including how and when they were measured (and "
                "any actions to blind assessment of predictors for the outcome and other "
                "predictors)",
                "D;E",
            ),
            (
                "9c",
                "Predictors",
                "If predictor measurement requires subjective interpretation, describe the "
                "qualifications and demographic characteristics of the predictor assessors",
                "D;E",
            ),
            (
                "10",
                "Sample size",
                "Explain how the study size was arrived at (separately for development and "
                "evaluation), and justify that the study size was sufficient to answer the "
                "research question. Include details of any sample size calculation",
                "D;E",
            ),
            (
                "11",
                "Missing data",
                "Describe how missing data were handled. Provide reasons for omitting any data",
                "D;E",
            ),
            (
                "12a",
                "Analytical methods",
                "Describe how the data were used (e.g., for development and evaluation of model "
                "performance) in the analysis, including whether the data were partitioned, "
                "considering any sample size requirements",
                "D",
            ),
            (
                "12b",
                "Analytical methods",
                "Depending on the type of model, describe how predictors were handled in the "
                "analyses (functional form, rescaling, transformation, or any standardisation)",
                "D",
            ),
            (
                "12c",
                "Analytical methods",
                "Specify the type of model, rationale, all model-building steps, including any "
                "hyperparameter tuning, and method for internal validation",
                "D",
            ),
            (
                "12d",
                "Analytical methods",
                "Describe if and how any heterogeneity in estimates of model parameter values "
                "and model performance was handled and quantified across clusters (e.g., "
                "hospitals, countries). See TRIPOD-Cluster for additional considerations",
                "D;E",
            ),
            (
                "12e",
                "Analytical methods",
                "Specify all measures and plots used (and their rationale) to evaluate model "
                "performance (e.g., discrimination, calibration, clinical utility) and, if "
                "relevant, to compare multiple models",
                "D;E",
            ),
            (
                "12f",
                "Analytical methods",
                "Describe any model updating (e.g., recalibration) arising from the model "
                "evaluation, either overall or for particular sociodemographic groups or "
                "settings",
                "E",
            ),
            (
                "12g",
                "Analytical methods",
                "For model evaluation, describe how the model predictions were calculated "
                "(e.g., formula, code, object, application programming interface)",
                "E",
            ),
            (
                "13",
                "Class imbalance",
                "If class imbalance methods were used, state why and how this was done, and any "
                "subsequent methods to recalibrate the model or the model predictions",
                "D;E",
            ),
            (
                "14",
                "Fairness",
                "Describe any approaches that were used to address model fairness and their "
                "rationale",
                "D;E",
            ),
            (
                "15",
                "Model output",
                "Specify the output of the prediction model (e.g., probabilities, "
                "classification). Provide details and rationale for any classification and how "
                "the thresholds were identified",
                "D",
            ),
            (
                "16",
                "Training versus evaluation",
                "Identify any differences between the development and evaluation data in "
                "healthcare setting, eligibility criteria, outcome, and predictors",
                "D;E",
            ),
            (
                "17",
                "Ethical approval",
                "Name the institutional research board or ethics committee that approved the "
                "study and describe the participant-informed consent or the ethics committee "
                "waiver of informed consent",
                "D;E",
            ),
        ),
    ),
    (
        "Open science",
        (
            (
                "18a",
                "Funding",
                "Give the source of funding and the role of the funders for the present study",
                "D;E",
            ),
            (
                "18b",
                "Conflicts of interest",
                "Declare any conflicts of interest and financial disclosures for all authors",
                "D;E",
            ),
            (
                "18c",
                "Protocol",
                "Indicate where the study protocol can be accessed or state that a protocol was "
                "not prepared",
                "D;E",
            ),
            (
                "18d",
                "Registration",
                "Provide registration information for the study, including register name and "
                "registration number, or state that the study was not registered",
                "D;E",
            ),
            ("18e", "Data sharing", "Provide details of the availability of the study data", "D;E"),
            (
                "18f",
                "Code sharing",
                "Provide details of the availability of the analytical code",
                "D;E",
            ),
        ),
    ),
    (
        "Patient and public involvement",
        (
            (
                "19",
                "Patient and public involvement",
                "Provide details of any patient and public involvement during the design, "
                "conduct, reporting, interpretation, or dissemination of the study or state no "
                "involvement",
                "D;E",
            ),
        ),
    ),
    (
        "Results",
        (
            (
                "20a",
                "Participants",
                "Describe the flow of participants through the study, including the number of "
                "participants with and without the outcome and, if applicable, a summary of the "
                "follow-up time. A diagram may be helpful",
                "D;E",
            ),
            (
                "20b",
                "Participants",
                "Report the characteristics overall and, where applicable, for each data source "
                "or setting, including the key dates, key predictors (including demographics), "
                "treatments received, sample size, number of outcome events, follow-up time, "
                "and amount of missing data. A table may be helpful. Report any differences "
                "across key demographic groups",
                "D;E",
            ),
            (
                "20c",
                "Participants",
                "For model evaluation, show a comparison with the development data of the "
                "distribution of important predictors (demographics, predictors, and outcome)",
                "E",
            ),
            (
                "21",
                "Model development",
                "Specify the number of participants and outcome events in each analysis (e.g., "
                "for model development, hyperparameter tuning, model evaluation)",
                "D;E",
            ),
            (
                "22",
                "Model specification",
                "Provide details of the full prediction model (e.g., formula, code, object, "
                "application programming interface) to allow predictions in new individuals "
                "and to enable third-party evaluation and implementation, including any "
                "restrictions to access or re-use (e.g., freely available, proprietary)",
                "D",
            ),
            (
                "23a",
                "Model performance",
                "Report model performance estimates with confidence intervals, including for "
                "any key subgroups (e.g., sociodemographic). Consider plots to aid presentation",
                "D;E",
            ),
            (
                "23b",
                "Model performance",
                "If examined, report results of any heterogeneity in model performance across "
                "clusters. See TRIPOD Cluster for additional details",
                "D;E",
            ),
            (
                "24",
                "Model updating",
                "Report the results from any model updating, including the updated model and "
                "subsequent performance",
                "E",
            ),
        ),
    ),
    (
        "Discussion",
        (
            (
                "25",
                "Interpretation",
                "Give an overall interpretation of the main results, including issues of "
                "fairness in the context of the objectives and previous studies",
                "D;E",
            ),
            (
                "26",
                "Limitations",
                "Discuss any limitations of the study (such as a non-representative sample, "
                "sample size, overfitting, missing data) and their effects on any biases, "
                "statistical uncertainty, and generalizability",
                "D;E",
            ),
            (
                "27a",
                "Usability of the model in the context of current care",
                "Describe how poor quality or unavailable input data (e.g., predictor values) "
                "should be assessed and handled when implementing the prediction model",
                "D",
            ),
            (
                "27b",
                "Usability of the model in the context of current care",
                "Specify whether users will be required to interact in the handling of the "
                "input data or use of the model, and what level of expertise is required of "
                "users",
                "D",
            ),
            (
                "27c",
                "Usability of the model in the context of current care",
                "Discuss any next steps for future research, with a specific view to "
                "applicability and generalizability of the model",
                "D;E",
            ),
        ),
    ),
)
"""The TRIPOD+AI checklist: 27 items in 52 parts, by section, as published."""


_CSS = """
:root { --ink: #1f2328; --muted: #57606a; --line: #d0d7de; --wash: #f6f8fa;
  --filled: #0a5d2c; --partly: #7a4d00; --open: #57606a; }
* { box-sizing: border-box; }
body { margin: 0; background: #ffffff; color: var(--ink);
  font: 15px/1.5 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
main { max-width: 60rem; margin: 0 auto; padding: 1.5rem 1rem 4rem; }
h1 { font-size: 1.6rem; margin: 0 0 .5rem; }
h2 { font-size: 1.25rem; margin: 2.5rem 0 .5rem; padding-bottom: .25rem;
  border-bottom: 2px solid var(--ink); }
h3 { font-size: 1.05rem; margin: 1.75rem 0 .25rem; }
h3 .num { display: inline-block; min-width: 2.6rem; color: var(--muted); }
p, ul { margin: .4rem 0; }
.meta, .item-text, figcaption, .note { color: var(--muted); }
.item-text { font-style: italic; margin-top: 0; }
.status { display: inline-block; font-size: .8rem; font-weight: 600; padding: .05rem .5rem;
  border: 1px solid currentColor; border-radius: .25rem; margin: .1rem 0 .4rem; }
.status-filled { color: var(--filled); }
.status-partly { color: var(--partly); }
.status-open { color: var(--open); border-style: dashed; }
table { border-collapse: collapse; margin: .5rem 0 1rem; font-size: .9rem;
  font-variant-numeric: tabular-nums; display: block; overflow-x: auto; max-width: 100%; }
th, td { padding: .25rem .6rem; border-bottom: 1px solid var(--line); text-align: left;
  vertical-align: top; }
th { background: var(--wash); font-weight: 600; }
td.num, th.num { text-align: right; }
.suppressed { color: var(--muted); font-style: italic; }
code, pre { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: .85rem; }
pre { background: var(--wash); padding: .75rem; overflow-x: auto; white-space: pre-wrap;
  word-break: break-word; }
figure { margin: 1rem 0 1.5rem; }
figure img { max-width: 100%; height: auto; border: 1px solid var(--line); }
@media print { main { max-width: none; padding: 0; } h2 { break-after: avoid; }
  figure, table { break-inside: avoid; } }
"""


def _check_min_cell_count(min_cell_count: int) -> int:
    """Validate and return ``min_cell_count`` as an integer."""
    if isinstance(min_cell_count, bool) or not isinstance(min_cell_count, numbers.Integral):
        raise SpecError(
            message(
                "The minimum cell count is not a whole number.",
                "It is the smallest count the report may show, and counts are whole.",
                "Give a whole number such as 5, or 0 to suppress nothing.",
                min_cell_count,
            )
        )
    if min_cell_count < 0:
        raise SpecError(
            message(
                "The minimum cell count is negative.",
                "It is the smallest count the report may show.",
                "Give 0 to suppress nothing, or a positive number such as 5.",
                min_cell_count,
            )
        )
    return int(min_cell_count)


def _checked(min_cell_count: int, path: str | os.PathLike[str]) -> int:
    """Return the minimum cell count after checking it and ensuring the report's folder exists."""
    from prognos._errors import expect_path

    checked = _check_min_cell_count(min_cell_count)
    target = expect_path(path, function="report", argument="path")
    folder = target.parent
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise DataError(
            message(
                "The folder for the report could not be created.",
                str(error),
                "Pass a writable file path whose parent is not an existing regular file.",
                str(folder),
            )
        ) from error
    return checked


def _metric_value(row: Mapping[str, Any]) -> MetricValue:
    return MetricValue(
        metric=row["metric"],
        value=row["value"],
        lower=row["lower"],
        upper=row["upper"],
        horizon=row["horizon"],
        subgroup=row["subgroup"],
        reason=row["reason"],
    )


def _e(value: object) -> str:
    """Escape any text for HTML."""
    return html.escape(str(value), quote=True)


def _count(value: int | None) -> str:
    if value is None:
        return _SUPPRESSED
    return f'<span class="count">{int(value)}</span>'


def _table(
    headers: Sequence[str], rows: Iterable[Sequence[str]], *, numeric: Sequence[int] = ()
) -> str:
    """Return an HTML table; cells are given as HTML, headers as text."""
    head = "".join(
        f'<th class="num">{_e(h)}</th>' if i in numeric else f"<th>{_e(h)}</th>"
        for i, h in enumerate(headers)
    )
    body = "".join(
        "<tr>"
        + "".join(
            f'<td class="num">{cell}</td>' if i in numeric else f"<td>{cell}</td>"
            for i, cell in enumerate(row)
        )
        + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _p(text: str) -> str:
    return f"<p>{text}</p>"


def _ul(items: Iterable[str]) -> str:
    return "<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>"


def _code(value: object) -> str:
    return f"<code>{_e(value)}</code>"


def _number(value: float | None, digits: int = 3) -> str:
    if value is None or not math.isfinite(value):
        return '<span class="note">missing</span>'
    return f"{value:.{digits}f}"


def _cohort(cohort: Cohort) -> str:
    if cohort.name and cohort.id is not None:
        return f"{_e(cohort.name)} (cohort {cohort.id})"
    if cohort.name:
        return _e(cohort.name)
    if cohort.id is not None:
        return f"cohort {cohort.id}"
    return "a cohort given by its definition"


def _natural(text: str) -> tuple[tuple[int, int | str], ...]:
    """Sort key that orders numbers inside text by value: age 5-9 before age 10-14."""
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.lower())
        for part in re.split(r"(\d+)", text)
        if part
    )


def _days(value: float) -> str:
    return f"{value:.0f}" if float(value).is_integer() else f"{value:.1f}"


def _plain_number(value: float) -> str:
    """A number with enough digits to reproduce a prediction from it."""
    return f"{value:.6g}"


_LABEL_TEXT = {
    "train": "Training rows, apparent",
    "cv": "Training rows, cross-validated",
    "test": "Test set",
}


_METRIC_TEXT = {
    "auroc": "AUROC",
    "auprc": "AUPRC (average precision)",
    "c_index": "Harrell's C-index",
    "c_index_uno": "Uno's C-index",
    "integrated_brier": "Integrated Brier score",
    "auc_at_horizon": "AUC at horizon",
    "brier": "Brier score",
    "brier_scaled": "Scaled Brier score",
    "calibration_in_the_large": "Calibration-in-the-large",
    "calibration_slope": "Calibration slope",
    "observed_expected_ratio": "Observed / expected ratio",
    "observed_minus_expected": "Observed minus expected",
    "log_loss": "Log-loss",
    "ici": "Integrated calibration index",
    "e50": "E50",
    "e90": "E90",
}

_BINARY_METRICS: tuple[str, ...] = (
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
    "e50",
    "e90",
)

_SURVIVAL_SCALAR_METRICS: tuple[str, ...] = (
    "c_index",
    "c_index_uno",
    "integrated_brier",
)

_SURVIVAL_HORIZON_METRICS: tuple[str, ...] = (
    "auc_at_horizon",
    "brier",
    "brier_scaled",
    "calibration_in_the_large",
    "calibration_slope",
    "observed_expected_ratio",
    "observed_minus_expected",
    "ici",
    "e50",
    "e90",
)


_FIGURES = (
    (
        "calibration",
        "Calibration: observed against predicted risk by risk group, with the "
        "smoothed curve and the distribution of predicted risk underneath.",
    ),
    ("roc", "ROC curve."),
    ("precision_recall", "Precision-recall curve, with the outcome proportion as reference."),
    (
        "decision_curve",
        "Decision curve: net benefit by threshold, against treating everyone and treating no one.",
    ),
    (
        "risk_distribution",
        "Distribution of predicted risk among entries with and without the outcome.",
    ),
    ("subgroups", "AUROC and observed / expected ratio by subgroup."),
)

_SURVIVAL_FIGURES = (
    (
        "calibration",
        "Calibration: Kaplan-Meier observed risk against predicted risk by risk group, with "
        "the smoothed curve and the distribution of predicted risk underneath.",
    ),
    ("roc", "ROC curve (censoring-weighted)."),
    (
        "decision_curve",
        "Decision curve: net benefit by threshold, against treating everyone and treating no one.",
    ),
    (
        "risk_distribution",
        "Distribution of predicted risk among entries with and without the outcome.",
    ),
    ("subgroups", "Time-dependent AUC and observed / expected ratio by subgroup."),
)


_THRESHOLDS_SHOWN = (0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


# What each tuning metric scores, as the score column of item 12c shows it.
_TUNING_SCORE = {
    "auto": "the mean log-likelihood per entry of the pooled out-of-fold predicted risks",
    "brier": "minus the Brier score of the pooled out-of-fold predicted risks",
    "auroc": "the AUROC of the pooled out-of-fold predicted risks",
    "auprc": "the average precision (AUPRC) of the pooled out-of-fold predicted risks",
    "c_index": "the mean Harrell's C-index across the cross-validation folds",
    "c_index_uno": "the mean Uno's C-index across the cross-validation folds",
    "integrated_brier": "minus the mean integrated Brier score across the cross-validation folds",
}


def _tuning_score_text(metric: str, outcome_type: str) -> str:
    if metric == "auto" and outcome_type == "survival":
        return "the mean partial log-likelihood per entry across the cross-validation folds"
    return _TUNING_SCORE.get(metric, _e(metric))


def _horizons_of(evaluation: ShareableEvaluation | None) -> list[int]:
    """Return sorted distinct horizons present in a shareable evaluation."""
    if evaluation is None:
        return []
    found: set[int] = set()
    for table in (
        evaluation.metrics,
        evaluation.calibration,
        evaluation.thresholds,
        evaluation.calibration_curve,
    ):
        if "horizon" in table.column_names:
            found.update(int(h) for h in table.column("horizon").to_pylist() if h is not None)
    return sorted(found)


def _last_horizon_of(evaluation: ShareableEvaluation | None) -> int | None:
    horizons = _horizons_of(evaluation)
    return horizons[-1] if horizons else None


def _slug(text: str) -> str:
    return text.lower().replace(" ", "-")


def _plain_title(text: str) -> str:
    """Return the title without markup, for the ``<title>`` element."""
    return html.unescape(text)


def _png(figure: Any) -> str:  # noqa: ANN401 - a Matplotlib figure, imported lazily
    """Return a figure as base64 PNG data, without the software stamp."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110, metadata={"Software": None})
    return base64.b64encode(buffer.getvalue()).decode("ascii")


_NO_MATPLOTLIB = (
    "The figures need Matplotlib, which is not installed. Install it with "
    '<code>pip install "prognos[plots]"</code> and write the report again.'
)


def _drawable(shared: ShareableEvaluation) -> Evaluation:
    """An evaluation that holds only the shareable tables, for the plots to draw."""
    from prognos._model import Label
    from prognos.extend import OutcomeType

    return Evaluation._create(
        outcome_type=cast(OutcomeType, shared.outcome_type),
        label=cast(Label, shared.label),
        n=shared.n,
        n_outcomes=shared.n_outcomes,
        values=[_metric_value(row) for row in shared.metrics.to_pylist()],
        calibration=shared.calibration,
        calibration_curve=shared.calibration_curve,
        thresholds=shared.thresholds,
        confidence_level=shared.confidence_level,
        subgroups=shared.subgroups,
        bootstrap_samples=shared.bootstrap_samples,
    )


def _figures_of(
    shared: ShareableEvaluation | None,
    kinds: Sequence[str],
    *,
    horizon: int | None = None,
) -> tuple[dict[str, str], str | None]:
    """Draw the standard plots of a shareable evaluation whose counts are shown.

    Returns:
        The figures as base64 PNG data by kind, and a note (HTML) when Matplotlib is
        missing. Nothing is drawn when the counts are withheld: every value the plots
        need is withheld with them, and the report says so in words.
    """
    if shared is None or shared.n is None or shared.n_outcomes is None:
        return {}, None
    drawn = _drawable(shared)
    subgroups = any(s is not None for s in shared.metrics.column("subgroup").to_pylist())
    figures: dict[str, str] = {}
    for kind in kinds:
        if kind == "subgroups" and not subgroups:
            continue
        if kind == "precision_recall" and shared.outcome_type == "survival":
            continue
        try:
            figure = plot_evaluation(drawn, kind, horizon=horizon)
        except MissingDependencyError:
            return {}, _NO_MATPLOTLIB
        figures[kind] = _png(figure)
    return figures, None


def _figure_html(data: str | None, caption: str) -> str:
    if data is None:
        return ""
    return (
        f'<figure><img src="data:image/png;base64,{data}" alt="{_e(caption)}">'
        f"<figcaption>{_e(caption)}</figcaption></figure>"
    )


def _metric_cell(value: MetricValue | None) -> str:
    if value is None:
        return ""
    if value.value is None:
        return f'<span class="note">not estimated: {_e(value.reason or "")}</span>'
    text = f"{value.value:.3f}"
    if value.lower is not None and value.upper is not None:
        text += f' <span class="note">({value.lower:.3f} to {value.upper:.3f})</span>'
    return text


def _lookup(
    evaluation: ShareableEvaluation,
    name: str,
    subgroup: str | None = None,
    *,
    horizon: int | None = None,
) -> MetricValue | None:
    return _find(evaluation.metrics.to_pylist(), name, subgroup, horizon=horizon)


def _find(
    rows: Iterable[Mapping[str, Any]],
    name: str,
    subgroup: str | None = None,
    *,
    horizon: int | None = None,
) -> MetricValue | None:
    for row in rows:
        if (
            row.get("metric") == name
            and row.get("subgroup") == subgroup
            and row.get("horizon") == horizon
        ):
            return MetricValue(
                metric=row["metric"],
                value=row.get("value"),
                lower=row.get("lower"),
                upper=row.get("upper"),
                horizon=horizon,
                subgroup=subgroup,
                reason=row.get("reason"),
            )
    return None


def _calibration_table(
    evaluation: ShareableEvaluation,
    *,
    where: str,
    original: Evaluation | None,
    min_cell_count: int,
) -> str:
    if evaluation.outcome_type == "survival":
        rows = [
            (
                f"day {r['horizon']}",
                _e(r["risk_group"]),
                _count(r["n"]),
                _count(r["n_outcomes"]),
                _count(r.get("n_censored")),
                _number(r["mean_risk"]),
                _number(r["observed_risk"]),
                ""
                if r["lower"] is None or r["upper"] is None
                else f"{r['lower']:.3f} to {r['upper']:.3f}",
            )
            for r in evaluation.calibration.to_pylist()
        ]
        blanked = any(r["n"] is None for r in evaluation.calibration.to_pylist())
        note = (
            f" Risk groups with fewer than {min_cell_count} entries in any cell or "
            "cross-horizon difference are blanked."
            if blanked
            else ""
        )
        return _p(
            f"Calibration on the {where}, by horizon and group of predicted risk.{note}"
        ) + _table(
            (
                "horizon",
                "group",
                "entries",
                "with the outcome",
                "censored",
                "mean risk",
                "observed (KM)",
                "interval",
            ),
            rows,
            numeric=(1, 2, 3, 4, 5, 6),
        )
    rows_b = [
        (
            _e(r["risk_group"]),
            _count(r["n"]),
            _count(r["n_outcomes"]),
            _number(r["mean_risk"]),
            _number(r["observed_risk"]),
            ""
            if r["lower"] is None or r["upper"] is None
            else f"{r['lower']:.3f} to {r['upper']:.3f}",
        )
        for r in evaluation.calibration.to_pylist()
    ]
    merged = original is not None and (
        evaluation.calibration.num_rows < original.calibration.num_rows
    )
    note = (
        f" Neighbouring groups with fewer than {min_cell_count} entries with or without the "
        "outcome are merged."
        if merged
        else ""
    )
    return _p(f"Calibration on the {where}, by group of predicted risk.{note}") + _table(
        ("group", "entries", "with the outcome", "mean risk", "observed", "interval"),
        rows_b,
        numeric=(1, 2, 3, 4),
    )


def _thresholds_table(evaluation: ShareableEvaluation, *, where: str) -> str:
    if evaluation.outcome_type == "survival":
        rows_s = []
        for r in evaluation.thresholds.to_pylist():
            if not any(math.isclose(r["threshold"], t) for t in _THRESHOLDS_SHOWN):
                continue
            if r["true_positives"] is None:
                continue
            total = (
                int(r["true_positives"])
                + int(r["false_positives"])
                + int(r["true_negatives"])
                + int(r["false_negatives"])
            )
            flagged = (r["true_positives"] + r["false_positives"]) / (total or 1)
            rows_s.append(
                (
                    f"day {r['horizon']}",
                    f"{r['threshold']:.2f}",
                    f"{100 * flagged:.1f}",
                    _number(r["sensitivity"]),
                    _number(r["specificity"]),
                    _number(r["positive_predictive_value"]),
                    _number(r["negative_predictive_value"]),
                    _number(r["net_benefit"]),
                )
            )
        if not rows_s:
            return ""
        return _p(f"Classification at selected risk thresholds, {where}:") + _table(
            (
                "horizon",
                "threshold",
                "% flagged",
                "sensitivity",
                "specificity",
                "PPV",
                "NPV",
                "net benefit",
            ),
            rows_s,
            numeric=(1, 2, 3, 4, 5, 6, 7),
        )
    rows = []
    for r in evaluation.thresholds.to_pylist():
        if not any(math.isclose(r["threshold"], t) for t in _THRESHOLDS_SHOWN):
            continue
        if r["true_positives"] is None:
            continue
        flagged = (r["true_positives"] + r["false_positives"]) / (evaluation.n or 1)
        rows.append(
            (
                f"{r['threshold']:.2f}",
                f"{100 * flagged:.1f}",
                _number(r["sensitivity"]),
                _number(r["specificity"]),
                _number(r["positive_predictive_value"]),
                _number(r["negative_predictive_value"]),
                _number(r["net_benefit"]),
            )
        )
    if not rows:
        return ""
    return _p(f"Classification at selected risk thresholds, {where}:") + _table(
        ("threshold", "% flagged", "sensitivity", "specificity", "PPV", "NPV", "net benefit"),
        rows,
        numeric=(0, 1, 2, 3, 4, 5, 6),
    )


def _subgroups_table(evaluation: ShareableEvaluation, *, where: str) -> str:
    if evaluation.outcome_type == "survival":
        horizons = _horizons_of(evaluation)
        rows_s = []
        for level in evaluation.subgroups.to_pylist():
            name = level["subgroup"]
            for h in horizons:
                rows_s.append(
                    (
                        _e(name.replace("=", ": ").replace("_", " ")),
                        _count(level["n"]),
                        _count(level["n_outcomes"]),
                        f"day {h}",
                        *(
                            _metric_cell(_lookup(evaluation, metric, name, horizon=h))
                            for metric in (
                                "auc_at_horizon",
                                "observed_expected_ratio",
                                "calibration_slope",
                            )
                        ),
                    )
                )
        if not rows_s:
            return ""
        return _p(f"Performance by subgroup, {where}:") + _table(
            (
                "subgroup",
                "entries",
                "with the outcome (TAR)",
                "horizon",
                "AUC at horizon",
                "observed / expected",
                "calibration slope",
            ),
            rows_s,
            numeric=(1, 2),
        )
    rows = []
    for level in evaluation.subgroups.to_pylist():
        name = level["subgroup"]
        rows.append(
            (
                _e(name.replace("=", ": ").replace("_", " ")),
                _count(level["n"]),
                _count(level["n_outcomes"]),
                *(
                    _metric_cell(_lookup(evaluation, metric, name))
                    for metric in ("auroc", "observed_expected_ratio", "calibration_slope")
                ),
            )
        )
    if not rows:
        return ""
    return _p(f"Performance by subgroup, {where}:") + _table(
        (
            "subgroup",
            "entries",
            "with the outcome",
            "AUROC",
            "observed / expected",
            "calibration slope",
        ),
        rows,
        numeric=(1, 2),
    )


def _checks_table(checks: Sequence[Mapping[str, Any]], min_cell_count: int) -> str:
    rows = [
        (
            _e(c["status"]),
            _code(c["check_id"]),
            "" if c["value"] is None else _e(f"{c['value']:.4g}"),
            _e(c["message"] or ""),
        )
        for c in checks
    ]
    body = _table(("status", "check", "value", "message"), rows)
    if any(c["message"] is None for c in checks):
        body += _p(
            '<span class="note">Messages and values are left out where they could give '
            f"back a count below {min_cell_count}.</span>"
        )
    return body


def _attrition_table(attrition: pa.Table) -> str:
    rows = [
        (
            _e(r["description"] or r["step"]),
            _count(r["entries"]),
            _count(r["persons"]),
            _count(r["outcomes"]),
            _count(r["removed_entries"]),
        )
        for r in attrition.to_pylist()
    ]
    return _table(
        ("step", "entries", "persons", "entries with the outcome", "entries removed"),
        rows,
        numeric=(1, 2, 3, 4),
    )


def _time_at_risk(problem: Any) -> str:  # noqa: ANN401 - a Problem
    tar = problem.time_at_risk
    start = "cohort entry" if tar.start_anchor == "cohort_start" else "cohort exit"
    end = "cohort entry" if tar.end_anchor == "cohort_start" else "cohort exit"
    return (
        f"from day {tar.start} after {start} to day {tar.end} after {end}, both days "
        "included (day 0 is the day of cohort entry)"
    )


def _source_text(source: DataSource | None) -> str:
    if source is None:
        return "The data source was not recorded."
    parts = [f"{_e(source.name)}"]
    details = [
        ("CDM source name", source.cdm_source_name),
        ("CDM version", source.cdm_version),
        ("vocabulary version", source.vocabulary_version),
        ("source release date", source.source_release_date),
        ("database platform", source.dialect),
    ]
    parts += [f"{label}: {_e(value)}" for label, value in details if value is not None]
    return "An OMOP Common Data Model database: " + "; ".join(parts) + "."


def _study_period_sentence(problem: Any) -> str:  # noqa: ANN401 - a Problem
    """Describe any calendar accrual bounds configured on ``problem``."""
    start = getattr(problem, "start_date", None)
    end = getattr(problem, "end_date", None)
    if start is not None and end is not None:
        return (
            f"The run restricted target cohort entries to index dates from {_e(start)} "
            f"through {_e(end)} (inclusive)."
        )
    if start is not None:
        return f"The run restricted target cohort entries to index dates on or after {_e(start)}."
    if end is not None:
        return f"The run restricted target cohort entries to index dates on or before {_e(end)}."
    return (
        "The run used every entry into the target cohort recorded in the database, with "
        "no restriction on calendar time."
    )


def _rules(problem: Any, *, outcome_type: str = "binary") -> list[str]:  # noqa: ANN401 - a Problem
    """The population rules of a problem as HTML list items, in the order they run."""
    lookback = (
        "all history before the index date"
        if problem.prior_outcome_lookback is None
        else f"days -{problem.prior_outcome_lookback} to -1"
    )
    keep_text = (
        "People not observed for the whole time-at-risk are kept and right-censored when "
        "their observation ends."
        if outcome_type == "survival"
        else "People not observed for the whole time-at-risk are kept; an outcome "
        "that was not observed counts as none."
    )
    items = [
        f"Target cohort: {_cohort(problem.target)}. Cohort entry is the index date.",
        "Entries outside an observation period are removed.",
    ]
    start = getattr(problem, "start_date", None)
    end = getattr(problem, "end_date", None)
    if start is not None and end is not None:
        items.append(
            f"Only entries with an index date between {_e(start)} and {_e(end)} (inclusive) "
            "are kept."
        )
    elif start is not None:
        items.append(f"Only entries with an index date on or after {_e(start)} are kept.")
    elif end is not None:
        items.append(f"Only entries with an index date on or before {_e(end)} are kept.")
    items.extend(
        [
            "Only each person's first entry is kept."
            if problem.first_entry_only
            else "Every entry is kept; one person can have several.",
            f"At least {problem.min_prior_observation} days of continuous observation before "
            "the index date.",
            f"Entries with the outcome in {lookback}, or between the index date and the first "
            "day at risk, are removed."
            if problem.prior_outcome == "exclude"
            else "Entries with an earlier outcome are kept.",
            "Entries with no day at risk inside the observation period are removed.",
            {
                "keep": keep_text,
                "drop": "People not observed for the whole time-at-risk are removed.",
                "drop_non_outcomes": "People not observed for the whole time-at-risk are "
                "removed unless they had the outcome.",
            }[problem.incomplete_follow_up],
        ]
    )
    return items


def _suppression_text(min_cell_count: int) -> str:
    m = min_cell_count
    if m <= 1:
        return f"No counts are suppressed (minimum cell count {m})."
    if m == 2:
        return (
            "Counts of 1, and numbers that would give one back, are suppressed (minimum "
            "cell count 2)."
        )
    return (
        f"Counts from 1 to {m - 1}, and numbers that would give one back, are "
        f"suppressed (minimum cell count {m})."
    )


def _software(p: Provenance) -> str:
    rows = [
        ("prognos", _e(p.prognos_version)),
        ("Python", _e(p.python_version)),
        ("platform", _e(p.platform)),
        *((_e(name), _e(version)) for name, version in sorted(p.package_versions.items())),
    ]
    return _table(("software", "version"), rows)


def _page(title: str, body: str) -> str:
    """The whole HTML document around a body; ``title`` is HTML."""
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_e(_plain_title(title))}</title><style>{_CSS}{_EXTRA_CSS}</style></head>"
        f"<body><main>{body}</main></body></html>\n"
    )


_EXTRA_CSS = """
.flag { border-left: 4px solid var(--partly); background: var(--wash); padding: .5rem .75rem;
  margin: .75rem 0; }
nav ul { columns: 2; }
a { color: inherit; }
"""


# The main metrics of a study's overview, in order, with their forest plot's reference.
_MAIN_METRICS: tuple[tuple[str, float | None], ...] = (
    ("auroc", 0.5),
    ("brier", None),
    ("calibration_slope", 1.0),
    ("observed_expected_ratio", 1.0),
)


_EVALUATION_LABELS = {
    **_LABEL_TEXT,
    "validation": "Validation",
    "recalibrated": "Recalibrated, cross-fitted",
}


def _extra_binary_metrics(tables: Sequence[pa.Table]) -> list[str]:
    """Return custom metric names present in overall rows of binary metric tables."""
    builtin = set(_BINARY_METRICS)
    found: list[str] = []
    seen: set[str] = set()
    for table in tables:
        for row in table.to_pylist():
            name = row.get("metric")
            if (
                row.get("subgroup") is None
                and isinstance(name, str)
                and name not in builtin
                and name not in seen
            ):
                seen.add(name)
                found.append(name)
    return found


def _extra_survival_metrics(tables: Sequence[pa.Table]) -> tuple[list[str], list[str]]:
    """Return ``(scalar, horizon)`` custom metric names in overall rows of survival tables."""
    builtin = set(_SURVIVAL_SCALAR_METRICS) | set(_SURVIVAL_HORIZON_METRICS)
    scalars: list[str] = []
    by_horizon: list[str] = []
    seen_s: set[str] = set()
    seen_h: set[str] = set()
    for table in tables:
        for row in table.to_pylist():
            name = row.get("metric")
            if row.get("subgroup") is not None or not isinstance(name, str) or name in builtin:
                continue
            if row.get("horizon") is None:
                if name not in seen_s:
                    seen_s.add(name)
                    scalars.append(name)
            elif name not in seen_h:
                seen_h.add(name)
                by_horizon.append(name)
    return scalars, by_horizon


def _metrics_table(
    columns: Sequence[tuple[str, Callable[[str], MetricValue | None]]],
    *,
    extra: Sequence[str] = (),
) -> str:
    """One row per standard (plus custom) binary metric, one column per evaluation."""
    rows = [
        (_e(_METRIC_TEXT.get(name, name)), *(_metric_cell(find(name)) for _, find in columns))
        for name in (*_BINARY_METRICS, *extra)
    ]
    return _table(("metric", *(header for header, _ in columns)), rows)


def _survival_metrics_table(
    columns: Sequence[tuple[str, Callable[[str, int | None], MetricValue | None]]],
    horizons: Sequence[int],
    *,
    extra_scalar: Sequence[str] = (),
    extra_horizon: Sequence[str] = (),
) -> str:
    """One row per survival metric (plus custom metrics) and horizon, one column per evaluation."""
    rows: list[tuple[str, ...]] = [
        (
            _e(_METRIC_TEXT.get(name, name)),
            "overall",
            *(_metric_cell(find(name, None)) for _, find in columns),
        )
        for name in (*_SURVIVAL_SCALAR_METRICS, *extra_scalar)
    ]
    for h in horizons:
        label = f"day {h}"
        for name in (*_SURVIVAL_HORIZON_METRICS, *extra_horizon):
            rows.append(
                (
                    _e(_METRIC_TEXT.get(name, name)),
                    label,
                    *(_metric_cell(find(name, h)) for _, find in columns),
                )
            )
    return _table(("metric", "horizon", *(header for header, _ in columns)), rows)


def _analysis_labels(model: Model) -> Callable[[str, str], str]:
    """Return the function that gives a covariate's analysis by its label, for reports.

    The ``analysis`` column of ``ValidationResult.coverage`` and ``Model.importance``
    holds an internal identity such as ``RiskScore{"score":"charlson"}``; a reader knows
    the analysis by its label (its name, or a default such as ``charlson score``), which
    also starts every covariate name except the demographic ones. The label is the one
    of the model's analyses with that identity; where several share it (the same type
    with other names or windows), the one the covariate's name starts with.
    """
    from prognos._db.covariates import analysis_identity, analysis_label

    known = [(analysis_identity(a), analysis_label(a)) for a in model.covariates.analyses]

    def label(identity: str, name: str) -> str:
        same = [text for key, text in known if key == identity]
        if len(same) == 1:
            return same[0]
        prefixed = [text for text in same if str(name).startswith(f"{text}: ")]
        return max(prefixed, key=len) if prefixed else str(identity)

    return label


def _covariate_kinds(model: Model) -> str:
    """Describe how a missing record or value is handled for the covariates the model uses.

    From the model's own covariate reference (``is_binary`` and ``missing_means_zero``),
    restricted to the covariates with a coefficient or importance when the model has
    them, so the text names only the kinds of covariate the model really has.
    """
    reference = model._input_reference.to_pylist()
    importance = model.importance
    if importance is not None:
        used = set(importance.column("covariate_id").to_pylist())
        reference = [r for r in reference if r["covariate_id"] in used]
    binary = [r for r in reference if r["is_binary"]]
    zero = [r for r in reference if not r["is_binary"] and r["missing_means_zero"]]
    values = [r for r in reference if not r["missing_means_zero"]]
    parts = []
    if binary:
        parts.append(
            f"{len(binary)} covariate{'s are' if len(binary) != 1 else ' is'} 1 when a "
            "record exists in its window and 0 otherwise, so the absence of a record is not "
            "missing data"
        )
    if zero:
        what = "are counts, scores or ages" if len(zero) != 1 else "is a count, score or age"
        parts.append(f"{len(zero)} {what} computed from the records, 0 where there is no record")
    if values:
        fill_how = (
            "filled in when missing using fixed fallback defaults defined on the model"
            if getattr(model, "defaults", None)
            else "filled in when missing as the model's preprocessing says"
        )
        parts.append(
            f"{len(values)} {'are values' if len(values) != 1 else 'is a value'} (such as a "
            f"laboratory value) whose absence does not mean zero, {fill_how}"
        )
    if not parts:
        return "The model uses no covariate."
    return "Of the covariates the model uses, " + "; ".join(parts) + "."
