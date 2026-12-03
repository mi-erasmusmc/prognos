# Plots & reports

Every `Evaluation` draws six standard `matplotlib` plots and renders a standalone HTML report
(`evaluation.report(...)` / `evaluation.to_html()`), and every result object
(`DevelopmentResult`, `ValidationResult`, `Recalibration`, `PredictionRecalibration`, and
`StudyResult`) renders a self-contained HTML report organized by the TRIPOD+AI checklist.

## Install `plots`

Plotting requires `matplotlib`:

```bash
pip install "prognos[plots]"
```

Without it, `plot()` raises `MissingDependencyError`. HTML reports still work without
`matplotlib` — they include all tables and a note showing how to enable figures.

## Draw a plot

`Evaluation.plot()` returns a `matplotlib.figure.Figure` without displaying it (in Jupyter, the
last expression displays automatically; in scripts, call `figure.savefig(...)`):

```python
import prognos as pg

cdm = pg.eunomia()
problem = pg.Problem(
    target=pg.Cohort(1, name="Celecoxib new users"),
    outcome=pg.Cohort(3, name="GI bleed"),
    time_at_risk=pg.TimeAtRisk(1, 365),
)
result = pg.develop(problem, cdm)

test = result.evaluation["test"]
figure = test.plot("calibration")
```

The six plot kinds (`"precision_recall"` is binary-only and raises `SpecError` on survival
evaluations; survival evaluations accept `horizon=`, defaulting to the last evaluated horizon):

| `kind` | What it shows | Reference line(s) |
|---|---|---|
| `"calibration"` *(default)* | Observed (Kaplan–Meier for survival) vs. predicted risk in up to 10 risk groups with intervals, smoothed loess curve with bootstrap band, and risk histogram underneath | Diagonal (observed = predicted) |
| `"roc"` | Sensitivity vs. 1 - specificity (censoring-weighted for survival) with AUROC / horizon AUC and CI | Diagonal (chance) |
| `"precision_recall"` | Binary only: precision (PPV) vs. recall (sensitivity) with average precision (`auprc`) | Outcome prevalence |
| `"decision_curve"` | Net benefit vs. threshold probability (censoring-weighted against KM horizon risk for survival) | Treat all, treat none |
| `"risk_distribution"` | Share of entries (or censoring-weighted cases and controls) per 0.01 predicted-risk bin | — |
| `"subgroups"` | AUROC (or `auc_at_horizon`) and observed/expected ratio with intervals overall and by subgroup (`"sex"`, `"age_group"`, and optional `"index_year"`) | Overall discrimination; O:E = 1 |

Colors are color-blind safe and every series uses a distinct line style so figures remain legible
in grayscale. Every split evaluation plots the same way (for example,
`result.evaluation["cv"].plot("roc")`):

<!-- continues -->
```python
for kind in (
    "calibration",
    "roc",
    "precision_recall",
    "decision_curve",
    "risk_distribution",
    "subgroups",
):
    test.plot(kind)
```

## Save or customize a figure

Use `figure.savefig(...)` (PDF and SVG stay sharp in print). Figures are built on Matplotlib's
non-interactive `Agg` canvas without mutating global `pyplot` state or leaking open figures in
loops. Pass `ax=` to draw onto existing axes or `figsize=` to adjust dimensions:

<!-- continues -->
```python
figure = test.plot("decision_curve")
figure.savefig("decision_curve.png", dpi=300)
figure.savefig("decision_curve.pdf")

figure = test.plot("roc", figsize=(7, 5))
figure.axes[0].set_title("Model A, test set")
figure.savefig("roc_model_a.png", dpi=300)
```

For multi-analysis or multi-site `StudyResult` objects, `study_result.plot("auroc")` (accepting
`label=`, `horizon=`, `include_development_site=`, `ax=`, and `figsize=`) draws a forest plot
comparing every finished development and validation across databases.

## Write a TRIPOD+AI HTML report

<!-- continues -->
```python
result.report("gi_bleed_report.html", min_cell_count=5)
```

`report()` writes a single self-contained HTML file (creating missing parent directories
automatically) that opens in any browser with zero network requests and zero JavaScript. Every
result class also offers `.to_html(min_cell_count=...)` to return the HTML string in memory.

The report follows all 27 items (52 parts) of the TRIPOD+AI checklist (Collins et al., *BMJ* 2024;
385:e078378), marking each part as:

- **From the run** — populated automatically (eligibility rules, preprocessing, split, model
  coefficients / baseline hazard, train/CV/test metrics with CIs, calibration, and design
  diagnostics).
- **Partly from the run** — factual fields populated; authors supply clinical rationale.
- **For the authors** — clinical context, ethical approval, funding, and discussion (listed
  explicitly, never guessed).

Each report also records the `prognos` version, seed, specification hash, software versions, and
the full analysis JSON.

### Validation, recalibration, and study reports

- **`validation.report("validation.html")`**: covers whether the validation is external, attrition,
  diagnostics, covariate coverage, side-by-side comparison with development test performance, and
  relevant TRIPOD+AI evaluation items.
- **`recalibration.report("recalibration.html")`**: adds the recalibration method, fitted
  parameters, and cross-fitted post-recalibration performance alongside the original validation.
- **`study_result.report("study.html")`**: summarizes every development and validation across
  databases with comparison plots, failure reasons, and flagged diagnostics. For a collected
  `StudyResult`, pass a `min_cell_count` no larger than the smallest minimum used by participating
  sites.

## Privacy and rendering details

Every report and exported evaluation enforces `min_cell_count` (default `5`) so no count between
`1` and `min_cell_count - 1` can be read or back-calculated (see
**[Follow-up, splitting & privacy](../concepts/follow-up-and-leakage.md#small-cell-suppression-and-safe-sharing)**
for the full suppression rules). All user and database strings (cohort names, covariate labels) are
HTML-escaped.

??? info "How plots render from aggregate evaluation tables"
    Plots read **only** the aggregate tables on `Evaluation` (`metrics`, `calibration`,
    `calibration_curve`, and `thresholds`) — never patient-level predictions — so plots drawn at a
    site match plots drawn later from a collected export:

    - **ROC & PR grids:** Evaluated at the fixed 0.01–0.99 threshold grid plus the lowest risk of
      each calibration group (capturing rare-outcome points below 0.01).
    - **Smoothed calibration curve:** Drawn only within half a grid step of predicted risks that
      actually occur in the data, and omitted with an explanatory note when fewer than 10 grid
      points have smoothed estimates (for example, discrete points scores).
    - **Missing or suppressed data:** Whenever a curve cannot be drawn (zero outcomes, suppressed
      counts, or `detail="metrics_only"`), the figure states why rather than failing silently.
    - **Zero test split (`test_fraction=0.0`):** The report uses the cross-validated evaluation for
      tables and figures and flags it explicitly as optimistic after tuning.
    - **Dates and follow-up in reports:** Index-date ranges are reported as calendar years backed by
      at least `min_cell_count` people at each end; results reloaded from aggregate exports leave
      patient-level date and follow-up summaries to the authors.
