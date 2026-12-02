"""End-to-end execution tests for the shipped example, tutorials, and guides.

Verifies that every tutorial in ``docs/tutorials/``, ``docs/quickstart.md``,
``docs/guides/`` (including ``studies.md`` and ``classic-studies.md``), and
``examples/first_model.py`` executes cleanly against Eunomia (with Circe JSON cohort
fixtures copied into the working directory where tutorials reference ``celecoxib.json``
and ``gi_bleed.json``).
"""

from __future__ import annotations

import os
import re
import runpy
import shutil
import textwrap
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
COHORT_FIXTURES = ROOT / "tests" / "fixtures" / "cohorts"
_PYTHON_BLOCK = re.compile(
    r"(^[ \t]*<!--\s*continues\s*-->[ \t]*\n(?:[ \t]*\n)?)?^[ \t]*```python\n(.*?)^[ \t]*```",
    re.DOTALL | re.MULTILINE,
)


def _extract_scripts(md_path: Path, *, join_continuations: bool = True) -> list[str]:
    """Return executable scripts from Markdown ``python`` fences."""
    scripts: list[str] = []
    for marker, raw in _PYTHON_BLOCK.findall(md_path.read_text(encoding="utf-8")):
        code = textwrap.dedent(raw)
        if join_continuations and (marker or code.lstrip().startswith("# continues")) and scripts:
            scripts[-1] += "\n" + code
        else:
            scripts.append(code)
    return scripts


def _prepare_tutorial_dir(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    shutil.copy2(COHORT_FIXTURES / "celecoxib.json", tmp_path / "celecoxib.json")
    shutil.copy2(COHORT_FIXTURES / "gi_bleed.json", tmp_path / "gi_bleed.json")
    return tmp_path


def _exec_script(code: str, cwd: Path, label: str, *, needs_plots: bool = False) -> dict[str, Any]:
    plt = None
    if needs_plots:
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as _plt

        plt = _plt
    else:
        try:
            import matplotlib

            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as _plt

            plt = _plt
        except ImportError:
            pass

    prev_cwd = Path.cwd()
    os.chdir(cwd)
    ns: dict[str, Any] = {"__name__": "__main__"}
    try:
        exec(compile(code, label, "exec"), ns)
    finally:
        if plt is not None:
            plt.close("all")
        os.chdir(prev_cwd)
    return ns


@pytest.mark.slow
@pytest.mark.cyclops
def test_example_first_model_runs(tmp_path: Path) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    prev_cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        runpy.run_path(str(ROOT / "examples" / "first_model.py"), run_name="__main__")
    finally:
        plt.close("all")
        os.chdir(prev_cwd)

    assert (tmp_path / "report.html").is_file()
    assert (tmp_path / "validation.html").is_file()
    assert (tmp_path / "calibration.png").is_file()
    assert (tmp_path / "gi_bleed_model" / "model.json").is_file()
    assert (tmp_path / "export" / "manifest.json").is_file()


@pytest.mark.slow
@pytest.mark.cyclops
def test_quickstart_blocks_run(tmp_path: Path) -> None:
    scripts = _extract_scripts(ROOT / "docs" / "quickstart.md")
    assert len(scripts) == 3
    for idx in (0, 1):
        work = tmp_path / f"qs_{idx}"
        work.mkdir(parents=True, exist_ok=True)
        _exec_script(scripts[idx], work, f"docs/quickstart.md#block-{idx}")
        assert (work / "gi_bleed_model" / "model.json").is_file()


@pytest.mark.slow
@pytest.mark.cyclops
@pytest.mark.cohorts
def test_quickstart_atlas_block_runs(tmp_path: Path) -> None:
    scripts = _extract_scripts(ROOT / "docs" / "quickstart.md")
    assert len(scripts) == 3
    work = _prepare_tutorial_dir(tmp_path / "qs_atlas")
    _exec_script(scripts[2], work, "docs/quickstart.md#block-2")
    assert (work / "gi_bleed_model" / "model.json").is_file()


@pytest.mark.slow
@pytest.mark.cyclops
def test_tutorial_01_first_model_runs(tmp_path: Path) -> None:
    scripts = _extract_scripts(ROOT / "docs" / "tutorials" / "01-first-model.md")
    assert len(scripts) == 1
    _exec_script(scripts[0], tmp_path, "docs/tutorials/01-first-model.md", needs_plots=True)
    assert (tmp_path / "gi_bleed_report.html").is_file()
    assert (tmp_path / "gi_bleed_model" / "model.json").is_file()
    assert (tmp_path / "gi_bleed_results" / "manifest.json").is_file()


@pytest.mark.slow
@pytest.mark.cyclops
def test_tutorial_02_external_validation_runs(tmp_path: Path) -> None:
    scripts = _extract_scripts(ROOT / "docs" / "tutorials" / "02-external-validation.md")
    assert len(scripts) == 2
    # Block 0 creates gi_bleed_model on Eunomia.
    _exec_script(scripts[0], tmp_path, "docs/tutorials/02-external-validation.md#setup")
    assert (tmp_path / "gi_bleed_model" / "model.json").is_file()

    # Block 1 follows the tutorial's own Eunomia substitution note (pg.eunomia(), cohorts 1/3/2),
    # and omits the illustrative CohortPresence `cohorts=items_here` block (the tutorial explicitly
    # notes that the Eunomia model uses no CohortPresence covariates).
    block1 = scripts[1]
    block1 = re.sub(
        r"cdm = pg\.connect\([^)]*\)",
        "cdm = pg.eunomia()",
        block1,
        flags=re.DOTALL,
    )
    block1 = re.sub(
        r"items_here = \{[^\n]*\nvalidation = pg\.validate\(.*?cohorts=items_here\n\)",
        "",
        block1,
        flags=re.DOTALL,
    )
    block1 = block1.replace("pg.Cohort(101)", "pg.Cohort(1)")
    block1 = block1.replace("pg.Cohort(202)", "pg.Cohort(3)")
    block1 = block1.replace("pg.Cohort(303)", "pg.Cohort(2)")
    _exec_script(block1, tmp_path, "docs/tutorials/02-external-validation.md#main")
    assert (tmp_path / "gi_bleed_model_site_a" / "model.json").is_file()
    assert (tmp_path / "results" / "gi_bleed_site_a" / "manifest.json").is_file()
    assert (tmp_path / "results" / "gi_bleed_site_a_recalibrated" / "manifest.json").is_file()


@pytest.mark.slow
@pytest.mark.cyclops
def test_tutorial_03_survival_runs(tmp_path: Path) -> None:
    scripts = _extract_scripts(ROOT / "docs" / "tutorials" / "03-survival.md")
    assert len(scripts) == 1
    _exec_script(scripts[0], tmp_path, "docs/tutorials/03-survival.md", needs_plots=True)


@pytest.mark.slow
@pytest.mark.cyclops
def test_guide_studies_and_large_scale_runs(tmp_path: Path) -> None:
    scripts = _extract_scripts(ROOT / "docs" / "guides" / "studies.md")
    assert len(scripts) == 5

    # Block 0: Network study definition + Eunomia dry-run
    work_net = tmp_path / "network"
    work_net.mkdir(parents=True, exist_ok=True)
    _exec_script(scripts[0], work_net, "docs/guides/studies.md#network")
    assert (work_net / "gi_bleed_network" / "study.json").is_file()

    # Block 2: Declarative learning-curve study + Parquet ledger
    work_decl = tmp_path / "declarative"
    work_decl.mkdir(parents=True, exist_ok=True)
    _exec_script(scripts[2], work_decl, "docs/guides/studies.md#declarative")
    assert (work_decl / "screening.csv").is_file()
    assert (work_decl / "lc_study" / "study.json").is_file()
    assert (work_decl / "site_a.zip").is_file()

    # Block 3: Repeated splits & nested CV
    work_ncv = tmp_path / "nested_cv"
    work_ncv.mkdir(parents=True, exist_ok=True)
    _exec_script(scripts[3], work_ncv, "docs/guides/studies.md#nested-cv")

    # Block 4: Imperative pg.prepare + StudyLedger + zero-refit repair
    work_imp = tmp_path / "imperative"
    work_imp.mkdir(parents=True, exist_ok=True)
    _exec_script(scripts[4], work_imp, "docs/guides/studies.md#imperative")
    assert (work_imp / "benchmark_ledger" / "study_meta.json").is_file()
    assert (work_imp / "benchmark_export.zip").is_file()


def test_guide_classic_studies_specs_run(tmp_path: Path) -> None:
    scripts = _extract_scripts(
        ROOT / "docs" / "guides" / "classic-studies.md", join_continuations=False
    )
    assert len(scripts) == 14

    # Syntax-check every python block in the guide unconditionally
    for idx, script in enumerate(scripts):
        compile(script, f"docs/guides/classic-studies.md#block-{idx}", "exec")

    # Block 12: R modelDesign JSON migration — zero external deps, always runs in CI
    ns12 = _exec_script(scripts[12], tmp_path, "docs/guides/classic-studies.md#block-12")
    imported_analysis = ns12["analyses"][0]
    assert imported_analysis.seed == 42
    assert imported_analysis.split.test_fraction == 0.25
    assert imported_analysis.split.folds == 3
    assert imported_analysis.estimator.penalty == "lasso"
    assert imported_analysis.problem.start_date == "2010-01-01"
    assert imported_analysis.problem.end_date == "2019-12-31"
    assert len(ns12["report"].transferred) == 5


def test_guide_classic_studies_catalogue_runs(tmp_path: Path) -> None:
    pytest.importorskip("prediction_task_catalogue")
    import numpy as np
    from scipy.sparse import csr_matrix

    import prognos as pg

    scripts = _extract_scripts(
        ROOT / "docs" / "guides" / "classic-studies.md", join_continuations=False
    )
    assert len(scripts) == 14

    # Block 0: Reps 2018 multi-outcome LASSO grid with all 21 real Circe JSON outcomes
    ns0 = _exec_script(scripts[0], tmp_path, "docs/guides/classic-studies.md#block-0")
    assert len(ns0["study"].analyses) == 21
    assert ns0["depression"].definition is not None
    assert ns0["min10_preprocess"][0].min_count == 10
    assert ns0["min10_preprocess"][0].min_fraction == 0.0

    # Block 2: Seek COVER — undated COVER-H model + 7 Circe JSON comorbidities + 2020 start_date
    ns2 = _exec_script(scripts[2], tmp_path, "docs/guides/classic-studies.md#block-2")
    assert ns2["proxy_problem"].end_date == "2019-12-31"
    assert ns2["cover_h"].problem.end_date is None
    assert ns2["cover_h"].importance.num_rows == 23
    assert len(ns2["comorbidities"].cohorts) == 7
    assert ns2["covid_validation"].validations[0].start_date == "2020-01-01"

    # Block 4: Reps 2020 network external validation of CHADS2 & CHA2DS2-VASc
    ns4 = _exec_script(scripts[4], tmp_path, "docs/guides/classic-studies.md#block-4")
    assert len(ns4["study"].analyses) == 0
    assert [v.name for v in ns4["study"].validations] == ["CHADS2", "CHA2DS2-VASc"]

    # Block 7: Reps 2021 4-way loss-to-follow-up comparison (LASSO logistic x3 + LASSO Cox)
    ns7 = _exec_script(scripts[7], tmp_path, "docs/guides/classic-studies.md#block-7")
    assert [a.name for a in ns7["ltfu_study"].analyses] == [
        "lasso_logistic_keep",
        "lasso_logistic_drop",
        "lasso_logistic_drop_non_outcomes",
        "lasso_cox_keep",
    ]

    # Block 9: Walters 5-year Cox score — all 12 linear predictors from Circe JSON, non-saturated
    ns9 = _exec_script(scripts[9], tmp_path, "docs/guides/classic-studies.md#block-9")
    walters = ns9["walters_cox"]
    assert walters.importance.num_rows == 12
    ref_ids = walters.input_reference.column("covariate_id").to_pylist()
    ref_names = walters.input_reference.column("name").to_pylist()
    age_col = next(i for i, n in enumerate(ref_names) if "age" in str(n).lower())
    # 65-year-old male with unrecorded BMI (uses default=27.501)
    x_row = csr_matrix(([65.0], ([0], [age_col])), shape=(1, len(ref_ids)), dtype=np.float64)
    preds = pg.predict(walters, x_row, covariate_ids=ref_ids)
    risk_5y = float(preds.to_arrow().column("risk_1825")[0].as_py())
    assert 0.0005 < risk_5y < 0.2


@pytest.mark.slow
@pytest.mark.cyclops
def test_guide_classic_studies_eunomia_runs(tmp_path: Path) -> None:
    import math

    scripts = _extract_scripts(
        ROOT / "docs" / "guides" / "classic-studies.md", join_continuations=False
    )
    assert len(scripts) == 14

    # Block 6: Paired LASSO vs risk score on Eunomia (LASSO must not receive cha2ds2_vasc)
    work6 = tmp_path / "classic_eunomia_6"
    work6.mkdir(parents=True, exist_ok=True)
    ns6 = _exec_script(scripts[6], work6, "docs/guides/classic-studies.md#block-6")
    assert all(a.name != "cha2ds2_vasc" for a in ns6["lasso"].covariates.analyses)
    assert 0.0 < ns6["lasso_eval"].metric("auroc").value < 1.0
    assert 0.0 < ns6["score_eval"].metric("auroc").value < 1.0

    # Block 11: John 2022 LASSO-only event-driven learning curve
    work11 = tmp_path / "classic_eunomia_11"
    work11.mkdir(parents=True, exist_ok=True)
    ns11 = _exec_script(scripts[11], work11, "docs/guides/classic-studies.md#block-11")
    comp = ns11["results"].compare("auroc")
    names = comp.column("analysis").to_pylist()
    values = comp.column("value").to_pylist()
    assert len(names) == 6
    assert all("lasso" in n for n in names)
    assert all(v is not None and math.isfinite(float(v)) for v in values)
