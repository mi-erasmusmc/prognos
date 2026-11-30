"""End-to-end execution tests for the shipped example and documentation tutorials.

Verifies that every tutorial in ``docs/tutorials/``, ``docs/quickstart.md``, and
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

import pytest

ROOT = Path(__file__).resolve().parent.parent
COHORT_FIXTURES = ROOT / "tests" / "fixtures" / "cohorts"
_PYTHON_BLOCK = re.compile(
    r"(^[ \t]*<!--\s*continues\s*-->[ \t]*\n(?:[ \t]*\n)?)?^[ \t]*```python\n(.*?)^[ \t]*```",
    re.DOTALL | re.MULTILINE,
)


def _extract_scripts(md_path: Path) -> list[str]:
    """Return executable scripts from Markdown ``python`` fences, joining continuation blocks."""
    scripts: list[str] = []
    for marker, raw in _PYTHON_BLOCK.findall(md_path.read_text(encoding="utf-8")):
        code = textwrap.dedent(raw)
        if (marker or code.lstrip().startswith("# continues")) and scripts:
            scripts[-1] += "\n" + code
        else:
            scripts.append(code)
    return scripts


def _prepare_tutorial_dir(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    shutil.copy2(COHORT_FIXTURES / "celecoxib.json", tmp_path / "celecoxib.json")
    shutil.copy2(COHORT_FIXTURES / "gi_bleed.json", tmp_path / "gi_bleed.json")
    return tmp_path


def _exec_script(code: str, cwd: Path, label: str, *, needs_plots: bool = False) -> None:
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
    try:
        exec(compile(code, label, "exec"), {"__name__": "__main__"})
    finally:
        if plt is not None:
            plt.close("all")
        os.chdir(prev_cwd)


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
