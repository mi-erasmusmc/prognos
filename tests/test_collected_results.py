"""What can be done with a result read back by ``collect``, at the minimum its site chose."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

import prognos as pg
from prognos._errors import DataError

pytest.importorskip("cyclops")
pytestmark = pytest.mark.cyclops

PROBLEM = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))


@pytest.fixture(scope="module")
def raw_results(
    _session_cdm: pg.CdmDatabase,
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[pg.StudyResult, pg.StudyResult]:
    """A development study and a validation study, run once on Eunomia across workers."""
    from .conftest import _cached_network_study, _shared_root

    root = _shared_root(tmp_path_factory)
    analysis = pg.Analysis(problem=PROBLEM, estimator=pg.LogisticRegression(variance=0.1), name="a")

    def _build_dev() -> pg.StudyResult:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pg.run(pg.Study(name="develop", analyses=[analysis]), _session_cdm)

    developed = _cached_network_study(root, "collected_results_develop", _build_dev)

    def _build_val() -> pg.StudyResult:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = developed.developments[0].model
            validations = [pg.ModelValidation(model=model, recalibrate=True)]
            return pg.run(pg.Study(name="validate", validations=validations), _session_cdm)

    validated = _cached_network_study(root, "collected_results_validate", _build_val)
    return developed, validated


def _at_minimum(result: pg.StudyResult, minimum: int) -> pg.StudyResult:
    return pg.StudyResult._create(
        name=result._name,
        developments=result.developments,
        validations=result.validations,
        failures=result._failures,
        identity=result._identity,
        min_cell_count=minimum,
    )


def _collected(
    raw_results: tuple[pg.StudyResult, pg.StudyResult], minimum: int, folder: Path
) -> tuple[pg.StudyResult, pg.StudyResult]:
    """Export the shared study results at ``minimum`` and collect them back."""
    developed, validated = raw_results
    _at_minimum(developed, minimum).export(folder / "d.zip")
    _at_minimum(validated, minimum).export(folder / "v.zip")
    return pg.collect([folder / "d.zip"]), pg.collect([folder / "v.zip"])


@pytest.mark.slow
@pytest.mark.parametrize("minimum", [2, 10])
def test_a_collected_result_is_shown_at_the_minimum_its_site_chose(
    raw_results: tuple[pg.StudyResult, pg.StudyResult], minimum: int, tmp_path: Path
) -> None:
    developments, validations = _collected(raw_results, minimum, tmp_path)
    (development,) = developments.developments
    (validation,) = validations.validations
    assert validation.recalibration is not None

    # Printing never fails, also when the site's minimum is below the 5 that printed
    # summaries otherwise follow (found after the milestone 4 review fixes).
    for thing in (developments, validations, development, validation, validation.recalibration):
        assert str(thing)
    assert "<" in validation._repr_html_() and "<" in validations._repr_html_()

    # At the site's minimum, or below it, everything is shown as the site exported it.
    developments.report(tmp_path / "study.html", min_cell_count=minimum)
    validation.report(tmp_path / "validation.html", min_cell_count=minimum)
    development.export(tmp_path / "again", min_cell_count=minimum)
    validations.export(tmp_path / "again.zip")

    # Above it, nothing can be done: the counts a larger minimum needs were not exported.
    larger = minimum + 1
    for refused in (
        lambda: development.report(tmp_path / "x.html", min_cell_count=larger),
        lambda: development.export(tmp_path / "x", min_cell_count=larger),
        lambda: validation.report(tmp_path / "x.html", min_cell_count=larger),
        lambda: validation.export(tmp_path / "x", min_cell_count=larger),
        lambda: validation.evaluation.export(tmp_path / "x", min_cell_count=larger),
        lambda: developments.report(tmp_path / "x.html", min_cell_count=larger),
    ):
        with pytest.raises(DataError, match=f"give a minimum of {minimum} or less"):
            refused()
    assert not (tmp_path / "x").exists() and not (tmp_path / "x.html").exists()
