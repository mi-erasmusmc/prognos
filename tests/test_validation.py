"""validate: journey 4 on Eunomia, the coverage table, the same-source rule, mistakes."""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from numpy.typing import NDArray

import prognos as pg
from prognos._data import PredictionData
from prognos._errors import DataError, SpecError
from prognos._validation import _same_source
from prognos.covariates import CohortPresence, Concepts, Covariates, Demographics, Window
from prognos.extend import Estimator, Features, FittedEstimator, TrainingData

PROBLEM = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
SMALL = Covariates([Demographics(), Concepts(domain="condition", window=Window(-365, -1))])


def source(name: str, cdm_source_name: str | None, dialect: str = "duckdb") -> pg.DataSource:
    return pg.DataSource(
        name=name,
        cdm_source_name=cdm_source_name,
        cdm_version="v5.4",
        vocabulary_version=None,
        source_release_date=None,
        dialect=dialect,
    )


# --- The same-source rule -----------------------------------------------------------------


def test_the_same_database_under_another_connection_name_is_the_same_source() -> None:
    developed = source("ipci_2024", "IPCI")
    assert _same_source(developed, source("site_a", "IPCI"))
    assert _same_source(developed, source("copy", " ipci ", dialect="postgresql"))
    assert not _same_source(developed, source("ipci_2024", "SIDIAP"))
    # Without a CDM source name on either side, only the connection name is left.
    assert _same_source(source("a", None), source("a", "IPCI"))
    assert not _same_source(source("a", None), source("b", None))
    # A model without a recorded development database is never validated on it.
    assert not _same_source(None, developed)
    assert not _same_source(developed, None)


# --- Simulated data with known coverage ---------------------------------------------------


class _Weights(FittedEstimator):
    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        x = features.to_csr().toarray()
        ids = features.reference.column("covariate_id").to_pylist()
        weights = np.array([self.importance().get(i, 0.0) for i in ids])
        return np.asarray(1.0 / (1.0 + np.exp(-(-1.0 + x @ weights))))

    def importance(self) -> Mapping[int, float]:
        return {1: 0.8, 2: -0.5, 3: 0.0, 4: 0.3}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Weights(Estimator):
    """Fixed weights: covariates 1, 2 and 4 are used, covariate 3 is not."""

    def fit(self, training: TrainingData) -> FittedEstimator:
        return _Weights()


def simulated(
    columns: Mapping[int, NDArray[np.float64]],
    outcome: NDArray[np.bool_],
    *,
    data_source: pg.DataSource | None,
) -> PredictionData:
    n = outcome.size
    population = pa.table(
        {
            "row_id": pa.array(range(n), pa.int32()),
            "person_id": pa.array(range(1, n + 1), pa.int64()),
            "index_date": pa.array([0] * n, pa.int32()).cast(pa.date32()),
            "outcome": pa.array(outcome, pa.bool_()),
            "days_to_outcome": pa.array([10 if o else None for o in outcome], pa.int32()),
            "days_at_risk": pa.array([365] * n, pa.int32()),
            "follow_up_complete": pa.array([True] * n, pa.bool_()),
            "days_of_prior_observation": pa.array([400] * n, pa.int32()),
            "age": pa.array([50] * n, pa.int16()),
            "sex": pa.array(["female" if i % 2 else "male" for i in range(n)]),
        }
    )
    ids = [1, 2, 3, 4]
    reference = pa.table(
        {
            "covariate_id": pa.array(ids, pa.int64()),
            "name": ["binary a", "binary b", "unused", "lab value"],
            "analysis": ["Concepts"] * 3 + ["Measurements"],
            "concept_id": pa.array([11, 12, 13, 14], pa.int64()),
            "window_start": pa.array([-365] * 4, pa.int32()),
            "window_end": pa.array([-1] * 4, pa.int32()),
            "is_binary": [True, True, True, False],
            "missing_means_zero": [True, True, True, False],
        }
    )
    rows, covariates, values = [], [], []
    for covariate_id, column in columns.items():
        present = (
            np.flatnonzero(column != 0) if covariate_id != 4 else np.flatnonzero(~np.isnan(column))
        )
        rows += present.tolist()
        covariates += [covariate_id] * present.size
        values += column[present].tolist()
    order = np.lexsort((np.array(covariates), np.array(rows)))
    long = pa.table(
        {
            "row_id": pa.array(np.array(rows, dtype=np.int32)[order], pa.int32()),
            "covariate_id": pa.array(np.array(covariates, dtype=np.int64)[order], pa.int64()),
            "value": pa.array(np.array(values, dtype=np.float32)[order], pa.float32()),
        }
    )
    return PredictionData.from_arrow(
        PROBLEM,
        population=population,
        covariates=long,
        covariate_reference=reference,
        source=data_source,
    )


def draw(
    n: int, p_a: float, p_b: float, lab_mean: float, lab_share: float, seed: int
) -> tuple[dict[int, NDArray[np.float64]], NDArray[np.bool_]]:
    rng = np.random.default_rng(seed)
    a = (rng.random(n) < p_a).astype(float)
    b = (rng.random(n) < p_b).astype(float)
    unused = (rng.random(n) < 0.5).astype(float)
    lab = np.where(rng.random(n) < lab_share, rng.normal(lab_mean, 1.0, n), np.nan)
    outcome = rng.random(n) < 1.0 / (1.0 + np.exp(-(-1.0 + 0.8 * a - 0.5 * b)))
    return {1: a, 2: b, 3: unused, 4: lab}, outcome


@pytest.fixture(scope="module")
def weights_model() -> pg.Model:
    columns, outcome = draw(2_000, 0.3, 0.4, 5.0, 0.6, seed=1)
    data = simulated(columns, outcome, data_source=source("site_dev", "Development"))
    return pg.fit(Weights(), data, preprocessing=[])


def test_the_database_of_a_recalibration_is_not_external(
    weights_model: pg.Model, no_bootstrap: None
) -> None:
    # A recalibrated model validated where it was recalibrated reports apparent
    # calibration: it was fitted on these people (review finding T2).
    columns, outcome = draw(2_000, 0.5, 0.2, 5.0, 0.6, seed=3)
    site = source("site_b", "Site B")
    data = simulated(columns, outcome, data_source=site)
    first = pg.validate(weights_model, data)
    assert not first.same_source_as_development
    recalibrated = pg.recalibrate(first, method="intercept", folds=2)
    again = pg.validate(recalibrated.model, data)
    assert again.same_source_as_development
    elsewhere = simulated(columns, outcome, data_source=source("site_c", "Site C"))
    assert not pg.validate(recalibrated.model, elsewhere).same_source_as_development


def test_a_database_without_a_cdm_source_name_is_warned_about(
    weights_model: pg.Model, no_bootstrap: None
) -> None:
    # Without a CDM source name the same-source answer rests on connection names
    # (review finding T3); validate says so, once.
    columns, outcome = draw(1_000, 0.3, 0.4, 5.0, 0.6, seed=4)
    unnamed = simulated(columns, outcome, data_source=source("main", None))
    with pytest.warns(UserWarning, match="no cdm_source_name") as caught:
        pg.validate(weights_model, unnamed)
    assert sum("cdm_source_name" in str(w.message) for w in caught) == 1
    assert "connect(name=" in str(caught[0].message)
    named = simulated(columns, outcome, data_source=source("site_b", "Site B"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pg.validate(weights_model, named)


def test_coverage_lists_absent_shifted_and_present_covariates(
    weights_model: pg.Model, no_bootstrap: None
) -> None:
    # Here nobody has covariate 2, covariate 1 is twice as common, and the lab value is
    # the same as in development.
    columns, outcome = draw(3_000, 0.6, 0.0, 5.0, 0.6, seed=2)
    data = simulated(columns, outcome, data_source=source("site_b", "Site B"))
    validation = pg.validate(weights_model, data)
    coverage = validation.coverage
    assert coverage.column_names == [
        "covariate_id",
        "name",
        "analysis",
        "concept_id",
        "importance",
        "development_mean",
        "validation_mean",
        "status",
    ]
    rows = {row["covariate_id"]: row for row in coverage.to_pylist()}
    # One row per covariate with a non-zero weight; the unused covariate 3 is left out.
    assert sorted(rows) == [1, 2, 4]
    assert [row["covariate_id"] for row in coverage.to_pylist()] == [1, 2, 4]
    assert rows[2]["status"] == "absent" and rows[2]["validation_mean"] == 0.0
    assert rows[2]["importance"] == -0.5
    assert rows[1]["status"] == "shifted"
    assert rows[4]["status"] == "present"
    # The means, recomputed from the simulated columns.
    development_columns, _ = draw(2_000, 0.3, 0.4, 5.0, 0.6, seed=1)
    assert rows[1]["development_mean"] == pytest.approx(development_columns[1].mean())
    assert rows[1]["validation_mean"] == pytest.approx(columns[1].mean())
    lab = columns[4][~np.isnan(columns[4])].astype(np.float32)
    assert rows[4]["validation_mean"] == pytest.approx(float(lab.mean()), rel=1e-6)
    # The standardised mean difference of covariate 1, by hand: above 0.1.
    p_dev, p_val = development_columns[1].mean(), columns[1].mean()
    smd = abs(p_val - p_dev) / np.sqrt((p_dev * (1 - p_dev) + p_val * (1 - p_val)) / 2)
    assert smd > 0.1
    assert validation.same_source_as_development is False
    text = str(validation)
    assert "1 present, 1 shifted, 1 absent" in text
    assert "Absent: binary b" in text and "Shifted: binary a" in text


def test_a_shifted_lab_value_and_an_absent_one(weights_model: pg.Model, no_bootstrap: None) -> None:
    columns, outcome = draw(3_000, 0.3, 0.4, 7.0, 0.6, seed=3)
    data = simulated(columns, outcome, data_source=source("site_c", "Site C"))
    rows = {r["covariate_id"]: r for r in pg.validate(weights_model, data).coverage.to_pylist()}
    assert rows[4]["status"] == "shifted"
    assert rows[1]["status"] == "present" and rows[2]["status"] == "present"
    # A lab value nobody has: absent, and its mean is not zero but missing (imputed).
    columns[4] = np.full(3_000, np.nan)
    data = simulated(columns, outcome, data_source=source("site_c", "Site C"))
    rows = {r["covariate_id"]: r for r in pg.validate(weights_model, data).coverage.to_pylist()}
    assert rows[4]["status"] == "absent" and rows[4]["validation_mean"] is None


def test_without_a_development_mean_no_shift_is_judged(
    weights_model: pg.Model, no_bootstrap: None
) -> None:
    development = weights_model.development
    summary = development.covariate_summary
    blank = summary.set_column(
        summary.column_names.index("mean"), "mean", pa.nulls(summary.num_rows, pa.float64())
    )
    model = weights_model._replace(
        development=dataclasses.replace(development, covariate_summary=blank)
    )
    columns, outcome = draw(3_000, 0.9, 0.0, 9.0, 0.6, seed=4)
    data = simulated(columns, outcome, data_source=source("site_d", "Site D"))
    rows = {r["covariate_id"]: r for r in pg.validate(model, data).coverage.to_pylist()}
    assert rows[1]["development_mean"] is None and rows[1]["status"] == "present"
    assert rows[4]["status"] == "present"
    assert rows[2]["status"] == "absent"


def test_validate_with_data_refuses_arguments_that_choose_what_to_extract(
    weights_model: pg.Model,
) -> None:
    columns, outcome = draw(500, 0.3, 0.4, 5.0, 0.6, seed=5)
    data = simulated(columns, outcome, data_source=None)
    for given in (
        {"target": pg.Cohort(7)},
        {"outcome": pg.Cohort(8)},
        {"cohorts": {1: pg.Cohort(9)}},
        {"cache": "somewhere"},
    ):
        with pytest.raises(SpecError, match="do not apply to data"):
            pg.validate(weights_model, data, **given)  # type: ignore[arg-type]


def test_validate_needs_outcomes(weights_model: pg.Model) -> None:
    columns, _ = draw(200, 0.3, 0.4, 5.0, 0.6, seed=6)
    data = simulated(columns, np.zeros(200, dtype=bool), data_source=None)
    with pytest.raises(DataError, match="too few outcomes"):
        pg.validate(weights_model, data)


def test_validate_accepts_a_survival_model(weights_model: pg.Model, no_bootstrap: None) -> None:
    class _SurvivalWeights(_Weights):
        def predict_risk(
            self, features: Features, *, horizons: Sequence[int] | None = None
        ) -> NDArray[np.float64]:
            base = super().predict_risk(features)
            scale = np.asarray(list(horizons or (365,)), dtype=np.float64)[None, :] / 365.0
            return np.asarray(1.0 - np.exp(-base[:, None] * scale))

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Survival(Weights):
        outcome_type = "survival"  # type: ignore[assignment]

        def fit(self, training: TrainingData) -> FittedEstimator:
            return _SurvivalWeights()

    model = pg.Model._create(
        problem=weights_model.problem,
        covariates=weights_model.covariates,
        estimator=Survival(),
        preprocessing=(),
        fitted_steps=(),
        fitted_estimator=_SurvivalWeights(),
        input_reference=weights_model._input_reference,
        horizons=(180, 365),
        tuning=None,
        cv_predictions=None,
        development=weights_model.development,
        provenance=weights_model.provenance,
    )
    assert model.outcome_type == "survival"
    columns, outcome = draw(200, 0.3, 0.4, 5.0, 0.6, seed=7)
    base_data = simulated(columns, outcome, data_source=None)
    pop = base_data.population
    days_col = pa.array([10 + (i % 150) if o else 365 for i, o in enumerate(outcome)], pa.int32())
    surv_pop = pop.set_column(pop.schema.get_field_index("days_at_risk"), "days_at_risk", days_col)
    surv_data = PredictionData._create(
        problem=base_data.problem,
        covariates=base_data.covariates,
        population=surv_pop,
        attrition=base_data.attrition,
        covariate_data=base_data.covariate_data,
        source=base_data.source,
        provenance=base_data.provenance,
    )
    validation = pg.validate(model, surv_data, horizons=[180, 365])
    assert validation.evaluation.outcome_type == "survival"
    assert validation.predictions.horizons == (180, 365)
    assert validation.coverage.num_rows == 3
    assert validation.evaluation.metric("c_index").value is not None


def test_a_printed_validation_hides_metrics_under_suppressed_counts(
    weights_model: pg.Model, no_bootstrap: None
) -> None:
    columns, _ = draw(300, 0.3, 0.4, 5.0, 0.6, seed=8)
    outcome = np.zeros(300, dtype=bool)
    outcome[[3, 100, 200]] = True
    validation = pg.validate(weights_model, simulated(columns, outcome, data_source=None))
    text = str(validation)
    assert "suppressed (fewer than 5 with or without the outcome)" in text
    for line in text.splitlines():
        if line.strip().startswith(("auroc", "brier", "calibration", "observed", "ici")):
            assert "suppressed" in line, line
    assert "3 with the outcome" not in text
    html_card = validation._repr_html_()
    assert "<table>" in html_card and "suppressed" in html_card
    assert "3 with the outcome" not in html_card
    assert "3" not in repr(validation)


def test_a_result_read_back_without_predictions_says_so(
    weights_model: pg.Model, no_bootstrap: None
) -> None:
    columns, outcome = draw(300, 0.3, 0.4, 5.0, 0.6, seed=9)
    validation = pg.validate(weights_model, simulated(columns, outcome, data_source=None))
    assert validation.predictions.label == "validation"
    assert validation._data is not None
    collected = validation._with_recalibration(None)
    assert collected.predictions is validation.predictions
    stripped = pg.ValidationResult._create(
        model=validation.model,
        problem=validation.problem,
        evaluation=validation.evaluation,
        coverage=validation.coverage,
        diagnostics=validation.diagnostics,
        attrition=validation.attrition,
        source=None,
        same_source_as_development=False,
        predictions=None,
        data=None,
        recalibration=None,
        name="site",
        provenance=validation.provenance,
    )
    with pytest.raises(DataError, match="exports hold no patient-level data"):
        stripped.predictions  # noqa: B018
    with pytest.raises(AttributeError):
        validation.extra = 1  # type: ignore[attr-defined]


def test_the_report_is_written(weights_model: pg.Model, tmp_path: Path, no_bootstrap: None) -> None:
    # The report itself is tested in test_report_validation.py.
    columns, outcome = draw(300, 0.3, 0.4, 5.0, 0.6, seed=10)
    validation = pg.validate(weights_model, simulated(columns, outcome, data_source=None))
    validation.report(tmp_path / "out.html", min_cell_count=5)
    text = (tmp_path / "out.html").read_text(encoding="utf-8")
    assert text.startswith("<!DOCTYPE html>") and 'id="coverage"' in text


# --- Where the model's cohorts are read ----------------------------------------------------


def _cohort_model(*cohort_ids: int) -> pg.Model:
    """A model of age and presence in the given cohorts (Eunomia: 1 to 4)."""
    covariates = Covariates(
        [
            Demographics(age="years", name="demo"),
            CohortPresence(
                cohorts=[pg.Cohort(i) for i in cohort_ids], window=Window(None, 0), name="coh"
            ),
        ]
    )
    weights: dict[str | tuple[str, int], float] = {("demo", -1): 0.02}
    weights.update({("coh", i): 0.5 for i in cohort_ids})
    return pg.Model.from_coefficients(PROBLEM, covariates, coefficients=weights, intercept=-3.0)


def test_an_explicit_target_is_a_cohort_here_and_is_never_mapped(
    cdm: pg.CdmDatabase, no_bootstrap: None
) -> None:
    # The local target 2 is also the id of a model cohort that cohorts maps to 4; before
    # the milestone 4 review validate read cohort 4 as the target (finding T1), while
    # predict read cohort 2.
    model = _cohort_model(2)
    sizes = cdm.cohort_counts([pg.Cohort(2), pg.Cohort(4)])
    assert sizes[2] != sizes[4]
    validation = pg.validate(model, cdm, target=pg.Cohort(2), cohorts={2: pg.Cohort(4)})
    predicted = pg.predict(model, cdm, target=pg.Cohort(2), cohorts={2: pg.Cohort(4)})
    assert validation.attrition.steps[0].entries == sizes[2]
    assert predicted.attrition is not None
    assert predicted.attrition.steps[0].entries == sizes[2]
    assert validation.problem.target == pg.Cohort(2)


def test_the_problem_shows_the_cohorts_read_here(cdm: pg.CdmDatabase, no_bootstrap: None) -> None:
    # A mapped target and an explicit one are the same validation (finding T12).
    model = _cohort_model(4)
    mapped = pg.validate(model, cdm, cohorts={1: pg.Cohort(2)})
    explicit = pg.validate(model, cdm, target=pg.Cohort(2))
    plain = pg.validate(model, cdm)
    assert mapped.problem.target == explicit.problem.target == pg.Cohort(2)
    assert mapped.problem.outcome == pg.Cohort(3)
    assert mapped.attrition.steps[0].entries == cdm.cohort_counts([pg.Cohort(2)])[2]
    assert mapped.provenance.spec_hash == explicit.provenance.spec_hash
    assert mapped.provenance.spec_hash != plain.provenance.spec_hash
    # Giving the target twice, differently, is refused.
    with pytest.raises(SpecError, match="Give the target once"):
        pg.validate(model, cdm, target=pg.Cohort(2), cohorts={1: pg.Cohort(4)})


def test_a_mapping_must_name_cohorts_of_the_model(cdm: pg.CdmDatabase, no_bootstrap: None) -> None:
    # A typo was ignored and the cohort read under its own id (finding T11).
    model = _cohort_model(2, 4)
    for call in (pg.validate, pg.predict):
        with pytest.raises(SpecError, match=r"names no cohort of the model: 5\..*1, 2, 3, 4"):
            call(model, cdm, cohorts={5: pg.Cohort(2)})
        # Two covariate cohorts read from one cohort here would count it twice.
        with pytest.raises(SpecError, match="2, 4 of the model from the same cohort 4"):
            call(model, cdm, cohorts={2: pg.Cohort(4)})
    # A swap is two cohorts read from two cohorts.
    swapped = pg.validate(model, cdm, cohorts={2: pg.Cohort(4), 4: pg.Cohort(2)})
    assert swapped.problem.target == pg.Cohort(1)


# --- Journey 4 on Eunomia ------------------------------------------------------------------


@pytest.mark.cyclops
@pytest.mark.slow
def test_journey_4_runs_as_written_on_eunomia(eunomia_file: Path, tmp_path: Path) -> None:
    pytest.importorskip("cyclops")
    with pg.eunomia() as cdm, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        developed = pg.develop(PROBLEM, cdm, covariates=SMALL, seed=2)
    developed.model.save(tmp_path / "rcri_model", min_cell_count=5)

    # The first block of journey 4, with cohorts 1 and 3 in place of 10 and 11 and
    # without export, which is built next.
    cdm = pg.eunomia()
    try:
        model = pg.Model.load(tmp_path / "rcri_model")

        validation = pg.validate(model, cdm, target=pg.Cohort(1), outcome=pg.Cohort(3))
        print(validation.attrition)
        coverage = validation.coverage
        auroc = validation.evaluation.metric("auroc")
        ratio = validation.evaluation.metric("observed_expected_ratio")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            recalibration = pg.recalibrate(validation, method="slope")
        slope = recalibration.evaluation.metric("calibration_slope")
        recalibration.model.save(tmp_path / "rcri_model_site_a")

        # What the journey promises, checked by another route: the whole target cohort
        # extracted with the model's covariates, predicted, and the AUROC counted pair
        # by pair.
        data = pg.extract(PROBLEM, cdm, covariates=model.covariates)
        risks = pg.predict(model, data, label="train").to_arrow()
    finally:
        cdm.close()

    table = validation.predictions.to_arrow()
    assert table.column("risk").equals(risks.column("risk"))
    risk = np.asarray(risks.column("risk").to_numpy())
    outcome = np.asarray(risks.column("outcome").to_numpy(zero_copy_only=False), dtype=bool)
    pos, neg = risk[outcome], risk[~outcome]
    pairs = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    assert auroc.value == pytest.approx(pairs / (pos.size * neg.size), abs=1e-12)
    assert ratio.value == pytest.approx(outcome.sum() / risk.sum(), rel=1e-12)
    assert validation.evaluation.label == "validation"
    assert validation.attrition.steps[-1].entries == risk.size
    # Eunomia is the database the model was developed on, under the same name.
    assert validation.same_source_as_development
    assert validation.problem == PROBLEM

    # Coverage: one row per covariate the model uses, all present on the same data,
    # with the development means the saved model kept.
    importance = model.importance
    assert importance is not None
    assert (
        coverage.column("covariate_id").to_pylist() == importance.column("covariate_id").to_pylist()
    )
    assert set(coverage.column("status").to_pylist()) == {"present"}
    summary = {r["covariate_id"]: r["mean"] for r in data.covariate_summary().to_pylist()}
    for row in coverage.to_pylist():
        assert row["validation_mean"] == pytest.approx(summary[row["covariate_id"]])
        if row["development_mean"] is not None:
            assert row["development_mean"] == pytest.approx(row["validation_mean"])

    # The recalibrated model is the original followed by the fitted line.
    assert slope.value is not None
    saved = pg.Model.load(tmp_path / "rcri_model_site_a")
    assert saved._adjustment is not None
    assert saved._adjustment.slope == pytest.approx(recalibration.parameters["slope"])
    assert saved._adjustment.intercept == pytest.approx(recalibration.parameters["intercept"])
    text = str(validation)
    assert "not an external validation" in text and "auroc" in text


@pytest.mark.cyclops
@pytest.mark.postgresql
def test_validating_on_a_postgresql_copy_gives_the_same_result(
    eunomia_file: Path, pg_cdm: pg.CdmDatabase
) -> None:
    pytest.importorskip("cyclops")
    with pg.eunomia() as cdm, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pg.develop(PROBLEM, cdm, covariates=SMALL, seed=2).model
        on_duckdb = pg.validate(model, cdm)
    on_postgresql = pg.validate(model, pg_cdm)
    # Another connection name and another dialect, the same database.
    developed_on = model.development.source
    assert developed_on is not None and pg_cdm.source.dialect != developed_on.dialect
    assert on_postgresql.same_source_as_development
    assert _same_source(developed_on, dataclasses.replace(pg_cdm.source, name="site_a"))
    duck = on_duckdb.predictions.to_arrow().sort_by("row_id")
    post = on_postgresql.predictions.to_arrow().sort_by("row_id")
    assert duck.column("person_id").equals(post.column("person_id"))
    assert np.allclose(duck.column("risk").to_numpy(), post.column("risk").to_numpy(), atol=1e-12)
    for name in ("auroc", "brier", "calibration_slope"):
        assert on_postgresql.evaluation.metric(name).value == pytest.approx(
            on_duckdb.evaluation.metric(name).value, abs=1e-9
        )
    assert on_postgresql.coverage.equals(on_duckdb.coverage)


def test_validate_with_explicit_problem_and_rules(
    cdm: pg.CdmDatabase, weights_model: pg.Model, tmp_path: Path, no_bootstrap: None
) -> None:
    cov = Covariates(
        [
            Demographics(),
            CohortPresence(cohorts=[pg.Cohort(2)], window=Window(-365, 0), name="cp"),
        ]
    )
    # Validate simulated PredictionData rejects problem= alongside extract args.
    cols, out = draw(200, 0.3, 0.4, 5.0, 0.6, seed=11)
    sim = simulated(cols, out, data_source=None)
    with pytest.raises(SpecError, match="do not apply to data"):
        pg.validate(weights_model, sim, problem=PROBLEM)

    dev_model = pg.Model.from_coefficients(
        PROBLEM,
        cov,
        coefficients={("demographics", "female"): 0.2, ("cp", 2): 0.3},
    )
    same_rules = pg.Problem(
        target=pg.Cohort(4),
        outcome=pg.Cohort(3),
        time_at_risk=PROBLEM.time_at_risk,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        val_same = pg.validate(dev_model, cdm, problem=same_rules, cohorts={2: pg.Cohort(1)})
    assert not [w for w in caught if "modified Problem rules" in str(w.message)]
    assert val_same.problem == same_rules
    assert val_same.evaluation.n > 0

    # Modified eligibility rules emit a warning, apply during extraction, and show in HTML.
    modified = pg.Problem(
        target=pg.Cohort(4),
        outcome=pg.Cohort(3),
        time_at_risk=PROBLEM.time_at_risk,
        min_prior_observation=0,
        first_entry_only=False,
    )
    with pytest.warns(UserWarning, match="modified Problem rules"):
        val_mod = pg.validate(dev_model, cdm, problem=modified, cohorts={2: pg.Cohort(1)})
    assert val_mod.problem == modified
    assert val_mod.evaluation.n >= val_same.evaluation.n
    html_path = tmp_path / "modified.html"
    val_mod.report(html_path, min_cell_count=0)
    assert "Eligibility rules differ from development" in html_path.read_text()

    # Different time_at_risk fails fast; target/outcome alongside problem or conflicting
    # cohorts fail with SpecError; survival model rejects non-"keep" follow-up rule.
    bad_tar = pg.Problem(
        target=pg.Cohort(4),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 90),
    )
    with pytest.raises(DataError, match="time-at-risk"):
        pg.validate(dev_model, cdm, problem=bad_tar)
    with pytest.raises(SpecError, match="alongside target or outcome"):
        pg.validate(dev_model, cdm, problem=same_rules, target=pg.Cohort(4))
    with pytest.raises(SpecError, match="different cohort for the model's target"):
        pg.validate(dev_model, cdm, problem=same_rules, cohorts={1: pg.Cohort(2)})

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Survival(Weights):
        outcome_type = "survival"  # type: ignore[assignment]

    surv_model = pg.Model._create(
        problem=weights_model.problem,
        covariates=weights_model.covariates,
        estimator=Survival(),
        preprocessing=(),
        fitted_steps=(),
        fitted_estimator=weights_model.fitted_estimator,
        input_reference=weights_model._input_reference,
        horizons=(365,),
        tuning=None,
        cv_predictions=None,
        development=weights_model.development,
        provenance=weights_model.provenance,
    )
    drop_prob = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=PROBLEM.time_at_risk,
        incomplete_follow_up="drop",
    )
    with pytest.raises(SpecError, match="incomplete_follow_up='keep'"):
        pg.validate(surv_model, cdm, problem=drop_prob)
