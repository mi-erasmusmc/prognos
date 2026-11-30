"""Cox models on Eunomia from fitting to predictions: problem P1 of journey 7.

Target 1, outcome 3, time-at-risk 1 to 1825 days, horizons 365, 1095 and 1825. Risks are
checked against values computed by hand from the model's coefficients and baseline
hazard, and against the contract of survival predictions in design/architecture.md.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import prognos as pg
from prognos._backends.survival import CoxFitted
from prognos._errors import DataError, SpecError
from prognos._metrics import adjusted_risk
from prognos._model import survival_grid
from prognos.covariates import CohortPresence, Covariates, Demographics, Window

pytest.importorskip("cyclops")
pytestmark = pytest.mark.cyclops

PROBLEM = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 1825))
HORIZONS = [365, 1095, 1825]


@pytest.fixture(scope="module")
def data(eunomia_file: Path) -> pg.PredictionData:
    with pg.eunomia() as cdm:
        return pg.extract(PROBLEM, cdm)


@pytest.fixture(scope="module")
def partition(data: pg.PredictionData) -> pg.Partition:
    return pg.split(data, seed=3)


@pytest.fixture(scope="module")
def model(data: pg.PredictionData, partition: pg.Partition) -> pg.Model:
    return pg.fit(pg.CoxRegression(), data, partition, seed=3)


def _risk_columns(table: pa.Table) -> list[str]:
    return [name for name in table.column_names if name.startswith("risk_")]


def test_the_grid_is_twenty_rounded_days_up_to_the_last_horizon() -> None:
    assert survival_grid(1825) == tuple(round(k * 1825 / 20) for k in range(1, 21))
    assert survival_grid(1825)[:3] == (91, 182, 274)  # 182.5 rounds to even
    assert survival_grid(10) == tuple(range(1, 11))  # duplicates dropped
    assert survival_grid(2) == (1, 2)  # day 0 is not a day at risk


def test_fit_tunes_the_variance_and_keeps_a_baseline_hazard(model: pg.Model) -> None:
    assert model.outcome_type == "survival"
    assert model.intercept is None
    assert model.horizons == (1825,)
    tuning = model.tuning
    assert tuning is not None and tuning.num_rows >= 2
    assert sum(tuning.column("selected").to_pylist()) == 1
    scores = tuning.column("score").to_pylist()
    best = int(np.argmax(scores))
    assert tuning.column("selected")[best].as_py()
    assert all(math.isfinite(s) and s < 0 for s in scores)
    baseline = model.baseline_hazard
    assert baseline is not None and baseline.column_names == ["day", "cumulative_hazard"]
    days = baseline.column("day").to_numpy()
    hazard = baseline.column("cumulative_hazard").to_numpy()
    assert np.all(np.diff(days) > 0) and np.all(np.diff(hazard) >= 0) and hazard[0] > 0
    assert int(days[-1]) == 1825  # follow-up is truncated at the end of the time-at-risk
    importance = model.importance
    assert importance is not None and importance.num_rows > 0
    assert 0.0 not in importance.column("value").to_pylist()


def test_cv_predictions_follow_the_survival_contract(
    model: pg.Model, partition: pg.Partition
) -> None:
    cv = model.cv_predictions
    assert cv is not None and cv.outcome_type == "survival" and cv.label == "cv"
    assert list(cv.horizons) == [1825]
    table = cv.to_arrow()
    assert table.num_rows == len(partition.train)
    expected = ["risk_1825"] + [f"risk_grid_{d}" for d in survival_grid(1825)]
    assert _risk_columns(table) == expected


def test_predict_gives_hand_computed_risks_by_horizon_and_grid(
    model: pg.Model, data: pg.PredictionData, partition: pg.Partition
) -> None:
    predictions = pg.predict(model, data, rows=partition.test, horizons=[1095, 365, 1825, 365])
    assert list(predictions.horizons) == HORIZONS
    assert predictions.label == "test" and predictions._grid == survival_grid(1825)
    table = predictions.to_arrow()
    grid = [f"risk_grid_{d}" for d in survival_grid(1825)]
    assert _risk_columns(table) == [f"risk_{h}" for h in HORIZONS] + grid
    for name in ("row_id", "person_id", "index_date", "outcome", "days_at_risk", "age", "sex"):
        assert name in table.column_names
    # By hand: the model's own coefficients and baseline table, applied to the
    # preprocessed covariates.
    fitted = model.fitted_estimator
    assert isinstance(fitted, CoxFitted)
    features = model._features(data, np.asarray(table.column("row_id").to_numpy(), np.int64))
    weights = fitted.importance()
    ids = features.reference.column("covariate_id").to_pylist()
    beta = np.array([weights.get(i, 0.0) for i in ids])
    linear = features.to_csr() @ beta
    baseline = model.baseline_hazard
    assert baseline is not None
    days = baseline.column("day").to_numpy()
    hazard = baseline.column("cumulative_hazard").to_numpy()
    for horizon in HORIZONS:
        h0 = hazard[np.searchsorted(days, horizon, side="right") - 1]
        expected = 1 - np.exp(-h0 * np.exp(linear))
        assert np.max(np.abs(table.column(f"risk_{horizon}").to_numpy() - expected)) < 1e-12
    # The horizon and the grid day that coincide carry the same risk; rows never fall.
    assert table.column("risk_365").equals(table.column("risk_grid_365"))
    risk = np.column_stack([table.column(name).to_numpy() for name in grid])
    assert np.all(np.diff(risk, axis=1) >= 0)


def test_predict_defaults_to_the_model_horizons(
    model: pg.Model, data: pg.PredictionData, partition: pg.Partition
) -> None:
    predictions = pg.predict(model, data, rows=partition.test)
    assert list(predictions.horizons) == [1825]
    assert "risk_1825" in predictions.to_arrow().column_names


def test_horizons_outside_the_time_at_risk_or_not_whole_days_are_refused(
    model: pg.Model, data: pg.PredictionData, partition: pg.Partition
) -> None:
    with pytest.raises(DataError, match="outside the time-at-risk, which has 1825 days"):
        pg.predict(model, data, rows=partition.test, horizons=[365, 2000])
    with pytest.raises(SpecError, match="whole number of days"):
        pg.predict(model, data, rows=partition.test, horizons=[0])
    with pytest.raises(SpecError, match="whole number of days"):
        pg.predict(model, data, rows=partition.test, horizons=[36.5])  # type: ignore[list-item]


def test_predict_for_new_people_from_the_database(
    model: pg.Model, data: pg.PredictionData, partition: pg.Partition, cdm: pg.CdmDatabase
) -> None:
    new = pg.predict(model, cdm, outcome=pg.Cohort(3), horizons=HORIZONS)
    assert new.label == "new" and not new.has_outcomes and new.attrition is not None
    table = new.to_arrow()
    assert _risk_columns(table)[:3] == ["risk_365", "risk_1095", "risk_1825"]
    # The same people with the same covariates get the same risks as from the data.
    known = pg.predict(model, data, rows=partition.test, horizons=HORIZONS).to_arrow()
    by_person = {
        (p, d): r
        for p, d, r in zip(
            table.column("person_id").to_pylist(),
            table.column("index_date").to_pylist(),
            table.column("risk_1095").to_pylist(),
            strict=True,
        )
    }
    pairs = [
        (by_person[(p, d)], r)
        for p, d, r in zip(
            known.column("person_id").to_pylist(),
            known.column("index_date").to_pylist(),
            known.column("risk_1095").to_pylist(),
            strict=True,
        )
        if (p, d) in by_person
    ]
    assert len(pairs) > 100
    assert max(abs(a - b) for a, b in pairs) < 1e-12


def test_save_and_load_give_the_same_risks(
    model: pg.Model, data: pg.PredictionData, partition: pg.Partition, tmp_path: Path
) -> None:
    model.save(tmp_path / "cox", min_cell_count=5)
    files = {p.name for p in (tmp_path / "cox" / "estimator").iterdir()}
    assert files == {"estimator.json", "coefficients.parquet", "baseline_hazard.parquet"}
    loaded = pg.Model.load(tmp_path / "cox")
    assert loaded.outcome_type == "survival" and loaded.horizons == model.horizons
    assert loaded.baseline_hazard is not None
    assert loaded.baseline_hazard.equals(model.baseline_hazard)
    assert loaded.tuning is not None and loaded.tuning.equals(model.tuning)
    assert loaded.development.n_outcomes == model.development.n_outcomes
    before = pg.predict(model, data, rows=partition.test, horizons=HORIZONS).to_arrow()
    after = pg.predict(loaded, data, rows=partition.test, horizons=HORIZONS).to_arrow()
    assert before.equals(after)


def test_a_recalibrated_survival_model_adjusts_every_horizon_and_grid_column(
    model: pg.Model, data: pg.PredictionData, partition: pg.Partition, tmp_path: Path
) -> None:
    recalibrated = model._recalibrated(method="slope", intercept=0.3, slope=0.8, source=None)
    before = pg.predict(model, data, rows=partition.test, horizons=HORIZONS).to_arrow()
    after = pg.predict(recalibrated, data, rows=partition.test, horizons=HORIZONS).to_arrow()
    columns = _risk_columns(before)
    assert _risk_columns(after) == columns and len(columns) == 3 + 20
    for name in columns:
        risk = np.clip(before.column(name).to_numpy(), 1e-12, 1 - 1e-12)
        by_hand = 1 - np.exp(-np.exp(0.3 + 0.8 * np.log(-np.log(1 - risk))))
        adjusted = after.column(name).to_numpy()
        assert np.max(np.abs(adjusted - by_hand)) < 1e-12
        assert np.array_equal(
            adjusted, adjusted_risk(before.column(name).to_numpy(), 0.3, 0.8, scale="cloglog")
        )
    recalibrated.save(tmp_path / "recalibrated")
    loaded = pg.Model.load(tmp_path / "recalibrated")
    again = pg.predict(loaded, data, rows=partition.test, horizons=HORIZONS).to_arrow()
    assert again.equals(after)


def test_other_horizons_become_the_model_default_through_replace(model: pg.Model) -> None:
    replaced = model._replace(horizons=[1095, 365, 1825])
    assert replaced.horizons == (365, 1095, 1825)
    assert "Horizons: 365, 1095, 1825 days at risk" in str(replaced)


def test_tuning_metrics_for_binary_models_are_refused(
    data: pg.PredictionData, partition: pg.Partition
) -> None:
    with pytest.raises(SpecError, match="cannot score a survival model"):
        pg.fit(pg.CoxRegression(), data, partition, tuning=pg.Tuning(metric="auroc"))


@pytest.mark.slow
def test_journey_7_develops_a_cox_model_and_evaluates_it_by_horizon(eunomia_file: Path) -> None:
    # design/journeys.md, journey 7, and the acceptance scenario: P1 as a Cox model.
    with pg.eunomia() as cdm, pytest.warns(UserWarning):
        result = pg.develop(PROBLEM, cdm, estimator=pg.CoxRegression(), horizons=HORIZONS)

    # The horizons asked for are the model's, the predictions' and the evaluation's.
    assert tuple(result.model.horizons) == tuple(HORIZONS)
    assert result.model.outcome_type == "survival" and result.model.intercept is None
    assert set(result.evaluation) == {"train", "cv", "test"}
    test = result.evaluation["test"]
    assert test.outcome_type == "survival"
    columns = result.predictions["test"].to_arrow().column_names
    assert all(f"risk_{h}" in columns for h in HORIZONS)

    for name in ("c_index", "c_index_uno", "integrated_brier"):
        value = test.metric(name)
        assert value.value is not None and value.lower < value.value < value.upper, name
    assert 0.5 < test.metric("c_index_uno").value < 0.8
    for horizon in HORIZONS:
        for name in ("auc_at_horizon", "calibration_slope", "ici", "brier"):
            value = test.metric(name, horizon=horizon)
            assert value.value is not None and value.horizon == horizon, (name, horizon)
    # Without a horizon, a metric at a horizon is the one at the last horizon.
    assert test.metric("auc_at_horizon").horizon == HORIZONS[-1]
    # The observed risk by the last horizon is the Kaplan-Meier risk: close to the mean
    # predicted risk for a model evaluated on a random part of its own population.
    assert test.metric("observed_expected_ratio").value == pytest.approx(1.0, abs=0.25)

    # A risk by another horizon inside the time-at-risk, for the test rows.
    predictions = pg.predict(result.model, result.data, rows=result.partition.test, horizons=[730])
    table = predictions.to_arrow()
    assert "risk_730" in table.column_names and predictions.horizons == (730,)
    at_365 = result.predictions["test"].to_arrow().column("risk_365").to_numpy()
    at_1095 = result.predictions["test"].to_arrow().column("risk_1095").to_numpy()
    at_730 = table.column("risk_730").to_numpy()
    assert np.all(at_365 <= at_730 + 1e-15) and np.all(at_730 <= at_1095 + 1e-15)


@pytest.mark.parametrize("metric", ["c_index", "c_index_uno"])
def test_a_cox_model_can_be_tuned_on_concordance(
    metric: str, data: pg.PredictionData, partition: pg.Partition
) -> None:
    # Wired at the merge of the two halves of milestone 5: the concordance of each
    # fold's held-out rows, averaged over the folds.
    estimator = pg.CoxRegression(variance=pg.Choice([0.01, 0.1]))
    model = pg.fit(estimator, data, partition, tuning=pg.Tuning(metric=metric), seed=1)
    assert model.tuning is not None
    scores = model.tuning.column("score").to_pylist()
    assert len(scores) == 2 and all(0.5 < score < 0.9 for score in scores)
    assert sum(model.tuning.column("selected").to_pylist()) == 1
    best = max(range(2), key=scores.__getitem__)
    assert model.tuning.column("selected").to_pylist()[best] is True


def test_a_binary_metric_cannot_tune_a_cox_model(
    data: pg.PredictionData, partition: pg.Partition
) -> None:
    estimator = pg.CoxRegression(variance=pg.Choice([0.01, 0.1]))
    with pytest.raises(SpecError, match="cannot score a survival model"):
        pg.fit(estimator, data, partition, tuning=pg.Tuning(metric="auroc"), seed=1)


# --- A Cox model from published coefficients ------------------------------------------

COVARIATES = Covariates(
    [
        Demographics(age="years", name="demo"),
        CohortPresence(cohorts=[pg.Cohort(4)], window=Window(None, 0), name="nsaid"),
    ]
)
SHORT = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))


def test_a_cox_model_from_coefficients_predicts_by_hand(eunomia_file: Path, tmp_path: Path) -> None:
    baseline = {30: 0.002, 180: 0.01, 365: 0.02}
    model = pg.Model.from_coefficients(
        SHORT,
        COVARIATES,
        coefficients={("demo", -1): 0.02, "nsaid": 0.5},
        intercept=-1.0,
        link="cox",
        baseline_hazard=baseline,
    )
    assert model.outcome_type == "survival" and model.intercept is None
    assert model.horizons == (365,)
    table = model.baseline_hazard
    assert table is not None
    assert table.column("day").to_pylist() == [30, 180, 365]
    with pg.eunomia() as cdm:
        data = pg.extract(SHORT, cdm, covariates=COVARIATES)
    predictions = pg.predict(model, data, horizons=[29, 30, 200, 365], label="validation")
    out = predictions.to_arrow()
    age = out.column("age").to_numpy().astype(float)
    reference = data.covariate_data.reference.to_pylist()
    nsaid_id = next(r["covariate_id"] for r in reference if r["analysis"].startswith("Cohort"))
    long = data.covariate_data.to_arrow()
    with_nsaid = set(
        r
        for r, c in zip(long["row_id"].to_pylist(), long["covariate_id"].to_pylist(), strict=True)
        if c == nsaid_id
    )
    nsaid = np.array([r in with_nsaid for r in out.column("row_id").to_pylist()], dtype=float)
    linear = -1.0 + 0.02 * age + 0.5 * nsaid
    for horizon, h0 in ((29, 0.0), (30, 0.002), (200, 0.01), (365, 0.02)):
        expected = 1 - np.exp(-h0 * np.exp(linear))
        assert np.max(np.abs(out.column(f"risk_{horizon}").to_numpy() - expected)) < 1e-12
    model.save(tmp_path / "published")
    loaded = pg.Model.load(tmp_path / "published")
    assert loaded.outcome_type == "survival"
    assert (
        pg.predict(loaded, data, horizons=[200], label="validation")
        .to_arrow()
        .equals(pg.predict(model, data, horizons=[200], label="validation").to_arrow())
    )


def test_a_horizon_beyond_the_published_baseline_hazard_is_refused(
    eunomia_file: Path,
) -> None:
    model = pg.Model.from_coefficients(
        SHORT, COVARIATES, coefficients={"nsaid": 0.5}, link="cox", baseline_hazard={180: 0.01}
    )
    with pg.eunomia() as cdm:
        data = pg.extract(SHORT, cdm, covariates=COVARIATES)
    with pytest.raises(DataError, match="beyond the follow-up the model's baseline hazard"):
        pg.predict(model, data, label="validation")


def test_fit_with_horizons_none_clamps_when_followup_is_shorter_than_tar(
    data: pg.PredictionData, tmp_path: Path, no_bootstrap: None
) -> None:
    import json

    from prognos._data import PredictionData

    # Synthetic rows with days_at_risk <= 200 inside a TimeAtRisk(1, 1825) problem.
    n_short = 80
    rng = np.random.default_rng(19)
    short_days = rng.integers(20, 201, n_short, dtype=np.int32)
    short_outcome = rng.random(n_short) < 0.3
    short_pop = pa.table(
        {
            "row_id": pa.array(range(n_short), pa.int32()),
            "person_id": pa.array(range(1, n_short + 1), pa.int64()),
            "index_date": pa.array(np.zeros(n_short, dtype="datetime64[D]"), pa.date32()),
            "outcome": pa.array(short_outcome, pa.bool_()),
            "days_to_outcome": pa.array(
                [int(d) if o else None for o, d in zip(short_outcome, short_days, strict=True)],
                pa.int32(),
            ),
            "days_at_risk": pa.array(short_days, pa.int32()),
            "follow_up_complete": pa.array([False] * n_short, pa.bool_()),
            "days_of_prior_observation": pa.array([400] * n_short, pa.int32()),
            "age": pa.array(rng.integers(40, 75, n_short), pa.int16()),
            "sex": pa.array(["female" if i % 2 else "male" for i in range(n_short)]),
        }
    )
    cov_ref = pa.table(
        {
            "covariate_id": pa.array([101], pa.int64()),
            "name": pa.array(["sex = female"]),
            "analysis": pa.array(["Demographics"]),
            "concept_id": pa.array([0], pa.int64()),
            "window_start": pa.array([None], pa.int32()),
            "window_end": pa.array([None], pa.int32()),
            "is_binary": pa.array([True]),
            "missing_means_zero": pa.array([True]),
        }
    )
    female_rows = [i for i in range(n_short) if i % 2]
    short_cov = pa.table(
        {
            "row_id": pa.array(female_rows, pa.int32()),
            "covariate_id": pa.array([101] * len(female_rows), pa.int64()),
            "value": pa.array([1.0] * len(female_rows), pa.float32()),
        }
    )
    short_data = PredictionData.from_arrow(
        data.problem,
        population=short_pop,
        covariates=short_cov,
        covariate_reference=cov_ref,
    )
    short_part = pg.split(short_data, seed=3)
    fitted = pg.fit(pg.CoxRegression(), short_data, short_part, horizons=None, seed=3)
    train_days = short_days[np.asarray(short_part.train, dtype=np.int64)]
    assert fitted.horizons == (int(np.max(train_days)),)

    # Non-"keep" data is refused by predict and validate on survival models.
    drop_data = PredictionData.from_arrow(
        pg.Problem(
            target=data.problem.target,
            outcome=data.problem.outcome,
            time_at_risk=data.problem.time_at_risk,
            incomplete_follow_up="drop",
        ),
        population=data.population,
        covariates=data.covariate_data.to_arrow(),
        covariate_reference=data.covariate_data.reference,
    )
    with pytest.raises(SpecError, match="incomplete_follow_up='keep'"):
        pg.predict(fitted, drop_data)
    with pytest.raises(SpecError, match="incomplete_follow_up='keep'"):
        pg.validate(fitted, drop_data)

    # Validation provenance spec_hash differs across distinct requested survival horizons.
    full_part = pg.split(data, seed=3)
    full_cox = pg.fit(pg.CoxRegression(), data, full_part, seed=3)
    val_a = pg.validate(full_cox, data, horizons=[365])
    val_b = pg.validate(full_cox, data, horizons=[1095])
    assert val_a.provenance.spec_hash != val_b.provenance.spec_hash

    # Predictions._grid survives save_validation/load_validation and legacy metadata without 'grid'.
    from prognos._results import load_validation, save_validation
    from prognos._validation import assembled

    val_dir = tmp_path / "val_grid"
    save_validation(val_a, val_dir)
    reloaded = assembled(load_validation(val_dir))
    assert reloaded.predictions._grid == val_a.predictions._grid
    assert pg.evaluate(reloaded.predictions).metric("integrated_brier").value == pytest.approx(
        val_a.evaluation.metric("integrated_brier").value
    )
    meta_file = val_dir / "result.json"
    meta = json.loads(meta_file.read_text())
    meta["predictions"].pop("grid", None)
    meta_file.write_text(json.dumps(meta, indent=2))
    legacy_reloaded = assembled(load_validation(val_dir))
    assert legacy_reloaded.predictions._grid == val_a.predictions._grid
