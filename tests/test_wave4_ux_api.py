"""Wave 4 UX & API remediation tests: workflow, catalogue, persistence, plots & reports."""

from __future__ import annotations

import builtins
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pyarrow as pa
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

import prognos as pg
from prognos._db.covariates import run_analyses
from prognos._errors import DataError, SpecError
from prognos._evaluation import Evaluation
from prognos.covariates import (
    CohortPresence,
    ConceptCounts,
    Concepts,
    CovariateAnalysis,
    Covariates,
    Demographics,
    Events,
    MeasurementValues,
    RiskScore,
    Window,
)
from prognos.extend import (
    DataError as ExtendDataError,
)
from prognos.extend import (
    Estimator,
    ExtractionContext,
    Features,
    FittedEstimator,
    Metric,
    OutcomeType,
    PreprocessingStep,
    TrainingData,
)
from prognos.models import (
    CoxRegression,
    LogisticRegression,
    SklearnClassifier,
    Transformer,
)
from prognos.preprocessing import Impute, Normalize, RemoveRareCovariates

PROBLEM = pg.Problem(
    target=pg.Cohort(1),
    outcome=pg.Cohort(3),
    time_at_risk=pg.TimeAtRisk(1, 365),
    name="gi_bleed",
)


def _with_demographics(
    data: pg.PredictionData, sex: NDArray[Any], age: NDArray[Any]
) -> pg.PredictionData:
    pop = data.population
    pop = pop.set_column(
        pop.schema.get_field_index("sex"), "sex", pa.array(sex.tolist(), pa.string())
    )
    pop = pop.set_column(
        pop.schema.get_field_index("age"), "age", pa.array(age.tolist(), pa.float64())
    )
    object.__setattr__(data, "_population", pop)
    return data


def _synthetic_binary_data(n: int = 160, seed: int = 11) -> pg.PredictionData:
    rng = np.random.default_rng(seed)
    x0 = rng.binomial(1, 0.4, size=n).astype(np.float32)
    x1 = rng.binomial(1, 0.35, size=n).astype(np.float32)
    x2 = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    x3 = rng.binomial(1, 0.5, size=n).astype(np.float32)
    X = csr_matrix(np.column_stack([x0, x1, x2, x3]))
    logits = -0.8 + 1.4 * x0 - 1.0 * x1 + 0.6 * x2
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = rng.uniform(size=n) < probs
    if y.sum() < 12:
        y[:12] = True
    if (~y).sum() < 12:
        y[-12:] = False
    sex = np.where(np.arange(n) % 2 == 0, "female", "male")
    age = np.where(np.arange(n) % 3 == 0, 55.0, 65.0)
    days = np.full(n, 365, dtype=np.int64)
    return _with_demographics(
        pg.PredictionData.from_csr(
            X,
            outcome=y,
            days_at_risk=days,
            problem=PROBLEM,
        ),
        sex,
        age,
    )


def _synthetic_survival_data(n: int = 200, seed: int = 23) -> pg.PredictionData:
    rng = np.random.default_rng(seed)
    x0 = rng.binomial(1, 0.4, size=n).astype(np.float32)
    x1 = rng.binomial(1, 0.35, size=n).astype(np.float32)
    x2 = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    X = csr_matrix(np.column_stack([x0, x1, x2]))
    rate = np.exp(-5.8 + 1.2 * x0 - 0.8 * x1 + 0.5 * x2)
    event_time = np.maximum(1, rng.exponential(1.0 / rate).astype(np.int64))
    censor_time = rng.integers(120, 420, size=n, dtype=np.int64)
    outcome = (event_time <= 365) & (event_time <= censor_time)
    days = np.minimum(np.minimum(event_time, censor_time), 365)
    sex = np.where(np.arange(n) % 2 == 0, "female", "male")
    age = np.where(np.arange(n) % 2 == 0, 52.0, 67.0)
    return _with_demographics(
        pg.PredictionData.from_csr(
            X,
            outcome=outcome,
            days_at_risk=days,
            problem=PROBLEM,
        ),
        sex,
        age,
    )


@dataclass(frozen=True)
class _MeanRiskBinary(Metric):
    name: ClassVar[str] = "mean_risk_w4"
    outcome_type: ClassVar[OutcomeType] = "binary"

    def compute(
        self,
        risk: NDArray[np.float64],
        outcome: NDArray[np.bool_],
        days_at_risk: NDArray[np.int64],
        *,
        horizon: int | None = None,
    ) -> float:
        del outcome, days_at_risk, horizon
        return float(np.mean(risk))


@dataclass(frozen=True)
class _OverallSurvivalRisk(Metric):
    name: ClassVar[str] = "overall_surv_risk"
    outcome_type: ClassVar[OutcomeType] = "survival"
    per_horizon: ClassVar[bool] = False

    def compute(
        self,
        risk: NDArray[np.float64],
        outcome: NDArray[np.bool_],
        days_at_risk: NDArray[np.int64],
        *,
        horizon: int | None = None,
    ) -> float:
        del outcome, days_at_risk
        assert horizon is None
        return float(np.mean(risk))


@dataclass(frozen=True)
class _PerHorizonSurvivalRisk(Metric):
    name: ClassVar[str] = "per_h_surv_risk"
    outcome_type: ClassVar[OutcomeType] = "survival"

    def compute(
        self,
        risk: NDArray[np.float64],
        outcome: NDArray[np.bool_],
        days_at_risk: NDArray[np.int64],
        *,
        horizon: int | None = None,
    ) -> float:
        del outcome, days_at_risk
        assert horizon is not None
        return float(np.mean(risk))


class _ConstantFitted(FittedEstimator):
    def __init__(self, p: float, *, survival: bool = False) -> None:
        self._p = p
        self._survival = survival

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        if self._survival:
            assert horizons is not None
            cols = [
                np.clip(
                    self._p * (h / max(horizons))
                    + 0.05 * features.to_csr()[:, 0].toarray().ravel(),
                    0.01,
                    0.99,
                )
                for h in horizons
            ]
            return np.column_stack(cols)
        x0 = features.to_csr()[:, 0].toarray().ravel()
        return np.clip(self._p + 0.1 * x0, 0.01, 0.99)


@dataclass(frozen=True, slots=True, kw_only=True)
class _DummyEstimator(Estimator):
    parallel_folds: ClassVar[bool] = True
    alpha: float | pg.Search[float] = 0.2

    def fit(self, training: TrainingData) -> FittedEstimator:
        assert isinstance(self.alpha, (int, float))
        p = float(np.clip(np.mean(training.outcome) * (0.5 + self.alpha), 0.05, 0.95))
        return _ConstantFitted(p)


@dataclass(frozen=True, slots=True, kw_only=True)
class _DummySurvivalEstimator(Estimator):
    outcome_type: ClassVar[OutcomeType] = "survival"
    alpha: float = 0.3

    def fit(self, training: TrainingData) -> FittedEstimator:
        return _ConstantFitted(float(np.clip(np.mean(training.outcome), 0.1, 0.8)), survival=True)


# ---------------------------------------------------------------------------
# Step 2: Workflow parity, accessors, Arrow PyCapsule interop & lazy caching
# ---------------------------------------------------------------------------


@pytest.mark.cyclops
def test_workflow_parity_develop_validate_recalibrate(tmp_path: Path) -> None:
    data = _synthetic_binary_data(n=180, seed=1)
    dev = pg.develop(
        PROBLEM,
        data,
        estimator=_DummyEstimator(),
        split=pg.Split(test_fraction=0.25, folds=2),
        subgroups=("sex",),
        extra_metrics=[_MeanRiskBinary()],
        confidence_level=0.90,
        bootstrap_samples=0,
        seed=3,
    )
    assert dev.analysis.subgroups == ("sex",)
    assert dev.analysis.confidence_level == 0.90
    assert dev.analysis.bootstrap_samples == 0
    assert dev.evaluation["test"].confidence_level == 0.90
    assert dev.evaluation["test"].bootstrap_samples == 0
    sub_names = dev.evaluation["test"].subgroups.column("subgroup").to_pylist()
    assert all(s.startswith("sex=") for s in sub_names)
    assert dev.evaluation["test"].metric("mean_risk_w4", subgroup="sex=female").value is not None

    # Validate parity: data, source, name, subgroups, confidence_level, bootstrap_samples, save/load
    val = pg.validate(
        dev.model,
        data,
        subgroups=("sex",),
        extra_metrics=[_MeanRiskBinary()],
        confidence_level=0.90,
        bootstrap_samples=0,
        seed=5,
    )
    assert val.data is data
    assert val.source is None
    assert val.name is None
    assert val.evaluation.confidence_level == 0.90
    assert val.evaluation.bootstrap_samples == 0
    assert val.evaluation.metric("mean_risk_w4", subgroup="sex=female").value is not None

    # Pre-DB validation catches bad horizons / confidence_level before touching DB
    with pytest.raises(SpecError, match="binary"):
        pg.validate(dev.model, data, horizons=[90])
    with pytest.raises(SpecError, match="confidence"):
        pg.validate(dev.model, data, confidence_level=1.5)

    # Recalibration preserves extra_metrics and subgroups from ValidationResult
    recal = pg.recalibrate(val, method="intercept", folds=2, seed=7)
    assert recal.evaluation.metric("mean_risk_w4").value is not None
    recal_subs = recal.evaluation.subgroups.column("subgroup").to_pylist()
    assert all(s.startswith("sex=") for s in recal_subs)

    # ValidationResult.save / load round-trip with a serializable built-in estimator
    lin = pg.fit(LogisticRegression(variance=1.0), data, seed=0)
    val2 = pg.validate(lin, data, subgroups=("sex",), bootstrap_samples=0, seed=1)
    saved = val2.save(tmp_path / "val_saved")
    assert saved == tmp_path / "val_saved"
    loaded_val = pg.ValidationResult.load(saved)
    assert loaded_val.evaluation.metric("auroc").value == pytest.approx(
        val2.evaluation.metric("auroc").value
    )


def test_diagnostics_accessors_and_arrow_c_stream() -> None:
    data = _synthetic_binary_data(n=120, seed=2)
    diag = pg.diagnose(data, outcome_type="survival")
    assert isinstance(diag.check("sample_size.events_per_parameter"), pg.types.Check)
    with pytest.raises(KeyError, match="no_such_check"):
        diag.check("no_such_check")
    assert all(c.status == "fail" for c in diag.failures)
    assert all(c.status == "warn" for c in diag.warnings)
    arrow_diag = pa.table(diag)
    assert arrow_diag.equals(diag.to_arrow())


@pytest.mark.cyclops
def test_accessors_arrow_pycapsule_and_lazy_caching() -> None:
    data = _synthetic_binary_data(n=100, seed=3)
    assert len(data) == 100
    assert data.n == 100
    assert data.n_outcomes == int(data.population.column("outcome").to_numpy().sum())
    mat = data.to_csr()
    assert mat.shape == (100, 4)

    # Arrow C Stream on Attrition, CovariateData, Partition, Predictions, Features
    assert pa.table(data.attrition).equals(data.attrition.to_arrow())
    assert pa.table(data.covariate_data).equals(data.covariate_data.to_arrow())

    part = pg.split(data, pg.Split(test_fraction=0.2, folds=2), seed=0)
    assert part.unused.size == 0
    assert pa.table(part).equals(part.to_arrow())

    features = Features.from_csr(mat, data.covariate_data.reference)
    assert pa.table(features).equals(features.to_arrow())

    model = pg.fit(LogisticRegression(variance=1.0), data, seed=0)
    assert model.importance is model.importance  # cached

    preds = pg.predict(model, data)
    assert len(preds) == 100
    assert preds.n == 100
    assert pa.table(preds).equals(preds.to_arrow())

    ev = pg.evaluate(preds, bootstrap_samples=0)
    assert ev.metrics is ev.metrics  # cached


def test_study_grid_expansion_and_survival_compare_default() -> None:
    covs_a = Covariates([Demographics()])
    covs_b = Covariates([Demographics(age="years")])
    study = pg.Study.grid(
        name="grid-w4",
        problems=[PROBLEM],
        covariates={"std": covs_a, "years": covs_b},
        estimators={"lr": LogisticRegression()},
        preprocessing=[RemoveRareCovariates(0.01)],
        extra_metrics=[_MeanRiskBinary()],
        max_persons=500,
        description="Grid with extra params",
    )
    assert study.description == "Grid with extra params"
    assert len(study.analyses) == 2
    assert all(a.max_persons == 500 for a in study.analyses)
    assert all(a.preprocessing == (RemoveRareCovariates(0.01),) for a in study.analyses)
    assert all(a.extra_metrics == (_MeanRiskBinary(),) for a in study.analyses)

    # Survival-only StudyResult.compare() defaults to c_index_uno
    sdata = _synthetic_survival_data(n=180, seed=4)
    sdev = pg.develop(
        PROBLEM,
        sdata,
        estimator=_DummySurvivalEstimator(),
        split=pg.Split(test_fraction=0.25, folds=2),
        horizons=[180, 365],
        bootstrap_samples=0,
        seed=2,
    )
    sres = pg.StudyResult._create(
        name="surv-study", developments=[sdev], failures=[], min_cell_count=5
    )
    assert sres.name == "surv-study"
    assert sres.min_cell_count == 5
    assert sres.failures is sres.failures  # cached
    compared = sres.compare()
    assert compared.num_rows == 1
    assert compared.column("value")[0].as_py() == pytest.approx(
        sdev.evaluation["test"].metric("c_index_uno").value
    )


# ---------------------------------------------------------------------------
# Step 3: Persistence safety, paths, UTF-8 & pre-DB validation
# ---------------------------------------------------------------------------


@pytest.mark.cyclops
def test_persistence_paths_atomic_kind_guard_and_corrupt_cache(tmp_path: Path) -> None:
    data = _synthetic_binary_data(n=80, seed=6)

    # Invalid path type raises SpecError
    with pytest.raises(SpecError, match="path"):
        data.save(123)  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="path"):
        data.save("")

    # save returns Path
    saved = data.save(tmp_path / "pdata")
    assert saved == tmp_path / "pdata"

    # Kind guard: refusing to overwrite a Model directory with PredictionData.save
    model = pg.fit(LogisticRegression(variance=1.0), data, seed=0)
    model_dir = model.save(tmp_path / "my_model", min_cell_count=0)
    assert model_dir == tmp_path / "my_model"
    with pytest.raises(DataError, match="model"):
        data.save(model_dir)
    # Model directory remains intact!
    assert (model_dir / "model.json").is_file()

    # Corrupt cache file raises DataError rather than raw Arrow/JSON error
    corrupt_dir = tmp_path / "corrupt_pdata"
    data.save(corrupt_dir)
    (corrupt_dir / "data.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(DataError):
        pg.PredictionData.load(corrupt_dir)

    # StudyResult.export min_cell_count is raise-only
    dev = pg.develop(
        PROBLEM,
        data,
        estimator=_DummyEstimator(),
        split=pg.Split(test_fraction=0.25, folds=2),
        bootstrap_samples=0,
        seed=1,
    )
    sres = pg.StudyResult._create(name="s", developments=[dev], failures=[], min_cell_count=5)
    with pytest.raises(SpecError, match="minimum"):
        sres.export(tmp_path / "out.zip", min_cell_count=2)


@pytest.mark.cyclops
def test_problem_cohort_partition_and_predict_defensive_checks() -> None:
    # prior_outcome="keep" with prior_outcome_lookback=<int> refused
    with pytest.raises(SpecError, match="prior_outcome_lookback"):
        pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
            prior_outcome="keep",
            prior_outcome_lookback=30,
        )

    # Cohort JSON canonicalization ignores key order
    c1 = pg.Cohort(definition='{"b": 2, "a": 1}')
    c2 = pg.Cohort(definition='{"a": 1, "b": 2}')
    assert c1 == c2
    assert c1.definition == c2.definition

    # Partition.fold on 0-fold split has clean message (no "0 to -1")
    data = _synthetic_binary_data(n=80, seed=7)
    part = pg.Partition.from_arrow(
        pa.table(
            {
                "row_id": pa.array([0, 1], pa.int64()),
                "person_id": pa.array([10, 20], pa.int64()),
                "part": pa.array(["test", "test"], pa.string()),
            }
        )
    )
    with pytest.raises(SpecError) as caught:
        part.fold(0)
    assert "-1" not in str(caught.value)

    # predict() dense numpy hint and upfront label check
    model = pg.fit(LogisticRegression(variance=1.0), data, seed=0)
    with pytest.raises(SpecError, match="csr_matrix"):
        pg.predict(model, np.zeros((5, 4)))  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="label"):
        pg.predict(model, data, label="bogus")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Step 4: Catalogue & extension ergonomics
# ---------------------------------------------------------------------------


def test_catalogue_ergonomics_positional_helpers_and_default_allow_index_day() -> None:
    # No-op Demographics refused
    with pytest.raises(SpecError, match="no demographic"):
        Demographics(age="none", sex=False)

    # Positional single-selector arguments work alongside keyword calls
    assert Concepts("condition") == Concepts(domain="condition")
    assert ConceptCounts("visit") == ConceptCounts(domain="visit")
    assert RiskScore("charlson") == RiskScore(score="charlson")
    assert CohortPresence([pg.Cohort(1)]) == CohortPresence(cohorts=[pg.Cohort(1)])
    assert RemoveRareCovariates(0.01) == RemoveRareCovariates(min_fraction=0.01)
    assert Normalize("robust") == Normalize(method="robust")
    assert Impute("mean") == Impute(method="mean")

    # Covariates.add / without / replace preserve exclude_concepts & exclude_descendants
    base = Covariates.default(exclude_concepts=[1118084], exclude_descendants=False)
    added = base.add(ConceptCounts("visit", name="visits"))
    assert len(added.analyses) == len(base.analyses) + 1
    assert added.exclude_concepts == (1118084,)
    assert added.exclude_descendants is False

    dropped = added.without(RiskScore, "visits")
    assert not any(isinstance(a, RiskScore) for a in dropped.analyses)
    assert not any(a.name == "visits" for a in dropped.analyses)
    assert dropped.exclude_concepts == (1118084,)

    replaced = base.replace(Demographics, Demographics(age="years", sex=True))
    assert isinstance(replaced.analyses[0], Demographics)
    assert replaced.analyses[0].age == "years"
    with pytest.raises(SpecError, match="No analysis"):
        base.replace("missing_name", Demographics())
    with pytest.raises(SpecError, match="Multiple analyses"):
        base.replace(Concepts, Concepts("condition"))

    # Covariates.default(end_day=0, allow_index_day=True)
    idx_covs = Covariates.default(end_day=0, allow_index_day=True)
    windowed = [a for a in idx_covs.analyses if a.window is not None]
    assert all(a.allow_index_day for a in windowed)
    with pytest.raises(SpecError, match="allow_index_day"):
        Covariates.default(end_day=-1, allow_index_day=True)


def test_include_concepts_filtering_and_custom_sql_column_validation(
    cdm: pg.CdmDatabase,
) -> None:
    # Extract all condition concepts on Eunomia, then extract with include_concepts subset
    all_covs = Covariates([Concepts("condition", window=Window(-365, -1))])
    full = pg.extract(PROBLEM, cdm, covariates=all_covs, max_persons=60, seed=0)
    cond_ids = [
        int(r["concept_id"])
        for r in full.covariate_data.reference.to_pylist()
        if r["concept_id"] is not None
    ]
    assert len(cond_ids) >= 2
    keep_two = cond_ids[:2]

    subset_covs = Covariates(
        [Concepts("condition", window=Window(-365, -1), include_concepts=keep_two)]
    )
    subset = pg.extract(PROBLEM, cdm, covariates=subset_covs, max_persons=60, seed=0)
    subset_cids = {int(r["concept_id"]) for r in subset.covariate_data.reference.to_pylist()}
    assert subset_cids.issubset(set(keep_two))
    assert len(subset_cids) >= 1
    # Covariate IDs match full extraction so models stay compatible!
    full_map = {
        int(r["concept_id"]): int(r["covariate_id"])
        for r in full.covariate_data.reference.to_pylist()
        if r["concept_id"] is not None
    }
    for r in subset.covariate_data.reference.to_pylist():
        assert int(r["covariate_id"]) == full_map[int(r["concept_id"])]

    # Overlapping include_concepts refused at construction
    with pytest.raises(SpecError, match="overlap"):
        Covariates(
            [
                Concepts("condition", include_concepts=[keep_two[0]]),
                Concepts("condition", include_concepts=keep_two),
            ]
        )
    # Disjoint include_concepts allowed when ancestors=False
    Covariates(
        [
            Concepts("condition", include_concepts=[keep_two[0]]),
            Concepts("condition", include_concepts=[keep_two[1]]),
        ]
    )

    # MeasurementValues & Events include_concepts SQL
    ctx = ExtractionContext(dialect="duckdb", cdm_schema=cdm.cdm_schema, cohort_table="c")
    assert "cdm" in ctx.cdm_table("visit_occurrence") or "visit_occurrence" in ctx.cdm_table(
        "visit_occurrence"
    )
    assert "CAST" in ctx.cast_float("1").upper()
    msql = MeasurementValues(include_concepts=[3004249]).build_sql(ctx)
    assert "3004249" in msql
    esql = Events(domains=["condition"], include_concepts=keep_two).build_sql(ctx)
    assert str(keep_two[0]) in esql

    # Custom CovariateAnalysis returning wrong columns raises 4-part DataError (not KeyError)
    @dataclass(frozen=True, slots=True, kw_only=True)
    class _BadColumnsAnalysis(CovariateAnalysis):
        def build_sql(self, context: ExtractionContext) -> str:
            return f"SELECT c.row_id AS row_id, 1 AS wrong_col FROM {context.cohort_table} c"

    d = cdm._adapter.dialect
    cdm._adapter.execute(
        d.create_temp_table(
            "w4_bad_col_cohort",
            "SELECT 0 AS row_id, 1 AS person_id, DATE '2015-01-01' AS index_date",
        )
    )
    bad_ctx = ExtractionContext(
        dialect=d.name, cdm_schema=cdm.cdm_schema, cohort_table=d.quote("w4_bad_col_cohort")
    )
    with pytest.raises(DataError, match="covariate_key"):
        run_analyses(cdm._adapter, [_BadColumnsAnalysis()], bad_ctx)


def test_models_extensions_and_survival_extra_metrics() -> None:
    assert ExtendDataError is DataError

    # Transformer divisibility checked across Choice combinations
    with pytest.raises(SpecError, match="divisible"):
        Transformer(token_size=pg.Choice([64, 100]), heads=pg.Choice([4, 8]))
    Transformer(token_size=pg.Choice([64, 128]), heads=pg.Choice([4, 8]))

    # LogisticRegression & CoxRegression allow searchable penalty
    lr_search = LogisticRegression(penalty=pg.Choice(["lasso", "ridge"]), variance=1.0)
    assert lr_search.search_space() == {"penalty": pg.Choice(("lasso", "ridge"))}
    assert lr_search.apply_params({"penalty": "ridge"}).penalty == "ridge"
    cox_search = CoxRegression(penalty=pg.Choice(["lasso", "ridge"]), variance=1.0)
    assert "penalty" in cox_search.search_space()

    # PreprocessingStep public search_space / apply_params
    @dataclass(frozen=True, slots=True, kw_only=True)
    class _ParamStep(PreprocessingStep):
        k: int | pg.Search[int] = pg.Choice([1, 2])

    step = _ParamStep()
    assert step.search_space() == {"k": pg.Choice((1, 2))}
    assert replace(step, k=2) == step.apply_params({"k": 2})

    # Public Estimator.parallel_folds / search_space / apply_params
    est = _DummyEstimator(alpha=pg.Choice([0.1, 0.3]))
    assert est.parallel_folds is True
    assert est.search_space() == {"alpha": pg.Choice((0.1, 0.3))}
    data = _synthetic_binary_data(n=100, seed=8)
    part = pg.split(data, pg.Split(test_fraction=0.2, folds=2), seed=0)
    fitted = pg.fit(est, data, part, seed=0)
    assert fitted.tuning is not None and fitted.tuning.num_rows == 2

    # Survival extra_metrics: per_horizon=False (once overall) + per_horizon=True + subgroups
    sdata = _synthetic_survival_data(n=180, seed=9)
    sdev = pg.develop(
        PROBLEM,
        sdata,
        estimator=_DummySurvivalEstimator(),
        split=pg.Split(test_fraction=0.25, folds=2),
        horizons=[180, 365],
        extra_metrics=[_OverallSurvivalRisk(), _PerHorizonSurvivalRisk()],
        subgroups=("sex",),
        bootstrap_samples=10,
        seed=4,
    )
    ev = sdev.evaluation["test"]
    overall = ev.metric("overall_surv_risk")
    assert overall.horizon is None and overall.value is not None
    assert overall.lower is not None and overall.upper is not None
    sub_overall = ev.metric("overall_surv_risk", subgroup="sex=female")
    assert sub_overall.horizon is None and sub_overall.value is not None
    assert ev.metric("per_h_surv_risk", horizon=180, subgroup="sex=female").value is not None
    assert ev.metric("per_h_surv_risk", horizon=365, subgroup="sex=male").value is not None


def test_sklearn_eager_search_param_validation() -> None:
    class _FakeClf:
        def fit(self, X: object, y: object) -> _FakeClf:
            return self

        def predict_proba(self, X: object) -> NDArray[np.float64]:
            return np.zeros((1, 2))

        def get_params(self, deep: bool = True) -> dict[str, Any]:
            return {"max_depth": 3}

        def set_params(self, **params: object) -> _FakeClf:
            return self

    with pytest.raises(SpecError, match="bogus_param"):
        SklearnClassifier(_FakeClf(), search={"bogus_param": pg.Choice([1, 2])})
    ok = SklearnClassifier(_FakeClf(), search={"max_depth": pg.Choice([2, 4])})
    assert ok.search_space() == {"max_depth": pg.Choice((2, 4))}


# ---------------------------------------------------------------------------
# Step 5: Plots & HTML reports polish
# ---------------------------------------------------------------------------


def test_plots_ax_figsize_suppressed_subgroups_and_study_plot() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    data = _synthetic_binary_data(n=180, seed=10)
    dev = pg.develop(
        PROBLEM,
        data,
        estimator=_DummyEstimator(),
        split=pg.Split(test_fraction=0.25, folds=2),
        subgroups=("sex",),
        bootstrap_samples=0,
        seed=1,
    )
    ev = dev.evaluation["test"]

    # Custom figsize
    fig = ev.plot("roc", figsize=(7.0, 5.5))
    assert tuple(round(x, 1) for x in fig.get_size_inches()) == (7.0, 5.5)

    # Custom single ax
    host = Figure(figsize=(8, 4))
    FigureCanvasAgg(host)
    ax1, ax2 = host.subplots(1, 2)
    ret = ev.plot("roc", ax=ax1)
    assert ret is host
    ev.plot("decision_curve", ax=ax2)

    # 2-panel plot accepts pair of axes, refuses single axis
    host2 = Figure(figsize=(8, 4))
    FigureCanvasAgg(host2)
    pair = host2.subplots(2, 1)
    assert ev.plot("calibration", ax=pair) is host2
    with pytest.raises(SpecError, match="two panels"):
        ev.plot("calibration", ax=ax1)
    with pytest.raises(SpecError, match="both ax and figsize"):
        ev.plot("roc", ax=ax1, figsize=(5.0, 5.0))

    # Subgroups plot distinguishes "suppressed" vs "not estimated"
    rows = []
    for r in ev.metrics.to_pylist():
        mv = ev.metric(r["metric"], subgroup=r["subgroup"])
        if mv.subgroup == "sex=female" and mv.metric == "auroc":
            mv = replace(mv, value=None, lower=None, upper=None, reason="suppressed")
        elif mv.subgroup == "sex=male" and mv.metric == "auroc":
            mv = replace(mv, value=None, lower=None, upper=None, reason="constant risks")
        rows.append(mv)
    ev_sup = Evaluation._create(
        outcome_type="binary",
        label="test",
        n=ev.n,
        n_outcomes=ev.n_outcomes,
        values=rows,
        calibration=ev.calibration,
        calibration_curve=ev.calibration_curve,
        thresholds=ev.thresholds,
        confidence_level=ev.confidence_level,
        subgroups=ev.subgroups,
    )
    sub_fig = ev_sup.plot("subgroups")
    all_texts = " ".join(t.get_text() for a in sub_fig.axes for t in a.texts)
    assert "suppressed" in all_texts
    assert "not estimated" in all_texts

    # StudyResult.plot() forest plot with custom ax and figsize
    sres = pg.StudyResult._create(name="s", developments=[dev], failures=[])
    f1 = sres.plot(figsize=(8.0, 3.0))
    assert tuple(round(x, 1) for x in f1.get_size_inches()) == (8.0, 3.0)
    host3 = Figure(figsize=(6, 3))
    FigureCanvasAgg(host3)
    ax3 = host3.add_subplot()
    assert sres.plot("brier", ax=ax3) is host3
    assert matplotlib is not None


def test_html_reports_nav_all_horizons_to_html_and_single_no_matplotlib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Multi-horizon survival development & validation reports
    sdata = _synthetic_survival_data(n=200, seed=12)
    sdev = pg.develop(
        PROBLEM,
        sdata,
        estimator=_DummySurvivalEstimator(),
        split=pg.Split(test_fraction=0.25, folds=2),
        horizons=[180, 365],
        bootstrap_samples=0,
        seed=3,
    )
    dev_html = sdev.to_html(min_cell_count=0)
    assert "<nav><ul>" in dev_html
    assert "Day 180 at risk" in dev_html
    assert "Day 365 at risk" in dev_html
    assert "by day 180 at risk" in dev_html
    assert "by day 365 at risk" in dev_html
    # report() matches to_html()
    out_file = sdev.report(tmp_path / "nested" / "dev.html", min_cell_count=0)
    assert out_file.read_text(encoding="utf-8") == dev_html

    sval = pg.validate(sdev.model, sdata, horizons=[180, 365], bootstrap_samples=0, seed=3)
    val_html = sval.to_html(min_cell_count=0)
    assert "predicted risk risk" not in val_html
    assert "Day 180 at risk" in val_html
    assert "Day 365 at risk" in val_html
    assert "by day 180 at risk" in val_html
    assert "by day 365 at risk" in val_html

    # Recalibration.to_html()
    bdata = _synthetic_binary_data(n=180, seed=13)
    bdev = pg.develop(
        PROBLEM,
        bdata,
        estimator=_DummyEstimator(),
        split=pg.Split(test_fraction=0.25, folds=2),
        bootstrap_samples=0,
        seed=1,
    )
    bval = pg.validate(bdev.model, bdata, bootstrap_samples=0, seed=1)
    recal = pg.recalibrate(bval, method="intercept", folds=2, seed=1)
    recal_html = recal.to_html(min_cell_count=0)
    assert "Recalibration" in recal_html

    # StudyResult.to_html() deduplicates _NO_MATPLOTLIB when matplotlib is unavailable
    bdev2 = pg.develop(
        PROBLEM,
        bdata,
        estimator=_DummyEstimator(alpha=0.4),
        split=pg.Split(test_fraction=0.25, folds=2),
        bootstrap_samples=0,
        seed=2,
    )
    sres = pg.StudyResult._create(
        name="multi",
        developments=[bdev, bdev2],
        failures=[],
        min_cell_count=0,
    )
    real_import = builtins.__import__

    def _block_matplotlib(name: str, *args: object, **kwargs: object) -> object:
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    for key in list(sys.modules):
        if key == "matplotlib" or key.startswith("matplotlib."):
            monkeypatch.delitem(sys.modules, key, raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_matplotlib)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        study_html = sres.to_html(min_cell_count=0)
    assert study_html.count("The figures need Matplotlib") == 1
