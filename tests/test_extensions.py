"""Tests for extensions (Estimator, PreprocessingStep, CovariateAnalysis, Metric) and Journeys."""

from __future__ import annotations

import json
import os
import sys
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from numpy.typing import NDArray

import prognos as pg
from prognos import _codec
from prognos._db.covariates import analysis_identity
from prognos._errors import MissingDependencyError, SpecError
from prognos.covariates import Window
from prognos.extend import (
    CovariateAnalysis,
    Estimator,
    ExtractionContext,
    Features,
    FittedEstimator,
    FittedStep,
    Metric,
    OutcomeType,
    PreprocessingStep,
    TrainingData,
    register,
)


@pytest.fixture(autouse=True)
def _clean_registry() -> Iterator[None]:
    """Keep extension registrations created inside tests from leaking between tests."""
    before_ext = dict(_codec._extensions)
    before_names = dict(_codec._extension_names)
    try:
        yield
    finally:
        _codec._extensions.clear()
        _codec._extensions.update(before_ext)
        _codec._extension_names.clear()
        _codec._extension_names.update(before_names)


# --- Journey 2 verbatim ------------------------------------------------------------------


class _FittedPrevalence(FittedEstimator):
    def __init__(self, risk: float) -> None:
        self.risk = risk

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        return np.full(features.n_rows, self.risk, dtype=np.float64)

    def save(self, directory: str | os.PathLike[str]) -> None:
        Path(directory, "prevalence.json").write_text(json.dumps({"risk": self.risk}))


@dataclass(frozen=True, slots=True, kw_only=True)
class _Prevalence(Estimator):
    """Predicts the training prevalence for everyone: the floor any model must beat."""

    def fit(self, training: TrainingData) -> FittedEstimator:
        return _FittedPrevalence(float(training.outcome.mean()))

    def load_fitted(self, directory: str | os.PathLike[str]) -> FittedEstimator:
        return _FittedPrevalence(json.loads(Path(directory, "prevalence.json").read_text())["risk"])


@pytest.mark.slow
def test_journey_2_runs_end_to_end(eunomia_file: Path) -> None:
    """design/journeys.md, journey 2: model comparison with local + built-in estimators."""
    pytest.importorskip("cyclops")
    pytest.importorskip("xgboost")
    pytest.importorskip("sklearn")
    from sklearn.ensemble import RandomForestClassifier

    cdm = pg.eunomia()
    try:
        problem = pg.Problem(
            target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
        )
        study = pg.Study.grid(
            name="model-comparison",
            problems=[problem],
            estimators={
                "lasso": pg.LogisticRegression(),
                "boosting": pg.XGBoost(),
                "forest": pg.SklearnClassifier(
                    RandomForestClassifier(n_estimators=50),
                    search={"min_samples_leaf": pg.Choice([10, 20, 50])},
                ),
                "prevalence": _Prevalence(),
            },
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = pg.run(study, cdm)
    finally:
        cdm.close()

    assert results.failures.num_rows == 0, results.failures.to_pylist()
    assert len(results.developments) == 4
    aurocs = results.compare("auroc")
    slopes = results.compare("calibration_slope")
    assert aurocs.num_rows == 4
    assert slopes.num_rows == 4
    labels = [r.analysis.name for r in results.developments]
    assert labels == ["1/lasso", "1/boosting", "1/forest", "1/prevalence"]
    # All four models saw the exact same population and partition.
    base_part = results.developments[0].partition.to_arrow()
    for dev in results.developments[1:]:
        assert dev.partition.to_arrow().equals(base_part)


# --- Journey 9 verbatim ------------------------------------------------------------------


@pytest.mark.slow
def test_journey_9_runs_end_to_end(eunomia_file: Path, tmp_path: Path) -> None:
    """design/journeys.md, journey 9: registered Metric, PreprocessingStep, CovariateAnalysis."""
    pytest.importorskip("cyclops")

    @register("mylab.TopDecileLift")
    class TopDecileLift(Metric):
        name: ClassVar[str] = "top_decile_lift"
        outcome_type: ClassVar[OutcomeType] = "binary"

        def compute(
            self,
            risk: NDArray[np.float64],
            outcome: NDArray[np.bool_],
            days_at_risk: NDArray[np.int64],
            *,
            horizon: int | None = None,
        ) -> float:
            top = risk >= np.quantile(risk, 0.9)
            return float(outcome[top].mean() / outcome.mean())

    class FittedClip(FittedStep):
        def __init__(self, upper: float) -> None:
            self.upper = upper

        def transform(self, features: Features) -> Features:
            matrix = features.to_csr().copy()
            matrix.data = np.minimum(matrix.data, self.upper)
            return Features.from_csr(matrix, features.reference, row_ids=features.row_ids)

        def state(self) -> Mapping[str, Any]:
            return {"upper": self.upper}

    @register("mylab.Clip")
    @dataclass(frozen=True, slots=True, kw_only=True)
    class Clip(PreprocessingStep):
        quantile: float = 0.99

        def fit(self, training: TrainingData) -> FittedStep:
            values = training.features.to_csr().data
            return FittedClip(float(np.quantile(values, self.quantile)) if values.size else 0.0)

        def load_fitted(self, state: Mapping[str, Any]) -> FittedStep:
            return FittedClip(float(state["upper"]))

    @register("mylab.EmergencyVisits")
    @dataclass(frozen=True, slots=True, kw_only=True)
    class EmergencyVisits(CovariateAnalysis):
        is_binary: ClassVar[bool] = False
        window: Window = Window(-365, -1)

        def build_sql(self, context: ExtractionContext) -> str:
            return f"""
                SELECT c.row_id, 9203 AS covariate_key, 'Emergency visits' AS covariate_name,
                       COUNT(*) AS value
                FROM {context.cohort_table} c
                JOIN {context.cdm_schema}.visit_occurrence v ON v.person_id = c.person_id
                WHERE v.visit_concept_id = 9203
                  AND {context.in_window("v.visit_start_date", self.window)}
                GROUP BY c.row_id
            """

    ev = EmergencyVisits()
    assert analysis_identity(ev) == "mylab.EmergencyVisits"

    cdm = pg.eunomia()
    try:
        problem = pg.Problem(
            target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
        )
        covariates = pg.Covariates([*pg.Covariates.default().analyses, ev])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = pg.develop(
                problem,
                cdm,
                covariates=covariates,
                preprocessing=[
                    pg.preprocessing.RemoveRareCovariates(),
                    Clip(),
                    pg.preprocessing.Normalize(),
                ],
                extra_metrics=[TopDecileLift()],
            )
    finally:
        cdm.close()

    lift = result.evaluation["test"].metric("top_decile_lift")
    assert lift.value is not None and np.isfinite(lift.value)
    assert "top_decile_lift" in str(result.evaluation["test"])
    report_path = tmp_path / "journey9_report.html"
    result.report(report_path)
    assert "top_decile_lift" in report_path.read_text(encoding="utf-8")

    # Full portable persistence: Analysis JSON, Study save/load, DevelopmentResult save/load.
    analysis_json = result.analysis.to_json()
    rebuilt_analysis = pg.Analysis.from_json(analysis_json)
    assert rebuilt_analysis == result.analysis
    assert isinstance(rebuilt_analysis.extra_metrics[0], TopDecileLift)

    study = pg.Study(name="ext-study", analyses=[result.analysis])
    study.save(tmp_path / "study")
    loaded_study = pg.Study.load(tmp_path / "study")
    assert loaded_study == study

    result.save(tmp_path / "dev_res")
    loaded_res = pg.DevelopmentResult.load(tmp_path / "dev_res")
    loaded_lift = loaded_res.evaluation["test"].metric("top_decile_lift").value
    assert loaded_lift == pytest.approx(lift.value)


def test_registered_estimator_and_run_extensions_lazy_import(
    cdm: pg.CdmDatabase,
    eunomia_cache: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_bootstrap: None,
) -> None:
    """Registered extension packages are imported dynamically via run(..., extensions=[...])."""
    pkg_dir = tmp_path / "tmpextpkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text(
        """
from __future__ import annotations
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from prognos.extend import Estimator, FittedEstimator, TrainingData, register

class _FittedMean(FittedEstimator):
    def __init__(self, p: float) -> None:
        self.p = p

    def predict_risk(self, features, *, horizons: Sequence[int] | None = None):
        return np.full(features.n_rows, self.p, dtype=np.float64)

    def save(self, directory) -> None:
        Path(directory, "state.json").write_text(json.dumps({"p": self.p}))

@register("tmpextpkg.MeanModel")
@dataclass(frozen=True, slots=True, kw_only=True)
class MeanModel(Estimator):
    def fit(self, training: TrainingData) -> FittedEstimator:
        return _FittedMean(float(training.outcome.mean()))

    def load_fitted(self, directory) -> FittedEstimator:
        return _FittedMean(float(json.loads(Path(directory, "state.json").read_text())["p"]))
""".lstrip(),
        encoding="utf-8",
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib

    mod = importlib.import_module("tmpextpkg")
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dev = pg.develop(
            problem,
            cdm,
            estimator=mod.MeanModel(),
            split=pg.Split(folds=2),
            cache=eunomia_cache,
        )
    model_dir = tmp_path / "saved_mean_model"
    dev.model.save(model_dir, min_cell_count=0)

    # Simulate another site that has not imported tmpextpkg yet.
    _codec._extensions.pop("tmpextpkg.MeanModel", None)
    _codec._extension_names.pop(mod.MeanModel, None)
    monkeypatch.delitem(sys.modules, "tmpextpkg", raising=False)

    with pytest.raises(MissingDependencyError, match="tmpextpkg"):
        pg.Model.load(model_dir)

    study = pg.Study(
        name="ext-val",
        validations=[pg.ModelValidation(model=model_dir, name="mean")],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        diag = pg.check(study, cdm, extensions=["tmpextpkg"])
        assert diag.ok, str(diag)
        res = pg.run(study, cdm, extensions=["tmpextpkg"])
    assert res.failures.num_rows == 0, res.failures.to_pylist()
    assert len(res.validations) == 1

    # Missing package in extensions= fails early with MissingDependencyError, and invalid
    # extensions= inputs fail with SpecError in run and check.
    with pytest.raises(MissingDependencyError, match="nonexistent_ext_pkg_999"):
        pg.run(pg.Study(name="s"), cdm, extensions=["nonexistent_ext_pkg_999"])
    for bad_ext in ("mylab", 123, [""], [".relative"]):
        with pytest.raises(SpecError):
            pg.run(pg.Study(name="s"), cdm, extensions=bad_ext)  # type: ignore[arg-type]
        with pytest.raises(SpecError):
            pg.check(pg.Study(name="s"), cdm, extensions=bad_ext)  # type: ignore[arg-type]


def test_unregistered_extension_works_locally_but_cannot_be_saved_for_sharing(
    tmp_path: Path,
) -> None:
    study = pg.Study.grid(
        name="unregistered",
        problems=[
            pg.Problem(
                target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
            )
        ],
        estimators=[_Prevalence()],
    )
    with pytest.raises(SpecError, match="has no registered name"):
        study.save(tmp_path / "study")
    assert not (tmp_path / "study").exists()


def test_metric_equality_stateful_guard_validation_and_survival_extra_metric() -> None:
    from dataclasses import field

    import pyarrow as pa

    from prognos._model import Predictions

    @register("mylab.StatelessM")
    class StatelessM(Metric):
        name: ClassVar[str] = "stateless_m"
        outcome_type: ClassVar[OutcomeType] = "binary"

        def compute(
            self,
            risk: NDArray[np.float64],
            outcome: NDArray[np.bool_],
            days_at_risk: NDArray[np.int64],
            *,
            horizon: int | None = None,
        ) -> float:
            return float(np.mean(risk))

    assert StatelessM() == StatelessM()
    assert hash(StatelessM()) == hash(StatelessM())
    assert repr(StatelessM()) == "StatelessM()"

    # Non-dataclass Metric with state or required __init__ args is refused by encode/spec_hash.
    @register("mylab.BadStatefulMetric")
    class BadStatefulMetric(Metric):
        name: ClassVar[str] = "bad_stateful"
        outcome_type: ClassVar[OutcomeType] = "binary"

        def __init__(self, k: int = 10) -> None:
            self.k = k

        def compute(
            self,
            risk: NDArray[np.float64],
            outcome: NDArray[np.bool_],
            days_at_risk: NDArray[np.int64],
            *,
            horizon: int | None = None,
        ) -> float:
            return float(self.k)

    assert BadStatefulMetric(10) != BadStatefulMetric(20)
    with pytest.raises(SpecError, match="without being a dataclass"):
        _codec.encode(BadStatefulMetric(10))
    with pytest.raises(SpecError, match="without being a dataclass"):
        _codec.spec_hash(BadStatefulMetric(10))

    # Name-mangled __slots__ stateful Metric is also unequal and rejected.
    @register("mylab.MangledSlotMetric")
    class MangledSlotMetric(Metric):
        __slots__ = ("__k",)
        name: ClassVar[str] = "mangled_slot"
        outcome_type: ClassVar[OutcomeType] = "binary"

        def __init__(self, k: int = 5) -> None:
            self.__k = k

        def compute(
            self,
            risk: NDArray[np.float64],
            outcome: NDArray[np.bool_],
            days_at_risk: NDArray[np.int64],
            *,
            horizon: int | None = None,
        ) -> float:
            return float(self.__k)

    assert MangledSlotMetric(5) != MangledSlotMetric(9)
    with pytest.raises(SpecError, match="without being a dataclass"):
        _codec.encode(MangledSlotMetric(9))
    with pytest.raises(SpecError, match="without being a dataclass"):
        _codec.spec_hash(MangledSlotMetric(9))

    # Dataclass parameterized Metric round-trips cleanly and produces distinct spec_hash.
    @register("mylab.TopKRate")
    @dataclass(frozen=True, slots=True, kw_only=True)
    class TopKRate(Metric):
        name: ClassVar[str] = "top_k_rate"
        outcome_type: ClassVar[OutcomeType] = "binary"
        quantile: float = 0.9

        def compute(
            self,
            risk: NDArray[np.float64],
            outcome: NDArray[np.bool_],
            days_at_risk: NDArray[np.int64],
            *,
            horizon: int | None = None,
        ) -> float:
            return float(outcome[risk >= np.quantile(risk, self.quantile)].mean())

    m1, m2 = TopKRate(quantile=0.8), TopKRate(quantile=0.9)
    assert _codec.spec_hash(m1) != _codec.spec_hash(m2)
    assert _codec.decode(_codec.encode(m1), Metric) == m1

    # Invalid Metric metadata is rejected upfront in Analysis AND in evaluate.
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )

    class _EmptyName(Metric):
        name: ClassVar[str] = ""
        outcome_type: ClassVar[OutcomeType] = "binary"

        def compute(
            self,
            risk: NDArray[np.float64],
            outcome: NDArray[np.bool_],
            days_at_risk: NDArray[np.int64],
            *,
            horizon: int | None = None,
        ) -> float:
            return 0.0

    class _BadOutcomeType(Metric):
        name: ClassVar[str] = "bad_ot"
        outcome_type: ClassVar[Any] = "typo"

        def compute(
            self,
            risk: NDArray[np.float64],
            outcome: NDArray[np.bool_],
            days_at_risk: NDArray[np.int64],
            *,
            horizon: int | None = None,
        ) -> float:
            return 0.0

    class _ClashName(Metric):
        name: ClassVar[str] = "auroc"
        outcome_type: ClassVar[OutcomeType] = "binary"

        def compute(
            self,
            risk: NDArray[np.float64],
            outcome: NDArray[np.bool_],
            days_at_risk: NDArray[np.int64],
            *,
            horizon: int | None = None,
        ) -> float:
            return 0.0

    for bad_m in (_EmptyName(), _BadOutcomeType(), _ClashName()):
        with pytest.raises(SpecError):
            pg.Analysis(problem=problem, extra_metrics=[bad_m])
    with pytest.raises(SpecError):
        pg.Analysis(problem=problem, extra_metrics=[StatelessM(), StatelessM()])

    # Survival extra_metric evaluates per horizon and appears in str(evaluation).
    class _SurvMeanRisk(Metric):
        name: ClassVar[str] = "surv_mean_risk"
        outcome_type: ClassVar[OutcomeType] = "survival"

        def compute(
            self,
            risk: NDArray[np.float64],
            outcome: NDArray[np.bool_],
            days_at_risk: NDArray[np.int64],
            *,
            horizon: int | None = None,
        ) -> float:
            return float(np.mean(risk))

    n = 30
    surv_table = pa.table(
        {
            "row_id": pa.array(range(n), pa.int32()),
            "person_id": pa.array(range(n), pa.int64()),
            "index_date": pa.array([0] * n, pa.int32()).cast(pa.date32()),
            "outcome": pa.array([i % 3 == 0 for i in range(n)], pa.bool_()),
            "days_at_risk": pa.array([100 + 10 * i for i in range(n)], pa.int32()),
            "age": pa.array([50] * n, pa.int16()),
            "sex": pa.array(["female"] * n),
            "risk_180": pa.array(np.linspace(0.05, 0.45, n), pa.float64()),
            "risk_365": pa.array(np.linspace(0.1, 0.8, n), pa.float64()),
        }
    )
    preds = Predictions._create(
        surv_table, outcome_type="survival", horizons=(180, 365), label="test"
    )
    ev = pg.evaluate(preds, extra_metrics=[_SurvMeanRisk()], bootstrap_samples=0)
    assert ev.metric("surv_mean_risk", horizon=365).value == pytest.approx(0.45)
    assert "surv_mean_risk (365 days)" in str(ev)

    # analysis_identity normalizes Mapping / set and ignores init=False fields + Cohort names.
    @register("mylab.ComplexCov")
    @dataclass(frozen=True, slots=True, kw_only=True)
    class ComplexCov(CovariateAnalysis):
        mapping: Mapping[str, pg.Cohort]
        tags: frozenset[str]
        cached: int = field(init=False, default=1)

        def build_sql(self, context: ExtractionContext) -> str:
            return (
                "SELECT 0 AS row_id, 1 AS covariate_key, "
                "'x' AS covariate_name, 1.0 AS value WHERE 1=0"
            )

    c1 = ComplexCov(
        mapping={"b": pg.Cohort(2, name="beta"), "a": pg.Cohort(1, name="alpha")},
        tags=frozenset({"y", "x"}),
    )
    c2 = ComplexCov(
        mapping={"a": pg.Cohort(1, name="other"), "b": pg.Cohort(2, name="renamed")},
        tags=frozenset({"x", "y"}),
    )
    assert analysis_identity(c1) == analysis_identity(c2)
    assert "cached" not in analysis_identity(c1)
