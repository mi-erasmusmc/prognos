"""Regression tests for Wave 2 pre-1.0 public API decisions (D1-D7) and contracts (P0-15..17)."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyarrow as pa
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

import prognos as pg
from prognos._engine.events import EventArrays
from prognos._errors import SpecError
from prognos._progress import is_progress_enabled, is_sql_optimization_enabled
from prognos._provenance import capture_provenance
from prognos.covariates import CovariateAnalysis, Covariates
from prognos.extend import Estimator, ExtractionContext, Features, FittedEstimator, TrainingData
from prognos.models import LightGBM, Penalty, SklearnClassifier, XGBoost
from prognos.types import OutcomeType
from prognos.types import Penalty as TypesPenalty

# --- D1 & D7: pg.configure() replaces enable_logging/set_progress & optimize on connect/eunomia ---


def test_configure_public_surface_and_round_trip() -> None:
    assert hasattr(pg, "configure")
    assert not hasattr(pg, "enable_logging")
    assert not hasattr(pg, "set_progress")
    assert not hasattr(pg, "_configure_package_logging")

    # D7: connect() and eunomia() do not expose optimize=
    assert "optimize" not in inspect.signature(pg.connect).parameters
    assert "optimize" not in inspect.signature(pg.eunomia).parameters
    # D2: connect() first param is named database
    connect_params = list(inspect.signature(pg.connect).parameters)
    assert connect_params[0] == "database"

    try:
        pg.configure(optimize_sql=False)
        assert is_sql_optimization_enabled() is False
        with pg.eunomia() as cdm_off:
            assert cdm_off.optimize is False

        pg.configure(optimize_sql=True)
        assert is_sql_optimization_enabled() is True
        with pg.eunomia() as cdm_on:
            assert cdm_on.optimize is True

        # Passing log_level alone does not clobber progress or optimize_sql
        pg.configure(progress=False)
        pg.configure(log_level="WARNING")
        assert is_progress_enabled() is False
        assert is_sql_optimization_enabled() is True
        assert logging.getLogger("prognos").level == logging.WARNING

        # Turning off logging cleanly removes managed handlers
        pg.configure(log_level="OFF")
        managed = [
            h
            for h in logging.getLogger("prognos").handlers
            if getattr(h, "_prognos_managed", False)
        ]
        assert managed == []

        with pytest.raises(SpecError):
            pg.configure(optimize_sql="yes")  # type: ignore[arg-type]
    finally:
        pg.configure(log_level="OFF", progress="auto", optimize_sql="auto")


# --- D3: develop() keyword source, seed: int | None = None, accepts PredictionData ---


def test_develop_signature_and_prediction_data_support(tmp_path: Path) -> None:
    sig = inspect.signature(pg.develop)
    assert sig.parameters["spec"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert sig.parameters["source"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert sig.parameters["seed"].default is None
    assert "<unset>" not in str(sig)

    rng = np.random.default_rng(77)
    X = csr_matrix(rng.binomial(1, 0.3, size=(100, 6)).astype(np.float32))
    y = rng.binomial(1, 0.3, size=100).astype(bool)
    data = pg.PredictionData.from_csr(X, outcome=y)

    # Develop directly on PredictionData using keyword source=
    res = pg.develop(
        data.problem,
        source=data,
        estimator=LightGBM(n_trees=5, max_depth=2, num_leaves=4, min_child_samples=5),
        split=pg.Split(test_fraction=0.25, folds=2),
        seed=0,
    )
    assert res.model.development.performance is not None
    assert "test" in res.evaluation
    report_path = tmp_path / "csr_tripod.html"
    res.report(report_path, min_cell_count=0)
    assert report_path.is_file()

    # Extraction-only options are rejected on PredictionData
    with pytest.raises(SpecError, match="do not apply"):
        pg.develop(data.problem, data, max_persons=50)
    with pytest.raises(SpecError, match="do not apply"):
        pg.develop(data.problem, data, cache=tmp_path)


# --- D4 & D5: XGBoost rename, LightGBM(max_depth=None), max_persons ---


def test_xgboost_lightgbm_max_depth_and_max_persons() -> None:
    assert hasattr(pg, "XGBoost")
    assert not hasattr(pg, "GradientBoosting")
    assert XGBoost is pg.XGBoost

    lgb = LightGBM()
    assert lgb.max_depth is None
    with pytest.raises(SpecError, match="None"):
        LightGBM(max_depth=-1)
    assert LightGBM(max_depth=pg.Choice([None, 5])).max_depth == pg.Choice((None, 5))

    assert "max_persons" in inspect.signature(pg.extract).parameters
    assert "sample_size" not in inspect.signature(pg.extract).parameters
    assert "max_persons" in inspect.signature(pg.develop).parameters
    assert "sample_size" not in inspect.signature(pg.develop).parameters


# --- P0-15: Model.input_reference ---


def test_model_exposes_input_reference_matching_csr_columns() -> None:
    rng = np.random.default_rng(11)
    X = csr_matrix(rng.binomial(1, 0.3, size=(80, 4)).astype(np.float32))
    y = rng.binomial(1, 0.3, size=80).astype(bool)
    ids = np.array([10, 20, 30, 40], dtype=np.int64)
    data = pg.PredictionData.from_csr(X, outcome=y, covariate_ids=ids)
    part = pg.split(data, pg.Split(test_fraction=0.0, folds=2), seed=0)
    model = pg.fit(
        LightGBM(n_trees=5, max_depth=2, num_leaves=4, min_child_samples=5),
        data,
        part,
        seed=0,
    )
    assert model.input_reference.column("covariate_id").to_pylist() == [10, 20, 30, 40]


# --- P0-16: Typing exports & frozen immutability/hashability ---


def test_typing_exports_and_frozen_hashability() -> None:
    assert Penalty is TypesPenalty
    assert OutcomeType is not None
    assert "Penalty" in pg.models.__all__
    assert "Penalty" in pg.types.__all__
    assert "OutcomeType" in pg.types.__all__

    prov = capture_provenance(spec_hash="abc", source=None, seed=0)
    assert isinstance(hash(prov), int)
    with pytest.raises(TypeError):
        prov.package_versions["numpy"] = "0.0"  # type: ignore[index]

    class _DummySklearn:
        def fit(self, X: object, y: object) -> _DummySklearn:
            return self

        def predict_proba(self, X: object) -> NDArray[np.float64]:
            return np.zeros((1, 2))

        def get_params(self, deep: bool = True) -> dict[str, object]:
            return {"alpha": 1.0}

        def set_params(self, **params: object) -> _DummySklearn:
            return self

    sk = SklearnClassifier(_DummySklearn(), search={"alpha": pg.Choice([0.1, 1.0])})
    assert isinstance(hash(sk), int)
    assert sk.search is not None
    with pytest.raises(TypeError):
        sk.search["alpha"] = pg.Choice([2.0])  # type: ignore[index]

    # Attrition has __slots__ (rejects arbitrary attribute mutation)
    att = pg.Attrition._create(())
    with pytest.raises(AttributeError):
        att.extra_field = 123  # type: ignore[attr-defined]


# --- P0-17: Public early stopping, Features.with_matrix/from_arrow(row_ids=), local extensions ---


class _EarlyStopFitted(FittedEstimator):
    def __init__(self, risk: float, best_rounds: int | None) -> None:
        self._risk = risk
        self._best_rounds = best_rounds

    @property
    def best_rounds(self) -> int | None:
        return self._best_rounds

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        del horizons
        return np.full(features.n_rows, self._risk, dtype=np.float64)


@dataclass(frozen=True, slots=True, kw_only=True)
class _PublicEarlyStopEstimator(Estimator):
    validation_fraction: ClassVar[float] = 0.2
    rounds: int = 100

    def fit(self, training: TrainingData) -> FittedEstimator:
        best = 7 if training.validation is not None else None
        return _EarlyStopFitted(float(np.mean(training.outcome)), best_rounds=best)

    def with_rounds(self, rounds: int) -> _PublicEarlyStopEstimator:
        return replace(self, rounds=rounds)


def test_public_early_stopping_contract_uses_best_rounds_and_with_rounds() -> None:
    rng = np.random.default_rng(5)
    X = csr_matrix(rng.binomial(1, 0.3, size=(60, 3)).astype(np.float32))
    y = rng.binomial(1, 0.3, size=60).astype(bool)
    data = pg.PredictionData.from_csr(X, outcome=y)
    part = pg.split(data, pg.Split(test_fraction=0.0, folds=2), seed=0)
    model = pg.fit(_PublicEarlyStopEstimator(rounds=100), data, part, seed=0)
    assert isinstance(model.estimator, _PublicEarlyStopEstimator)
    assert model.estimator.rounds == 7


def test_features_with_matrix_preserves_events_and_from_arrow_preserves_zero_rows() -> None:
    ref = pa.table({"covariate_id": pa.array([10, 20], pa.int64())})
    # Row 1 (row_id=101) has ALL ZEROS!
    mat = csr_matrix(np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 2.0]], dtype=np.float64))
    row_ids = np.array([100, 101, 102], dtype=np.int64)
    events = EventArrays(
        indptr=np.array([0, 1, 1, 1], dtype=np.int64),
        indices=np.array([0], dtype=np.int32),
        data=np.array([1.0], dtype=np.float64),
        day_offsets=np.array([-5], dtype=np.int32),
        event_columns=np.array([True, False], dtype=np.bool_),
    )
    feats = Features.from_csr(mat, ref, row_ids=row_ids, events=events)

    # with_matrix preserves row_ids and dated events automatically
    clipped = feats.with_matrix(mat * 0.5)
    assert clipped.has_events is True
    assert np.array_equal(clipped.row_ids, row_ids)

    # from_arrow with row_ids preserves zero-covariate row 101
    roundtrip = Features.from_arrow(feats.to_arrow(), ref, row_ids=row_ids)
    assert roundtrip.n_rows == 3
    assert np.array_equal(roundtrip.row_ids, row_ids)


@dataclass(frozen=True, slots=True, kw_only=True)
class _UnregisteredLocalCovariate(CovariateAnalysis):
    def build_sql(self, context: ExtractionContext) -> str:
        return (
            f"SELECT c.row_id, 1 AS covariate_key, CAST(1.0 AS DOUBLE) AS value "
            f"FROM {context.cohort_table} c"
        )


def test_unregistered_local_extensions_work_in_memory_run_and_warn_in_check() -> None:
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    analysis = pg.Analysis(
        problem=problem,
        covariates=Covariates([_UnregisteredLocalCovariate()]),
        estimator=LightGBM(n_trees=5, max_depth=2, num_leaves=4, min_child_samples=5),
        split=pg.Split(test_fraction=0.25, folds=2),
        name="local_ext",
    )
    study = pg.Study(name="local_study", analyses=[analysis])
    with pg.eunomia() as cdm:
        diag = pg.check(study, cdm)
        spec_check = next(c for c in diag.checks if c.id == "specification.local_ext")
        assert spec_check.status == "warn"
        assert "unregistered" in spec_check.message

        results = pg.run(study, cdm)
        assert results.failures.num_rows == 0
        assert len(results.developments) == 1
