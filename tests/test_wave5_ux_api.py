"""Wave 5 UX & API tests: R PLP bridge hardening, docstring/error hygiene, and P2 ergonomics."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re
import sys
from collections.abc import Sequence
from typing import ClassVar

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from numpy.typing import NDArray
from scipy import sparse

import prognos as pg
from prognos._errors import DataError, MissingDependencyError, SpecError
from prognos.bridge import plp
from prognos.extend import Metric, OutcomeType
from prognos.models import SklearnLike

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _synthetic_problem() -> pg.Problem:
    return pg.Problem(
        target=pg.Cohort(1, name="target"),
        outcome=pg.Cohort(3, name="outcome"),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )


def _synthetic_csr_data(n: int = 120, n_features: int = 4, seed: int = 42) -> pg.PredictionData:
    rng = np.random.default_rng(seed)
    X = sparse.csr_matrix(rng.normal(size=(n, n_features)).astype(np.float64))
    logits = 1.2 * X[:, 0].toarray().ravel() - 0.8 * X[:, 1].toarray().ravel() - 0.5
    probs = 1.0 / (1.0 + np.exp(-logits))
    outcome = rng.random(n) < probs
    # Ensure both classes present
    outcome[0] = True
    outcome[1] = False
    return pg.PredictionData.from_csr(
        X,
        outcome=outcome,
        problem=_synthetic_problem(),
        covariate_ids=[101, 102, 103, 104],
        covariate_names=["f0", "f1", "f2", "f3"],
        person_ids=np.arange(1000, 1000 + n, dtype=np.int64),
    )


class _DummyCustomMetric(Metric):
    name: ClassVar[str] = "custom_mean_risk"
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


# ---------------------------------------------------------------------------
# R PLP Bridge hardening
# ---------------------------------------------------------------------------


def test_bridge_report_str_formats_transferred_and_dropped() -> None:
    report = plp.BridgeReport(
        transferred=("evaluation: 5 metrics", "attrition: 8 rows"),
        dropped=("metric 'e50': no column in R PLP schema",),
    )
    text = str(report)
    assert "BridgeReport: 2 transferred, 1 dropped" in text
    assert "  + evaluation: 5 metrics" in text
    assert "  - metric 'e50': no column in R PLP schema" in text

    clean = plp.BridgeReport(transferred=("model",), dropped=())
    assert "BridgeReport: 1 transferred, 0 dropped" in str(clean)
    assert "Dropped:" not in str(clean)


def test_export_results_records_dropped_binary_and_custom_metrics(tmp_path: pathlib.Path) -> None:
    data = _synthetic_csr_data()
    est = pg.LightGBM(n_trees=10, num_leaves=7, learning_rate=0.1, early_stopping_rounds=5)
    dev = pg.develop(
        data.problem,
        data,
        estimator=est,
        extra_metrics=[_DummyCustomMetric()],
        bootstrap_samples=0,
        seed=0,
    )
    out_db = tmp_path / "plp_results.sqlite"
    report = plp.export_results(dev, out_db, min_cell_count=0)
    dropped_text = "\n".join(report.dropped)
    assert "observed_minus_expected" in dropped_text
    assert "observed_expected_ratio" in dropped_text
    assert "e50" in dropped_text
    assert "custom_mean_risk" in dropped_text


def test_export_results_refuses_recalibration_with_validation_hint(tmp_path: pathlib.Path) -> None:
    data = _synthetic_csr_data()
    est = pg.LightGBM(n_trees=10, num_leaves=7, learning_rate=0.1, early_stopping_rounds=5)
    dev = pg.develop(data.problem, data, estimator=est, bootstrap_samples=0, seed=0)
    val = pg.validate(dev.model, data, bootstrap_samples=0)
    recal = pg.recalibrate(val, method="intercept", folds=3)
    with pytest.raises(SpecError, match=r"recalibration\.validation"):
        plp.export_results(recal, tmp_path / "recal.sqlite")  # type: ignore[arg-type]


def test_import_partition_warns_without_subject_id_and_accepts_data(tmp_path: pathlib.Path) -> None:
    data = _synthetic_csr_data(n=40)
    split_path = tmp_path / "isolated_split.parquet"
    pq.write_table(
        pa.table(
            {
                "rowId": pa.array(list(range(40)), type=pa.int64()),
                "index": pa.array([-1] * 10 + [1] * 15 + [2] * 15, type=pa.int64()),
            }
        ),
        split_path,
    )
    with pytest.warns(UserWarning, match=r"subjectId"):
        part_warn = plp.import_partition(split_path)
    assert part_warn.test.size == 10

    # Passing data= resolves person_ids cleanly with no warning
    part_clean = plp.import_partition(split_path, data=data)
    assert part_clean.test.size == 10
    assert part_clean.train.size == 30


def test_import_analyses_multi_design_and_lightgbm_translation(tmp_path: pathlib.Path) -> None:
    multi = {
        "analyses": [
            {
                "targetId": 1,
                "outcomeId": 3,
                "populationSettings": {
                    "riskWindowStart": 1,
                    "riskWindowEnd": 365,
                    "firstExposureOnly": True,
                    "washoutPeriod": 365,
                },
                "modelSettings": {
                    "fitFunction": "fitRclassifier",
                    "param": {
                        "modelType": "lightGBM",
                        "nEstimators": [50, 100],
                        "numLeaves": [15, 31],
                        "maxDepth": [-1, 6],
                        "learningRate": [0.05],
                    },
                },
            },
            {
                "targetId": 2,
                "outcomeId": 3,
                "populationSettings": {
                    "riskWindowStart": 1,
                    "riskWindowEnd": 180,
                },
                "modelSettings": {
                    "fitFunction": "fitCyclopsModel",
                    "param": {"priorType": "laplace"},
                },
            },
        ]
    }
    json_path = tmp_path / "modelDesignList.json"
    json_path.write_text(json.dumps(multi), encoding="utf-8")

    # Multi-design passed to import_analysis without index raises DataError hinting import_analyses
    with pytest.raises(DataError, match=r"import_analyses"):
        plp.import_analysis(json_path, strict=False)

    # Out-of-range index raises SpecError
    with pytest.raises(SpecError, match=r"index"):
        plp.import_analysis(json_path, index=5, strict=False)

    # Selecting index=0 translates LightGBM (with maxDepth=-1 mapped to None!)
    analysis0, rep0 = plp.import_analysis(json_path, index=0, strict=False)
    assert isinstance(analysis0.estimator, pg.LightGBM)
    assert analysis0.estimator.n_trees == pg.Choice((50, 100))
    assert analysis0.estimator.num_leaves == pg.Choice((15, 31))
    assert analysis0.estimator.max_depth == pg.Choice((None, 6))
    assert analysis0.estimator.learning_rate == 0.05
    assert "LightGBM" in str(rep0)

    # import_analyses returns all designs
    analyses, multi_rep = plp.import_analyses(json_path, strict=False)
    assert len(analyses) == 2
    assert isinstance(analyses[0].estimator, pg.LightGBM)
    assert isinstance(analyses[1].estimator, pg.LogisticRegression)
    assert analyses[1].problem.target.id == 2
    assert "LightGBM" in str(multi_rep)


# ---------------------------------------------------------------------------
# Docstring, Sphinx role & error message hygiene
# ---------------------------------------------------------------------------


def test_zero_raw_sphinx_roles_in_src_prognos() -> None:
    pat = re.compile(r":(?:func|class|meth|attr|mod|data|exc|ref|obj):`[^`]+`")
    offenders: list[str] = []
    for path in sorted((ROOT / "src" / "prognos").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if pat.search(text):
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_zero_single_quoted_pip_install_prognos_in_src() -> None:
    offenders: list[str] = []
    for path in sorted((ROOT / "src" / "prognos").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "pip install 'prognos" in text or "uv sync --extra cyclops" in text:
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_cyclops_missing_dependency_message_is_end_user_friendly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from prognos._backends.cyclops import _cyclops

    monkeypatch.setitem(sys.modules, "cyclops", None)
    with pytest.raises(MissingDependencyError) as exc_info:
        _cyclops()
    msg = str(exc_info.value)
    assert "uv sync" not in msg
    assert 'pip install "ohdsi-cyclops @' in msg
    assert "CMake" in msg


def test_sklearn_like_protocol_includes_set_params() -> None:
    assert hasattr(SklearnLike, "set_params")


def test_xgboost_fit_error_names_xgboost_not_gradient_boosting() -> None:
    from prognos._backends.boosting import fit_boosting
    from prognos.extend import Features, TrainingData

    X = sparse.csr_matrix(np.ones((4, 2), dtype=np.float64))
    ref = pa.table({"covariate_id": pa.array([1, 2], type=pa.int64())})
    td = TrainingData(
        features=Features.from_csr(X, ref),
        outcome=np.array([True, False, True, False], dtype=np.bool_),
        days_at_risk=np.array([10, 20, 30, 40], dtype=np.int64),
        validation=None,
        seed=0,
        threads=1,
    )
    # Pass an unexpanded Search hyperparameter to trigger _validate_tree_training error
    spec = pg.XGBoost(max_depth=pg.Choice([3, 5]))
    with pytest.raises(SpecError) as exc_info:
        fit_boosting(spec, td)
    assert "XGBoost" in str(exc_info.value)
    assert "GradientBoosting" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# P2 ergonomic hygiene
# ---------------------------------------------------------------------------


def test_from_json_hints_reading_file_when_given_json_path() -> None:
    with pytest.raises(SpecError, match=r"read_text"):
        pg.Problem.from_json("my_problem.json")


def test_study_result_table_and_compare_validate_label() -> None:
    data = _synthetic_csr_data()
    est = pg.LightGBM(n_trees=10, num_leaves=7, learning_rate=0.1, early_stopping_rounds=5)
    dev = pg.develop(data.problem, data, estimator=est, bootstrap_samples=0, seed=0)
    study_res = pg.StudyResult._create(
        name="s",
        developments=[dev],
        validations=[],
        failures=[],
        identity="abc",
        min_cell_count=5,
    )
    with pytest.raises(SpecError, match=r"Unknown evaluation label"):
        study_res.table(label="testing")  # type: ignore[arg-type]
    with pytest.raises(SpecError, match=r"Unknown evaluation label"):
        study_res.compare("auroc", label="val")  # type: ignore[arg-type]


def test_develop_accepts_name_and_rejects_name_with_analysis() -> None:
    data = _synthetic_csr_data()
    est = pg.LightGBM(n_trees=10, num_leaves=7, learning_rate=0.1, early_stopping_rounds=5)
    dev = pg.develop(data.problem, data, estimator=est, name="my_custom_run", bootstrap_samples=0)
    assert dev.analysis.name == "my_custom_run"

    analysis = pg.Analysis(problem=data.problem, estimator=est, name="from_analysis")
    with pytest.raises(SpecError, match=r"Options were given together"):
        pg.develop(analysis, data, name="conflict")  # type: ignore[call-overload]


def test_predict_warns_when_csr_covariate_ids_have_zero_overlap() -> None:
    data = _synthetic_csr_data()
    est = pg.LightGBM(n_trees=10, num_leaves=7, learning_rate=0.1, early_stopping_rounds=5)
    dev = pg.develop(data.problem, data, estimator=est, bootstrap_samples=0, seed=0)
    X_new = sparse.csr_matrix(np.ones((5, 2), dtype=np.float64))

    # Direct CSR matrix with completely disjoint covariate_ids
    with pytest.warns(UserWarning, match=r"input_reference"):
        pg.predict(dev.model, X_new, covariate_ids=[999001, 999002])

    # PredictionData.from_csr with completely disjoint covariate_ids
    bad_data = pg.PredictionData.from_csr(
        X_new,
        outcome=np.array([True, False, False, False, False]),
        problem=data.problem,
        covariate_ids=[999001, 999002],
    )
    with pytest.warns(UserWarning, match=r"input_reference"):
        pg.predict(dev.model, bad_data, label="validation")


def test_unimplemented_estimator_error_has_no_design_or_milestone_jargon() -> None:
    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class StubEst(pg.extend.Estimator):
        pass

    with pytest.raises(NotImplementedError) as exc_info:
        StubEst().fit(None)  # type: ignore[arg-type]
    msg = str(exc_info.value)
    assert "milestone" not in msg.lower()
    assert "design/build-plan" not in msg
    assert "StubEst does not implement fit()" in msg


def test_extending_custom_estimator_pattern_works(tmp_path: pathlib.Path) -> None:
    """Verify the documented custom Estimator pattern fits, predicts, saves, and loads."""
    import os

    class _FittedPrev(pg.extend.FittedEstimator):
        def __init__(self, rate: float) -> None:
            self.rate = rate

        def predict_risk(
            self, features: pg.extend.Features, *, horizons: Sequence[int] | None = None
        ) -> NDArray[np.float64]:
            return np.full(features.n_rows, self.rate, dtype=np.float64)

        def save(self, directory: str | os.PathLike[str]) -> None:
            (pathlib.Path(directory) / "state.json").write_text(
                json.dumps({"rate": self.rate}), encoding="utf-8"
            )

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class _Prev(pg.extend.Estimator):
        outcome_type: ClassVar[OutcomeType] = "binary"
        parallel_folds: ClassVar[bool] = True
        smoothing: float = 1.0

        def fit(self, training: pg.extend.TrainingData) -> pg.extend.FittedEstimator:
            n = training.outcome.size
            pos = float(training.outcome.sum())
            return _FittedPrev((pos + self.smoothing) / (n + 2.0 * self.smoothing))

        def load_fitted(self, directory: str | os.PathLike[str]) -> pg.extend.FittedEstimator:
            payload = json.loads((pathlib.Path(directory) / "state.json").read_text("utf-8"))
            return _FittedPrev(float(payload["rate"]))

    data = _synthetic_csr_data()
    dev = pg.develop(data.problem, data, estimator=_Prev(smoothing=2.0), bootstrap_samples=0)
    assert dev.evaluation["test"].n == data.population.num_rows - dev.partition.train.size
