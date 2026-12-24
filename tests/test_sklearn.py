"""Tests for SklearnClassifier, hyperparameter search, skops safety and sharing boundaries."""

from __future__ import annotations

import builtins
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.sparse import csr_array

import prognos as pg
from prognos import _codec
from prognos._backends.sklearn import SklearnFitted
from prognos._errors import DataError, MissingDependencyError, SpecError
from prognos.extend import Features, TrainingData
from prognos.preprocessing import Impute
from tests.test_boosting import PROBLEM, _synthetic_prediction_data

sklearn_marker = pytest.mark.sklearn
pytestmark = sklearn_marker


class _ProbOnlyClassifier:
    """Minimal scikit-learn compatible binary classifier with no feature importances or coef_."""

    def __init__(self, p: float = 0.25) -> None:
        self.p = p

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {"p": self.p}

    def set_params(self, **params: object) -> _ProbOnlyClassifier:
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def fit(self, X: Any, y: Any) -> _ProbOnlyClassifier:  # noqa: ANN401
        self.classes_ = np.array([0, 1])
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, X: object) -> np.ndarray:
        assert hasattr(X, "shape")
        n = X.shape[0]
        pos = np.full(n, self.rate_, dtype=np.float64)
        return np.column_stack([1.0 - pos, pos])


def test_sklearn_fit_search_seeding_and_importance(eunomia_file: Path) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("skops")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression as SkLogistic

    data = _synthetic_prediction_data(n=240, seed=4)
    partition = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=4)

    # Search works on SklearnClassifier.search and records tuning table.
    rf = pg.SklearnClassifier(
        RandomForestClassifier(n_estimators=20),
        search={"min_samples_leaf": pg.Choice([5, 20])},
    )
    m1 = pg.fit(rf, data, partition, seed=19)
    m2 = pg.fit(rf, data, partition, seed=19)
    assert m1.tuning is not None and m1.tuning.num_rows == 2
    selected_leaf = next(
        json.loads(r["hyperparameters"])["min_samples_leaf"]
        for r in m1.tuning.to_pylist()
        if r["selected"]
    )
    assert isinstance(m1.estimator, pg.SklearnClassifier)
    assert m1.estimator.search is None
    assert m1.estimator.classifier.get_params()["min_samples_leaf"] == selected_leaf
    assert m1.estimator.classifier.get_params()["random_state"] is None
    assert isinstance(m1.fitted_estimator, SklearnFitted)
    # random_state=None on the spec gets a deterministic derived seed on the fitted clone.
    assert m1.fitted_estimator.classifier.get_params()["random_state"] is not None
    r1 = np.asarray(pg.predict(m1, data, rows=partition.test).to_arrow().column("risk").to_numpy())
    r2 = np.asarray(pg.predict(m2, data, rows=partition.test).to_arrow().column("risk").to_numpy())
    assert np.array_equal(r1, r2)
    assert m1.importance is not None and m1.importance.num_rows > 0

    # Explicit user random_state is preserved rather than overwritten.
    explicit = pg.SklearnClassifier(RandomForestClassifier(n_estimators=10, random_state=99))
    m_exp = pg.fit(explicit, data, partition, seed=19)
    assert isinstance(m_exp.fitted_estimator, SklearnFitted)
    assert m_exp.fitted_estimator.classifier.get_params()["random_state"] == 99

    # Linear sklearn classifier exposes coef_-based importance; intercept stays None.
    lr = pg.SklearnClassifier(SkLogistic(max_iter=500))
    m_lr = pg.fit(lr, data, partition, preprocessing=[Impute()], seed=4)
    assert m_lr.intercept is None
    assert m_lr.importance is not None and m_lr.importance.num_rows > 0

    # Classifier without feature_importances_ / coef_ yields importance=None.
    m_plain = pg.fit(pg.SklearnClassifier(_ProbOnlyClassifier()), data, partition, seed=4)
    assert m_plain.importance is None

    # Invalid search parameter name fails eagerly at construction with four-part SpecError.
    with pytest.raises(SpecError, match="not_a_param"):
        pg.SklearnClassifier(RandomForestClassifier(), search={"not_a_param": pg.Choice([1, 2])})


def test_sklearn_hashing_and_encoding_boundaries() -> None:
    pytest.importorskip("sklearn")
    from sklearn.ensemble import RandomForestClassifier

    a = pg.SklearnClassifier(RandomForestClassifier(n_estimators=10, max_depth=3))
    b = pg.SklearnClassifier(RandomForestClassifier(n_estimators=10, max_depth=4))
    assert len(_codec.spec_hash(a)) == 64
    assert _codec.spec_hash(a) == _codec.spec_hash(
        pg.SklearnClassifier(RandomForestClassifier(n_estimators=10, max_depth=3))
    )
    assert _codec.spec_hash(a) != _codec.spec_hash(b)
    with pytest.raises(SpecError, match="scikit-learn classifier cannot be saved"):
        _codec.encode(a)
    with pytest.raises(SpecError):
        pg.Analysis(problem=PROBLEM, estimator=a).to_json()


@pytest.mark.slow
def test_sklearn_local_skops_persistence_and_resumption(
    cdm: pg.CdmDatabase, eunomia_cache: Path, tmp_path: Path, no_bootstrap: None
) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("skops")
    from sklearn.ensemble import RandomForestClassifier

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = pg.develop(
            PROBLEM,
            cdm,
            estimator=pg.SklearnClassifier(
                RandomForestClassifier(n_estimators=15),
                search={"max_depth": pg.Choice([3, 6])},
            ),
            split=pg.Split(test_fraction=0.25, folds=2),
            cache=eunomia_cache,
            seed=0,
        )

    # Model.save / Model.load round-trips locally via skops and marks shareable: false.
    model_dir = tmp_path / "sklearn_model"
    result.model.save(model_dir, min_cell_count=0)
    header = json.loads((model_dir / "model.json").read_text())
    est_header = json.loads((model_dir / "estimator" / "estimator.json").read_text())
    assert header["shareable"] is False
    assert est_header["shareable"] is False
    assert est_header["format"] == "prognos.skops/1.0"
    assert (model_dir / "estimator" / "classifier.skops").is_file()
    assert not any(p.suffix in (".pkl", ".pickle") for p in model_dir.rglob("*"))

    loaded_model = pg.Model.load(model_dir)
    assert isinstance(loaded_model.estimator, pg.SklearnClassifier)
    orig_pred = pg.predict(result.model, result.data, rows=result.partition.test)
    load_pred = pg.predict(loaded_model, result.data, rows=result.partition.test)
    orig_r = np.asarray(orig_pred.to_arrow().column("risk").to_numpy())
    load_r = np.asarray(load_pred.to_arrow().column("risk").to_numpy())
    assert np.allclose(orig_r, load_r, atol=1e-12)

    # DevelopmentResult.save / load works locally.
    res_dir = tmp_path / "dev_result"
    result.save(res_dir)
    loaded_res = pg.DevelopmentResult.load(res_dir)
    assert isinstance(loaded_res.analysis.estimator, pg.SklearnClassifier)
    assert (res_dir / "analysis_classifier.skops").is_file()

    # DevelopmentResult.report works locally without crashing on non-linear/unserializable spec.
    report_file = tmp_path / "report.html"
    result.report(report_file)
    report_html = report_file.read_text(encoding="utf-8")
    assert "SklearnClassifier" in report_html
    assert "Covariates enter the model linearly" not in report_html

    # Local Study + run(output=...) works with resumption, while Study.save / exports refuse.
    study = pg.Study.grid(
        name="local-rf",
        problems=[PROBLEM],
        estimators={"rf": pg.SklearnClassifier(RandomForestClassifier(n_estimators=10))},
    )
    out = tmp_path / "run_out"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r1 = pg.run(study, cdm, output=out)
        r2 = pg.run(study, cdm, output=out)
    assert r1.failures.num_rows == 0 and r2.failures.num_rows == 0
    assert r2.developments[0].evaluation["test"].metric("auroc").value == pytest.approx(
        r1.developments[0].evaluation["test"].metric("auroc").value
    )


def test_sklearn_sharing_refusals(
    cdm: pg.CdmDatabase, eunomia_cache: Path, tmp_path: Path, no_bootstrap: None
) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("skops")
    from sklearn.ensemble import RandomForestClassifier

    data = _synthetic_prediction_data(n=120, seed=1)
    model = pg.fit(pg.SklearnClassifier(RandomForestClassifier(n_estimators=10)), data, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dev = pg.develop(
            PROBLEM,
            cdm,
            estimator=pg.SklearnClassifier(RandomForestClassifier(n_estimators=10)),
            split=pg.Split(test_fraction=0.2, folds=2),
            cache=eunomia_cache,
            seed=1,
        )
        val = pg.validate(dev.model, cdm, cache=eunomia_cache, seed=1)

    with pytest.raises(SpecError, match="cannot export a model fitted with SklearnClassifier"):
        dev.export(tmp_path / "dev_export")
    assert not (tmp_path / "dev_export").exists()

    with pytest.raises(SpecError, match="cannot export a model fitted with SklearnClassifier"):
        val.export(tmp_path / "val_export")
    assert not (tmp_path / "val_export").exists()

    study_with_val = pg.Study(name="val-study", validations=[pg.ModelValidation(model=model)])
    with pytest.raises(SpecError, match="SklearnClassifier, which cannot be part"):
        study_with_val.save(tmp_path / "bad_study")
    assert not (tmp_path / "bad_study").exists()

    local_study = pg.Study.grid(
        name="local-compare",
        problems=[PROBLEM],
        estimators=[pg.SklearnClassifier(RandomForestClassifier(n_estimators=10))],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sres = pg.run(local_study, cdm)
    with pytest.raises(SpecError, match="cannot export a model fitted with SklearnClassifier"):
        sres.export(tmp_path / "study.zip")
    assert not (tmp_path / "study.zip").exists()


def test_skops_refuses_untrusted_types_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("sklearn")
    skops_mod = pytest.importorskip("skops")
    from sklearn.ensemble import RandomForestClassifier

    data = _synthetic_prediction_data(n=80, seed=2)
    model = pg.fit(pg.SklearnClassifier(RandomForestClassifier(n_estimators=5)), data, seed=2)
    model_dir = tmp_path / "saved"
    model.save(model_dir, min_cell_count=0)

    called = False

    def boom(*args: object, **kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("skops.io.load must not be called for untrusted types")

    monkeypatch.setattr(skops_mod.io, "get_untrusted_types", lambda **kw: ["os.system"])
    monkeypatch.setattr(skops_mod.io, "load", boom)
    with pytest.raises(DataError, match="outside the safe allowlist"):
        pg.Model.load(model_dir)
    assert not called

    # Tampered shareable=true in estimator.json is also refused.
    est_json = model_dir / "estimator" / "estimator.json"
    tampered = json.loads(est_json.read_text())
    tampered["shareable"] = True
    est_json.write_text(json.dumps(tampered))
    monkeypatch.undo()
    sys.modules.pop("tests._dummy", None)
    with pytest.raises(DataError, match="shareable: false"):
        pg.Model.load(model_dir)


def test_sklearn_edge_cases() -> None:
    pytest.importorskip("sklearn")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    data = _synthetic_prediction_data(n=40, seed=5)
    # Zero features -> DataError
    empty = Features.from_csr(
        csr_array((10, 0)),
        data.covariate_data.reference.slice(0, 0),
    )
    spec = pg.SklearnClassifier(RandomForestClassifier(n_estimators=5))
    with pytest.raises(DataError, match="No covariates remain"):
        spec.fit(
            TrainingData(
                features=empty,
                outcome=np.array([True, False] * 5),
                days_at_risk=np.full(10, 365, dtype=np.int64),
                validation=None,
                seed=0,
                threads=1,
            )
        )

    # Single class -> DataError
    one_col = Features.from_csr(
        csr_array(np.ones((10, 1))), data.covariate_data.reference.take([0])
    )
    with pytest.raises(DataError, match="both outcomes and non-outcomes"):
        spec.fit(
            TrainingData(
                features=one_col,
                outcome=np.ones(10, dtype=bool),
                days_at_risk=np.full(10, 365, dtype=np.int64),
                validation=None,
                seed=0,
                threads=1,
            )
        )

    # Classifier that raises on fit wraps cleanly in DataError; non-classifier refused earlier.
    class _FailFit:
        def fit(self, X: Any, y: Any) -> _FailFit:  # noqa: ANN401
            raise ValueError("sparse not supported")

        def predict_proba(self, X: Any) -> Any:  # noqa: ANN401
            return np.zeros((X.shape[0], 2))

        def get_params(self, deep: bool = True) -> dict[str, Any]:
            return {}

        def set_params(self, **params: object) -> _FailFit:
            return self

    with pytest.raises(DataError, match="fit failed"):
        pg.SklearnClassifier(_FailFit()).fit(  # type: ignore[arg-type]
            TrainingData(
                features=one_col,
                outcome=np.array([True, False] * 5),
                days_at_risk=np.full(10, 365, dtype=np.int64),
                validation=None,
                seed=0,
                threads=1,
            )
        )
    assert StandardScaler is not None


def test_missing_sklearn_or_skops_gives_install_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("skops")
    from sklearn.ensemble import RandomForestClassifier

    data = _synthetic_prediction_data(n=40, seed=6)
    model = pg.fit(pg.SklearnClassifier(RandomForestClassifier(n_estimators=5)), data, seed=6)
    saved = tmp_path / "saved"
    model.save(saved, min_cell_count=0)

    real_import = builtins.__import__

    def fake_no_skops(name: str, *args: object, **kwargs: object) -> object:
        if name == "skops" or name.startswith("skops."):
            raise ImportError("no skops")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.delitem(sys.modules, "skops", raising=False)
    monkeypatch.delitem(sys.modules, "skops.io", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_no_skops)
    with pytest.raises(MissingDependencyError, match=r"prognos\[sklearn\]"):
        model.save(tmp_path / "saved_again", min_cell_count=0)
    with pytest.raises(MissingDependencyError, match=r"prognos\[sklearn\]"):
        pg.Model.load(saved)


@pytest.mark.slow
def test_sklearn_security_ingestion_tampering_and_determinism(
    cdm: pg.CdmDatabase,
    eunomia_cache: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_bootstrap: None,
) -> None:
    pytest.importorskip("sklearn")
    skops_mod = pytest.importorskip("skops")
    import shutil
    import types
    import zipfile

    import pyarrow as pa
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression as SkLogistic
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler

    from prognos._analysis.study import _model_identity
    from prognos._backends.sklearn import _validate_tree
    from prognos._engine.parquet import write_parquet
    from prognos._results import read_study_export

    data = _synthetic_prediction_data(n=120, seed=11)
    part = pg.split(data, pg.Split(test_fraction=0.25, folds=2), seed=11)

    # 1. __post_init__ rejects class objects and estimators missing set_params.
    with pytest.raises(SpecError, match="not a class"):
        pg.SklearnClassifier(RandomForestClassifier)  # type: ignore[arg-type]

    class _NoSetParams:
        def fit(self, X: Any, y: Any) -> _NoSetParams:  # noqa: ANN401
            return self

        def predict_proba(self, X: Any) -> Any:  # noqa: ANN401
            return np.zeros((X.shape[0], 2))

        def get_params(self, deep: bool = True) -> dict[str, Any]:
            return {}

    with pytest.raises(SpecError, match="set_params"):
        pg.SklearnClassifier(_NoSetParams())  # type: ignore[arg-type]

    # 2. Exact skops allowlist rejects dangerous sklearn/numpy/scipy callables before load().
    rf_model = pg.fit(
        pg.SklearnClassifier(RandomForestClassifier(n_estimators=5)), data, part, seed=11
    )
    model_dir = tmp_path / "rf_model"
    rf_model.save(model_dir, min_cell_count=0)
    for dangerous in (
        "numpy.load",
        "numpy.ctypeslib.load_library",
        "sklearn.utils.discovery.import_module",
        "scipy.io.loadmat",
    ):
        called = False

        def _never_load(*args: object, **kwargs: object) -> object:
            nonlocal called
            called = True
            raise AssertionError("skops.io.load must not run")

        monkeypatch.setattr(skops_mod.io, "get_untrusted_types", lambda *, _d=dangerous, **kw: [_d])
        monkeypatch.setattr(skops_mod.io, "load", _never_load)
        with pytest.raises(DataError, match="outside the safe allowlist"):
            pg.Model.load(model_dir)
        assert not called
    monkeypatch.undo()

    # 3. Structural Tree validator rejects out-of-bounds child / feature indices.
    bad_tree = types.SimpleNamespace(
        node_count=2,
        n_features=2,
        children_left=np.array([1, -1], dtype=np.int64),
        children_right=np.array([99, -1], dtype=np.int64),
        feature=np.array([0, -2], dtype=np.int64),
        threshold=np.array([0.5, -2.0], dtype=np.float64),
        value=np.zeros((2, 1, 2), dtype=np.float64),
    )
    with pytest.raises(DataError, match="out-of-bounds"):
        _validate_tree(bad_tree)

    # 4. Model.save/load preserves spec_hash(model.estimator) & random_state=None.
    reloaded = pg.Model.load(model_dir)
    assert _codec.spec_hash(reloaded.estimator) == _codec.spec_hash(rf_model.estimator)
    assert isinstance(reloaded.estimator, pg.SklearnClassifier)
    assert reloaded.estimator.classifier.get_params()["random_state"] is None

    # 4b. Estimators storing scipy.sparse.csr_array (e.g. KNN) round-trip via skops.
    from sklearn.neighbors import KNeighborsClassifier

    knn_model = pg.fit(
        pg.SklearnClassifier(KNeighborsClassifier(n_neighbors=3)),
        data,
        part,
        seed=11,
    )
    knn_dir = tmp_path / "knn_model"
    knn_model.save(knn_dir, min_cell_count=0)
    knn_reloaded = pg.Model.load(knn_dir)
    p_orig = np.asarray(pg.predict(knn_model, data, rows=part.test).risk)
    p_load = np.asarray(pg.predict(knn_reloaded, data, rows=part.test).risk)
    np.testing.assert_allclose(p_orig, p_load, rtol=1e-12, atol=1e-12)

    # 5. _model_identity is deterministic across calls and across save/load.
    id1 = _model_identity(rf_model)
    id2 = _model_identity(rf_model)
    id3 = _model_identity(reloaded)
    assert id1 == id2 == id3

    # 6. Nested Pipeline random_state seeding is deterministic & LogisticRegression emits no
    # n_jobs FutureWarning.
    pipe_spec = pg.SklearnClassifier(
        Pipeline(
            [
                ("scale", MaxAbsScaler()),
                ("clf", RandomForestClassifier(n_estimators=10)),
            ]
        )
    )
    p1 = pg.fit(pipe_spec, data, part, seed=7)
    p2 = pg.fit(pipe_spec, data, part, seed=7)
    assert isinstance(p1.fitted_estimator, SklearnFitted)
    assert p1.fitted_estimator.classifier.get_params(deep=True)["clf__random_state"] is not None
    r1 = np.asarray(pg.predict(p1, data, rows=part.test).to_arrow().column("risk").to_numpy())
    r2 = np.asarray(pg.predict(p2, data, rows=part.test).to_arrow().column("risk").to_numpy())
    assert np.array_equal(r1, r2)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pg.fit(
            pg.SklearnClassifier(SkLogistic(max_iter=200)),
            data,
            part,
            preprocessing=[Impute()],
            seed=7,
        )
    assert not any("n_jobs" in str(w.message) for w in caught)

    # 7. _hash_sklearn_value determinism for RandomState, callables, and opaque params.
    rs_a = pg.SklearnClassifier(SkLogistic(random_state=np.random.RandomState(42)))
    rs_b = pg.SklearnClassifier(SkLogistic(random_state=np.random.RandomState(42)))
    rs_c = pg.SklearnClassifier(SkLogistic(random_state=np.random.RandomState(99)))
    assert _codec.spec_hash(rs_a) == _codec.spec_hash(rs_b)
    assert _codec.spec_hash(rs_a) != _codec.spec_hash(rs_c)

    def _id_fn(x: Any) -> Any:  # noqa: ANN401
        return x

    ft_a = pg.SklearnClassifier(
        Pipeline([("f", FunctionTransformer(_id_fn)), ("clf", SkLogistic())])
    )
    ft_b = pg.SklearnClassifier(
        Pipeline([("f", FunctionTransformer(_id_fn)), ("clf", SkLogistic())])
    )
    assert _codec.spec_hash(ft_a) == _codec.spec_hash(ft_b)

    class _Opaque:
        def __init__(self, v: int) -> None:
            self.v = v

        def __repr__(self) -> str:
            return "_Opaque"

    assert _codec._hash_sklearn_value(_Opaque(1), seen=set()) != _codec._hash_sklearn_value(
        _Opaque(2), seen=set()
    )

    # 8. Corrupt .skops archive yields DataError (never raw BadZipFile) & Study.save(Path)
    # refuses SklearnClassifier BEFORE touching skops.
    corrupt_dir = tmp_path / "corrupt_model"
    shutil.copytree(model_dir, corrupt_dir)
    (corrupt_dir / "estimator" / "classifier.skops").write_bytes(b"not-a-zip")
    with pytest.raises(DataError, match="could not be inspected"):
        pg.Model.load(corrupt_dir)

    study_path_val = pg.Study(
        name="bad-path-val", validations=[pg.ModelValidation(model=corrupt_dir, name="v1")]
    )
    with pytest.raises(SpecError, match="SklearnClassifier"):
        study_path_val.save(tmp_path / "should_not_exist")
    assert not (tmp_path / "should_not_exist").exists()

    # 9. Atomic save_model preserves existing model if dump_skops fails.
    atomic_dir = tmp_path / "atomic_model"
    rf_model.save(atomic_dir, min_cell_count=0)
    monkeypatch.setattr(
        skops_mod.io, "dump", lambda *a, **kw: (_ for _ in ()).throw(TypeError("boom"))
    )
    with pytest.raises(SpecError, match="could not be saved"):
        rf_model.save(atomic_dir, min_cell_count=0)
    monkeypatch.undo()
    assert pg.Model.load(atomic_dir) is not None

    # 10. Tampering checks on model.json, estimator.json, covariates.parquet, and predict_risk.
    tamper_dir = tmp_path / "tamper_model"
    shutil.copytree(model_dir, tamper_dir)
    hdr = json.loads((tamper_dir / "model.json").read_text())
    hdr["shareable"] = True
    (tamper_dir / "model.json").write_text(json.dumps(hdr))
    with pytest.raises(DataError, match="shareable: false"):
        pg.Model.load(tamper_dir)

    extra_key_dir = tmp_path / "extra_key_model"
    shutil.copytree(model_dir, extra_key_dir)
    ehdr = json.loads((extra_key_dir / "estimator" / "estimator.json").read_text())
    ehdr["unexpected_key"] = 123
    (extra_key_dir / "estimator" / "estimator.json").write_text(json.dumps(ehdr))
    with pytest.raises(DataError, match="unexpected or missing"):
        pg.Model.load(extra_key_dir)

    null_cov_dir = tmp_path / "null_cov_model"
    shutil.copytree(model_dir, null_cov_dir)
    write_parquet(
        pa.table({"covariate_id": pa.array([None, None], type=pa.int64())}),
        null_cov_dir / "estimator" / "covariates.parquet",
    )
    with pytest.raises(DataError, match="covariates do not match"):
        pg.Model.load(null_cov_dir)

    # Mismatched covariate_id alignment in predict_risk raises DataError.
    ref = rf_model._input_reference
    wrong_ref = ref.set_column(
        0, "covariate_id", pa.array([9991, 9992][: ref.num_rows], type=pa.int64())
    )
    bad_ids_feat = Features.from_csr(
        csr_array((2, ref.num_rows)), wrong_ref, row_ids=np.array([0, 1], dtype=np.int64)
    )
    with pytest.raises(DataError, match="order or ids"):
        rf_model.fitted_estimator.predict_risk(bad_ids_feat)

    # All-NaN predict_proba raises DataError cleanly with no RuntimeWarning, and 3-column shape
    # is rejected.
    class _AllNanClf:
        def predict_proba(self, X: Any) -> Any:  # noqa: ANN401
            return np.full((X.shape[0], 2), np.nan)

    class _ThreeColClf:
        def predict_proba(self, X: Any) -> Any:  # noqa: ANN401
            return np.full((X.shape[0], 3), 1 / 3)

    ok_feat = Features.from_csr(
        csr_array((2, ref.num_rows)), ref, row_ids=np.array([0, 1], dtype=np.int64)
    )
    cov_ids = ref.column("covariate_id").to_numpy(zero_copy_only=False)
    with warnings.catch_warnings(record=True) as nan_warns:
        warnings.simplefilter("always")
        with pytest.raises(DataError, match="non-finite"):
            SklearnFitted(_AllNanClf(), covariate_ids=cov_ids, positive_index=1).predict_risk(
                ok_feat
            )
    assert not nan_warns
    with pytest.raises(DataError, match="unexpected shape"):
        SklearnFitted(_ThreeColClf(), covariate_ids=cov_ids, positive_index=1).predict_risk(ok_feat)

    # 11. Ingestion boundaries: Study.load and read_study_export refuse SklearnClassifier
    # WITHOUT calling skops.io.load.
    lr_study = pg.Study(
        name="safe-study",
        analyses=[
            pg.Analysis(
                problem=PROBLEM,
                estimator=pg.XGBoost(n_trees=5, max_depth=2, learning_rate=0.2),
            )
        ],
    )
    lr_study.save(tmp_path / "crafted_study")
    sjson = json.loads((tmp_path / "crafted_study" / "study.json").read_text())
    shutil.copytree(model_dir, tmp_path / "crafted_study" / "models" / "validation_1")
    sjson["validations"] = [
        {
            "model": "models/validation_1",
            "target": None,
            "outcome": None,
            "horizons": None,
            "recalibrate": False,
            "name": "smuggled",
        }
    ]
    (tmp_path / "crafted_study" / "study.json").write_text(json.dumps(sjson))

    skops_called = False

    def _forbid_skops(*a: object, **kw: object) -> object:
        nonlocal skops_called
        skops_called = True
        raise AssertionError("skops.io.load must not be called during Study.load / collect")

    monkeypatch.setattr(skops_mod.io, "load", _forbid_skops)
    with pytest.raises(SpecError, match="shareable: false"):
        pg.Study.load(tmp_path / "crafted_study")
    assert not skops_called

    # Craft a study export zip whose development model directory holds a SklearnClassifier.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gb_res = pg.run(lr_study, cdm)
    good_zip = tmp_path / "good.zip"
    gb_res.export(good_zip)
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(good_zip) as zf:
        zf.extractall(unpacked)
    (dev_sub,) = (unpacked / "development").iterdir()
    shutil.rmtree(dev_sub / "model")
    shutil.copytree(model_dir, dev_sub / "model")
    # Update manifests so SHA-256 passes and the test exercises _load_shareable directly.
    from prognos._export.writers import _write_manifest

    for target_dir in (dev_sub, unpacked):
        m = json.loads((target_dir / "manifest.json").read_text())
        tables = m.pop("tables")
        m.pop("files")
        m.pop("schema")
        (target_dir / "manifest.json").unlink()
        _write_manifest(target_dir, m, tables)
    crafted_zip = tmp_path / "crafted.zip"
    with zipfile.ZipFile(crafted_zip, "w") as zf:
        for file in sorted(unpacked.rglob("*")):
            if file.is_file():
                zf.write(file, file.relative_to(unpacked).as_posix())
    with pytest.raises(DataError, match="shareable: false"):
        read_study_export(crafted_zip)
    assert not skops_called
    monkeypatch.undo()

    # 12. Local validation study resumption reuses the SAME validations/<hash> directory,
    # pg.check passes with warn on SklearnClassifier, and report omits JSON promise.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dev = pg.develop(
            PROBLEM,
            cdm,
            estimator=pg.SklearnClassifier(RandomForestClassifier(n_estimators=5)),
            split=pg.Split(test_fraction=0.25, folds=2),
            cache=eunomia_cache,
            seed=0,
        )
        val_study = pg.Study(
            name="local-val-resume",
            validations=[pg.ModelValidation(model=dev.model, name="v1")],
        )
        val_out = tmp_path / "val_run_out"
        pg.run(val_study, cdm, output=val_out)
        pg.run(val_study, cdm, output=val_out)
        val_folders = list((val_out / "validations").iterdir())
        assert len(val_folders) == 1

        check_study = pg.Study.grid(
            name="local-check",
            problems=[PROBLEM],
            estimators=[pg.SklearnClassifier(RandomForestClassifier(n_estimators=5))],
        )
        diag = pg.check(check_study, cdm)
        assert diag.ok
        spec_check = next(c for c in diag.checks if c.id.startswith("specification."))
        assert spec_check.status == "warn"

        with pytest.raises(SpecError, match="no_such_param"):
            pg.SklearnClassifier(
                RandomForestClassifier(n_estimators=5),
                search={"no_such_param": pg.Choice([1, 2])},
            )

    rep = tmp_path / "sk_report.html"
    dev.report(rep)
    rep_html = rep.read_text(encoding="utf-8")
    assert "RandomForestClassifier" in rep_html
    assert "The analysis specification" in rep_html
    assert "full specification is given as JSON" not in rep_html

    # Corrupt analysis_classifier.skops in DevelopmentResult.load -> DataError
    res_dir = tmp_path / "dev_res_corrupt"
    dev.save(res_dir)
    (res_dir / "analysis_classifier.skops").write_bytes(b"not-a-zip")
    with pytest.raises(DataError, match="could not be inspected"):
        pg.DevelopmentResult.load(res_dir)


@pytest.mark.slow
def test_sklearn_round2_tree_bounds_cycles_slots_digest_and_tampering(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("skops")
    import functools
    import shutil
    import subprocess
    import types

    from sklearn.decomposition import TruncatedSVD
    from sklearn.ensemble import (
        GradientBoostingClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression as SkLogistic
    from sklearn.linear_model import SGDClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.svm import SVC

    from prognos._analysis.study import _model_identity
    from prognos._backends.sklearn import (
        _validate_skops_object,
        _validate_tree,
        _validate_tree_predictor,
        sklearn_state_digest,
    )
    from prognos.preprocessing import Impute

    # 1. Tree validation: n_features > max_features and cycles are rejected.
    wide_tree = types.SimpleNamespace(
        node_count=3,
        n_features=502,
        children_left=np.array([1, -1, -1], dtype=np.int64),
        children_right=np.array([2, -1, -1], dtype=np.int64),
        feature=np.array([501, -2, -2], dtype=np.int64),
        threshold=np.array([0.5, -2.0, -2.0], dtype=np.float64),
        value=np.zeros((3, 1, 2), dtype=np.float64),
    )
    with pytest.raises(DataError, match="exceeding model limit"):
        _validate_tree(wide_tree, max_features=2)

    cyclic_tree = types.SimpleNamespace(
        node_count=2,
        n_features=2,
        children_left=np.array([0, -1], dtype=np.int64),
        children_right=np.array([1, -1], dtype=np.int64),
        feature=np.array([0, -2], dtype=np.int64),
        threshold=np.array([0.5, -2.0], dtype=np.float64),
        value=np.zeros((2, 1, 2), dtype=np.float64),
    )
    with pytest.raises(DataError, match="cycle"):
        _validate_tree(cyclic_tree, max_features=2)

    # 2. TreePredictor validation: malformed, OOB feature_idx, cycle, and OOB bitset_idx.
    with pytest.raises(DataError, match="invalid or missing node structure"):
        _validate_tree_predictor(types.SimpleNamespace(nodes=None), max_features=2)

    node_dtype = np.dtype(
        [
            ("is_leaf", np.uint8),
            ("left", np.uint32),
            ("right", np.uint32),
            ("feature_idx", np.uint32),
            ("is_categorical", np.uint8),
            ("bitset_idx", np.uint32),
        ]
    )
    oob_nodes = np.zeros(3, dtype=node_dtype)
    oob_nodes[0] = (0, 1, 2, 99, 0, 0)
    oob_nodes[1] = (1, 0, 0, 0, 0, 0)
    oob_nodes[2] = (1, 0, 0, 0, 0, 0)
    with pytest.raises(DataError, match="out-of-bounds node indices"):
        _validate_tree_predictor(types.SimpleNamespace(nodes=oob_nodes), max_features=2)

    cyc_nodes = np.zeros(2, dtype=node_dtype)
    cyc_nodes[0] = (0, 0, 1, 0, 0, 0)
    cyc_nodes[1] = (1, 0, 0, 0, 0, 0)
    with pytest.raises(DataError, match="cycle"):
        _validate_tree_predictor(types.SimpleNamespace(nodes=cyc_nodes), max_features=2)

    cat_nodes = np.zeros(3, dtype=node_dtype)
    cat_nodes[0] = (0, 1, 2, 0, 1, 5)
    cat_nodes[1] = (1, 0, 0, 0, 0, 0)
    cat_nodes[2] = (1, 0, 0, 0, 0, 0)
    bad_cat_pred = types.SimpleNamespace(
        nodes=cat_nodes,
        raw_left_cat_bitsets=np.zeros((1, 8), dtype=np.uint32),
        binned_left_cat_bitsets=np.zeros((1, 8), dtype=np.uint32),
    )
    with pytest.raises(DataError, match="out-of-bounds bitset"):
        _validate_tree_predictor(bad_cat_pred, max_features=2)

    # 3. _validate_skops_object traverses __slots__ (including name-mangled slots).
    class _FakeTree:
        __module__ = "sklearn.tree._tree"
        __name__ = "Tree"

    _FakeTree.__name__ = "Tree"
    slotted_bad = _FakeTree()
    slotted_bad.node_count = 2  # type: ignore[attr-defined]
    slotted_bad.n_features = 2  # type: ignore[attr-defined]
    slotted_bad.children_left = np.array([0, -1], dtype=np.int64)  # type: ignore[attr-defined]
    slotted_bad.children_right = np.array([1, -1], dtype=np.int64)  # type: ignore[attr-defined]
    slotted_bad.feature = np.array([0, -2], dtype=np.int64)  # type: ignore[attr-defined]
    slotted_bad.threshold = np.array([0.5, -2.0], dtype=np.float64)  # type: ignore[attr-defined]
    slotted_bad.value = np.zeros((2, 1, 2), dtype=np.float64)  # type: ignore[attr-defined]

    class _SlotsHolder:
        __slots__ = ("__hidden",)

        def __init__(self, tree: object) -> None:
            self.__hidden = tree

    with pytest.raises(DataError, match="cycle"):
        _validate_skops_object(_SlotsHolder(slotted_bad), max_features=2)

    # 4. Deterministic _model_identity across save/load and across processes for GB, SGD, HGB,
    # SVC(probability=True), and FunctionTransformer.
    data = _synthetic_prediction_data(n=120, seed=13)
    part = pg.split(data, pg.Split(test_fraction=0.25, folds=2), seed=13)

    classifiers: list[tuple[str, Any, list[Any]]] = [
        ("gb", GradientBoostingClassifier(n_estimators=5, max_depth=2), [Impute()]),
        ("sgd", SGDClassifier(loss="log_loss", max_iter=50), [Impute()]),
        (
            "hgb",
            Pipeline(
                [
                    ("svd", TruncatedSVD(n_components=1)),
                    ("hgb", HistGradientBoostingClassifier(max_iter=5, max_depth=2)),
                ]
            ),
            [Impute()],
        ),
        ("svc", SVC(probability=True, C=1.0), [Impute()]),
        (
            "fn_pipe",
            Pipeline([("abs", FunctionTransformer(np.abs)), ("clf", SkLogistic(max_iter=50))]),
            [Impute()],
        ),
    ]
    saved_dirs: list[tuple[str, Path, str]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        for label, clf, prep in classifiers:
            model = pg.fit(pg.SklearnClassifier(clf), data, part, preprocessing=prep, seed=13)
            mdir = tmp_path / f"det_{label}"
            model.save(mdir, min_cell_count=0)
            reloaded = pg.Model.load(mdir)
            id_mem = _model_identity(model)
            id_load = _model_identity(reloaded)
            assert id_mem == id_load, label
            saved_dirs.append((label, mdir, id_mem))

    # Python-function FunctionTransformer digest is deterministic across processes (no 0x... repr).
    def _py_id(x: Any) -> Any:  # noqa: ANN401
        return x

    fn_digest = sklearn_state_digest(FunctionTransformer(_py_id))
    fn_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from sklearn.preprocessing import FunctionTransformer\n"
            "from prognos._backends.sklearn import sklearn_state_digest\n"
            "def _py_id(x):\n"
            "    return x\n"
            "print(sklearn_state_digest(FunctionTransformer(_py_id)))\n",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert fn_proc.stdout.strip() != ""
    # Different qualnames (<locals> vs top-level) differ, but two subprocesses agree identically.
    fn_proc2 = subprocess.run(
        [
            sys.executable,
            "-c",
            "from sklearn.preprocessing import FunctionTransformer\n"
            "from prognos._backends.sklearn import sklearn_state_digest\n"
            "def _py_id(x):\n"
            "    return x\n"
            "print(sklearn_state_digest(FunctionTransformer(_py_id)))\n",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert fn_proc.stdout.strip() == fn_proc2.stdout.strip()
    assert fn_digest == sklearn_state_digest(FunctionTransformer(_py_id))

    # Cross-process identity check in a fresh Python interpreter.
    check_script = (
        "import json, sys, prognos as pg\n"
        "from prognos._analysis.study import _model_identity\n"
        "out = {p: _model_identity(pg.Model.load(p)) for p in sys.argv[1:]}\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_script, *(str(p) for _, p, _ in saved_dirs)],
        check=True,
        capture_output=True,
        text=True,
    )
    remote = json.loads(proc.stdout)
    for label, mdir, id_mem in saved_dirs:
        assert remote[str(mdir)] == id_mem, label

    # 5. Tampering guards on injected_params and model.json classifier_type.
    rf = pg.fit(
        pg.SklearnClassifier(RandomForestClassifier(n_estimators=5, max_depth=3)),
        data,
        part,
        seed=13,
    )
    rf_dir = tmp_path / "rf_tamper_base"
    rf.save(rf_dir, min_cell_count=0)

    bad_inj = tmp_path / "rf_bad_injected"
    shutil.copytree(rf_dir, bad_inj)
    ehdr = json.loads((bad_inj / "estimator" / "estimator.json").read_text())
    ehdr["injected_params"] = {"max_depth": 999}
    (bad_inj / "estimator" / "estimator.json").write_text(json.dumps(ehdr))
    with pytest.raises(DataError, match="injected_params"):
        pg.Model.load(bad_inj)

    bad_inj_val = tmp_path / "rf_bad_injected_val"
    shutil.copytree(rf_dir, bad_inj_val)
    ehdr2 = json.loads((bad_inj_val / "estimator" / "estimator.json").read_text())
    ehdr2["injected_params"] = {"random_state": 42}
    (bad_inj_val / "estimator" / "estimator.json").write_text(json.dumps(ehdr2))
    with pytest.raises(DataError, match="injected_params"):
        pg.Model.load(bad_inj_val)

    bad_ctype = tmp_path / "rf_bad_ctype"
    shutil.copytree(rf_dir, bad_ctype)
    mhdr = json.loads((bad_ctype / "model.json").read_text())
    mhdr["estimator"]["classifier_type"] = "totally.fake.Class"
    (bad_ctype / "model.json").write_text(json.dumps(mhdr))
    with pytest.raises(DataError, match="classifier_type"):
        pg.Model.load(bad_ctype)

    # 6. _hash_sklearn_value distinguishes functools.partial and stateful callable instances.
    def _scale(x: Any, k: int = 1) -> Any:  # noqa: ANN401
        return x * k

    p_a = pg.SklearnClassifier(
        Pipeline(
            [("f", FunctionTransformer(functools.partial(_scale, k=2))), ("clf", SkLogistic())]
        )
    )
    p_b = pg.SklearnClassifier(
        Pipeline(
            [("f", FunctionTransformer(functools.partial(_scale, k=99))), ("clf", SkLogistic())]
        )
    )
    assert _codec.spec_hash(p_a) != _codec.spec_hash(p_b)

    class _CallableScale:
        __slots__ = ("__k",)

        def __init__(self, k: int) -> None:
            self.__k = k

        def __call__(self, x: Any) -> Any:  # noqa: ANN401
            return x * self.__k

    c_a = pg.SklearnClassifier(
        Pipeline([("f", FunctionTransformer(_CallableScale(2))), ("clf", SkLogistic())])
    )
    c_b = pg.SklearnClassifier(
        Pipeline([("f", FunctionTransformer(_CallableScale(99))), ("clf", SkLogistic())])
    )
    assert _codec.spec_hash(c_a) != _codec.spec_hash(c_b)
