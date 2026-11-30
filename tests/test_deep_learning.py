"""End-to-end and unit tests for Milestone 7 deep learning (MLP, ResNet, Transformer)."""

from __future__ import annotations

import json
import sys
import warnings
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from scipy.sparse import csr_matrix

import prognos as pg
from prognos._analysis.development import _develop_on, _filled
from prognos._backends.torch_backend import TorchFitted
from prognos._data import PredictionData
from prognos._engine.events import EventArrays
from prognos._errors import DataError, MissingDependencyError, SpecError
from prognos._fitting import take_rows
from prognos.covariates import Covariates, Demographics, Events, Window
from prognos.extend import Estimator, Features, TrainingData
from tests.sharing_audit import audit_counts, development_truth

pytestmark = pytest.mark.torch

PROBLEM = pg.Problem(
    target=pg.Cohort(1),
    outcome=pg.Cohort(3),
    time_at_risk=pg.TimeAtRisk(1, 365),
    name="dl_test",
)


def _site(name: str, cdm_source_name: str) -> pg.DataSource:
    return pg.DataSource(
        name=name,
        cdm_source_name=cdm_source_name,
        cdm_version="v5.4",
        vocabulary_version=None,
        source_release_date=None,
        dialect="duckdb",
    )


def _synthetic_prediction_data(
    *,
    n: int = 160,
    seed: int = 0,
    with_events: bool = False,
    with_measurement: bool = False,
    source_name: str = "dev_site",
    cdm_source_name: str = "Dev Site",
) -> PredictionData:
    rng = np.random.default_rng(seed)
    row_ids = np.arange(n, dtype=np.int64)
    person_ids = np.arange(n, dtype=np.int64)

    age = rng.normal(55.0, 12.0, size=n).clip(20.0, 90.0)
    x_pos = (rng.random(n) < 0.45).astype(np.float64)
    x_neg = (rng.random(n) < 0.35).astype(np.float64)
    recent_event = (rng.random(n) < 0.5).astype(np.float64)

    logit = -1.1 + 2.2 * x_pos - 1.5 * x_neg + 0.03 * (age - 55.0)
    if with_events:
        logit = logit + 1.4 * recent_event
    prob = 1.0 / (1.0 + np.exp(-logit))
    outcome = rng.random(n) < prob
    if not outcome.any():
        outcome[0] = True
    if outcome.all():
        outcome[-1] = False

    rows: list[dict[str, Any]] = []
    for i in range(n):
        rows.append({"row_id": i, "covariate_id": 100, "value": float(age[i]), "day_offset": None})
        if x_pos[i] > 0:
            rows.append({"row_id": i, "covariate_id": 101, "value": 1.0, "day_offset": None})
        if x_neg[i] > 0:
            rows.append({"row_id": i, "covariate_id": 102, "value": 1.0, "day_offset": None})
        if with_measurement and i % 3 != 0:
            rows.append(
                {
                    "row_id": i,
                    "covariate_id": 103,
                    "value": float(rng.normal(5.0, 1.0)),
                    "day_offset": None,
                }
            )
        if with_events:
            # Every person gets dated event 201, either recent (-5 days) or distant (-400 days),
            # plus a second earlier occurrence for some people.
            day = -5 if recent_event[i] > 0 else -400
            rows.append({"row_id": i, "covariate_id": 201, "value": 1.0, "day_offset": day})
            if i % 2 == 0:
                rows.append(
                    {"row_id": i, "covariate_id": 202, "value": 1.0, "day_offset": day - 30}
                )

    cov_schema = pa.schema(
        [
            pa.field("row_id", pa.int32()),
            pa.field("covariate_id", pa.int64()),
            pa.field("value", pa.float32()),
            pa.field("day_offset", pa.int32()),
        ]
    )
    cov_table = pa.Table.from_pylist(rows, schema=cov_schema)

    ref_rows: list[dict[str, Any]] = [
        {
            "covariate_id": 100,
            "name": "age in years",
            "analysis": "Demographics",
            "concept_id": None,
            "unit_concept_id": None,
            "value_concept_id": None,
            "window_start": None,
            "window_end": None,
            "is_binary": False,
            "missing_means_zero": True,
        },
        {
            "covariate_id": 101,
            "name": "condition alpha",
            "analysis": "Concepts",
            "concept_id": 101,
            "unit_concept_id": None,
            "value_concept_id": None,
            "window_start": -365,
            "window_end": -1,
            "is_binary": True,
            "missing_means_zero": True,
        },
        {
            "covariate_id": 102,
            "name": "condition beta",
            "analysis": "Concepts",
            "concept_id": 102,
            "unit_concept_id": None,
            "value_concept_id": None,
            "window_start": -365,
            "window_end": -1,
            "is_binary": True,
            "missing_means_zero": True,
        },
    ]
    if with_measurement:
        ref_rows.append(
            {
                "covariate_id": 103,
                "name": "lab value",
                "analysis": "MeasurementValues",
                "concept_id": 103,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -365,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": False,
            }
        )
    if with_events:
        ref_rows.extend(
            [
                {
                    "covariate_id": 201,
                    "name": "event gamma",
                    "analysis": "Events",
                    "concept_id": 201,
                    "unit_concept_id": None,
                    "value_concept_id": None,
                    "window_start": -730,
                    "window_end": -1,
                    "is_binary": True,
                    "missing_means_zero": True,
                },
                {
                    "covariate_id": 202,
                    "name": "event delta",
                    "analysis": "Events",
                    "concept_id": 202,
                    "unit_concept_id": None,
                    "value_concept_id": None,
                    "window_start": -730,
                    "window_end": -1,
                    "is_binary": True,
                    "missing_means_zero": True,
                },
            ]
        )

    ref_schema = pa.schema(
        [
            pa.field("covariate_id", pa.int64()),
            pa.field("name", pa.string()),
            pa.field("analysis", pa.string()),
            pa.field("concept_id", pa.int64()),
            pa.field("unit_concept_id", pa.int64()),
            pa.field("value_concept_id", pa.int64()),
            pa.field("window_start", pa.int32()),
            pa.field("window_end", pa.int32()),
            pa.field("is_binary", pa.bool_()),
            pa.field("missing_means_zero", pa.bool_()),
        ]
    )
    reference = pa.Table.from_pylist(ref_rows, schema=ref_schema)

    population = pa.table(
        {
            "row_id": pa.array(row_ids, type=pa.int32()),
            "person_id": pa.array(person_ids, type=pa.int64()),
            "index_date": pa.array(np.zeros(n, dtype=np.int32)).cast(pa.date32()),
            "outcome": pa.array(outcome, type=pa.bool_()),
            "days_to_outcome": pa.array(
                [100 if y else None for y in outcome.tolist()], type=pa.int32()
            ),
            "days_at_risk": pa.array(np.full(n, 365, dtype=np.int32)),
            "follow_up_complete": pa.array([True] * n, type=pa.bool_()),
            "days_of_prior_observation": pa.array(np.full(n, 730, dtype=np.int32)),
            "age": pa.array(age.astype(np.int16)),
            "sex": pa.array(["female" if i % 2 == 0 else "male" for i in range(n)]),
            "race": pa.array(["unknown"] * n),
            "ethnicity": pa.array(["unknown"] * n),
        }
    )
    return PredictionData.from_arrow(
        PROBLEM,
        population=population,
        covariates=cov_table,
        covariate_reference=reference,
        source=_site(source_name, cdm_source_name),
    )


class _StrictHTML(HTMLParser):
    """Minimal strict HTML5 tag balancer to check report validity."""

    _VOID = frozenset({"meta", "img", "br", "hr", "input", "link"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in self._VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        assert self.stack and self.stack[-1] == tag, f"mismatched </{tag}> (stack={self.stack})"
        self.stack.pop()


def test_features_events_arrow_roundtrip_and_take_rows() -> None:
    reference = pa.table(
        {
            "covariate_id": pa.array([10, 20, 30], pa.int64()),
            "is_binary": [False, True, True],
            "missing_means_zero": [True, True, True],
        }
    )
    table = pa.table(
        {
            "row_id": pa.array([0, 0, 0, 1, 1], pa.int64()),
            "covariate_id": pa.array([10, 20, 20, 10, 30], pa.int64()),
            "value": pa.array([42.0, 1.0, 1.0, 50.0, 1.0], pa.float64()),
            "day_offset": pa.array([None, -100, -10, None, -5], pa.int32()),
        }
    )
    features = Features.from_arrow(table, reference)
    assert features.has_events
    assert features.shape == (2, 3)

    roundtripped = features.to_arrow()
    assert roundtripped.column_names == ["row_id", "covariate_id", "value", "day_offset"]
    rows_out = sorted(
        (int(r["row_id"]), int(r["covariate_id"]), float(r["value"]), r["day_offset"])
        for r in roundtripped.to_pylist()
    )
    assert rows_out == [
        (0, 10, 42.0, None),
        (0, 20, 1.0, -100),
        (0, 20, 1.0, -10),
        (1, 10, 50.0, None),
        (1, 30, 1.0, -5),
    ]

    rebuilt = Features.from_arrow(roundtripped, reference)
    assert rebuilt.has_events
    np.testing.assert_array_equal(rebuilt.to_csr().toarray(), features.to_csr().toarray())

    subset = take_rows(features, np.array([1], dtype=np.int64))
    assert subset.has_events
    assert subset.n_rows == 1
    assert subset._events is not None
    assert subset._events.day_offsets.tolist() == [-5]

    bad_events = EventArrays(
        indptr=np.array([0, 0], dtype=np.int64),
        indices=np.empty(0, dtype=np.int32),
        data=np.empty(0, dtype=np.float64),
        day_offsets=np.empty(0, dtype=np.int32),
        event_columns=np.array([False, True, True], dtype=np.bool_),
    )
    with pytest.raises(DataError, match="do not match"):
        Features.from_csr(features.to_csr(), reference, row_ids=features.row_ids, events=bad_events)


@pytest.mark.parametrize(
    ("estimator", "with_events"),
    [
        (
            pg.MLP(
                layers=1,
                hidden_size=16,
                embedding_size=8,
                epochs=4,
                batch_size=32,
                learning_rate=1e-2,
                device="cpu",
            ),
            False,
        ),
        (
            pg.ResNet(
                blocks=1,
                hidden_size=16,
                hidden_factor=2,
                embedding_size=8,
                epochs=4,
                batch_size=32,
                learning_rate=1e-2,
                device="cpu",
            ),
            False,
        ),
        (
            pg.Transformer(
                blocks=1,
                token_size=16,
                heads=4,
                epochs=4,
                batch_size=32,
                learning_rate=1e-2,
                device="cpu",
            ),
            False,
        ),
        (
            pg.Transformer(
                blocks=1,
                token_size=16,
                heads=4,
                epochs=4,
                batch_size=32,
                learning_rate=1e-2,
                max_events=16,
                device="cpu",
            ),
            True,
        ),
    ],
    ids=["mlp", "resnet", "transformer_static", "transformer_events"],
)
def test_architectures_fit_predict_determinism(estimator: Estimator, with_events: bool) -> None:
    pytest.importorskip("torch")
    data = _synthetic_prediction_data(n=140, seed=7, with_events=with_events)
    partition = pg.split(data, pg.Split(test_fraction=0.25, folds=2), seed=7)

    m1 = pg.fit(estimator, data, partition, seed=11)
    m2 = pg.fit(estimator, data, partition, seed=11)
    assert isinstance(m1.fitted_estimator, TorchFitted)
    assert m1.intercept is None
    assert m1.importance is None
    if with_events:
        assert m1.fitted_estimator.config.has_temporal_events is True

    p1 = pg.predict(m1, data, rows=partition.test)
    p2 = pg.predict(m2, data, rows=partition.test)
    r1 = np.asarray(p1.to_arrow().column("risk").to_numpy())
    r2 = np.asarray(p2.to_arrow().column("risk").to_numpy())
    np.testing.assert_allclose(r1, r2, atol=1e-6)
    assert np.all((r1 > 0.0) & (r1 < 1.0))


def test_tuning_early_stopping_and_with_rounds() -> None:
    pytest.importorskip("torch")
    data = _synthetic_prediction_data(n=160, seed=13)
    partition = pg.split(data, pg.Split(test_fraction=0.2, folds=2), seed=13)
    estimator = pg.MLP(
        layers=pg.Choice((1, 2)),
        hidden_size=16,
        embedding_size=8,
        epochs=6,
        patience=2,
        batch_size=32,
        learning_rate="auto",
        device="cpu",
    )
    model = pg.fit(estimator, data, partition, seed=5)
    assert model.tuning is not None
    assert model.tuning.num_rows == 2
    assert sum(1 for r in model.tuning.to_pylist() if r["selected"]) == 1
    assert model.cv_predictions is not None
    assert isinstance(model.estimator, pg.MLP)
    assert 1 <= model.estimator.epochs <= 6
    assert estimator._with_rounds(3).epochs == 3
    assert estimator._with_rounds(100).epochs == 6
    assert estimator._with_rounds(0).epochs == 1


def test_zero_covariates_batch_size_one_and_empty_rows(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    n = 40
    empty_ref = pa.table({"covariate_id": pa.array([], pa.int64())})
    empty_csr = csr_matrix((n, 0), dtype=np.float64)
    outcome = np.array([i % 4 == 0 for i in range(n)], dtype=np.bool_)
    features = Features.from_csr(empty_csr, empty_ref, row_ids=np.arange(n, dtype=np.int64))
    val_features = Features.from_csr(
        csr_matrix((10, 0), dtype=np.float64), empty_ref, row_ids=np.arange(10, dtype=np.int64)
    )
    training = TrainingData(
        features=features,
        outcome=outcome,
        days_at_risk=np.full(n, 365, dtype=np.int64),
        validation=TrainingData(
            features=val_features,
            outcome=outcome[:10],
            days_at_risk=np.full(10, 365, dtype=np.int64),
            validation=None,
            seed=0,
            threads=1,
        ),
        seed=0,
        threads=1,
    )
    spec = pg.MLP(layers=1, hidden_size=8, embedding_size=4, epochs=2, device="cpu")
    fitted = spec.fit(training)
    assert isinstance(fitted, TorchFitted)
    assert fitted.best_rounds == 1
    preds = fitted.predict_risk(features)
    np.testing.assert_allclose(preds, np.full(n, 0.25))

    # Empty rows prediction
    zero_rows = Features.from_csr(
        csr_matrix((0, 0), dtype=np.float64), empty_ref, row_ids=np.empty(0, dtype=np.int64)
    )
    assert fitted.predict_risk(zero_rows).shape == (0,)

    # Zero-covariate save/load round-trip
    fitted.save(tmp_path / "zero_cov")
    assert not (tmp_path / "zero_cov" / "weights.safetensors").exists()
    reloaded = spec.load_fitted(tmp_path / "zero_cov")
    np.testing.assert_allclose(reloaded.predict_risk(features), preds)

    # batch_size=1 and empty rows on a non-empty feature set
    data = _synthetic_prediction_data(n=32, seed=19)
    small_spec = pg.MLP(
        layers=1,
        hidden_size=8,
        embedding_size=4,
        epochs=2,
        batch_size=1,
        learning_rate=1e-2,
        device="cpu",
    )
    model = pg.fit(
        small_spec,
        data,
        pg.split(data, pg.Split(test_fraction=0.25, folds=2), seed=19),
        seed=19,
    )
    p = pg.predict(model, data, rows=np.array([0], dtype=np.int64))
    assert p.to_arrow().num_rows == 1
    empty_feats = Features.from_csr(
        csr_matrix((0, model._feature_reference.num_rows), dtype=np.float64),
        model._feature_reference,
        row_ids=np.empty(0, dtype=np.int64),
    )
    assert model.fitted_estimator.predict_risk(empty_feats).shape == (0,)


def test_validation_and_error_contracts() -> None:
    pytest.importorskip("torch")
    data = _synthetic_prediction_data(n=40, seed=3)
    feats = Features.from_csr(
        data.covariate_data.to_csr(),
        data.covariate_data.reference,
        row_ids=np.arange(40, dtype=np.int64),
    )
    outcome = np.asarray(data.population.column("outcome").to_numpy(), dtype=np.bool_)
    td = TrainingData(
        features=feats,
        outcome=outcome,
        days_at_risk=np.full(40, 365, dtype=np.int64),
        validation=None,
        seed=0,
        threads=1,
    )
    # Unresolved Search raises SpecError
    with pytest.raises(SpecError, match="still a Search"):
        pg.MLP(layers=pg.Choice((1, 2)), device="cpu").fit(td)
    # Single-class outcome raises DataError
    with pytest.raises(DataError, match="both outcomes and non-outcomes"):
        pg.MLP(layers=1, hidden_size=8, embedding_size=4, epochs=1, device="cpu").fit(
            TrainingData(
                features=feats,
                outcome=np.zeros(40, dtype=np.bool_),
                days_at_risk=td.days_at_risk,
                validation=None,
                seed=0,
                threads=1,
            )
        )
    # Explicit cuda unavailable raises DataError (under CPU-only environment)
    import torch

    if not torch.cuda.is_available():
        with pytest.raises(DataError, match="CUDA is not available"):
            pg.MLP(layers=1, hidden_size=8, embedding_size=4, epochs=1, device="cuda").fit(td)

    # Column mismatch at predict_risk raises DataError
    fitted = pg.MLP(
        layers=1, hidden_size=8, embedding_size=4, epochs=1, learning_rate=1e-2, device="cpu"
    ).fit(td)
    wrong_ref = pa.table({"covariate_id": pa.array([999, 998, 997], pa.int64())})
    wrong_feats = Features.from_csr(feats.to_csr(), wrong_ref, row_ids=feats.row_ids)
    with pytest.raises(DataError, match="do not match training order or ids"):
        fitted.predict_risk(wrong_feats)


def test_save_load_portability_study_validate_recalibrate_export_and_report(
    tmp_path: Path, no_bootstrap: None
) -> None:
    pytest.importorskip("torch")
    import torch

    dev_data = _synthetic_prediction_data(
        n=200,
        seed=31,
        with_events=True,
        with_measurement=True,
        source_name="site_a",
        cdm_source_name="Site A",
    )
    ext_data = _synthetic_prediction_data(
        n=120,
        seed=47,
        with_events=True,
        with_measurement=True,
        source_name="site_b",
        cdm_source_name="Site B",
    )
    est = pg.Transformer(
        blocks=1,
        token_size=16,
        heads=4,
        epochs=3,
        batch_size=32,
        learning_rate=1e-2,
        max_events=16,
        device="cpu",
    )
    analysis = _filled(
        pg.Analysis(
            problem=PROBLEM,
            estimator=est,
            split=pg.Split(test_fraction=0.25, folds=2),
            seed=31,
        )
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dev = _develop_on(analysis, dev_data, threads=1, stage=["split"], stacklevel=1)

    assert isinstance(dev.model.fitted_estimator, TorchFitted)
    # Events survived RemoveRareCovariates, Normalize, Impute!
    assert dev.model.fitted_estimator.config.has_temporal_events is True

    # Model.save / Model.load round-trip parity & no pickle files
    model_dir = tmp_path / "transformer_model"
    dev.model.save(model_dir)
    est_dir = model_dir / "estimator"
    assert (est_dir / "weights.safetensors").is_file()
    header = json.loads((est_dir / "estimator.json").read_text(encoding="utf-8"))
    assert header["format"] == "prognos.safetensors/1.0"
    forbidden = [
        p for p in model_dir.rglob("*") if p.suffix.lower() in {".pkl", ".pickle", ".pt", ".pth"}
    ]
    assert forbidden == []

    # Simulate loading a CUDA-trained model at a CPU-only receiving site
    cfg_path = est_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["device"] = "cuda:0"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    reloaded = pg.Model.load(model_dir)
    assert isinstance(reloaded.fitted_estimator, TorchFitted)
    assert reloaded.fitted_estimator.device == torch.device("cpu")
    orig_pred = pg.predict(dev.model, ext_data)
    load_pred = pg.predict(reloaded, ext_data)
    np.testing.assert_allclose(
        orig_pred.to_arrow().column("risk").to_numpy(),
        load_pred.to_arrow().column("risk").to_numpy(),
        atol=1e-6,
    )

    # External validate & recalibrate preserve Events through preprocessing
    ext_features = dev.model._features(
        ext_data, np.arange(ext_data.population.num_rows, dtype=np.int64)
    )
    assert ext_features.has_events
    val = pg.validate(reloaded, ext_data)
    assert val.evaluation.n == 120
    recal = pg.recalibrate(val, method="intercept")
    assert recal.evaluation.label == "recalibrated"

    # Study.save / Study.load round-trip with MLP, ResNet, Transformer
    study = pg.Study(
        name="dl_study",
        analyses=[
            pg.Analysis(problem=PROBLEM, estimator=est, name="tr"),
            pg.Analysis(problem=PROBLEM, estimator=pg.MLP(device="cpu"), name="mlp"),
            pg.Analysis(problem=PROBLEM, estimator=pg.ResNet(device="cpu"), name="resnet"),
        ],
    )
    study.save(tmp_path / "study")
    loaded_study = pg.Study.load(tmp_path / "study")
    assert [a.name for a in loaded_study.analyses] == ["tr", "mlp", "resnet"]

    # Export + sharing privacy audit
    export_dir = tmp_path / "export"
    dev.export(export_dir, min_cell_count=5)
    audit_counts(export_dir, development_truth(dev), 5, kind="development")

    # Report HTML validity and accurate non-linear description
    report_path = tmp_path / "report.html"
    dev.report(report_path, min_cell_count=5)
    html_text = report_path.read_text(encoding="utf-8")
    parser = _StrictHTML()
    parser.feed(html_text)
    assert parser.stack == []
    assert "Covariates enter the model linearly" not in html_text
    assert "sinusoidal time encodings" in html_text
    assert "coefficient per unit as recorded" not in html_text


def test_missing_torch_dependency_raises_helpful_error(monkeypatch: pytest.MonkeyPatch) -> None:
    data = _synthetic_prediction_data(n=30, seed=5)
    feats = Features.from_csr(
        data.covariate_data.to_csr(),
        data.covariate_data.reference,
        row_ids=np.arange(30, dtype=np.int64),
    )
    outcome = np.asarray(data.population.column("outcome").to_numpy(), dtype=np.bool_)
    td = TrainingData(
        features=feats,
        outcome=outcome,
        days_at_risk=np.full(30, 365, dtype=np.int64),
        validation=None,
        seed=0,
        threads=1,
    )
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(MissingDependencyError, match=r'pip install "prognos\[torch\]"'):
        pg.MLP(layers=1, hidden_size=8, embedding_size=4, epochs=1, device="cpu").fit(td)


@pytest.mark.slow
def test_journey_6_eunomia_transformer_vs_lasso(
    cdm: pg.CdmDatabase, tmp_path: Path, no_bootstrap: None
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("cyclops")

    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 1095),
        name="gi_bleed_3yr",
    )
    covariates = Covariates([Demographics(age="years"), Events(window=Window(-730, -1))])
    study = pg.Study(
        name="journey6",
        analyses=[
            pg.Analysis(
                problem=problem,
                covariates=covariates,
                estimator=pg.Transformer(
                    blocks=pg.Choice((1, 2)),
                    token_size=16,
                    heads=4,
                    epochs=3,
                    batch_size=256,
                    learning_rate=1e-2,
                    device="cpu",
                ),
                split=pg.Split(test_fraction=0.25, folds=2),
                name="transformer",
            ),
            pg.Analysis(
                problem=problem,
                covariates=covariates,
                estimator=pg.LogisticRegression(variance=0.1),
                split=pg.Split(test_fraction=0.25, folds=2),
                name="lasso",
            ),
        ],
    )
    output_dir = tmp_path / "j6_out"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = pg.run(study, cdm, output=output_dir)
        resumed = pg.run(study, cdm, output=output_dir)

    assert len(first.developments) == 2
    assert first.failures.num_rows == 0
    assert len(resumed.developments) == 2
    assert resumed.failures.num_rows == 0

    comparison = first.compare("auroc")
    assert set(comparison.column("analysis").to_pylist()) == {"transformer", "lasso"}
    assert all(v is not None for v in comparison.column("value").to_pylist())

    by_name = {d.analysis.name: d for d in first.developments}
    tr_dev = by_name["transformer"]
    assert tr_dev.model.tuning is not None
    assert tr_dev.model.tuning.num_rows == 2
    assert tr_dev.evaluation["test"].metrics.num_rows > 0
    assert isinstance(tr_dev.model.fitted_estimator, TorchFitted)
    assert tr_dev.model.fitted_estimator.config.has_temporal_events is True


def test_train_ignores_test_only_events_and_non_temporal_transformer_ignores_predict_events() -> (
    None
):
    pytest.importorskip("torch")
    n = 40
    rng = np.random.default_rng(77)
    row_ids = np.arange(n, dtype=np.int64)
    age = rng.normal(55.0, 10.0, size=n).clip(25.0, 85.0)
    outcome = np.array([i % 3 == 0 for i in range(n)], dtype=bool)
    population = pa.table(
        {
            "row_id": pa.array(row_ids, type=pa.int32()),
            "person_id": pa.array(row_ids, type=pa.int64()),
            "index_date": pa.array(np.zeros(n, dtype=np.int32)).cast(pa.date32()),
            "outcome": pa.array(outcome, type=pa.bool_()),
            "days_to_outcome": pa.array(
                [100 if y else None for y in outcome.tolist()], type=pa.int32()
            ),
            "days_at_risk": pa.array(np.full(n, 365, dtype=np.int32)),
            "follow_up_complete": pa.array([True] * n, type=pa.bool_()),
            "days_of_prior_observation": pa.array(np.full(n, 730, dtype=np.int32)),
            "age": pa.array(age.astype(np.int16)),
            "sex": pa.array(["female" if i % 2 == 0 else "male" for i in range(n)]),
            "race": pa.array(["unknown"] * n),
            "ethnicity": pa.array(["unknown"] * n),
        }
    )
    cov_schema = pa.schema(
        [
            pa.field("row_id", pa.int32()),
            pa.field("covariate_id", pa.int64()),
            pa.field("value", pa.float32()),
            pa.field("day_offset", pa.int32()),
        ]
    )
    ref_schema = pa.schema(
        [
            pa.field("covariate_id", pa.int64()),
            pa.field("name", pa.string()),
            pa.field("analysis", pa.string()),
            pa.field("concept_id", pa.int64()),
            pa.field("unit_concept_id", pa.int64()),
            pa.field("value_concept_id", pa.int64()),
            pa.field("window_start", pa.int32()),
            pa.field("window_end", pa.int32()),
            pa.field("is_binary", pa.bool_()),
            pa.field("missing_means_zero", pa.bool_()),
        ]
    )
    reference = pa.Table.from_pylist(
        [
            {
                "covariate_id": 100,
                "name": "age in years",
                "analysis": "Demographics",
                "concept_id": None,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": None,
                "window_end": None,
                "is_binary": False,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 101,
                "name": "condition alpha",
                "analysis": "Concepts",
                "concept_id": 101,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -365,
                "window_end": -1,
                "is_binary": True,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 201,
                "name": "event gamma",
                "analysis": "Events",
                "concept_id": 201,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -730,
                "window_end": -1,
                "is_binary": True,
                "missing_means_zero": True,
            },
        ],
        schema=ref_schema,
    )

    static_rows: list[dict[str, Any]] = []
    for i in range(n):
        static_rows.append(
            {"row_id": i, "covariate_id": 100, "value": float(age[i]), "day_offset": None}
        )
        if i % 2 == 0:
            static_rows.append({"row_id": i, "covariate_id": 101, "value": 1.0, "day_offset": None})

    base_data = PredictionData.from_arrow(
        PROBLEM,
        population=population,
        covariates=pa.Table.from_pylist(static_rows, schema=cov_schema),
        covariate_reference=reference,
        source=_site("dev_site", "Dev Site"),
    )
    partition = pg.split(base_data, pg.Split(test_fraction=0.25, folds=2), seed=77)
    test_ids = set(partition.test.tolist())
    assert test_ids

    test_dated_rows = list(static_rows)
    test_undated_rows = list(static_rows)
    for row_id in sorted(test_ids):
        test_dated_rows.append(
            {"row_id": row_id, "covariate_id": 201, "value": 1.0, "day_offset": -5}
        )
        test_undated_rows.append(
            {"row_id": row_id, "covariate_id": 201, "value": 1.0, "day_offset": None}
        )

    data_with_test_events = PredictionData.from_arrow(
        PROBLEM,
        population=population,
        covariates=pa.Table.from_pylist(test_dated_rows, schema=cov_schema),
        covariate_reference=reference,
        source=_site("dev_site", "Dev Site"),
    )
    data_without_dates = PredictionData.from_arrow(
        PROBLEM,
        population=population,
        covariates=pa.Table.from_pylist(test_undated_rows, schema=cov_schema),
        covariate_reference=reference,
        source=_site("dev_site", "Dev Site"),
    )

    model = pg.fit(
        pg.Transformer(
            blocks=1,
            token_size=16,
            heads=4,
            epochs=2,
            batch_size=8,
            learning_rate=1e-2,
            device="cpu",
        ),
        data_with_test_events,
        partition,
        preprocessing=(),
        seed=77,
    )
    assert isinstance(model.fitted_estimator, TorchFitted)
    assert model.fitted_estimator.config.has_temporal_events is False

    pred_with_dates = pg.predict(model, data_with_test_events, rows=partition.test)
    pred_without_dates = pg.predict(model, data_without_dates, rows=partition.test)
    np.testing.assert_allclose(
        pred_with_dates.to_arrow().column("risk").to_numpy(),
        pred_without_dates.to_arrow().column("risk").to_numpy(),
        atol=0.0,
    )


@pytest.mark.gpu
def test_cuda_train_save_and_load_on_cpu_parity(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    data = _synthetic_prediction_data(n=120, seed=55, with_events=True)
    partition = pg.split(data, pg.Split(test_fraction=0.25, folds=2), seed=55)
    estimators: list[tuple[str, Estimator]] = [
        (
            "mlp",
            pg.MLP(
                layers=1,
                hidden_size=16,
                embedding_size=8,
                epochs=3,
                batch_size=32,
                learning_rate=1e-2,
                device="cuda",
            ),
        ),
        (
            "resnet",
            pg.ResNet(
                blocks=1,
                hidden_size=16,
                hidden_factor=2,
                embedding_size=8,
                epochs=3,
                batch_size=32,
                learning_rate=1e-2,
                device="cuda",
            ),
        ),
        (
            "transformer",
            pg.Transformer(
                blocks=1,
                token_size=16,
                heads=4,
                epochs=3,
                batch_size=32,
                learning_rate=1e-2,
                max_events=16,
                device="cuda",
            ),
        ),
    ]
    for name, estimator in estimators:
        model = pg.fit(estimator, data, partition, seed=55)
        assert isinstance(model.fitted_estimator, TorchFitted)
        assert model.fitted_estimator.device.type == "cuda"
        cuda_pred = pg.predict(model, data, rows=partition.test)

        save_dir = tmp_path / f"cuda_{name}"
        model.save(save_dir)
        assert (save_dir / "estimator" / "weights.safetensors").is_file()

        cpu_model = pg.Model.load(save_dir)
        assert isinstance(cpu_model.fitted_estimator, TorchFitted)
        assert cpu_model.fitted_estimator.device == torch.device("cpu")
        cpu_pred = pg.predict(cpu_model, data, rows=partition.test)

        np.testing.assert_allclose(
            cuda_pred.to_arrow().column("risk").to_numpy(),
            cpu_pred.to_arrow().column("risk").to_numpy(),
            atol=1e-5,
        )
