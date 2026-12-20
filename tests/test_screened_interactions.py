"""Tests for ScreenedInteractions, Rao score screening, presets, and recency cleanups."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pytest
from scipy.sparse import csr_matrix

import prognos as pg
from prognos import _codec
from prognos._backends.boosting import _xgboost_fill_masks
from prognos._backends.steps import (
    FittedScreenedInteractions,
    _select_demographic_columns,
    fit_log_transform,
    fit_presence_indicators,
    load_screened_interactions,
)
from prognos._db.covariates import analysis_identity, reference_schema
from prognos._engine.native import native_module
from prognos._errors import DataError, SpecError
from prognos.covariates import Concepts, Window
from prognos.extend import Features, TrainingData
from prognos.preprocessing import (
    Impute,
    LogTransform,
    Normalize,
    PresenceIndicators,
    QuantileSplines,
    RemoveRareCovariates,
    RemoveRedundantCovariates,
    ScreenedInteractions,
    linear,
    linear_max,
    plp,
)


def _make_ref(rows: list[dict[str, object]]) -> pa.Table:
    schema = reference_schema()
    full = [
        {
            "covariate_id": int(r["covariate_id"]),  # type: ignore[arg-type]
            "name": str(r["name"]),
            "analysis": str(r.get("analysis", "Test")),
            "concept_id": int(r.get("concept_id", 0)),  # type: ignore[arg-type]
            "unit_concept_id": r.get("unit_concept_id"),
            "value_concept_id": r.get("value_concept_id"),
            "window_start": r.get("window_start"),
            "window_end": r.get("window_end"),
            "is_binary": bool(r.get("is_binary", True)),
            "missing_means_zero": bool(r.get("missing_means_zero", True)),
        }
        for r in rows
    ]
    return pa.Table.from_pylist(full, schema=schema)


# --- Rust kernel statistical & numerical safety ---------------------------------------------


def test_screen_interactions_var_weights_prevents_rare_outcome_zero_event_inflation() -> None:
    native = native_module()
    assert native is not None

    # 1,000 rows, baseline prevalence p = 0.01:
    # - Pair (0, 1): 100 joint rows, 0 events (pure null noise: expected 1 event)
    # - Pair (2, 3): 100 joint rows, 10 events (true 10x positive interaction!)
    n_rows = 1000
    p = np.full(n_rows, 0.01, dtype=np.float64)
    y = np.zeros(n_rows, dtype=np.float64)
    y[200:210] = 1.0  # 10 events inside pair (2, 3)

    dense = np.zeros((n_rows, 4), dtype=np.float64)
    dense[0:100, 0] = 1.0
    dense[0:100, 1] = 1.0
    dense[200:300, 2] = 1.0
    dense[200:300, 3] = 1.0
    mat = csr_matrix(dense)

    resid = y - p
    var_w = p * (1.0 - p)
    empty = np.empty(0, dtype=np.int64)
    targets = np.array([0, 1, 2, 3], dtype=np.int64)

    # With model-based Rao variance weights p*(1-p):
    # - Null 0-event pair (0, 1): |U| = 1.0, sqrt(den_sq) ≈ 0.995 -> z ≈ 1.005 (rejected!)
    # - True 10x signal pair (2, 3): |U| = 9.0, sqrt(den_sq) ≈ 0.995 -> z ≈ 9.045 (selected #1!)
    _, _, ra, rb, rz = native.screen_interactions_csr(
        mat.indptr,
        mat.indices,
        mat.data,
        4,
        empty,
        empty,
        targets,
        resid,
        30,
        2.8,
        5,
        var_w,
    )
    assert list(zip(ra.tolist(), rb.tolist(), strict=True)) == [(2, 3)]
    assert rz[0] == pytest.approx(9.0 / math.sqrt(100 * 0.01 * 0.99), rel=1e-6)

    # Length mismatch on var_weights raises ValueError.
    with pytest.raises(ValueError, match="var_weights length"):
        native.screen_interactions_csr(
            mat.indptr,
            mat.indices,
            mat.data,
            4,
            empty,
            empty,
            targets,
            resid,
            30,
            2.8,
            5,
            var_w[:-1],
        )


def test_apply_pairwise_products_f32_overflow_underflow_and_nonfinite_scale() -> None:
    native = native_module()
    assert native is not None

    # Row 0: normal finite f32 product (2.0 * 3.0 = 6.0)
    # Row 1: f32 overflow (1e25 * 1e25 -> inf in f32, finite in f64) -> must be omitted!
    # Row 2: f32 underflow (1e-30 * 1e-30 -> 0.0 in f32, nonzero in f64) -> must be omitted!
    dense = np.array(
        [
            [2.0, 3.0],
            [1e25, 1e25],
            [1e-30, 1e-30],
        ],
        dtype=np.float32,
    )
    mat = csr_matrix(dense)
    pa_arr = np.array([0], dtype=np.int64)
    pb_arr = np.array([1], dtype=np.int64)
    out_ip, out_idx, out_data = native.apply_pairwise_products_csr(
        mat.indptr, mat.indices, mat.data, 2, pa_arr, pb_arr, 1.0
    )
    out = csr_matrix((out_data, out_idx, out_ip), shape=(3, 3))
    assert out.data.dtype == np.float32
    assert np.all(np.isfinite(out.data))
    assert np.all(out.data != 0.0)
    assert out[0, 2] == pytest.approx(6.0)
    assert out[1, 2] == 0.0
    assert out[2, 2] == 0.0

    for bad_scale in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="scale must be finite"):
            native.apply_pairwise_products_csr(
                mat.indptr, mat.indices, mat.data, 2, pa_arr, pb_arr, bad_scale
            )


# --- Spec validation, presets, codec, and safety guards -------------------------------------


def test_screened_interactions_spec_validation_and_codec_round_trip() -> None:
    spec = ScreenedInteractions(
        demographic_predictors=20,
        candidate_predictors=30,
        max_pairs=15,
        min_z=2.5,
        min_joint_count=10,
        scale=0.5,
    )
    encoded = _codec.encode(spec)
    assert _codec.decode(encoded, ScreenedInteractions) == spec

    with pytest.raises(SpecError, match="demographic_predictors"):
        ScreenedInteractions(demographic_predictors=-1)
    with pytest.raises(SpecError, match="demographic_predictors"):
        ScreenedInteractions(demographic_predictors=True)  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="min_joint_count"):
        ScreenedInteractions(min_joint_count=0)
    with pytest.raises(SpecError, match="min_z"):
        ScreenedInteractions(min_z=-0.1)
    with pytest.raises(SpecError, match="scale"):
        ScreenedInteractions(scale=0.0)
    with pytest.raises(SpecError, match="stage1_variance"):
        ScreenedInteractions(stage1_variance=float("inf"))


def test_preprocessing_presets_and_interactions_conflict_guards() -> None:
    assert linear() == (
        RemoveRareCovariates(min_fraction=0.001),
        PresenceIndicators(columns="all"),
        LogTransform(columns="counts"),
        Normalize(method="robust"),
        QuantileSplines(bins=8, columns="continuous"),
    )
    assert not any(isinstance(s, Impute) for s in linear())
    assert linear(interactions=True) == (*linear(), ScreenedInteractions())
    assert linear_max(max_pairs=25) == (*linear(), ScreenedInteractions(max_pairs=25))
    assert plp() == (RemoveRareCovariates(min_fraction=0.001), Normalize(method="max"))
    assert plp(remove_redundant=True) == (
        RemoveRareCovariates(min_fraction=0.001),
        RemoveRedundantCovariates(),
        Normalize(method="max"),
    )

    with pytest.raises(SpecError, match="interactions must be a bool or ScreenedInteractions"):
        linear(interactions="yes")  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="remove_redundant"):
        plp(remove_redundant="yes")  # type: ignore[arg-type]

    # LogisticRegression(interactions=True) + custom preprocessing without ScreenedInteractions
    # must raise SpecError in both Analysis and fit().
    prob = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
    with pytest.raises(SpecError, match="cannot be combined with a custom preprocessing"):
        pg.Analysis(
            problem=prob,
            estimator=pg.LogisticRegression(interactions=True),
            preprocessing=plp(),
        )
    # Including ScreenedInteractions explicitly is allowed.
    pg.Analysis(
        problem=prob,
        estimator=pg.LogisticRegression(interactions=True),
        preprocessing=[RemoveRareCovariates(), ScreenedInteractions(max_pairs=10)],
    )

    # fit() also guards against the same conflict.
    X = csr_matrix(np.eye(20, 4, dtype=np.float64))
    y = np.array([i % 2 == 0 for i in range(20)], dtype=np.bool_)
    data = pg.PredictionData.from_csr(X, outcome=y)
    with pytest.raises(SpecError, match="cannot be combined with a custom preprocessing"):
        pg.fit(pg.LogisticRegression(interactions=True), data, preprocessing=plp())


def test_prepared_split_missingness_guard_still_catches_xgb_split_for_logistic() -> None:
    # Even though LogisticRegression.default_preprocessing() uses Normalize("robust") instead
    # of Impute(), fitting LogisticRegression on a PreparedSplit made for XGBoost (which has
    # neither Impute nor Normalize("robust")) MUST still raise SpecError when measurements exist.
    rng = np.random.default_rng(7)
    n = 60
    mat = csr_matrix(
        np.column_stack(
            [
                rng.binomial(1, 0.4, size=n).astype(np.float64),
                np.where(rng.random(n) < 0.3, rng.normal(5.0, 1.0, size=n), 0.0),
            ]
        )
    )
    # Keep column 1 genuinely sparse (missing != 0)
    mat_c = mat.tocsc()
    c1_rows = np.flatnonzero(mat[:, 1].toarray().ravel() != 0.0)
    mat_sparse = csr_matrix(
        (
            np.concatenate([mat[:, 0].data, mat[:, 1].toarray().ravel()[c1_rows]]),
            (
                np.concatenate([mat[:, 0].nonzero()[0], c1_rows]),
                np.concatenate(
                    [np.zeros(mat[:, 0].nnz, dtype=np.int64), np.ones(c1_rows.size, dtype=np.int64)]
                ),
            ),
        ),
        shape=(n, 2),
    )
    del mat_c
    y = rng.binomial(1, 0.35, size=n).astype(np.bool_)
    data = pg.PredictionData.from_csr(
        mat_sparse,
        outcome=y,
        covariate_names=["cond", "lab"],
        is_binary=[True, False],
        missing_means_zero=[True, False],
    )
    part = pg.split(data, seed=0)
    xgb_prep = pg.prepare(data, part, for_estimator=pg.XGBoost())
    with pytest.raises(SpecError, match="missing-value handling"):
        pg.fit(pg.LogisticRegression(variance=0.1), xgb_prep)


# --- Recency preprocessing & XGBoost cleanups -----------------------------------------------


def test_recency_skipped_by_log_counts_deduped_by_presence_and_sparse_for_xgboost() -> None:
    count_analysis = analysis_identity(
        Concepts(domain="condition", window=Window(None, -1), value="count", ancestors=True)
    )
    recency_analysis = analysis_identity(
        Concepts(domain="condition", window=Window(None, -1), value="recency", ancestors=True)
    )
    standalone_rec_analysis = analysis_identity(
        Concepts(domain="procedure", window=Window(None, -1), value="recency", ancestors=False)
    )
    ref = _make_ref(
        [
            {
                "covariate_id": 10,
                "name": "count: diabetes",
                "analysis": count_analysis,
                "concept_id": 201826,
                "window_start": None,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 11,
                "name": "recency: diabetes",
                "analysis": recency_analysis,
                "concept_id": 201826,
                "window_start": None,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 12,
                "name": "recency: surgery (standalone)",
                "analysis": standalone_rec_analysis,
                "concept_id": 4001,
                "window_start": None,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": True,
            },
        ]
    )
    dense = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.25, 0.50],
            [3.0, 0.50, 0.20],
            [5.0, 0.15, 0.0],
        ],
        dtype=np.float64,
    )
    feats = Features.from_csr(csr_matrix(dense), ref, row_ids=np.arange(4, dtype=np.int64))

    # 1. LogTransform("counts") transforms count (10), skips both recency columns (11, 12).
    fitted_log = fit_log_transform(feats, columns="counts")
    assert fitted_log.state()["covariate_ids"] == [10]

    # 2. PresenceIndicators("all") emits present for count (10) and standalone recency (12),
    #    and skips duplicate recency (11) shadowed by matching count (10).
    fitted_pres = fit_presence_indicators(feats, columns="all")
    pres_sources = [int(r["source_covariate_id"]) for r in fitted_pres.state()["indicators"]]
    assert pres_sources == [10, 12]

    # 3. XGBoost treats recency columns as sparse (fill_mask=False, drop_zero=True).
    fill_mask, drop_zero = _xgboost_fill_masks(feats)
    assert fill_mask.tolist() == [False, False, False]
    assert drop_zero.tolist() == [True, True, True]


def test_select_demographic_columns_excludes_five_year_groups_and_duplicate_sex() -> None:
    rows = [
        {"analysis": "Demographics", "concept_id": -1, "name": "age in years", "is_binary": False},
        {
            "analysis": "Demographics",
            "concept_id": -110,
            "name": "age group: 50-54",
            "is_binary": True,
        },
        {
            "analysis": "Demographics",
            "concept_id": -111,
            "name": "age group: 55-59",
            "is_binary": True,
        },
        {"analysis": "Demographics", "concept_id": 8507, "name": "sex: male", "is_binary": True},
        {"analysis": "Demographics", "concept_id": 8532, "name": "sex: female", "is_binary": True},
        {"analysis": "Demographics", "concept_id": 8527, "name": "race: white", "is_binary": True},
    ]
    assert _select_demographic_columns(rows) == [0, 4]


def test_fitted_screened_interactions_rust_vs_python_parity_and_load_validation() -> None:
    ref = _make_ref(
        [
            {"covariate_id": 100, "name": "a", "is_binary": False, "missing_means_zero": True},
            {"covariate_id": 200, "name": "b", "is_binary": True, "missing_means_zero": True},
        ]
    )
    mat = csr_matrix(np.array([[2.0, 1.0], [3.0, 0.0], [0.0, 1.0], [4.0, 1.0]], dtype=np.float64))
    feats = Features.from_csr(mat, ref, row_ids=np.arange(4, dtype=np.int64))
    fitted = FittedScreenedInteractions(
        [
            {
                "covariate_id": 999,
                "name": "a * b",
                "analysis": "ScreenedInteractions",
                "concept_id": 0,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": None,
                "window_end": None,
                "is_binary": False,
                "missing_means_zero": True,
                "source_a_covariate_id": 100,
                "source_b_covariate_id": 200,
            }
        ],
        scale=0.5,
    )
    reloaded = load_screened_interactions(fitted.state())
    out_rust = reloaded.transform(feats)
    with patch("prognos._backends.steps.native_module", return_value=None):
        out_py = reloaded.transform(feats)
    np.testing.assert_allclose(out_rust.to_csr().toarray(), out_py.to_csr().toarray())
    np.testing.assert_allclose(out_rust.to_csr()[:, 2].toarray().ravel(), [1.0, 0.0, 0.0, 2.0])

    # Malformed state rejected cleanly.
    with pytest.raises(DataError, match="malformed"):
        load_screened_interactions({"scale": 0.0, "pairs": []})
    with pytest.raises(DataError, match="malformed"):
        load_screened_interactions({"scale": 1.0, "pairs": [{"covariate_id": True}]})


# --- End-to-end Cyclops tests -------------------------------------------------------------


@pytest.mark.cyclops
def test_screened_interactions_recovers_planted_interaction_and_prunes_at_predict(
    tmp_path: Path,
) -> None:
    pytest.importorskip("cyclops")
    rng = np.random.default_rng(123)
    n = 1200
    age = rng.normal(0.0, 1.0, size=n)
    x1 = rng.binomial(1, 0.35, size=n).astype(np.float64)
    x2 = rng.binomial(1, 0.35, size=n).astype(np.float64)
    noise = rng.binomial(1, 0.2, size=(n, 6)).astype(np.float64)
    X_dense = np.column_stack([age, x1, x2, noise])
    # Strong main effects + strong x1 * x2 interaction
    logits = -1.5 + 0.8 * age + 0.9 * x1 + 0.9 * x2 + 2.4 * (x1 * x2)
    y = rng.random(n) < (1.0 / (1.0 + np.exp(-logits)))

    data = pg.PredictionData.from_csr(
        csr_matrix(X_dense),
        outcome=y,
        covariate_names=["age in years", "x1", "x2", *[f"n{k}" for k in range(6)]],
        is_binary=[False, True, True, *([True] * 6)],
        missing_means_zero=[True] * 9,
    )
    part = pg.split(data, seed=7)
    est = pg.LogisticRegression(variance=0.5, interactions=True)
    model = pg.fit(est, data, part, seed=7)

    # Confirm ScreenedInteractions ran and selected x1 * x2.
    inter_step = model._fitted_steps[-1]
    assert isinstance(inter_step, FittedScreenedInteractions)
    pair_names = {p["name"] for p in inter_step.state()["pairs"]}
    assert "x1 * x2" in pair_names or "x2 * x1" in pair_names

    # Save/load round-trip preserves exact predictions.
    save_dir = tmp_path / "inter_model"
    model.save(save_dir)
    loaded = pg.Model.load(save_dir)
    p1 = pg.predict(model, data, rows=part.test).risk
    p2 = pg.predict(loaded, data, rows=part.test).risk
    np.testing.assert_allclose(p1, p2, rtol=1e-12, atol=1e-12)

    # Backward column pruning in _features_for_predict matches unpruned full transform!
    test_rows = np.asarray(part.test, dtype=np.int64)
    pruned_feats = model._features_for_predict(data, test_rows)
    full_feats = model._features(data, test_rows)
    p_pruned = model._fitted_estimator.predict_risk(pruned_feats)
    p_full = model._fitted_estimator.predict_risk(full_feats)
    np.testing.assert_allclose(p_pruned, p_full, rtol=1e-12, atol=1e-12)


@pytest.mark.cyclops
def test_logistic_interactions_eunomia_report_and_plp_bridge_hint(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    pytest.importorskip("cyclops")
    from prognos.bridge import plp as plp_bridge

    prob = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
    res = pg.develop(
        prob,
        cdm,
        estimator=pg.LogisticRegression(variance=0.1, interactions=True),
        split=pg.Split(test_fraction=0.25, folds=2),
        bootstrap_samples=0,
        seed=0,
    )
    html_path = tmp_path / "report.html"
    res.report(html_path)
    html = html_path.read_text(encoding="utf-8")
    assert "training median after" in html
    assert "without dense imputation" in html

    # Trying to export rich default model to R PLP gives a clear Covariates.plp() hint.
    with pytest.raises(DataError):
        plp_bridge.export_model(res.model, tmp_path / "r_out")


@pytest.mark.cyclops
def test_screened_interactions_handles_tiny_or_single_class_cohort() -> None:
    pytest.importorskip("cyclops")
    ref = _make_ref([{"covariate_id": 1, "name": "a"}, {"covariate_id": 2, "name": "b"}])
    mat = csr_matrix(np.ones((10, 2), dtype=np.float64))
    feats = Features.from_csr(mat, ref, row_ids=np.arange(10, dtype=np.int64))
    td = TrainingData(
        features=feats,
        outcome=np.zeros(10, dtype=np.bool_),
        days_at_risk=np.full(10, 365, dtype=np.int64),
        validation=None,
        seed=0,
        threads=1,
    )
    fitted = ScreenedInteractions(min_joint_count=5).fit(td)
    assert isinstance(fitted, FittedScreenedInteractions)
    assert fitted.state()["pairs"] == []
