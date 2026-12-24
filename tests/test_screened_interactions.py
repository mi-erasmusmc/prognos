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
    _find_duplicate_columns_python,
    _select_demographic_columns,
    fit_log_transform,
    fit_presence_indicators,
    fit_remove_redundant,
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
    dense[0:150, 0] = 1.0
    dense[50:200, 1] = 1.0  # 100 joint rows [50:150], non-subset overlap
    dense[150:300, 2] = 1.0
    dense[200:350, 3] = 1.0  # 100 joint rows [200:300], non-subset overlap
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
        RemoveRedundantCovariates(one_hot=False, duplicates=True),
        LogTransform(columns="counts"),
        Normalize(method="robust"),
        QuantileSplines(bins=8, columns="continuous"),
    )
    assert not any(isinstance(s, Impute) for s in linear())
    assert linear(interactions=True) == (*linear(), ScreenedInteractions())
    assert linear_max(max_pairs=25) == (*linear(), ScreenedInteractions(max_pairs=25))
    assert linear_max(outcome_type="survival") == (
        *linear(),
        ScreenedInteractions(outcome_type="survival"),
    )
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


# --- Zero-transpose parallel Rust exact-duplicate column deduplication ----------------------


@pytest.mark.parametrize("idx_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("val_dtype", [np.float32, np.float64])
def test_find_duplicate_columns_csr_rust_matches_python_across_dtypes(
    idx_dtype: type[np.integer[object]], val_dtype: type[np.floating[object]]
) -> None:
    native = native_module()
    assert native is not None

    # 8 columns:
    # 0, 1: identical sparse non-binary (rank 0 < rank 1 -> keep 0, drop 1)
    # 2: same rows/vals as 0,1 but absence_is_unknown=True -> MUST NOT be equated with 0/1!
    # 3: identical to 2 with absence_is_unknown=True (rank 3 > rank 2 -> drop 3)
    # 4: explicit stored 0.0 on mmz=True column matching col 0 -> identical to 0 (drop 4!)
    # 5: distinct values on same rows -> must keep
    # 6: all zero -> skipped (not marked duplicate; handled by constant check)
    # 7: negative zero -0.0 on unknown=True column matching +0.0 on col 2? Distinct rows -> keep
    dense = np.array(
        [
            [2.0, 2.0, 2.0, 2.0, 2.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=val_dtype,
    )
    mat = csr_matrix(dense)
    # Inject an explicit 0.0 into row 1 col 4 (mmz=True) to test implicit==explicit 0 handling.
    rows_l, cols_l = mat.nonzero()
    vals_l = mat.data
    rows_l = np.append(rows_l, 1)
    cols_l = np.append(cols_l, 4)
    vals_l = np.append(vals_l, val_dtype(0.0))
    mat2 = csr_matrix((vals_l, (rows_l, cols_l)), shape=dense.shape, dtype=val_dtype)
    mat2.sort_indices()
    ip = mat2.indptr.astype(idx_dtype)
    idx = mat2.indices.astype(idx_dtype)
    dat = mat2.data.astype(val_dtype)

    col_rank = np.arange(8, dtype=np.int64)
    unk = np.array([False, False, True, True, False, False, False, False], dtype=np.bool_)

    rust_dup = native.find_duplicate_columns_csr(ip, idx, dat, 8, col_rank, unk)
    py_dup = _find_duplicate_columns_python(mat2, col_rank, unk)
    np.testing.assert_array_equal(rust_dup, py_dup)
    assert rust_dup.tolist() == [False, True, False, True, True, False, False, False]


def test_remove_redundant_duplicates_prefers_leaf_and_narrow_window_and_preserves_one_hot() -> None:
    # Build multi-window counts where:
    # - Leaf (concept 100) has support=2 in -30d and support=2 in all-time
    # - Ancestor (concept 200) has support=2 in -30d (IDENTICAL to leaf 100!)
    #   but support=3 in all-time (because another patient has a sibling code!)
    # -> In -30d, cross-window set inclusion sees max_nnz[100]=2 < max_nnz[200]=3,
    #    so leaf 100 (-30d) is KEPT and redundant ancestor 200 (-30d) AND redundant
    #    identical wider window leaf 100 (all-time) are DROPPED!
    # - Meanwhile, sex: male & sex: female (mutually exclusive 1-hot) are BOTH KEPT when
    #   one_hot=False!
    anc_analysis = analysis_identity(
        Concepts(domain="condition", window=Window(-30, -1), value="count", ancestors=True)
    )
    all_analysis = analysis_identity(
        Concepts(domain="condition", window=Window(None, -1), value="count", ancestors=True)
    )
    ref = _make_ref(
        [
            {
                "covariate_id": 1001,
                "name": "leaf -30d",
                "analysis": anc_analysis,
                "concept_id": 100,
                "window_start": -30,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 1002,
                "name": "ancestor -30d (dup of leaf)",
                "analysis": anc_analysis,
                "concept_id": 200,
                "window_start": -30,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 1003,
                "name": "leaf all-time (dup of leaf -30d)",
                "analysis": all_analysis,
                "concept_id": 100,
                "window_start": None,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 1004,
                "name": "ancestor all-time (aggregates sibling -> unique!)",
                "analysis": all_analysis,
                "concept_id": 200,
                "window_start": None,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 2001,
                "name": "sex: male",
                "analysis": "Demographics",
                "concept_id": 8507,
                "is_binary": True,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 2002,
                "name": "sex: female",
                "analysis": "Demographics",
                "concept_id": 8532,
                "is_binary": True,
                "missing_means_zero": True,
            },
        ]
    )
    dense = np.array(
        [
            [2.0, 2.0, 2.0, 2.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    feats = Features.from_csr(csr_matrix(dense), ref, row_ids=np.arange(4, dtype=np.int64))

    fitted = fit_remove_redundant(feats, one_hot=False, duplicates=True)
    # Kept: 1001 (leaf -30d), 1004 (ancestor all-time), 2001 & 2002 (both sexes)
    # Dropped: 1002 (redundant ancestor -30d), 1003 (identical wider window leaf all-time)
    assert set(fitted.state()["removed_covariate_ids"]) == {1002, 1003}

    # Classic defaults (one_hot=True, duplicates=False) drop 1 sex level and keep duplicates.
    classic = fit_remove_redundant(feats)
    assert set(classic.state()["removed_covariate_ids"]) == {2001}

    # Codec round-trip & omit_if_default compatibility
    assert _codec.decode(_codec.encode(RemoveRedundantCovariates()), RemoveRedundantCovariates) == (
        RemoveRedundantCovariates()
    )
    dup_spec = RemoveRedundantCovariates(one_hot=False, duplicates=True)
    assert _codec.decode(_codec.encode(dup_spec), RemoveRedundantCovariates) == dup_spec
    with pytest.raises(SpecError, match="duplicates must be True or False"):
        RemoveRedundantCovariates(duplicates="yes")  # type: ignore[arg-type]


# --- Survival ScreenedInteractions & CoxRegression(interactions=True) -----------------------


def test_cox_regression_interactions_spec_codec_and_guards() -> None:
    cox_default = pg.CoxRegression()
    assert cox_default.interactions is False
    assert "interactions" not in _codec.encode(cox_default)
    assert not any(isinstance(s, ScreenedInteractions) for s in cox_default.default_preprocessing())

    cox_inter = pg.CoxRegression(interactions=True)
    assert cox_inter.interactions is True
    enc = _codec.encode(cox_inter)
    assert enc["interactions"] is True
    assert _codec.decode(enc, pg.CoxRegression) == cox_inter
    assert isinstance(cox_inter.default_preprocessing()[-1], ScreenedInteractions)

    with pytest.raises(SpecError, match="CoxRegression interactions must be True or False"):
        pg.CoxRegression(interactions="yes")  # type: ignore[arg-type]

    # ScreenedInteractions outcome_type validation & omit_if_default codec compatibility
    assert "outcome_type" not in _codec.encode(ScreenedInteractions())
    for ot in ("binary", "survival"):
        step = ScreenedInteractions(outcome_type=ot)
        enc_step = _codec.encode(step)
        assert enc_step["outcome_type"] == ot
        assert _codec.decode(enc_step, ScreenedInteractions) == step
    with pytest.raises(SpecError, match="outcome_type must be 'auto', 'binary', or 'survival'"):
        ScreenedInteractions(outcome_type="cox")  # type: ignore[arg-type]

    # Analysis guard rejects CoxRegression(interactions=True) with custom preprocessing omitting it
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        incomplete_follow_up="keep",
    )
    with pytest.raises(SpecError, match=r"CoxRegression\(interactions=True\) cannot be combined"):
        pg.Analysis(
            problem=problem,
            estimator=pg.CoxRegression(interactions=True),
            preprocessing=[RemoveRareCovariates()],
        )
    # Explicit ScreenedInteractions in custom preprocessing is allowed
    analysis_ok = pg.Analysis(
        problem=problem,
        estimator=pg.CoxRegression(interactions=True),
        preprocessing=[RemoveRareCovariates(), ScreenedInteractions()],
    )
    assert analysis_ok.preprocessing is not None


@pytest.mark.cyclops
def test_screened_interactions_survival_martingale_detects_interaction_and_fallback() -> None:
    pytest.importorskip("cyclops")
    rng = np.random.default_rng(7)
    n = 1200
    x0 = (rng.random(n) < 0.45).astype(np.float64)
    x1 = (rng.random(n) < 0.45).astype(np.float64)
    x2 = (rng.random(n) < 0.45).astype(np.float64)
    x3 = (rng.random(n) < 0.45).astype(np.float64)
    # Strong main effects for x0, x1, x2, x3 plus a large synergistic hazard interaction x0 * x1
    eta = 0.6 * x0 + 0.6 * x1 + 0.5 * x2 + 0.5 * x3 + 1.8 * (x0 * x1)
    event_t = np.ceil(rng.exponential(scale=500.0 * np.exp(-eta))).astype(np.int64).clip(1, 5000)
    censor_t = rng.integers(30, 366, size=n, dtype=np.int64)
    days = np.minimum(event_t, censor_t).clip(1, 365)
    outcome = event_t <= censor_t

    ref = _make_ref(
        [
            {"covariate_id": 10, "name": "cond_a", "is_binary": True},
            {"covariate_id": 11, "name": "cond_b", "is_binary": True},
            {"covariate_id": 12, "name": "cond_c", "is_binary": True},
            {"covariate_id": 13, "name": "cond_d", "is_binary": True},
        ]
    )
    mat = csr_matrix(np.column_stack([x0, x1, x2, x3]))
    feats = Features.from_csr(mat, ref, row_ids=np.arange(n, dtype=np.int64))
    td_surv = TrainingData(
        features=feats,
        outcome=outcome,
        days_at_risk=days,
        validation=None,
        seed=42,
        threads=1,
        outcome_type="survival",
    )

    # Auto mode follows TrainingData.outcome_type="survival"
    step_auto = ScreenedInteractions(
        demographic_predictors=0, candidate_predictors=4, max_pairs=5, min_z=2.8
    )
    fitted_auto = step_auto.fit(td_surv)
    pairs_auto = {
        (int(p["source_a_covariate_id"]), int(p["source_b_covariate_id"]))
        for p in fitted_auto.state()["pairs"]
    }
    assert (10, 11) in pairs_auto
    assert (12, 13) not in pairs_auto

    # Explicit outcome_type="survival" works even on default TrainingData (outcome_type="binary")
    td_default = TrainingData(
        features=feats,
        outcome=outcome,
        days_at_risk=days,
        validation=None,
        seed=42,
        threads=1,
    )
    fitted_explicit = ScreenedInteractions(
        demographic_predictors=0,
        candidate_predictors=4,
        max_pairs=5,
        min_z=2.8,
        outcome_type="survival",
    ).fit(td_default)
    assert fitted_explicit.state() == fitted_auto.state()

    # Non-aborting Stage-1: forcing stage1_max_iterations=2 still succeeds cleanly
    fitted_short = ScreenedInteractions(
        demographic_predictors=0,
        candidate_predictors=4,
        max_pairs=5,
        min_z=2.0,
        stage1_max_iterations=2,
        outcome_type="survival",
    ).fit(td_surv)
    assert isinstance(fitted_short, FittedScreenedInteractions)

    # Python fallback matches Rust kernel bit-for-bit on selected pairs
    with patch("prognos._backends.steps.native_module", return_value=None):
        fitted_py = step_auto.fit(td_surv)
    assert fitted_py.state() == fitted_auto.state()


@pytest.mark.cyclops
def test_cox_regression_interactions_e2e_save_load_report_and_prepare(tmp_path: Path) -> None:
    pytest.importorskip("cyclops")
    with pg.eunomia() as db:
        problem = pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
            incomplete_follow_up="keep",
        )
        pdata = pg.extract(problem, db, covariates=pg.Covariates.default())

    # Guard in pg.fit rejects custom preprocessing omitting ScreenedInteractions
    part = pg.split(pdata, pg.Split(test_fraction=0.25, folds=2), seed=7)
    with pytest.raises(SpecError, match=r"CoxRegression\(interactions=True\) cannot be combined"):
        pg.fit(
            pg.CoxRegression(interactions=True, variance=0.1),
            pdata,
            part,
            preprocessing=[RemoveRareCovariates()],
        )

    # End-to-end develop with CoxRegression(interactions=True)
    dev = pg.develop(
        problem,
        pdata,
        estimator=pg.CoxRegression(interactions=True, variance=0.1),
        horizons=[180, 365],
        split=pg.Split(test_fraction=0.25, folds=2),
        seed=7,
        threads=1,
        bootstrap_samples=0,
        ci="none",
        subgroups=(),
    )
    assert isinstance(dev.model.estimator, pg.CoxRegression)
    assert dev.model.estimator.interactions is True
    assert any(isinstance(s, ScreenedInteractions) for s in dev.model.preprocessing)
    assert any(isinstance(s, FittedScreenedInteractions) for s in dev.model._fitted_steps)

    # Save -> load round-trip reproduces exact survival predictions
    saved = dev.model.save(tmp_path / "cox_inter_model")
    loaded = pg.Model.load(saved)
    assert isinstance(loaded.estimator, pg.CoxRegression)
    assert loaded.estimator.interactions is True
    tbl1 = pg.predict(dev.model, pdata, rows=dev.partition.test, horizons=[180, 365]).to_arrow()
    tbl2 = pg.predict(loaded, pdata, rows=dev.partition.test, horizons=[180, 365]).to_arrow()
    for h in (180, 365):
        np.testing.assert_allclose(
            tbl1.column(f"risk_{h}").to_numpy(),
            tbl2.column(f"risk_{h}").to_numpy(),
            atol=1e-12,
        )
    assert np.all(tbl1.column("risk_365").to_numpy() >= tbl1.column("risk_180").to_numpy() - 1e-12)

    # TRIPOD report renders cleanly
    html_path = tmp_path / "cox_inter_report.html"
    dev.report(html_path)
    html_report = html_path.read_text(encoding="utf-8")
    assert "ScreenedInteractions" in html_report

    # PreparedSplit with for_estimator=CoxRegression(interactions=True) works seamlessly
    with pg.prepare(
        pdata, part, for_estimator=pg.CoxRegression(interactions=True), seed=7, threads=1
    ) as prep:
        assert prep.outcome_type == "survival"
        m_prep = pg.fit(pg.CoxRegression(interactions=True, variance=0.1), prep, seed=7)
    assert isinstance(m_prep.estimator, pg.CoxRegression)
    assert m_prep.estimator.interactions is True


# --- Review-round regression tests (Rust guards, parity, ranking, PreparedSplit, Study) ----


def test_screen_interactions_csr_validation_subset_and_exclude_group() -> None:
    native = native_module()
    assert native is not None

    n_rows = 200
    empty = np.empty(0, dtype=np.int64)
    # Col 0 (binary 0:120), Col 1 (binary subset 0:60 -> x0*x1 == x1!),
    # Col 2 (binary non-subset 40:140 -> 80 overlap with col 0),
    # Col 3 (continuous subset 0:60 with values 2.5 -> x0*x3 == x3!),
    # Col 4 (continuous non-subset 40:140 with values 2.5).
    dense = np.zeros((n_rows, 5), dtype=np.float64)
    dense[0:120, 0] = 1.0
    dense[0:60, 1] = 1.0
    dense[40:140, 2] = 1.0
    dense[0:60, 3] = 2.5
    dense[40:140, 4] = 2.5
    mat = csr_matrix(dense)

    resid = np.where(np.arange(n_rows) < 100, 0.8, -0.2)
    var_w = np.full(n_rows, 0.2, dtype=np.float64)
    demo_c = np.array([0], dtype=np.int64)
    demo_t = np.array([1, 2, 3, 4], dtype=np.int64)
    resid_t = np.array([0, 1, 2, 3, 4], dtype=np.int64)

    da, db, ra, rb, _ = native.screen_interactions_csr(
        mat.indptr, mat.indices, mat.data, 5, demo_c, demo_t, resid_t, resid, 30, 0.0, 20, var_w
    )
    demo_pairs = set(zip(da.tolist(), db.tolist(), strict=True))
    resid_pairs = set(zip(ra.tolist(), rb.tolist(), strict=True))
    # Binary-subset exact duplicates (0, 1) and (0, 3) must be rejected in BOTH pools
    assert (0, 1) not in demo_pairs and (0, 3) not in demo_pairs
    assert (0, 1) not in resid_pairs and (0, 3) not in resid_pairs
    assert (0, 2) in demo_pairs and (0, 4) in demo_pairs

    # exclude_group skips pairs sharing the same non-negative group while keeping -1 ungrouped
    eg = np.array([7, -1, 7, -1, -1], dtype=np.int64)
    da2, db2, ra2, rb2, _ = native.screen_interactions_csr(
        mat.indptr,
        mat.indices,
        mat.data,
        5,
        demo_c,
        demo_t,
        resid_t,
        resid,
        30,
        0.0,
        20,
        var_w,
        eg,
    )
    assert (0, 2) not in set(zip(da2.tolist(), db2.tolist(), strict=True))
    assert (0, 4) in set(zip(da2.tolist(), db2.tolist(), strict=True))
    assert (0, 2) not in set(zip(ra2.tolist(), rb2.tolist(), strict=True))

    # Validation: non-finite min_z, negative/inf var_weights, and exclude_group length mismatch
    with pytest.raises(ValueError, match="min_z"):
        native.screen_interactions_csr(
            mat.indptr, mat.indices, mat.data, 5, empty, empty, resid_t, resid, 30, float("nan"), 5
        )
    bad_vw = var_w.copy()
    bad_vw[0] = -0.1
    with pytest.raises(ValueError, match="var_weights"):
        native.screen_interactions_csr(
            mat.indptr, mat.indices, mat.data, 5, empty, empty, resid_t, resid, 30, 1.0, 5, bad_vw
        )
    with pytest.raises(ValueError, match="exclude_group"):
        native.screen_interactions_csr(
            mat.indptr,
            mat.indices,
            mat.data,
            5,
            empty,
            empty,
            resid_t,
            resid,
            30,
            1.0,
            5,
            var_w,
            np.zeros(3, dtype=np.int64),
        )

    # Overflowing den_sq (+inf) with min_z=0.0 must be rejected rather than returning z=0.0
    ov = np.zeros((40, 2), dtype=np.float64)
    ov[0:35, 0] = 1e160
    ov[0:35, 1] = 2.0
    ov_mat = csr_matrix(ov)
    _, _, ora, orb, _ = native.screen_interactions_csr(
        ov_mat.indptr,
        ov_mat.indices,
        ov_mat.data,
        2,
        empty,
        empty,
        np.array([0, 1], dtype=np.int64),
        np.ones(40, dtype=np.float64),
        30,
        0.0,
        5,
        np.ones(40, dtype=np.float64),
    )
    assert ora.size == 0 and orb.size == 0

    # find_duplicate_columns_csr skips columns with negative col_scope (-1)
    dup_m = csr_matrix(np.array([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float64))
    is_dup = native.find_duplicate_columns_csr(
        dup_m.indptr,
        dup_m.indices,
        dup_m.data,
        4,
        np.array([0, 1, 2, 3], dtype=np.int64),
        None,
        np.array([-1, -1, 0, 0], dtype=np.int32),
    )
    assert is_dup.tolist() == [False, False, False, True]


def test_remove_redundant_one_hot_duplicates_parity_nan_and_ranking() -> None:
    # 1. Exact Rust vs Python parity when one_hot=True AND duplicates=True
    ref = _make_ref(
        [
            {"covariate_id": 1, "name": "grp_a", "analysis": "Grp", "is_binary": True},
            {"covariate_id": 2, "name": "grp_a_dup", "analysis": "Grp", "is_binary": True},
            {"covariate_id": 3, "name": "grp_b", "analysis": "Grp", "is_binary": True},
            {"covariate_id": 10, "name": "other_b", "analysis": "Other", "is_binary": True},
        ]
    )
    # Case A: dup inside 1-hot group (cols 1 == 2, and 1 + 3 == 1 in every row)
    mat_a = csr_matrix(np.array([[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]], dtype=np.float64))
    f_a = Features.from_csr(mat_a, ref, row_ids=np.arange(3, dtype=np.int64))
    assert f_a.to_csr().has_canonical_format is True
    rust_a = set(
        fit_remove_redundant(f_a, one_hot=True, duplicates=True).state()["removed_covariate_ids"]
    )
    with patch("prognos._backends.steps.native_module", return_value=None):
        py_a = set(
            fit_remove_redundant(f_a, one_hot=True, duplicates=True).state()[
                "removed_covariate_ids"
            ]
        )
    assert rust_a == py_a == {2, 3}

    # Case B: dup across groups (col 10 duplicates col 3; col 10 wins by rank or loses cleanly)
    ref_b = _make_ref(
        [
            {"covariate_id": 1, "name": "other_b", "analysis": "Other", "is_binary": True},
            {"covariate_id": 10, "name": "grp_a", "analysis": "Grp", "is_binary": True},
            {"covariate_id": 11, "name": "grp_b", "analysis": "Grp", "is_binary": True},
        ]
    )
    mat_b = csr_matrix(np.array([[0, 1, 0], [1, 0, 1], [1, 0, 1]], dtype=np.float64))
    f_b = Features.from_csr(mat_b, ref_b, row_ids=np.arange(3, dtype=np.int64))
    rust_b = set(
        fit_remove_redundant(f_b, one_hot=True, duplicates=True).state()["removed_covariate_ids"]
    )
    with patch("prognos._backends.steps.native_module", return_value=None):
        py_b = set(
            fit_remove_redundant(f_b, one_hot=True, duplicates=True).state()[
                "removed_covariate_ids"
            ]
        )
    assert rust_b == py_b == {11}

    # 2. NaN sign/payload canonicalization parity in _find_duplicate_columns_python
    pos_nan = np.frombuffer(b"\x00\x00\x00\x00\x00\x00\xf8\x7f", dtype="<f8")[0]
    neg_nan = np.frombuffer(b"\x00\x00\x00\x00\x00\x00\xf8\xff", dtype="<f8")[0]
    nan_mat = csr_matrix(np.array([[pos_nan, neg_nan], [1.0, 1.0]], dtype=np.float64))
    ranks = np.array([0, 1], dtype=np.int64)
    py_nan = _find_duplicate_columns_python(nan_mat, ranks, None)
    assert py_nan.tolist() == [False, True]

    # 3. Ranking: Demographics > windowed clinical, raw Concepts > PresenceIndicators,
    #    MeasurementValues tie-break last < mean < min < max
    mv_last = analysis_identity(
        pg.covariates.MeasurementValues(window=Window(-30, -1), aggregate="last")
    )
    mv_min = analysis_identity(
        pg.covariates.MeasurementValues(window=Window(-30, -1), aggregate="min")
    )
    cond_30 = analysis_identity(Concepts(domain="condition", window=Window(-30, -1), value="count"))
    ref_r = _make_ref(
        [
            {
                "covariate_id": 500,
                "name": "sex: female",
                "analysis": "Demographics",
                "concept_id": 8532,
            },
            {
                "covariate_id": 100,
                "name": "cond -30d",
                "analysis": cond_30,
                "concept_id": 42,
                "window_start": -30,
                "window_end": -1,
            },
            {
                "covariate_id": 10,
                "name": "present: cond -30d",
                "analysis": "PresenceIndicators",
                "concept_id": 42,
                "window_start": -30,
                "window_end": -1,
            },
            {
                "covariate_id": 20,
                "name": "lab min",
                "analysis": mv_min,
                "concept_id": 99,
                "window_start": -30,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": False,
            },
            {
                "covariate_id": 999,
                "name": "lab last",
                "analysis": mv_last,
                "concept_id": 99,
                "window_start": -30,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": False,
            },
        ]
    )
    mat_r = csr_matrix(
        np.array(
            [
                [1.0, 1.0, 1.0, 5.0, 5.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 7.0, 7.0],
            ],
            dtype=np.float64,
        )
    )
    f_r = Features.from_csr(mat_r, ref_r, row_ids=np.arange(3, dtype=np.int64))
    rem_r = set(
        fit_remove_redundant(f_r, one_hot=False, duplicates=True).state()["removed_covariate_ids"]
    )
    # Demographics (500) beats cond_30 (100) and PresenceIndicators (10);
    # lab last (999) beats lab min (20).
    assert 500 not in rem_r and {100, 10}.issubset(rem_r)
    assert 999 not in rem_r and 20 in rem_r


def test_presence_indicators_deduplicates_measurement_aggregates() -> None:
    aggs = ("count", "last", "min", "max", "mean", "std")
    rows = []
    for idx, agg in enumerate(aggs):
        mv = pg.covariates.MeasurementValues(window=Window(-30, -1), aggregate=agg)
        rows.append(
            {
                "covariate_id": 100 + idx,
                "name": f"HbA1c ({agg})",
                "analysis": analysis_identity(mv),
                "concept_id": 3004410,
                "unit_concept_id": 8554,
                "window_start": -30,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": agg == "count",
            }
        )
    ref = _make_ref(rows)
    dense = np.array(
        [
            [2.0, 7.1, 6.8, 7.4, 7.1, 0.3],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 6.2, 6.2, 6.2, 6.2, 0.0],
        ],
        dtype=np.float64,
    )
    # Row 1 absent in CSR (only rows 0 and 2 have measurements)
    mat = csr_matrix(dense)
    feats = Features.from_csr(mat, ref, row_ids=np.arange(3, dtype=np.int64))
    fitted = fit_presence_indicators(feats, columns="all")
    inds = fitted.state()["indicators"]
    assert len(inds) == 1
    assert inds[0]["source_covariate_id"] == 101  # 'last' preferred deterministically


@pytest.mark.cyclops
def test_prepared_split_study_diagnose_report_and_bridge_review_fixes(tmp_path: Path) -> None:
    pytest.importorskip("cyclops")
    from prognos.bridge import plp as plp_bridge

    with pg.eunomia() as db:
        prob = pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
            incomplete_follow_up="keep",
        )
        pdata = pg.extract(prob, db, covariates=pg.Covariates.default())

    part = pg.split(pdata, pg.Split(test_fraction=0.25, folds=2), seed=5)

    # 1. prepare() validation: class instead of instance -> SpecError (not AttributeError)
    with pytest.raises(SpecError, match="Estimator"):
        pg.prepare(pdata, part, for_estimator=pg.LogisticRegression)  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="outcome_type"):
        pg.prepare(pdata, part, preprocessing=linear(), outcome_type="invalid")  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="outcome_type"):
        pg.prepare(pdata, part, for_estimator=pg.CoxRegression(), outcome_type="binary")

    # 2. Cross-outcome_type and missing-ScreenedInteractions PreparedSplit guards
    with pg.prepare(
        pdata, part, for_estimator=pg.LogisticRegression(interactions=True), seed=5, threads=1
    ) as prep_lr:
        assert prep_lr.outcome_type == "binary"
        with pytest.raises(SpecError, match="outcome_type"):
            pg.fit(pg.CoxRegression(interactions=True, variance=0.1), prep_lr, seed=5)
    with pg.prepare(
        pdata, part, for_estimator=pg.CoxRegression(interactions=False), seed=5, threads=1
    ) as prep_no_inter:
        with pytest.raises(SpecError, match="interactions=True"):
            pg.fit(pg.CoxRegression(interactions=True, variance=0.1), prep_no_inter, seed=5)

    # 3. Study mixing binary + survival with interactions=True splits them cleanly
    study = pg.Study(
        name="mixed_inter_study",
        analyses=[
            pg.Analysis(
                name="lr_inter",
                problem=prob,
                covariates=pg.Covariates.default(),
                estimator=pg.LogisticRegression(interactions=True, variance=0.1),
                split=pg.Split(test_fraction=0.25, folds=2),
            ),
            pg.Analysis(
                name="cox_inter",
                problem=prob,
                covariates=pg.Covariates.default(),
                estimator=pg.CoxRegression(interactions=True, variance=0.1),
                horizons=[180, 365],
                split=pg.Split(test_fraction=0.25, folds=2),
            ),
        ],
    )
    with pg.eunomia() as db:
        study_res = pg.run(study, db, threads=1)
    assert study_res.failures.num_rows == 0
    assert len(study_res.developments) == 2

    # Also verify diagnose(..., outcome_type="survival") forwards survival outcome_type
    diag_surv = pg.diagnose(pdata, part, preprocessing=linear_max(), outcome_type="survival")
    assert diag_surv.checks is not None

    # 4. TRIPOD report includes upstream transform details for ScreenedInteractions operands
    cox_dev = next(
        d for d in study_res.developments if isinstance(d.model.estimator, pg.CoxRegression)
    )
    html_fp = tmp_path / "cox_tripod.html"
    cox_dev.report(html_fp)
    html = html_fp.read_text(encoding="utf-8")
    assert "product of" in html

    # 5. Uncensored survival cohort succeeds in ScreenedInteractions (n_rows - n_pos < 5)
    rng = np.random.default_rng(11)
    n = 120
    x0 = (rng.random(n) < 0.5).astype(np.float64)
    x1 = (rng.random(n) < 0.5).astype(np.float64)
    days = (
        np.ceil(rng.exponential(scale=100.0 * np.exp(-0.8 * x0 - 0.8 * x1 - 1.5 * x0 * x1)))
        .astype(np.int64)
        .clip(1, 365)
    )
    ref_u = _make_ref(
        [
            {"covariate_id": 1, "name": "a", "is_binary": True},
            {"covariate_id": 2, "name": "b", "is_binary": True},
        ]
    )
    td_uncens = TrainingData(
        features=Features.from_csr(
            csr_matrix(np.column_stack([x0, x1])), ref_u, row_ids=np.arange(n, dtype=np.int64)
        ),
        outcome=np.ones(n, dtype=np.bool_),  # 0 censored rows!
        days_at_risk=days,
        validation=None,
        seed=1,
        threads=1,
        outcome_type="survival",
    )
    fit_u = ScreenedInteractions(
        demographic_predictors=0, candidate_predictors=2, max_pairs=2, min_z=1.0, min_joint_count=10
    ).fit(td_uncens)
    assert isinstance(fit_u, FittedScreenedInteractions)

    # 6. R PLP bridge records dropped note for
    #    RemoveRedundantCovariates(one_hot=False, duplicates=True)
    with pg.eunomia() as db:
        plp_data = pg.extract(prob, db, covariates=pg.Covariates.plp())
    m_dup = pg.fit(
        pg.LogisticRegression(variance=0.1),
        plp_data,
        pg.split(plp_data, pg.Split(test_fraction=0.25, folds=2), seed=3),
        preprocessing=[
            RemoveRareCovariates(),
            RemoveRedundantCovariates(one_hot=False, duplicates=True),
            Normalize(method="max"),
        ],
        seed=3,
        threads=1,
    )
    export_report = plp_bridge.export_model(m_dup, tmp_path / "plp_dup_export")
    assert any("RemoveRedundantCovariates" in note for note in export_report.dropped)
