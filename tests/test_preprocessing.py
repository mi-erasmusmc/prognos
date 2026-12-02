from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.sparse import csr_matrix
from scipy.sparse import random as sparse_random

from prognos._errors import DataError, SpecError
from prognos.extend import Features, TrainingData
from prognos.preprocessing import (
    Impute,
    Normalize,
    PreprocessingStep,
    RemoveRareCovariates,
    RemoveRedundantCovariates,
)

if TYPE_CHECKING:
    from pathlib import Path


def _features(seed: int, n_rows: int = 40, n_cols: int = 12) -> Features:
    rng = np.random.default_rng(seed)
    matrix = sparse_random(n_rows, n_cols, density=0.2, format="csr", random_state=rng)
    matrix.data = np.round(matrix.data * 10 - 3, 1)
    reference = pa.table({"covariate_id": pa.array(np.arange(n_cols) * 1000 + 1, pa.int64())})
    return Features.from_csr(matrix, reference, row_ids=np.arange(n_rows, dtype=np.int64) + 500)


def _rows(features: Features, rows: np.ndarray) -> Features:
    return Features.from_csr(
        features.to_csr()[rows], features.reference, row_ids=features.row_ids[rows]
    )


def _training(features: Features) -> TrainingData:
    n = features.n_rows
    return TrainingData(
        features=features,
        outcome=np.zeros(n, dtype=np.bool_),
        days_at_risk=np.ones(n, dtype=np.int64),
        validation=None,
        seed=0,
        threads=1,
    )


STEPS: list[PreprocessingStep] = [
    RemoveRareCovariates(min_fraction=0.1),
    Normalize(),
    RemoveRedundantCovariates(),
]


@pytest.mark.parametrize("step", STEPS, ids=lambda s: type(s).__name__)
@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 2**31))
def test_step_is_fitted_on_training_rows_only(step: PreprocessingStep, seed: int) -> None:
    features = _features(seed)
    train = np.arange(0, 40, 2)
    state = step.fit(_training(_rows(features, train))).state()
    # Change every non-training row: the fitted state must not change.
    changed = features.to_csr().toarray()
    changed[1::2] = changed[1::2] * 7.0 + 1.0
    other = Features.from_csr(csr_matrix(changed), features.reference, row_ids=features.row_ids)
    assert step.fit(_training(_rows(other, train))).state() == state


@pytest.mark.parametrize("step", STEPS, ids=lambda s: type(s).__name__)
@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 2**31))
def test_step_keeps_zeros_and_round_trips_its_state_through_json(
    step: PreprocessingStep, seed: int
) -> None:
    features = _features(seed)
    fitted = step.fit(_training(_rows(features, np.arange(20))))
    out = fitted.transform(features)
    assert out.n_rows == features.n_rows
    np.testing.assert_array_equal(out.row_ids, features.row_ids)
    before = features.to_csr().toarray()
    kept = np.isin(
        features.reference["covariate_id"].to_numpy(), out.reference["covariate_id"].to_numpy()
    )
    after = out.to_csr().toarray()
    np.testing.assert_array_equal(after == 0, before[:, kept] == 0)
    state = json.loads(json.dumps(fitted.state()))
    again = step.load_fitted(state).transform(features).to_csr()
    np.testing.assert_array_equal(again.toarray(), after)


def test_remove_rare_keeps_covariates_with_at_least_the_share() -> None:
    matrix = np.zeros((10, 3))
    matrix[:1, 0] = 1  # 10%
    matrix[:2, 1] = 1  # 20%
    matrix[:, 2] = 1
    reference = pa.table({"covariate_id": [1, 2, 3]})

    features = Features.from_csr(csr_matrix(matrix), reference)
    fitted = RemoveRareCovariates(min_fraction=0.2).fit(_training(features))
    assert fitted.state() == {"removed_covariate_ids": [1]}
    assert fitted.transform(features).reference["covariate_id"].to_pylist() == [2, 3]


def test_normalize_max_divides_by_the_largest_absolute_training_value() -> None:

    matrix = csr_matrix(np.array([[2.0, 0.0, -4.0], [1.0, 0.0, 2.0]]))
    features = Features.from_csr(matrix, pa.table({"covariate_id": [1, 2, 3]}))
    fitted = Normalize().fit(_training(features))
    assert fitted.state() == {"covariate_ids": [1, 3], "factors": [2.0, 4.0]}
    np.testing.assert_array_equal(
        fitted.transform(features).to_csr().toarray(), [[1.0, 0.0, -1.0], [0.5, 0.0, 0.5]]
    )


def test_remove_redundant_drops_constants_and_the_most_frequent_exclusive_level() -> None:

    # Columns: constant 1, female, male, age 0-4, age 5-9, a numeric value, an unused one.
    matrix = csr_matrix(
        np.array(
            [
                [1, 1, 0, 1, 0, 3.0, 0],
                [1, 1, 0, 0, 1, 2.0, 0],
                [1, 0, 1, 0, 1, 0.0, 0],
                [1, 1, 0, 1, 0, 5.0, 0],
            ]
        )
    )
    reference = pa.table(
        {
            "covariate_id": [10, 20, 21, 30, 31, 40, 50],
            "analysis": ["c", "sex", "sex", "age", "age", "lab", "c"],
            "is_binary": [True, True, True, True, True, False, True],
        }
    )
    features = Features.from_csr(matrix, reference)
    fitted = RemoveRedundantCovariates().fit(_training(features))
    # The two age groups tie at two rows each: the smaller id goes.
    assert fitted.state() == {"removed_covariate_ids": [10, 20, 30, 50]}


def test_steps_reject_invalid_arguments_and_states() -> None:
    for bad in (-0.1, 1.5, True):
        with pytest.raises(SpecError):
            RemoveRareCovariates(min_fraction=bad)
    with pytest.raises(SpecError):
        Normalize(method="minmax")  # type: ignore[arg-type]
    with pytest.raises(SpecError):
        Impute(method="mode")  # type: ignore[arg-type]
    with pytest.raises(SpecError):
        Impute(add_indicator=1)  # type: ignore[arg-type]
    with pytest.raises(DataError):
        RemoveRareCovariates().load_fitted({"removed_covariate_ids": "1,2"})
    with pytest.raises(DataError):
        Normalize().load_fitted({"covariate_ids": [1], "factors": [0.0]})


def test_robust_normalisation_missing_is_unknown_preserves_absent_entries() -> None:
    # For missing_means_zero=False covariates (e.g. measurements), quantiles are computed
    # over stored values only, absent entries stay absent, and stored values equal to the
    # median stay explicitly stored as 0. Binary covariates are left alone.
    matrix = np.array(
        [
            [1.0, 1.0, 0.0],
            [2.0, 0.0, 5.0],
            [3.0, 1.0, 5.0],
            [4.0, 0.0, 5.0],
            [100.0, 1.0, 0.0],
        ]
    )
    reference = pa.table(
        {
            "covariate_id": [1, 2, 3],
            "is_binary": [False, True, False],
            "missing_means_zero": [False, True, False],
        }
    )
    features = Features.from_csr(csr_matrix(matrix), reference)
    fitted = Normalize(method="robust").fit(_training(features))
    # Column 1: median 3, quartiles 2 and 4. Column 3: every stored value is 5, so the
    # interquartile range is 0 and counts as 1.
    assert fitted.state() == {
        "covariate_ids": [1, 3],
        "medians": [3.0, 5.0],
        "iqrs": [2.0, 1.0],
        "missing_means_zero": [False, False],
    }
    out = fitted.transform(features).to_csr()
    z = (matrix[:, 0] - 3.0) / 2.0
    np.testing.assert_allclose(out[:, 0].toarray().ravel(), z / np.sqrt(1 + (z / 3) ** 2))
    assert out[4, 0] == pytest.approx(2.9943, abs=1e-4)  # the outlier is squashed below 3
    np.testing.assert_array_equal(out[:, 1].toarray().ravel(), matrix[:, 1])  # binary: untouched
    # A value equal to the median becomes a stored 0, and absent entries stay absent.
    assert out[2, 0] == 0.0 and out.nnz == features.to_csr().nnz
    assert out[:, 2].nnz == 3
    state = json.loads(json.dumps(fitted.state()))
    again = Normalize(method="robust").load_fitted(state).transform(features).to_csr()
    np.testing.assert_array_equal(again.toarray(), out.toarray())
    # Legacy saved state without missing_means_zero loads with missing_means_zero=False.
    legacy = {"covariate_ids": [1, 3], "medians": [3.0, 5.0], "iqrs": [2.0, 1.0]}
    legacy_out = Normalize(method="robust").load_fitted(legacy).transform(features).to_csr()
    np.testing.assert_array_equal(legacy_out.toarray(), out.toarray())
    with pytest.raises(DataError):
        Normalize(method="robust").load_fitted({"covariate_ids": [1], "medians": [0], "iqrs": [0]})
    with pytest.raises(DataError):
        Normalize(method="robust").load_fitted(
            {"covariate_ids": [1], "medians": [0], "iqrs": [1], "missing_means_zero": [1]}
        )


def test_robust_normalisation_includes_implicit_zeros_when_missing_means_zero() -> None:
    # For missing_means_zero=True non-binary covariates (counts, scores, age), implicit
    # zeros are part of the distribution: quantiles include them, sparse columns with
    # median == 0 stay sparse without densifying, and dense columns with median != 0
    # transform absent zeros so ordering (0 < 1 < median) is strictly preserved.
    dense = np.array(
        [
            # col 0: sparse count (80% zeros -> median=0, iqr=0->1, stays sparse)
            # col 1: semi-sparse count (50% zeros -> median=0.5? wait 60% zeros -> median=0, iqr=1)
            # col 2: dense count (<50% zeros -> median=2, iqr=3, zeros become squash(-2/3))
            # col 3: negative-skewed with implicit zeros (median=-5, zeros become positive)
            # col 4: measurement with missing_means_zero=False (absent stays absent)
            # col 5: binary indicator (untouched)
            [0.0, 0.0, 0.0, -20.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, -10.0, 10.0, 0.0],
            [0.0, 0.0, 1.0, -5.0, 20.0, 1.0],
            [0.0, 0.0, 2.0, -5.0, 30.0, 0.0],
            [0.0, 0.0, 2.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 3.0, 0.0, 40.0, 0.0],
            [0.0, 1.0, 4.0, 0.0, 50.0, 1.0],
            [0.0, 2.0, 5.0, 0.0, 0.0, 0.0],
            [2.0, 3.0, 10.0, 5.0, 60.0, 1.0],
            [10.0, 8.0, 100.0, -8.0, 0.0, 0.0],
        ]
    )
    # Build CSR with an explicit stored 0.0 in col 4 row 0 (a recorded 0.0 measurement),
    # while col 4 rows 4, 7, 9 are truly absent (missing).
    from scipy.sparse import coo_matrix

    rows_l, cols_l, data_l = [], [], []
    for r in range(dense.shape[0]):
        for c in range(dense.shape[1]):
            if dense[r, c] != 0.0 or (r == 0 and c == 4):
                rows_l.append(r)
                cols_l.append(c)
                data_l.append(dense[r, c])
    sparse = coo_matrix((data_l, (rows_l, cols_l)), shape=dense.shape).tocsr()
    reference = pa.table(
        {
            "covariate_id": [10, 20, 30, 40, 50, 60],
            "is_binary": [False, False, False, False, False, True],
            "missing_means_zero": [True, True, True, True, False, True],
        }
    )
    features = Features.from_csr(sparse, reference)
    fitted = Normalize(method="robust").fit(_training(features))
    out = fitted.transform(features).to_csr()
    arr = out.toarray()

    def squash(x: np.ndarray, med: float, iqr: float) -> np.ndarray:
        z = (x - med) / iqr
        return z / np.sqrt(1.0 + (z / 3.0) ** 2)

    # Every missing_means_zero=True non-binary column matches dense np.percentile bit-for-bit.
    for col in (0, 1, 2, 3):
        q25, q50, q75 = np.percentile(dense[:, col], [25.0, 50.0, 75.0])
        iqr = float(q75 - q25) or 1.0
        np.testing.assert_allclose(arr[:, col], squash(dense[:, col], float(q50), iqr))

    # Sparse columns with median == 0 do NOT densify.
    assert out[:, 0].nnz == 2
    assert out[:, 1].nnz == 4
    # Dense column 2 (median = 2.5) preserves strict monotonicity 0 < 1 < 2 < 2.5 < 3 < 10 < 100.
    assert arr[0, 2] < arr[2, 2] < arr[3, 2] < 0.0 < arr[5, 2] < arr[8, 2] < arr[9, 2]
    # Negative-median column 3 maps absent zeros strictly above negative values and below 5.
    assert arr[3, 3] < arr[4, 3] < arr[8, 3]
    # Binary column 5 untouched.
    np.testing.assert_array_equal(arr[:, 5], dense[:, 5])
    # Measurement column 4: quantiles over the 7 stored entries [0, 10, 20, 30, 40, 50, 60]
    # (median 30, IQR 30), absent rows (4, 7, 9) stay absent (0), stored 0 at row 0 is scaled!
    stored_m = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    m_q25, m_q50, m_q75 = np.percentile(stored_m, [25.0, 50.0, 75.0])
    expected_m = np.zeros(10)
    for r, val in zip([0, 1, 2, 3, 5, 6, 8], stored_m, strict=True):
        expected_m[r] = float(squash(np.array([val]), float(m_q50), float(m_q75 - m_q25))[0])
    np.testing.assert_allclose(arr[:, 4], expected_m)
    assert (
        out[:, 4].nnz == 7
    )  # stored 0 at row 0 and median->0 at row 3 stay stored; missing stay absent

    # Replay after JSON round-trip on new rows where col 2 is all absent zeros (e.g. score=0).
    reloaded = Normalize(method="robust").load_fitted(json.loads(json.dumps(fitted.state())))
    new_feat = Features.from_csr(csr_matrix((3, 6), dtype=np.float64), reference)
    new_arr = reloaded.transform(new_feat).to_csr().toarray()
    # Cols 0, 1 (median 0) -> 0; cols 2, 3 (median != 0) -> squash(-median / iqr);
    # col 4 (unknown) -> 0.
    np.testing.assert_array_equal(new_arr[:, 0], 0.0)
    np.testing.assert_array_equal(new_arr[:, 1], 0.0)
    np.testing.assert_allclose(new_arr[:, 2], arr[0, 2])
    np.testing.assert_allclose(new_arr[:, 3], arr[4, 3])
    np.testing.assert_array_equal(new_arr[:, 4], 0.0)
    np.testing.assert_array_equal(new_arr[:, 5], 0.0)


def test_percentiles_with_zeros_matches_numpy_percentile() -> None:
    from prognos._backends.steps import _percentiles_with_zeros

    rng = np.random.default_rng(42)
    for n_rows in (1, 2, 3, 5, 17, 100):
        for frac_nonzero in (0.0, 0.1, 0.4, 0.6, 1.0):
            dense = np.zeros(n_rows, dtype=np.float64)
            k = round(n_rows * frac_nonzero)
            if k > 0:
                idx = rng.choice(n_rows, size=k, replace=False)
                dense[idx] = rng.normal(loc=0.5, scale=4.0, size=k)
            # Include an explicit stored zero occasionally.
            stored = dense[dense != 0.0]
            if stored.size < n_rows and rng.random() < 0.5:
                stored = np.concatenate([stored, np.array([0.0])])
            got = _percentiles_with_zeros(stored, n_rows)
            expected = tuple(float(q) for q in np.percentile(dense, [25.0, 50.0, 75.0]))
            np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


def test_robust_normalisation_without_is_binary_leaves_columns_of_ones() -> None:
    matrix = csr_matrix(np.array([[1.0, 2.0], [1.0, 4.0], [0.0, 9.0]]))
    features = Features.from_csr(matrix, pa.table({"covariate_id": [1, 2]}))
    fitted = Normalize(method="robust").fit(_training(features))
    assert fitted.state()["covariate_ids"] == [2]


def test_filter_columns_chunked_scaling_and_impute_fast_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import prognos._backends.steps as steps_mod
    from prognos._backends.steps import FittedScaling, _filter_csr_columns, fit_impute

    # Leading, middle, and trailing empty rows + multi-chunk column filtering parity.
    dense = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 0.0, 4.0, 5.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 1.0, 0.0, 7.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    mat = csr_matrix(dense)
    monkeypatch.setattr(steps_mod, "_CHUNK_NNZ", 2)
    keep = np.array([1, 3, 4], dtype=np.intp)
    filtered = _filter_csr_columns(mat, keep)
    np.testing.assert_array_equal(filtered.toarray(), mat[:, keep].toarray())
    assert filtered.has_sorted_indices
    assert _filter_csr_columns(mat, np.empty(0, dtype=np.intp)).shape == (5, 0)

    # FittedScaling identity and disjoint fast paths preserve object identity without copies.
    ref = pa.table(
        {
            "covariate_id": pa.array([10, 20, 30, 40, 50], pa.int64()),
            "is_binary": pa.array([True, True, True, True, True], pa.bool_()),
            "missing_means_zero": pa.array([True, True, True, True, True], pa.bool_()),
        }
    )
    feat = Features.from_csr(mat, ref)
    unit = FittedScaling([10, 20], [1.0, 1.0]).transform(feat)
    assert unit is feat
    disjoint = FittedScaling([30], [2.0]).transform(
        Features.from_csr(
            csr_matrix(np.array([[1.0, 0.0, 0.0, 0.0, 0.0]])),
            ref,
        )
    )
    assert disjoint.to_csr()[0, 0] == 1.0
    partial = FittedScaling([20, 50], [2.0, 5.0]).transform(feat)
    np.testing.assert_allclose(
        partial.to_csr().toarray(),
        np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 0.0, 4.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.5, 1.0, 0.0, 1.4],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ),
    )

    # All-known missing_means_zero=True -> fit_impute fast path returns empty without CSC transpose.
    imp = fit_impute(feat, "median", True)
    assert imp.state() == {"method": "median", "covariate_ids": [], "values": [], "indicators": []}


@pytest.mark.cyclops
def test_robust_normalisation_with_impute_and_model_save_load(tmp_path: Path) -> None:
    import prognos as pg

    # Mix of dense count (missing_means_zero=True, <50% zeros), sparse count (>=50% zeros),
    # and lab measurement (missing_means_zero=False) through Impute + Normalize("robust")
    # and full Model.save / Model.load / predict round-trip.
    rng = np.random.default_rng(7)
    n = 120
    score = np.where(rng.random(n) < 0.3, 0.0, rng.integers(1, 8, size=n).astype(float))
    sparse_cnt = np.where(rng.random(n) < 0.7, 0.0, rng.integers(1, 5, size=n).astype(float))
    lab = np.where(rng.random(n) < 0.25, 0.0, rng.normal(6.5, 1.2, size=n))
    X = csr_matrix(np.column_stack([score, sparse_cnt, lab]))
    y = (0.4 * score + 0.3 * sparse_cnt + 0.2 * lab + rng.normal(0, 1.5, size=n) > 2.0).astype(int)
    data = pg.PredictionData.from_csr(
        X,
        outcome=y,
        covariate_ids=[101, 102, 103],
        covariate_names=["score", "sparse_cnt", "lab"],
        is_binary=[False, False, False],
        missing_means_zero=[True, True, False],
    )
    result = pg.develop(
        data.problem,
        data,
        estimator=pg.LogisticRegression(),
        preprocessing=[Impute("median", add_indicator=True), Normalize(method="robust")],
        split=pg.Split(test_fraction=0.25, folds=3),
        seed=1,
        ci="none",
    )
    model_path = tmp_path / "robust_model.json"
    result.model.save(model_path)
    loaded = pg.Model.load(model_path)

    # New cohort where row 0 has score=0 (implicit zero), row 1 has score=5, both missing lab.
    X_new = csr_matrix(np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 3.0, 8.0]]))
    new_data = pg.PredictionData.from_csr(
        X_new,
        outcome=[0, 0, 0],
        covariate_ids=[101, 102, 103],
        covariate_names=["score", "sparse_cnt", "lab"],
        is_binary=[False, False, False],
        missing_means_zero=[True, True, False],
    )
    pred_mem = pg.predict(result.model, new_data)
    pred_disk = pg.predict(loaded, new_data)
    np.testing.assert_allclose(pred_disk.risk, pred_mem.risk, rtol=1e-12, atol=1e-12)
    # Row 0 (score=0) and row 1 (score=5) must get distinct transformed features after reload.
    imp_step, norm_step = loaded._fitted_steps
    new_features = Features.from_csr(X_new, new_data.covariate_data.reference)
    tx = norm_step.transform(imp_step.transform(new_features)).to_csr().toarray()
    assert tx[0, 0] < tx[1, 0]  # score=0 < score=5 strictly preserved after reload!
    assert tx[0, 1] == 0.0 and tx[2, 1] > 0.0  # sparse_cnt=0 stays 0; sparse_cnt=3 > 0
    assert tx[0, 2] == pytest.approx(0.0, abs=1e-12)  # imputed median lab -> centered 0
    assert tx[0, 3] == 1.0 and tx[2, 3] == 0.0  # missingness indicator untouched (binary)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_vs_python_parity_for_redundant_robust_and_impute(
    monkeypatch: pytest.MonkeyPatch, dtype: type[np.floating]
) -> None:
    import prognos._backends.steps as steps_mod
    from prognos._db.covariates import reference_schema

    rng = np.random.default_rng(123)
    n_rows, n_cols = 80, 12
    # Cols:
    # 0: constant 1 (all rows)
    # 1, 2: mutually exclusive binary analysis "sex" (every row has exactly one)
    # 3, 4: mutually exclusive binary analysis "age_grp" (tie -> smaller id dropped)
    # 5: sparse binary (not mutually exclusive)
    # 6: continuous missing_means_zero=True with median != 0 (triggers zero-fill)
    # 7: continuous missing_means_zero=True with median == 0 (stays sparse)
    # 8, 9: measurements missing_means_zero=False with explicit stored 0.0 and absent rows
    # 10: measurement recorded as 0.0 in every row (constant -> dropped by remove_redundant)
    # 11: column containing a NaN in every row (NOT constant!)
    rows_l: list[int] = []
    cols_l: list[int] = []
    vals_l: list[float] = []
    for r in range(n_rows):
        rows_l.append(r)
        cols_l.append(0)
        vals_l.append(1.0)
        rows_l.append(r)
        cols_l.append(1 if r < 50 else 2)
        vals_l.append(1.0)
        rows_l.append(r)
        cols_l.append(3 if r < 40 else 4)
        vals_l.append(1.0)
        if r % 3 == 0:
            rows_l.append(r)
            cols_l.append(5)
            vals_l.append(1.0)
        if r % 5 != 0:
            rows_l.append(r)
            cols_l.append(6)
            vals_l.append(float(20 + (r % 17)))
        if r % 4 == 0:
            rows_l.append(r)
            cols_l.append(7)
            vals_l.append(float(1 + (r % 5)))
        if r % 3 != 0:
            rows_l.append(r)
            cols_l.append(8)
            vals_l.append(0.0 if r % 6 == 1 else float(rng.normal(10.0, 2.0)))
        if r % 2 == 0:
            rows_l.append(r)
            cols_l.append(9)
            vals_l.append(float(rng.normal(50.0, 5.0)))
        rows_l.append(r)
        cols_l.append(10)
        vals_l.append(0.0)
        rows_l.append(r)
        cols_l.append(11)
        vals_l.append(np.nan if r == 7 else 2.0)

    from scipy.sparse import coo_matrix

    mat = coo_matrix(
        (np.array(vals_l, dtype=dtype), (rows_l, cols_l)), shape=(n_rows, n_cols)
    ).tocsr()
    analyses = [
        "const",
        "sex",
        "sex",
        "age_grp",
        "age_grp",
        "cond",
        "score",
        "count",
        "lab",
        "lab",
        "lab",
        "lab",
    ]
    is_bin = [True, True, True, True, True, True, False, False, False, False, False, False]
    mmz = [True, True, True, True, True, True, True, True, False, False, False, False]
    ref_rows = [
        {
            "covariate_id": 100 + j,
            "name": f"f{j}",
            "analysis": analyses[j],
            "concept_id": j,
            "unit_concept_id": None,
            "value_concept_id": None,
            "window_start": -365,
            "window_end": -1,
            "is_binary": is_bin[j],
            "missing_means_zero": mmz[j],
        }
        for j in range(n_cols)
    ]
    feats = Features.from_csr(
        mat, pa.Table.from_pylist(ref_rows, reference_schema()), row_ids=np.arange(n_rows)
    )
    orig_native = steps_mod.native_module

    # 1. fit_remove_redundant parity (NaN col 11, stored-zero col 10, sex & age_grp)
    red_native = steps_mod.fit_remove_redundant(feats)
    monkeypatch.setattr(steps_mod, "native_module", lambda: None)
    red_py = steps_mod.fit_remove_redundant(feats)
    monkeypatch.setattr(steps_mod, "native_module", orig_native)
    assert red_native.state() == red_py.state()
    assert 111 not in red_native.state()["removed_covariate_ids"]  # NaN col is NOT constant
    assert {100, 101, 103, 110} <= set(red_native.state()["removed_covariate_ids"])

    # Drop NaN col for robust/impute parity checks
    clean_feats = (
        RemoveRedundantCovariates().load_fitted({"removed_covariate_ids": [111]}).transform(feats)
    )

    # 2. FittedRobustScaling.transform parity (both with zero-fill and data-only)
    rob_fill = steps_mod.fit_normalize_robust(clean_feats)
    rob_nofill = steps_mod.FittedRobustScaling(
        [106, 107, 108, 109],
        [0.0, 0.0, 10.0, 50.0],
        [5.0, 2.0, 3.0, 4.0],
        [True, True, False, False],
    )
    for step in (rob_fill, rob_nofill):
        out_rs = step.transform(clean_feats)
        monkeypatch.setattr(steps_mod, "native_module", lambda: None)
        out_py = step.transform(clean_feats)
        monkeypatch.setattr(steps_mod, "native_module", orig_native)
        m_rs, m_py = out_rs.to_csr(), out_py.to_csr()
        np.testing.assert_array_equal(m_rs.indptr, m_py.indptr)
        np.testing.assert_array_equal(m_rs.indices, m_py.indices)
        np.testing.assert_allclose(m_rs.data, m_py.data, rtol=1e-13, atol=1e-13)

    # 3. FittedImputation.transform parity (including reversed indicator order and stored zeros)
    imp = steps_mod.fit_impute(clean_feats, "median", True)
    imp_rev = steps_mod.FittedImputation(
        "median",
        imp._ids.tolist(),
        imp._values.tolist(),
        list(reversed(imp._indicators)),
    )
    for step in (imp, imp_rev):
        out_rs = step.transform(clean_feats)
        monkeypatch.setattr(steps_mod, "native_module", lambda: None)
        out_py = step.transform(clean_feats)
        monkeypatch.setattr(steps_mod, "native_module", orig_native)
        m_rs, m_py = out_rs.to_csr(), out_py.to_csr()
        np.testing.assert_array_equal(m_rs.indptr, m_py.indptr)
        np.testing.assert_array_equal(m_rs.indices, m_py.indices)
        np.testing.assert_allclose(m_rs.data, m_py.data, rtol=1e-13, atol=1e-13)
        assert out_rs.reference.equals(out_py.reference)
