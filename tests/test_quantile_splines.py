"""Tests for PresenceIndicators and QuantileSplines (Rust CSR kernels & Python fallback)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from scipy.sparse import csr_matrix

import prognos as pg
from prognos._codec import from_json, spec_hash, to_json
from prognos._data import Attrition, AttritionStep, CovariateData, PredictionData, reference_schema
from prognos._db.population import SEX_CATEGORIES, population_schema
from prognos._engine.events import EventArrays
from prognos._errors import DataError, SpecError
from prognos._provenance import capture_provenance
from prognos.covariates import Covariates, Demographics, MeasurementValues
from prognos.extend import Features, TrainingData
from prognos.preprocessing import (
    LogTransform,
    Normalize,
    PresenceIndicators,
    QuantileSplines,
    RemoveRareCovariates,
)


def _assert_four_parts(error: SpecError) -> None:
    text = str(error)
    assert text.count(". ") >= 3
    assert " Got " in text
    assert text.endswith(".")


def _make_ref(rows: list[dict[str, Any]]) -> pa.Table:
    base = {
        "unit_concept_id": None,
        "value_concept_id": None,
        "window_start": -365,
        "window_end": -1,
    }
    return pa.Table.from_pylist([{**base, **row} for row in rows], schema=reference_schema())


def _training_data(features: Features) -> TrainingData:
    n = features.n_rows
    outcome = np.zeros(n, dtype=np.bool_)
    if n > 0:
        outcome[::3] = True
    return TrainingData(
        features=features,
        outcome=outcome,
        days_at_risk=np.full(n, 365, dtype=np.int64),
        validation=None,
        seed=0,
        threads=1,
    )


def _assert_csr_canonical_equal(a: csr_matrix, b: csr_matrix, *, atol: float = 1e-12) -> None:
    assert a.shape == b.shape
    assert a.data.dtype == b.data.dtype
    assert a.has_sorted_indices
    assert a.has_canonical_format
    for r in range(a.shape[0]):
        idx_a = a.indices[a.indptr[r] : a.indptr[r + 1]]
        idx_b = b.indices[b.indptr[r] : b.indptr[r + 1]]
        assert np.all(idx_a[:-1] < idx_a[1:]), f"row {r} indices not strictly sorted"
        np.testing.assert_array_equal(idx_a, idx_b)
        val_a = a.data[a.indptr[r] : a.indptr[r + 1]]
        val_b = b.data[b.indptr[r] : b.indptr[r + 1]]
        np.testing.assert_allclose(val_a, val_b, atol=atol, rtol=atol)


def test_spec_validation_and_codec_round_trip() -> None:
    for col in ("all", "counts", "measurements"):
        step = PresenceIndicators(columns=col)
        decoded = from_json(to_json(step, kind="step"), PresenceIndicators, kind="step")
        assert decoded == step
        assert spec_hash(decoded) == spec_hash(step)

    with pytest.raises(SpecError) as caught:
        PresenceIndicators(columns="bad")  # type: ignore[arg-type]
    _assert_four_parts(caught.value)

    qs = QuantileSplines(
        bins=6,
        columns="non_binary",
        keep_linear=False,
        min_observations=25,
        quantile_range=(0.05, 0.95),
    )
    decoded_qs = from_json(to_json(qs, kind="step"), QuantileSplines, kind="step")
    assert decoded_qs == qs
    assert spec_hash(decoded_qs) == spec_hash(qs)

    # Int bounds normalize to float tuple with identical spec_hash
    qs_int = QuantileSplines(quantile_range=(0, 1))  # type: ignore[arg-type]
    qs_flt = QuantileSplines(quantile_range=(0.0, 1.0))
    assert qs_int == qs_flt
    assert spec_hash(qs_int) == spec_hash(qs_flt)

    bad_qs_cases = [
        lambda: QuantileSplines(bins=1),
        lambda: QuantileSplines(bins=True),  # type: ignore[arg-type]
        lambda: QuantileSplines(columns="counts"),  # type: ignore[arg-type]
        lambda: QuantileSplines(keep_linear=1),  # type: ignore[arg-type]
        lambda: QuantileSplines(min_observations=1),
        lambda: QuantileSplines(min_observations=False),  # type: ignore[arg-type]
        lambda: QuantileSplines(quantile_range=(0.5, 0.5)),
        lambda: QuantileSplines(quantile_range=(0.9, 0.1)),
        lambda: QuantileSplines(quantile_range=(-0.1, 0.9)),
        lambda: QuantileSplines(quantile_range=(0.1, 1.1)),
        lambda: QuantileSplines(quantile_range=(float("nan"), 0.9)),
        lambda: QuantileSplines(quantile_range=(0.1,)),  # type: ignore[arg-type]
    ]
    for fn in bad_qs_cases:
        with pytest.raises(SpecError) as err:
            fn()
        _assert_four_parts(err.value)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("idx_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("mode", ["all", "counts", "measurements"])
def test_presence_indicators_rust_vs_python_parity(
    monkeypatch: pytest.MonkeyPatch,
    dtype: type[np.floating[Any]],
    idx_dtype: type[np.signedinteger[Any]],
    mode: str,
) -> None:
    ref = _make_ref(
        [
            {
                "covariate_id": 10,
                "name": "bin_cond",
                "analysis": "Concepts",
                "concept_id": 10,
                "is_binary": True,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 20,
                "name": "multi_cnt",
                "analysis": "Concepts",
                "concept_id": 20,
                "is_binary": False,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 30,
                "name": "one_only_cnt",
                "analysis": "Concepts",
                "concept_id": 30,
                "is_binary": False,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 40,
                "name": "age_years",
                "analysis": "Demographics",
                "concept_id": None,
                "is_binary": False,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 50,
                "name": "partial_lab",
                "analysis": "MeasurementValues",
                "concept_id": 50,
                "is_binary": False,
                "missing_means_zero": False,
            },
            {
                "covariate_id": 60,
                "name": "dense_lab",
                "analysis": "MeasurementValues",
                "concept_id": 60,
                "is_binary": False,
                "missing_means_zero": False,
            },
        ]
    )
    # 5 rows:
    # col 0 (bin): [1, 0, 1, 0, 0] -> skipped (binary)
    # col 1 (multi_cnt): [stored 0.0, 1.0, 4.0, NaN, absent] -> "present", emits rows 1, 2
    # col 2 (one_only_cnt): [0.693, absent, 0.693, absent, absent] -> skipped (single nonzero)
    # col 3 (age): [30, 40, 50, 60, absent] -> skipped (Demographics)
    # col 4 (partial_lab): [stored 0.0, 5.2, absent, -1.0, absent] -> "recorded", rows 0, 1, 3
    # col 5 (dense_lab): [1, 2, 3, 4, 5] -> skipped (stored == n_rows)
    row_entries = [
        [(0, 1.0), (1, 0.0), (2, 0.693), (3, 30.0), (4, 0.0), (5, 1.0)],
        [(1, 1.0), (3, 40.0), (4, 5.2), (5, 2.0)],
        [(0, 1.0), (1, 4.0), (2, 0.693), (3, 50.0), (5, 3.0)],
        [(1, float("nan")), (3, 60.0), (4, -1.0), (5, 4.0)],
        [(5, 5.0)],
    ]
    indptr_l = [0]
    indices_l: list[int] = []
    data_l: list[float] = []
    for row in row_entries:
        for c, v in row:
            indices_l.append(c)
            data_l.append(v)
        indptr_l.append(len(indices_l))
    indptr = np.array(indptr_l, dtype=idx_dtype)
    indices = np.array(indices_l, dtype=idx_dtype)
    data = np.array(data_l, dtype=dtype)
    mat = csr_matrix((data, indices, indptr), shape=(5, 6))
    mat.has_sorted_indices = True
    mat.has_canonical_format = True

    events = EventArrays(
        indptr=np.zeros(6, dtype=np.int64),
        indices=np.empty(0, dtype=np.int32),
        data=np.empty(0, dtype=np.float64),
        day_offsets=np.empty(0, dtype=np.int32),
        event_columns=np.array([True, True, True, False, True, True], dtype=np.bool_),
    )
    feats = Features._from_canonical_csr(
        mat, ref, row_ids=np.arange(5, dtype=np.int64), events=events
    )
    td = _training_data(feats)
    step = PresenceIndicators(columns=mode)  # type: ignore[arg-type]

    fitted_rust = step.fit(td)
    out_rust = fitted_rust.transform(feats)

    monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
    fitted_py = step.fit(td)
    out_py = fitted_py.transform(feats)
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)

    assert fitted_rust.state() == fitted_py.state()
    _assert_csr_canonical_equal(out_rust.to_csr(), out_py.to_csr())

    # Check expected indicators and values
    added_names = out_rust.reference.column("name").to_pylist()[6:]
    arr = out_rust.to_csr().toarray()
    if mode == "counts":
        assert added_names == ["present: multi_cnt"]
        np.testing.assert_array_equal(arr[:, 6], [0.0, 1.0, 1.0, 0.0, 0.0])
    elif mode == "measurements":
        assert added_names == ["recorded: partial_lab"]
        # Row 0 has explicit stored 0.0 -> MUST emit 1.0!
        np.testing.assert_array_equal(arr[:, 6], [1.0, 1.0, 0.0, 1.0, 0.0])
    else:
        assert added_names == ["present: multi_cnt", "recorded: partial_lab"]
        np.testing.assert_array_equal(arr[:, 6], [0.0, 1.0, 1.0, 0.0, 0.0])
        np.testing.assert_array_equal(arr[:, 7], [1.0, 1.0, 0.0, 1.0, 0.0])

    # EventArrays extended with static (False) columns
    assert out_rust._events is not None
    assert out_rust._events.event_columns.size == out_rust.shape[1]
    assert not bool(np.any(out_rust._events.event_columns[6:]))

    # Idempotent if applied twice
    assert fitted_rust.transform(out_rust).shape == out_rust.shape

    # Permuted columns at transform time (exercises !inds_monotone in Rust!)
    perm = np.array([5, 4, 3, 2, 1, 0], dtype=np.intp)
    mat_perm = mat[:, perm].tocsr()
    mat_perm.sort_indices()
    mat_perm.has_canonical_format = True
    feats_perm = Features._from_canonical_csr(
        mat_perm, ref.take(perm), row_ids=np.arange(5, dtype=np.int64), events=None
    )
    perm_rust = fitted_rust.transform(feats_perm)
    monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
    perm_py = fitted_py.transform(feats_perm)
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
    _assert_csr_canonical_equal(perm_rust.to_csr(), perm_py.to_csr())

    # State round-trip
    reloaded = step.load_fitted(fitted_rust.state())
    _assert_csr_canonical_equal(reloaded.transform(feats).to_csr(), out_rust.to_csr())


def test_presence_indicators_malformed_state_and_empty() -> None:
    step = PresenceIndicators()
    with pytest.raises(DataError):
        step.load_fitted(
            {"indicators": [{"covariate_id": 1, "source_covariate_id": 2, "kind": "x"}]}
        )
    with pytest.raises(DataError):
        step.load_fitted({"indicators": "bad"})

    ref = _make_ref(
        [
            {
                "covariate_id": 1,
                "name": "lab",
                "analysis": "MeasurementValues",
                "concept_id": 1,
                "is_binary": False,
                "missing_means_zero": False,
            }
        ]
    )
    empty = Features.from_csr(
        csr_matrix((0, 1), dtype=np.float64), ref, row_ids=np.empty(0, np.int64)
    )
    fitted = step.fit(_training_data(empty))
    assert fitted.state() == {"indicators": []}
    assert fitted.transform(empty).shape == (0, 1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("idx_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("keep_linear", [True, False])
@pytest.mark.parametrize("columns", ["continuous", "non_binary"])
def test_quantile_splines_rust_vs_python_and_math_invariants(
    monkeypatch: pytest.MonkeyPatch,
    dtype: type[np.floating[Any]],
    idx_dtype: type[np.signedinteger[Any]],
    keep_linear: bool,
    columns: str,
) -> None:
    rng = np.random.default_rng(42)
    n_rows = 120
    ref = _make_ref(
        [
            {
                "covariate_id": 1,
                "name": "bin_flag",
                "analysis": "Concepts",
                "concept_id": 1,
                "is_binary": True,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 2,
                "name": "age_years",
                "analysis": "Demographics",
                "concept_id": None,
                "is_binary": False,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 3,
                "name": "lab_hba1c",
                "analysis": "MeasurementValues",
                "concept_id": 3,
                "is_binary": False,
                "missing_means_zero": False,
            },
            {
                "covariate_id": 4,
                "name": "sparse_cnt",
                "analysis": "Concepts",
                "concept_id": 4,
                "is_binary": False,
                "missing_means_zero": True,
            },
            {
                "covariate_id": 5,
                "name": "rare_lab",
                "analysis": "MeasurementValues",
                "concept_id": 5,
                "is_binary": False,
                "missing_means_zero": False,
            },
            {
                "covariate_id": 6,
                "name": "const_lab",
                "analysis": "MeasurementValues",
                "concept_id": 6,
                "is_binary": False,
                "missing_means_zero": False,
            },
        ]
    )

    row_entries: list[list[tuple[int, float]]] = []
    ages = np.linspace(20.0, 85.0, n_rows)
    labs = rng.lognormal(mean=1.8, sigma=0.4, size=n_rows)
    for r in range(n_rows):
        row: list[tuple[int, float]] = []
        if r % 2 == 0:
            row.append((0, 1.0))
        row.append((1, float(ages[r])))
        # Observe lab in ~70% of rows; include explicit stored 0.0 and NaN
        if r == 0:
            row.append((2, 0.0))
        elif r == 1:
            row.append((2, float("nan")))
        elif r % 10 < 7:
            row.append((2, float(labs[r])))
        # Sparse count in 50% of rows with values 1..25
        if r % 2 == 0:
            row.append((3, float((r % 24) + 1)))
        # Rare lab: only 5 observations (< min_observations=20)
        if r < 5:
            row.append((4, float(r + 1)))
        # Constant lab: 100 observations all equal to 7.0 (< 3 unique edges)
        if r < 100:
            row.append((5, 7.0))
        row_entries.append(row)

    indptr_l = [0]
    indices_l: list[int] = []
    data_l: list[float] = []
    for row in row_entries:
        for c, v in row:
            indices_l.append(c)
            data_l.append(v)
        indptr_l.append(len(indices_l))

    mat = csr_matrix(
        (
            np.array(data_l, dtype=dtype),
            np.array(indices_l, dtype=idx_dtype),
            np.array(indptr_l, dtype=idx_dtype),
        ),
        shape=(n_rows, 6),
    )
    mat.has_sorted_indices = True
    mat.has_canonical_format = True
    events = EventArrays(
        indptr=np.zeros(n_rows + 1, dtype=np.int64),
        indices=np.empty(0, dtype=np.int32),
        data=np.empty(0, dtype=np.float64),
        day_offsets=np.empty(0, dtype=np.int32),
        event_columns=np.array([True, False, True, True, True, True], dtype=np.bool_),
    )
    feats = Features._from_canonical_csr(
        mat, ref, row_ids=np.arange(n_rows, dtype=np.int64), events=events
    )
    td = _training_data(feats)
    step = QuantileSplines(
        bins=6,
        columns=columns,  # type: ignore[arg-type]
        keep_linear=keep_linear,
        min_observations=20,
        quantile_range=(0.05, 0.95),
    )

    fitted_rust = step.fit(td)
    out_rust = fitted_rust.transform(feats)

    monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
    fitted_py = step.fit(td)
    out_py = fitted_py.transform(feats)
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)

    assert fitted_rust.state() == fitted_py.state()
    tol = 1e-6 if dtype is np.float32 else 1e-12
    _assert_csr_canonical_equal(out_rust.to_csr(), out_py.to_csr(), atol=tol)

    # Verify which covariates were expanded:
    # Always expanded: age_years (2), lab_hba1c (3)
    # Never expanded: bin_flag (1), rare_lab (5), const_lab (6)
    # sparse_cnt (4): expanded ONLY when columns == "non_binary"
    expanded_ids = [entry["covariate_id"] for entry in fitted_rust.state()["splines"]]
    if columns == "continuous":
        assert expanded_ids == [2, 3]
    else:
        assert expanded_ids == [2, 3, 4]

    # Verify mathematical invariants on the spline block
    n_orig_kept = 6 if keep_linear else 6 - len(expanded_ids)
    csr_out = out_rust.to_csr()
    dense_splines = csr_out[:, n_orig_kept:].toarray()
    assert np.all(np.isfinite(dense_splines))
    assert float(np.min(dense_splines)) >= -1.0 - 1e-6
    assert float(np.max(dense_splines)) <= 1.0 + 1e-6

    # Verify absent lab row (r=9) and NaN lab row (r=1) have ALL zeros on lab spline bins
    lab_entry = next(e for e in fitted_rust.state()["splines"] if e["covariate_id"] == 3)
    age_bins = len(fitted_rust.state()["splines"][0]["edges"]) - 1
    lab_bins = len(lab_entry["edges"]) - 1
    np.testing.assert_array_equal(dense_splines[9, age_bins : age_bins + lab_bins], 0.0)
    np.testing.assert_array_equal(dense_splines[1, age_bins : age_bins + lab_bins], 0.0)

    # Verify median-centered lab value produces 0 across all lab bins
    lab_center = float(lab_entry["center"])
    row_at_center = csr_matrix(
        (
            np.array([lab_center], dtype=dtype),
            np.array([2], dtype=idx_dtype),
            np.array([0, 1], dtype=idx_dtype),
        ),
        shape=(1, 6),
    )
    row_at_center.has_sorted_indices = True
    row_at_center.has_canonical_format = True
    center_feats = Features._from_canonical_csr(
        row_at_center, ref, row_ids=np.array([0], dtype=np.int64), events=None
    )
    center_out = fitted_rust.transform(center_feats).to_csr()[:, n_orig_kept:].toarray()
    np.testing.assert_array_equal(center_out[0, age_bins : age_bins + lab_bins], 0.0)

    # Every observed lab row has at most ceil(lab_bins / 2) + 1 non-zeros (centered around median)
    lab_nnz_per_row = np.count_nonzero(dense_splines[:, age_bins : age_bins + lab_bins], axis=1)
    assert int(lab_nnz_per_row.max()) <= (lab_bins // 2) + 1

    # When columns == "non_binary", sparse_cnt (id=4) is centered at 0 -> absent rows are 0.0
    if columns == "non_binary":
        cnt_entry = next(e for e in fitted_rust.state()["splines"] if e["covariate_id"] == 4)
        assert cnt_entry["center"] == 0.0
        assert cnt_entry["edges"][0] == 0.0
        cnt_start = age_bins + lab_bins
        np.testing.assert_array_equal(dense_splines[1, cnt_start:], 0.0)  # odd row = absent 0

    # Verify EventArrays column count & alignment
    assert out_rust._events is not None
    assert out_rust._events.event_columns.size == out_rust.shape[1]
    assert not bool(np.any(out_rust._events.event_columns[n_orig_kept:]))

    # Test absent zero on dense mmz=True column (age_years has center ~ 52.5 != 0):
    # Row 0 has explicit stored age=0.0, row 1 has UNSTORED age (implicit 0.0) -> MUST match!
    zero_test_mat = csr_matrix(
        (
            np.array([0.0, float("inf"), float("-inf")], dtype=dtype),
            np.array([1, 2, 2], dtype=idx_dtype),
            np.array([0, 2, 3], dtype=idx_dtype),
        ),
        shape=(2, 6),
    )
    zero_test_mat.has_sorted_indices = True
    zero_test_mat.has_canonical_format = True
    z_feats = Features._from_canonical_csr(
        zero_test_mat, ref, row_ids=np.array([0, 1], dtype=np.int64), events=None
    )
    z_rust = fitted_rust.transform(z_feats)
    monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
    z_py = fitted_py.transform(z_feats)
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
    _assert_csr_canonical_equal(z_rust.to_csr(), z_py.to_csr(), atol=tol)
    z_arr = z_rust.to_csr()[:, n_orig_kept:].toarray()
    # Explicit age=0.0 (row 0) and implicit unstored age=0.0 (row 1) have identical age spline bins!
    np.testing.assert_allclose(z_arr[0, :age_bins], z_arr[1, :age_bins], atol=tol)
    assert np.all(np.isfinite(z_arr))  # +inf and -inf saturated cleanly

    # Test permuted columns at transform time (exercises !splines_monotone)
    perm = np.array([5, 4, 3, 2, 1, 0], dtype=np.intp)
    mat_perm = mat[:, perm].tocsr()
    mat_perm.sort_indices()
    mat_perm.has_canonical_format = True
    feats_perm = Features._from_canonical_csr(
        mat_perm, ref.take(perm), row_ids=np.arange(n_rows, dtype=np.int64), events=None
    )
    perm_rust = fitted_rust.transform(feats_perm)
    monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
    perm_py = fitted_py.transform(feats_perm)
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
    _assert_csr_canonical_equal(perm_rust.to_csr(), perm_py.to_csr(), atol=tol)

    # State save/load round-trip
    reloaded = step.load_fitted(fitted_rust.state())
    _assert_csr_canonical_equal(reloaded.transform(feats).to_csr(), out_rust.to_csr())


def test_quantile_splines_parallel_threshold_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise Rayon parallel paths (nnz > PARALLEL_THRESHOLD=100_000) vs Python fallback."""
    rng = np.random.default_rng(7)
    n_rows = 30_000
    n_cols = 6
    ref = _make_ref(
        [
            {
                "covariate_id": 100 + j,
                "name": f"col_{j}",
                "analysis": "MeasurementValues" if j < 3 else "Concepts",
                "concept_id": 100 + j,
                "is_binary": False,
                "missing_means_zero": j >= 3,
            }
            for j in range(n_cols)
        ]
    )
    dense = rng.normal(loc=5.0, scale=2.0, size=(n_rows, n_cols))
    # Make ~40% sparse -> ~108,000 nnz (> 100_000 PARALLEL_THRESHOLD)
    mask = rng.random(size=(n_rows, n_cols)) < 0.65
    dense[~mask] = 0.0
    # Ensure col 3..5 positive counts
    dense[:, 3:] = np.where(mask[:, 3:], np.abs(np.round(dense[:, 3:])) + 1.0, 0.0)
    mat = csr_matrix(dense, dtype=np.float64)
    mat.sort_indices()
    mat.has_canonical_format = True
    feats = Features._from_canonical_csr(
        mat, ref, row_ids=np.arange(n_rows, dtype=np.int64), events=None
    )
    assert feats.to_csr().nnz > 100_000
    td = _training_data(feats)

    # 1. PresenceIndicators parallel path
    pi_step = PresenceIndicators(columns="all")
    pi_rust = pi_step.fit(td)
    pi_out_rust = pi_rust.transform(feats)
    monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
    pi_py = pi_step.fit(td)
    pi_out_py = pi_py.transform(feats)
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
    assert pi_rust.state() == pi_py.state()
    _assert_csr_canonical_equal(pi_out_rust.to_csr(), pi_out_py.to_csr())

    # 2. QuantileSplines parallel path
    qs_step = QuantileSplines(bins=8, columns="non_binary", keep_linear=True, min_observations=50)
    qs_rust = qs_step.fit(td)
    qs_out_rust = qs_rust.transform(feats)
    monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
    qs_py = qs_step.fit(td)
    qs_out_py = qs_py.transform(feats)
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
    assert qs_rust.state() == qs_py.state()
    _assert_csr_canonical_equal(qs_out_rust.to_csr(), qs_out_py.to_csr())


def test_quantile_splines_malformed_state_and_empty() -> None:
    step = QuantileSplines()
    with pytest.raises(DataError):
        step.load_fitted({"keep_linear": "yes", "splines": []})
    with pytest.raises(DataError):
        step.load_fitted(
            {
                "keep_linear": True,
                "splines": [
                    {
                        "covariate_id": 1,
                        "edges": [1.0, 2.0],  # too few edges
                        "center": 1.5,
                        "missing_means_zero": False,
                        "bins": [{"covariate_id": 2, "source_covariate_id": 1}],
                    }
                ],
            }
        )
    with pytest.raises(DataError):
        step.load_fitted(
            {
                "keep_linear": True,
                "splines": [
                    {
                        "covariate_id": 1,
                        "edges": [2.0, 1.0, 3.0],  # not strictly increasing
                        "center": 1.5,
                        "missing_means_zero": False,
                        "bins": [
                            {"covariate_id": 2, "source_covariate_id": 1},
                            {"covariate_id": 3, "source_covariate_id": 1},
                        ],
                    }
                ],
            }
        )

    ref = _make_ref(
        [
            {
                "covariate_id": 1,
                "name": "lab",
                "analysis": "MeasurementValues",
                "concept_id": 1,
                "is_binary": False,
                "missing_means_zero": False,
            }
        ]
    )
    empty = Features.from_csr(
        csr_matrix((0, 1), dtype=np.float64), ref, row_ids=np.empty(0, np.int64)
    )
    fitted = step.fit(_training_data(empty))
    assert fitted.state() == {"keep_linear": True, "splines": []}
    assert fitted.transform(empty).shape == (0, 1)


@pytest.mark.cyclops
def test_winning_lasso_pipeline_end_to_end_pruning_prepared_save_and_report(
    tmp_path: Path,
) -> None:
    """Full PresenceIndicators + LogTransform + Robust + QuantileSplines pipeline with Cyclops."""
    pytest.importorskip("cyclops")
    rng = np.random.default_rng(123)
    n = 600

    # Synthetic nonlinear U-shaped lab risk + count signal + 30 noise covariates to exercise pruning
    n_noise = 30
    rows_meta = [
        {
            "covariate_id": 1,
            "name": "age in years",
            "analysis": "Demographics",
            "concept_id": None,
            "is_binary": False,
            "missing_means_zero": True,
        },
        {
            "covariate_id": 2,
            "name": "lab_u_shaped",
            "analysis": "MeasurementValues",
            "concept_id": 2,
            "is_binary": False,
            "missing_means_zero": False,
        },
        {
            "covariate_id": 3,
            "name": "visit_count",
            "analysis": "Concepts",
            "concept_id": 3,
            "is_binary": False,
            "missing_means_zero": True,
        },
    ] + [
        {
            "covariate_id": 100 + k,
            "name": f"noise_{k}",
            "analysis": "Concepts",
            "concept_id": 100 + k,
            "is_binary": True,
            "missing_means_zero": True,
        }
        for k in range(n_noise)
    ]
    ref = _make_ref(rows_meta)

    age = rng.uniform(25.0, 85.0, size=n)
    lab_obs = rng.random(size=n) < 0.75
    lab_val = rng.normal(loc=0.0, scale=2.0, size=n)
    cnt_obs = rng.random(size=n) < 0.6
    cnt_val = rng.integers(1, 15, size=n).astype(np.float64)
    noise = (rng.random(size=(n, n_noise)) < 0.15).astype(np.float64)

    # Strong U-shaped risk in lab_val + step jump for lab_obs & cnt_obs
    logit = (
        -2.0
        + 0.02 * (age - 55.0)
        + np.where(lab_obs, 0.7 * (lab_val**2) - 1.2, 0.0)
        + np.where(cnt_obs, 0.8 + 0.25 * np.log1p(cnt_val), 0.0)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = rng.random(size=n) < prob

    rows_l: list[int] = []
    cols_l: list[int] = []
    vals_l: list[float] = []
    for i in range(n):
        rows_l.append(i)
        cols_l.append(0)
        vals_l.append(float(age[i]))
        if lab_obs[i]:
            rows_l.append(i)
            cols_l.append(1)
            vals_l.append(float(lab_val[i]))
        if cnt_obs[i]:
            rows_l.append(i)
            cols_l.append(2)
            vals_l.append(float(cnt_val[i]))
        for k in range(n_noise):
            if noise[i, k] != 0.0:
                rows_l.append(i)
                cols_l.append(3 + k)
                vals_l.append(1.0)

    cov_ids_lookup = [int(r["covariate_id"]) for r in rows_meta]
    cov_table = pa.table(
        {
            "row_id": pa.array(rows_l, type=pa.int32()),
            "covariate_id": pa.array([cov_ids_lookup[c] for c in cols_l], type=pa.int64()),
            "value": pa.array(vals_l, type=pa.float32()),
            "day_offset": pa.nulls(len(rows_l), type=pa.int32()),
        }
    )
    cov_data = CovariateData._create(ref, n_rows=n, table=cov_table, all_cols_in_reference=True)
    sex_dict = pa.DictionaryArray.from_arrays(
        pa.array(np.arange(n, dtype=np.int8) % 2, type=pa.int8()),
        pa.array(SEX_CATEGORIES, type=pa.string()),
    )
    pop = pa.table(
        [
            pa.array(np.arange(n, dtype=np.int32), type=pa.int32()),
            pa.array(np.arange(1000, 1000 + n, dtype=np.int64), type=pa.int64()),
            pa.array([date(2020, 1, 1)] * n, type=pa.date32()),
            pa.array(y, type=pa.bool_()),
            pa.array([100 if flag else None for flag in y], type=pa.int32()),
            pa.array([365] * n, type=pa.int32()),
            pa.array([True] * n, type=pa.bool_()),
            pa.array([365] * n, type=pa.int32()),
            pa.array(age.astype(np.int16), type=pa.int16()),
            sex_dict,
            pa.nulls(n, type=pa.string()),
            pa.nulls(n, type=pa.string()),
        ],
        schema=population_schema(),
    )
    attrition = Attrition._create(
        (
            AttritionStep(
                step="target_cohort",
                description="Synthetic cohort",
                entries=n,
                persons=n,
                outcomes=int(y.sum()),
                removed_entries=0,
                removed_persons=0,
            ),
        )
    )
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(2),
        time_at_risk=pg.TimeAtRisk(1, 365),
        name="synthetic_spline",
    )
    data = PredictionData._create(
        problem=problem,
        covariates=Covariates([Demographics(age="years"), MeasurementValues()]),
        population=pop,
        attrition=attrition,
        covariate_data=cov_data,
        source=None,
        provenance=capture_provenance(spec_hash="synthetic_spline", source=None, seed=0),
    )

    steps = [
        RemoveRareCovariates(min_fraction=0.01),
        PresenceIndicators(),
        LogTransform(columns="non_binary"),
        Normalize(method="robust"),
        QuantileSplines(bins=6, min_observations=20),
    ]
    part = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=0)
    res = pg.develop(
        problem,
        data,
        estimator=pg.LogisticRegression(variance=0.5),
        preprocessing=steps,
        split=pg.Split(test_fraction=0.25, folds=3),
        seed=0,
    )
    # Spline model should capture U-shaped lab risk strongly (AUROC > 0.78)
    auroc = res.evaluation["test"].metric("auroc").value
    assert auroc is not None and auroc > 0.78

    # Verify _features_for_predict (pruned) matches unpruned _features bit-for-bit
    test_rows = res.partition.test
    f_pruned = res.model._features_for_predict(data, test_rows)
    f_full = res.model._features(data, test_rows)
    assert f_pruned.shape[1] < f_full.shape[1]
    r_pruned = res.model._fitted_estimator.predict_risk(f_pruned)
    r_full = res.model._fitted_estimator.predict_risk(f_full)
    np.testing.assert_allclose(r_pruned, r_full, atol=1e-12, rtol=1e-12)

    # Verify save/load prediction parity
    save_dir = tmp_path / "spline_model"
    res.model.save(save_dir)
    loaded = pg.Model.load(save_dir)
    p1 = pg.predict(res.model, data, rows=test_rows).to_arrow().column("risk").to_numpy()
    p2 = pg.predict(loaded, data, rows=test_rows).to_arrow().column("risk").to_numpy()
    np.testing.assert_allclose(p1, p2, atol=1e-12, rtol=1e-12)

    # Verify HTML report renders cleanly with spline & presence recipes
    report_path = res.report(tmp_path / "report.html")
    html_text = report_path.read_text(encoding="utf-8")
    assert "piecewise-linear bin" in html_text
    assert "has a recorded value" in html_text or "is non-zero" in html_text

    # Verify PreparedSplit accepts Normalize("robust") + QuantileSplines without Impute SpecError
    with pg.prepare(data, part, preprocessing=steps, seed=0) as prepared:
        with pytest.warns(UserWarning, match="differs from"):
            m_prep = pg.fit(pg.LogisticRegression(variance=0.5), prepared, seed=0)
        p_prep = pg.predict(m_prep, data, rows=part.test).to_arrow().column("risk").to_numpy()
        assert np.all(np.isfinite(p_prep))

    # Verify Eunomia integration (LogisticRegression + CoxRegression)
    cdm = pg.eunomia()
    eu_problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        incomplete_follow_up="keep",
    )
    eu_data = pg.extract(eu_problem, cdm, covariates=Covariates.meds_tab(windows=(-30, -365)))
    eu_res = pg.develop(
        eu_problem,
        eu_data,
        estimator=pg.CoxRegression(variance=0.1),
        preprocessing=steps,
        split=pg.Split(test_fraction=0.25, folds=2),
        seed=1,
    )
    c_val = eu_res.evaluation["test"].metric("c_index").value
    assert c_val is not None and np.isfinite(c_val)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("idx_dtype", [np.int32, np.int64])
def test_native_interaction_screening_and_products_parity(
    dtype: type[np.floating[Any]], idx_dtype: type[np.integer[Any]]
) -> None:
    """Rust screen_interactions_csr & apply_pairwise_products_csr match NumPy/SciPy bit-for-bit."""
    from prognos._engine.native import native_module

    native = native_module()
    if native is None:
        pytest.skip("Rust native module unavailable")

    rng = np.random.default_rng(123)
    n_rows, n_cols = 4000, 40
    dense = np.where(rng.random((n_rows, n_cols)) < 0.25, rng.normal(size=(n_rows, n_cols)), 0.0)
    dense = dense.astype(dtype)
    # Inject a strong residual interaction between col 5 and col 9, and col 7 and col 12.
    resid = rng.normal(scale=0.3, size=n_rows)
    resid += 2.0 * dense[:, 5].astype(np.float64) * dense[:, 9].astype(np.float64)
    resid -= 1.5 * dense[:, 7].astype(np.float64) * dense[:, 12].astype(np.float64)
    resid = np.ascontiguousarray(resid, dtype=np.float64)

    mat = csr_matrix(dense)
    mat.sort_indices()
    indptr = mat.indptr.astype(idx_dtype)
    indices = mat.indices.astype(idx_dtype)
    data = mat.data.astype(dtype)

    demo_cols = np.array([0, 1], dtype=np.int64)
    demo_targets = np.array([2, 3, 5, 9], dtype=np.int64)
    resid_targets = np.array([0, 2, 5, 7, 9, 12, 15, 20], dtype=np.int64)
    min_joint = 20
    min_z = 2.0
    max_resid = 5

    da, db, ra, rb, rz = native.screen_interactions_csr(
        indptr,
        indices,
        data,
        n_cols,
        demo_cols,
        demo_targets,
        resid_targets,
        resid,
        min_joint,
        min_z,
        max_resid,
    )

    # Exact reference in NumPy/SciPy
    csc = mat.tocsc()
    seen: set[tuple[int, int]] = set()
    ref_demo: list[tuple[int, int]] = []
    for dc in demo_cols.tolist():
        r_a = csc.indices[csc.indptr[dc] : csc.indptr[dc + 1]]
        for tc in demo_targets.tolist():
            k = (min(dc, tc), max(dc, tc))
            if dc == tc or k in seen:
                continue
            r_b = csc.indices[csc.indptr[tc] : csc.indptr[tc + 1]]
            if np.intersect1d(r_a, r_b, assume_unique=True).size >= min_joint:
                seen.add(k)
                ref_demo.append((dc, tc))

    ref_scored: list[tuple[float, int, int]] = []
    rt = resid_targets.tolist()
    for i in range(len(rt)):
        ca = rt[i]
        r_a = csc.indices[csc.indptr[ca] : csc.indptr[ca + 1]]
        v_a = csc.data[csc.indptr[ca] : csc.indptr[ca + 1]].astype(np.float64)
        for j in range(i + 1, len(rt)):
            cb = rt[j]
            k = (min(ca, cb), max(ca, cb))
            if ca == cb or k in seen:
                continue
            r_b = csc.indices[csc.indptr[cb] : csc.indptr[cb + 1]]
            common, ia, ib = np.intersect1d(r_a, r_b, assume_unique=True, return_indices=True)
            if common.size < min_joint:
                continue
            v_b = csc.data[csc.indptr[cb] : csc.indptr[cb + 1]].astype(np.float64)
            rp = resid[common] * (v_a[ia] * v_b[ib])
            den_sq = float(np.dot(rp, rp))
            if den_sq > 1e-18:
                z = abs(float(np.sum(rp))) / np.sqrt(den_sq)
                if z >= min_z:
                    ref_scored.append((z, ca, cb))
    ref_scored.sort(key=lambda t: (-t[0], t[1], t[2]))
    ref_scored = ref_scored[:max_resid]

    assert list(zip(da.tolist(), db.tolist(), strict=True)) == ref_demo
    assert list(zip(ra.tolist(), rb.tolist(), strict=True)) == [
        (ca, cb) for _, ca, cb in ref_scored
    ]
    assert (5, 9) in list(zip(ra.tolist(), rb.tolist(), strict=True))[:2]
    assert (7, 12) in list(zip(ra.tolist(), rb.tolist(), strict=True))[:2]
    np.testing.assert_allclose(rz, [z for z, _, _ in ref_scored], rtol=1e-12, atol=1e-12)

    # Verify apply_pairwise_products_csr (including scale != 1.0 and self-pair!)
    pa_all = np.concatenate([da, ra, np.array([5], dtype=np.int64)])
    pb_all = np.concatenate([db, rb, np.array([5], dtype=np.int64)])
    scale = 0.5
    o_ip, o_idx, o_data = native.apply_pairwise_products_csr(
        indptr, indices, data, n_cols, pa_all, pb_all, scale
    )
    out = csr_matrix((o_data, o_idx, o_ip), shape=(n_rows, n_cols + pa_all.size))
    assert out.has_sorted_indices or all(
        bool(np.all(np.diff(out.indices[out.indptr[r] : out.indptr[r + 1]]) > 0))
        for r in range(n_rows)
    )
    assert out.data.dtype == np.dtype(dtype)
    expected_extra = np.column_stack(
        [
            (dense[:, a].astype(np.float64) * dense[:, b].astype(np.float64) * scale).astype(dtype)
            for a, b in zip(pa_all.tolist(), pb_all.tolist(), strict=True)
        ]
    )
    expected_dense = np.hstack([dense, expected_extra])
    np.testing.assert_allclose(out.toarray(), expected_dense, rtol=1e-6, atol=1e-6)

    # Empty edge cases
    e_da, e_db, e_ra, e_rb, e_rz = native.screen_interactions_csr(
        indptr,
        indices,
        data,
        n_cols,
        np.array([], dtype=np.int64),
        np.array([], dtype=np.int64),
        np.array([], dtype=np.int64),
        np.array([], dtype=np.float64),
        10,
        2.0,
        10,
    )
    assert e_da.size == e_db.size == e_ra.size == e_rb.size == e_rz.size == 0
    o0_ip, o0_idx, o0_data = native.apply_pairwise_products_csr(
        indptr,
        indices,
        data,
        n_cols,
        np.array([], dtype=np.int64),
        np.array([], dtype=np.int64),
        1.0,
    )
    np.testing.assert_array_equal(
        csr_matrix((o0_data, o0_idx, o0_ip), shape=(n_rows, n_cols)).toarray(), dense
    )
