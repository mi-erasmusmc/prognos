"""Parity tests between compiled Rust ``prognos._native`` kernels and pure-Python fallbacks."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

import prognos as pg
from prognos._backends.boosting import _prepare_csr
from prognos._backends.cyclops import fit_linear
from prognos._backends.steps import (
    FittedScaling,
    _filter_csr_columns,
    fit_normalize_max,
)
from prognos._data import PredictionData, _covariate_summary
from prognos._db.covariates import covariates_schema, reference_schema
from prognos._engine.csr import csr_from_parquet, csr_from_table
from prognos._engine.native import canonical_csr, native_module
from prognos._errors import DataError
from prognos._fitting import take_rows
from prognos._metrics import (
    BINARY_METRICS,
    BinaryKernel,
    SmoothedCalibration,
    SurvivalEstimate,
    SurvivalKernel,
    bootstrap_counts,
)
from prognos.covariates import ConceptCounts, Concepts, Covariates, Demographics, Events, Window
from prognos.extend import Features

_T = TypeVar("_T")

PROBLEM = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
SITE = pg.DataSource(
    name="synthetic",
    cdm_source_name="Synthetic",
    cdm_version="v5.4",
    vocabulary_version=None,
    source_release_date=None,
    dialect="duckdb",
)


def _both(monkeypatch: pytest.MonkeyPatch, fn: Callable[[], _T]) -> tuple[_T, _T]:
    """Run ``fn`` with native kernels enabled and again with ``PROGNOS_DISABLE_NATIVE=1``."""
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
    assert native_module() is not None
    native_out = fn()
    monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
    assert native_module() is None
    python_out = fn()
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
    assert native_module() is not None
    return native_out, python_out


def _assert_csr_equal(a: csr_matrix, b: csr_matrix) -> None:
    assert a.shape == b.shape
    assert np.array_equal(a.indptr, b.indptr)
    assert np.array_equal(a.indices, b.indices)
    assert np.allclose(a.data, b.data, rtol=0.0, atol=1e-12, equal_nan=True)
    assert a.has_sorted_indices
    assert a.has_canonical_format


def _make_reference(
    cov_ids: list[int],
    *,
    is_binary: list[bool],
    missing_means_zero: list[bool],
) -> pa.Table:
    return pa.table(
        {
            "covariate_id": pa.array(cov_ids, pa.int64()),
            "name": pa.array([f"c_{c}" for c in cov_ids], pa.string()),
            "analysis": pa.array(["test"] * len(cov_ids), pa.string()),
            "concept_id": pa.array(cov_ids, pa.int64()),
            "unit_concept_id": pa.array([None] * len(cov_ids), pa.int64()),
            "value_concept_id": pa.array([None] * len(cov_ids), pa.int64()),
            "window_start": pa.array([-30] * len(cov_ids), pa.int32()),
            "window_end": pa.array([-1] * len(cov_ids), pa.int32()),
            "is_binary": pa.array(is_binary, pa.bool_()),
            "missing_means_zero": pa.array(missing_means_zero, pa.bool_()),
        },
        schema=reference_schema(),
    )


def _assert_arrays_and_reasons_match(
    v_nat: NDArray[np.float64],
    r_nat: dict[Any, str],
    v_py: NDArray[np.float64],
    r_py: dict[Any, str],
) -> None:
    assert np.array_equal(np.isnan(v_nat), np.isnan(v_py))
    assert np.allclose(v_nat, v_py, rtol=1e-10, atol=1e-10, equal_nan=True)
    assert r_nat == r_py


def test_native_loader_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
    mod = native_module()
    assert mod is not None
    monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
    assert native_module() is None
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
    assert native_module() is mod


def test_csr_from_table_parity_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    row_chunks = pa.chunked_array(
        [
            pa.array([105, 101, 101, 999, 103], pa.int32()),
            pa.array([101, 104, 103, 102], pa.int32()),
            pa.array([102, 105, 101], pa.int32()),
        ]
    )
    col_chunks = pa.chunked_array(
        [
            pa.array([20, 10, 10, 10, 30, 30], pa.int64()),
            pa.array([999, 20, 40, 20, 10, 40], pa.int64()),
        ]
    )
    val_chunks = pa.chunked_array(
        [
            pa.array([0.0, 2.5, 0.0, 1.0], pa.float32()),
            pa.array([0.0, 0.0, 3.0, 4.0], pa.float32()),
            pa.array([1.0, 0.5, -2.0, 0.0], pa.float32()),
        ]
    )
    table = pa.table({"row_id": row_chunks, "covariate_id": col_chunks, "value": val_chunks})
    row_ids = np.array([105, 101, 104, 102, 103], dtype=np.int64)
    cov_ids = np.array([30, 10, 40, 20], dtype=np.int64)
    binary = np.array([False, True, True, False], dtype=np.bool_)

    nat_a, py_a = _both(
        monkeypatch,
        lambda: csr_from_table(
            table, row_ids=row_ids, covariate_ids=cov_ids, binary=binary, all_cols_known=False
        ),
    )
    _assert_csr_equal(nat_a, py_a)
    assert nat_a.data.flags.writeable is False
    assert nat_a.indices.flags.writeable is False
    assert nat_a.indptr.flags.writeable is False

    known_table = pa.table(
        {
            "row_id": pa.array([1, 0, 2, 0], pa.int64()),
            "covariate_id": pa.array([10, 20, 10, 10], pa.int64()),
            "value": pa.array([1.0, 2.0, 3.0, 4.0], pa.float64()),
        }
    )
    nat_b, py_b = _both(
        monkeypatch,
        lambda: csr_from_table(
            known_table,
            row_ids=np.array([0, 1, 2], dtype=np.int64),
            covariate_ids=np.array([10, 20], dtype=np.int64),
            binary=None,
            all_cols_known=True,
        ),
    )
    _assert_csr_equal(nat_b, py_b)

    nat_e, py_e = _both(
        monkeypatch,
        lambda: csr_from_table(
            known_table.slice(0, 0),
            row_ids=np.zeros(0, dtype=np.int64),
            covariate_ids=np.array([10, 20], dtype=np.int64),
        ),
    )
    _assert_csr_equal(nat_e, py_e)

    dup_rows = np.array([1, 1], dtype=np.int64)
    for disable in (False, True):
        if disable:
            monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
        else:
            monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
        with pytest.raises(DataError, match="duplicates"):
            csr_from_table(
                known_table,
                row_ids=dup_rows,
                covariate_ids=np.array([10, 20], dtype=np.int64),
            )
        with pytest.raises(DataError, match="binary has a different length"):
            csr_from_table(
                known_table,
                row_ids=np.array([0, 1, 2], dtype=np.int64),
                covariate_ids=np.array([10, 20], dtype=np.int64),
                binary=np.array([True], dtype=np.bool_),
            )
        with pytest.raises(DataError, match="one-dimensional"):
            csr_from_table(
                known_table,
                row_ids=np.zeros((2, 1), dtype=np.int64),
                covariate_ids=np.array([10, 20], dtype=np.int64),
            )
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)


def test_filter_take_scale_normalize_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    dense = rng.normal(size=(250, 40))
    dense[np.abs(dense) < 0.7] = 0.0
    dense[0, 3] = 0.0
    sparse = csr_matrix(dense)
    sparse.sort_indices()
    sparse.has_canonical_format = True

    ref = _make_reference(
        list(range(100, 140)),
        is_binary=[False] * 40,
        missing_means_zero=[i % 2 == 0 for i in range(40)],
    )
    features = Features.from_csr(sparse.copy(), ref, row_ids=np.arange(250, dtype=np.int64))

    keep_subset = np.array([2, 5, 19, 31], dtype=np.intp)
    for keep in (np.zeros(0, dtype=np.intp), np.arange(40, dtype=np.intp), keep_subset):
        nat_f, py_f = _both(monkeypatch, lambda k=keep: _filter_csr_columns(sparse, k))
        _assert_csr_equal(nat_f, py_f)

    pos_cases = (
        np.array([249, 0, 12, 12, 77], dtype=np.int64),
        np.zeros(0, dtype=np.int64),
        np.array([42], dtype=np.int64),
    )
    for pos in pos_cases:
        nat_t, py_t = _both(monkeypatch, lambda p=pos: take_rows(features, p))
        _assert_csr_equal(nat_t.to_csr(), py_t.to_csr())
        assert np.array_equal(nat_t.row_ids, py_t.row_ids)

    nat_norm, py_norm = _both(monkeypatch, lambda: fit_normalize_max(features))
    assert np.allclose(nat_norm._factors, py_norm._factors, atol=1e-12)
    assert np.array_equal(nat_norm._ids, py_norm._ids)

    all_ones = Features.from_csr(
        csr_matrix(
            (np.ones(10, dtype=np.float64), np.arange(10, dtype=np.int32), np.arange(0, 11, 1)),
            shape=(10, 40),
        ),
        ref,
        row_ids=np.arange(10, dtype=np.int64),
    )
    nat_one, py_one = _both(monkeypatch, lambda: fit_normalize_max(all_ones))
    assert np.allclose(nat_one._factors, py_one._factors, atol=1e-12)

    disjoint_scaler = FittedScaling([99999], [2.0])
    nat_ds, py_ds = _both(monkeypatch, lambda: disjoint_scaler.transform(features))
    _assert_csr_equal(nat_ds.to_csr(), py_ds.to_csr())

    sparse_scaler = FittedScaling([102, 130], [2.5, -4.0])
    nat_ss, py_ss = _both(monkeypatch, lambda: sparse_scaler.transform(features))
    _assert_csr_equal(nat_ss.to_csr(), py_ss.to_csr())

    full_scaler = FittedScaling(list(range(100, 140)), np.linspace(1.5, 5.0, 40).tolist())
    nat_fs, py_fs = _both(monkeypatch, lambda: full_scaler.transform(features))
    _assert_csr_equal(nat_fs.to_csr(), py_fs.to_csr())


def test_covariate_summary_and_prepare_csr_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row_ids = np.arange(6, dtype=np.int64)
    outcome = np.array([True, False, True, False, True, False], dtype=np.bool_)
    pop = pa.table(
        {
            "row_id": pa.array(row_ids, type=pa.int32()),
            "person_id": pa.array(row_ids + 100, type=pa.int64()),
            "index_date": pa.array(np.zeros(6, dtype=np.int32)).cast(pa.date32()),
            "outcome": pa.array(outcome, type=pa.bool_()),
            "days_to_outcome": pa.array([10, None, 20, None, 5, None], type=pa.int32()),
            "days_at_risk": pa.array([10, 365, 20, 365, 5, 365], type=pa.int32()),
            "follow_up_complete": pa.array([True] * 6, type=pa.bool_()),
            "days_of_prior_observation": pa.array([400] * 6, type=pa.int32()),
            "age": pa.array([50] * 6, type=pa.int16()),
            "sex": pa.array(["female"] * 6),
            "race": pa.array(["unknown"] * 6),
            "ethnicity": pa.array(["unknown"] * 6),
        }
    )
    cov_ids = [1, 2, 3, 4]
    ref = _make_reference(
        cov_ids,
        is_binary=[True, False, False, True],
        missing_means_zero=[True, True, False, False],
    )
    long = pa.table(
        {
            "row_id": pa.array([0, 0, 1, 2, 3, 4, 5, 5], pa.int32()),
            "covariate_id": pa.array([1, 3, 2, 1, 3, 4, 1, 2], pa.int64()),
            "value": pa.array([1.0, 0.0, -3.5, 0.0, 4.2, 0.0, 1.0, 0.0], pa.float32()),
            "day_offset": pa.array([-1] * 8, pa.int32()),
        },
        schema=covariates_schema(),
    )
    data = PredictionData.from_arrow(
        PROBLEM,
        population=pop,
        covariates=long,
        covariate_reference=ref,
        source=SITE,
    )
    nat_sum, py_sum = _both(monkeypatch, lambda: _covariate_summary(data))
    assert nat_sum.schema.equals(py_sum.schema)
    for col in nat_sum.column_names:
        a = nat_sum.column(col).to_numpy(zero_copy_only=False)
        b = py_sum.column(col).to_numpy(zero_copy_only=False)
        if np.issubdtype(a.dtype, np.floating):
            assert np.allclose(a, b, rtol=1e-10, atol=1e-10, equal_nan=True)
        else:
            assert np.array_equal(a, b)

    features = Features.from_csr(
        data.covariate_data._to_csr(row_ids=row_ids, covariate_ids=np.array(cov_ids)),
        ref,
        row_ids=row_ids,
    )
    nat_prep, py_prep = _both(monkeypatch, lambda: _prepare_csr(features))
    _assert_csr_equal(nat_prep, py_prep)
    assert np.allclose(nat_prep.toarray(), py_prep.toarray(), atol=1e-12, equal_nan=True)


def test_csr_to_csc_chunk_kernel_parity() -> None:
    native = native_module()
    assert native is not None
    rng = np.random.default_rng(17)
    n_rows, n_cols = 220, 35
    x = csr_matrix((rng.random((n_rows, n_cols)) < 0.25).astype(np.float64))
    x.sort_indices()
    x.has_canonical_format = True
    inv_order = rng.permutation(n_rows).astype(np.int32)
    order = np.argsort(inv_order, kind="stable")

    from scipy.sparse import csc_matrix

    for use_inv in (None, inv_order):
        for first, last in ((0, 12), (12, 35), (0, n_cols)):
            c_indptr, c_indices, c_data = native.csr_to_csc_chunk(
                x.indptr, x.indices, x.data, first, last, use_inv
            )
            got = csc_matrix((c_data, c_indices, c_indptr), shape=(n_rows, last - first))
            base = (x if use_inv is None else x[order])[:, first:last].tocsc()
            assert np.allclose(got.toarray(), base.toarray(), atol=1e-12)
            assert got.has_sorted_indices


@pytest.mark.cyclops
def test_cyclops_chunk_csc_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("cyclops")
    rng = np.random.default_rng(19)
    n_rows, n_cols = 400, 30
    x = csr_matrix((rng.random((n_rows, n_cols)) < 0.25).astype(np.float64))
    y = rng.random(n_rows) < 0.3
    days = rng.integers(5, 400, size=n_rows, dtype=np.int64)

    monkeypatch.setattr("prognos._backends.cyclops.CHUNK_NON_ZEROS", 120)
    nat_lr, py_lr = _both(
        monkeypatch,
        lambda: fit_linear(
            x, y, model="lr", penalty="ridge", variance=1.0, tolerance=1e-7, max_iterations=1000
        ),
    )
    assert np.allclose(nat_lr.coefficients, py_lr.coefficients, atol=1e-10)
    assert math_close(nat_lr.intercept, py_lr.intercept)

    nat_cox, py_cox = _both(
        monkeypatch,
        lambda: fit_linear(
            x,
            y,
            model="cox",
            days_at_risk=days,
            penalty="ridge",
            variance=1.0,
            tolerance=1e-7,
            max_iterations=1000,
        ),
    )
    assert np.allclose(nat_cox.coefficients, py_cox.coefficients, atol=1e-10)


def math_close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) <= 1e-10


def test_binary_kernel_weighted_parity_all_regimes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(11)
    n_persons = 180
    risk_base = rng.uniform(0.05, 0.95, size=n_persons)
    risk_ties = np.concatenate([risk_base[:120], np.repeat(risk_base[:30], 2)])
    person_ties = np.concatenate([np.arange(120), np.repeat(np.arange(120, 150), 2)])
    outcome_ties = (rng.random(risk_ties.size) < risk_ties).astype(np.bool_)

    def run_binary_cases() -> list[tuple[NDArray[np.float64], dict[str, str]]]:
        results: list[tuple[NDArray[np.float64], dict[str, str]]] = []
        # 1. Normal kernel with ties & bootstrap counts
        k_ties = BinaryKernel(risk_ties, outcome_ties, person_ties)
        k_ties.metrics()
        counts = [bootstrap_counts(150, np.random.default_rng(s)) for s in range(8)]
        for c in counts:
            results.append(k_ties.metrics(c))
        results.append(k_ties.metrics(np.zeros(150, dtype=np.float64)))
        only_pos = np.where(outcome_ties[person_ties] | True, 0.0, 0.0)
        # Subset where only positive entries get weight
        pos_mask = np.zeros(150, dtype=np.float64)
        for idx in range(risk_ties.size):
            if outcome_ties[idx]:
                pos_mask[person_ties[idx]] = 1.0
        # Keep only persons who are strictly outcome_ties==True
        only_pos_persons = np.zeros(150, dtype=np.float64)
        for p_idx in range(150):
            rows_p = outcome_ties[person_ties == p_idx]
            if rows_p.size and bool(np.all(rows_p)):
                only_pos_persons[p_idx] = 1.0
        only_neg_persons = np.zeros(150, dtype=np.float64)
        for p_idx in range(150):
            rows_p = outcome_ties[person_ties == p_idx]
            if rows_p.size and bool(np.all(~rows_p)):
                only_neg_persons[p_idx] = 1.0
        results.append(k_ties.metrics(only_pos_persons))
        results.append(k_ties.metrics(only_neg_persons))
        # Constant weight on single person
        one_p = np.zeros(150, dtype=np.float64)
        one_p[0] = 3.0
        results.append(k_ties.metrics(one_p))

        # 2. No ties kernel & separated weights
        r_sep = np.linspace(0.01, 0.99, 40)
        y_sep = r_sep > 0.5
        k_sep = BinaryKernel(r_sep, y_sep)
        k_sep.metrics()
        results.append(k_sep.metrics(np.ones(40, dtype=np.float64)))
        # Also separated on subset of weights
        k_semi = BinaryKernel(r_sep, (r_sep > 0.5) | (np.arange(40) == 0))
        k_semi.metrics()
        results.append(k_semi.metrics(np.where(np.arange(40) == 0, 0.0, 1.0)))

        # 3. Extreme risks: some and every
        k_some_ext = BinaryKernel(
            np.array([0.0, 0.2, 0.8, 0.9]), np.array([False, False, True, True])
        )
        k_some_ext.metrics()
        results.append(k_some_ext.metrics(np.ones(4, dtype=np.float64)))

        k_all_ext = BinaryKernel(np.array([0.0, 1.0]), np.array([False, True]))
        k_all_ext.metrics()
        results.append(k_all_ext.metrics(np.ones(2, dtype=np.float64)))
        del only_pos
        return results

    nat_res, py_res = _both(monkeypatch, run_binary_cases)
    assert len(BINARY_METRICS) == 9
    for (v_n, r_n), (v_p, r_p) in zip(nat_res, py_res, strict=True):
        _assert_arrays_and_reasons_match(v_n, r_n, v_p, r_p)


def test_smoothed_calibration_weighted_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(23)
    risk = rng.uniform(0.01, 0.99, size=400)
    outcome = (rng.random(400) < risk).astype(np.bool_)
    person = rng.integers(0, 250, size=400)
    weights = rng.uniform(0.5, 2.5, size=400)

    def run_smooth() -> list[tuple[NDArray[np.float64], NDArray[np.float64], str | None]]:
        out: list[tuple[NDArray[np.float64], NDArray[np.float64], str | None]] = []
        s = SmoothedCalibration(risk, outcome, person)
        counts = [bootstrap_counts(250, np.random.default_rng(s)) for s in range(10, 14)]
        for c in counts:
            out.append(s.estimate(c))
            out.append(s.estimate(c, weights))
        # Fewer than 3 distinct risks
        few = np.zeros(250, dtype=np.float64)
        few[person[0]] = 1.0
        few[person[1]] = 1.0
        out.append(s.estimate(few))
        # Empty smoother
        s_empty = SmoothedCalibration(np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool))
        out.append(s_empty.estimate(np.zeros(0, dtype=np.float64)))
        # Large > _MAX_POINTS binned smoother
        large_r = np.linspace(0.01, 0.99, 6000)
        large_y = np.arange(6000) % 3 == 0
        s_big = SmoothedCalibration(large_r, large_y)
        out.append(s_big.estimate(np.ones(6000, dtype=np.float64)))
        return out

    nat_res, py_res = _both(monkeypatch, run_smooth)
    for (m_n, c_n, r_n), (m_p, c_p, r_p) in zip(nat_res, py_res, strict=True):
        assert np.allclose(m_n, m_p, rtol=1e-10, atol=1e-10, equal_nan=True)
        assert np.array_equal(np.isnan(c_n), np.isnan(c_p))
        assert np.allclose(c_n, c_p, rtol=1e-10, atol=1e-10, equal_nan=True)
        assert r_n == r_p


def test_survival_kernel_weighted_parity_all_regimes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(41)
    n = 160
    day = rng.integers(10, 400, size=n, dtype=np.int64)
    event = rng.random(n) < 0.35
    risks = np.column_stack([rng.uniform(0.02, 0.4, size=n), rng.uniform(0.05, 0.7, size=n)])
    risks[0, :] = risks[1, :]  # force some ties
    grid = (60, 180, 365)
    grid_risks = np.column_stack([risks[:, 0] * 0.5, risks[:, 0], risks[:, 1]])
    person = rng.integers(0, 140, size=n)

    def run_survival() -> list[SurvivalEstimate]:
        out: list[SurvivalEstimate] = []
        k_smooth = SurvivalKernel(
            day,
            event,
            risks,
            (180, 365),
            grid_risks=grid_risks,
            grid=grid,
            person_index=person,
            smoothed=True,
        )
        k_smooth.metrics()
        counts = [bootstrap_counts(140, np.random.default_rng(s)) for s in range(20, 26)]
        for c in counts:
            out.append(k_smooth.metrics(c))
        # Zero total weight
        out.append(k_smooth.metrics(np.zeros(140, dtype=np.float64)))

        # Unsmoothed + 1-day grid + extreme + unfollowed horizon
        day_short = np.minimum(day, 200)
        risk_ext = risks.copy()
        risk_ext[:5, 0] = 0.0
        k_edge = SurvivalKernel(
            day_short,
            event,
            risk_ext,
            (180, 365),
            grid_risks=risk_ext[:, :1],
            grid=(180,),
            smoothed=False,
        )
        k_edge.metrics()
        out.append(k_edge.metrics(np.ones(n, dtype=np.float64)))

        # Constant risk on single row (no events or one_class at horizon)
        no_ev = np.zeros(n, dtype=np.float64)
        no_ev[np.flatnonzero(~event)[0]] = 2.0
        out.append(k_edge.metrics(no_ev))
        return out

    nat_res, py_res = _both(monkeypatch, run_survival)
    for est_n, est_p in zip(nat_res, py_res, strict=True):
        _assert_arrays_and_reasons_match(est_n.values, est_n.reasons, est_p.values, est_p.reasons)
        assert np.array_equal(np.isnan(est_n.curves), np.isnan(est_p.curves))
        assert np.allclose(est_n.curves, est_p.curves, rtol=1e-10, atol=1e-10, equal_nan=True)


def test_remap_covariates_chunked_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    from prognos._data import _remap_covariates

    schema = covariates_schema()
    batch1 = pa.record_batch(
        [
            pa.array([10, 1, 4, 1, 7], type=schema.field("row_id").type),
            pa.array([101, 102, 101, 103, 102], type=pa.int64()),
            pa.array([1.0, 2.5, 0.0, -1.0, 3.0], type=pa.float32()),
            pa.array([None, -5, None, -10, 0], type=pa.int32()),
        ],
        schema=schema,
    )
    batch2 = pa.record_batch(
        [
            pa.array([4, 99, 2, 12], type=schema.field("row_id").type),
            pa.array([104, 101, 102, 105], type=pa.int64()),
            pa.array([4.5, 1.0, 2.0, 7.0], type=pa.float32()),
            pa.array([None, None, None, None], type=pa.int32()),
        ],
        schema=schema,
    )
    chunked = pa.Table.from_batches([batch1, batch2], schema=schema)
    no_offset_b1 = pa.record_batch(
        [
            pa.array([0, 3, 2], type=schema.field("row_id").type),
            pa.array([101, 102, 103], type=pa.int64()),
            pa.array([1.0, 2.0, 3.0], type=pa.float32()),
            pa.array([None, None, None], type=pa.int32()),
        ],
        schema=schema,
    )
    no_offset_tbl = pa.Table.from_batches([no_offset_b1, batch2], schema=schema)
    big_row_tbl = pa.table(
        {
            "row_id": pa.array([1, 5, 45_000_000], type=schema.field("row_id").type),
            "covariate_id": pa.array([101, 102, 103], type=pa.int64()),
            "value": pa.array([1.0, 2.0, 3.0], type=pa.float32()),
            "day_offset": pa.array([None, -2, None], type=pa.int32()),
        },
        schema=schema,
    )

    def run_remap() -> list[pa.Table]:
        return [
            _remap_covariates(chunked, np.array([1, 4, 7], dtype=np.int64)),
            _remap_covariates(chunked, np.array([0, 1, 2, 3, 4], dtype=np.int64)),
            _remap_covariates(no_offset_tbl, np.array([0, 2, 3, 12], dtype=np.int64)),
            _remap_covariates(chunked, np.array([500, 600], dtype=np.int64)),
            _remap_covariates(chunked, np.empty(0, dtype=np.int64)),
            _remap_covariates(schema.empty_table(), np.array([1, 4], dtype=np.int64)),
            _remap_covariates(big_row_tbl, np.array([1, 45_000_000], dtype=np.int64)),
        ]

    nat_res, py_res = _both(monkeypatch, run_remap)
    for t_n, t_p in zip(nat_res, py_res, strict=True):
        assert t_n.schema.equals(t_p.schema)
        assert t_n.equals(t_p)


def test_present_counts_and_lightgbm_prepare_csr_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    from prognos._backends.lightgbm import _prepare_csr_lightgbm
    from prognos._backends.steps import _present_counts

    ref = _make_reference(
        [10, 20, 30, 40],
        is_binary=[True, False, False, False],
        missing_means_zero=[True, True, False, False],
    )
    raw = csr_matrix(
        (
            np.array([0.0, 1.0, 0.0, 3.5, 0.0, -2.0], dtype=np.float32),
            (
                np.array([0, 0, 1, 2, 3, 3], dtype=np.int32),
                np.array([0, 2, 1, 1, 0, 3], dtype=np.int32),
            ),
        ),
        shape=(5, 4),  # Row 4 is empty
    )
    feat = Features.from_csr(raw, ref, row_ids=np.arange(5, dtype=np.int64))
    empty_feat = Features.from_csr(
        csr_matrix((0, 4), dtype=np.float32), ref, row_ids=np.empty(0, dtype=np.int64)
    )

    def run_ops() -> tuple[NDArray[np.int64], NDArray[np.int64], csr_matrix, csr_matrix]:
        return (
            _present_counts(feat),
            _present_counts(empty_feat),
            _prepare_csr_lightgbm(feat),
            _prepare_csr_lightgbm(empty_feat),
        )

    (cnt_n, ecnt_n, lgb_n, elgb_n), (cnt_p, ecnt_p, lgb_p, elgb_p) = _both(monkeypatch, run_ops)
    assert np.array_equal(cnt_n, np.array([0, 1, 1, 1], dtype=np.int64))
    assert np.array_equal(cnt_n, cnt_p)
    assert np.array_equal(ecnt_n, ecnt_p)
    _assert_csr_equal(lgb_n, lgb_p)
    _assert_csr_equal(elgb_n, elgb_p)


def test_run_analyses_native_key_encoding_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    import duckdb

    from prognos._db.connection import DuckDBAdapter
    from prognos._db.covariates import run_analyses
    from prognos.covariates import Concepts, Demographics, Window
    from prognos.extend import ExtractionContext

    con = duckdb.connect()
    con.execute(
        "CREATE TABLE cohort_rows (row_id BIGINT, person_id BIGINT, index_date DATE); "
        "INSERT INTO cohort_rows VALUES (0, 1, '2020-06-01'), (1, 2, '2020-06-15'), "
        "(2, 3, '2020-07-01');"
    )
    con.execute(
        "CREATE TABLE person (person_id BIGINT, year_of_birth BIGINT, "
        "gender_concept_id BIGINT, race_concept_id BIGINT, ethnicity_concept_id BIGINT); "
        "INSERT INTO person VALUES (1, 1980, 8507, 0, 0), (2, 1975, 8532, 0, 0), "
        "(3, 1990, 8507, 0, 0);"
    )
    con.execute(
        "CREATE TABLE concept (concept_id BIGINT, concept_name VARCHAR, domain_id VARCHAR); "
        "INSERT INTO concept VALUES (11, 'Asthma', 'Condition'), (12, 'Fever', 'Condition'), "
        "(8507, 'Male', 'Gender'), (8532, 'Female', 'Gender');"
    )
    con.execute(
        "CREATE TABLE condition_occurrence (person_id BIGINT, condition_concept_id BIGINT, "
        "condition_start_date DATE, condition_end_date DATE); "
        "INSERT INTO condition_occurrence VALUES "
        "(1, 11, '2020-05-15', '2020-05-16'), (1, 12, '2020-05-20', '2020-05-21'), "
        "(2, 11, '2020-06-01', '2020-06-02'), (3, 12, '2020-06-25', '2020-06-26');"
    )
    adapter = DuckDBAdapter(con)
    ctx = ExtractionContext(dialect="duckdb", cdm_schema="main", cohort_table="cohort_rows")
    analyses = [Demographics(), Concepts(domain="condition", window=Window(-60, -1))]

    def run_extract() -> tuple[pa.Table, pa.Table, NDArray[np.int64], NDArray[np.int64]]:
        data, ref = run_analyses(adapter, analyses, ctx)
        chunked = pa.chunked_array(
            [
                pa.array([300, 100, 300], type=pa.int64()),
                pa.array([], type=pa.int64()),
                pa.array([200, 100, 400], type=pa.int64()),
            ]
        )
        np_chunks = [c.to_numpy(zero_copy_only=False) for c in chunked.chunks]
        nat = native_module()
        if nat is not None:
            uniq = np.sort(np.asarray(nat.unique_int64_chunks(np_chunks), dtype=np.int64))
            mapped = nat.map_int64_chunks_to_ids(np_chunks, uniq, uniq * 10)
        else:
            vals = chunked.combine_chunks().to_numpy(zero_copy_only=False)
            uniq = np.unique(vals)
            idx = np.searchsorted(uniq, vals)
            mapped = (uniq * 10)[idx]
        return data, ref, np.asarray(uniq, dtype=np.int64), np.asarray(mapped, dtype=np.int64)

    (d_n, r_n, u_n, m_n), (d_p, r_p, u_p, m_p) = _both(monkeypatch, run_extract)
    assert d_n.equals(d_p)
    assert r_n.equals(r_p)
    assert np.array_equal(np.sort(u_n), np.sort(u_p))
    assert np.array_equal(m_n, m_p)


def test_sparse_zero_weight_step0_cache_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(77)
    n = 180
    risk = np.round(rng.uniform(0.0, 1.0, size=n), 2)
    risk[0] = 0.0
    risk[1] = 1.0
    outcome = rng.random(n) < np.clip(risk, 0.05, 0.95)
    person = rng.integers(0, 90, size=n, dtype=np.int64)
    time = rng.integers(10, 400, size=n, dtype=np.int64)
    sparse_counts = [
        np.where(rng.random(90) < 0.35, rng.integers(1, 4, size=90), 0).astype(np.float64)
        for _ in range(4)
    ]

    def run_kernels() -> tuple[list[tuple[Any, Any]], list[SurvivalEstimate]]:
        kb = BinaryKernel(risk, outcome, person)
        b_out = [kb.metrics()] + [kb.metrics(c) for c in sparse_counts]
        surv_risks = np.column_stack([np.clip(risk * 0.4, 0.0, 1.0), np.clip(risk * 0.8, 0.0, 1.0)])
        grid_risks = np.column_stack([surv_risks[:, 0] * 0.5, surv_risks[:, 0], surv_risks[:, 1]])
        ks = SurvivalKernel(
            time,
            outcome,
            surv_risks,
            (180, 365),
            grid_risks=grid_risks,
            grid=(60, 180, 365),
            person_index=person,
            smoothed=True,
        )
        s_out = [ks.metrics()] + [ks.metrics(c) for c in sparse_counts]
        return b_out, s_out

    (bn, sn), (bp, sp) = _both(monkeypatch, run_kernels)
    for (vn, rn), (vp, rp) in zip(bn, bp, strict=True):
        _assert_arrays_and_reasons_match(vn, rn, vp, rp)
    for en, ep in zip(sn, sp, strict=True):
        _assert_arrays_and_reasons_match(en.values, en.reasons, ep.values, ep.reasons)
        assert np.array_equal(np.isnan(en.curves), np.isnan(ep.curves))
        assert np.allclose(en.curves, ep.curves, rtol=1e-10, atol=1e-10, equal_nan=True)


def test_filter_row_key_flag_and_sort_covariates_chunks_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import duckdb

    from prognos._db.connection import DuckDBAdapter
    from prognos._db.covariates import _sort_long_covariates, run_analyses
    from prognos.covariates import Concepts, Demographics, Window
    from prognos.extend import ExtractionContext

    nat = native_module()
    assert nat is not None

    # 1. filter_row_key_by_flag parity across bool, int32, int64 chunks and empty matches.
    row_c = [
        np.array([2, 0, 5], dtype=np.int32),
        np.empty(0, dtype=np.int64),
        np.array([1, 2, 4, 3], dtype=np.int64),
    ]
    key_c = [
        np.array([300, 100, 300], dtype=np.int64),
        np.empty(0, dtype=np.int64),
        np.array([200, 100, 400, 200], dtype=np.int64),
    ]
    for flag_dtype in (np.bool_, np.int32, np.int64):
        f_c = [
            np.array([1, 0, 1], dtype=flag_dtype),
            np.empty(0, dtype=flag_dtype),
            np.array([0, 1, 0, 2], dtype=flag_dtype),
        ]
        kr, kk, ku = nat.filter_row_key_by_flag(row_c, key_c, f_c)
        assert np.array_equal(kr, np.array([2, 5, 2, 3], dtype=np.int32))
        assert np.array_equal(kk, np.array([300, 300, 100, 200], dtype=np.int64))
        assert np.array_equal(ku, np.array([100, 200, 300], dtype=np.int64))
    z_r, z_k, z_u = nat.filter_row_key_by_flag(
        row_c, key_c, [np.zeros_like(r, dtype=np.int32) for r in row_c]
    )
    assert z_r.size == 0 and z_k.size == 0 and z_u.size == 0

    # 2. sort_covariates_chunks directly: unsorted multi-chunk rows/covs, ties, empty, out-of-range.
    s_empty = nat.sort_covariates_chunks([], [], [])
    assert s_empty is not None and s_empty[0].size == 0
    assert (
        nat.sort_covariates_chunks(
            [np.array([-1, 0], dtype=np.int32)],
            [np.array([10, 20], dtype=np.int64)],
            [np.array([1.0, 2.0], dtype=np.float32)],
        )
        is None
    )
    s_20m = nat.sort_covariates_chunks(
        [np.array([20_000_000, 0], dtype=np.int32)],
        [np.array([20, 10], dtype=np.int64)],
        [np.array([2.0, 1.0], dtype=np.float32)],
    )
    assert s_20m is not None
    assert np.array_equal(s_20m[0], np.array([0, 20_000_000], dtype=np.int32))
    assert np.array_equal(s_20m[1], np.array([10, 20], dtype=np.int64))
    assert (
        nat.sort_covariates_chunks(
            [np.array([0, 2**31], dtype=np.int64)],
            [np.array([10, 20], dtype=np.int64)],
            [np.array([1.0, 2.0], dtype=np.float32)],
        )
        is None
    )

    rng = np.random.default_rng(123)
    n = 1200
    u_rows = rng.integers(0, 600, size=n, dtype=np.int32)
    u_covs = rng.integers(10, 80, size=n, dtype=np.int64)
    u_vals = rng.uniform(0.5, 9.5, size=n).astype(np.float32)
    schema = covariates_schema()
    part1 = pa.table(
        {
            "row_id": pa.array(u_rows[:500], type=pa.int32()),
            "covariate_id": pa.array(u_covs[:500], type=pa.int64()),
            "value": pa.array(u_vals[:500], type=pa.float32()),
            "day_offset": pa.nulls(500, type=pa.int32()),
        },
        schema=schema,
    )
    part2 = pa.table(
        {
            "row_id": pa.array(u_rows[500:], type=pa.int32()),
            "covariate_id": pa.array(u_covs[500:], type=pa.int64()),
            "value": pa.array(u_vals[500:], type=pa.float32()),
            "day_offset": pa.nulls(n - 500, type=pa.int32()),
        },
        schema=schema,
    )

    def run_sort() -> pa.Table:
        return _sort_long_covariates([part1, part2])

    sorted_n, sorted_p = _both(monkeypatch, run_sort)
    assert sorted_n.equals(sorted_p)

    # 3. Multi-window run_analyses native vs PROGNOS_DISABLE_NATIVE parity.
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE cohort_rows (row_id BIGINT, person_id BIGINT, index_date DATE); "
        "INSERT INTO cohort_rows VALUES (0, 1, '2020-06-01'), (1, 2, '2020-06-15');"
    )
    con.execute(
        "CREATE TABLE person (person_id BIGINT, year_of_birth BIGINT, "
        "gender_concept_id BIGINT, race_concept_id BIGINT, ethnicity_concept_id BIGINT); "
        "INSERT INTO person VALUES (1, 1980, 8507, 0, 0), (2, 1975, 8532, 0, 0);"
    )
    con.execute(
        "CREATE TABLE concept (concept_id BIGINT, concept_name VARCHAR, domain_id VARCHAR, "
        "vocabulary_id VARCHAR, concept_class_id VARCHAR, standard_concept VARCHAR, "
        "concept_code VARCHAR); "
        "INSERT INTO concept VALUES "
        "(11, 'Asthma', 'Condition', 'SNOMED', 'Clinical Finding', 'S', 'c11'), "
        "(12, 'Fever', 'Condition', 'SNOMED', 'Clinical Finding', 'S', 'c12'), "
        "(441840, 'Clinical finding', 'Condition', 'SNOMED', 'Clinical Finding', 'S', 'c0');"
    )
    con.execute(
        "CREATE TABLE concept_ancestor (ancestor_concept_id BIGINT, descendant_concept_id BIGINT, "
        "min_levels_of_separation BIGINT); "
        "INSERT INTO concept_ancestor VALUES (11, 11, 0), (11, 12, 1), (12, 12, 0), "
        "(441840, 11, 3), (441840, 12, 4);"
    )
    con.execute(
        "CREATE TABLE condition_occurrence (person_id BIGINT, condition_concept_id BIGINT, "
        "condition_start_date DATE, condition_end_date DATE); "
        "INSERT INTO condition_occurrence VALUES "
        "(1, 12, '2020-05-20', '2020-05-21'), (1, 11, '2020-01-10', '2020-01-11'), "
        "(2, 12, '2019-11-01', '2019-11-02');"
    )
    adapter = DuckDBAdapter(con)
    ctx = ExtractionContext(dialect="duckdb", cdm_schema="main", cohort_table="cohort_rows")
    mw_analyses = [
        Demographics(),
        Concepts(domain="condition", window=Window(-365, -1), ancestors=True),
        Concepts(domain="condition", window=Window(-30, -1), ancestors=True),
        Concepts(domain="condition", window=Window(-365, -31), ancestors=False),
        Concepts(domain="condition", window=Window(-30, -1), ancestors=False),
    ]
    mw_n, mw_p = _both(monkeypatch, lambda: run_analyses(adapter, mw_analyses, ctx))
    assert mw_n[0].equals(mw_p[0])
    assert mw_n[1].equals(mw_p[1])


def test_csr_finite_and_indicators_parity() -> None:
    nat = native_module()
    assert nat is not None

    def ref_check(
        indices: NDArray[Any], data: NDArray[Any], n_cols: int
    ) -> tuple[bool, bool, NDArray[np.bool_]]:
        is_ind = np.ones(n_cols, dtype=np.bool_)
        all_ones = True
        for k, v in enumerate(data.tolist()):
            if v != 1.0:
                if not np.isfinite(v):
                    return (False, False, is_ind)
                all_ones = False
                col = int(indices[k])
                if 0 <= col < n_cols:
                    is_ind[col] = False
        return (True, all_ones, is_ind)

    for idx_dtype in (np.int32, np.int64):
        for val_dtype in (np.float32, np.float64):
            # 1. Pure binary (all stored entries == 1.0), plus an empty column 2.
            ind_bin = np.array([0, 1, 3, 0, 3], dtype=idx_dtype)
            dat_bin = np.ones(5, dtype=val_dtype)
            f, ones, mask = nat.csr_finite_and_indicators(ind_bin, dat_bin, 4)
            assert f is True and ones is True
            assert np.array_equal(mask, np.array([True, True, True, True], dtype=np.bool_))

            # 2. Mixed binary, continuous, and explicit 0.0 inside an otherwise-binary column.
            ind_mix = np.array([0, 1, 2, 0, 1, 3, 99, -1], dtype=idx_dtype)
            dat_mix = np.array([1.0, 1.0, 0.0, 1.0, 2.5, 1.0, 3.0, 4.0], dtype=val_dtype)
            rf, ro, rmask = ref_check(ind_mix, dat_mix, 5)
            gf, go, gmask = nat.csr_finite_and_indicators(ind_mix, dat_mix, 5)
            assert (gf, go) == (rf, ro) == (True, False)
            assert np.array_equal(gmask, rmask)
            expected = np.array([True, False, False, True, True], dtype=np.bool_)
            assert np.array_equal(gmask, expected)

            # 3. Non-finite values (NaN, +inf, -inf).
            for bad_val in (np.nan, np.inf, -np.inf):
                dat_bad = np.array([1.0, 1.0, bad_val, 1.0], dtype=val_dtype)
                ind_bad = np.array([0, 1, 2, 3], dtype=idx_dtype)
                bf, bo, _ = nat.csr_finite_and_indicators(ind_bad, dat_bad, 4)
                assert bf is False and bo is False

    # 4. Empty CSR values.
    ef, eo, emask = nat.csr_finite_and_indicators(
        np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64), 3
    )
    assert ef is True and eo is True
    assert np.array_equal(emask, np.array([True, True, True], dtype=np.bool_))

    with pytest.raises(ValueError, match="same length"):
        nat.csr_finite_and_indicators(
            np.array([0, 1], dtype=np.int32), np.array([1.0], dtype=np.float64), 2
        )


def _float_col(table: pa.Table, col: str) -> NDArray[np.float64]:
    return np.asarray(
        [np.nan if v is None else float(v) for v in table[col].to_pylist()],
        dtype=np.float64,
    )


def test_evaluate_binary_and_survival_batched_bootstrap_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from prognos._evaluation import evaluate
    from prognos._model import Predictions

    rng = np.random.default_rng(11)
    n_rows = 240
    persons = np.concatenate([np.arange(160), np.repeat(np.arange(160, 200), 2)]).astype(np.int64)
    risk_bin = np.concatenate([rng.beta(0.6, 8.0, 180), np.repeat(rng.beta(0.6, 8.0, 30), 2)])
    outcome_bin = (rng.random(n_rows) < risk_bin).astype(np.bool_)
    outcome_bin[0] = True
    outcome_bin[1] = False
    sex = np.where(np.arange(n_rows) % 2 == 0, "female", "male")

    bin_tbl = pa.table(
        {
            "row_id": pa.array(np.arange(n_rows), pa.int64()),
            "person_id": pa.array(persons, pa.int64()),
            "index_date": pa.array(np.zeros(n_rows, dtype="datetime64[D]"), pa.date32()),
            "outcome": pa.array(outcome_bin),
            "days_at_risk": pa.array(np.full(n_rows, 365), pa.int32()),
            "age": pa.array(rng.integers(30, 80, n_rows), pa.int16()),
            "sex": pa.array(sex).dictionary_encode(),
            "risk": pa.array(risk_bin),
        }
    )
    bin_preds = Predictions._create(
        bin_tbl,
        outcome_type="binary",  # type: ignore[arg-type]
        horizons=[365],
        label="test",
    )
    nat_bin, py_bin = _both(
        monkeypatch,
        lambda: evaluate(bin_preds, bootstrap_samples=48, seed=7, subgroups=("sex",)),
    )
    for col in ("metric", "subgroup", "horizon", "reason"):
        assert nat_bin.metrics[col].to_pylist() == py_bin.metrics[col].to_pylist()
    for col in ("value", "lower", "upper"):
        assert np.allclose(
            _float_col(nat_bin.metrics, col),
            _float_col(py_bin.metrics, col),
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        )
    assert nat_bin.calibration_curve["n"].to_pylist() == py_bin.calibration_curve["n"].to_pylist()
    for col in ("observed_risk", "lower", "upper"):
        assert np.allclose(
            _float_col(nat_bin.calibration_curve, col),
            _float_col(py_bin.calibration_curve, col),
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        )

    lp_base = rng.normal(scale=0.8, size=200)
    lp = np.concatenate([lp_base[:160], np.repeat(lp_base[160:200], 2)])
    t_event = rng.exponential(900.0 / np.exp(lp))
    t_censor = rng.uniform(50.0, 420.0, n_rows)
    day = np.minimum(np.maximum(1, np.ceil(np.minimum(t_event, t_censor))).astype(np.int64), 365)
    event = (t_event <= t_censor) & (day <= 365)
    horizons = (180, 365)
    grid = (60, 180, 365)
    surv_cols: dict[str, pa.Array] = {
        "row_id": pa.array(np.arange(n_rows), pa.int64()),
        "person_id": pa.array(persons, pa.int64()),
        "index_date": pa.array(np.zeros(n_rows, dtype="datetime64[D]"), pa.date32()),
        "outcome": pa.array(event),
        "days_at_risk": pa.array(day, pa.int32()),
        "age": pa.array(rng.integers(30, 80, n_rows), pa.int16()),
        "sex": pa.array(sex).dictionary_encode(),
    }
    for h in horizons:
        surv_cols[f"risk_{h}"] = pa.array(-np.expm1(-(h / 900.0) * np.exp(lp)))
    for g in grid:
        surv_cols[f"risk_grid_{g}"] = pa.array(-np.expm1(-(g / 900.0) * np.exp(lp)))

    surv_preds = Predictions._create(
        pa.table(surv_cols),
        outcome_type="survival",  # type: ignore[arg-type]
        horizons=horizons,
        label="test",
        grid=grid,
    )
    nat_surv, py_surv = _both(
        monkeypatch,
        lambda: evaluate(surv_preds, bootstrap_samples=48, seed=7, subgroups=("sex",)),
    )
    for col in ("metric", "subgroup", "horizon", "reason"):
        assert nat_surv.metrics[col].to_pylist() == py_surv.metrics[col].to_pylist()
    for col in ("value", "lower", "upper"):
        assert np.allclose(
            _float_col(nat_surv.metrics, col),
            _float_col(py_surv.metrics, col),
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        )
    assert (
        nat_surv.calibration_curve["horizon"].to_pylist()
        == py_surv.calibration_curve["horizon"].to_pylist()
    )
    assert nat_surv.calibration_curve["n"].to_pylist() == py_surv.calibration_curve["n"].to_pylist()
    for col in ("observed_risk", "lower", "upper"):
        assert np.allclose(
            _float_col(nat_surv.calibration_curve, col),
            _float_col(py_surv.calibration_curve, col),
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        )


def test_bootstrap_u16_u32_and_newton_large_step_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from prognos._metrics import CURVE_GRID

    nat = native_module()
    assert nat is not None

    n = 40
    risk = 1.0 / (1.0 + np.exp(-np.linspace(-5.5, 5.5, n)))
    outcome = np.zeros(n, dtype=np.bool_)
    outcome[20:] = True
    # Keep minority outcomes in both tails so heavily skewed weights stay identifiable.
    outcome[3] = True
    outcome[36] = False

    kb = BinaryKernel(risk, outcome)
    kb.metrics()
    sm = SmoothedCalibration(risk, outcome)
    kb_spec = kb._native_spec()
    sm_spec = sm._native_spec()

    c_u8 = np.ones(n, dtype=np.uint8)
    c_u8[:12] = 200
    c_u8[3] = 2
    c_u16 = np.ones(n, dtype=np.uint16)
    c_u16[28:] = 400
    c_u16[36] = 2
    c_u32 = np.ones(n, dtype=np.uint32)
    c_u32[0] = 70_000
    c_u32[3] = 5

    u8_batch = np.stack([c_u8, np.ones(n, dtype=np.uint8)])
    u16_batch = np.stack([c_u16, c_u8.astype(np.uint16)])
    u32_batch = np.stack([c_u32, c_u16.astype(np.uint32)])

    nat_batches = [
        (u8_batch, nat.binary_bootstrap_batch(u8_batch, [kb_spec], sm_spec, CURVE_GRID)),  # type: ignore[arg-type]
        (u16_batch, nat.binary_bootstrap_batch(u16_batch, [kb_spec], sm_spec, CURVE_GRID)),  # type: ignore[arg-type]
        (u32_batch, nat.binary_bootstrap_batch(u32_batch, [kb_spec], sm_spec, CURVE_GRID)),  # type: ignore[arg-type]
    ]

    # Survival batch across uint8/uint16/uint32 and extreme control linear predictors.
    rng = np.random.default_rng(17)
    lp = np.linspace(-8.0, 2.0, n)
    horizons = (180, 365)
    grid = (60, 180, 365)
    day = rng.integers(30, 366, size=n, dtype=np.int64)
    day[:5] = 365
    event = np.zeros(n, dtype=np.bool_)
    event[20:] = True
    event[3] = True
    event[36] = False
    risks = np.column_stack([-np.expm1(-(h / 600.0) * np.exp(lp)) for h in horizons])
    grid_risks = np.column_stack([-np.expm1(-(g / 600.0) * np.exp(lp)) for g in grid])

    ks = SurvivalKernel(day, event, risks, horizons, grid_risks=grid_risks, grid=grid)
    ks.metrics()
    ks_spec = ks._native_spec()
    assert ks_spec is not None

    surv_batches = [
        (u8_batch, nat.survival_bootstrap_batch(u8_batch, [ks_spec], CURVE_GRID)),
        (u16_batch, nat.survival_bootstrap_batch(u16_batch, [ks_spec], CURVE_GRID)),
        (u32_batch, nat.survival_bootstrap_batch(u32_batch, [ks_spec], CURVE_GRID)),
    ]

    monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
    for batch, (g_vals, sm_vals, c_vals) in nat_batches:
        for idx, row in enumerate(batch):
            w = row.astype(np.float64)
            py_vals, _ = kb.metrics(w)
            py_sm, py_curve, _ = sm.estimate(w)
            assert np.allclose(g_vals[0, idx], py_vals[:8], rtol=1e-10, atol=1e-10, equal_nan=True)
            assert np.allclose(sm_vals[idx], py_sm, rtol=1e-10, atol=1e-10, equal_nan=True)
            assert np.allclose(c_vals[idx], py_curve, rtol=1e-10, atol=1e-10, equal_nan=True)

    for batch, (g_list, curves) in surv_batches:
        for idx, row in enumerate(batch):
            est = ks.metrics(row.astype(np.float64))
            assert np.allclose(g_list[0][idx], est.values, rtol=1e-10, atol=1e-10, equal_nan=True)
            assert np.allclose(curves[idx], est.curves, rtol=1e-10, atol=1e-10, equal_nan=True)


def test_csr_from_parquet_matches_python_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two-pass Rust CsrStreamBuilder matches Arrow fallback across sorted/unsorted/nulls."""
    row_ids = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    all_cids = np.array([100, 200, 300], dtype=np.int64)
    binary = np.array([True, False, True], dtype=np.bool_)

    # Sorted input with binary and numeric entries across small batches.
    sorted_tbl = pa.table(
        {
            "row_id": pa.array([10, 10, 30, 30, 50], pa.int32()),
            "covariate_id": pa.array([100, 200, 100, 300, 200], pa.int64()),
            "value": pa.array([1.0, 2.5, 1.0, 1.0, -3.0], pa.float32()),
        }
    )
    sorted_path = tmp_path / "sorted.parquet"
    pq.write_table(sorted_tbl, sorted_path)
    for all_cols_known in (False, True):
        nat, py = _both(
            monkeypatch,
            lambda known=all_cols_known: csr_from_parquet(
                sorted_path,
                row_ids=row_ids,
                covariate_ids=all_cids,
                binary=binary,
                batch_rows=2,
                all_cols_known=known,
            ),
        )
        _assert_csr_equal(nat, py)

    # Unsorted multi-batch input with duplicate binary & numeric records and unknown ids.
    unsorted_tbl = pa.table(
        {
            "row_id": pa.array([50, 10, 30, 10, 30, 30, 999, 20], pa.int32()),
            "covariate_id": pa.array([200, 300, 200, 300, 100, 200, 100, 888], pa.int64()),
            "value": pa.array([1.5, 1.0, 2.0, 1.0, 1.0, 3.5, 9.0, 4.0], pa.float32()),
        }
    )
    unsorted_path = tmp_path / "unsorted.parquet"
    pq.write_table(unsorted_tbl, unsorted_path, row_group_size=3)
    sub_cids = np.array([100, 200], dtype=np.int64)
    sub_bin = np.array([True, False], dtype=np.bool_)
    nat_sub, py_sub = _both(
        monkeypatch,
        lambda: csr_from_parquet(
            unsorted_path,
            row_ids=row_ids,
            covariate_ids=sub_cids,
            binary=sub_bin,
            batch_rows=3,
            all_cols_known=False,
        ),
    )
    _assert_csr_equal(nat_sub, py_sub)

    # Known subset of all columns present in file.
    only_known_tbl = pa.table(
        {
            "row_id": pa.array([50, 10, 30, 10, 30], pa.int32()),
            "covariate_id": pa.array([200, 100, 200, 100, 200], pa.int64()),
            "value": pa.array([1.5, 1.0, 2.0, 1.0, 3.5], pa.float32()),
        }
    )
    known_path = tmp_path / "known.parquet"
    pq.write_table(only_known_tbl, known_path)
    nat_k, py_k = _both(
        monkeypatch,
        lambda: csr_from_parquet(
            known_path,
            row_ids=row_ids,
            covariate_ids=all_cids,
            binary=binary,
            batch_rows=2,
            all_cols_known=True,
        ),
    )
    _assert_csr_equal(nat_k, py_k)

    # Values containing null safely fall back to Arrow/Python handling without raising.
    null_tbl = pa.table(
        {
            "row_id": pa.array([10, 20, 30], pa.int32()),
            "covariate_id": pa.array([100, 200, 300], pa.int64()),
            "value": pa.array([1.0, None, 2.0], pa.float32()),
        }
    )
    null_path = tmp_path / "nulls.parquet"
    pq.write_table(null_tbl, null_path)
    nat_null, py_null = _both(
        monkeypatch,
        lambda: csr_from_parquet(
            null_path,
            row_ids=row_ids,
            covariate_ids=all_cids,
            binary=binary,
            batch_rows=2,
        ),
    )
    _assert_csr_equal(nat_null, py_null)

    # Empty parquet returns zero-nnz CSR cleanly.
    empty_path = tmp_path / "empty.parquet"
    pq.write_table(
        pa.table(
            {
                "row_id": pa.array([], pa.int32()),
                "covariate_id": pa.array([], pa.int64()),
                "value": pa.array([], pa.float32()),
            }
        ),
        empty_path,
    )
    nat_e, py_e = _both(
        monkeypatch,
        lambda: csr_from_parquet(empty_path, row_ids=row_ids, covariate_ids=all_cids),
    )
    _assert_csr_equal(nat_e, py_e)
    assert nat_e.nnz == 0

    # CsrStreamBuilder handles differing pass-1 and pass-2 batch boundaries in monotone mode.
    nat_mod = native_module()
    assert nat_mod is not None
    r_s = np.array([10, 10, 30, 30, 50], dtype=np.int32)
    c_s = np.array([100, 200, 100, 300, 200], dtype=np.int64)
    v_s = np.array([1.0, 2.5, 1.0, 1.0, -3.0], dtype=np.float32)
    builder = nat_mod.CsrStreamBuilder(row_ids, all_cids, binary, True)
    builder.count_batch(r_s[:3], c_s[:3])
    builder.count_batch(r_s[3:], c_s[3:])
    assert builder.prepare_fill() == 5
    builder.fill_batch(r_s[:2], c_s[:2], v_s[:2])
    builder.fill_batch(r_s[2:4], c_s[2:4], v_s[2:4])
    builder.fill_batch(r_s[4:], c_s[4:], v_s[4:])
    ip, ix, dt = builder.finish()
    streamed = canonical_csr(ip, ix, dt, (5, 3))
    expected = csr_from_table(sorted_tbl, row_ids=row_ids, covariate_ids=all_cids, binary=binary)
    _assert_csr_equal(streamed, expected)


def test_covariate_summary_accumulator_and_events_parity(
    cdm: pg.CdmDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streaming CovariateSummaryAccumulator matches CSR summary incl. duplicates & Events."""
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
    nat = native_module()
    assert nat is not None
    row_ids = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    outcome = np.array([True, False, True, False, True], dtype=np.bool_)
    cov_ids = np.array([11, 22, 33], dtype=np.int64)
    is_bin = np.array([True, False, False], dtype=np.bool_)

    # Sorted stream with duplicate entries (including split across two update_batch calls).
    tbl = pa.table(
        {
            "row_id": pa.array([0, 0, 0, 1, 2, 2, 4], pa.int32()),
            "covariate_id": pa.array([11, 22, 22, 33, 11, 33, 22], pa.int64()),
            "value": pa.array([1.0, 2.0, 3.5, -1.0, 1.0, 4.0, 1.25], pa.float32()),
        }
    )
    csr = csr_from_table(tbl, row_ids=row_ids, covariate_ids=cov_ids, binary=is_bin)
    expected = nat.covariate_summary_csr(
        csr.indptr, csr.indices, csr.data, outcome, is_bin, len(cov_ids)
    )

    acc = nat.CovariateSummaryAccumulator(row_ids, outcome, cov_ids, is_bin)
    r_np = np.asarray(tbl.column("row_id").to_numpy(), dtype=np.int32)
    c_np = np.asarray(tbl.column("covariate_id").to_numpy(), dtype=np.int64)
    v_np = np.asarray(tbl.column("value").to_numpy(), dtype=np.float32)
    # Split right inside the duplicate (0, 22) pair.
    assert acc.update_batch(r_np[:2], c_np[:2], v_np[:2]) is True
    assert acc.update_batch(r_np[2:5], c_np[2:5], v_np[2:5]) is True
    assert acc.update_batch(r_np[5:], c_np[5:], v_np[5:]) is True
    got = acc.finish()
    assert got is not None
    for a, b in zip(got, expected, strict=True):
        assert np.allclose(a, b, rtol=1e-12, atol=1e-12)

    # Unsorted batch cleanly aborts accumulator so caller falls back to CSR.
    bad_acc = nat.CovariateSummaryAccumulator(row_ids, outcome, cov_ids, is_bin)
    assert (
        bad_acc.update_batch(
            np.array([2, 0], dtype=np.int32),
            np.array([11, 11], dtype=np.int64),
            np.array([1.0, 1.0], dtype=np.float32),
        )
        is False
    )
    assert bad_acc.finish() is None

    # End-to-end Events + ConceptCounts extraction forced through disk-backed streaming summary.
    import prognos._db.covariates as cov_sql

    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        first_entry_only=False,
        min_prior_observation=0,
        prior_outcome_lookback=99999,
        incomplete_follow_up="drop_non_outcomes",
    )
    covariates = Covariates(
        (
            Demographics(),
            Events(domains=["condition"], window=Window(-365, -1)),
            ConceptCounts(domain="drug", window=Window(-365, -1)),
        )
    )
    monkeypatch.setattr(cov_sql, "_SPILL_ROWS", 1)
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
    disk_data = pg.extract(problem, cdm, covariates=covariates)
    assert disk_data.covariate_data._path is not None
    sum_native = _covariate_summary(disk_data)
    del disk_data

    monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
    py_data = pg.extract(problem, cdm, covariates=covariates)
    sum_py = _covariate_summary(py_data)
    assert sum_native.equals(sum_py)


def test_client_side_ancestor_expansion_matches_sql_fallback(
    cdm: pg.CdmDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Client-side Rust ancestor expansion matches pure-SQL expansion across configurations."""
    specs = [
        (
            Covariates((Concepts(domain="condition", ancestors=True, window=Window(-365, -1)),)),
            (),
            True,
        ),
        (
            Covariates(
                (
                    Concepts(domain="condition", ancestors=True, window=Window(-365, -1)),
                    Concepts(domain="condition", ancestors=True, window=Window(-30, -1)),
                    Concepts(domain="condition", ancestors=True, window=Window(-90, 0)),
                )
            ),
            (),
            True,
        ),
        (
            Covariates(
                (Concepts(domain="drug", ancestors=True, eras=True, window=Window(-365, -1)),)
            ),
            (),
            True,
        ),
        (
            Covariates(
                (Concepts(domain="condition", ancestors=True, eras=True, window=Window(-365, -1)),)
            ),
            (),
            True,
        ),
        (
            Covariates(
                (Concepts(domain="condition", ancestors=True, window=Window(-365, -1)),),
                exclude_concepts=(192671,),
                exclude_descendants=True,
            ),
            (192671,),
            True,
        ),
        (
            Covariates(
                (Concepts(domain="drug", ancestors=True, eras=True, window=Window(-365, -1)),),
                exclude_concepts=(1118084,),
                exclude_descendants=False,
            ),
            (1118084,),
            False,
        ),
    ]
    for covs, _excl, _desc in specs:
        nat_data, py_data = _both(
            monkeypatch,
            lambda c=covs: pg.extract(PROBLEM, cdm, covariates=c),
        )
        assert nat_data.population.equals(py_data.population)
        assert nat_data.covariate_data.reference.equals(py_data.covariate_data.reference)
        assert nat_data.covariate_data.to_arrow().equals(py_data.covariate_data.to_arrow())


def test_prepare_csr_dense_zeros_as_float32(monkeypatch: pytest.MonkeyPatch) -> None:
    """prepare_csr_dense_zeros(..., as_float32=True) returns float32 matching float64 cast."""
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
    nat = native_module()
    assert nat is not None
    indptr = np.array([0, 2, 3, 5], dtype=np.int32)
    indices = np.array([0, 1, 2, 0, 2], dtype=np.int32)
    data = np.array([1.0, 0.0, 3.25, 0.0, -2.5], dtype=np.float64)
    dense_cols = np.array([1, 2], dtype=np.int64)
    drop_zero = np.array([True, False, True], dtype=np.bool_)

    for fill_val in (-1.5, float("nan")):
        p64, x64, d64 = nat.prepare_csr_dense_zeros(
            indptr, indices, data, dense_cols, drop_zero, 3, fill_value=fill_val, as_float32=False
        )
        p32, x32, d32 = nat.prepare_csr_dense_zeros(
            indptr, indices, data, dense_cols, drop_zero, 3, fill_value=fill_val, as_float32=True
        )
        assert d32.dtype == np.float32
        assert d64.dtype == np.float64
        assert np.array_equal(p32, p64)
        assert np.array_equal(x32, x64)
        assert np.allclose(d32, d64.astype(np.float32), atol=0.0, rtol=0.0, equal_nan=True)


def test_native_csr_float32_kernels_and_stream_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native f32 CSR kernels and builders match f64 paths and Python fallbacks."""
    from scipy.sparse import csc_matrix

    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
    nat = native_module()
    assert nat is not None

    rng = np.random.default_rng(123)
    dense = rng.normal(loc=0.5, scale=1.5, size=(120, 24))
    dense[np.abs(dense) < 0.8] = 0.0
    m64 = csr_matrix(dense, dtype=np.float64)
    m64.sort_indices()
    m64.has_canonical_format = True
    m32 = csr_matrix((m64.data.astype(np.float32), m64.indices, m64.indptr), shape=m64.shape)
    m32.has_canonical_format = True

    keep = np.array([1, 4, 11, 18, 22], dtype=np.int64)
    fp64, fi64, fd64 = nat.filter_csr_columns(m64.indptr, m64.indices, m64.data, keep, 24)
    fp32, fi32, fd32 = nat.filter_csr_columns(m32.indptr, m32.indices, m32.data, keep, 24)
    assert fd32.dtype == np.float32
    assert np.array_equal(fp32, fp64)
    assert np.array_equal(fi32, fi64)
    assert np.allclose(fd32, fd64.astype(np.float32), atol=0.0, rtol=0.0)

    pos = np.array([119, 0, 17, 17, 63], dtype=np.int64)
    tp64, ti64, td64 = nat.take_csr_rows(m64.indptr, m64.indices, m64.data, pos)
    tp32, ti32, td32 = nat.take_csr_rows(m32.indptr, m32.indices, m32.data, pos)
    assert td32.dtype == np.float32
    assert np.array_equal(tp32, tp64)
    assert np.array_equal(ti32, ti64)
    assert np.allclose(td32, td64.astype(np.float32), atol=0.0, rtol=0.0)

    scale = np.linspace(0.5, 3.0, 24, dtype=np.float64)
    sd64 = nat.scale_csr_data(m64.indices, m64.data, scale)
    sd32 = nat.scale_csr_data(m32.indices, m32.data, scale)
    assert sd64.dtype == np.float64
    assert sd32.dtype == np.float32
    assert np.allclose(sd32, sd64, atol=1e-5, rtol=1e-5)

    max64 = nat.normalize_max_csr(m64.indices, m64.data, 24)
    max32 = nat.normalize_max_csr(m32.indices, m32.data, 24)
    assert np.allclose(max32, max64, atol=1e-6, rtol=1e-6)

    outcome = (rng.random(120) < 0.3).astype(np.bool_)
    is_bin = np.array([i % 3 == 0 for i in range(24)], dtype=np.bool_)
    sum64 = nat.covariate_summary_csr(m64.indptr, m64.indices, m64.data, outcome, is_bin, 24)
    sum32 = nat.covariate_summary_csr(m32.indptr, m32.indices, m32.data, outcome, is_bin, 24)
    for arr32, arr64 in zip(sum32, sum64, strict=True):
        assert np.allclose(arr32, arr64, atol=1e-4, rtol=1e-5)

    inv_order = rng.permutation(120).astype(np.int32)
    cp64, ci64, cd64 = nat.csr_to_csc_chunk(m64.indptr, m64.indices, m64.data, 3, 19, inv_order)
    cp32, ci32, cd32 = nat.csr_to_csc_chunk(m32.indptr, m32.indices, m32.data, 3, 19, inv_order)
    got64 = csc_matrix((cd64, ci64, cp64), shape=(120, 16))
    got32 = csc_matrix((cd32, ci32, cp32), shape=(120, 16))
    assert np.array_equal(got32.indptr, got64.indptr)
    assert np.array_equal(got32.indices, got64.indices)
    assert np.allclose(got32.data, got64.data, atol=1e-6, rtol=1e-6)

    # build_csr_from_chunks + CsrStreamBuilder + csr_from_table/parquet float32 parity
    row_ids = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    cov_ids = np.array([100, 200, 300], dtype=np.int64)
    binary = np.array([True, False, True], dtype=np.bool_)
    tbl = pa.table(
        {
            "row_id": pa.array([50, 10, 30, 10, 30, 30, 999, 20], pa.int32()),
            "covariate_id": pa.array([200, 300, 200, 300, 100, 200, 100, 888], pa.int64()),
            "value": pa.array([1.5, 1.0, 2.0, 1.0, 1.0, 3.5, 9.0, 4.0], pa.float64()),
        }
    )
    pq_path = tmp_path / "f32_stream.parquet"
    pq.write_table(tbl, pq_path, row_group_size=3)

    nat_t, py_t = _both(
        monkeypatch,
        lambda: csr_from_table(
            tbl, row_ids=row_ids, covariate_ids=cov_ids, binary=binary, dtype="float32"
        ),
    )
    ref_t = csr_from_table(
        tbl, row_ids=row_ids, covariate_ids=cov_ids, binary=binary, dtype="float64"
    )
    assert nat_t.data.dtype == np.float32 and py_t.data.dtype == np.float32
    _assert_csr_equal(nat_t, py_t)
    assert np.allclose(nat_t.toarray(), ref_t.toarray().astype(np.float32))

    nat_p, py_p = _both(
        monkeypatch,
        lambda: csr_from_parquet(
            pq_path,
            row_ids=row_ids,
            covariate_ids=cov_ids,
            binary=binary,
            batch_rows=3,
            dtype="float32",
        ),
    )
    assert nat_p.data.dtype == np.float32 and py_p.data.dtype == np.float32
    _assert_csr_equal(nat_p, py_p)
    assert np.allclose(nat_p.toarray(), ref_t.toarray().astype(np.float32))

    builder = nat.CsrStreamBuilder(row_ids, cov_ids, binary, False, as_float32=True)
    r_np = tbl.column("row_id").to_numpy(zero_copy_only=False).astype(np.int64)
    c_np = tbl.column("covariate_id").to_numpy(zero_copy_only=False).astype(np.int64)
    v_np = tbl.column("value").to_numpy(zero_copy_only=False).astype(np.float64)
    builder.count_batch(r_np, c_np)
    builder.prepare_fill()
    builder.fill_batch(r_np, c_np, v_np)
    bp, bi, bd = builder.finish()
    assert bd.dtype == np.float32
    assert np.array_equal(bp, nat_p.indptr)
    assert np.array_equal(bi, nat_p.indices)
    assert np.allclose(bd, nat_p.data)


def test_present_counts_accumulator_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """PresentCountsAccumulator matches _present_counts across small, >100k, and unsorted inputs."""
    from prognos._backends.steps import _present_counts

    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
    nat = native_module()
    assert nat is not None

    row_ids = np.array([10, 20, 30, 40], dtype=np.int64)
    cov_ids = np.array([100, 200, 300, 400], dtype=np.int64)
    is_binary = np.array([True, False, False, True], dtype=np.bool_)
    mmz = np.array([True, True, False, True], dtype=np.bool_)
    abs_unk = ~mmz
    ref = _make_reference(
        cov_ids.tolist(), is_binary=is_binary.tolist(), missing_means_zero=mmz.tolist()
    )

    # Sorted across 2 batches including binary dupes, numeric cancel (2.0 + -2.0 = 0),
    # stored 0.0 on absence_is_unknown, unknown ids, and cross-batch duplicate boundary.
    b1_r = np.array([5, 10, 10, 20, 20, 20], dtype=np.int64)
    b1_c = np.array([100, 100, 100, 200, 200, 300], dtype=np.int64)
    b1_v = np.array([1.0, 1.0, 1.0, 2.0, -2.0, 0.0], dtype=np.float32)

    b2_r = np.array([20, 30, 30, 40, 40], dtype=np.int64)
    b2_c = np.array([300, 200, 999, 200, 400], dtype=np.int64)
    b2_v = np.array([0.0, 1.5, 9.0, 0.0, 0.0], dtype=np.float32)

    acc = nat.PresentCountsAccumulator(row_ids, cov_ids, is_binary, abs_unk)
    assert acc.update_batch(b1_r, b1_c, b1_v) is True
    assert acc.update_batch(b2_r, b2_c, b2_v) is True
    got = acc.finish()
    assert got is not None

    tbl = pa.table(
        {
            "row_id": pa.array(np.concatenate([b1_r, b2_r]), pa.int64()),
            "covariate_id": pa.array(np.concatenate([b1_c, b2_c]), pa.int64()),
            "value": pa.array(np.concatenate([b1_v, b2_v]), pa.float64()),
        }
    )
    mat = csr_from_table(tbl, row_ids=row_ids, covariate_ids=cov_ids, binary=is_binary)
    expected = _present_counts(Features.from_csr(mat, ref, row_ids=row_ids))
    assert np.array_equal(got, expected)

    # Large >100_000 parallel multi-batch parity
    n_rows = 45_000
    big_rows = np.arange(n_rows, dtype=np.int64)
    big_covs = np.array([1, 2, 3, 4], dtype=np.int64)
    big_bin = np.array([True, False, False, False], dtype=np.bool_)
    big_mmz = np.array([True, True, False, False], dtype=np.bool_)
    big_ref = _make_reference(
        big_covs.tolist(), is_binary=big_bin.tolist(), missing_means_zero=big_mmz.tolist()
    )

    rec_r = np.repeat(big_rows, 3)  # 135_000 records
    rec_c = np.tile(np.array([1, 2, 3], dtype=np.int64), n_rows)
    rec_v = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), n_rows)
    # Every 5th row gets a non-zero on cov 2 and cov 4 inserted cleanly in row order:
    extra_r = np.arange(0, n_rows, 5, dtype=np.int64)
    all_r = np.concatenate([rec_r, extra_r])
    all_c = np.concatenate([rec_c, np.full(extra_r.size, 4, dtype=np.int64)])
    all_v = np.concatenate([rec_v, np.ones(extra_r.size, dtype=np.float32)])
    order = np.lexsort((all_c, all_r))
    all_r, all_c, all_v = all_r[order], all_c[order], all_v[order]

    big_acc = nat.PresentCountsAccumulator(big_rows, big_covs, big_bin, ~big_mmz)
    for start in range(0, all_r.size, 45_000):
        stop = min(all_r.size, start + 45_000)
        assert big_acc.update_batch(all_r[start:stop], all_c[start:stop], all_v[start:stop]) is True
    big_got = big_acc.finish()
    assert big_got is not None
    big_mat = csr_from_table(
        pa.table({"row_id": all_r, "covariate_id": all_c, "value": all_v.astype(np.float64)}),
        row_ids=big_rows,
        covariate_ids=big_covs,
        binary=big_bin,
    )
    big_expected = _present_counts(Features.from_csr(big_mat, big_ref, row_ids=big_rows))
    assert np.array_equal(big_got, big_expected)

    # Unsorted inputs fail cleanly
    bad1 = nat.PresentCountsAccumulator(row_ids, cov_ids, is_binary, abs_unk)
    ok_bad = bad1.update_batch(
        np.array([20, 10], dtype=np.int64),
        np.array([100, 100], dtype=np.int64),
        np.array([1.0, 1.0], dtype=np.float32),
    )
    assert ok_bad is False or bad1.finish() is None

    bad2 = nat.PresentCountsAccumulator(row_ids, cov_ids, is_binary, abs_unk)
    assert bad2.update_batch(
        np.array([30], dtype=np.int64),
        np.array([100], dtype=np.int64),
        np.array([1.0], dtype=np.float32),
    )
    ok_bad2 = bad2.update_batch(
        np.array([10], dtype=np.int64),
        np.array([100], dtype=np.int64),
        np.array([1.0], dtype=np.float32),
    )
    assert ok_bad2 is False or bad2.finish() is None


def test_disk_backed_fit_save_load_predict_parity(
    cdm: pg.CdmDatabase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disk-backed extraction + fit/save/load/predict matches in-memory across model families."""
    import prognos._db.covariates as cov_sql

    pytest.importorskip("cyclops")
    pytest.importorskip("xgboost")

    covs = Covariates(
        (
            Demographics(),
            Concepts(domain="condition", window=Window(-365, -1)),
            Concepts(domain="drug", window=Window(-365, -1)),
        )
    )
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
    in_mem = pg.extract(PROBLEM, cdm, covariates=covs)
    assert in_mem.covariate_data._table is not None

    monkeypatch.setattr(cov_sql, "_SPILL_ROWS", 1)
    spilled = pg.extract(PROBLEM, cdm, covariates=covs)
    assert spilled.covariate_data._path is not None

    split_spec = pg.Split(test_fraction=0.25, folds=3)
    part_mem = pg.split(in_mem, split_spec, seed=11)
    part_disk = pg.split(spilled, split_spec, seed=11)

    specs: list[Any] = [
        pg.LogisticRegression(penalty="ridge", variance=1.0),
        pg.CoxRegression(penalty="ridge", variance=1.0),
        pg.XGBoost(n_trees=15, max_depth=3, early_stopping_rounds=5),
    ]
    for idx, spec in enumerate(specs):
        m_mem = pg.fit(spec, in_mem, part_mem, seed=11)
        m_disk = pg.fit(spec, spilled, part_disk, seed=11)
        risk_col = "risk_365" if isinstance(spec, pg.CoxRegression) else "risk"

        r_mem = np.asarray(
            pg.predict(m_mem, in_mem, rows=part_mem.test).to_arrow().column(risk_col),
            dtype=np.float64,
        )
        r_disk = np.asarray(
            pg.predict(m_disk, spilled, rows=part_disk.test).to_arrow().column(risk_col),
            dtype=np.float64,
        )
        assert np.allclose(r_disk, r_mem, rtol=1e-10, atol=1e-10)

        saved_dir = tmp_path / f"model_{idx}"
        m_disk.save(saved_dir)
        loaded = pg.Model.load(saved_dir)
        r_loaded = np.asarray(
            pg.predict(loaded, spilled, rows=part_disk.test).to_arrow().column(risk_col),
            dtype=np.float64,
        )
        assert np.allclose(r_loaded, r_mem, rtol=1e-10, atol=1e-10)

        r_new_mem = np.asarray(pg.predict(m_mem, cdm).to_arrow().column(risk_col), dtype=np.float64)
        r_new_loaded = np.asarray(
            pg.predict(loaded, cdm).to_arrow().column(risk_col), dtype=np.float64
        )
        assert np.allclose(r_new_loaded, r_new_mem, rtol=1e-10, atol=1e-10)


def test_csr_stream_builder_parallel_run_length_parity(tmp_path: Path) -> None:
    """CsrStreamBuilder parallel count_batch/fill_batch matches csr_from_table on large n_rows."""
    import pyarrow.parquet as pq

    from prognos._engine.csr import csr_from_parquet, csr_from_table

    rng = np.random.default_rng(123)
    # Exceed PARALLEL_THRESHOLD (100k) and SEG_SIZE (262_144) so parallel run-length counting runs,
    # with large n_rows (500k) so O(n_rows) per-batch allocations would blow up if reintroduced.
    n_total_rows = 500_000
    n_entries = 600_000
    n_cols = 500

    for sorted_order in (True, False):
        raw_rows = rng.integers(0, n_total_rows, size=n_entries, dtype=np.int32)
        raw_cols = rng.integers(1, n_cols + 1, size=n_entries, dtype=np.int64)
        if sorted_order:
            order = np.lexsort((raw_cols, raw_rows))
            raw_rows = raw_rows[order]
            raw_cols = raw_cols[order]
        raw_vals = np.where((raw_cols % 10) == 0, rng.uniform(0.5, 2.0, size=n_entries), 1.0)
        tbl = pa.table(
            {
                "row_id": pa.array(raw_rows, type=pa.int32()),
                "covariate_id": pa.array(raw_cols, type=pa.int64()),
                "value": pa.array(raw_vals, type=pa.float64()),
            }
        )
        pq_path = tmp_path / f"stream_{'sorted' if sorted_order else 'unsorted'}.parquet"
        pq.write_table(tbl, pq_path)

        # Subset rows (skipping every 3rd row) and subset columns (skipping every 5th col)
        sel_rows = np.arange(0, n_total_rows, dtype=np.int64)
        sel_rows = sel_rows[(sel_rows % 3) != 0]
        sel_cols = np.arange(1, n_cols + 1, dtype=np.int64)
        sel_cols = sel_cols[(sel_cols % 5) != 0]
        binary = (sel_cols % 10) != 0

        got = csr_from_parquet(
            pq_path,
            row_ids=sel_rows,
            covariate_ids=sel_cols,
            binary=binary,
            batch_rows=300_000,
            all_cols_known=False,
            dtype="float32",
        )
        ref = csr_from_table(
            tbl,
            row_ids=sel_rows,
            covariate_ids=sel_cols,
            binary=binary,
            all_cols_known=False,
            dtype="float32",
        )
        assert got.shape == ref.shape
        assert np.array_equal(got.indptr, ref.indptr)
        assert np.array_equal(got.indices, ref.indices)
        assert np.allclose(got.data, ref.data, rtol=1e-6, atol=1e-6)


def test_concordance_native_builder_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native parallel linear-radix _Concordance builder matches pure-Python identically."""
    from prognos._metrics import _Concordance

    rng = np.random.default_rng(2025)
    cases = [
        # Heavy ties in both day and risk
        (
            rng.integers(1, 30, size=600, dtype=np.int64),
            rng.random(600) < 0.35,
            np.round(rng.random(600), 1),
            25,
        ),
        # Continuous risks & large day span (> 262_144 triggers sort fallback)
        (
            rng.integers(1, 400_000, size=400, dtype=np.int64),
            rng.random(400) < 0.25,
            rng.random(400),
            300_000,
        ),
        # No events before horizon
        (
            np.full(50, 100, dtype=np.int64),
            np.zeros(50, dtype=np.bool_),
            rng.random(50),
            50,
        ),
        # Single key
        (
            np.full(40, 10, dtype=np.int64),
            np.ones(40, dtype=np.bool_),
            rng.random(40),
            10,
        ),
    ]
    for day, event, risk, last in cases:
        nat, py = _both(
            monkeypatch, lambda d=day, e=event, r=risk, h=last: _Concordance(d, e, r, h)
        )
        assert nat._n_keys == py._n_keys
        assert np.array_equal(nat._events, py._events)
        w = rng.integers(0, 4, size=day.size).astype(np.float64)
        lo_nat, la_nat = nat.sums(w)
        lo_py, la_py = py.sums(w)
        assert np.allclose(lo_nat, lo_py, rtol=1e-13, atol=1e-13)
        assert np.allclose(la_nat, la_py, rtol=1e-13, atol=1e-13)


def test_pcg64_bootstrap_and_tiled_ibs_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Full-core Rust PCG64 bootstrap + fused log_loss + tiled IBS matches Python & legacy batch."""
    import prognos as pg
    import prognos._evaluation as eval_mod
    from prognos._model import Predictions

    rng = np.random.default_rng(77)
    n = 400
    # Include multi-row persons, ties, subgroups, and null subgroup values
    person_id = rng.integers(1, 260, size=n, dtype=np.int64)
    risk = np.clip(np.round(rng.beta(1.5, 6.0, size=n), 3), 1e-4, 1 - 1e-4)
    outcome = (rng.random(n) < risk).astype(np.int64)
    sex = pa.array(
        [None if i % 25 == 0 else ("female" if i % 2 == 0 else "male") for i in range(n)],
        type=pa.string(),
    )
    age = pa.array(rng.integers(25, 85, size=n).astype(np.float64), type=pa.float64())

    bin_tbl = pa.table(
        {
            "row_id": pa.array(np.arange(1, n + 1, dtype=np.int64)),
            "person_id": pa.array(person_id, pa.int64()),
            "index_date": pa.array(np.full(n, 18000, dtype=np.int32), type=pa.date32()),
            "outcome": pa.array(outcome, pa.int64()),
            "days_at_risk": pa.array(np.full(n, 365, dtype=np.int64)),
            "risk": pa.array(risk, pa.float64()),
            "age": age,
            "sex": sex,
        }
    )
    bin_preds = Predictions._create(bin_tbl, outcome_type="binary", horizons=(365,), label="test")

    horizons = (180, 365)
    grid = (60, 120, 180, 240, 300, 365)
    lam = rng.gamma(1.5, 0.001, size=n)
    t_ev = rng.exponential(1.0 / lam)
    t_cn = rng.uniform(50, 500, size=n)
    day = np.maximum(1, np.floor(np.minimum(t_ev, t_cn))).astype(np.int64)
    ev = (t_ev <= t_cn).astype(np.int64)
    surv_cols: dict[str, pa.Array] = {
        "row_id": pa.array(np.arange(1, n + 1, dtype=np.int64)),
        "person_id": pa.array(person_id, pa.int64()),
        "index_date": pa.array(np.full(n, 18000, dtype=np.int32), type=pa.date32()),
        "outcome": pa.array(ev, pa.int64()),
        "days_at_risk": pa.array(day, pa.int64()),
        "age": age,
        "sex": sex,
    }
    for h in horizons:
        surv_cols[f"risk_{h}"] = pa.array(
            np.clip(1.0 - np.exp(-lam * h), 1e-4, 1 - 1e-4), pa.float64()
        )
    for g in grid:
        surv_cols[f"risk_grid_{g}"] = pa.array(
            np.clip(1.0 - np.exp(-lam * g), 1e-4, 1 - 1e-4), pa.float64()
        )
    surv_preds = Predictions._create(
        pa.table(surv_cols), outcome_type="survival", label="test", horizons=horizons, grid=grid
    )

    def assert_eval_close(a: pg.Evaluation, b: pg.Evaluation) -> None:
        assert len(a._values) == len(b._values)
        for va, vb in zip(a._values, b._values, strict=True):
            assert (va.metric, va.horizon, va.subgroup) == (vb.metric, vb.horizon, vb.subgroup)
            for field in ("value", "lower", "upper"):
                xa, xb = getattr(va, field), getattr(vb, field)
                if xa is None or xb is None:
                    assert xa is xb
                else:
                    assert abs(xa - xb) < 1e-10, f"{va.metric} {field}: {xa} vs {xb}"

    for preds in (bin_preds, surv_preds):
        for detail in ("full", "metrics_only"):
            ev_pcg = pg.evaluate(
                preds,
                bootstrap_samples=35,
                subgroups=("sex", "age_group"),
                detail=detail,
                seed=19,
            )
            with monkeypatch.context() as mp:
                mp.setattr(eval_mod, "_pcg64_states", lambda _streams: None)
                ev_legacy = pg.evaluate(
                    preds,
                    bootstrap_samples=35,
                    subgroups=("sex", "age_group"),
                    detail=detail,
                    seed=19,
                )
            assert_eval_close(ev_pcg, ev_legacy)
            ev_nat, ev_py = _both(
                monkeypatch,
                lambda p=preds, d=detail: pg.evaluate(
                    p, bootstrap_samples=35, subgroups=("sex", "age_group"), detail=d, seed=19
                ),
            )
            assert_eval_close(ev_nat, ev_py)
            for tier_env in ("avx2", "scalar"):
                with monkeypatch.context() as mp:
                    mp.setenv("PROGNOS_SIMD", tier_env)
                    ev_tier = pg.evaluate(
                        preds,
                        bootstrap_samples=35,
                        subgroups=("sex", "age_group"),
                        detail=detail,
                        seed=19,
                    )
                assert_eval_close(ev_tier, ev_py)


def test_parallel_csr_table_stream_and_parquet_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Parallel histogram/atomic Pass 1, 64-bucket unsorted scatter, zero-malloc canonicalize,
    and zero-PyArrow parquet_build_csr match pure Python bit-for-bit across all regimes."""
    rng = np.random.default_rng(2026)

    # 1) Unsorted COO > PARALLEL_THRESHOLD (150k recs) with duplicates (binary + continuous),
    # explicit zeros, dropped rows/cols, and realistic 64-bit OMOP covariate IDs -> exercises
    # local u32 histogram, 64-bucket parallel scatter, and parallel compaction canonicalize.
    n_rows = 3_000
    n_cols = 400
    n_rec = 150_000
    row_ids = (np.arange(n_rows, dtype=np.int64) * 3 + 10)[rng.permutation(n_rows)]
    cov_ids = rng.choice(50_000, size=n_cols, replace=False).astype(np.int64) * 1000 + 210
    binary = rng.random(n_cols) < 0.5

    r_idx = rng.integers(0, n_rows + 50, size=n_rec)
    raw_r = np.where(r_idx < n_rows, row_ids[np.minimum(r_idx, n_rows - 1)], -999_999).astype(
        np.int64
    )
    c_idx = rng.integers(0, n_cols + 20, size=n_rec)
    raw_c = np.where(c_idx < n_cols, cov_ids[np.minimum(c_idx, n_cols - 1)], -888_888).astype(
        np.int64
    )
    raw_v = rng.choice(np.array([0.0, 0.0, 1.0, 2.5, -1.25], dtype=np.float32), size=n_rec)

    chunk_sz = 30_000
    tbl_unsorted = pa.table(
        {
            "row_id": pa.chunked_array(
                [pa.array(raw_r[i : i + chunk_sz], pa.int64()) for i in range(0, n_rec, chunk_sz)]
            ),
            "covariate_id": pa.chunked_array(
                [pa.array(raw_c[i : i + chunk_sz], pa.int64()) for i in range(0, n_rec, chunk_sz)]
            ),
            "value": pa.chunked_array(
                [pa.array(raw_v[i : i + chunk_sz], pa.float32()) for i in range(0, n_rec, chunk_sz)]
            ),
        }
    )
    pq_unsorted = tmp_path / "unsorted.parquet"
    pq.write_table(tbl_unsorted, pq_unsorted, row_group_size=25_000)

    # Row-monotone (with unsorted cols and duplicates)
    order_r = np.argsort(
        np.where(r_idx < n_rows, r_idx, n_rows),
        kind="stable",
    )
    tbl_rowmono = pa.table(
        {
            "row_id": pa.array(raw_r[order_r], pa.int64()),
            "covariate_id": pa.array(raw_c[order_r], pa.int64()),
            "value": pa.array(raw_v[order_r], pa.float32()),
        }
    )
    pq_rowmono = tmp_path / "rowmono.parquet"
    pq.write_table(tbl_rowmono, pq_rowmono, row_group_size=25_000)

    for dtype in ("float32", "float64"):
        for tbl, pq_path in ((tbl_unsorted, pq_unsorted), (tbl_rowmono, pq_rowmono)):
            nat_t, py_t = _both(
                monkeypatch,
                lambda t=tbl, dt=dtype: csr_from_table(
                    t,
                    row_ids=row_ids,
                    covariate_ids=cov_ids,
                    binary=binary,
                    all_cols_known=False,
                    dtype=dt,
                ),
            )
            _assert_csr_equal(nat_t, py_t)
            assert nat_t.dtype == np.dtype(dtype)

            # Fast zero-PyArrow parquet_build_csr path
            nat_p, py_p = _both(
                monkeypatch,
                lambda p=pq_path, dt=dtype: csr_from_parquet(
                    p,
                    row_ids=row_ids,
                    covariate_ids=cov_ids,
                    binary=binary,
                    batch_rows=35_000,
                    all_cols_known=False,
                    dtype=dt,
                ),
            )
            _assert_csr_equal(nat_p, py_p)
            _assert_csr_equal(nat_p, nat_t)

            # Also verify CsrStreamBuilder fallback path explicitly by bypassing parquet_build_csr
            native = native_module()
            assert native is not None
            with monkeypatch.context() as mp:
                mp.setattr(native, "parquet_build_csr", lambda *a, **kw: None)
                stream_p = csr_from_parquet(
                    pq_path,
                    row_ids=row_ids,
                    covariate_ids=cov_ids,
                    binary=binary,
                    batch_rows=35_000,
                    all_cols_known=False,
                    dtype=dtype,
                )
            _assert_csr_equal(stream_p, nat_t)

    # 2) Subsetted row_ids (exercises Parquet row-group statistics pruning on sorted file)
    sub_rows = np.sort(row_ids[:300])
    nat_sub, py_sub = _both(
        monkeypatch,
        lambda: csr_from_parquet(
            pq_rowmono, row_ids=sub_rows, covariate_ids=cov_ids, binary=binary
        ),
    )
    _assert_csr_equal(nat_sub, py_sub)

    # 3) Atomic Pass 1 path (n_rows > LOCAL_HIST_MAX_ROWS = 524_288) with unsorted >100k recs
    # and no duplicates (exercises zero-copy in-place canonicalize return).
    big_n_rows = 540_000
    big_row_ids = np.arange(big_n_rows, dtype=np.int64)
    big_cov_ids = np.arange(50, dtype=np.int64) * 10 + 1
    big_rec = 120_000
    # Unique (row, col) pairs in random order
    big_r = rng.permutation(big_n_rows)[:big_rec].astype(np.int32)
    big_c = big_cov_ids[rng.integers(0, 50, size=big_rec)].astype(np.int64)
    big_v = rng.normal(size=big_rec).astype(np.float64)
    tbl_big = pa.table({"row_id": big_r, "covariate_id": big_c, "value": big_v})
    pq_big = tmp_path / "big_atomic.parquet"
    pq.write_table(tbl_big, pq_big, row_group_size=30_000)

    nat_big_t, py_big_t = _both(
        monkeypatch,
        lambda: csr_from_table(
            tbl_big, row_ids=big_row_ids, covariate_ids=big_cov_ids, all_cols_known=True
        ),
    )
    _assert_csr_equal(nat_big_t, py_big_t)

    nat_big_p, py_big_p = _both(
        monkeypatch,
        lambda: csr_from_parquet(
            pq_big, row_ids=big_row_ids, covariate_ids=big_cov_ids, all_cols_known=True
        ),
    )
    _assert_csr_equal(nat_big_p, py_big_p)
    _assert_csr_equal(nat_big_p, nat_big_t)

    # 4) CsrStreamBuilder unsorted parallel overflow check (> PARALLEL_THRESHOLD)
    native = native_module()
    assert native is not None
    b = native.CsrStreamBuilder(
        np.arange(10, dtype=np.int64),
        np.arange(5, dtype=np.int64),
        np.zeros(5, dtype=np.bool_),
        True,
        True,
    )
    b.count_batch(np.array([2, 1], dtype=np.int64), None)
    b.prepare_fill()
    over_r = rng.integers(0, 10, size=110_000, dtype=np.int64)
    over_c = rng.integers(0, 5, size=110_000, dtype=np.int64)
    over_v = np.ones(110_000, dtype=np.float32)
    with pytest.raises(ValueError, match="more entries"):
        b.fill_batch(over_r, over_c, over_v)

    # 5) Null value in Parquet cleanly falls back from parquet_build_csr to Python with parity,
    # and disjoint row_ids (pruned row groups -> nnz == 0) + single-row matrices match exactly.
    tbl_null = pa.table(
        {
            "row_id": pa.array([0, 1, 0], pa.int64()),
            "covariate_id": pa.array([10, 20, 20], pa.int64()),
            "value": pa.array([1.0, None, 2.0], pa.float64()),
        }
    )
    pq_null = tmp_path / "null_val.parquet"
    pq.write_table(tbl_null, pq_null)
    nat_n, py_n = _both(
        monkeypatch,
        lambda: csr_from_parquet(
            pq_null,
            row_ids=np.array([0, 1], dtype=np.int64),
            covariate_ids=np.array([10, 20], dtype=np.int64),
        ),
    )
    _assert_csr_equal(nat_n, py_n)

    nat_empty, py_empty = _both(
        monkeypatch,
        lambda: csr_from_parquet(
            pq_rowmono,
            row_ids=np.array([999_999_991, 999_999_992], dtype=np.int64),
            covariate_ids=cov_ids,
        ),
    )
    _assert_csr_equal(nat_empty, py_empty)
    assert nat_empty.nnz == 0

    nat_one, py_one = _both(
        monkeypatch,
        lambda: csr_from_parquet(
            pq_unsorted,
            row_ids=row_ids[:1],
            covariate_ids=cov_ids,
            binary=binary,
        ),
    )
    _assert_csr_equal(nat_one, py_one)


def test_parallel_csc_transpose_and_spmv_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Parallel csr_to_csc_chunk (full/sliced, with/without Cox inv_order) and mixed-precision
    SIMD SpMV (csr_matvec, csr_rmatvec, fused present_offset, PROGNOS_SIMD tiers) match SciPy."""
    from scipy.sparse import csc_matrix

    from prognos._engine.native import csr_matvec, csr_rmatvec

    rng = np.random.default_rng(31415)
    n_rows, n_cols = 2_400, 500
    # Include varied row lengths (0, 1, 3, 4, 7, 8, 15, 16, 17, 65+) and trailing empty rows.
    row_lens = rng.integers(40, 90, size=n_rows)
    row_lens[:20] = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 63, 64, 65, 0]
    row_lens[-30:] = 0
    indptr32 = np.zeros(n_rows + 1, dtype=np.int32)
    np.cumsum(row_lens, out=indptr32[1:])
    nnz = int(indptr32[-1])
    assert nnz > 100_000

    # Unique sorted column indices per row
    indices_list = [
        np.sort(rng.choice(n_cols, size=int(ln), replace=False)).astype(np.int32) for ln in row_lens
    ]
    indices32 = np.concatenate(indices_list)
    data32 = rng.normal(size=nnz).astype(np.float32)
    data64 = data32.astype(np.float64)

    x_f32 = csr_matrix((data32, indices32, indptr32), shape=(n_rows, n_cols))
    x_f64 = csr_matrix((data64, indices32, indptr32), shape=(n_rows, n_cols))
    x_i64 = csr_matrix(
        (data32, indices32.astype(np.int64), indptr32.astype(np.int64)), shape=(n_rows, n_cols)
    )

    native = native_module()
    assert native is not None
    assert native.simd_tier() in ("avx512", "avx2", "neon", "scalar")

    # 1) Parallel csr_to_csc_chunk: full band, sliced band, empty band, with/without inv_order
    inv_order = rng.permutation(n_rows).astype(np.int32)
    for mat in (x_f32, x_f64, x_i64):
        for lo, hi in ((0, n_cols), (111, 387)):
            sub_csc = csc_matrix(mat[:, lo:hi], dtype=np.float64)
            sub_csc.sort_indices()
            ip, ix, dt = native.csr_to_csc_chunk(mat.indptr, mat.indices, mat.data, lo, hi, None)
            assert np.array_equal(ip, sub_csc.indptr)
            assert np.array_equal(ix, sub_csc.indices)
            assert np.allclose(dt, sub_csc.data, rtol=0.0, atol=1e-12)

            # Cox permuted rows
            perm_rows = inv_order[mat.tocoo().row]
            coo = mat[:, lo:hi].tocoo()
            perm_csc = csc_matrix(
                (coo.data.astype(np.float64), (inv_order[coo.row], coo.col)),
                shape=(n_rows, hi - lo),
            )
            perm_csc.sort_indices()
            _ = perm_rows
            ip_p, ix_p, dt_p = native.csr_to_csc_chunk(
                mat.indptr, mat.indices, mat.data, lo, hi, inv_order
            )
            assert np.array_equal(ip_p, perm_csc.indptr)
            assert np.array_equal(ix_p, perm_csc.indices)
            assert np.allclose(dt_p, perm_csc.data, rtol=0.0, atol=1e-12)

    # 2) Mixed-precision SIMD SpMV (csr_matvec + fused present_offset + csr_rmatvec)
    w = rng.normal(size=n_cols).astype(np.float64)
    offset = rng.normal(size=n_cols).astype(np.float64)
    offset[rng.random(n_cols) < 0.7] = 0.0
    r_vec = rng.normal(size=n_rows).astype(np.float64)
    r_vec[rng.random(n_rows) < 0.5] = 0.0

    for tier_env in ("auto", "avx2", "scalar"):
        with monkeypatch.context() as mp:
            mp.setenv("PROGNOS_SIMD", tier_env)
            if tier_env == "scalar":
                assert native.simd_tier() in ("scalar", "neon")
            for mat in (x_f32, x_f64, x_i64):
                nat_mv, py_mv = _both(mp, lambda m=mat: csr_matvec(m, w, intercept=-0.37))
                assert np.allclose(nat_mv, py_mv, rtol=1e-12, atol=1e-12)

                nat_off, py_off = _both(
                    mp,
                    lambda m=mat: csr_matvec(m, w, intercept=1.25, present_offset=offset),
                )
                assert np.allclose(nat_off, py_off, rtol=1e-12, atol=1e-12)

                nat_rmv, py_rmv = _both(mp, lambda m=mat: csr_rmatvec(m, r_vec))
                assert np.allclose(nat_rmv, py_rmv, rtol=1e-12, atol=1e-12)

    # 3) Bounds safety on out-of-range / negative indices (must raise ValueError cleanly)
    bad_ip = np.array([0, 4], dtype=np.int32)
    bad_ix_hi = np.array([0, 1, 5, 2], dtype=np.int32)
    bad_ix_neg = np.array([0, -1, 1, 2], dtype=np.int32)
    bad_dt = np.ones(4, dtype=np.float32)
    for bad_ix in (bad_ix_hi, bad_ix_neg):
        with pytest.raises(ValueError, match="out of bounds"):
            native.csr_matvec_f64(bad_ip, bad_ix, bad_dt, np.ones(4, dtype=np.float64), 0.0, None)
        with pytest.raises(ValueError, match="out of bounds"):
            native.csr_rmatvec_f64(bad_ip, bad_ix, bad_dt, np.ones(1, dtype=np.float64), 4)


def test_survival_fast_precomp_ties_and_no_grid_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fast precomp survival paths (tied risks, no IBS grid, metrics_only, and
    parallel PCG64 bootstrap) match pure-Python across SIMD tiers."""
    from prognos._evaluation import evaluate
    from prognos._model import Predictions

    rng = np.random.default_rng(2026)
    n_rows = 320
    persons = np.concatenate([np.arange(220), np.repeat(np.arange(220, 270), 2)]).astype(np.int64)
    # Quantized linear predictor produces abundant risk ties (has_ties=True).
    lp_base = np.round(rng.normal(scale=0.8, size=270) * 4.0) / 4.0
    lp = np.concatenate([lp_base[:220], np.repeat(lp_base[220:270], 2)])
    t_event = rng.exponential(900.0 / np.exp(lp))
    t_censor = rng.uniform(40.0, 420.0, n_rows)
    day = np.minimum(np.maximum(1, np.ceil(np.minimum(t_event, t_censor))).astype(np.int64), 365)
    event = (t_event <= t_censor) & (day <= 365)
    sex = np.where(np.arange(n_rows) % 2 == 0, "female", "male")
    horizons = (180, 365)
    grid = (60, 180, 365)

    base_cols: dict[str, pa.Array] = {
        "row_id": pa.array(np.arange(n_rows), pa.int64()),
        "person_id": pa.array(persons, pa.int64()),
        "index_date": pa.array(np.zeros(n_rows, dtype="datetime64[D]"), pa.date32()),
        "outcome": pa.array(event),
        "days_at_risk": pa.array(day, pa.int32()),
        "age": pa.array(rng.integers(30, 80, n_rows), pa.int16()),
        "sex": pa.array(sex).dictionary_encode(),
    }
    for h in horizons:
        base_cols[f"risk_{h}"] = pa.array(-np.expm1(-(h / 900.0) * np.exp(lp)))

    grid_cols = dict(base_cols)
    for g in grid:
        grid_cols[f"risk_grid_{g}"] = pa.array(-np.expm1(-(g / 900.0) * np.exp(lp)))

    preds_tied = Predictions._create(
        pa.table(grid_cols),
        outcome_type="survival",  # type: ignore[arg-type]
        horizons=horizons,
        label="test",
        grid=grid,
    )
    preds_no_grid = Predictions._create(
        pa.table(base_cols),
        outcome_type="survival",  # type: ignore[arg-type]
        horizons=horizons,
        label="test",
    )

    for preds, detail in (
        (preds_tied, "full"),
        (preds_tied, "metrics_only"),
        (preds_no_grid, "full"),
    ):
        for tier_env in ("auto", "avx2", "scalar"):
            with monkeypatch.context() as mp:
                mp.setenv("PROGNOS_SIMD", tier_env)
                nat_ev, py_ev = _both(
                    mp,
                    lambda p=preds, d=detail: evaluate(
                        p, bootstrap_samples=24, seed=13, subgroups=("sex",), detail=d
                    ),
                )
            for col in ("metric", "subgroup", "horizon", "reason"):
                assert nat_ev.metrics[col].to_pylist() == py_ev.metrics[col].to_pylist()
            for col in ("value", "lower", "upper"):
                assert np.allclose(
                    _float_col(nat_ev.metrics, col),
                    _float_col(py_ev.metrics, col),
                    rtol=1e-10,
                    atol=1e-10,
                    equal_nan=True,
                )
            if detail == "full":
                for col in ("observed_risk", "lower", "upper"):
                    assert np.allclose(
                        _float_col(nat_ev.calibration_curve, col),
                        _float_col(py_ev.calibration_curve, col),
                        rtol=1e-10,
                        atol=1e-10,
                        equal_nan=True,
                    )

    # Parallel multi-worker PCG64 survival path (n_persons * n_boot >= 50_000): SIMD vs scalar.
    n_par = 2_000
    lp_p = rng.normal(scale=0.8, size=n_par)
    t_ev_p = rng.exponential(1200.0 / np.exp(lp_p))
    t_cn_p = rng.uniform(50.0, 420.0, n_par)
    day_p = np.minimum(np.maximum(1, np.ceil(np.minimum(t_ev_p, t_cn_p))).astype(np.int64), 365)
    ev_p = (t_ev_p <= t_cn_p) & (day_p <= 365)
    par_cols: dict[str, pa.Array] = {
        "row_id": pa.array(np.arange(n_par), pa.int64()),
        "person_id": pa.array(np.arange(n_par), pa.int64()),
        "index_date": pa.array(np.zeros(n_par, dtype="datetime64[D]"), pa.date32()),
        "outcome": pa.array(ev_p),
        "days_at_risk": pa.array(day_p, pa.int32()),
        "age": pa.array(rng.integers(30, 80, n_par), pa.int16()),
        "sex": pa.array(np.where(np.arange(n_par) % 2 == 0, "female", "male")).dictionary_encode(),
    }
    for h in horizons:
        par_cols[f"risk_{h}"] = pa.array(-np.expm1(-(h / 1200.0) * np.exp(lp_p)))
    for g in grid:
        par_cols[f"risk_grid_{g}"] = pa.array(-np.expm1(-(g / 1200.0) * np.exp(lp_p)))
    preds_par = Predictions._create(
        pa.table(par_cols),
        outcome_type="survival",  # type: ignore[arg-type]
        horizons=horizons,
        label="test",
        grid=grid,
    )
    with monkeypatch.context() as mp:
        mp.setenv("PROGNOS_SIMD", "auto")
        ev_auto = evaluate(preds_par, bootstrap_samples=32, seed=21, subgroups=("sex",))
        mp.setenv("PROGNOS_SIMD", "scalar")
        ev_scalar = evaluate(preds_par, bootstrap_samples=32, seed=21, subgroups=("sex",))
    for col in ("value", "lower", "upper"):
        assert np.allclose(
            _float_col(ev_auto.metrics, col),
            _float_col(ev_scalar.metrics, col),
            rtol=1e-11,
            atol=1e-11,
            equal_nan=True,
        )
    for col in ("observed_risk", "lower", "upper"):
        assert np.allclose(
            _float_col(ev_auto.calibration_curve, col),
            _float_col(ev_scalar.calibration_curve, col),
            rtol=1e-11,
            atol=1e-11,
            equal_nan=True,
        )


def test_target9_b0_point_setup_and_tables_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Target #9 B=0 point kernels, parallel stable argsort, lazy caches,
    decile calibration, and O(N) threshold tables match pure-Python exactly."""
    from prognos._evaluation import _person_index, evaluate
    from prognos._metrics import (
        calibration_by_risk_group,
        survival_calibration_by_risk_group,
        survival_threshold_table,
        threshold_table,
    )
    from prognos._model import Predictions

    native = native_module()
    assert native is not None

    # 1. argsort_f64_stable edge cases & parallel path (>= 65_536)
    edge_vals = np.array(
        [
            np.nan,
            0.0,
            -0.0,
            1.0,
            -1.0,
            np.inf,
            -np.inf,
            0.0,
            -0.0,
            np.nan,
            1e-320,
            -1e-320,
            0.5,
            0.5,
        ],
        dtype=np.float64,
    )
    assert np.array_equal(
        native.argsort_f64_stable(edge_vals), np.argsort(edge_vals, kind="stable")
    )
    rng = np.random.default_rng(202609)
    big_ties = np.round(rng.uniform(-2.0, 2.0, size=70_000), 2)
    big_ties[1234] = -0.0
    big_ties[5678] = 0.0
    big_ties[9999] = np.nan
    assert np.array_equal(native.argsort_f64_stable(big_ties), np.argsort(big_ties, kind="stable"))

    # 2. _person_index fast paths vs np.unique
    for ids in (
        np.empty(0, dtype=np.int64),
        np.array([42], dtype=np.int64),
        np.array([10, 20, 30, 40], dtype=np.int64),
        np.array([10, 10, 25, 25, 25, 99], dtype=np.int64),
        np.array([50, 10, 50, 20], dtype=np.int64),
        np.array(["b", "a", "b", "c"]),
    ):
        got_idx, got_n = _person_index(ids)
        _, ref_inv = np.unique(ids, return_inverse=True)
        ref_idx = ref_inv.reshape(-1).astype(np.intp)
        ref_n = int(np.max(ref_idx)) + 1 if ref_idx.size else 0
        assert got_n == ref_n
        assert np.array_equal(got_idx, ref_idx)

    # 3. Binary B=0 (full + metrics_only + lazy step0_cache -> bootstrap)
    n_b = 5_000
    b_risk = np.round(rng.uniform(0.01, 0.99, size=n_b), 3)
    b_out = rng.random(n_b) < b_risk
    b_persons = np.sort(rng.integers(0, 4_200, size=n_b, dtype=np.int64))
    b_preds = Predictions._create(
        pa.table(
            {
                "row_id": pa.array(np.arange(n_b), pa.int64()),
                "person_id": pa.array(b_persons, pa.int64()),
                "index_date": pa.array(np.zeros(n_b, dtype="datetime64[D]"), pa.date32()),
                "outcome": pa.array(b_out),
                "days_at_risk": pa.array(np.full(n_b, 365, dtype=np.int32), pa.int32()),
                "age": pa.array(rng.integers(25, 85, n_b), pa.int16()),
                "sex": pa.array(
                    np.where(np.arange(n_b) % 2 == 0, "female", "male")
                ).dictionary_encode(),
                "risk": pa.array(b_risk),
            }
        ),
        outcome_type="binary",  # type: ignore[arg-type]
        horizons=(365,),
        label="test",
    )
    kb = BinaryKernel(b_risk, b_out, _person_index(b_persons)[0])
    kb.metrics()
    assert kb._step0_cache is None
    _ = kb._ensure_step0_cache()
    assert kb._step0_cache is not None

    for tier_env in ("auto", "avx2", "scalar"):
        with monkeypatch.context() as mp:
            mp.setenv("PROGNOS_SIMD", tier_env)
            nat_b, py_b = _both(
                mp,
                lambda: evaluate(
                    b_preds, bootstrap_samples=0, subgroups=("sex", "age_group"), detail="full"
                ),
            )
        for col in ("metric", "subgroup", "horizon", "reason"):
            assert nat_b.metrics[col].to_pylist() == py_b.metrics[col].to_pylist()
        assert np.allclose(
            _float_col(nat_b.metrics, "value"),
            _float_col(py_b.metrics, "value"),
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        )
        for tbl_name in ("calibration", "calibration_curve", "thresholds"):
            tn, tp = getattr(nat_b, tbl_name), getattr(py_b, tbl_name)
            assert tn.column_names == tp.column_names
            for col in tn.column_names:
                if pa.types.is_floating(tn.schema.field(col).type):
                    assert np.allclose(
                        _float_col(tn, col),
                        _float_col(tp, col),
                        rtol=1e-10,
                        atol=1e-10,
                        equal_nan=True,
                    )
                else:
                    assert tn[col].to_pylist() == tp[col].to_pylist()

    # Unsorted / duplicate thresholds parity on binary & survival threshold tables
    unsorted_t = np.array([0.8, 0.2, 0.5, 0.2, 0.05], dtype=np.float64)
    sorted_t = np.array([0.05, 0.2, 0.2, 0.5, 0.8], dtype=np.float64)
    t_unsorted = threshold_table(b_risk, b_out, thresholds=unsorted_t)
    t_sorted_fast = threshold_table(b_risk, b_out, thresholds=sorted_t, _sorted=(kb._risk, kb._y))
    t_sorted_plain = threshold_table(b_risk, b_out, thresholds=sorted_t)
    for k_col in t_sorted_plain:
        assert np.allclose(
            t_sorted_fast[k_col], t_sorted_plain[k_col], rtol=0, atol=1e-14, equal_nan=True
        )
    # Reordering unsorted_t back to sorted order must match
    perm_t = [4, 1, 3, 2, 0]
    for k_col in t_sorted_plain:
        assert np.allclose(
            t_unsorted[k_col][perm_t], t_sorted_plain[k_col], rtol=0, atol=1e-14, equal_nan=True
        )

    # calibration_by_risk_group presorted vs plain with heavy ties
    heavy_ties = np.round(rng.uniform(0.0, 1.0, size=1000), 1)
    heavy_out = rng.random(1000) < 0.3
    kb_ties = BinaryKernel(heavy_ties, heavy_out)
    cal_fast = calibration_by_risk_group(
        heavy_ties, heavy_out, 0.95, _sorted=(kb_ties._risk, kb_ties._y)
    )
    cal_plain = calibration_by_risk_group(heavy_ties, heavy_out, 0.95)
    for k_col in cal_plain:
        assert np.allclose(
            cal_fast[k_col], cal_plain[k_col], rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # 4. Survival B=0 (monotone & non-monotone horizon risks, ties, lazy _rows -> bootstrap)
    n_s = 5_000
    lp = rng.normal(scale=0.8, size=n_s)
    t_ev = rng.exponential(900.0 / np.exp(lp))
    t_cn = rng.uniform(30.0, 420.0, n_s)
    day = np.minimum(np.maximum(1, np.ceil(np.minimum(t_ev, t_cn))).astype(np.int64), 365)
    ev = (t_ev <= t_cn) & (day <= 365)
    horizons = (180, 365)
    grid = (60, 120, 180, 240, 300, 365)
    r_180 = np.clip(-np.expm1(-(180 / 900.0) * np.exp(lp)), 1e-6, 1.0 - 1e-6)
    # Non-monotone perturbation at horizon 365 exercises the non-reuse fallback branch too
    r_365 = np.clip(
        -np.expm1(-(365 / 900.0) * np.exp(lp + rng.normal(scale=0.15, size=n_s))),
        1e-6,
        1.0 - 1e-6,
    )
    s_cols: dict[str, pa.Array] = {
        "row_id": pa.array(np.arange(n_s), pa.int64()),
        "person_id": pa.array(np.arange(n_s), pa.int64()),
        "index_date": pa.array(np.zeros(n_s, dtype="datetime64[D]"), pa.date32()),
        "outcome": pa.array(ev),
        "days_at_risk": pa.array(day, pa.int32()),
        "age": pa.array(rng.integers(25, 85, n_s), pa.int16()),
        "sex": pa.array(np.where(np.arange(n_s) % 2 == 0, "female", "male")).dictionary_encode(),
        "risk_180": pa.array(r_180),
        "risk_365": pa.array(r_365),
    }
    for g in grid:
        s_cols[f"risk_grid_{g}"] = pa.array(
            np.clip(-np.expm1(-(g / 900.0) * np.exp(lp)), 1e-6, 1.0 - 1e-6)
        )
    s_preds = Predictions._create(
        pa.table(s_cols),
        outcome_type="survival",  # type: ignore[arg-type]
        horizons=horizons,
        label="test",
        grid=grid,
    )

    ks = SurvivalKernel(
        day,
        ev,
        np.column_stack([r_180, r_365]),
        horizons,
        grid_risks=np.column_stack([s_cols[f"risk_grid_{g}"].to_numpy() for g in grid]),
        grid=grid,
        smoothed=True,
    )
    ks.metrics()
    assert all(r is None for r in ks._rows)
    assert ks._native_cache is None
    _ = ks._native_spec()
    assert all(r is not None for r in ks._rows)

    for tier_env in ("auto", "avx2", "scalar"):
        with monkeypatch.context() as mp:
            mp.setenv("PROGNOS_SIMD", tier_env)
            nat_s, py_s = _both(
                mp,
                lambda: evaluate(
                    s_preds, bootstrap_samples=0, subgroups=("sex", "age_group"), detail="full"
                ),
            )
        for col in ("metric", "subgroup", "horizon", "reason"):
            assert nat_s.metrics[col].to_pylist() == py_s.metrics[col].to_pylist()
        assert np.allclose(
            _float_col(nat_s.metrics, "value"),
            _float_col(py_s.metrics, "value"),
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        )
        for tbl_name in ("calibration", "calibration_curve", "thresholds"):
            tn, tp = getattr(nat_s, tbl_name), getattr(py_s, tbl_name)
            assert tn.column_names == tp.column_names
            for col in tn.column_names:
                if pa.types.is_floating(tn.schema.field(col).type):
                    assert np.allclose(
                        _float_col(tn, col),
                        _float_col(tp, col),
                        rtol=1e-10,
                        atol=1e-10,
                        equal_nan=True,
                    )
                else:
                    assert tn[col].to_pylist() == tp[col].to_pylist()

    # survival_calibration_by_risk_group when a decile has zero follow-up to horizon
    day_early = day.copy()
    ev_early = ev.copy()
    top_mask = r_365 >= np.quantile(r_365, 0.9)
    day_early[top_mask] = 50
    ev_early[top_mask] = False
    nat_dec, py_dec = _both(
        monkeypatch,
        lambda: survival_calibration_by_risk_group(r_365, day_early, ev_early, 365, 0.95),
    )
    for k_col in py_dec:
        assert np.allclose(nat_dec[k_col], py_dec[k_col], rtol=1e-12, atol=1e-12, equal_nan=True)

    # survival_threshold_table sorted vs unsorted thresholds
    case_h = ev & (day <= 180)
    ctrl_h = ~case_h & (day >= 180)
    wt_h = np.where(case_h, 1.3, np.where(ctrl_h, 1.1, 0.0))
    st_sorted = survival_threshold_table(r_180, case_h, ctrl_h, wt_h, thresholds=sorted_t)
    st_unsorted = survival_threshold_table(r_180, case_h, ctrl_h, wt_h, thresholds=unsorted_t)
    for k_col in st_sorted:
        assert np.allclose(
            st_unsorted[k_col][perm_t], st_sorted[k_col], rtol=1e-12, atol=1e-12, equal_nan=True
        )


def _reference_expand_concept_bucket(
    rows: NDArray[Any],
    concepts: NDArray[Any],
    masks: NDArray[np.uint64],
    desc_keys: NDArray[np.int64],
    edge_offsets: NDArray[np.int64],
    edge_ancestors: NDArray[np.int64],
    excluded: NDArray[np.int64] | None,
    n_flags: int,
    has_enclosing: bool,
) -> tuple[list[tuple[NDArray[np.int32], NDArray[np.int64]]], list[NDArray[np.int64]]]:
    total_windows = int(has_enclosing) + n_flags
    win_off = int(has_enclosing)
    desc_map: dict[int, tuple[int, int]] = {}
    for i, d in enumerate(desc_keys.tolist()):
        desc_map[int(d)] = (int(edge_offsets[i]), int(edge_offsets[i + 1]))
    excl_set = set(excluded.tolist()) if excluded is not None else set()
    anc_list = edge_ancestors.tolist()

    by_row: dict[int, dict[int, int]] = {}
    for r, cid, m in zip(rows.tolist(), concepts.tolist(), masks.tolist(), strict=True):
        ri = int(r)
        ci = int(cid)
        mi = int(m)
        agg_map = by_row.setdefault(ri, {})
        if ci not in excl_set:
            agg_map[ci] = agg_map.get(ci, 0) | mi
        span = desc_map.get(ci)
        if span is not None:
            for anc in anc_list[span[0] : span[1]]:
                agg_map[anc] = agg_map.get(anc, 0) | mi

    out_r: list[list[int]] = [[] for _ in range(total_windows)]
    out_k: list[list[int]] = [[] for _ in range(total_windows)]
    uniqs: list[set[int]] = [set() for _ in range(total_windows)]
    for ri in sorted(by_row):
        agg_map = by_row[ri]
        for key in sorted(agg_map):
            agg_mask = agg_map[key]
            if has_enclosing:
                out_r[0].append(ri)
                out_k[0].append(key)
                uniqs[0].add(key)
            for b in range(n_flags):
                if (agg_mask >> b) & 1:
                    w = win_off + b
                    out_r[w].append(ri)
                    out_k[w].append(key)
                    uniqs[w].add(key)

    pairs = [
        (np.array(out_r[w], dtype=np.int32), np.array(out_k[w], dtype=np.int64))
        for w in range(total_windows)
    ]
    u_arrs = [np.array(sorted(uniqs[w]), dtype=np.int64) for w in range(total_windows)]
    return pairs, u_arrs


def test_expand_concept_bucket_and_expander_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """expand_concept_bucket and ConceptExpander match pure-Python reference bit-for-bit."""
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)
    nat = native_module()
    assert nat is not None

    rng = np.random.default_rng(2026)
    desc_raw = rng.integers(1, 250, size=900, dtype=np.int64)
    anc_raw = rng.integers(1, 250, size=900, dtype=np.int64)
    excl = np.array([1, 7, 13, 42, 9999], dtype=np.int64)
    desc_keys, edge_off, edge_anc = nat.build_ancestor_csr(desc_raw, anc_raw, excl)
    expander = nat.ConceptExpander(desc_keys, edge_off, edge_anc, excl)

    # Small edge-case bucket: duplicate (row, cid), zero masks, high bits, unindexed direct cids
    rows_s = np.array([5, -3, 5, 0, -3, 5, 0, 2, 2], dtype=np.int32)
    concs_s = np.array([10, 7, 10, 9999, 8888, 7, 8888, 10, 7777], dtype=np.int64)
    masks_s = np.array(
        [0b001, 0b010, 0b100, 0b111, 0, 0, 0b010, (1 << 63) | 1, (1 << 63)], dtype=np.uint64
    )

    for has_enclosing in (False, True):
        for n_flags in (0, 1, 2, 3, 64):
            if not has_enclosing and n_flags == 0:
                continue
            ref_p, ref_u = _reference_expand_concept_bucket(
                rows_s,
                concs_s,
                masks_s,
                desc_keys,
                edge_off,
                edge_anc,
                excl,
                n_flags,
                has_enclosing,
            )
            fn_p, fn_u = nat.expand_concept_bucket(
                rows_s,
                concs_s,
                masks_s,
                desc_keys,
                edge_off,
                edge_anc,
                excl,
                n_flags=n_flags,
                has_enclosing=has_enclosing,
            )
            cls_p, cls_u = expander.expand_bucket(
                rows_s, concs_s, masks_s, n_flags=n_flags, has_enclosing=has_enclosing
            )
            assert len(fn_p) == len(ref_p) == len(cls_p)
            for w in range(len(ref_p)):
                assert np.array_equal(fn_p[w][0], ref_p[w][0])
                assert np.array_equal(fn_p[w][1], ref_p[w][1])
                assert np.array_equal(fn_u[w], ref_u[w])
                assert np.array_equal(cls_p[w][0], ref_p[w][0])
                assert np.array_equal(cls_p[w][1], ref_p[w][1])
                assert np.array_equal(cls_u[w], ref_u[w])

    # Large parallel bucket (n >= 25_000) covering coarse scatter, U32Slabs, and unindexed merge
    n_big = 40_000
    rows_b = rng.integers(-50, 1_200, size=n_big, dtype=np.int32)
    concs_b = np.where(
        rng.random(n_big) < 0.92,
        rng.integers(1, 250, size=n_big, dtype=np.int64),
        rng.integers(9_990, 10_020, size=n_big, dtype=np.int64),
    )
    masks_b = rng.integers(0, 8, size=n_big, dtype=np.uint64) | (
        (rng.random(n_big) < 0.2).astype(np.uint64) << np.uint64(63)
    )

    for has_enclosing, n_flags in ((True, 2), (False, 3), (True, 1), (True, 64), (True, 0)):
        ref_p, ref_u = _reference_expand_concept_bucket(
            rows_b, concs_b, masks_b, desc_keys, edge_off, edge_anc, excl, n_flags, has_enclosing
        )
        cls_p, cls_u = expander.expand_bucket(
            rows_b, concs_b, masks_b, n_flags=n_flags, has_enclosing=has_enclosing
        )
        for w in range(len(ref_p)):
            assert np.array_equal(cls_p[w][0], ref_p[w][0])
            assert np.array_equal(cls_p[w][1], ref_p[w][1])
            assert np.array_equal(cls_u[w], ref_u[w])

    # Empty desc_keys path and malformed edge_offsets validation on ConceptExpander
    empty = np.empty(0, dtype=np.int64)
    empty_exp = nat.ConceptExpander(empty, np.zeros(1, dtype=np.int64), empty, excl)
    ref_ep, ref_eu = _reference_expand_concept_bucket(
        rows_s, concs_s, masks_s, empty, np.zeros(1, dtype=np.int64), empty, excl, 2, True
    )
    got_ep, got_eu = empty_exp.expand_bucket(
        rows_s, concs_s, masks_s, n_flags=2, has_enclosing=True
    )
    for w in range(len(ref_ep)):
        assert np.array_equal(got_ep[w][0], ref_ep[w][0])
        assert np.array_equal(got_ep[w][1], ref_ep[w][1])
        assert np.array_equal(got_eu[w], ref_eu[w])

    with pytest.raises(ValueError, match="edge_offsets"):
        nat.ConceptExpander(
            np.array([100], dtype=np.int64),
            np.array([0, 5], dtype=np.int64),
            np.array([200], dtype=np.int64),
        )


def test_binary_tiled_packed_bootstrap_and_partition_fast_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-block tiled binary bootstrap matches Python across SIMD tiers and edge cases."""
    from prognos._evaluation import evaluate
    from prognos._model import Predictions
    from prognos._split import Partition

    rng = np.random.default_rng(202612)
    n = 4_200  # > BINARY_BLOCK (4096) to exercise multi-block L2 tiling + tails
    lp = rng.normal(-1.4, 1.1, size=n)
    risk = 1.0 / (1.0 + np.exp(-lp))
    y = rng.random(n) < risk
    rows = np.arange(n, dtype=np.int64)
    persons = np.arange(n, dtype=np.int64)
    sex = pa.array(np.where(rows % 2 == 0, "female", "male")).dictionary_encode()
    age = pa.array(rng.integers(30, 80, size=n, dtype=np.int16), pa.int16())

    preds = Predictions._create(
        pa.table(
            {
                "row_id": pa.array(rows, pa.int64()),
                "person_id": pa.array(persons, pa.int64()),
                "index_date": pa.array(np.full(n, 18262, dtype=np.int32), pa.date32()),
                "outcome": pa.array(y, pa.bool_()),
                "days_at_risk": pa.array(np.full(n, 365, dtype=np.int32), pa.int32()),
                "risk": pa.array(risk, pa.float64()),
                "sex": sex,
                "age": age,
            }
        ),
        outcome_type="binary",
        horizons=(365,),
        label="test",
    )

    for tier_env in ("auto", "avx2", "scalar"):
        with monkeypatch.context() as mp:
            mp.setenv("PROGNOS_SIMD", tier_env)
            nat_ev, py_ev = _both(
                mp,
                lambda: evaluate(
                    preds,
                    bootstrap_samples=32,
                    subgroups=("sex", "age_group"),
                    detail="full",
                    seed=17,
                ),
            )
        for col in ("metric", "subgroup", "horizon", "reason"):
            assert nat_ev.metrics[col].to_pylist() == py_ev.metrics[col].to_pylist()
        for col in ("value", "lower", "upper"):
            assert np.allclose(
                _float_col(nat_ev.metrics, col),
                _float_col(py_ev.metrics, col),
                rtol=1e-9,
                atol=1e-9,
                equal_nan=True,
            )
        assert nat_ev.calibration_curve is not None and py_ev.calibration_curve is not None
        for col in ("observed_risk", "lower", "upper"):
            assert np.allclose(
                _float_col(nat_ev.calibration_curve, col),
                _float_col(py_ev.calibration_curve, col),
                rtol=1e-9,
                atol=1e-9,
                equal_nan=True,
            )

    # Partition._create fast path: dictionary-encoded with unused entry, unsorted, clash checks
    dict_parts = pa.DictionaryArray.from_arrays(
        pa.array([0, 1, 2, 0], type=pa.int8()),
        pa.array(["fold_0", "fold_1", "test", "bogus_unused"], type=pa.string()),
    )
    part_ok = Partition.from_arrow(
        pa.table(
            {
                "row_id": pa.array([0, 1, 2, 3], pa.int64()),
                "person_id": pa.array([10, 20, 30, 40], pa.int64()),
                "part": dict_parts,
            }
        )
    )
    assert part_ok.n_folds == 2
    assert part_ok.to_arrow().column("part").to_pylist() == ["fold_0", "fold_1", "test", "fold_0"]

    with pytest.raises(DataError, match="more than one part"):
        Partition.from_arrow(
            pa.table(
                {
                    "row_id": pa.array([0, 1, 2], pa.int64()),
                    "person_id": pa.array([10, 10, 20], pa.int64()),
                    "part": pa.array(["fold_0", "test", "fold_0"], pa.string()),
                }
            )
        )
