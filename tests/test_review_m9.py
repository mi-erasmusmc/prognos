"""Regression tests for Milestone 9 independent code review findings."""

from __future__ import annotations

import decimal
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

import prognos as pg
from prognos._backends.cyclops import (
    LinearFit,
    LogisticFitted,
    can_stream_steps_to_cyclops,
    fit_cox,
    stream_linear_predictor_from_parquet,
)
from prognos._backends.steps import FittedScaling, fit_normalize_max
from prognos._data import CovariateData, PredictionData, _covariate_summary
from prognos._db.covariates import covariates_schema, reference_schema
from prognos._engine.native import canonical_csr, native_module
from prognos._errors import DataError
from prognos._fitting import auto_search_variance
from prognos._metrics import SurvivalKernel, bootstrap_counts
from prognos._provenance import capture_provenance
from prognos.extend import Features, TrainingData
from prognos.preprocessing import Normalize, RemoveRareCovariates


def _make_ref(
    cov_ids: list[int],
    *,
    is_binary: list[bool],
    missing_means_zero: list[bool] | None = None,
) -> pa.Table:
    mmz = [True] * len(cov_ids) if missing_means_zero is None else missing_means_zero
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
            "missing_means_zero": pa.array(mmz, pa.bool_()),
        },
        schema=reference_schema(),
    )


def _make_prediction_data(
    tmp_path: Path,
    *,
    n_rows: int,
    outcome: np.ndarray,
    cov_rows: list[int],
    cov_cols: list[int],
    cov_vals: list[float],
    ref_tbl: pa.Table,
    disk_backed: bool,
) -> PredictionData:
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )
    pop_tbl = pa.table(
        {
            "row_id": pa.array(np.arange(n_rows, dtype=np.int64), pa.int64()),
            "person_id": pa.array(np.arange(1, n_rows + 1, dtype=np.int64), pa.int64()),
            "index_date": pa.array(np.full(n_rows, 19000, dtype=np.int32), pa.date32()),
            "outcome": pa.array(outcome.astype(np.bool_), pa.bool_()),
            "days_to_outcome": pa.array([100 if y else None for y in outcome.tolist()], pa.int32()),
            "days_at_risk": pa.array(np.full(n_rows, 365, dtype=np.int32), pa.int32()),
            "follow_up_complete": pa.array(np.ones(n_rows, dtype=np.bool_), pa.bool_()),
            "age": pa.array(np.full(n_rows, 50, dtype=np.int32), pa.int32()),
            "sex": pa.array(np.full(n_rows, 8507, dtype=np.int64), pa.int64()),
        }
    )
    cov_tbl = pa.table(
        {
            "row_id": pa.array(cov_rows, pa.int64()),
            "covariate_id": pa.array(cov_cols, pa.int64()),
            "value": pa.array(cov_vals, pa.float32()),
            "day_offset": pa.array([None] * len(cov_rows), pa.int32()),
        },
        schema=covariates_schema(),
    )
    attrition = pa.table(
        {
            "step": pa.array(["target"], pa.string()),
            "remaining": pa.array([n_rows], pa.int64()),
            "excluded": pa.array([0], pa.int64()),
        }
    )
    prov = capture_provenance(spec_hash="test_review_m9", source=None, seed=42)
    if disk_backed:
        pq_path = tmp_path / "covs.parquet"
        pq.write_table(cov_tbl, pq_path)
        cd = CovariateData._create(ref_tbl, n_rows=n_rows, path=pq_path, all_cols_in_reference=True)
    else:
        cd = CovariateData._create(
            ref_tbl, n_rows=n_rows, table=cov_tbl, all_cols_in_reference=True
        )
    return PredictionData._create(
        problem=problem,
        covariates=pg.Covariates(()),
        population=pop_tbl,
        attrition=attrition,
        covariate_data=cd,
        source=None,
        provenance=prov,
    )


def test_parquet_fast_rejects_decimal_and_uint32_logical_types(tmp_path: Path) -> None:
    native = native_module()
    assert native is not None

    # DECIMAL(9, 2) stored physically as INT32: must return None (PyArrow fallback).
    dec_path = tmp_path / "decimal.parquet"
    dec_tbl = pa.table(
        {
            "row_id": pa.array([0, 1], pa.int64()),
            "covariate_id": pa.array([10, 10], pa.int64()),
            "value": pa.array(
                [decimal.Decimal("1.25"), decimal.Decimal("2.50")], pa.decimal128(9, 2)
            ),
        }
    )
    pq.write_table(dec_tbl, dec_path)

    # UINT32 row_id / covariate_id: must return None (not sign-extended).
    u32_path = tmp_path / "uint32.parquet"
    u32_tbl = pa.table(
        {
            "row_id": pa.array([0, 1], pa.uint32()),
            "covariate_id": pa.array([10, 10], pa.uint32()),
            "value": pa.array([1.0, 2.0], pa.float32()),
        }
    )
    pq.write_table(u32_tbl, u32_path)

    row_ids = np.array([0, 1], dtype=np.int64)
    cov_ids = np.array([10], dtype=np.int64)
    is_bin = np.array([False], dtype=np.bool_)
    unknown = np.array([False], dtype=np.bool_)
    outcome = np.array([True, False], dtype=np.bool_)
    folds = np.array([0, 1], dtype=np.int16)

    for path in (dec_path, u32_path):
        assert (
            native.parquet_covariate_summary(str(path), row_ids, outcome, cov_ids, is_bin, 2)
            is None
        )
        assert (
            native.parquet_multi_fold_stats(
                str(path), row_ids, folds, 2, cov_ids, is_bin, unknown, None, 2
            )
            is None
        )
        assert (
            native.parquet_linear_dot(
                str(path),
                row_ids,
                cov_ids,
                is_bin,
                np.array([1.0]),
                np.array([1.0]),
                2,
            )
            is None
        )
        assert (
            native.parquet_stream_csc_bands(
                str(path),
                row_ids,
                cov_ids,
                is_bin,
                np.array([1.0]),
                np.array([2], dtype=np.int64),
                np.array([False], dtype=np.bool_),
                np.array([0, 1], dtype=np.int64),
                None,
                None,
                2,
            )
            is None
        )


def test_survival_bootstrap_batch_long_curve_grid_with_subgroup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import prognos._metrics as metrics_mod

    rng = np.random.default_rng(7)
    n = 120
    days = rng.integers(10, 366, size=n, dtype=np.int64)
    events = rng.random(n) < 0.25
    risks = np.clip(rng.uniform(0.05, 0.6, size=(n, 1)), 1e-4, 1.0 - 1e-4)
    persons = np.arange(n, dtype=np.intp)
    subgroup_mask = np.arange(n) < 60
    curve_grid = np.linspace(0.0, 1.0, 150)
    monkeypatch.setattr(metrics_mod, "CURVE_GRID", curve_grid)

    k_overall = SurvivalKernel(days, events, risks, (365,), person_index=persons, smoothed=True)
    k_sub = SurvivalKernel(
        days[subgroup_mask],
        events[subgroup_mask],
        risks[subgroup_mask],
        (365,),
        person_index=persons[subgroup_mask],
        smoothed=True,
    )
    # Prime point fits before requesting native specs.
    k_overall.metrics()
    k_sub.metrics()
    spec_overall = k_overall._native_spec()
    spec_sub = k_sub._native_spec()
    assert spec_overall is not None and spec_sub is not None

    native = native_module()
    assert native is not None
    counts = np.stack([bootstrap_counts(n, np.random.default_rng(10 + i)) for i in range(4)])

    res_groups, curves_n = native.survival_bootstrap_batch(
        counts,
        [spec_overall, spec_sub],
        curve_grid,
    )
    assert len(res_groups) == 2
    assert curves_n.shape == (4, 1, 150)
    assert res_groups[1].shape == (4, len(k_sub.names))

    monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
    for b in range(4):
        est_py = k_sub.metrics(counts[b].astype(np.float64))
        np.testing.assert_allclose(
            res_groups[1][b], est_py.values, rtol=1e-8, atol=1e-8, equal_nan=True
        )


def test_take_csr_rows_unifies_index_dtypes_and_canonical_csr_readonly() -> None:
    native = native_module()
    assert native is not None

    indptr = np.array([0, 2, 3, 5], dtype=np.int64)
    indices = np.array([0, 2, 1, 0, 3], dtype=np.int64)
    data = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    pos = np.array([2, 0], dtype=np.int64)

    out_ip, out_idx, out_val = native.take_csr_rows(indptr, indices, data, pos)
    assert out_ip.dtype == np.int32
    assert out_idx.dtype == np.int32
    assert out_val.dtype == np.float32

    mat = canonical_csr(out_ip, out_idx, out_val, (2, 4))
    assert mat.indptr.dtype == np.int32
    assert mat.indices.dtype == np.int32
    assert not mat.indptr.flags.writeable
    assert not mat.indices.flags.writeable
    assert not mat.data.flags.writeable


def test_parquet_multi_fold_stats_no_catastrophic_cancellation_from_heldout_outlier(
    tmp_path: Path,
) -> None:
    native = native_module()
    assert native is not None

    pq_path = tmp_path / "outlier.parquet"
    tbl = pa.table(
        {
            "row_id": pa.array([0, 1, 2, 3, 4, 5], pa.int64()),
            "covariate_id": pa.array([10, 10, 10, 10, 10, 10], pa.int64()),
            "value": pa.array([1e10, 1.0, 1.0, 1.0, 1.0, 1.0], pa.float64()),
        }
    )
    pq.write_table(tbl, pq_path)

    row_ids = np.arange(6, dtype=np.int64)
    fold_of_row = np.array([0, 0, 1, 1, 2, 2], dtype=np.int16)
    cov_ids = np.array([10], dtype=np.int64)
    is_bin = np.array([False], dtype=np.bool_)
    unknown = np.array([False], dtype=np.bool_)

    stats = native.parquet_multi_fold_stats(
        str(pq_path), row_ids, fold_of_row, 3, cov_ids, is_bin, unknown, None, 2
    )
    assert stats is not None
    # Fold 0 holds out rows 0 and 1, so train\fold_0 has rows 2,3,4,5 (each 1.0 => sum_sq == 4.0).
    present_0, nonzero_0, max_abs_0, all_ones_0, sum_sq_0, _ = stats[0]
    assert int(present_0[0]) == 4
    assert int(nonzero_0[0]) == 4
    assert float(max_abs_0[0]) == pytest.approx(1.0)
    assert bool(all_ones_0[0]) is True
    assert float(sum_sq_0[0]) == pytest.approx(4.0, rel=1e-12)


def test_parquet_streaming_aborts_cleanly_on_f32_and_scale_overflow(tmp_path: Path) -> None:
    native = native_module()
    assert native is not None

    # 1. f64 > f32::MAX
    big_path = tmp_path / "big.parquet"
    pq.write_table(
        pa.table(
            {
                "row_id": pa.array([0], pa.int64()),
                "covariate_id": pa.array([10], pa.int64()),
                "value": pa.array([1e100], pa.float64()),
            }
        ),
        big_path,
    )
    # 2. Duplicate sum overflowing f32::MAX
    dup_path = tmp_path / "dup_overflow.parquet"
    pq.write_table(
        pa.table(
            {
                "row_id": pa.array([0, 0], pa.int64()),
                "covariate_id": pa.array([10, 10], pa.int64()),
                "value": pa.array([2e38, 2e38], pa.float32()),
            }
        ),
        dup_path,
    )
    # 3. Finite f32 value overflowing upon division by scale
    scale_path = tmp_path / "scale_overflow.parquet"
    pq.write_table(
        pa.table(
            {
                "row_id": pa.array([0], pa.int64()),
                "covariate_id": pa.array([10], pa.int64()),
                "value": pa.array([1e30], pa.float32()),
            }
        ),
        scale_path,
    )

    row_ids = np.array([0], dtype=np.int64)
    cov_ids = np.array([10], dtype=np.int64)
    is_bin = np.array([False], dtype=np.bool_)

    for path, sc in ((big_path, 1.0), (dup_path, 1.0), (scale_path, 1e-10)):
        scale = np.array([sc], dtype=np.float64)
        weights = np.array([1.0], dtype=np.float64)
        assert (
            native.parquet_linear_dot(str(path), row_ids, cov_ids, is_bin, scale, weights, 2)
            is None
        )
        assert (
            native.parquet_stream_csc_bands(
                str(path),
                row_ids,
                cov_ids,
                is_bin,
                scale,
                np.array([1], dtype=np.int64),
                np.array([False], dtype=np.bool_),
                np.array([0, 1], dtype=np.int64),
                None,
                None,
                2,
            )
            is None
        )

    # Also check Python-fed accumulators directly.
    dot_acc = native.ParquetLinearDotAccumulator(
        row_ids, cov_ids, is_bin, np.array([1e-10]), np.array([1.0])
    )
    ok = dot_acc.update_batch(
        np.array([0], dtype=np.int64),
        np.array([10], dtype=np.int64),
        np.array([1e30], dtype=np.float32),
    )
    assert not ok or dot_acc.finish() is None

    band_acc = native.CscBandStreamer(
        row_ids,
        cov_ids,
        is_bin,
        np.array([1e-10]),
        np.array([1], dtype=np.int64),
        np.array([False], dtype=np.bool_),
        np.array([0, 1], dtype=np.int64),
    )
    ok_b = band_acc.push_batch(
        np.array([0], dtype=np.int64),
        np.array([10], dtype=np.int64),
        np.array([1e30], dtype=np.float32),
    )
    assert not ok_b or not band_acc.finish_push()


def test_binary_single_record_and_stored_zero_parity_across_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = native_module()
    assert native is not None

    n_rows = 40
    outcome = np.array([i % 4 == 0 for i in range(n_rows)], dtype=np.bool_)
    # Cov 10 (is_binary=True): single record value=2.0 on even rows (must NOT clamp to 1.0).
    # Cov 11 (is_binary=True): duplicate [0.5, 0.5] on rows 0..19 (must clamp to 1.0).
    # Cov 12 (is_binary=True): stored 0.0 on rows 0..19 (must report count=0, mean=0, sd=0).
    cov_rows: list[int] = []
    cov_cols: list[int] = []
    cov_vals: list[float] = []
    for r in range(n_rows):
        if r % 2 == 0:
            cov_rows.append(r)
            cov_cols.append(10)
            cov_vals.append(2.0)
        if r < 20:
            cov_rows.extend([r, r, r])
            cov_cols.extend([11, 11, 12])
            cov_vals.extend([0.5, 0.5, 0.0])

    ref = _make_ref([10, 11, 12], is_binary=[True, True, True])
    in_mem = _make_prediction_data(
        tmp_path,
        n_rows=n_rows,
        outcome=outcome,
        cov_rows=cov_rows,
        cov_cols=cov_cols,
        cov_vals=cov_vals,
        ref_tbl=ref,
        disk_backed=False,
    )
    disk = _make_prediction_data(
        tmp_path,
        n_rows=n_rows,
        outcome=outcome,
        cov_rows=cov_rows,
        cov_cols=cov_cols,
        cov_vals=cov_vals,
        ref_tbl=ref,
        disk_backed=True,
    )

    # 1. covariate_summary parity: native CSR vs native Parquet vs pure-Python fallback
    s_mem = _covariate_summary(in_mem)
    s_disk = _covariate_summary(disk)
    monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
    s_py_mem = _covariate_summary(in_mem)
    s_py_disk = _covariate_summary(disk)
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)

    for other in (s_disk, s_py_mem, s_py_disk):
        assert s_mem.column("covariate_id").to_pylist() == other.column("covariate_id").to_pylist()
        for col in ("count", "count_outcome", "count_no_outcome"):
            assert s_mem.column(col).to_pylist() == other.column(col).to_pylist()
        for col in (
            "mean",
            "sd",
            "mean_outcome",
            "sd_outcome",
            "mean_no_outcome",
            "sd_no_outcome",
        ):
            np.testing.assert_allclose(
                s_mem.column(col).to_numpy(),
                other.column(col).to_numpy(),
                rtol=1e-12,
                atol=1e-12,
            )

    # Verify cov 12 (stored 0.0) has count=0, mean=0.0, sd=0.0 and cov 10 (single 2.0) has mean=1.0
    by_id = {row["covariate_id"]: row for row in s_mem.to_pylist()}
    assert by_id[12]["count_outcome"] == 0
    assert by_id[12]["count_no_outcome"] == 0
    assert by_id[12]["mean_outcome"] == 0.0
    assert by_id[12]["sd_outcome"] == 0.0
    # All outcome rows (r % 4 == 0) are even (value=2.0) => mean_outcome = 2.0, overall mean = 1.0
    assert by_id[10]["mean_outcome"] == pytest.approx(2.0)
    assert by_id[10]["mean"] == pytest.approx(1.0)

    # 2. parquet_linear_dot matches CSR dot product identically on single-record 2.0 binary col
    pq_path = disk.covariate_data._path
    assert pq_path is not None
    row_ids = np.arange(n_rows, dtype=np.int64)
    weights = np.array([0.7, -0.3, 1.5], dtype=np.float64)
    scale = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    cov_ids = np.array([10, 11, 12], dtype=np.int64)
    dot_pq = native.parquet_linear_dot(
        str(pq_path),
        row_ids,
        cov_ids,
        np.array([True, True, True], dtype=np.bool_),
        scale,
        weights,
        2,
    )
    assert dot_pq is not None
    csr = in_mem.covariate_data._to_csr(row_ids=row_ids, covariate_ids=cov_ids)
    np.testing.assert_allclose(dot_pq, csr @ weights, rtol=1e-6, atol=1e-6)


def test_survival_cloglog_separation_checked_before_newton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Perfectly separated risks: events all have high risk, non-events all have low risk.
    days = np.array([50, 60, 70, 80, 365, 365, 365, 365], dtype=np.int64)
    events = np.array([True, True, True, True, False, False, False, False], dtype=np.bool_)
    risks = np.array([[0.85], [0.90], [0.92], [0.95], [0.05], [0.08], [0.10], [0.12]])
    persons = np.arange(8, dtype=np.intp)
    kernel = SurvivalKernel(days, events, risks, (365,), person_index=persons, smoothed=False)
    counts = np.ones(8, dtype=np.int64)

    slope_key = ("calibration_slope", 365)
    slope_idx = kernel.names.index(slope_key)
    point_nat = kernel.metrics()
    assert np.isnan(point_nat.values[slope_idx])
    assert "separates" in point_nat.reasons[slope_idx]

    est_nat = kernel.metrics(counts.astype(np.float64))
    monkeypatch.setenv("PROGNOS_DISABLE_NATIVE", "1")
    kernel_py = SurvivalKernel(days, events, risks, (365,), person_index=persons, smoothed=False)
    point_py = kernel_py.metrics()
    est_py = kernel_py.metrics(counts.astype(np.float64))
    monkeypatch.delenv("PROGNOS_DISABLE_NATIVE", raising=False)

    assert np.isnan(point_py.values[slope_idx])
    assert point_nat.reasons[slope_idx] == point_py.reasons[slope_idx]
    assert np.isnan(est_nat.values[slope_idx])
    assert np.isnan(est_py.values[slope_idx])


def test_rust_input_validation_guards(tmp_path: Path) -> None:
    native = native_module()
    assert native is not None

    pq_path = tmp_path / "valid.parquet"
    pq.write_table(
        pa.table(
            {
                "row_id": pa.array([0, 1], pa.int64()),
                "covariate_id": pa.array([10, 10], pa.int64()),
                "value": pa.array([1.0, 2.0], pa.float32()),
            }
        ),
        pq_path,
    )

    # Duplicate IDs rejected in FastLookup::try_from_ids (None in parquet_fast, ValueError in acc)
    assert (
        native.parquet_covariate_summary(
            str(pq_path),
            np.array([0, 0], dtype=np.int64),
            np.array([True, False], dtype=np.bool_),
            np.array([10], dtype=np.int64),
            np.array([False], dtype=np.bool_),
            2,
        )
        is None
    )
    with pytest.raises(ValueError, match="duplicate"):
        native.CovariateSummaryAccumulator(
            np.array([0, 0], dtype=np.int64),
            np.array([True, False], dtype=np.bool_),
            np.array([10], dtype=np.int64),
            np.array([False], dtype=np.bool_),
        )

    # fold_of_row < -1 rejected in parquet_multi_fold_stats
    with pytest.raises(ValueError, match="fold_of_row"):
        native.parquet_multi_fold_stats(
            str(pq_path),
            np.array([0, 1], dtype=np.int64),
            np.array([-2, 0], dtype=np.int16),
            2,
            np.array([10], dtype=np.int64),
            np.array([False], dtype=np.bool_),
            np.array([False], dtype=np.bool_),
            None,
            2,
        )

    # CsrStreamBuilder::finish rejects incomplete non-monotone fill
    builder = native.CsrStreamBuilder(
        np.array([0, 1], dtype=np.int64),
        np.array([10], dtype=np.int64),
        np.array([False], dtype=np.bool_),
        True,
    )
    builder.count_batch(np.array([1, 0], dtype=np.int64))
    builder.prepare_fill()
    builder.fill_batch(
        np.array([1], dtype=np.int64),
        np.array([10], dtype=np.int64),
        np.array([1.0], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="fill_batch"):
        builder.finish()

    # expand_concept_bucket rejects malformed edge_offsets
    with pytest.raises(ValueError, match="edge_offsets"):
        native.expand_concept_bucket(
            np.array([0], dtype=np.int32),
            np.array([100], dtype=np.int64),
            np.array([1], dtype=np.uint64),
            np.array([100], dtype=np.int64),
            np.array([0, 5], dtype=np.int64),
            np.array([200], dtype=np.int64),
            None,
            1,
            False,
        )

    # filter_row_key_by_flag rejects row > i32::MAX
    with pytest.raises(ValueError, match="int32"):
        native.filter_row_key_by_flag(
            [np.array([2**31], dtype=np.int64)],
            [np.array([10], dtype=np.int64)],
            [np.array([1], dtype=np.uint8)],
        )


def test_auto_search_variance_handles_non_finite_scorer_without_assertion_error() -> None:
    pytest.importorskip("cyclops")
    rng = np.random.default_rng(123)
    n = 60
    x = csr_matrix(rng.binomial(1, 0.3, size=(n, 5)).astype(np.float64))
    y = np.array([i % 5 == 0 for i in range(n)], dtype=np.bool_)
    days = np.full(n, 365, dtype=np.int64)
    persons = np.arange(n, dtype=np.int64)
    ref = _make_ref([1, 2, 3, 4, 5], is_binary=[True] * 5)
    features = Features.from_csr(x, ref, row_ids=persons)
    folds = [
        np.arange(0, 20, dtype=np.int64),
        np.arange(20, 40, dtype=np.int64),
        np.arange(40, 60, dtype=np.int64),
    ]

    def _nan_scorer(_risk: NDArray[np.float64], _outcome: NDArray[np.bool_]) -> float:
        return float("nan")

    variances, cv = auto_search_variance(
        pg.LogisticRegression(penalty="lasso"),
        pg.LogUniform(1e-4, 10.0),
        (),
        features,
        y,
        days,
        persons,
        folds,
        scorer=_nan_scorer,
        seed=42,
        threads=1,
    )
    assert len(variances) >= 1
    assert 0 <= cv.selected < len(variances)
    assert cv.risk.shape == (n,)


def test_fit_cox_rejects_placeholder_with_missing_linear_predictor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import prognos._backends.cyclops as cyc_mod

    n = 20
    empty = csr_matrix((n, 3), dtype=np.float64)
    ref = _make_ref([1, 2, 3], is_binary=[True] * 3)
    td = TrainingData(
        features=Features.from_csr(empty, ref, row_ids=np.arange(n, dtype=np.int64)),
        outcome=np.array([i % 4 == 0 for i in range(n)], dtype=np.bool_),
        days_at_risk=np.full(n, 100, dtype=np.int64),
        validation=None,
        seed=42,
        threads=1,
    )

    def _fake_fit_linear(*_args: object, **_kwargs: object) -> LinearFit:
        return LinearFit(
            intercept=None,
            coefficients=np.array([0.5, 0.0, -0.2], dtype=np.float64),
            log_likelihood=-10.0,
            iterations=5,
            linear_predictor=None,
        )

    monkeypatch.setattr(cyc_mod, "fit_linear", _fake_fit_linear)
    with pytest.raises(DataError, match="linear predictor"):
        fit_cox(
            pg.CoxRegression(penalty="lasso", variance=0.1, tolerance=1e-6, max_iterations=100),
            td,
        )


def test_predict_uniformly_rejects_duplicate_rows(tmp_path: Path) -> None:
    pytest.importorskip("cyclops")
    n_rows = 40
    outcome = np.array([i % 4 == 0 for i in range(n_rows)], dtype=np.bool_)
    cov_rows = [r for r in range(n_rows) if r % 2 == 0]
    cov_cols = [10] * len(cov_rows)
    cov_vals = [1.0] * len(cov_rows)
    ref = _make_ref([10], is_binary=[True])
    in_mem = _make_prediction_data(
        tmp_path,
        n_rows=n_rows,
        outcome=outcome,
        cov_rows=cov_rows,
        cov_cols=cov_cols,
        cov_vals=cov_vals,
        ref_tbl=ref,
        disk_backed=False,
    )
    disk = _make_prediction_data(
        tmp_path,
        n_rows=n_rows,
        outcome=outcome,
        cov_rows=cov_rows,
        cov_cols=cov_cols,
        cov_vals=cov_vals,
        ref_tbl=ref,
        disk_backed=True,
    )
    part = pg.split(in_mem, seed=42)
    model = pg.fit(pg.LogisticRegression(variance=0.1), in_mem, part, seed=42, threads=1)
    # Very tiny variance produces an intercept-only model (0 active covariates).
    intercept_only = pg.fit(pg.LogisticRegression(variance=1e-9), in_mem, part, seed=42, threads=1)

    dup_rows = np.array([part.test[0], part.test[1], part.test[0]], dtype=np.int64)
    for m in (model, intercept_only):
        for dataset in (in_mem, disk):
            with pytest.raises(DataError, match="duplicate"):
                pg.predict(m, dataset, rows=dup_rows)


def test_fitted_scaling_float32_overflow_promotes_to_float64_and_step_order() -> None:
    # 1. Float32 scaling overflow promotes back to finite float64
    ref = _make_ref([10], is_binary=[False])
    train_csr = csr_matrix(np.array([[1e-10], [0.0]], dtype=np.float32))
    fitted = fit_normalize_max(Features.from_csr(train_csr, ref, row_ids=np.array([0, 1])))
    assert isinstance(fitted, FittedScaling)

    test_csr = csr_matrix(np.array([[1e30], [1e-10]], dtype=np.float32))
    transformed = fitted.transform(Features.from_csr(test_csr, ref, row_ids=np.array([0, 1])))
    mat = transformed.to_csr()
    assert mat.data.dtype == np.float64
    assert bool(np.all(np.isfinite(mat.data)))
    assert float(mat.data[0]) == pytest.approx(1e40, rel=1e-6)

    # 2. RemoveRareCovariates after Normalize must not use pre-scaling streaming path
    assert not can_stream_steps_to_cyclops(
        (Normalize(method="max"), RemoveRareCovariates(min_fraction=0.1))
    )
    assert can_stream_steps_to_cyclops(
        (RemoveRareCovariates(min_fraction=0.1), Normalize(method="max"))
    )


def test_stream_linear_predictor_with_f32_overflow_returns_none(tmp_path: Path) -> None:
    pq_path = tmp_path / "ovf.parquet"
    pq.write_table(
        pa.table(
            {
                "row_id": pa.array([0], pa.int64()),
                "covariate_id": pa.array([10], pa.int64()),
                "value": pa.array([1e30], pa.float32()),
            }
        ),
        pq_path,
    )
    ref = _make_ref([10], is_binary=[False])
    scale_step = FittedScaling([10], [1e-10])
    est = LogisticFitted(
        intercept=0.0,
        coefficients=np.array([1.0], dtype=np.float64),
        covariate_ids=np.array([10], dtype=np.int64),
    )
    assert (
        stream_linear_predictor_from_parquet(
            pq_path,
            row_ids=np.array([0], dtype=np.int64),
            data_reference=ref,
            fitted_estimator=est,
            fitted_steps=(scale_step,),
            max_threads=1,
        )
        is None
    )


def test_scale_benchmark_cli_out_includes_budget_violations(tmp_path: Path) -> None:
    pytest.importorskip("lightgbm")
    from tools.scale_benchmark import main

    out_path = tmp_path / "bench.json"
    rc = main(
        [
            "--tier",
            "smoke",
            "--estimator",
            "lightgbm",
            "--threads",
            "2",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert "budget_violations" in payload
    assert payload["budget_violations"] == []
    assert payload["stages"]["fit_lightgbm"]["tuned"] is False
    assert payload["stages"]["fit_lightgbm"]["variance"] is None
    assert "rss_gb" in payload["stages"]["save_load"]
