"""Unit tests for EventArrays and shared PyTorch backend contracts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from prognos._backends._torch_types import (
    BinaryLogLoss,
    TokenBatch,
    TorchModelConfig,
    check_finite_features,
    covariate_ids_of,
    resolve_device,
)
from prognos._engine.events import EventArrays, events_from_parquet, events_from_table
from prognos._errors import DataError, SpecError
from prognos.extend import Features


def _sample_table() -> pa.Table:
    return pa.table(
        {
            "row_id": pa.array([10, 10, 10, 20, 20, 30], pa.int64()),
            "covariate_id": pa.array([101, 202, 201, 101, 201, 202], pa.int64()),
            "value": pa.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], pa.float64()),
            "day_offset": pa.array([None, -5, -20, None, -1, -100], pa.int32()),
        }
    )


def _row_events(ev: EventArrays, row_pos: int) -> list[tuple[int, int, float]]:
    start, end = int(ev.indptr[row_pos]), int(ev.indptr[row_pos + 1])
    return [
        (int(ev.indices[k]), int(ev.day_offsets[k]), float(ev.data[k])) for k in range(start, end)
    ]


def test_events_from_table_and_parquet_sort_and_skip_nulls(tmp_path: Path) -> None:
    table = _sample_table()
    row_ids = np.array([10, 20, 30, 40], dtype=np.int64)
    cov_ids = np.array([101, 201, 202], dtype=np.int64)

    ev = events_from_table(table, row_ids=row_ids, covariate_ids=cov_ids)
    assert ev is not None
    assert (ev.n_rows, ev.n_cols, ev.nnz) == (4, 3, 4)
    assert ev.event_columns.tolist() == [False, True, True]
    assert _row_events(ev, 0) == [(1, -20, 1.0), (2, -5, 1.0)]
    assert _row_events(ev, 1) == [(1, -1, 1.0)]
    assert _row_events(ev, 2) == [(2, -100, 1.0)]
    assert _row_events(ev, 3) == []

    # Arrays are read-only once constructed.
    for arr in (ev.indptr, ev.indices, ev.data, ev.day_offsets, ev.event_columns):
        assert not arr.flags.writeable

    # Streaming Parquet with small batches yields the exact same arrays.
    pq_path = tmp_path / "cov.parquet"
    pq.write_table(table, pq_path)
    ev_pq = events_from_parquet(pq_path, row_ids=row_ids, covariate_ids=cov_ids, batch_rows=2)
    assert ev_pq is not None
    assert np.array_equal(ev_pq.indptr, ev.indptr)
    assert np.array_equal(ev_pq.indices, ev.indices)
    assert np.array_equal(ev_pq.day_offsets, ev.day_offsets)
    assert np.array_equal(ev_pq.data, ev.data)
    assert np.array_equal(ev_pq.event_columns, ev.event_columns)


def test_events_returns_none_when_undated_and_keeps_columns_on_empty_row_slice(
    tmp_path: Path,
) -> None:
    no_col = pa.table(
        {
            "row_id": pa.array([0], pa.int64()),
            "covariate_id": pa.array([1], pa.int64()),
            "value": pa.array([1.0]),
        }
    )
    all_null = _sample_table().set_column(3, "day_offset", pa.nulls(6, pa.int32()))
    row_ids = np.array([10], dtype=np.int64)
    cov_ids = np.array([101, 201, 202], dtype=np.int64)

    assert events_from_table(no_col, row_ids=row_ids, covariate_ids=cov_ids) is None
    assert events_from_table(all_null, row_ids=row_ids, covariate_ids=cov_ids) is None

    pq_path = tmp_path / "all_null.parquet"
    pq.write_table(all_null, pq_path)
    assert events_from_parquet(pq_path, row_ids=row_ids, covariate_ids=cov_ids) is None

    # Empty row selection on dated table retains event_columns metadata.
    ev = events_from_table(
        _sample_table(), row_ids=np.array([999], dtype=np.int64), covariate_ids=cov_ids
    )
    assert ev is not None and (ev.n_rows, ev.nnz) == (1, 0)
    assert ev.event_columns.tolist() == [False, True, True]


def test_event_arrays_transforms() -> None:
    ev = events_from_table(
        _sample_table(),
        row_ids=np.array([10, 20, 30], dtype=np.int64),
        covariate_ids=np.array([101, 201, 202], dtype=np.int64),
    )
    assert ev is not None

    # take_rows reorders and subsets cleanly, including empty selection.
    taken = ev.take_rows(np.array([2, 0], dtype=np.int64))
    assert _row_events(taken, 0) == [(2, -100, 1.0)]
    assert _row_events(taken, 1) == [(1, -20, 1.0), (2, -5, 1.0)]
    empty = ev.take_rows(np.empty(0, dtype=np.int64))
    assert (empty.n_rows, empty.nnz) == (0, 0)

    # filter_columns remaps indices and drops filtered events.
    kept = ev.filter_columns(np.array([0, 2], dtype=np.int64))
    assert kept.event_columns.tolist() == [False, True]
    assert _row_events(kept, 0) == [(1, -5, 1.0)]
    assert _row_events(kept, 1) == []
    assert _row_events(kept, 2) == [(1, -100, 1.0)]

    # scale_values and robust_scale_values match expected formulas.
    scaled = ev.scale_values(np.array([1.0, 2.0, 4.0]))
    assert _row_events(scaled, 0) == [(1, -20, 0.5), (2, -5, 0.25)]
    robust = ev.robust_scale_values(
        np.array([False, True, False]), np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0])
    )
    assert robust.data[0] == pytest.approx(1.0 / np.sqrt(1.0 + (1.0 / 3.0) ** 2))
    assert robust.data[1] == pytest.approx(1.0)

    # append_static_columns appends False flags only.
    extended = ev.append_static_columns(2)
    assert extended.event_columns.tolist() == [False, True, True, False, False]


def test_torch_types_config_and_validation() -> None:
    cfg = TorchModelConfig(
        arch="transformer",
        n_features=5,
        params={
            "blocks": 2,
            "token_size": 16,
            "heads": 4,
            "attention_dropout": 0.1,
            "feedforward_dropout": 0.2,
            "max_events": 64,
        },
        batch_size=32,
        device="cpu",
        has_temporal_events=True,
    )
    rebuilt = TorchModelConfig.from_dict(cfg.to_dict())
    assert rebuilt == cfg

    bad_div = cfg.to_dict()
    bad_div["params"] = {**cfg.params, "token_size": 15}
    with pytest.raises(DataError, match="divisible"):
        TorchModelConfig.from_dict(bad_div)

    bad_zero = TorchModelConfig(
        arch="mlp",
        n_features=0,
        params={"layers": 2, "hidden_size": 32, "embedding_size": 16, "dropout": 0.0},
        batch_size=16,
        device="cpu",
        has_temporal_events=False,
        constant_risk=0.25,
    ).to_dict()
    assert TorchModelConfig.from_dict(bad_zero).constant_risk == 0.25
    bad_zero["constant_risk"] = 1.5
    with pytest.raises(DataError, match="constant_risk"):
        TorchModelConfig.from_dict(bad_zero)

    bad_extra = cfg.to_dict()
    bad_extra["extra"] = 1
    with pytest.raises(DataError, match="unexpected or missing keys"):
        TorchModelConfig.from_dict(bad_extra)


def test_torch_runtime_contracts() -> None:
    torch = pytest.importorskip("torch")
    from scipy.sparse import csr_matrix

    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in ("cuda", "mps", "cpu")
    with pytest.raises(SpecError, match="Invalid PyTorch device"):
        resolve_device("not_a_device_99")
    if not torch.cuda.is_available():
        with pytest.raises(DataError, match="CUDA is not available"):
            resolve_device("cuda")

    loss = BinaryLogLoss()
    logits = torch.tensor([0.0, 2.0])
    targets = torch.tensor([0.0, 1.0])
    mean_loss = loss.compute(logits, targets)
    assert mean_loss.ndim == 0 and float(mean_loss) > 0.0
    probs = loss.predict_risk(logits)
    assert probs.shape == (2,) and torch.allclose(probs[0], torch.tensor(0.5))
    bias = loss.initial_bias(np.array([True, False, False, False]))
    assert bias == pytest.approx(np.log(0.25 / 0.75))

    batch = TokenBatch(
        feature_ids=torch.tensor([[1, 0]]),
        feature_values=torch.tensor([[1.0, 0.0]]),
        mask=torch.tensor([[True, False]]),
        day_offsets=None,
        has_time=None,
        lengths=torch.tensor([1]),
    )
    assert batch.to(torch.device("cpu")).feature_ids.device.type == "cpu"

    ref = pa.table({"covariate_id": pa.array([101, 202], pa.int64())})
    ok = Features.from_csr(csr_matrix([[1.0, 2.0]]), ref)
    assert covariate_ids_of(ok).tolist() == [101, 202]
    check_finite_features(ok)
    bad = Features.from_csr(csr_matrix([[np.nan, 2.0]]), ref)
    with pytest.raises(DataError, match="infinite or NaN"):
        check_finite_features(bad)


def test_events_from_table_selected_rows_only_avoids_leakage() -> None:
    table = pa.table(
        {
            "row_id": pa.array([10, 20], pa.int64()),
            "covariate_id": pa.array([101, 202], pa.int64()),
            "value": pa.array([1.0, 1.0], pa.float64()),
            "day_offset": pa.array([None, -15], pa.int32()),
        }
    )
    cov_ids = np.array([101, 202], dtype=np.int64)

    all_rows_ev = events_from_table(
        table,
        row_ids=np.array([10], dtype=np.int64),
        covariate_ids=cov_ids,
    )
    assert all_rows_ev is not None
    assert all_rows_ev.event_columns.tolist() == [False, True]

    selected_ev = events_from_table(
        table,
        row_ids=np.array([10], dtype=np.int64),
        covariate_ids=cov_ids,
        selected_rows_only=True,
    )
    assert selected_ev is None

    empty_predict_ev = events_from_table(
        table,
        row_ids=np.array([999], dtype=np.int64),
        covariate_ids=cov_ids,
        selected_rows_only=False,
    )
    assert empty_predict_ev is not None
    assert empty_predict_ev.nnz == 0
    assert empty_predict_ev.event_columns.tolist() == [False, True]

    empty_selected_ev = events_from_table(
        table,
        row_ids=np.array([999], dtype=np.int64),
        covariate_ids=cov_ids,
        selected_rows_only=True,
    )
    assert empty_selected_ev is None

    # Column-level leakage: selected row 10 only has dated event on covariate 101,
    # whereas unselected row 20 has dated event on covariate 202.
    col_table = pa.table(
        {
            "row_id": pa.array([10, 20], pa.int64()),
            "covariate_id": pa.array([101, 202], pa.int64()),
            "value": pa.array([1.0, 1.0], pa.float64()),
            "day_offset": pa.array([-5, -15], pa.int32()),
        }
    )
    col_all = events_from_table(
        col_table,
        row_ids=np.array([10], dtype=np.int64),
        covariate_ids=cov_ids,
        selected_rows_only=False,
    )
    assert col_all is not None
    assert col_all.event_columns.tolist() == [True, True]

    col_selected = events_from_table(
        col_table,
        row_ids=np.array([10], dtype=np.int64),
        covariate_ids=cov_ids,
        selected_rows_only=True,
    )
    assert col_selected is not None
    assert col_selected.event_columns.tolist() == [True, False]


def test_events_from_table_extreme_int32_day_offsets_no_overflow() -> None:
    from prognos._backends.torch_data import _ensure_sorted_events

    cov_ids = np.array([101, 202], dtype=np.int64)
    row_ids = np.array([10], dtype=np.int64)

    unsorted_table = pa.table(
        {
            "row_id": pa.array([10, 10, 10], pa.int64()),
            "covariate_id": pa.array([202, 202, 101], pa.int64()),
            "value": pa.array([1.0, 2.0, 1.0], pa.float64()),
            "day_offset": pa.array([2_000_000_000, -2_000_000_000, None], pa.int32()),
        }
    )
    ev = events_from_table(
        unsorted_table,
        row_ids=row_ids,
        covariate_ids=cov_ids,
        selected_rows_only=True,
    )
    assert ev is not None
    assert ev.day_offsets.tolist() == [-2_000_000_000, 2_000_000_000]
    assert ev.indices.tolist() == [1, 1]
    assert ev.data.tolist() == [2.0, 1.0]
    assert ev.event_columns.tolist() == [False, True]

    sorted_table = pa.table(
        {
            "row_id": pa.array([10, 10, 10], pa.int64()),
            "covariate_id": pa.array([202, 202, 101], pa.int64()),
            "value": pa.array([2.0, 1.0, 1.0], pa.float64()),
            "day_offset": pa.array([-2_000_000_000, 2_000_000_000, None], pa.int32()),
        }
    )
    ev_sorted = events_from_table(
        sorted_table,
        row_ids=row_ids,
        covariate_ids=cov_ids,
        selected_rows_only=True,
    )
    assert ev_sorted is not None
    assert ev_sorted.day_offsets.tolist() == [-2_000_000_000, 2_000_000_000]

    checked_indices, checked_data, checked_days = _ensure_sorted_events(ev_sorted, 1)
    assert checked_indices.tolist() == [1, 1]
    assert checked_data.tolist() == [2.0, 1.0]
    assert checked_days.tolist() == [-2_000_000_000, 2_000_000_000]

    manual_unsorted = EventArrays(
        indptr=np.array([0, 2], dtype=np.int64),
        indices=np.array([1, 1], dtype=np.int32),
        data=np.array([1.0, 2.0], dtype=np.float64),
        day_offsets=np.array([2_000_000_000, -2_000_000_000], dtype=np.int32),
        event_columns=np.array([False, True], dtype=np.bool_),
    )
    sorted_indices, sorted_data, sorted_days = _ensure_sorted_events(manual_unsorted, 1)
    assert sorted_indices.tolist() == [1, 1]
    assert sorted_data.tolist() == [2.0, 1.0]
    assert sorted_days.tolist() == [-2_000_000_000, 2_000_000_000]
