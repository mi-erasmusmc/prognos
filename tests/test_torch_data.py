"""Unit and Hypothesis property tests for PyTorch TokenDataset and batch collation."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.sparse import csr_matrix

from prognos._backends.torch_data import TokenDataset, collate_token_batch, iter_batches
from prognos._engine.events import EventArrays, events_from_table
from prognos._errors import DataError, SpecError
from prognos.extend import Features

pytestmark = pytest.mark.torch


def _make_reference(
    cov_ids: list[int],
    *,
    missing_means_zero: list[bool] | None = None,
    is_binary: list[bool] | None = None,
) -> pa.Table:
    columns: dict[str, pa.Array] = {"covariate_id": pa.array(cov_ids, pa.int64())}
    if missing_means_zero is not None:
        columns["missing_means_zero"] = pa.array(missing_means_zero, pa.bool_())
    if is_binary is not None:
        columns["is_binary"] = pa.array(is_binary, pa.bool_())
    return pa.table(columns)


def _csr_with_explicit_zeros(
    rows: list[int],
    cols: list[int],
    vals: list[float],
    shape: tuple[int, int],
) -> csr_matrix:
    """Build a canonical CSR matrix preserving explicit stored 0.0 entries."""
    n_rows, n_cols = shape
    grouped: list[list[tuple[int, float]]] = [[] for _ in range(n_rows)]
    for r, c, v in zip(rows, cols, vals, strict=True):
        grouped[r].append((c, v))
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    for entries in grouped:
        entries.sort(key=lambda item: item[0])
        for c, v in entries:
            indices.append(c)
            data.append(v)
        indptr.append(len(indices))
    matrix = csr_matrix(
        (
            np.array(data, dtype=np.float64),
            np.array(indices, dtype=np.int32),
            np.array(indptr, dtype=np.int32),
        ),
        shape=(n_rows, n_cols),
    )
    matrix.has_sorted_indices = True
    return matrix


def test_non_temporal_token_mapping_and_zero_semantics() -> None:
    torch = pytest.importorskip("torch")
    # Col 0: binary + missing_means_zero=True -> stored 0.0 DROPPED
    # Col 1: numeric + missing_means_zero=False -> stored 0.0 KEPT
    # Col 2: numeric + missing_means_zero=True -> stored 0.0 KEPT
    # Col 3: binary + missing_means_zero=False -> stored 0.0 KEPT
    ref = _make_reference(
        [10, 20, 30, 40],
        missing_means_zero=[True, False, True, False],
        is_binary=[True, False, False, True],
    )
    csr = _csr_with_explicit_zeros(
        rows=[0, 0, 0, 0, 1, 1],
        cols=[0, 1, 2, 3, 0, 1],
        vals=[0.0, 0.0, 0.0, 0.0, 1.0, -2.5],
        shape=(2, 4),
    )
    features = Features.from_csr(csr, ref)
    ds = TokenDataset(features, temporal=False)

    assert len(ds) == 2
    assert ds.n_features == 4
    assert ds.has_temporal_events is False
    assert ds.lengths.tolist() == [3, 2]
    assert not ds.lengths.flags.writeable

    batch = collate_token_batch(ds, [0, 1])
    assert batch.feature_ids.dtype == torch.int64
    assert batch.feature_values.dtype == torch.float32
    assert batch.mask.dtype == torch.bool
    assert batch.lengths.dtype == torch.int64
    assert batch.day_offsets is None
    assert batch.has_time is None

    # 1-based feature IDs; col 0 stored 0.0 dropped on row 0, cols 1..3 kept.
    assert batch.feature_ids.tolist() == [[2, 3, 4], [1, 2, 0]]
    np.testing.assert_allclose(batch.feature_values.numpy(), [[0.0, 0.0, 0.0], [1.0, -2.5, 0.0]])
    assert batch.mask.tolist() == [[True, True, True], [True, True, False]]
    assert batch.lengths.tolist() == [3, 2]


def test_minimal_reference_defaults_to_binary_missing_means_zero() -> None:
    torch = pytest.importorskip("torch")
    ref = _make_reference([101, 202])
    csr = _csr_with_explicit_zeros(rows=[0, 0], cols=[0, 1], vals=[0.0, 1.0], shape=(1, 2))
    ds = TokenDataset(Features.from_csr(csr, ref), temporal=True)

    # temporal=True with no events falls back to unordered set (has_temporal_events=False).
    assert ds.has_temporal_events is False
    batch = collate_token_batch(ds, [0])
    assert batch.feature_ids.tolist() == [[2]]
    np.testing.assert_allclose(batch.feature_values.numpy(), [[1.0]])
    assert batch.mask.tolist() == [[True]]
    assert batch.day_offsets is None
    assert batch.has_time is None
    assert batch.lengths.dtype == torch.int64


def test_temporal_truncation_keeps_static_and_orders_most_recent_events() -> None:
    torch = pytest.importorskip("torch")
    # Cols 0, 1 are static; cols 2, 3, 4 are dated events.
    ref = _make_reference(
        [100, 101, 200, 201, 202],
        missing_means_zero=[False, True, True, True, False],
        is_binary=[False, True, True, True, False],
    )
    # Include values on BOTH static and dated cols in CSR; dated cols in CSR must not
    # be duplicated as static tokens in temporal mode.
    csr = _csr_with_explicit_zeros(
        rows=[0, 0, 0, 0, 1, 1],
        cols=[0, 1, 2, 3, 0, 4],
        vals=[0.0, 1.0, 1.0, 1.0, 3.5, 7.0],
        shape=(2, 5),
    )
    features = Features.from_csr(csr, ref, row_ids=np.array([10, 20], dtype=np.int64))
    # Unsorted dated events passed directly (tests sorting + deterministic tie-break).
    # Row 0 has 5 dated events:
    #   (col=2, day=-30, val=1.0)
    #   (col=4, day=-10, val=5.0)
    #   (col=2, day=-10, val=2.0)  <-- same day -10 as col=4, smaller col
    #   (col=3, day=-2,  val=3.0)
    #   (col=2, day=-2,  val=4.0)
    # Sorted by (day asc, col asc):
    #   (2, -30, 1.0), (2, -10, 2.0), (4, -10, 5.0), (2, -2, 4.0), (3, -2, 3.0)
    # Keeping max_events=3 most recent keeps:
    #   (4, -10, 5.0), (2, -2, 4.0), (3, -2, 3.0)
    events = EventArrays(
        indptr=np.array([0, 5, 5], dtype=np.int64),
        indices=np.array([3, 2, 2, 4, 2], dtype=np.int32),
        data=np.array([3.0, 4.0, 1.0, 5.0, 2.0], dtype=np.float64),
        day_offsets=np.array([-2, -2, -30, -10, -10], dtype=np.int32),
        event_columns=np.array([False, False, True, True, True], dtype=np.bool_),
    )

    ds = TokenDataset(features, events=events, temporal=True, max_events=3)
    assert ds.has_temporal_events is True
    assert ds.lengths.tolist() == [5, 1]

    # Row 0: 2 static tokens (col 0 stored 0.0, col 1 val 1.0) + 3 most recent dated events.
    batch0 = collate_token_batch(ds, [0])
    assert batch0.feature_ids.tolist() == [[1, 2, 5, 3, 4]]
    np.testing.assert_allclose(batch0.feature_values.numpy(), [[0.0, 1.0, 5.0, 4.0, 3.0]])
    assert batch0.day_offsets is not None
    assert batch0.has_time is not None
    assert batch0.day_offsets.dtype == torch.float32
    assert batch0.has_time.dtype == torch.bool
    np.testing.assert_allclose(batch0.day_offsets.numpy(), [[0.0, 0.0, -10.0, -2.0, -2.0]])
    assert batch0.has_time.tolist() == [[False, False, True, True, True]]
    assert batch0.mask.tolist() == [[True, True, True, True, True]]
    assert batch0.lengths.tolist() == [5]

    # Row 1 has 0 dated events, yet has_temporal_events stays True (timing tensors non-None).
    batch1 = collate_token_batch(ds, [1])
    assert batch1.feature_ids.tolist() == [[1]]
    np.testing.assert_allclose(batch1.feature_values.numpy(), [[3.5]])
    assert batch1.day_offsets is not None
    assert batch1.has_time is not None
    np.testing.assert_allclose(batch1.day_offsets.numpy(), [[0.0]])
    assert batch1.has_time.tolist() == [[False]]
    assert batch1.lengths.tolist() == [1]


def test_temporal_mode_with_all_false_event_columns_disables_timing() -> None:
    pytest.importorskip("torch")
    ref = _make_reference([10, 20])
    features = Features.from_csr(csr_matrix([[1.0, 2.0]]), ref)
    events = EventArrays(
        indptr=np.array([0, 0], dtype=np.int64),
        indices=np.empty(0, dtype=np.int32),
        data=np.empty(0, dtype=np.float64),
        day_offsets=np.empty(0, dtype=np.int32),
        event_columns=np.array([False, False], dtype=np.bool_),
    )
    ds = TokenDataset(features, events=events, temporal=True)
    assert ds.has_temporal_events is False
    batch = collate_token_batch(ds, [0])
    assert batch.day_offsets is None
    assert batch.has_time is None
    assert batch.feature_ids.tolist() == [[1, 2]]


def test_attached_events_attribute_picked_up_automatically() -> None:
    pytest.importorskip("torch")
    ref = _make_reference([101, 201], missing_means_zero=[True, True], is_binary=[True, True])
    features = Features.from_csr(
        csr_matrix([[1.0, 1.0]]), ref, row_ids=np.array([10], dtype=np.int64)
    )
    table = pa.table(
        {
            "row_id": pa.array([10, 10], pa.int64()),
            "covariate_id": pa.array([101, 201], pa.int64()),
            "value": pa.array([1.0, 1.0], pa.float64()),
            "day_offset": pa.array([None, -7], pa.int32()),
        }
    )
    ev = events_from_table(
        table, row_ids=np.array([10], dtype=np.int64), covariate_ids=np.array([101, 201])
    )
    assert ev is not None

    # Simulate a Features subclass or wrapper carrying `_events`.
    class _FeaturesWithEvents:
        def __init__(self, inner: Features, attached: EventArrays) -> None:
            self._inner = inner
            self._events = attached

        @property
        def shape(self) -> tuple[int, int]:
            return self._inner.shape

        @property
        def reference(self) -> pa.Table:
            return self._inner.reference

        def to_csr(self) -> csr_matrix:
            return self._inner.to_csr()

    wrapped = _FeaturesWithEvents(features, ev)
    ds_temporal = TokenDataset(wrapped, temporal=True)  # type: ignore[arg-type]
    assert ds_temporal.has_temporal_events is True
    batch = collate_token_batch(ds_temporal, [0])
    assert batch.feature_ids.tolist() == [[1, 2]]
    assert batch.day_offsets is not None
    np.testing.assert_allclose(batch.day_offsets.numpy(), [[0.0, -7.0]])
    assert batch.has_time is not None and batch.has_time.tolist() == [[False, True]]

    # Non-temporal ignores attached events for timing.
    ds_plain = TokenDataset(wrapped, temporal=False)  # type: ignore[arg-type]
    assert ds_plain.has_temporal_events is False
    assert collate_token_batch(ds_plain, [0]).day_offsets is None


def test_empty_rows_and_zero_row_dataset() -> None:
    torch = pytest.importorskip("torch")
    ref = _make_reference([1, 2, 3])
    # Row 0: empty, Row 1: 2 tokens, Row 2: empty
    csr = csr_matrix([[0.0, 0.0, 0.0], [1.0, 0.0, 2.0], [0.0, 0.0, 0.0]])
    ds = TokenDataset(Features.from_csr(csr, ref))
    assert ds.lengths.tolist() == [0, 2, 0]

    # Batch of ONLY empty rows: L == 1, lengths == 0, mask all False.
    empty_batch = collate_token_batch(ds, [0, 2])
    assert empty_batch.feature_ids.shape == (2, 1)
    assert empty_batch.feature_ids.tolist() == [[0], [0]]
    np.testing.assert_allclose(empty_batch.feature_values.numpy(), [[0.0], [0.0]])
    assert empty_batch.mask.tolist() == [[False], [False]]
    assert empty_batch.lengths.tolist() == [0, 0]

    # Mixed batch with empty and non-empty rows.
    mixed = collate_token_batch(ds, [0, 1])
    assert mixed.feature_ids.shape == (2, 2)
    assert mixed.mask.tolist() == [[False, False], [True, True]]
    assert mixed.lengths.tolist() == [0, 2]

    # Temporal empty batch still produces (B, 1) timing tensors with False/0.0.
    ev = EventArrays(
        indptr=np.array([0, 0, 0, 0], dtype=np.int64),
        indices=np.empty(0, dtype=np.int32),
        data=np.empty(0, dtype=np.float64),
        day_offsets=np.empty(0, dtype=np.int32),
        event_columns=np.array([False, True, False], dtype=np.bool_),
    )
    ds_t = TokenDataset(Features.from_csr(csr, ref), events=ev, temporal=True)
    tb = collate_token_batch(ds_t, [0, 2])
    assert tb.day_offsets is not None and tb.day_offsets.shape == (2, 1)
    assert tb.has_time is not None and tb.has_time.tolist() == [[False], [False]]
    assert tb.lengths.tolist() == [0, 0]

    # 0-row dataset: iter_batches yields nothing, collate_token_batch rejects empty indices.
    zero_csr = csr_matrix((0, 3), dtype=np.float64)
    zero_ds = TokenDataset(Features.from_csr(zero_csr, ref))
    assert len(zero_ds) == 0
    assert zero_ds.lengths.shape == (0,)
    assert list(iter_batches(zero_ds, batch_size=4)) == []
    assert (
        list(iter_batches(zero_ds, batch_size=4, targets=np.empty(0, dtype=np.bool_), shuffle=True))
        == []
    )
    with pytest.raises(DataError, match="non-empty"):
        collate_token_batch(zero_ds, [])

    # 0-feature dataset works cleanly.
    zero_feat_ref = _make_reference([])
    zero_feat_ds = TokenDataset(
        Features.from_csr(csr_matrix((2, 0), dtype=np.float64), zero_feat_ref)
    )
    assert zero_feat_ds.n_features == 0
    zf_batch = collate_token_batch(zero_feat_ds, [0, 1])
    assert zf_batch.feature_ids.shape == (2, 1)
    assert zf_batch.lengths.tolist() == [0, 0]
    assert zf_batch.mask.dtype == torch.bool and not bool(zf_batch.mask.any())


def test_per_batch_padding_not_cohort_wide() -> None:
    pytest.importorskip("torch")
    ref = _make_reference(list(range(10)))
    # Rows 0, 1 have 1 token each; row 2 has 8 tokens; row 3 has 2 tokens.
    dense = np.zeros((4, 10), dtype=np.float64)
    dense[0, 0] = 1.0
    dense[1, 1] = 1.0
    dense[2, :8] = 1.0
    dense[3, :2] = 1.0
    ds = TokenDataset(Features.from_csr(csr_matrix(dense), ref))

    batches = list(iter_batches(ds, batch_size=2, shuffle=False))
    assert len(batches) == 2
    first_batch, first_y = batches[0]
    second_batch, second_y = batches[1]
    assert first_y is None and second_y is None
    # Batch 0 has max length 1 (NOT cohort max 8).
    assert first_batch.feature_ids.shape == (2, 1)
    # Batch 1 has max length 8.
    assert second_batch.feature_ids.shape == (2, 8)
    assert second_batch.lengths.tolist() == [8, 2]


def test_non_finite_and_invalid_inputs_rejected() -> None:
    pytest.importorskip("torch")
    ref = _make_reference([1, 2])
    bad_nan = Features.from_csr(csr_matrix([[np.nan, 1.0]]), ref)
    bad_inf = Features.from_csr(csr_matrix([[np.inf, 1.0]]), ref)
    with pytest.raises(DataError, match="infinite or NaN"):
        TokenDataset(bad_nan)
    with pytest.raises(DataError, match="infinite or NaN"):
        TokenDataset(bad_inf)

    good = Features.from_csr(csr_matrix([[1.0, 2.0]]), ref)
    bad_ev = EventArrays(
        indptr=np.array([0, 1], dtype=np.int64),
        indices=np.array([1], dtype=np.int32),
        data=np.array([np.nan], dtype=np.float64),
        day_offsets=np.array([-5], dtype=np.int32),
        event_columns=np.array([False, True], dtype=np.bool_),
    )
    with pytest.raises(DataError, match="infinite or NaN"):
        TokenDataset(good, events=bad_ev, temporal=True)

    wrong_shape_ev = EventArrays(
        indptr=np.array([0, 0, 0], dtype=np.int64),
        indices=np.empty(0, dtype=np.int32),
        data=np.empty(0, dtype=np.float64),
        day_offsets=np.empty(0, dtype=np.int32),
        event_columns=np.array([False, True], dtype=np.bool_),
    )
    with pytest.raises(DataError, match="shape"):
        TokenDataset(good, events=wrong_shape_ev, temporal=True)

    with pytest.raises(SpecError, match="max_events"):
        TokenDataset(good, temporal=True, max_events=0)

    ds = TokenDataset(good)
    with pytest.raises(DataError, match="out of range"):
        collate_token_batch(ds, [1])
    with pytest.raises(DataError, match="out of range"):
        collate_token_batch(ds, [-1])
    with pytest.raises(DataError, match="integer"):
        collate_token_batch(ds, np.array([True]))  # type: ignore[arg-type]

    with pytest.raises(SpecError, match="batch_size"):
        iter_batches(ds, batch_size=0)
    with pytest.raises(DataError, match="targets shape"):
        iter_batches(ds, batch_size=1, targets=np.array([True, False], dtype=np.bool_))


def test_deterministic_seeded_shuffle_and_targets() -> None:
    torch = pytest.importorskip("torch")
    n_rows = 25
    ref = _make_reference([10, 20, 30])
    dense = np.zeros((n_rows, 3), dtype=np.float64)
    for i in range(n_rows):
        dense[i, i % 3] = float(i + 1)
    targets = np.array([i % 2 == 0 for i in range(n_rows)], dtype=np.bool_)
    ds = TokenDataset(Features.from_csr(csr_matrix(dense), ref))

    run_a = list(iter_batches(ds, batch_size=6, targets=targets, shuffle=True, seed=42))
    run_b = list(iter_batches(ds, batch_size=6, targets=targets, shuffle=True, seed=42))
    run_c = list(iter_batches(ds, batch_size=6, targets=targets, shuffle=True, seed=99))

    assert len(run_a) == len(run_b) == 5
    seen_values: list[float] = []
    for (ba, ya), (bb, yb) in zip(run_a, run_b, strict=True):
        assert ya is not None and yb is not None
        assert ya.dtype == torch.float32
        assert torch.equal(ba.feature_ids, bb.feature_ids)
        assert torch.equal(ba.feature_values, bb.feature_values)
        assert torch.equal(ba.mask, bb.mask)
        assert torch.equal(ba.lengths, bb.lengths)
        assert torch.equal(ya, yb)
        for row_val, y_val in zip(ba.feature_values[:, 0].tolist(), ya.tolist(), strict=True):
            row_idx = round(row_val) - 1
            assert y_val == float(targets[row_idx])
            seen_values.append(row_val)

    # Shuffled epoch visits every row exactly once.
    assert sorted(seen_values) == [float(i + 1) for i in range(n_rows)]

    # Different seed yields a different permutation.
    order_a = [v for batch, _ in run_a for v in batch.feature_values[:, 0].tolist()]
    order_c = [v for batch, _ in run_c for v in batch.feature_values[:, 0].tolist()]
    assert order_a != order_c


@settings(max_examples=40, deadline=None)
@given(
    n_rows=st.integers(min_value=1, max_value=8),
    n_static=st.integers(min_value=0, max_value=4),
    n_event_cols=st.integers(min_value=1, max_value=4),
    max_events=st.integers(min_value=1, max_value=5),
    data=st.data(),
)
def test_hypothesis_temporal_invariants(
    n_rows: int,
    n_static: int,
    n_event_cols: int,
    max_events: int,
    data: st.DataObject,
) -> None:
    torch = pytest.importorskip("torch")
    n_cols = n_static + n_event_cols
    ref = _make_reference(
        list(range(1, n_cols + 1)),
        missing_means_zero=[False] * n_cols,
        is_binary=[False] * n_cols,
    )
    static_rows: list[int] = []
    static_cols: list[int] = []
    static_vals: list[float] = []
    expected_static_counts: list[int] = []

    for r in range(n_rows):
        count = 0
        for c in range(n_static):
            if data.draw(st.booleans()):
                val = data.draw(
                    st.floats(
                        min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
                    )
                )
                static_rows.append(r)
                static_cols.append(c)
                static_vals.append(val)
                count += 1
        expected_static_counts.append(count)

    e_indptr = [0]
    e_indices: list[int] = []
    e_data_vals: list[float] = []
    e_days: list[int] = []
    expected_dated_counts: list[int] = []

    for _ in range(n_rows):
        k = data.draw(st.integers(min_value=0, max_value=8))
        expected_dated_counts.append(min(k, max_events))
        for _ in range(k):
            e_indices.append(data.draw(st.integers(min_value=n_static, max_value=n_cols - 1)))
            e_data_vals.append(
                data.draw(
                    st.floats(
                        min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
                    )
                )
            )
            e_days.append(data.draw(st.integers(min_value=-365, max_value=0)))
        e_indptr.append(len(e_indices))

    csr = _csr_with_explicit_zeros(static_rows, static_cols, static_vals, shape=(n_rows, n_cols))
    event_columns = np.array([False] * n_static + [True] * n_event_cols, dtype=np.bool_)
    events = EventArrays(
        indptr=np.array(e_indptr, dtype=np.int64),
        indices=np.array(e_indices, dtype=np.int32),
        data=np.array(e_data_vals, dtype=np.float64),
        day_offsets=np.array(e_days, dtype=np.int32),
        event_columns=event_columns,
    )
    ds = TokenDataset(
        Features.from_csr(csr, ref), events=events, temporal=True, max_events=max_events
    )
    assert ds.has_temporal_events is True

    batch = collate_token_batch(ds, list(range(n_rows)))
    assert batch.day_offsets is not None
    assert batch.has_time is not None
    assert batch.feature_ids.shape[1] == max(1, int(ds.lengths.max()))

    for r in range(n_rows):
        s_cnt = expected_static_counts[r]
        e_cnt = expected_dated_counts[r]
        total = s_cnt + e_cnt
        assert int(batch.lengths[r]) == total
        # Mask matches exact length; PAD slots are zeroed.
        assert int(batch.mask[r].sum()) == total
        assert bool(batch.mask[r, :total].all())
        assert not bool(batch.mask[r, total:].any())
        assert bool((batch.feature_ids[r, total:] == 0).all())
        assert bool((batch.feature_values[r, total:] == 0.0).all())
        assert bool((batch.day_offsets[r, total:] == 0.0).all())
        assert not bool(batch.has_time[r, total:].any())
        # Static tokens come first (never truncated) with has_time=False and day_offset=0.0.
        assert not bool(batch.has_time[r, :s_cnt].any())
        assert bool((batch.day_offsets[r, :s_cnt] == 0.0).all())
        # Dated tokens follow with has_time=True and non-decreasing (day_offset, feature_id).
        assert bool(batch.has_time[r, s_cnt:total].all())
        dated_days = batch.day_offsets[r, s_cnt:total].tolist()
        dated_ids = batch.feature_ids[r, s_cnt:total].tolist()
        pairs = list(zip(dated_days, dated_ids, strict=True))
        assert pairs == sorted(pairs)
        # All real tokens have 1-based IDs in [1, n_cols].
        if total > 0:
            real_ids = batch.feature_ids[r, :total]
            assert int(real_ids.min()) >= 1 and int(real_ids.max()) <= n_cols
            assert batch.feature_ids.dtype == torch.int64


@settings(max_examples=30, deadline=None)
@given(
    n_rows=st.integers(min_value=1, max_value=12),
    n_cols=st.integers(min_value=1, max_value=6),
    batch_size=st.integers(min_value=1, max_value=5),
    data=st.data(),
)
def test_hypothesis_non_temporal_zero_semantics_and_batching(
    n_rows: int,
    n_cols: int,
    batch_size: int,
    data: st.DataObject,
) -> None:
    pytest.importorskip("torch")
    mmz = [data.draw(st.booleans()) for _ in range(n_cols)]
    is_bin = [data.draw(st.booleans()) for _ in range(n_cols)]
    ref = _make_reference(list(range(1, n_cols + 1)), missing_means_zero=mmz, is_binary=is_bin)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    expected_rows: list[list[tuple[int, float]]] = [[] for _ in range(n_rows)]
    for r in range(n_rows):
        for c in range(n_cols):
            if data.draw(st.booleans()):
                val = data.draw(st.sampled_from([0.0, 1.0, -3.5, 2.25]))
                rows.append(r)
                cols.append(c)
                vals.append(val)
                if not (val == 0.0 and mmz[c] and is_bin[c]):
                    expected_rows[r].append((c + 1, float(np.float32(val))))

    csr = _csr_with_explicit_zeros(rows, cols, vals, shape=(n_rows, n_cols))
    ds = TokenDataset(Features.from_csr(csr, ref), temporal=False)
    assert ds.has_temporal_events is False
    assert ds.lengths.tolist() == [len(row) for row in expected_rows]

    seen = 0
    for batch, y in iter_batches(ds, batch_size=batch_size, shuffle=False):
        assert y is None
        assert batch.day_offsets is None and batch.has_time is None
        b = batch.feature_ids.shape[0]
        expected_max_len = max(1, max(int(x) for x in batch.lengths.tolist()))
        assert batch.feature_ids.shape == (b, expected_max_len)
        for i in range(b):
            row_idx = seen + i
            exp = expected_rows[row_idx]
            length = len(exp)
            assert int(batch.lengths[i]) == length
            assert batch.feature_ids[i, :length].tolist() == [tid for tid, _ in exp]
            assert batch.feature_values[i, :length].tolist() == [v for _, v in exp]
            assert bool(batch.mask[i, :length].all())
            assert not bool(batch.mask[i, length:].any())
        seen += b
    assert seen == n_rows
