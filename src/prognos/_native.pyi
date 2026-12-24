"""Type stubs for the compiled Rust extension ``prognos._native``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

def filter_csr_columns(
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
    keep: NDArray[Any],
    n_cols: int,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def take_csr_rows(
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
    positions: NDArray[Any],
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def scale_csr_data(
    indices: NDArray[Any],
    data: NDArray[Any],
    scale: NDArray[Any],
) -> NDArray[Any]: ...
def normalize_max_csr(
    indices: NDArray[Any],
    data: NDArray[Any],
    n_cols: int,
) -> NDArray[Any]: ...
def covariate_summary_csr(
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
    outcome: NDArray[Any],
    is_binary: NDArray[Any],
    n_cols: int,
) -> tuple[
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
]: ...
def build_csr_from_chunks(
    row_chunks: Sequence[NDArray[Any]],
    col_chunks: Sequence[NDArray[Any]],
    val_chunks: Sequence[NDArray[Any]],
    row_ids: NDArray[Any],
    covariate_ids: NDArray[Any],
    is_binary: NDArray[Any],
    all_cols_known: bool,
    as_float32: bool = False,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def prepare_csr_dense_zeros(
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
    dense_cols: NDArray[Any],
    drop_zero: NDArray[Any],
    n_cols: int,
    fill_value: float = 0.0,
    as_float32: bool = False,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def csr_to_csc_chunk(
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
    first_col: int,
    last_col: int,
    inv_order: NDArray[Any] | None,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def present_counts_csr(
    indices: NDArray[Any],
    data: NDArray[np.float32] | NDArray[np.float64],
    unknown: NDArray[Any] | None,
    n_cols: int,
) -> NDArray[Any]: ...
def remap_covariates_chunks(
    row_chunks: Sequence[NDArray[Any]],
    cov_chunks: Sequence[NDArray[Any]],
    val_chunks: Sequence[NDArray[Any]],
    day_chunks: Sequence[NDArray[Any]] | None,
    cohort_row_ids: NDArray[Any],
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any] | None]: ...
def unique_int64_chunks(chunks: Sequence[NDArray[Any]]) -> NDArray[Any]: ...
def map_int64_chunks_to_ids(
    chunks: Sequence[NDArray[Any]],
    keys: NDArray[Any],
    ids: NDArray[Any],
) -> NDArray[Any]: ...
def filter_row_key_by_flag(
    row_chunks: Sequence[NDArray[Any]],
    key_chunks: Sequence[NDArray[Any]],
    flag_chunks: Sequence[NDArray[Any]],
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def sort_covariates_chunks(
    row_chunks: Sequence[NDArray[Any]],
    cov_chunks: Sequence[NDArray[Any]],
    val_chunks: Sequence[NDArray[Any]],
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]] | None: ...
def csr_finite_and_indicators(
    indices: NDArray[Any],
    data: NDArray[np.float32] | NDArray[np.float64],
    n_cols: int,
) -> tuple[bool, bool, NDArray[np.bool_]]: ...

class CsrStreamBuilder:
    def __init__(
        self,
        row_ids: NDArray[np.int64],
        covariate_ids: NDArray[np.int64],
        is_binary: NDArray[np.bool_],
        all_cols_known: bool,
        as_float32: bool = False,
    ) -> None: ...
    def count_batch(self, rows: NDArray[Any], cols: NDArray[Any] | None = None) -> None: ...
    def prepare_fill(self) -> int: ...
    def fill_batch(self, rows: NDArray[Any], cols: NDArray[Any], vals: NDArray[Any]) -> None: ...
    def finish(self) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...

class PresentCountsAccumulator:
    def __init__(
        self,
        row_ids: NDArray[np.int64],
        covariate_ids: NDArray[np.int64],
        is_binary: NDArray[np.bool_],
        absence_is_unknown: NDArray[np.bool_],
    ) -> None: ...
    def update_batch(self, rows: NDArray[Any], cols: NDArray[Any], vals: NDArray[Any]) -> bool: ...
    def finish(self) -> NDArray[np.int64] | None: ...

class ParquetColumnStatsAccumulator:
    def __init__(
        self,
        row_ids: NDArray[np.int64],
        covariate_ids: NDArray[np.int64],
        is_binary: NDArray[np.bool_],
        absence_is_unknown: NDArray[np.bool_],
        residual: NDArray[np.float64] | None = None,
    ) -> None: ...
    def update_batch(self, rows: NDArray[Any], cols: NDArray[Any], vals: NDArray[Any]) -> bool: ...
    def finish(
        self,
    ) -> (
        tuple[
            NDArray[np.int64],
            NDArray[np.int64],
            NDArray[np.float64],
            NDArray[np.bool_],
            NDArray[np.float64],
            NDArray[np.float64] | None,
        ]
        | None
    ): ...

class CscBandStreamer:
    def __init__(
        self,
        row_ids: NDArray[np.int64],
        covariate_ids: NDArray[np.int64],
        is_binary: NDArray[np.bool_],
        scale: NDArray[np.float64],
        col_nnz: NDArray[np.int64],
        col_is_indicator: NDArray[np.bool_],
        band_starts: NDArray[np.int64],
        inv_order: NDArray[np.int32] | None = None,
        spill_dir: str | None = None,
    ) -> None: ...
    def push_batch(self, rows: NDArray[Any], cols: NDArray[Any], vals: NDArray[Any]) -> bool: ...
    def finish_push(self) -> bool: ...
    def take_band(
        self, band_idx: int
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]: ...

class ParquetLinearDotAccumulator:
    def __init__(
        self,
        row_ids: NDArray[np.int64],
        covariate_ids: NDArray[np.int64],
        is_binary: NDArray[np.bool_],
        scale: NDArray[np.float64],
        weights: NDArray[np.float64],
    ) -> None: ...
    def update_batch(self, rows: NDArray[Any], cols: NDArray[Any], vals: NDArray[Any]) -> bool: ...
    def finish(self) -> NDArray[np.float64] | None: ...

def parquet_covariate_summary(
    path: str,
    row_ids: NDArray[np.int64],
    outcome: NDArray[np.bool_],
    covariate_ids: NDArray[np.int64],
    is_binary: NDArray[np.bool_],
    max_threads: int = 16,
) -> (
    tuple[
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]
    | None
): ...
def parquet_multi_fold_stats(
    path: str,
    row_ids: NDArray[np.int64],
    fold_of_row: NDArray[np.int16],
    n_folds: int,
    covariate_ids: NDArray[np.int64],
    is_binary: NDArray[np.bool_],
    absence_is_unknown: NDArray[np.bool_],
    fold_residuals: Sequence[NDArray[np.float64]] | None = None,
    max_threads: int = 16,
) -> (
    list[
        tuple[
            NDArray[np.int64],
            NDArray[np.int64],
            NDArray[np.float64],
            NDArray[np.bool_],
            NDArray[np.float64],
            NDArray[np.float64] | None,
        ]
    ]
    | None
): ...
def parquet_stream_csc_bands(
    path: str,
    row_ids: NDArray[np.int64],
    covariate_ids: NDArray[np.int64],
    is_binary: NDArray[np.bool_],
    scale: NDArray[np.float64],
    col_nnz: NDArray[np.int64],
    col_is_indicator: NDArray[np.bool_],
    band_starts: NDArray[np.int64],
    inv_order: NDArray[np.int32] | None = None,
    spill_dir: str | None = None,
    max_threads: int = 8,
) -> CscBandStreamer | None: ...
def parquet_linear_dot(
    path: str,
    row_ids: NDArray[np.int64],
    covariate_ids: NDArray[np.int64],
    is_binary: NDArray[np.bool_],
    scale: NDArray[np.float64],
    weights: NDArray[np.float64],
    max_threads: int = 16,
) -> NDArray[np.float64] | None: ...

class CovariateSummaryAccumulator:
    def __init__(
        self,
        row_ids: NDArray[np.int64],
        outcome: NDArray[np.bool_],
        covariate_ids: NDArray[np.int64],
        is_binary: NDArray[np.bool_],
    ) -> None: ...
    def update_batch(self, rows: NDArray[Any], cols: NDArray[Any], vals: NDArray[Any]) -> bool: ...
    def finish(
        self,
    ) -> (
        tuple[
            NDArray[np.int64],
            NDArray[np.int64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]
        | None
    ): ...

def build_ancestor_csr(
    descendants: NDArray[Any],
    ancestors: NDArray[Any],
    excluded: NDArray[np.int64] | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]: ...
def pack_flag_columns(flag_cols: Sequence[NDArray[Any]]) -> NDArray[np.uint64]: ...
def partition_concept_base(
    row_chunks: Sequence[NDArray[Any]],
    concept_chunks: Sequence[NDArray[Any]],
    flag_chunks_by_window: Sequence[Sequence[NDArray[Any]]],
    n_buckets: int,
) -> list[tuple[NDArray[np.int32], NDArray[np.int64], NDArray[np.uint64]]]: ...

class ConceptExpander:
    def __init__(
        self,
        desc_keys: NDArray[np.int64],
        edge_offsets: NDArray[np.int64],
        edge_ancestors: NDArray[np.int64],
        excluded: NDArray[np.int64] | None = None,
    ) -> None: ...
    def expand_bucket(
        self,
        rows: NDArray[Any],
        concepts: NDArray[Any],
        masks: NDArray[np.uint64],
        n_flags: int = 0,
        has_enclosing: bool = True,
    ) -> tuple[
        list[tuple[NDArray[np.int32], NDArray[np.int64]]],
        list[NDArray[np.int64]],
    ]: ...
    def expand_count_bucket(
        self,
        rows: NDArray[Any],
        concepts: NDArray[Any],
        counts: Sequence[NDArray[np.float32]],
        mode: str = "sum",
    ) -> tuple[
        list[tuple[NDArray[np.int32], NDArray[np.int64], NDArray[np.float32]]],
        list[NDArray[np.int64]],
    ]: ...

def expand_concept_bucket(
    rows: NDArray[Any],
    concepts: NDArray[Any],
    masks: NDArray[np.uint64],
    desc_keys: NDArray[np.int64],
    edge_offsets: NDArray[np.int64],
    edge_ancestors: NDArray[np.int64],
    excluded: NDArray[np.int64] | None = None,
    n_flags: int = 0,
    has_enclosing: bool = True,
) -> tuple[
    list[tuple[NDArray[np.int32], NDArray[np.int64]]],
    list[NDArray[np.int64]],
]: ...
def binary_metrics_weighted(
    counts: NDArray[Any],
    person: NDArray[Any],
    risk: NDArray[Any],
    y: NDArray[Any],
    x: NDArray[Any],
    x2: NDArray[Any],
    risk_g: NDArray[Any],
    x_g: NDArray[Any],
    x2_g: NDArray[Any],
    starts: NDArray[Any],
    l1p_i_g: NDArray[Any],
    p_i_g: NDArray[Any],
    l1p_s_g: NDArray[Any],
    p_s_g: NDArray[Any],
    has_ties: bool,
    extreme: int,
    start_intercept: float,
    start_slope_a: float,
    start_slope_b: float,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def smoothed_calibration_weighted(
    counts: NDArray[Any] | None,
    weights: NDArray[Any] | None,
    person: NDArray[Any],
    order: NDArray[Any] | None,
    risk: NDArray[Any],
    y: NDArray[Any],
    starts: NDArray[Any],
    support_low: NDArray[Any],
    support_high: NDArray[Any],
    curve_grid: NDArray[Any],
) -> tuple[NDArray[Any], NDArray[Any], int]: ...
def survival_metrics_weighted(
    counts: NDArray[Any],
    person: NDArray[Any],
    day: NDArray[Any],
    event: NDArray[Any],
    event_idx: NDArray[Any],
    event_day: NDArray[Any],
    size: int,
    horizons: Sequence[int],
    last_risk: NDArray[Any],
    conc_key: NDArray[Any],
    conc_events: NDArray[Any],
    conc_event_key: NDArray[Any],
    conc_n_keys: int,
    conc_levels: Sequence[
        tuple[
            NDArray[Any],
            NDArray[Any] | None,
            NDArray[Any] | None,
            NDArray[Any],
            NDArray[Any] | None,
        ]
    ],
    max_later: int,
    grid: Sequence[int],
    grid_case: NDArray[Any],
    grid_control: NDArray[Any],
    h_scalars: Sequence[tuple[int, bool, int, float, float, float]],
    h_arrays: Sequence[
        tuple[
            tuple[
                NDArray[Any],
                NDArray[Any],
                NDArray[Any],
                NDArray[Any],
                NDArray[Any],
                NDArray[Any],
                NDArray[Any],
                NDArray[Any],
                NDArray[Any],
            ],
            tuple[
                NDArray[Any],
                NDArray[Any],
                NDArray[Any],
                NDArray[Any],
                NDArray[Any],
                NDArray[Any],
                NDArray[Any],
                NDArray[Any],
                NDArray[Any],
            ],
        ]
    ],
    h_smooth: Sequence[
        tuple[
            NDArray[Any],
            NDArray[Any],
            NDArray[Any],
            NDArray[Any],
            NDArray[Any],
            NDArray[Any],
            NDArray[Any],
        ]
    ]
    | None,
    smoothed: bool,
    curve_grid: NDArray[Any],
) -> tuple[NDArray[Any], NDArray[Any], int, NDArray[Any]]: ...
def binary_bootstrap_batch(
    counts_batch: NDArray[Any],
    groups: Sequence[
        tuple[
            NDArray[Any],
            NDArray[Any],
            NDArray[Any],
            NDArray[Any],
            NDArray[Any],
            NDArray[Any],
            NDArray[Any],
            NDArray[Any],
            NDArray[Any],
            NDArray[Any],
            NDArray[Any],
            NDArray[Any],
            NDArray[Any],
            bool,
            int,
            float,
            float,
            float,
        ]
    ],
    smooth: tuple[
        NDArray[Any],
        NDArray[Any],
        NDArray[Any],
        NDArray[Any],
        NDArray[Any],
        NDArray[Any],
    ]
    | None,
    curve_grid: NDArray[Any],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def survival_bootstrap_batch(
    counts_batch: NDArray[Any],
    groups: Sequence[tuple[Any, ...]],
    curve_grid: NDArray[Any],
) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]: ...
def binary_bootstrap_pcg64(
    states_hi: NDArray[np.uint64],
    states_lo: NDArray[np.uint64],
    incs_hi: NDArray[np.uint64],
    incs_lo: NDArray[np.uint64],
    n_persons: int,
    groups: Sequence[tuple[Any, ...]],
    smooth: tuple[Any, ...] | None,
    curve_grid: NDArray[Any],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def survival_bootstrap_pcg64(
    states_hi: NDArray[np.uint64],
    states_lo: NDArray[np.uint64],
    incs_hi: NDArray[np.uint64],
    incs_lo: NDArray[np.uint64],
    n_persons: int,
    groups: Sequence[tuple[Any, ...]],
    curve_grid: NDArray[Any],
) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]: ...
def build_concordance_native(
    day: NDArray[np.int64],
    event: NDArray[np.bool_],
    risk: NDArray[np.float64],
    last: int,
) -> tuple[
    NDArray[np.int32],
    NDArray[np.int64],
    NDArray[np.int32],
    int,
    list[tuple[Any, ...]],
    int,
]: ...
def parquet_build_csr(
    path: str,
    row_ids: NDArray[np.int64],
    covariate_ids: NDArray[np.int64],
    is_binary: NDArray[np.bool_],
    all_cols_known: bool,
    as_float32: bool = False,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]] | None: ...
def remove_redundant_csr(
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
    unknown: NDArray[np.bool_] | None,
    col_group: NDArray[np.int32] | None,
    n_rows: int,
    n_cols: int,
    n_groups: int,
) -> tuple[NDArray[np.bool_], NDArray[np.int64], NDArray[np.bool_]]: ...
def robust_scale_csr(
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
    listed: NDArray[np.bool_],
    median: NDArray[np.float64],
    iqr: NDArray[np.float64],
    fill_cols: NDArray[np.int64],
    fill_vals: NDArray[np.float64],
    n_cols: int,
) -> tuple[NDArray[Any] | None, NDArray[Any] | None, NDArray[np.float64]]: ...
def impute_csr(
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
    fill_cols: NDArray[np.int64],
    fill_vals: NDArray[np.float64],
    ind_cols: NDArray[np.int64],
    n_cols: int,
    n_out_cols: int,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def log_transform_csr(
    indices: NDArray[Any],
    data: NDArray[Any],
    apply_mask: NDArray[np.bool_],
) -> NDArray[Any]: ...
def fit_presence_indicators_csr(
    indices: NDArray[Any],
    data: NDArray[Any],
    n_rows: int,
    n_cols: int,
    candidate_kind: NDArray[np.uint8],
) -> NDArray[np.uint8]: ...
def apply_presence_indicators_csr(
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
    src_cols: NDArray[np.int64],
    ind_cols: NDArray[np.int64],
    emit_on_zero: NDArray[np.bool_],
    n_cols: int,
    n_out_cols: int,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def fit_quantile_splines_csr(
    indices: NDArray[Any],
    data: NDArray[Any],
    n_rows: int,
    n_cols: int,
    candidate_cols: NDArray[np.int64],
    missing_means_zero: NDArray[np.bool_],
    bins: int,
    min_observations: int,
    q_low: float,
    q_high: float,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]: ...
def apply_quantile_splines_csr(
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
    src_cols: NDArray[np.int64],
    edge_offsets: NDArray[np.int64],
    edges: NDArray[np.float64],
    centers: NDArray[np.float64],
    out_col_starts: NDArray[np.int64],
    old_to_new_col: NDArray[np.int64],
    missing_means_zero: NDArray[np.bool_],
    n_cols: int,
    n_out_cols: int,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def find_duplicate_columns_csr(
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
    n_cols: int,
    col_rank: NDArray[np.int64],
    absence_is_unknown: NDArray[np.bool_] | None = None,
    col_scope: NDArray[np.int32] | None = None,
) -> NDArray[np.bool_]: ...
def screen_interactions_csr(
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
    n_cols: int,
    demo_cols: NDArray[np.int64],
    demo_targets: NDArray[np.int64],
    resid_targets: NDArray[np.int64],
    resid: NDArray[np.float64],
    min_joint_nnz: int,
    min_z: float,
    max_resid_pairs: int,
    var_weights: NDArray[np.float64] | None = None,
    exclude_group: NDArray[np.int64] | None = None,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
]: ...
def apply_pairwise_products_csr(
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
    n_cols: int,
    pair_a: NDArray[np.int64],
    pair_b: NDArray[np.int64],
    scale: float = 1.0,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def simd_tier() -> str: ...
def csr_matvec_f64(
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
    x: NDArray[np.float64],
    intercept: float = 0.0,
    present_offset: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]: ...
def csr_rmatvec_f64(
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
    r: NDArray[np.float64],
    n_cols: int,
) -> NDArray[np.float64]: ...
def argsort_f64_stable(values: NDArray[np.float64]) -> NDArray[Any]: ...
def build_survival_grid_brier(
    day: NDArray[np.int64],
    event: NDArray[np.bool_],
    event_idx: NDArray[np.int64],
    event_day: NDArray[np.int64],
    grid: Sequence[int],
    grid_risks: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def build_binary_step0_cache(
    x_g: NDArray[np.float64],
    intercept: float,
    slope_a: float,
    slope_b: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def binary_point_metrics(
    risk: NDArray[np.float64],
    y: NDArray[np.float64],
    x_g: NDArray[np.float64],
    starts: NDArray[Any],
    logloss: NDArray[np.float64],
    has_ties: bool,
    extreme: int,
) -> tuple[NDArray[np.float64], NDArray[np.uint8], float, float, float]: ...
def build_cloglog_rows_native(
    case_x: NDArray[np.float64],
    control_x: NDArray[np.float64],
    a_i: float,
    a_s: float,
    b_s: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def survival_point_metrics(
    person: NDArray[Any],
    day: NDArray[np.int64],
    event: NDArray[np.bool_],
    event_idx: NDArray[np.int64],
    event_day: NDArray[np.int64],
    size: int,
    horizons: Sequence[int],
    last_risk: NDArray[np.float64],
    conc_key: NDArray[Any],
    conc_events: NDArray[np.int64],
    conc_event_key: NDArray[Any],
    conc_n_keys: int,
    conc_levels: Sequence[tuple[Any, ...]],
    max_later: int,
    grid: Sequence[int],
    grid_case: NDArray[np.float64],
    grid_control: NDArray[np.float64],
    h_scalars: Sequence[tuple[int, bool, int, float, float, float]],
    h_arrays: Sequence[tuple[tuple[Any, ...], tuple[Any, ...]]],
    h_smooth: Sequence[tuple[Any, ...]] | None,
    smoothed: bool,
    curve_grid: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.uint8],
    int,
    NDArray[np.float64],
    list[tuple[bool, float, float, float]],
]: ...
def survival_decile_calibration(
    risk: NDArray[np.float64],
    day: NDArray[np.int64],
    event: NDArray[np.bool_],
    horizon: int,
    cuts: NDArray[np.float64],
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int64],
]: ...
