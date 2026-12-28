"""Survival gradient-boosted trees (exact Breslow Cox, DCT-VecLeaf, SurvPE, and Poisson).

Implements `SurvivalXGBoost` (``method="cox" | "dct" | "discrete" | "poisson"``) and
`SurvivalLightGBM` (``method="cox" | "discrete" | "poisson"``) on top of the existing
sparse XGBoost and LightGBM infrastructure.

- ``"cox"`` (default on both): exact ``O(N + T_max)`` day-bucketed Breslow Cox partial
  likelihood on ``N`` unexpanded patient rows, paired with held-out validation baseline
  recalibration and ``prognos._backends.survival.breslow``.
- ``"dct"`` (XGBoost NPH): unexpanded ``N``-row vector-leaf (``multi_output_tree``)
  smooth DCT-II piecewise-exponential Poisson survival across ``K`` intervals.
- ``"discrete"`` (SurvPE): partitions ``(0, T_max]`` into ``K`` intervals, expands
  person-period rows with interval midpoint and log-width features, and fits binary
  logistic loss for the discrete conditional hazard ``h_k(x)``. When total person-period
  rows exceed ``max_person_periods``, non-event rows are subsampled at rate ``q`` via
  geometric skip sampling with exact logistic offset ``base_offset - log(q)``.
- ``"poisson"`` (piecewise-exponential): uses the same ``K`` intervals with exact
  continuous-time exposure ``delta_{i,k}`` via offset ``log(delta_{i,k}) + base_offset``
  and Poisson loss (Horvitz-Thompson weight ``1/q`` when subsampled).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from prognos._backends.boosting import (
    _BOOSTING_CACHE,
    _MAX_DENSE_ZERO_COLUMNS,
    _MAX_DENSE_ZERO_ELEMENTS,
    _build_xgboost_matrices,
    _effective_xgb_threads,
    _feature_ellpack_stats,
    _prepare_csr_slice,
    _resolve_xgb_device,
    _save_tree_covariates,
    _validate_tree_predict,
    _validate_tree_training,
    _warn_if_omp_throttled,
    _xgboost,
    _xgboost_fill_masks,
    _xgboost_predict_rows,
)
from prognos._backends.lightgbm import (
    _LIGHTGBM_CACHE,
    _SPARSE_CELL_THRESHOLD,
    _build_lightgbm_datasets,
    _build_streamed_lgb_dataset,
    _lgb_check_call,
    _lgb_create_handle_from_csr,
    _lgb_dataset_from_csr,
    _lgb_predict_csr,
    _lightgbm,
    _lightgbm_predict_rows,
    _resolve_lgb_pre_filter,
    _split_csr_cnt_lab,
)
from prognos._backends.steps import _absence_is_unknown
from prognos._backends.survival import BaselineHazard, breslow
from prognos._engine.native import canonical_csr
from prognos._engine.parquet import read_parquet, write_parquet
from prognos._errors import DataError, check_format, is_int, message
from prognos._tuning import Search
from prognos.extend import Features, FittedEstimator, TrainingData

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray
    from scipy.sparse import csr_array

    from prognos.models import SurvivalLightGBM, SurvivalXGBoost

__all__ = [
    "SurvivalLightGBMFitted",
    "SurvivalXGBoostFitted",
    "fit_survival_lightgbm",
    "fit_survival_xgboost",
    "load_survival_lightgbm",
    "load_survival_xgboost",
]

_XGB_FORMAT_VERSION = (1, 0)
_XGB_FORMAT = "prognos.survival_xgboost/{}.{}".format(*_XGB_FORMAT_VERSION)
_LGB_FORMAT_VERSION = (1, 0)
_LGB_FORMAT = "prognos.survival_lightgbm/{}.{}".format(*_LGB_FORMAT_VERSION)
_PP_CHUNK_ROWS = 65_536
_PP_STREAM_ROWS = 250_000
_COX_BUCKET_MAX_DAY = 100_000


def _cox_breslow_grad_hess(
    eta: NDArray[np.float64],
    days: NDArray[np.int64],
    outcome: NDArray[np.bool_],
    *,
    max_day: int,
    sorted_order: NDArray[np.int64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact Breslow Cox partial-likelihood gradient and diagonal Hessian.

    Uses zero-sort O(N + T_max) day bucketing when ``max_day <= 100_000`` and falls back
    to exact tie-grouped sorted cumulative sums otherwise. Guarantees ``sum(g) == 0`` and
    row-order invariance under tied integer event days.
    """
    n = eta.size
    if n == 0 or not bool(np.any(outcome)):
        return np.zeros(n, dtype=np.float64), np.full(n, 1e-12, dtype=np.float64)
    shift = float(np.max(eta))
    w = np.exp(np.clip(eta - shift, -50.0, 50.0))
    ev_f = outcome.astype(np.float64)

    if max_day <= _COX_BUCKET_MAX_DAY:
        sum_w = np.bincount(days, weights=w, minlength=max_day + 1)
        d_cnt = np.bincount(days, weights=ev_f, minlength=max_day + 1)
        risk_sum = np.cumsum(sum_w[::-1])[::-1]
        nz = (d_cnt > 0.0) & (risk_sum > 0.0)
        h_inc = np.zeros(max_day + 1, dtype=np.float64)
        q_inc = np.zeros(max_day + 1, dtype=np.float64)
        h_inc[nz] = d_cnt[nz] / risk_sum[nz]
        q_inc[nz] = d_cnt[nz] / (risk_sum[nz] * risk_sum[nz])
        cum_h = np.cumsum(h_inc)
        cum_q = np.cumsum(q_inc)
        wh = w * cum_h[days]
        grad = wh - ev_f
        hess = np.maximum(wh - (w * w) * cum_q[days], 1e-12)
        return grad, hess

    order = np.argsort(days, kind="mergesort") if sorted_order is None else sorted_order
    d_s = days[order]
    w_s = w[order]
    e_s = ev_f[order]
    # Group boundaries where day changes (ascending days).
    change = np.empty(n + 1, dtype=np.bool_)
    change[0] = True
    change[-1] = True
    change[1:-1] = d_s[1:] != d_s[:-1]
    bounds = np.flatnonzero(change)
    starts = bounds[:-1]
    ends = bounds[1:]
    grp_w = np.add.reduceat(w_s, starts)
    grp_d = np.add.reduceat(e_s, starts)
    risk_sum = np.cumsum(grp_w[::-1])[::-1]
    nz = (grp_d > 0.0) & (risk_sum > 0.0)
    h_inc = np.zeros(starts.size, dtype=np.float64)
    q_inc = np.zeros(starts.size, dtype=np.float64)
    h_inc[nz] = grp_d[nz] / risk_sum[nz]
    q_inc[nz] = grp_d[nz] / (risk_sum[nz] * risk_sum[nz])
    cum_h_grp = np.cumsum(h_inc)
    cum_q_grp = np.cumsum(q_inc)
    grp_lens = ends - starts
    cum_h_s = np.repeat(cum_h_grp, grp_lens)
    cum_q_s = np.repeat(cum_q_grp, grp_lens)
    wh_s = w_s * cum_h_s
    grad = np.empty(n, dtype=np.float64)
    hess = np.empty(n, dtype=np.float64)
    grad[order] = wh_s - e_s
    hess[order] = np.maximum(wh_s - (w_s * w_s) * cum_q_s, 1e-12)
    return grad, hess


def _cox_breslow_nll(
    eta: NDArray[np.float64],
    days: NDArray[np.int64],
    outcome: NDArray[np.bool_],
    *,
    max_day: int,
    sorted_order: NDArray[np.int64] | None = None,
) -> float:
    """Mean exact Breslow negative log partial likelihood per event."""
    n_ev = int(np.count_nonzero(outcome))
    if n_ev == 0:
        return 0.0
    shift = float(np.max(eta))
    eta_s = np.clip(eta - shift, -50.0, 50.0)
    w = np.exp(eta_s)

    if max_day <= _COX_BUCKET_MAX_DAY:
        sum_w = np.bincount(days, weights=w, minlength=max_day + 1)
        risk_sum = np.cumsum(sum_w[::-1])[::-1]
        ev_days = days[outcome]
        log_r = np.log(np.maximum(risk_sum[ev_days], 1e-300))
        return float(-np.sum(eta_s[outcome] - log_r) / float(n_ev))

    order = np.argsort(days, kind="mergesort") if sorted_order is None else sorted_order
    d_ord = days[order]
    w_ord = w[order]
    e_ord = outcome[order]
    n = eta.size
    change = np.empty(n + 1, dtype=np.bool_)
    change[0] = True
    change[-1] = True
    change[1:-1] = d_ord[1:] != d_ord[:-1]
    bounds = np.flatnonzero(change)
    starts = bounds[:-1]
    ends = bounds[1:]
    grp_w = np.add.reduceat(w_ord, starts)
    risk_sum = np.cumsum(grp_w[::-1])[::-1]
    risk_per_row = np.repeat(risk_sum, ends - starts)
    log_r = np.log(np.maximum(risk_per_row[e_ord], 1e-300))
    return float(-np.sum(eta_s[order][e_ord] - log_r) / float(n_ev))


def _cox_breslow_1d_grad_hess(
    eta_c: NDArray[np.float64],
    gamma: float,
    days: NDArray[np.int64],
    outcome: NDArray[np.bool_],
    *,
    max_day: int,
    sorted_order: NDArray[np.int64] | None = None,
) -> tuple[float, float]:
    """Exact shift-invariant 1D Breslow Cox gradient and Hessian with respect to ``gamma``."""
    n = eta_c.size
    if n == 0 or not bool(np.any(outcome)):
        return 0.0, 0.0
    scaled = gamma * eta_c
    shift = float(np.max(scaled))
    w = np.exp(np.clip(scaled - shift, -50.0, 50.0))
    w_eta = w * eta_c
    w_eta2 = w_eta * eta_c
    ev_f = outcome.astype(np.float64)
    ev_eta_sum = float(np.sum(eta_c[outcome]))

    if max_day <= _COX_BUCKET_MAX_DAY:
        sum_w = np.bincount(days, weights=w, minlength=max_day + 1)
        sum_w1 = np.bincount(days, weights=w_eta, minlength=max_day + 1)
        sum_w2 = np.bincount(days, weights=w_eta2, minlength=max_day + 1)
        d_cnt = np.bincount(days, weights=ev_f, minlength=max_day + 1)
        s0 = np.cumsum(sum_w[::-1])[::-1]
        s1 = np.cumsum(sum_w1[::-1])[::-1]
        s2 = np.cumsum(sum_w2[::-1])[::-1]
        nz = (d_cnt > 0.0) & (s0 > 0.0)
        mean_eta = s1[nz] / s0[nz]
        var_eta = np.maximum(s2[nz] / s0[nz] - mean_eta * mean_eta, 0.0)
        grad_1d = float(np.sum(d_cnt[nz] * mean_eta)) - ev_eta_sum
        hess_1d = float(np.sum(d_cnt[nz] * var_eta))
        return grad_1d, max(hess_1d, 0.0)

    order = np.argsort(days, kind="mergesort") if sorted_order is None else sorted_order
    d_s = days[order]
    change = np.empty(n + 1, dtype=np.bool_)
    change[0] = True
    change[-1] = True
    change[1:-1] = d_s[1:] != d_s[:-1]
    starts = np.flatnonzero(change)[:-1]
    grp_w = np.add.reduceat(w[order], starts)
    grp_w1 = np.add.reduceat(w_eta[order], starts)
    grp_w2 = np.add.reduceat(w_eta2[order], starts)
    grp_d = np.add.reduceat(ev_f[order], starts)
    s0 = np.cumsum(grp_w[::-1])[::-1]
    s1 = np.cumsum(grp_w1[::-1])[::-1]
    s2 = np.cumsum(grp_w2[::-1])[::-1]
    nz = (grp_d > 0.0) & (s0 > 0.0)
    mean_eta = s1[nz] / s0[nz]
    var_eta = np.maximum(s2[nz] / s0[nz] - mean_eta * mean_eta, 0.0)
    grad_1d = float(np.sum(grp_d[nz] * mean_eta)) - ev_eta_sum
    hess_1d = float(np.sum(grp_d[nz] * var_eta))
    return grad_1d, max(hess_1d, 0.0)


def _fit_cox_val_calibration(
    days_train: NDArray[np.int64],
    outcome_train: NDArray[np.bool_],
    eta_train: NDArray[np.float64],
    days_val: NDArray[np.int64] | None,
    outcome_val: NDArray[np.bool_] | None,
    eta_val: NDArray[np.float64] | None,
    *,
    max_day: int,
    fit_slope: bool = True,
) -> tuple[float, BaselineHazard]:
    """Fit held-out validation Cox slope and O/E-calibrated smooth Breslow baseline."""
    gamma = 1.0
    if (
        fit_slope
        and days_val is not None
        and outcome_val is not None
        and eta_val is not None
        and bool(np.any(outcome_val))
        and float(np.std(eta_val)) > 1e-12
    ):
        eta_c = eta_val - float(np.mean(eta_val))
        val_max = int(np.max(days_val))
        val_order = (
            None if val_max <= _COX_BUCKET_MAX_DAY else np.argsort(days_val, kind="mergesort")
        )
        prior_tau = 2.0
        g_cur = 1.0
        for _ in range(6):
            g_1d, h_1d = _cox_breslow_1d_grad_hess(
                eta_c,
                g_cur,
                days_val,
                outcome_val,
                max_day=val_max,
                sorted_order=val_order,
            )
            grad_1d = g_1d + prior_tau * (g_cur - 1.0)
            hess_1d = max(h_1d, 0.0) + prior_tau
            if not math.isfinite(grad_1d) or not math.isfinite(hess_1d) or hess_1d <= 1e-12:
                break
            step = max(-0.5, min(0.5, grad_1d / hess_1d))
            g_new = max(0.5, min(2.0, g_cur - step))
            if abs(g_new - g_cur) < 1e-5:
                g_cur = g_new
                break
            g_cur = g_new
        gamma = float(g_cur)

    baseline = breslow(days_train, outcome_train, gamma * eta_train)
    if max_day > baseline.last_day:
        baseline = BaselineHazard(
            np.append(baseline._days, max_day),
            np.append(baseline._cumulative, baseline._cumulative[-1]),
        )
    if (
        days_val is not None
        and outcome_val is not None
        and eta_val is not None
        and bool(np.any(outcome_val))
    ):
        b_days = baseline._days
        b_cum = baseline._cumulative
        idx = np.searchsorted(b_days, days_val, side="right") - 1
        h0_val = np.where(idx >= 0, b_cum[np.clip(idx, 0, b_cum.size - 1)], 0.0)
        pos = h0_val > 0.0
        exp_val = (
            float(
                np.sum(np.exp(np.clip(np.log(h0_val[pos]) + gamma * eta_val[pos], -700.0, 700.0)))
            )
            if bool(np.any(pos))
            else 0.0
        )
        obs_val = float(np.sum(outcome_val))
        if math.isfinite(exp_val) and exp_val > 0.0:
            scale = max(0.25, min(4.0, (obs_val + 0.5) / (exp_val + 0.5)))
            baseline = BaselineHazard(
                baseline._days.copy(),
                baseline._cumulative * scale,
            )
    return gamma, baseline


def _dct_basis_matrix(k_bins: int, n_basis: int) -> NDArray[np.float64]:
    """Return ``(k_bins, R)`` smooth DCT-II basis matrix (col 0 = constant PH mode)."""
    r_dim = max(1, min(int(n_basis), int(k_bins)))
    basis = np.empty((k_bins, r_dim), dtype=np.float64)
    basis[:, 0] = 1.0
    if r_dim > 1:
        k_idx = np.arange(k_bins, dtype=np.float64) + 0.5
        for r in range(1, r_dim):
            alpha = 1.0 / (1.0 + 0.5 * float(r))
            basis[:, r] = alpha * np.cos(math.pi * float(r) * k_idx / float(k_bins))
    return basis


def _build_interval_exposure_events(
    days_at_risk: NDArray[np.int64],
    outcome: NDArray[np.bool_],
    edges: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return exact ``(exposure, events)`` arrays of shape ``(N, K)`` for Poisson hazard."""
    n = days_at_risk.size
    k_bins = edges.size - 1
    max_day = int(edges[-1])
    widths = (edges[1:] - edges[:-1]).astype(np.float64)
    clipped = np.minimum(days_at_risk, max_day)
    last_bin = np.clip(np.searchsorted(edges, clipped, side="left") - 1, 0, k_bins - 1)
    is_event_in_range = outcome & (days_at_risk <= max_day)

    events = np.zeros((n, k_bins), dtype=np.float64)
    k_grid = np.arange(k_bins, dtype=np.int64)[None, :]
    full_mask = k_grid < last_bin[:, None]
    exposure = np.where(full_mask, widths[None, :], 0.0)
    rows = np.arange(n, dtype=np.int64)
    rem = np.maximum((clipped - edges[last_bin]).astype(np.float64), 1.0)
    exposure[rows, last_bin] = rem
    ev_rows = np.flatnonzero(is_event_in_range)
    if ev_rows.size > 0:
        events[ev_rows, last_bin[ev_rows]] = 1.0
    return exposure, events


def _compute_cutpoints(
    days_at_risk: NDArray[np.int64],
    outcome: NDArray[np.bool_],
    n_intervals: int,
    binning: Literal["quantile", "uniform"],
    *,
    max_day: int | None = None,
) -> NDArray[np.int64]:
    """Return strictly increasing integer interval boundaries ``[0, b_1, ..., max_day]``."""
    resolved_max = (
        int(np.max(days_at_risk))
        if max_day is None
        else max(int(max_day), int(np.max(days_at_risk)))
    )
    if resolved_max < 1:
        raise DataError(
            message(
                "Survival training days_at_risk must contain positive days.",
                "At least one day of follow-up is required to fit a survival model.",
                "Ensure days_at_risk >= 1.",
                resolved_max,
            )
        )
    k = max(1, min(int(n_intervals), resolved_max))
    if k == 1:
        return np.array([0, resolved_max], dtype=np.int64)
    if binning == "quantile":
        event_days = days_at_risk[outcome]
        if event_days.size >= 2:
            probs = np.linspace(0.0, 1.0, k + 1)[1:-1]
            interior = np.rint(np.quantile(event_days, probs)).astype(np.int64)
            interior = np.clip(interior, 1, resolved_max - 1)
            edges = np.unique(np.concatenate(([0], interior, [resolved_max])))
            if edges.size >= 2:
                return edges.astype(np.int64, copy=False)
    raw = np.rint(np.linspace(0, resolved_max, k + 1)).astype(np.int64)
    raw[0] = 0
    raw[-1] = resolved_max
    return np.unique(raw).astype(np.int64, copy=False)


def _interval_time_features(
    edges: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return per-interval ``(midpoint, log_width)`` arrays of length ``len(edges) - 1``."""
    left = edges[:-1].astype(np.float64)
    right = edges[1:].astype(np.float64)
    widths = np.maximum(right - left, 1.0)
    mids = 0.5 * (left + right)
    return mids, np.log(widths)


@dataclass(slots=True)
class _PersonPeriodPlan:
    """Compact index plan for person-period expansion (never holds expanded X in RAM)."""

    patient_idx: NDArray[np.int64]
    bin_idx: NDArray[np.int32]
    label: NDArray[np.float32]
    weight: NDArray[np.float32] | None
    offset: NDArray[np.float64]
    base_offset: float
    empirical_hazards: NDArray[np.float64]


def _geometric_sample_positions(total: int, q: float, seed: int) -> NDArray[np.int64]:
    """Sample positions in ``[0, total)`` independently with probability ``q`` in O(kept)."""
    if total <= 0 or q <= 0.0:
        return np.empty(0, dtype=np.int64)
    if q >= 1.0:
        return np.arange(total, dtype=np.int64)
    rng = np.random.default_rng(seed)
    chunks: list[NDArray[np.int64]] = []
    cursor = -1
    batch = max(1024, min(262_144, int(total * q * 1.25) + 64))
    while True:
        steps = rng.geometric(q, size=batch).astype(np.int64, copy=False)
        pos = cursor + np.cumsum(steps)
        valid = pos < total
        if not bool(np.all(valid)):
            chunks.append(pos[valid])
            break
        chunks.append(pos)
        cursor = int(pos[-1])
        if cursor >= total - 1:
            break
    if not chunks:
        return np.empty(0, dtype=np.int64)
    return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)


def _build_person_period_plan(
    days_at_risk: NDArray[np.int64],
    outcome: NDArray[np.bool_],
    edges: NDArray[np.int64],
    *,
    method: Literal["discrete", "poisson"],
    max_person_periods: int | None,
    seed: int,
    base_offset_override: float | None = None,
) -> _PersonPeriodPlan:
    """Construct compact person-period indices, labels, offsets, and optional IPW weights."""
    n = days_at_risk.size
    k_bins = edges.size - 1
    max_day = int(edges[-1])
    widths = (edges[1:] - edges[:-1]).astype(np.float64)

    clipped = np.minimum(days_at_risk, max_day)
    last_bin = np.clip(np.searchsorted(edges, clipped, side="left") - 1, 0, k_bins - 1)
    is_event_in_range = outcome & (days_at_risk <= max_day)

    if method == "discrete":
        # Half-interval rule for partially censored final bin: keep censored final bin when
        # observed follow-up covers at least half of that interval (or reaches max_day).
        rem = (clipped - edges[last_bin]).astype(np.float64)
        keep_final = is_event_in_range | (days_at_risk >= max_day) | (rem >= 0.5 * widths[last_bin])
        n_active = last_bin + keep_final.astype(np.int64)
    else:
        # Piecewise-exponential Poisson uses exact exposure in every touched bin.
        n_active = last_bin + 1

    # Compute exact empirical per-bin hazards/rates (used for constant fallback & base_offset).
    bin_events = np.bincount(last_bin[is_event_in_range], minlength=k_bins).astype(np.float64)
    if method == "discrete":
        # Patients at risk in bin k: all i with n_active[i] > k.
        at_risk_diff = np.bincount(n_active, minlength=k_bins + 1).astype(np.float64)
        bin_at_risk = np.cumsum(at_risk_diff[::-1])[::-1][1:]
        emp_h = np.divide(
            bin_events,
            np.maximum(bin_at_risk, 1.0),
            out=np.zeros(k_bins, dtype=np.float64),
            where=bin_at_risk > 0,
        )
        emp_h = np.clip(emp_h, 0.0, 1.0 - 1e-7)
        total_pp = int(np.sum(n_active))
        total_events = int(np.sum(is_event_in_range))
        if base_offset_override is not None:
            base_offset = float(base_offset_override)
        else:
            p0 = min(max((total_events + 0.5) / max(total_pp + 1.0, 1.0), 1e-7), 1.0 - 1e-7)
            base_offset = math.log(p0 / (1.0 - p0))
    else:
        # Exact total person-days exposure per bin across all patients.
        # Patient i contributes full width to bins 0..last_bin[i]-1 and rem[i] to last_bin[i].
        rem = np.maximum((clipped - edges[last_bin]).astype(np.float64), 1.0)
        full_count_diff = np.bincount(last_bin, minlength=k_bins + 1).astype(np.float64)
        full_at_risk = np.cumsum(full_count_diff[::-1])[::-1][1:]
        partial_exp = np.bincount(last_bin, weights=rem, minlength=k_bins).astype(np.float64)
        bin_exp = full_at_risk * widths + partial_exp
        emp_h = np.divide(
            bin_events,
            np.maximum(bin_exp, 1.0),
            out=np.zeros(k_bins, dtype=np.float64),
            where=bin_exp > 0,
        )
        total_pp = int(np.sum(n_active))
        total_events = int(np.sum(is_event_in_range))
        total_exp = float(np.sum(bin_exp))
        if base_offset_override is not None:
            base_offset = float(base_offset_override)
        else:
            rate0 = max((total_events + 0.5) / max(total_exp, 1.0), 1e-9)
            base_offset = math.log(rate0)

    if total_pp == 0:
        return _PersonPeriodPlan(
            patient_idx=np.empty(0, dtype=np.int64),
            bin_idx=np.empty(0, dtype=np.int32),
            label=np.empty(0, dtype=np.float32),
            weight=None,
            offset=np.empty(0, dtype=np.float64),
            base_offset=base_offset,
            empirical_hazards=emp_h,
        )

    n_neg = total_pp - total_events
    use_subsample = (
        max_person_periods is not None and total_pp > int(max_person_periods) and n_neg > 0
    )

    if not use_subsample:
        patient_idx = np.repeat(np.arange(n, dtype=np.int64), n_active)
        starts = np.empty(n, dtype=np.int64)
        if n > 0:
            starts[0] = 0
            if n > 1:
                np.cumsum(n_active[:-1], out=starts[1:])
        bin_idx = (np.arange(total_pp, dtype=np.int64) - np.repeat(starts, n_active)).astype(
            np.int32
        )
        is_last = bin_idx == last_bin[patient_idx]
        label = (is_last & is_event_in_range[patient_idx]).astype(np.float32)
        if method == "discrete":
            offset = np.full(total_pp, base_offset, dtype=np.float64)
        else:
            exp_full = widths[bin_idx]
            exp_final = np.maximum((clipped[patient_idx] - edges[bin_idx]).astype(np.float64), 1.0)
            exposure = np.where(is_last, exp_final, exp_full)
            offset = np.log(exposure) + base_offset
        return _PersonPeriodPlan(
            patient_idx=patient_idx,
            bin_idx=bin_idx,
            label=label,
            weight=None,
            offset=offset,
            base_offset=base_offset,
            empirical_hazards=emp_h,
        )

    # Exact subsampling: keep 100% of event rows, geometric-skip sample non-event rows at rate q.
    assert max_person_periods is not None
    target_neg = max(1, int(max_person_periods) - total_events)
    q = min(1.0, float(target_neg) / float(n_neg))

    ev_patients = np.flatnonzero(is_event_in_range).astype(np.int64)
    ev_bins = last_bin[ev_patients].astype(np.int32)

    neg_per_patient = n_active - is_event_in_range.astype(np.int64)
    neg_cum = np.cumsum(neg_per_patient, dtype=np.int64)
    sampled_pos = _geometric_sample_positions(n_neg, q, seed)
    neg_patients = np.searchsorted(neg_cum, sampled_pos, side="right").astype(np.int64)
    prev_cum = np.where(neg_patients > 0, neg_cum[np.maximum(neg_patients - 1, 0)], 0)
    neg_bins = (sampled_pos - prev_cum).astype(np.int32)

    patient_idx = np.concatenate([ev_patients, neg_patients])
    bin_idx = np.concatenate([ev_bins, neg_bins])
    n_ev = ev_patients.size
    n_kept_neg = neg_patients.size
    n_kept = n_ev + n_kept_neg
    label = np.zeros(n_kept, dtype=np.float32)
    label[:n_ev] = 1.0

    # Deterministic order by (patient_idx, bin_idx) for cache-friendly CSR slicing.
    order = np.lexsort((bin_idx, patient_idx))
    patient_idx = patient_idx[order]
    bin_idx = bin_idx[order]
    label = label[order]

    if method == "discrete":
        # Exact logistic offset: logit(P(Y=1|x,S=1)) = logit(p(x)) - log(q).
        offset = np.full(n_kept, base_offset - math.log(q), dtype=np.float64)
        weight = None
    else:
        is_last = bin_idx == last_bin[patient_idx]
        exp_full = widths[bin_idx]
        exp_final = np.maximum((clipped[patient_idx] - edges[bin_idx]).astype(np.float64), 1.0)
        exposure = np.where(is_last, exp_final, exp_full)
        offset = np.log(exposure) + base_offset
        inv_q = np.float32(1.0 / q)
        weight = np.where(label > 0.5, np.float32(1.0), inv_q).astype(np.float32)

    return _PersonPeriodPlan(
        patient_idx=patient_idx,
        bin_idx=bin_idx,
        label=label,
        weight=weight,
        offset=offset,
        base_offset=base_offset,
        empirical_hazards=emp_h,
    )


def _append_two_time_cols(
    csr: csr_array,
    mid_vals: NDArray[np.float64],
    log_w_vals: NDArray[np.float64],
    *,
    dtype: Literal["float32", "float64"],
) -> csr_array:
    """Append two dense scalar time columns ``(midpoint, log_width)`` to a CSR matrix."""
    out_dtype = np.float32 if dtype == "float32" else np.float64
    n_rows, n_cols = csr.shape
    old_nnz = int(csr.nnz)
    new_nnz = old_nnz + 2 * n_rows
    row_nnz = np.diff(csr.indptr).astype(np.int64, copy=False)
    new_row_nnz = row_nnz + 2
    indptr = np.empty(n_rows + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(new_row_nnz, out=indptr[1:])

    use_i32 = max(new_nnz, n_cols + 2) <= np.iinfo(np.int32).max
    idx_dtype = np.int32 if use_i32 else np.int64
    indices = np.empty(new_nnz, dtype=idx_dtype)
    data = np.empty(new_nnz, dtype=out_dtype)

    if old_nnz > 0:
        row_ids = np.repeat(np.arange(n_rows, dtype=np.int64), row_nnz)
        old_pos = np.arange(old_nnz, dtype=np.int64) + 2 * row_ids
        indices[old_pos] = csr.indices.astype(idx_dtype, copy=False)
        data[old_pos] = csr.data.astype(out_dtype, copy=False)

    end_pos = indptr[1:]
    indices[end_pos - 2] = n_cols
    indices[end_pos - 1] = n_cols + 1
    data[end_pos - 2] = mid_vals.astype(out_dtype, copy=False)
    data[end_pos - 1] = log_w_vals.astype(out_dtype, copy=False)
    return canonical_csr(indptr, indices, data, (n_rows, n_cols + 2))


def _check_survival_horizons(
    horizons: Sequence[int] | None,
    max_day: int,
    *,
    estimator_name: str,
) -> tuple[int, ...]:
    """Validate survival horizons against ``[1, max_day]``."""
    if horizons is None or len(horizons) == 0:
        raise DataError(
            message(
                f"{estimator_name} requires at least one prediction horizon.",
                "Survival models predict cumulative risk at explicit day horizons.",
                "Pass horizons=[365] or evaluate through pg.predict / pg.validate.",
                horizons,
            )
        )
    items = list(horizons)
    invalid = [
        h for h in items if isinstance(h, (bool, np.bool_)) or not isinstance(h, (int, np.integer))
    ]
    if invalid:
        raise DataError(
            message(
                f"{estimator_name} horizons must be whole integers.",
                "Horizon h means by the end of the h-th day at risk; booleans and "
                "non-integer floats are not valid day horizons.",
                "Pass positive whole numbers of days, such as horizons=[180, 365].",
                invalid,
            )
        )
    hs = tuple(int(h) for h in items)
    bad = [h for h in hs if h < 1 or h > max_day]
    if bad:
        raise DataError(
            message(
                f"Requested horizon(s) {bad} fall outside the fitted follow-up range "
                f"[1, {max_day}].",
                f"This {estimator_name} model was fitted on follow-up up to day {max_day} "
                "and cannot extrapolate beyond the last observed day.",
                f"Request horizons between 1 and {max_day}.",
                bad,
            )
        )
    return hs


def _accumulate_bin_risk(
    cum_neg_log_s: NDArray[np.float64],
    pred_k: NDArray[np.float64],
    *,
    method: Literal["discrete", "poisson"],
    left: int,
    right: int,
    hs_arr: NDArray[np.int64],
) -> None:
    """Update ``-log S(h|x)`` in place with predictions for interval ``(left, right]``."""
    width = float(max(right - left, 1))
    covered = np.clip((hs_arr - left).astype(np.float64), 0.0, width)
    active = covered > 0.0
    if not bool(np.any(active)):
        return
    if method == "discrete":
        h_k = np.clip(pred_k, 0.0, 1.0 - 1e-15)
        neg_log_1m_h = -np.log1p(-h_k)
        frac = covered[active] / width
        cum_neg_log_s[:, active] += neg_log_1m_h[:, None] * frac[None, :]
    else:
        lam_k = np.maximum(pred_k, 0.0)
        days_k = covered[active]
        cum_neg_log_s[:, active] += lam_k[:, None] * days_k[None, :]


def _constant_risk_matrix(
    n_rows: int,
    horizons: tuple[int, ...],
    edges: NDArray[np.int64],
    empirical_hazards: NDArray[np.float64],
    *,
    method: Literal["discrete", "poisson"],
) -> NDArray[np.float64]:
    """Return constant survival risk matrix ``(n_rows, len(horizons))`` from interval hazards."""
    hs_arr = np.asarray(horizons, dtype=np.int64)
    cum = np.zeros((1, hs_arr.size), dtype=np.float64)
    k_needed = int(np.searchsorted(edges, max(horizons), side="left"))
    k_needed = max(1, min(k_needed, edges.size - 1))
    for k in range(k_needed):
        _accumulate_bin_risk(
            cum,
            np.array([float(empirical_hazards[k])], dtype=np.float64),
            method=method,
            left=int(edges[k]),
            right=int(edges[k + 1]),
            hs_arr=hs_arr,
        )
    row_risk = np.clip(-np.expm1(-cum[0]), 0.0, 1.0)
    return np.broadcast_to(row_risk[None, :], (n_rows, hs_arr.size)).copy()


def _check_survival_risk_matrix(
    risks: NDArray[np.float64],
    n_rows: int,
    n_horizons: int,
    *,
    estimator_name: str,
) -> NDArray[np.float64]:
    arr = np.asarray(risks, dtype=np.float64)
    if arr.shape != (n_rows, n_horizons) or not bool(np.all(np.isfinite(arr))):
        raise DataError(
            message(
                f"{estimator_name} returned invalid survival risk predictions.",
                "Survival risks must be finite probabilities in [0, 1] with shape "
                f"({n_rows}, {n_horizons}).",
                "Check covariates for non-finite entries or refit the model.",
                arr.shape,
            )
        )
    return np.clip(arr, 0.0, 1.0)


def _save_baseline_hazard(target: Path, baseline: BaselineHazard) -> None:
    write_parquet(baseline.to_arrow(), target / "baseline_hazard.parquet")


def _load_baseline_hazard(source: Path) -> BaselineHazard:
    path = source / "baseline_hazard.parquet"
    if not path.is_file():
        raise DataError(
            message(
                "The saved survival boosting directory has no baseline_hazard.parquet.",
                "A Cox-objective survival boosting model stores its Breslow baseline hazard.",
                "Copy the whole saved model directory together.",
                str(path),
            )
        )
    return BaselineHazard.from_arrow(read_parquet(path))


class SurvivalXGBoostFitted(FittedEstimator):
    """Fitted state of a `SurvivalXGBoost` model."""

    __slots__ = (
        "_base_log_hazards",
        "_base_offset",
        "_baseline",
        "_best_rounds",
        "_booster",
        "_constant_hazards",
        "_covariate_ids",
        "_cox_slope",
        "_dct_basis",
        "_edges",
        "_max_day",
        "_method",
        "_n_trees",
    )

    def __init__(
        self,
        booster: Any | None,
        *,
        method: Literal["discrete", "poisson", "cox", "dct"],
        covariate_ids: Sequence[int] | NDArray[np.int64],
        n_trees: int,
        max_day: int,
        edges: NDArray[np.int64] | None = None,
        base_offset: float = 0.0,
        baseline: BaselineHazard | None = None,
        best_rounds: int | None = None,
        constant_hazards: NDArray[np.float64] | None = None,
        cox_slope: float = 1.0,
        dct_basis: NDArray[np.float64] | None = None,
        base_log_hazards: NDArray[np.float64] | None = None,
    ) -> None:
        self._booster = booster
        self._method: Literal["discrete", "poisson", "cox", "dct"] = method
        ids = np.asarray(covariate_ids, dtype=np.int64).copy()
        ids.flags.writeable = False
        self._covariate_ids = ids
        self._n_trees = int(n_trees)
        self._max_day = int(max_day)
        if edges is not None:
            e = np.asarray(edges, dtype=np.int64).copy()
            e.flags.writeable = False
            self._edges: NDArray[np.int64] | None = e
        else:
            self._edges = None
        self._base_offset = float(base_offset)
        self._baseline = baseline
        self._best_rounds = best_rounds
        self._cox_slope = float(cox_slope)
        if constant_hazards is not None:
            ch = np.asarray(constant_hazards, dtype=np.float64).copy()
            ch.flags.writeable = False
            self._constant_hazards: NDArray[np.float64] | None = ch
        else:
            self._constant_hazards = None
        if dct_basis is not None:
            ub = np.asarray(dct_basis, dtype=np.float64).copy()
            ub.flags.writeable = False
            self._dct_basis: NDArray[np.float64] | None = ub
        else:
            self._dct_basis = None
        if base_log_hazards is not None:
            blh = np.asarray(base_log_hazards, dtype=np.float64).copy()
            blh.flags.writeable = False
            self._base_log_hazards: NDArray[np.float64] | None = blh
        else:
            self._base_log_hazards = None

    @property
    def best_rounds(self) -> int | None:
        return self._best_rounds

    @property
    def n_trees(self) -> int:
        return self._n_trees

    @property
    def max_day(self) -> int:
        """Largest follow-up day supported by this fitted survival model."""
        return self._max_day

    @property
    def baseline(self) -> BaselineHazard | None:
        return self._baseline

    @property
    def baseline_hazard(self) -> pa.Table | None:
        return None if self._baseline is None else self._baseline.to_arrow()

    def predict_margin(self, features: Features) -> NDArray[np.float64]:
        """Return raw linear predictor margin for Cox survival models."""
        if self._method != "cox":
            raise DataError(
                message(
                    f"predict_margin is only supported for method='cox', not {self._method!r}.",
                    "Discrete, Poisson, and DCT survival models output per-interval hazards.",
                    "Use predict_risk(..., horizons=...) instead.",
                    self._method,
                )
            )
        _validate_tree_predict(features, self._covariate_ids, estimator_name="SurvivalXGBoost")
        if features.n_rows == 0:
            return np.empty(0, dtype=np.float64)
        if self._booster is None or self._n_trees == 0:
            return np.zeros(features.n_rows, dtype=np.float64)
        eta = _xgboost_predict_rows(
            self._booster, features, n_trees=self._n_trees, output_margin=True
        )
        return np.asarray(eta, dtype=np.float64) * self._cox_slope

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        """Return cumulative survival risk ``(n_rows, len(horizons))`` in ``[0, 1]``."""
        _validate_tree_predict(features, self._covariate_ids, estimator_name="SurvivalXGBoost")
        hs = _check_survival_horizons(horizons, self._max_day, estimator_name="SurvivalXGBoost")
        n_rows = features.n_rows
        if n_rows == 0:
            return np.empty((0, len(hs)), dtype=np.float64)

        if self._method == "cox":
            assert self._baseline is not None
            if self._booster is None or self._n_trees == 0:
                base_at = self._baseline.at(hs)
                risk = -np.expm1(-base_at)
                return np.broadcast_to(risk[None, :], (n_rows, len(hs))).copy()
            eta = (
                _xgboost_predict_rows(
                    self._booster, features, n_trees=self._n_trees, output_margin=True
                )
                * self._cox_slope
            )
            risks = self._baseline.risk(eta, hs)
            return _check_survival_risk_matrix(
                risks, n_rows, len(hs), estimator_name="SurvivalXGBoost"
            )

        assert self._edges is not None
        if self._method == "dct":
            if self._booster is None or self._n_trees == 0:
                assert self._constant_hazards is not None
                return _constant_risk_matrix(
                    n_rows, hs, self._edges, self._constant_hazards, method="poisson"
                )
            assert self._dct_basis is not None and self._base_log_hazards is not None
            edges = self._edges
            hs_arr = np.asarray(hs, dtype=np.int64)
            k_needed = max(
                1, min(int(np.searchsorted(edges, max(hs), side="left")), edges.size - 1)
            )
            raw_z = _xgboost_predict_rows(
                self._booster, features, n_trees=self._n_trees, output_margin=True
            )
            r_dim = self._dct_basis.shape[1]
            z_mat = raw_z.reshape(n_rows, r_dim)
            u_sub = self._dct_basis[:k_needed]
            beta_sub = self._base_log_hazards[:k_needed]
            log_lam = np.clip(beta_sub[None, :] + z_mat @ u_sub.T, -30.0, 20.0)
            lam = np.exp(log_lam)
            cum_neg_log_s = np.zeros((n_rows, len(hs)), dtype=np.float64)
            for k in range(k_needed):
                _accumulate_bin_risk(
                    cum_neg_log_s,
                    lam[:, k],
                    method="poisson",
                    left=int(edges[k]),
                    right=int(edges[k + 1]),
                    hs_arr=hs_arr,
                )
            risks = -np.expm1(-cum_neg_log_s)
            return _check_survival_risk_matrix(
                risks, n_rows, len(hs), estimator_name="SurvivalXGBoost"
            )

        if self._booster is None:
            assert self._constant_hazards is not None
            return _constant_risk_matrix(
                n_rows, hs, self._edges, self._constant_hazards, method=self._method
            )

        hs_arr = np.asarray(hs, dtype=np.int64)
        edges = self._edges
        mids, log_ws = _interval_time_features(edges)
        k_needed = max(1, min(int(np.searchsorted(edges, max(hs), side="left")), edges.size - 1))

        fill_mask, drop_zero = _xgboost_fill_masks(features)
        fill_cols = np.flatnonzero(fill_mask)
        chunk_rows = (
            max(1, min(_PP_CHUNK_ROWS, _MAX_DENSE_ZERO_ELEMENTS // max(1, int(fill_cols.size))))
            if fill_cols.size > 0
            else _PP_CHUNK_ROWS
        )
        mat = features.to_csr()
        cum_neg_log_s = np.zeros((n_rows, len(hs)), dtype=np.float64)

        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            n_sub = end - start
            prepared_sub = _prepare_csr_slice(
                mat[start:end],
                fill_mask=fill_mask,
                drop_zero=drop_zero,
                fill_value=0.0,
                estimator_label="SurvivalXGBoost",
                dtype="float32",
            )
            sub_cum = np.zeros((n_sub, len(hs)), dtype=np.float64)
            for k in range(k_needed):
                aug = _append_two_time_cols(
                    prepared_sub,
                    np.full(n_sub, mids[k], dtype=np.float64),
                    np.full(n_sub, log_ws[k], dtype=np.float64),
                    dtype="float32",
                )
                raw_margin = np.asarray(
                    self._booster.inplace_predict(
                        aug,
                        iteration_range=(0, self._n_trees),
                        predict_type="margin",
                        missing=np.nan,
                    ),
                    dtype=np.float64,
                )
                shifted = raw_margin + self._base_offset
                if self._method == "discrete":
                    pred_k = 1.0 / (1.0 + np.exp(-np.clip(shifted, -500.0, 500.0)))
                else:
                    pred_k = np.exp(np.clip(shifted, -500.0, 50.0))
                _accumulate_bin_risk(
                    sub_cum,
                    pred_k,
                    method=self._method,
                    left=int(edges[k]),
                    right=int(edges[k + 1]),
                    hs_arr=hs_arr,
                )
            cum_neg_log_s[start:end] = sub_cum

        risks = -np.expm1(-cum_neg_log_s)
        return _check_survival_risk_matrix(risks, n_rows, len(hs), estimator_name="SurvivalXGBoost")

    def importance(self) -> Mapping[int, float]:
        if self._booster is None or self._n_trees == 0:
            return {}
        from prognos._backends.boosting import _FEATURE_NAME

        raw = self._booster.get_score(importance_type="total_gain")
        out: dict[int, float] = {}
        n_features = self._covariate_ids.size
        for name, score in raw.items():
            match = _FEATURE_NAME.match(str(name))
            if match is None:
                continue
            index = int(match.group(1))
            value = float(score)
            # Indices >= n_features are synthetic interval time features and are skipped.
            if 0 <= index < n_features and value != 0.0 and math.isfinite(value):
                out[int(self._covariate_ids[index])] = value
        return out

    def save(self, directory: str | os.PathLike[str]) -> None:
        target = Path(directory)
        _save_tree_covariates(target, self._covariate_ids)
        version: str | None = None
        if self._booster is not None and self._n_trees > 0:
            xgb = _xgboost()
            version = str(xgb.__version__)
            self._booster.save_model(str(target / "model.json"))
        if self._baseline is not None:
            _save_baseline_hazard(target, self._baseline)
        payload: dict[str, Any] = {
            "format": _XGB_FORMAT,
            "method": self._method,
            "n_features": int(self._covariate_ids.size),
            "n_trees": self._n_trees,
            "max_day": self._max_day,
            "base_offset": self._base_offset,
            "edges": None if self._edges is None else [int(e) for e in self._edges.tolist()],
            "constant_hazards": (
                None
                if self._constant_hazards is None
                else [float(h) for h in self._constant_hazards.tolist()]
            ),
            "has_booster": self._booster is not None and self._n_trees > 0,
            "xgboost_version": version,
        }
        if self._method == "cox" and self._cox_slope != 1.0:
            payload["cox_slope"] = float(self._cox_slope)
        if self._dct_basis is not None:
            payload["dct_basis"] = [[float(v) for v in row] for row in self._dct_basis.tolist()]
        if self._base_log_hazards is not None:
            payload["base_log_hazards"] = [float(v) for v in self._base_log_hazards.tolist()]
        (target / "estimator.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def _build_pp_xgboost_matrix(
    xgb: Any,
    features: Features,
    plan: _PersonPeriodPlan,
    edges: NDArray[np.int64],
    *,
    nthread: int,
    max_bin: int = 256,
    ref: Any | None = None,
) -> Any:
    """Build an XGBoost ``QuantileDMatrix`` for person-period rows by streaming chunks."""
    fill_mask, drop_zero = _xgboost_fill_masks(features)
    fill_cols = np.flatnonzero(fill_mask)
    if fill_cols.size > _MAX_DENSE_ZERO_COLUMNS:
        raise DataError(
            message(
                f"Too many non-binary missing_means_zero=True covariate columns "
                f"({fill_cols.size}).",
                f"Materializing explicit zeros is capped at {_MAX_DENSE_ZERO_COLUMNS} columns.",
                "Reduce the number of dense numeric covariates or use Concepts(value='count').",
                {"columns": int(fill_cols.size)},
            )
        )
    mids, log_ws = _interval_time_features(edges)
    raw_mat = features.to_csr()
    n_pp = plan.patient_idx.size
    chunk_rows = (
        max(1, min(_PP_CHUNK_ROWS, _MAX_DENSE_ZERO_ELEMENTS // max(1, int(fill_cols.size))))
        if fill_cols.size > 0
        else _PP_CHUNK_ROWS
    )

    class _PpXgbIter(xgb.DataIter):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self._pos = 0

        def reset(self) -> None:
            self._pos = 0

        def next(self, input_data: Any) -> int:
            if self._pos >= n_pp:
                return 0
            end = min(self._pos + chunk_rows, n_pp)
            p_chunk = plan.patient_idx[self._pos : end]
            b_chunk = plan.bin_idx[self._pos : end]
            prepared = _prepare_csr_slice(
                raw_mat[p_chunk],
                fill_mask=fill_mask,
                drop_zero=drop_zero,
                fill_value=0.0,
                estimator_label="SurvivalXGBoost",
                dtype="float32",
            )
            aug = _append_two_time_cols(prepared, mids[b_chunk], log_ws[b_chunk], dtype="float32")
            kw: dict[str, Any] = {
                "data": aug,
                "label": plan.label[self._pos : end],
                "base_margin": plan.offset[self._pos : end].astype(np.float32, copy=False),
            }
            if plan.weight is not None:
                kw["weight"] = plan.weight[self._pos : end]
            input_data(**kw)
            self._pos = end
            return 1

    if ref is not None:
        return xgb.QuantileDMatrix(
            _PpXgbIter(), ref=ref, missing=np.nan, nthread=nthread, max_bin=max_bin
        )
    return xgb.QuantileDMatrix(_PpXgbIter(), missing=np.nan, nthread=nthread, max_bin=max_bin)


def fit_survival_xgboost(
    spec: SurvivalXGBoost,
    training: TrainingData,
    *,
    train_margin: NDArray[np.float64] | None = None,
    val_margin: NDArray[np.float64] | None = None,
    allow_zero_trees: bool = False,
) -> SurvivalXGBoostFitted:
    """Fit a survival XGBoost model (``discrete``, ``poisson``, ``cox``, or ``dct``)."""
    covariate_ids = _validate_tree_training(
        spec,
        training,
        estimator_name="SurvivalXGBoost",
        param_names=(
            "n_trees",
            "max_depth",
            "learning_rate",
            "min_child_weight",
            "reg_lambda",
            "subsample",
            "colsample_bytree",
            "colsample_bynode",
        ),
    )
    assert not isinstance(spec.n_trees, Search)
    assert not isinstance(spec.max_depth, Search)
    assert not isinstance(spec.learning_rate, Search)
    assert not isinstance(spec.min_child_weight, Search)
    assert not isinstance(spec.reg_lambda, Search)
    assert not isinstance(spec.subsample, Search)
    assert not isinstance(spec.colsample_bytree, Search)
    assert not isinstance(spec.colsample_bynode, Search)

    days = np.asarray(training.days_at_risk, dtype=np.int64)
    outcome = np.asarray(training.outcome, dtype=np.bool_)
    if days.size == 0 or int(np.min(days)) < 1:
        raise DataError(
            message(
                "SurvivalXGBoost requires positive days_at_risk for every training row.",
                "Every entry must have at least 1 day at risk.",
                "Ensure days_at_risk >= 1.",
                int(np.min(days)) if days.size else 0,
            )
        )
    has_val = training.validation is not None and training.validation.features.n_rows > 0
    val = training.validation if has_val else None
    max_day = int(np.max(days))
    if val is not None and val.days_at_risk.size > 0:
        val_min_day = int(np.min(val.days_at_risk))
        if val_min_day < 1:
            raise DataError(
                message(
                    "SurvivalXGBoost requires positive days_at_risk for every validation row.",
                    "Every entry must have at least 1 day at risk.",
                    "Ensure validation days_at_risk >= 1.",
                    val_min_day,
                )
            )
        max_day = max(max_day, int(np.max(val.days_at_risk)))
    n_features = covariate_ids.size
    max_bin = int(spec.max_bin)
    seed32 = int(training.seed % (2**31 - 1))
    val_feats = val.features if val is not None else None
    val_days = val.days_at_risk if val is not None else None
    val_out = val.outcome if val is not None else None
    use_cache = train_margin is None and val_margin is None
    cache: dict[Any, Any] | None = getattr(_BOOSTING_CACHE, "entries", None) if use_cache else None
    max_entries = int(getattr(_BOOSTING_CACHE, "max_entries", 8))

    if spec.method == "cox":
        if n_features == 0 or not bool(np.any(outcome)):
            baseline = breslow(days, outcome, np.zeros(days.size, dtype=np.float64))
            if max_day > baseline.last_day:
                baseline = BaselineHazard(
                    np.append(baseline._days, max_day),
                    np.append(baseline._cumulative, baseline._cumulative[-1]),
                )
            return SurvivalXGBoostFitted(
                None,
                method="cox",
                covariate_ids=covariate_ids,
                n_trees=0 if allow_zero_trees else 1,
                max_day=max_day,
                baseline=baseline,
                best_rounds=(0 if allow_zero_trees else 1) if has_val else None,
            )
        xgb = _xgboost()
        if spec.device == "cpu":
            resolved_device = "cpu"
        else:
            max_row_nnz, n_cont_cols = _feature_ellpack_stats(training.features)
            resolved_device = _resolve_xgb_device(
                xgb,
                spec.device,
                n_rows=training.features.n_rows,
                max_row_nnz=max_row_nnz,
                n_cols=n_features,
                n_cont_cols=n_cont_cols,
                max_bin=max_bin,
            )
        nthread = _effective_xgb_threads(int(training.threads), n_features, device=resolved_device)
        _warn_if_omp_throttled(nthread)
        cox_key = (
            "surv_xgb_cox",
            id(training.features),
            id(val_feats) if val_feats is not None else None,
            nthread,
            max_bin,
            resolved_device,
        )
        cox_cached = None if cache is None else cache.get(cox_key)
        if (
            cox_cached is not None
            and cox_cached[2] is training.features
            and cox_cached[3] is val_feats
            and cox_cached[4] is training.days_at_risk
            and cox_cached[5] is training.outcome
            and cox_cached[6] is val_days
            and cox_cached[7] is val_out
        ):
            dtrain, dval = cox_cached[0], cox_cached[1]
        else:
            cox_cached = None
            cox_train_label = outcome.astype(np.float32)
            cox_val_label = val.outcome.astype(np.float32) if val is not None else None
            if cache is not None:
                cache.pop(cox_key, None)
                while len(cache) >= max_entries:
                    cache.pop(next(iter(cache)))
            dtrain, dval = _build_xgboost_matrices(
                xgb,
                training.features,
                cox_train_label,
                val_feats,
                cox_val_label,
                nthread=nthread,
                max_bin=max_bin,
                train_margin=(
                    None if train_margin is None else np.asarray(train_margin, dtype=np.float32)
                ),
                val_margin=(
                    None if val_margin is None else np.asarray(val_margin, dtype=np.float32)
                ),
            )
            if cache is not None:
                cache[cox_key] = (
                    dtrain,
                    dval,
                    training.features,
                    val_feats,
                    training.days_at_risk,
                    training.outcome,
                    val_days,
                    val_out,
                )

        train_max_day = int(np.max(days))
        train_order = (
            None if train_max_day <= _COX_BUCKET_MAX_DAY else np.argsort(days, kind="mergesort")
        )

        def _cox_obj(
            preds: NDArray[Any], _dmat: Any
        ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
            g, h = _cox_breslow_grad_hess(
                np.asarray(preds, dtype=np.float64).ravel(),
                days,
                outcome,
                max_day=train_max_day,
                sorted_order=train_order,
            )
            return g.astype(np.float32), h.astype(np.float32)

        params: dict[str, Any] = {
            "disable_default_eval_metric": 1,
            "base_score": 0.0,
            "max_delta_step": 1.0,
            "tree_method": "hist",
            "device": resolved_device,
            "max_bin": max_bin,
            "max_depth": int(spec.max_depth),
            "eta": float(spec.learning_rate),
            "min_child_weight": float(spec.min_child_weight),
            "reg_lambda": float(spec.reg_lambda),
            "subsample": float(spec.subsample),
            "colsample_bytree": float(spec.colsample_bytree),
            "colsample_bynode": float(spec.colsample_bynode),
            "seed": seed32,
            "nthread": nthread,
            "verbosity": 0,
        }
        num_rounds = int(spec.n_trees)
        best_rounds: int | None = None
        if dval is not None and val is not None and bool(np.any(val.outcome)):
            v_days = np.asarray(val.days_at_risk, dtype=np.int64)
            v_out = np.asarray(val.outcome, dtype=np.bool_)
            v_max_day = int(np.max(v_days))
            v_order = (
                None if v_max_day <= _COX_BUCKET_MAX_DAY else np.argsort(v_days, kind="mergesort")
            )

            def _cox_eval(preds: NDArray[Any], _dmat: Any) -> tuple[str, float]:
                return (
                    "cox-breslow",
                    _cox_breslow_nll(
                        np.asarray(preds, dtype=np.float64).ravel(),
                        v_days,
                        v_out,
                        max_day=v_max_day,
                        sorted_order=v_order,
                    ),
                )

            evals_result: dict[str, dict[str, list[float]]] = {}
            booster = xgb.train(
                params,
                dtrain,
                num_boost_round=num_rounds,
                obj=_cox_obj,
                custom_metric=_cox_eval,
                evals=[(dval, "val")],
                evals_result=evals_result,
                early_stopping_rounds=int(spec.early_stopping_rounds),
                verbose_eval=False,
            )
            best_rounds = max(1, int(booster.best_iteration) + 1)
            if allow_zero_trees and val_margin is not None:
                zero_nll = _cox_breslow_nll(
                    np.asarray(val_margin, dtype=np.float64),
                    v_days,
                    v_out,
                    max_day=v_max_day,
                    sorted_order=v_order,
                )
                val_nlls = evals_result.get("val", {}).get("cox-breslow", [])
                best_nll = (
                    float(val_nlls[best_rounds - 1])
                    if best_rounds - 1 < len(val_nlls)
                    else float("inf")
                )
                if zero_nll <= best_nll:
                    base_eta = (
                        np.zeros(days.size, dtype=np.float64)
                        if train_margin is None
                        else np.asarray(train_margin, dtype=np.float64)
                    )
                    _, baseline = _fit_cox_val_calibration(
                        days,
                        outcome,
                        base_eta,
                        v_days,
                        v_out,
                        np.asarray(val_margin, dtype=np.float64),
                        max_day=max_day,
                        fit_slope=False,
                    )
                    return SurvivalXGBoostFitted(
                        None,
                        method="cox",
                        covariate_ids=covariate_ids,
                        n_trees=0,
                        max_day=max_day,
                        baseline=baseline,
                        best_rounds=0,
                    )
            booster = booster[:best_rounds]
            used_trees = best_rounds
        else:
            booster = xgb.train(
                params, dtrain, num_boost_round=num_rounds, obj=_cox_obj, verbose_eval=False
            )
            used_trees = num_rounds
        if resolved_device != "cpu":
            booster.set_param({"device": "cpu"})
        eta_train = _xgboost_predict_rows(
            booster, training.features, n_trees=used_trees, output_margin=True
        )
        if train_margin is not None:
            eta_train = eta_train + np.asarray(train_margin, dtype=np.float64)
        if val is not None and bool(np.any(val.outcome)):
            eta_val = _xgboost_predict_rows(
                booster, val.features, n_trees=used_trees, output_margin=True
            )
            if val_margin is not None:
                eta_val = eta_val + np.asarray(val_margin, dtype=np.float64)
            cox_slope, baseline = _fit_cox_val_calibration(
                days,
                outcome,
                eta_train,
                np.asarray(val.days_at_risk, dtype=np.int64),
                np.asarray(val.outcome, dtype=np.bool_),
                eta_val,
                max_day=max_day,
                fit_slope=train_margin is None,
            )
        else:
            cox_slope, baseline = _fit_cox_val_calibration(
                days, outcome, eta_train, None, None, None, max_day=max_day
            )
        return SurvivalXGBoostFitted(
            booster,
            method="cox",
            covariate_ids=covariate_ids,
            n_trees=used_trees,
            max_day=max_day,
            baseline=baseline,
            best_rounds=best_rounds,
            cox_slope=cox_slope,
        )

    if spec.method == "dct":
        edges = _compute_cutpoints(days, outcome, spec.n_intervals, spec.binning, max_day=max_day)
        k_bins = edges.size - 1
        e_train, y_train = _build_interval_exposure_events(days, outcome, edges)
        emp_rates = np.divide(
            np.sum(y_train, axis=0),
            np.maximum(np.sum(e_train, axis=0), 1.0),
        )
        total_y = float(np.sum(y_train))
        total_e = float(np.sum(e_train))
        rate0 = max((total_y + 0.5) / max(total_e, 1.0), 1e-9)
        prior_events = 0.5
        prior_exposure = prior_events / rate0
        beta0 = np.log(
            (np.sum(y_train, axis=0) + prior_events) / (np.sum(e_train, axis=0) + prior_exposure)
        )
        if n_features == 0 or not bool(np.any(y_train > 0.5)):
            return SurvivalXGBoostFitted(
                None,
                method="dct",
                covariate_ids=covariate_ids,
                n_trees=1,
                max_day=max_day,
                edges=edges,
                best_rounds=1 if has_val else None,
                constant_hazards=emp_rates,
            )
        xgb = _xgboost()
        if spec.device == "cpu":
            resolved_device = "cpu"
        else:
            max_row_nnz, n_cont_cols = _feature_ellpack_stats(training.features)
            resolved_device = _resolve_xgb_device(
                xgb,
                spec.device,
                n_rows=training.features.n_rows,
                max_row_nnz=max_row_nnz,
                n_cols=n_features,
                n_cont_cols=n_cont_cols,
                max_bin=max_bin,
            )
        nthread = _effective_xgb_threads(int(training.threads), n_features, device=resolved_device)
        _warn_if_omp_throttled(nthread)
        basis = _dct_basis_matrix(k_bins, int(spec.n_basis))
        basis_sq = basis * basis
        r_dim = int(basis.shape[1])

        dct_key = (
            "surv_xgb_dct",
            id(training.features),
            id(val_feats) if val_feats is not None else None,
            nthread,
            max_bin,
            resolved_device,
        )
        dct_cached = None if cache is None else cache.get(dct_key)
        if (
            dct_cached is not None
            and dct_cached[2] is training.features
            and dct_cached[3] is val_feats
            and dct_cached[4] is training.days_at_risk
            and dct_cached[5] is training.outcome
            and dct_cached[6] is val_days
            and dct_cached[7] is val_out
        ):
            dtrain, dval = dct_cached[0], dct_cached[1]
        else:
            if cache is not None:
                cache.pop(dct_key, None)
                while len(cache) >= max_entries:
                    cache.pop(next(iter(cache)))
            dtrain, dval = _build_xgboost_matrices(
                xgb,
                training.features,
                outcome.astype(np.float32),
                val_feats,
                val.outcome.astype(np.float32) if val is not None else None,
                nthread=nthread,
                max_bin=max_bin,
            )
            if cache is not None:
                cache[dct_key] = (
                    dtrain,
                    dval,
                    training.features,
                    val_feats,
                    training.days_at_risk,
                    training.outcome,
                    val_days,
                    val_out,
                )

        def _dct_obj(
            preds: NDArray[Any], _dmat: Any
        ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
            z = np.asarray(preds, dtype=np.float64).reshape(-1, r_dim)
            f_mat = np.clip(beta0[None, :] + z @ basis.T, -30.0, 20.0)
            mu = e_train * np.exp(f_mat)
            g_z = (mu - y_train) @ basis
            h_z = np.maximum(mu @ basis_sq, 1e-12)
            return g_z.astype(np.float32), h_z.astype(np.float32)

        params = {
            "tree_method": "hist",
            "multi_strategy": "multi_output_tree",
            "num_target": r_dim,
            "disable_default_eval_metric": 1,
            "base_score": [0.0] * r_dim,
            "max_delta_step": 0.7,
            "max_cached_hist_node": 64,
            "device": resolved_device,
            "max_bin": max_bin,
            "max_depth": int(spec.max_depth),
            "eta": float(spec.learning_rate),
            "min_child_weight": float(spec.min_child_weight),
            "reg_lambda": float(spec.reg_lambda),
            "subsample": float(spec.subsample),
            "colsample_bytree": float(spec.colsample_bytree),
            "colsample_bynode": float(spec.colsample_bynode),
            "seed": seed32,
            "nthread": nthread,
            "verbosity": 0,
        }
        num_rounds = int(spec.n_trees)
        best_rounds = None
        if dval is not None and val is not None and bool(np.any(val.outcome)):
            e_val, y_val = _build_interval_exposure_events(
                np.asarray(val.days_at_risk, dtype=np.int64),
                np.asarray(val.outcome, dtype=np.bool_),
                edges,
            )

            def _dct_eval(preds: NDArray[Any], _dmat: Any) -> tuple[str, float]:
                z = np.asarray(preds, dtype=np.float64).reshape(-1, r_dim)
                f_mat = np.clip(beta0[None, :] + z @ basis.T, -30.0, 20.0)
                mu = e_val * np.exp(f_mat)
                nll = float(np.mean(np.sum(mu - y_val * f_mat, axis=1)))
                return "dct-nll", nll

            booster = xgb.train(
                params,
                dtrain,
                num_boost_round=num_rounds,
                obj=_dct_obj,
                custom_metric=_dct_eval,
                evals=[(dval, "val")],
                early_stopping_rounds=int(spec.early_stopping_rounds),
                verbose_eval=False,
            )
            best_rounds = max(1, int(booster.best_iteration) + 1)
            booster = booster[:best_rounds]
            used_trees = best_rounds
            if resolved_device != "cpu":
                booster.set_param({"device": "cpu"})
            # 1-parameter held-out validation baseline offset recalibration (0.1 ms).
            z_val = _xgboost_predict_rows(
                booster, val.features, n_trees=used_trees, output_margin=True
            ).reshape(val.features.n_rows, r_dim)
            f_val = np.clip(beta0[None, :] + z_val @ basis.T, -30.0, 20.0)
            exp_val = float(np.sum(e_val * np.exp(f_val)))
            obs_val = float(np.sum(y_val))
            if math.isfinite(exp_val) and exp_val > 0.0:
                delta_b0 = max(-2.0, min(2.0, math.log((obs_val + 0.5) / (exp_val + 0.5))))
                beta0 = beta0 + delta_b0
        else:
            booster = xgb.train(
                params, dtrain, num_boost_round=num_rounds, obj=_dct_obj, verbose_eval=False
            )
            used_trees = num_rounds
            if resolved_device != "cpu":
                booster.set_param({"device": "cpu"})
        return SurvivalXGBoostFitted(
            booster,
            method="dct",
            covariate_ids=covariate_ids,
            n_trees=used_trees,
            max_day=max_day,
            edges=edges,
            best_rounds=best_rounds,
            dct_basis=basis,
            base_log_hazards=beta0,
        )

    # Discrete-time SurvPE ("discrete") or Piecewise-Exponential Poisson ("poisson")
    pp_method: Literal["discrete", "poisson"] = spec.method
    if spec.device == "cpu":
        resolved_device = "cpu"
        xgb: Any | None = None
    else:
        xgb = _xgboost()
        max_row_nnz, n_cont_cols = _feature_ellpack_stats(training.features)
        est_pp_rows = int(training.features.n_rows) * int(spec.n_intervals)
        if spec.max_person_periods is not None:
            est_pp_rows = min(est_pp_rows, int(spec.max_person_periods))
        resolved_device = _resolve_xgb_device(
            xgb,
            spec.device,
            n_rows=est_pp_rows,
            max_row_nnz=max_row_nnz + 2,
            n_cols=n_features + 2,
            n_cont_cols=n_cont_cols + 2,
            max_bin=max_bin,
        )
    nthread = _effective_xgb_threads(int(training.threads), n_features + 2, device=resolved_device)
    _warn_if_omp_throttled(nthread)
    pp_key = (
        "surv_xgb_pp",
        id(training.features),
        id(val_feats) if val_feats is not None else None,
        pp_method,
        int(spec.n_intervals),
        spec.binning,
        spec.max_person_periods,
        nthread,
        seed32,
        max_bin,
        resolved_device,
    )
    pp_cached = None if cache is None else cache.get(pp_key)
    if (
        pp_cached is not None
        and pp_cached[4] is training.features
        and pp_cached[5] is val_feats
        and pp_cached[6] is training.days_at_risk
        and pp_cached[7] is training.outcome
        and pp_cached[8] is val_days
        and pp_cached[9] is val_out
    ):
        edges, base_offset, dtrain, dval = pp_cached[0], pp_cached[1], pp_cached[2], pp_cached[3]
        if xgb is None:
            xgb = _xgboost()
    else:
        pp_cached = None
        edges = _compute_cutpoints(days, outcome, spec.n_intervals, spec.binning, max_day=max_day)
        train_plan = _build_person_period_plan(
            days,
            outcome,
            edges,
            method=pp_method,
            max_person_periods=spec.max_person_periods,
            seed=seed32,
        )
        base_offset = float(train_plan.base_offset)
        if (
            n_features == 0
            or train_plan.patient_idx.size == 0
            or not bool(np.any(train_plan.label > 0.5))
        ):
            return SurvivalXGBoostFitted(
                None,
                method=pp_method,
                covariate_ids=covariate_ids,
                n_trees=1,
                max_day=max_day,
                edges=edges,
                base_offset=base_offset,
                best_rounds=1 if has_val else None,
                constant_hazards=train_plan.empirical_hazards,
            )

        if xgb is None:
            xgb = _xgboost()
        if cache is not None:
            cache.pop(pp_key, None)
            while len(cache) >= max_entries:
                cache.pop(next(iter(cache)))
        dtrain = _build_pp_xgboost_matrix(
            xgb, training.features, train_plan, edges, nthread=nthread, max_bin=max_bin
        )
        dval = None
        if val is not None:
            val_plan = _build_person_period_plan(
                np.asarray(val.days_at_risk, dtype=np.int64),
                np.asarray(val.outcome, dtype=np.bool_),
                edges,
                method=pp_method,
                max_person_periods=spec.max_person_periods,
                seed=(seed32 ^ 0x5A5A5A5A) & 0x7FFFFFFF,
                base_offset_override=base_offset,
            )
            if val_plan.patient_idx.size > 0:
                dval = _build_pp_xgboost_matrix(
                    xgb, val.features, val_plan, edges, nthread=nthread, max_bin=max_bin, ref=dtrain
                )
            del val_plan
        del train_plan
        if cache is not None:
            cache[pp_key] = (
                edges,
                base_offset,
                dtrain,
                dval,
                training.features,
                val_feats,
                training.days_at_risk,
                training.outcome,
                val_days,
                val_out,
            )

    # base_score=0.5 (logit=0) or 1.0 (log=0) prevents XGBoost from double-counting the intercept
    # during inplace_predict(..., predict_type="margin") when base_margin was used at train time.
    if pp_method == "discrete":
        obj, metric, base_score = "binary:logistic", "logloss", 0.5
    else:
        obj, metric, base_score = "count:poisson", "poisson-nloglik", 1.0
    params = {
        "objective": obj,
        "eval_metric": metric,
        "base_score": base_score,
        "tree_method": "hist",
        "device": resolved_device,
        "max_bin": max_bin,
        "max_depth": int(spec.max_depth),
        "eta": float(spec.learning_rate),
        "min_child_weight": float(spec.min_child_weight),
        "reg_lambda": float(spec.reg_lambda),
        "subsample": float(spec.subsample),
        "colsample_bytree": float(spec.colsample_bytree),
        "colsample_bynode": float(spec.colsample_bynode),
        "seed": seed32,
        "nthread": nthread,
        "verbosity": 0,
    }
    num_rounds = int(spec.n_trees)
    if dval is not None:
        booster = xgb.train(
            params,
            dtrain,
            num_boost_round=num_rounds,
            evals=[(dval, "val")],
            early_stopping_rounds=int(spec.early_stopping_rounds),
            verbose_eval=False,
        )
        best_rounds = max(1, int(booster.best_iteration) + 1)
        booster = booster[:best_rounds]
        if resolved_device != "cpu":
            booster.set_param({"device": "cpu"})
        return SurvivalXGBoostFitted(
            booster,
            method=pp_method,
            covariate_ids=covariate_ids,
            n_trees=best_rounds,
            max_day=max_day,
            edges=edges,
            base_offset=base_offset,
            best_rounds=best_rounds,
        )

    booster = xgb.train(params, dtrain, num_boost_round=num_rounds, verbose_eval=False)
    if resolved_device != "cpu":
        booster.set_param({"device": "cpu"})
    return SurvivalXGBoostFitted(
        booster,
        method=pp_method,
        covariate_ids=covariate_ids,
        n_trees=num_rounds,
        max_day=max_day,
        edges=edges,
        base_offset=base_offset,
        best_rounds=None,
    )


def _load_survival_header(
    directory: str | os.PathLike[str],
    *,
    kind: str,
    version: tuple[int, int],
) -> tuple[Path, dict[str, Any], int, int, NDArray[np.int64]]:
    import pyarrow as pa

    source = Path(directory)
    try:
        header = json.loads((source / "estimator.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DataError(
            message(
                "The survival boosting estimator directory could not be read.",
                f"estimator.json could not be parsed: {error}.",
                "Load a model directory written by Model.save.",
                str(source),
            )
        ) from error
    if not isinstance(header, dict):
        raise DataError(
            message(
                "The saved survival boosting header is not a JSON object.",
                "estimator.json must hold a JSON object written by Model.save.",
                "Load an unmodified model directory written by Model.save.",
                type(header).__name__,
            )
        )
    check_format(header, kind=kind, version=version, path=source, field="format")
    n_features = header.get("n_features")
    n_trees = header.get("n_trees")
    if not is_int(n_features) or int(n_features) < 0 or not is_int(n_trees) or int(n_trees) < 0:
        raise DataError(
            message(
                "The saved survival boosting header has invalid counts.",
                "n_features must be >= 0 and n_trees must be >= 0.",
                "Load an unmodified model directory written by Model.save.",
                {"n_features": n_features, "n_trees": n_trees},
            )
        )
    n_feat = int(n_features)
    n_tr = int(n_trees)
    try:
        covariates = read_parquet(source / "covariates.parquet")
        if "covariate_id" not in covariates.column_names or covariates.num_rows != n_feat:
            raise ValueError(
                f"covariates.parquet has {covariates.num_rows} rows; expected {n_feat}"
            )
        id_col = covariates.column("covariate_id")
        if id_col.null_count:
            raise ValueError("covariate_id column contains missing values")
        if not pa.types.is_integer(id_col.type):
            raise TypeError("covariate_id column must contain integers")
        ids = np.asarray(id_col.to_numpy(zero_copy_only=False), dtype=np.int64)
        if np.unique(ids).size != ids.size:
            raise ValueError("covariate_id column contains duplicate ids")
    except (OSError, KeyError, TypeError, ValueError, DataError, pa.ArrowInvalid) as error:
        raise DataError(
            message(
                "The saved survival boosting covariates do not match estimator.json.",
                f"Reading covariates.parquet failed: {error}.",
                "Copy the whole saved model directory together.",
                str(source),
            )
        ) from error
    return source, header, n_feat, n_tr, ids


def _validate_survival_header_fields(
    header: Mapping[str, Any],
    *,
    allowed_methods: tuple[str, ...],
) -> tuple[str, int, float, NDArray[np.int64] | None, NDArray[np.float64] | None, bool]:
    method = header.get("method")
    if method not in allowed_methods:
        raise DataError(
            message(
                f"The saved survival boosting model has unknown method {method!r}.",
                f"Supported methods are {allowed_methods}.",
                "Load an unmodified model directory written by Model.save.",
                method,
            )
        )
    max_day = header.get("max_day")
    if not is_int(max_day) or not isinstance(max_day, int) or int(max_day) < 1:
        raise DataError(
            message(
                "The saved survival boosting header has an invalid max_day.",
                "max_day must be a positive integer.",
                "Load an unmodified model directory written by Model.save.",
                max_day,
            )
        )
    base_offset = header.get("base_offset", 0.0)
    if (
        not isinstance(base_offset, (int, float))
        or isinstance(base_offset, bool)
        or not math.isfinite(float(base_offset))
    ):
        raise DataError(
            message(
                "The saved survival boosting header has an invalid base_offset.",
                "base_offset must be a finite number.",
                "Load an unmodified model directory written by Model.save.",
                base_offset,
            )
        )
    raw_edges = header.get("edges")
    edges: NDArray[np.int64] | None = None
    if raw_edges is not None:
        if (
            not isinstance(raw_edges, list)
            or len(raw_edges) < 2
            or not all(is_int(v) for v in raw_edges)
        ):
            raise DataError(
                message(
                    "The saved survival boosting header has invalid interval edges.",
                    "edges must be a strictly increasing list of at least two integers.",
                    "Load an unmodified model directory written by Model.save.",
                    raw_edges,
                )
            )
        edges = np.asarray([int(v) for v in raw_edges], dtype=np.int64)
        if int(edges[0]) != 0 or not bool(np.all(np.diff(edges) > 0)):
            raise DataError(
                message(
                    "The saved survival boosting interval edges are not valid.",
                    "edges must start at 0 and strictly increase.",
                    "Load an unmodified model directory written by Model.save.",
                    raw_edges,
                )
            )
    raw_ch = header.get("constant_hazards")
    constant_hazards: NDArray[np.float64] | None = None
    if raw_ch is not None:
        if not isinstance(raw_ch, list) or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            for v in raw_ch
        ):
            raise DataError(
                message(
                    "The saved survival boosting constant_hazards are invalid.",
                    "constant_hazards must be a list of finite numbers.",
                    "Load an unmodified model directory written by Model.save.",
                    raw_ch,
                )
            )
        constant_hazards = np.asarray([float(v) for v in raw_ch], dtype=np.float64)
    has_booster = bool(header.get("has_booster", False))
    return str(method), int(max_day), float(base_offset), edges, constant_hazards, has_booster


def load_survival_xgboost(directory: str | os.PathLike[str]) -> SurvivalXGBoostFitted:
    """Rebuild a `SurvivalXGBoostFitted` saved by `SurvivalXGBoostFitted.save`."""
    source, header, n_feat, n_tr, ids = _load_survival_header(
        directory, kind="survival_xgboost", version=_XGB_FORMAT_VERSION
    )
    method_str, max_day, base_offset, edges, constant_hazards, has_booster = (
        _validate_survival_header_fields(
            header, allowed_methods=("discrete", "poisson", "cox", "dct")
        )
    )
    method = cast("Literal['discrete', 'poisson', 'cox', 'dct']", method_str)
    if method != "cox" and edges is None:
        raise DataError(
            message(
                "The saved SurvivalXGBoost header is missing interval edges.",
                "Discrete, Poisson, and DCT survival boosting require interval cutpoints.",
                "Load an unmodified model directory written by Model.save.",
                str(source),
            )
        )
    raw_slope = header.get("cox_slope", 1.0)
    if (
        not isinstance(raw_slope, (int, float))
        or isinstance(raw_slope, bool)
        or not math.isfinite(float(raw_slope))
        or float(raw_slope) <= 0.0
    ):
        raise DataError(
            message(
                "The saved SurvivalXGBoost header has an invalid cox_slope.",
                "cox_slope must be a positive finite number.",
                "Load an unmodified model directory written by Model.save.",
                raw_slope,
            )
        )
    cox_slope = float(raw_slope)
    dct_basis: NDArray[np.float64] | None = None
    base_log_hazards: NDArray[np.float64] | None = None
    if method == "dct" and has_booster:
        assert edges is not None
        k_bins = edges.size - 1
        raw_u = header.get("dct_basis")
        raw_b0 = header.get("base_log_hazards")

        def _is_finite_real(value: object) -> bool:
            return (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            )

        row_len = (
            len(raw_u[0]) if isinstance(raw_u, list) and raw_u and isinstance(raw_u[0], list) else 0
        )
        if (
            not isinstance(raw_u, list)
            or len(raw_u) != k_bins
            or row_len < 1
            or not all(
                isinstance(row, list)
                and len(row) == row_len
                and all(_is_finite_real(v) for v in row)
                for row in raw_u
            )
            or not isinstance(raw_b0, list)
            or len(raw_b0) != k_bins
            or not all(_is_finite_real(v) for v in raw_b0)
        ):
            raise DataError(
                message(
                    "The saved DCT SurvivalXGBoost header has invalid basis metadata.",
                    "dct_basis and base_log_hazards must be finite numeric arrays matching "
                    "the number of intervals.",
                    "Load an unmodified model directory written by Model.save.",
                    str(source),
                )
            )
        try:
            dct_basis = np.asarray(raw_u, dtype=np.float64)
            base_log_hazards = np.asarray(raw_b0, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise DataError(
                message(
                    "The saved DCT SurvivalXGBoost header has invalid basis metadata.",
                    f"Could not convert dct_basis or base_log_hazards to float arrays: {error}.",
                    "Load an unmodified model directory written by Model.save.",
                    str(source),
                )
            ) from error
        if (
            dct_basis.ndim != 2
            or dct_basis.shape != (k_bins, row_len)
            or base_log_hazards.shape != (k_bins,)
            or not bool(np.all(np.isfinite(dct_basis)))
            or not bool(np.all(np.isfinite(base_log_hazards)))
        ):
            raise DataError(
                message(
                    "The saved DCT SurvivalXGBoost basis contains non-finite values.",
                    "dct_basis and base_log_hazards must be finite.",
                    "Load an unmodified model directory written by Model.save.",
                    str(source),
                )
            )
    baseline = _load_baseline_hazard(source) if method == "cox" else None
    if not has_booster:
        if method != "cox" and (
            edges is None or constant_hazards is None or constant_hazards.size != edges.size - 1
        ):
            raise DataError(
                message(
                    "The saved constant SurvivalXGBoost header is missing valid constant_hazards.",
                    "A boosterless survival boosting model needs one hazard per interval.",
                    "Load an unmodified model directory written by Model.save.",
                    str(source),
                )
            )
        return SurvivalXGBoostFitted(
            None,
            method=method,
            covariate_ids=ids,
            n_trees=n_tr,
            max_day=max_day,
            edges=edges,
            base_offset=base_offset,
            baseline=baseline,
            constant_hazards=constant_hazards,
            cox_slope=cox_slope,
        )
    model_file = source / "model.json"
    if not model_file.is_file():
        raise DataError(
            message(
                "The saved SurvivalXGBoost directory has no model.json.",
                "The fitted XGBoost trees are stored in model.json.",
                "Copy the whole saved model directory together.",
                str(model_file),
            )
        )
    xgb = _xgboost()
    xgb_error = getattr(getattr(xgb, "core", None), "XGBoostError", RuntimeError)
    try:
        booster = xgb.Booster()
        booster.load_model(str(model_file))
    except (OSError, ValueError, TypeError, RuntimeError, xgb_error) as error:
        raise DataError(
            message(
                "The saved SurvivalXGBoost model.json could not be loaded.",
                f"XGBoost raised {type(error).__name__}: {error}",
                "Save the model again with Model.save.",
                str(model_file),
            )
        ) from error
    expected_cols = n_feat if method in ("cox", "dct") else n_feat + 2
    if int(booster.num_features()) != expected_cols:
        raise DataError(
            message(
                "The saved SurvivalXGBoost model feature count disagrees with covariates.parquet.",
                f"model.json expects {booster.num_features()} features; expected {expected_cols}.",
                "Copy the whole saved model directory together.",
                (int(booster.num_features()), expected_cols),
            )
        )
    boosted_rounds = int(booster.num_boosted_rounds())
    if boosted_rounds < n_tr:
        raise DataError(
            message(
                "The saved SurvivalXGBoost model has fewer trees than estimator.json declares.",
                f"model.json holds {boosted_rounds} trees and estimator.json asks for {n_tr}.",
                "Load an unmodified model directory written by Model.save.",
                {"model_trees": boosted_rounds, "declared_trees": n_tr},
            )
        )
    return SurvivalXGBoostFitted(
        booster,
        method=method,
        covariate_ids=ids,
        n_trees=n_tr,
        max_day=max_day,
        edges=edges,
        base_offset=base_offset,
        baseline=baseline,
        cox_slope=cox_slope,
        dct_basis=dct_basis,
        base_log_hazards=base_log_hazards,
    )


def _build_pp_lightgbm_dataset_pair(
    lgb: Any,
    train_features: Features,
    train_plan: _PersonPeriodPlan,
    val_features: Features | None,
    val_plan: _PersonPeriodPlan | None,
    edges: NDArray[np.int64],
    *,
    dataset_params: Mapping[str, Any],
) -> tuple[Any, Any | None, NDArray[np.int64] | None]:
    """Build O(nnz) LightGBM person-period train/val datasets with zero NaN materialization.

    Splits ``missing_means_zero=True`` (+ 2 time columns) and ``missing_means_zero=False``
    (labs with ``zero_as_missing=True`` and near-zero shift ``1e-30``), merges via
    ``LGBM_DatasetAddFeaturesFrom``, and builds ``dval`` in a single call referencing the
    merged training dataset. Automatically streams rows when expanded rows exceed
    ``_PP_STREAM_ROWS`` while still materializing zero ``NaN`` cells.
    """
    from scipy.sparse import hstack

    unknown = _absence_is_unknown(train_features)
    cnt_cols = np.flatnonzero(~unknown)
    lab_cols = np.flatnonzero(unknown)
    n_cnt = int(cnt_cols.size)
    n_lab = int(lab_cols.size)
    mids, log_ws = _interval_time_features(edges)
    n_pp_train = train_plan.patient_idx.size
    n_pp_val = val_plan.patient_idx.size if val_plan is not None else 0
    max_pp = max(n_pp_train, n_pp_val)
    train_raw = train_features.to_csr()
    val_raw = val_features.to_csr() if val_features is not None else None
    out_dtype: Literal["float32", "float64"] = (
        "float32" if train_raw.data.dtype == np.float32 else "float64"
    )
    cnt_params = {**dataset_params, "zero_as_missing": False}
    lab_params = {**dataset_params, "zero_as_missing": True}

    # Pre-split the base N-row patient matrix ONCE in O(nnz) instead of per expanded row.
    train_cnt_base, train_lab_base = _split_csr_cnt_lab(train_raw, unknown, dtype=out_dtype)
    val_cnt_base, val_lab_base = (
        _split_csr_cnt_lab(val_raw, unknown, dtype=out_dtype)
        if val_raw is not None
        else (None, None)
    )

    def _cnt_time_slice(
        cnt_base: csr_array | None,
        p_idx: NDArray[np.int64],
        b_idx: NDArray[np.int32],
    ) -> csr_array:
        n_sub = int(p_idx.size)
        if cnt_base is None:
            empty = canonical_csr(
                np.zeros(n_sub + 1, dtype=np.int64),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float32 if out_dtype == "float32" else np.float64),
                (n_sub, 0),
            )
            return _append_two_time_cols(empty, mids[b_idx], log_ws[b_idx], dtype=out_dtype)
        return _append_two_time_cols(cnt_base[p_idx], mids[b_idx], log_ws[b_idx], dtype=out_dtype)

    def _combined_slice(
        cnt_base: csr_array | None,
        lab_base: csr_array | None,
        p_idx: NDArray[np.int64],
        b_idx: NDArray[np.int32],
    ) -> csr_array:
        ct = _cnt_time_slice(cnt_base, p_idx, b_idx)
        if lab_base is None:
            return ct
        merged: csr_array = hstack([ct, lab_base[p_idx]], format="csr")
        return merged

    feature_perm = (
        np.concatenate([cnt_cols, lab_cols]).astype(np.int64, copy=False) if n_lab > 0 else None
    )
    lib = lgb.basic._LIB
    lgb_error = getattr(lgb.basic, "LightGBMError", RuntimeError)

    if max_pp <= _PP_STREAM_ROWS:
        if n_lab == 0:
            dtrain = _lgb_dataset_from_csr(
                lgb,
                _cnt_time_slice(train_cnt_base, train_plan.patient_idx, train_plan.bin_idx),
                label=train_plan.label,
                weight=train_plan.weight,
                init_score=train_plan.offset,
                dataset_params=cnt_params,
            )
        else:
            assert train_lab_base is not None
            dtrain = _lgb_dataset_from_csr(
                lgb,
                _cnt_time_slice(train_cnt_base, train_plan.patient_idx, train_plan.bin_idx),
                label=None,
                weight=None,
                init_score=None,
                dataset_params=cnt_params,
            )
            lab_handle = _lgb_create_handle_from_csr(
                lib,
                lgb_error,
                train_lab_base[train_plan.patient_idx],
                dataset_params=lab_params,
            )
            try:
                _lgb_check_call(
                    lib,
                    lgb_error,
                    int(lib.LGBM_DatasetAddFeaturesFrom(dtrain._handle, lab_handle)),
                )
            finally:
                lib.LGBM_DatasetFree(lab_handle)
            dtrain.set_label(train_plan.label)
            if train_plan.weight is not None:
                dtrain.set_weight(train_plan.weight)
            dtrain.set_init_score(train_plan.offset)
            dtrain.set_feature_name("auto")

        dval = None
        if val_features is not None and val_plan is not None and val_plan.patient_idx.size > 0:
            val_mat = _combined_slice(
                val_cnt_base, val_lab_base, val_plan.patient_idx, val_plan.bin_idx
            )
            dval = _lgb_dataset_from_csr(
                lgb,
                val_mat,
                label=val_plan.label,
                weight=val_plan.weight,
                init_score=val_plan.offset,
                reference=dtrain,
                dataset_params=cnt_params,
            )
        return dtrain, dval, feature_perm

    # Streamed O(nnz) construction for > _PP_STREAM_ROWS expanded rows (zero NaNs).
    chunk_rows = 32_768
    dtrain = _build_streamed_lgb_dataset(
        lgb,
        n_rows=n_pp_train,
        n_cols=n_cnt + 2,
        chunk_fn=lambda a, b: _cnt_time_slice(
            train_cnt_base, train_plan.patient_idx[a:b], train_plan.bin_idx[a:b]
        ),
        sample_fn=lambda idx: _cnt_time_slice(
            train_cnt_base, train_plan.patient_idx[idx], train_plan.bin_idx[idx]
        ),
        label=train_plan.label,
        weight=train_plan.weight,
        init_score=train_plan.offset,
        dataset_params=cnt_params,
        chunk_rows=chunk_rows,
        n_dense_sample_cols=2,
    )
    if n_lab > 0:
        assert train_lab_base is not None
        dtrain_lab = _build_streamed_lgb_dataset(
            lgb,
            n_rows=n_pp_train,
            n_cols=n_lab,
            chunk_fn=lambda a, b: train_lab_base[train_plan.patient_idx[a:b]],
            sample_fn=lambda idx: train_lab_base[train_plan.patient_idx[idx]],
            label=train_plan.label,
            weight=None,
            init_score=None,
            dataset_params=lab_params,
            chunk_rows=chunk_rows,
            n_dense_sample_cols=0,
        )
        _lgb_check_call(
            lib,
            lgb_error,
            int(lib.LGBM_DatasetAddFeaturesFrom(dtrain._handle, dtrain_lab._handle)),
        )
        del dtrain_lab
        dtrain.set_feature_name("auto")
    dval = None
    if val_features is not None and val_plan is not None and val_plan.patient_idx.size > 0:
        dval = _build_streamed_lgb_dataset(
            lgb,
            n_rows=val_plan.patient_idx.size,
            n_cols=n_cnt + 2 + n_lab,
            chunk_fn=lambda a, b: _combined_slice(
                val_cnt_base, val_lab_base, val_plan.patient_idx[a:b], val_plan.bin_idx[a:b]
            ),
            sample_fn=lambda idx: _combined_slice(
                val_cnt_base, val_lab_base, val_plan.patient_idx[idx], val_plan.bin_idx[idx]
            ),
            label=val_plan.label,
            weight=val_plan.weight,
            init_score=val_plan.offset,
            dataset_params=cnt_params,
            reference=dtrain,
            chunk_rows=chunk_rows,
            n_dense_sample_cols=2,
        )
        # LGBM_DatasetCreateByReference allocates a zero-filled C++ weight buffer when the
        # reference dataset carries weights, and lgb.Dataset.set_weight(ones) is a no-op
        # (LightGBM drops all-ones arrays without clearing the C++ buffer). Explicitly clear
        # the C++ weight field when validation is unweighted or all-ones.
        if train_plan.weight is not None and (
            val_plan.weight is None or bool(np.all(val_plan.weight == 1.0))
        ):
            dval.set_field("weight", None)
            dval.weight = None
    return dtrain, dval, feature_perm


class SurvivalLightGBMFitted(FittedEstimator):
    """Fitted state of a `SurvivalLightGBM` model."""

    __slots__ = (
        "_base_offset",
        "_baseline",
        "_best_rounds",
        "_booster",
        "_constant_hazards",
        "_covariate_ids",
        "_cox_slope",
        "_edges",
        "_feature_perm",
        "_max_day",
        "_method",
        "_n_sparse_cols",
        "_n_trees",
        "_zero_as_missing_labs",
    )

    def __init__(
        self,
        booster: Any | None,
        *,
        method: Literal["discrete", "poisson", "cox"],
        covariate_ids: Sequence[int] | NDArray[np.int64],
        n_trees: int,
        max_day: int,
        edges: NDArray[np.int64] | None = None,
        base_offset: float = 0.0,
        baseline: BaselineHazard | None = None,
        best_rounds: int | None = None,
        constant_hazards: NDArray[np.float64] | None = None,
        feature_perm: NDArray[np.int64] | None = None,
        n_sparse_cols: int | None = None,
        cox_slope: float = 1.0,
        zero_as_missing_labs: bool = False,
    ) -> None:
        self._booster = booster
        self._method: Literal["discrete", "poisson", "cox"] = method
        ids = np.asarray(covariate_ids, dtype=np.int64).copy()
        ids.flags.writeable = False
        self._covariate_ids = ids
        self._n_trees = int(n_trees)
        self._max_day = int(max_day)
        if edges is not None:
            e = np.asarray(edges, dtype=np.int64).copy()
            e.flags.writeable = False
            self._edges: NDArray[np.int64] | None = e
        else:
            self._edges = None
        self._base_offset = float(base_offset)
        self._baseline = baseline
        self._best_rounds = best_rounds
        self._cox_slope = float(cox_slope)
        self._zero_as_missing_labs = bool(zero_as_missing_labs)
        if constant_hazards is not None:
            ch = np.asarray(constant_hazards, dtype=np.float64).copy()
            ch.flags.writeable = False
            self._constant_hazards: NDArray[np.float64] | None = ch
        else:
            self._constant_hazards = None
        if feature_perm is not None:
            perm = np.asarray(feature_perm, dtype=np.int64).copy()
            perm.flags.writeable = False
            self._feature_perm: NDArray[np.int64] | None = perm
            self._n_sparse_cols = int(n_sparse_cols) if n_sparse_cols is not None else perm.size
        else:
            self._feature_perm = None
            self._n_sparse_cols = None

    @property
    def best_rounds(self) -> int | None:
        return self._best_rounds

    @property
    def n_trees(self) -> int:
        return self._n_trees

    @property
    def max_day(self) -> int:
        """Largest follow-up day supported by this fitted survival model."""
        return self._max_day

    @property
    def baseline(self) -> BaselineHazard | None:
        return self._baseline

    @property
    def baseline_hazard(self) -> pa.Table | None:
        return None if self._baseline is None else self._baseline.to_arrow()

    def predict_margin(self, features: Features) -> NDArray[np.float64]:
        """Return raw linear predictor margin for Cox survival models."""
        if self._method != "cox":
            raise DataError(
                message(
                    f"predict_margin is only supported for method='cox', not {self._method!r}.",
                    "Discrete and Poisson survival models output per-interval hazards.",
                    "Use predict_risk(..., horizons=...) instead.",
                    self._method,
                )
            )
        _validate_tree_predict(features, self._covariate_ids, estimator_name="SurvivalLightGBM")
        if features.n_rows == 0:
            return np.empty(0, dtype=np.float64)
        if self._booster is None or self._n_trees == 0:
            return np.zeros(features.n_rows, dtype=np.float64)
        eta = _lightgbm_predict_rows(
            self._booster,
            features,
            n_trees=self._n_trees,
            feature_perm=self._feature_perm,
            raw_score=True,
            zero_as_missing_labs=self._zero_as_missing_labs,
        )
        return np.asarray(eta, dtype=np.float64) * self._cox_slope

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        """Return cumulative survival risk ``(n_rows, len(horizons))`` in ``[0, 1]``."""
        _validate_tree_predict(features, self._covariate_ids, estimator_name="SurvivalLightGBM")
        hs = _check_survival_horizons(horizons, self._max_day, estimator_name="SurvivalLightGBM")
        n_rows = features.n_rows
        if n_rows == 0:
            return np.empty((0, len(hs)), dtype=np.float64)

        if self._method == "cox":
            assert self._baseline is not None
            if self._booster is None or self._n_trees == 0:
                base_at = self._baseline.at(hs)
                risk = -np.expm1(-base_at)
                return np.broadcast_to(risk[None, :], (n_rows, len(hs))).copy()
            eta = (
                _lightgbm_predict_rows(
                    self._booster,
                    features,
                    n_trees=self._n_trees,
                    feature_perm=self._feature_perm,
                    raw_score=True,
                    zero_as_missing_labs=self._zero_as_missing_labs,
                )
                * self._cox_slope
            )
            risks = self._baseline.risk(eta, hs)
            return _check_survival_risk_matrix(
                risks, n_rows, len(hs), estimator_name="SurvivalLightGBM"
            )

        assert self._edges is not None
        if self._booster is None:
            assert self._constant_hazards is not None
            return _constant_risk_matrix(
                n_rows, hs, self._edges, self._constant_hazards, method=self._method
            )

        hs_arr = np.asarray(hs, dtype=np.int64)
        edges = self._edges
        mids, log_ws = _interval_time_features(edges)
        k_needed = max(1, min(int(np.searchsorted(edges, max(hs), side="left")), edges.size - 1))

        unknown = _absence_is_unknown(features)
        mat = features.to_csr()
        cum_neg_log_s = np.zeros((n_rows, len(hs)), dtype=np.float64)

        if self._zero_as_missing_labs:
            from scipy.sparse import hstack

            chunk_dtype: Literal["float32", "float64"] = (
                "float32" if mat.data.dtype == np.float32 else "float64"
            )
            for start in range(0, n_rows, _PP_CHUNK_ROWS):
                end = min(start + _PP_CHUNK_ROWS, n_rows)
                n_sub = end - start
                sub_cnt, sub_lab = _split_csr_cnt_lab(mat[start:end], unknown, dtype=chunk_dtype)
                if sub_cnt is None:
                    sub_cnt = canonical_csr(
                        np.zeros(n_sub + 1, dtype=np.int64),
                        np.empty(0, dtype=np.int32),
                        np.empty(0, dtype=np.float32 if chunk_dtype == "float32" else np.float64),
                        (n_sub, 0),
                    )
                sub_cum = np.zeros((n_sub, len(hs)), dtype=np.float64)
                for k in range(k_needed):
                    ct = _append_two_time_cols(
                        sub_cnt,
                        np.full(n_sub, mids[k], dtype=np.float64),
                        np.full(n_sub, log_ws[k], dtype=np.float64),
                        dtype=chunk_dtype,
                    )
                    aug: csr_array = ct if sub_lab is None else hstack([ct, sub_lab], format="csr")
                    raw_margin = _lgb_predict_csr(
                        self._booster,
                        aug,
                        num_iteration=self._n_trees,
                        raw_score=True,
                    )
                    shifted = raw_margin + self._base_offset
                    if self._method == "discrete":
                        pred_k = 1.0 / (1.0 + np.exp(-np.clip(shifted, -500.0, 500.0)))
                    else:
                        pred_k = np.exp(np.clip(shifted, -500.0, 50.0))
                    _accumulate_bin_risk(
                        sub_cum,
                        pred_k,
                        method=self._method,
                        left=int(edges[k]),
                        right=int(edges[k + 1]),
                        hs_arr=hs_arr,
                    )
                cum_neg_log_s[start:end] = sub_cum
            risks = -np.expm1(-cum_neg_log_s)
            return _check_survival_risk_matrix(
                risks, n_rows, len(hs), estimator_name="SurvivalLightGBM"
            )

        lab_cols = np.flatnonzero(unknown)
        chunk_rows = (
            max(1, min(_PP_CHUNK_ROWS, _MAX_DENSE_ZERO_ELEMENTS // max(1, int(lab_cols.size))))
            if lab_cols.size > 0
            else _PP_CHUNK_ROWS
        )

        # Build column reorder index for legacy hybrid layout: [sparse..., time0, time1, labs...]
        hybrid_reorder: NDArray[np.int64] | None = None
        if self._feature_perm is not None:
            assert self._n_sparse_cols is not None
            n_feat = self._covariate_ids.size
            sp_part = self._feature_perm[: self._n_sparse_cols]
            lab_part = self._feature_perm[self._n_sparse_cols :]
            hybrid_reorder = np.concatenate(
                [sp_part, np.array([n_feat, n_feat + 1], dtype=np.int64), lab_part]
            )

        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            n_sub = end - start
            prepared_sub = _prepare_csr_slice(
                mat[start:end],
                fill_mask=unknown,
                drop_zero=~unknown,
                fill_value=math.nan,
                estimator_label="SurvivalLightGBM",
                dtype="float64",
            )
            sub_cum = np.zeros((n_sub, len(hs)), dtype=np.float64)
            for k in range(k_needed):
                aug = _append_two_time_cols(
                    prepared_sub,
                    np.full(n_sub, mids[k], dtype=np.float64),
                    np.full(n_sub, log_ws[k], dtype=np.float64),
                    dtype="float64",
                )
                if hybrid_reorder is not None:
                    aug = aug[:, hybrid_reorder]
                raw_margin = _lgb_predict_csr(
                    self._booster,
                    aug,
                    num_iteration=self._n_trees,
                    raw_score=True,
                )
                shifted = raw_margin + self._base_offset
                if self._method == "discrete":
                    pred_k = 1.0 / (1.0 + np.exp(-np.clip(shifted, -500.0, 500.0)))
                else:
                    pred_k = np.exp(np.clip(shifted, -500.0, 50.0))
                _accumulate_bin_risk(
                    sub_cum,
                    pred_k,
                    method=self._method,
                    left=int(edges[k]),
                    right=int(edges[k + 1]),
                    hs_arr=hs_arr,
                )
            cum_neg_log_s[start:end] = sub_cum

        risks = -np.expm1(-cum_neg_log_s)
        return _check_survival_risk_matrix(
            risks, n_rows, len(hs), estimator_name="SurvivalLightGBM"
        )

    def importance(self) -> Mapping[int, float]:
        if self._booster is None or self._n_trees == 0:
            return {}
        gains = self._booster.feature_importance(importance_type="gain", iteration=self._n_trees)
        n_feat = self._covariate_ids.size
        out: dict[int, float] = {}
        if self._method == "cox":
            ordered_ids = (
                self._covariate_ids[self._feature_perm]
                if self._feature_perm is not None
                else self._covariate_ids
            )
            for cid, raw in zip(ordered_ids.tolist(), gains.tolist(), strict=True):
                value = float(raw)
                if value != 0.0 and math.isfinite(value):
                    out[int(cid)] = value
            return out
        if self._feature_perm is None:
            for idx in range(n_feat):
                value = float(gains[idx])
                if value != 0.0 and math.isfinite(value):
                    out[int(self._covariate_ids[idx])] = value
        else:
            assert self._n_sparse_cols is not None
            sp_n = self._n_sparse_cols
            for i in range(sp_n):
                value = float(gains[i])
                if value != 0.0 and math.isfinite(value):
                    out[int(self._covariate_ids[self._feature_perm[i]])] = value
            for j in range(sp_n, n_feat):
                value = float(gains[j + 2])
                if value != 0.0 and math.isfinite(value):
                    out[int(self._covariate_ids[self._feature_perm[j]])] = value
        return out

    def save(self, directory: str | os.PathLike[str]) -> None:
        target = Path(directory)
        _save_tree_covariates(target, self._covariate_ids)
        version: str | None = None
        if self._booster is not None and self._n_trees > 0:
            lgb = _lightgbm()
            version = str(lgb.__version__)
            self._booster.save_model(str(target / "model.txt"), num_iteration=self._n_trees)
        if self._baseline is not None:
            _save_baseline_hazard(target, self._baseline)
        payload: dict[str, Any] = {
            "format": _LGB_FORMAT,
            "method": self._method,
            "n_features": int(self._covariate_ids.size),
            "n_trees": self._n_trees,
            "max_day": self._max_day,
            "base_offset": self._base_offset,
            "edges": None if self._edges is None else [int(e) for e in self._edges.tolist()],
            "constant_hazards": (
                None
                if self._constant_hazards is None
                else [float(h) for h in self._constant_hazards.tolist()]
            ),
            "has_booster": self._booster is not None and self._n_trees > 0,
            "lightgbm_version": version,
        }
        if self._feature_perm is not None:
            payload["feature_permutation"] = [int(i) for i in self._feature_perm.tolist()]
            if self._n_sparse_cols is not None:
                payload["n_sparse_cols"] = self._n_sparse_cols
        if self._method == "cox" and self._cox_slope != 1.0:
            payload["cox_slope"] = float(self._cox_slope)
        if self._zero_as_missing_labs:
            payload["zero_as_missing_labs"] = True
        (target / "estimator.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def fit_survival_lightgbm(
    spec: SurvivalLightGBM,
    training: TrainingData,
    *,
    train_init_score: NDArray[np.float64] | None = None,
    val_init_score: NDArray[np.float64] | None = None,
    allow_zero_trees: bool = False,
) -> SurvivalLightGBMFitted:
    """Fit a survival LightGBM model (``discrete``, ``poisson``, or ``cox``)."""
    covariate_ids = _validate_tree_training(
        spec,
        training,
        estimator_name="SurvivalLightGBM",
        param_names=(
            "n_trees",
            "num_leaves",
            "max_depth",
            "learning_rate",
            "min_child_samples",
            "min_child_weight",
            "reg_lambda",
            "subsample",
            "colsample_bytree",
        ),
    )
    assert not isinstance(spec.n_trees, Search)
    assert not isinstance(spec.num_leaves, Search)
    assert not isinstance(spec.max_depth, Search)
    assert not isinstance(spec.learning_rate, Search)
    assert not isinstance(spec.min_child_samples, Search)
    assert not isinstance(spec.min_child_weight, Search)
    assert not isinstance(spec.reg_lambda, Search)
    assert not isinstance(spec.subsample, Search)
    assert not isinstance(spec.colsample_bytree, Search)

    days = np.asarray(training.days_at_risk, dtype=np.int64)
    outcome = np.asarray(training.outcome, dtype=np.bool_)
    if days.size == 0 or int(np.min(days)) < 1:
        raise DataError(
            message(
                "SurvivalLightGBM requires positive days_at_risk for every training row.",
                "Every entry must have at least 1 day at risk.",
                "Ensure days_at_risk >= 1.",
                int(np.min(days)) if days.size else 0,
            )
        )
    has_val = training.validation is not None and training.validation.features.n_rows > 0
    val = training.validation if has_val else None
    max_day = int(np.max(days))
    if val is not None and val.days_at_risk.size > 0:
        val_min_day = int(np.min(val.days_at_risk))
        if val_min_day < 1:
            raise DataError(
                message(
                    "SurvivalLightGBM requires positive days_at_risk for every validation row.",
                    "Every entry must have at least 1 day at risk.",
                    "Ensure validation days_at_risk >= 1.",
                    val_min_day,
                )
            )
        max_day = max(max_day, int(np.max(val.days_at_risk)))
    n_features = covariate_ids.size
    nthread = int(training.threads)
    _warn_if_omp_throttled(nthread, check_omp_num_threads=False, backend="LightGBM")
    seed32 = int(training.seed % (2**31 - 1))
    max_bin = int(spec.max_bin)
    pre_filter, pre_filter_mcs = _resolve_lgb_pre_filter(int(spec.min_child_samples))

    val_feats = val.features if val is not None else None
    val_days = val.days_at_risk if val is not None else None
    val_out = val.outcome if val is not None else None
    use_cache = train_init_score is None and val_init_score is None
    lgb_cache: dict[Any, Any] | None = (
        getattr(_LIGHTGBM_CACHE, "entries", None) if use_cache else None
    )
    lgb_max_entries = int(getattr(_LIGHTGBM_CACHE, "max_entries", 8))

    if spec.method == "cox":
        if n_features == 0 or not bool(np.any(outcome)):
            baseline = breslow(days, outcome, np.zeros(days.size, dtype=np.float64))
            if max_day > baseline.last_day:
                baseline = BaselineHazard(
                    np.append(baseline._days, max_day),
                    np.append(baseline._cumulative, baseline._cumulative[-1]),
                )
            return SurvivalLightGBMFitted(
                None,
                method="cox",
                covariate_ids=covariate_ids,
                n_trees=0 if allow_zero_trees else 1,
                max_day=max_day,
                baseline=baseline,
                best_rounds=(0 if allow_zero_trees else 1) if has_val else None,
            )
        lgb = _lightgbm()
        use_sparse = (training.features.n_rows * n_features) > _SPARSE_CELL_THRESHOLD
        dataset_params: dict[str, Any] = {
            "zero_as_missing": False,
            "feature_pre_filter": pre_filter,
            "max_bin": max_bin,
            "is_enable_sparse": use_sparse,
            "force_row_wise": True,
            "deterministic": True,
            "data_random_seed": seed32,
            "num_threads": nthread,
            "verbose": -1,
        }
        if pre_filter and pre_filter_mcs is not None:
            dataset_params["min_data_in_leaf"] = pre_filter_mcs
        cox_lgb_key = (
            "surv_lgb_cox",
            id(training.features),
            id(val_feats) if val_feats is not None else None,
            nthread,
            seed32,
            max_bin,
            pre_filter,
            pre_filter_mcs,
        )
        cox_cached = None if lgb_cache is None else lgb_cache.get(cox_lgb_key)
        if (
            cox_cached is not None
            and cox_cached[3] is training.features
            and cox_cached[4] is val_feats
            and cox_cached[5] is training.days_at_risk
            and cox_cached[6] is training.outcome
            and cox_cached[7] is val_days
            and cox_cached[8] is val_out
        ):
            dtrain, dval, feature_perm = cox_cached[0], cox_cached[1], cox_cached[2]
        else:
            if lgb_cache is not None:
                lgb_cache.pop(cox_lgb_key, None)
                while len(lgb_cache) >= lgb_max_entries:
                    lgb_cache.pop(next(iter(lgb_cache)))
            dtrain, dval, feature_perm = _build_lightgbm_datasets(
                lgb,
                training.features,
                outcome.astype(np.float32),
                val_feats,
                val.outcome.astype(np.float32) if val is not None else None,
                dataset_params=dataset_params,
                train_init_score=train_init_score,
                val_init_score=val_init_score,
            )
            if lgb_cache is not None:
                lgb_cache[cox_lgb_key] = (
                    dtrain,
                    dval,
                    feature_perm,
                    training.features,
                    val_feats,
                    training.days_at_risk,
                    training.outcome,
                    val_days,
                    val_out,
                )

        train_max_day = int(np.max(days))
        train_order = (
            None if train_max_day <= _COX_BUCKET_MAX_DAY else np.argsort(days, kind="mergesort")
        )

        def _lgb_cox_obj(
            preds: NDArray[Any], _dataset: Any
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            return _cox_breslow_grad_hess(
                np.asarray(preds, dtype=np.float64).ravel(),
                days,
                outcome,
                max_day=train_max_day,
                sorted_order=train_order,
            )

        zero_as_missing_labs = bool(np.any(_absence_is_unknown(training.features)))
        train_zero_as_missing = bool(dtrain.params.get("zero_as_missing", False))
        subsample = float(spec.subsample)
        train_ds_params = {k: v for k, v in dataset_params.items() if k != "min_data_in_leaf"}
        train_ds_params["zero_as_missing"] = train_zero_as_missing
        params: dict[str, Any] = {
            **train_ds_params,
            "objective": _lgb_cox_obj,
            "metric": "None",
            "boosting_type": "gbdt",
            "max_delta_step": 1.0,
            "num_leaves": int(spec.num_leaves),
            "max_depth": -1 if spec.max_depth is None else int(spec.max_depth),
            "learning_rate": float(spec.learning_rate),
            "min_child_samples": int(spec.min_child_samples),
            "min_sum_hessian_in_leaf": float(spec.min_child_weight),
            "lambda_l2": float(spec.reg_lambda),
            "bagging_fraction": subsample,
            "bagging_freq": 1 if subsample < 1.0 else 0,
            "feature_fraction": float(spec.colsample_bytree),
            "seed": seed32,
            "feature_fraction_seed": seed32,
            "bagging_seed": seed32,
        }
        num_rounds = int(spec.n_trees)
        best_rounds: int | None = None
        if dval is not None and val is not None and bool(np.any(val.outcome)):
            v_days = np.asarray(val.days_at_risk, dtype=np.int64)
            v_out = np.asarray(val.outcome, dtype=np.bool_)
            v_max_day = int(np.max(v_days))
            v_order = (
                None if v_max_day <= _COX_BUCKET_MAX_DAY else np.argsort(v_days, kind="mergesort")
            )

            def _lgb_cox_eval(preds: NDArray[Any], _dataset: Any) -> tuple[str, float, bool]:
                return (
                    "cox-breslow",
                    _cox_breslow_nll(
                        np.asarray(preds, dtype=np.float64).ravel(),
                        v_days,
                        v_out,
                        max_day=v_max_day,
                        sorted_order=v_order,
                    ),
                    False,
                )

            evals_result: dict[str, dict[str, list[float]]] = {}
            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=num_rounds,
                valid_sets=[dval],
                valid_names=["val"],
                feval=_lgb_cox_eval,
                callbacks=[
                    lgb.early_stopping(int(spec.early_stopping_rounds), verbose=False),
                    lgb.record_evaluation(evals_result),
                ],
            )
            best_rounds = int(booster.best_iteration)
            if best_rounds <= 0:
                best_rounds = num_rounds
            best_rounds = max(1, best_rounds)
            if allow_zero_trees and val_init_score is not None:
                zero_nll = _cox_breslow_nll(
                    np.asarray(val_init_score, dtype=np.float64),
                    v_days,
                    v_out,
                    max_day=v_max_day,
                    sorted_order=v_order,
                )
                val_nlls = evals_result.get("val", {}).get("cox-breslow", [])
                best_nll = (
                    float(val_nlls[best_rounds - 1])
                    if best_rounds - 1 < len(val_nlls)
                    else float("inf")
                )
                if zero_nll <= best_nll:
                    base_eta = (
                        np.zeros(days.size, dtype=np.float64)
                        if train_init_score is None
                        else np.asarray(train_init_score, dtype=np.float64)
                    )
                    _, baseline = _fit_cox_val_calibration(
                        days,
                        outcome,
                        base_eta,
                        v_days,
                        v_out,
                        np.asarray(val_init_score, dtype=np.float64),
                        max_day=max_day,
                        fit_slope=False,
                    )
                    return SurvivalLightGBMFitted(
                        None,
                        method="cox",
                        covariate_ids=covariate_ids,
                        n_trees=0,
                        max_day=max_day,
                        baseline=baseline,
                        best_rounds=0,
                        feature_perm=feature_perm,
                        zero_as_missing_labs=zero_as_missing_labs,
                    )
            used_trees = best_rounds
        else:
            booster = lgb.train(params, dtrain, num_boost_round=num_rounds)
            used_trees = num_rounds
        eta_train = _lightgbm_predict_rows(
            booster,
            training.features,
            n_trees=used_trees,
            feature_perm=feature_perm,
            raw_score=True,
            zero_as_missing_labs=zero_as_missing_labs,
        )
        if train_init_score is not None:
            eta_train = eta_train + np.asarray(train_init_score, dtype=np.float64)
        if val is not None and bool(np.any(val.outcome)):
            eta_val = _lightgbm_predict_rows(
                booster,
                val.features,
                n_trees=used_trees,
                feature_perm=feature_perm,
                raw_score=True,
                zero_as_missing_labs=zero_as_missing_labs,
            )
            if val_init_score is not None:
                eta_val = eta_val + np.asarray(val_init_score, dtype=np.float64)
            cox_slope, baseline = _fit_cox_val_calibration(
                days,
                outcome,
                eta_train,
                np.asarray(val.days_at_risk, dtype=np.int64),
                np.asarray(val.outcome, dtype=np.bool_),
                eta_val,
                max_day=max_day,
                fit_slope=train_init_score is None,
            )
        else:
            cox_slope, baseline = _fit_cox_val_calibration(
                days, outcome, eta_train, None, None, None, max_day=max_day
            )
        return SurvivalLightGBMFitted(
            booster,
            method="cox",
            covariate_ids=covariate_ids,
            n_trees=used_trees,
            max_day=max_day,
            baseline=baseline,
            best_rounds=best_rounds,
            feature_perm=feature_perm,
            cox_slope=cox_slope,
            zero_as_missing_labs=zero_as_missing_labs,
        )

    pp_method: Literal["discrete", "poisson"] = spec.method
    lgb_key = (
        "surv_lgb_pp",
        id(training.features),
        id(val_feats) if val_feats is not None else None,
        pp_method,
        int(spec.n_intervals),
        spec.binning,
        spec.max_person_periods,
        nthread,
        seed32,
        max_bin,
        pre_filter,
        pre_filter_mcs,
    )
    lgb_cached = None if lgb_cache is None else lgb_cache.get(lgb_key)
    if (
        lgb_cached is not None
        and lgb_cached[7] is training.features
        and lgb_cached[8] is val_feats
        and lgb_cached[9] is training.days_at_risk
        and lgb_cached[10] is training.outcome
        and lgb_cached[11] is val_days
        and lgb_cached[12] is val_out
    ):
        (
            edges,
            base_offset,
            dataset_params,
            dtrain,
            dval,
            feature_perm,
            n_sparse_cols,
        ) = lgb_cached[:7]
        lgb = _lightgbm()
    else:
        lgb_cached = None
        edges = _compute_cutpoints(days, outcome, spec.n_intervals, spec.binning, max_day=max_day)
        train_plan = _build_person_period_plan(
            days,
            outcome,
            edges,
            method=pp_method,
            max_person_periods=spec.max_person_periods,
            seed=seed32,
        )
        base_offset = float(train_plan.base_offset)
        if (
            n_features == 0
            or train_plan.patient_idx.size == 0
            or not bool(np.any(train_plan.label > 0.5))
        ):
            return SurvivalLightGBMFitted(
                None,
                method=pp_method,
                covariate_ids=covariate_ids,
                n_trees=1,
                max_day=max_day,
                edges=edges,
                base_offset=base_offset,
                best_rounds=1 if has_val else None,
                constant_hazards=train_plan.empirical_hazards,
            )

        lgb = _lightgbm()
        val_plan = (
            _build_person_period_plan(
                np.asarray(val.days_at_risk, dtype=np.int64),
                np.asarray(val.outcome, dtype=np.bool_),
                edges,
                method=pp_method,
                max_person_periods=spec.max_person_periods,
                seed=(seed32 ^ 0x5A5A5A5A) & 0x7FFFFFFF,
                base_offset_override=base_offset,
            )
            if val is not None
            else None
        )
        use_sparse = (train_plan.patient_idx.size * (n_features + 2)) > _SPARSE_CELL_THRESHOLD
        dataset_params = {
            "zero_as_missing": False,
            "feature_pre_filter": pre_filter,
            "max_bin": max_bin,
            "is_enable_sparse": use_sparse,
            "force_row_wise": True,
            "deterministic": True,
            "data_random_seed": seed32,
            "num_threads": nthread,
            "verbose": -1,
        }
        if pre_filter and pre_filter_mcs is not None:
            dataset_params["min_data_in_leaf"] = pre_filter_mcs
        if lgb_cache is not None:
            lgb_cache.pop(lgb_key, None)
            while len(lgb_cache) >= lgb_max_entries:
                lgb_cache.pop(next(iter(lgb_cache)))
        dtrain, dval, feature_perm = _build_pp_lightgbm_dataset_pair(
            lgb,
            training.features,
            train_plan,
            val_feats,
            val_plan,
            edges,
            dataset_params=dataset_params,
        )
        del train_plan, val_plan
        n_sparse_cols = (
            int(np.count_nonzero(~_absence_is_unknown(training.features)))
            if feature_perm is not None
            else None
        )
        if lgb_cache is not None:
            lgb_cache[lgb_key] = (
                edges,
                base_offset,
                dataset_params,
                dtrain,
                dval,
                feature_perm,
                n_sparse_cols,
                training.features,
                val_feats,
                training.days_at_risk,
                training.outcome,
                val_days,
                val_out,
            )
    zero_as_missing_labs = bool(np.any(_absence_is_unknown(training.features)))
    subsample = float(spec.subsample)
    if pp_method == "discrete":
        obj, metric = "binary", "binary_logloss"
    else:
        obj, metric = "poisson", "poisson"
    train_dataset_params = {k: v for k, v in dataset_params.items() if k != "min_data_in_leaf"}
    params = {
        **train_dataset_params,
        "objective": obj,
        "metric": metric,
        "boosting_type": "gbdt",
        "num_leaves": int(spec.num_leaves),
        "max_depth": -1 if spec.max_depth is None else int(spec.max_depth),
        "learning_rate": float(spec.learning_rate),
        "min_child_samples": int(spec.min_child_samples),
        "min_sum_hessian_in_leaf": float(spec.min_child_weight),
        "lambda_l2": float(spec.reg_lambda),
        "bagging_fraction": subsample,
        "bagging_freq": 1 if subsample < 1.0 else 0,
        "feature_fraction": float(spec.colsample_bytree),
        "seed": seed32,
        "feature_fraction_seed": seed32,
        "bagging_seed": seed32,
    }
    num_rounds = int(spec.n_trees)
    if dval is not None:
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=num_rounds,
            valid_sets=[dval],
            valid_names=["val"],
            callbacks=[lgb.early_stopping(int(spec.early_stopping_rounds), verbose=False)],
        )
        best_rounds = int(booster.best_iteration)
        if best_rounds <= 0:
            best_rounds = num_rounds
        best_rounds = max(1, best_rounds)
        return SurvivalLightGBMFitted(
            booster,
            method=pp_method,
            covariate_ids=covariate_ids,
            n_trees=best_rounds,
            max_day=max_day,
            edges=edges,
            base_offset=base_offset,
            best_rounds=best_rounds,
            feature_perm=feature_perm,
            n_sparse_cols=n_sparse_cols,
            zero_as_missing_labs=zero_as_missing_labs,
        )

    booster = lgb.train(params, dtrain, num_boost_round=num_rounds)
    return SurvivalLightGBMFitted(
        booster,
        method=pp_method,
        covariate_ids=covariate_ids,
        n_trees=num_rounds,
        max_day=max_day,
        edges=edges,
        base_offset=base_offset,
        best_rounds=None,
        feature_perm=feature_perm,
        n_sparse_cols=n_sparse_cols,
        zero_as_missing_labs=zero_as_missing_labs,
    )


def load_survival_lightgbm(directory: str | os.PathLike[str]) -> SurvivalLightGBMFitted:
    """Rebuild a `SurvivalLightGBMFitted` saved by `SurvivalLightGBMFitted.save`."""
    source, header, n_feat, n_tr, ids = _load_survival_header(
        directory, kind="survival_lightgbm", version=_LGB_FORMAT_VERSION
    )
    method_str, max_day, base_offset, edges, constant_hazards, has_booster = (
        _validate_survival_header_fields(header, allowed_methods=("discrete", "poisson", "cox"))
    )
    method = cast("Literal['discrete', 'poisson', 'cox']", method_str)
    if method != "cox" and edges is None:
        raise DataError(
            message(
                "The saved SurvivalLightGBM header is missing interval edges.",
                "SurvivalLightGBM requires interval cutpoints to compute cumulative hazards.",
                "Load an unmodified model directory written by Model.save.",
                str(source),
            )
        )
    raw_slope = header.get("cox_slope", 1.0)
    if (
        not isinstance(raw_slope, (int, float))
        or isinstance(raw_slope, bool)
        or not math.isfinite(float(raw_slope))
        or float(raw_slope) <= 0.0
    ):
        raise DataError(
            message(
                "The saved SurvivalLightGBM header has an invalid cox_slope.",
                "cox_slope must be a positive finite number.",
                "Load an unmodified model directory written by Model.save.",
                raw_slope,
            )
        )
    cox_slope = float(raw_slope)
    zero_as_missing_labs = bool(header.get("zero_as_missing_labs", False))
    baseline = _load_baseline_hazard(source) if method == "cox" else None
    raw_perm = header.get("feature_permutation")
    feature_perm: NDArray[np.int64] | None = None
    n_sparse_cols: int | None = None
    if raw_perm is not None:
        if (
            not isinstance(raw_perm, list)
            or len(raw_perm) != n_feat
            or not all(is_int(v) for v in raw_perm)
            or sorted(int(v) for v in raw_perm) != list(range(n_feat))
        ):
            raise DataError(
                message(
                    "The saved SurvivalLightGBM feature_permutation is invalid.",
                    f"feature_permutation must be a permutation of 0..{n_feat - 1}.",
                    "Load an unmodified model directory written by Model.save.",
                    raw_perm,
                )
            )
        feature_perm = np.asarray([int(v) for v in raw_perm], dtype=np.int64)
        if method != "cox":
            raw_sp = header.get("n_sparse_cols")
            if (
                not is_int(raw_sp)
                or not isinstance(raw_sp, int)
                or not (0 <= int(raw_sp) <= n_feat)
            ):
                raise DataError(
                    message(
                        "The saved SurvivalLightGBM n_sparse_cols is invalid.",
                        f"n_sparse_cols must be an integer between 0 and {n_feat}.",
                        "Load an unmodified model directory written by Model.save.",
                        raw_sp,
                    )
                )
            n_sparse_cols = int(raw_sp)
    if not has_booster:
        if method != "cox" and (
            edges is None or constant_hazards is None or constant_hazards.size != edges.size - 1
        ):
            raise DataError(
                message(
                    "The saved constant SurvivalLightGBM header is missing valid constant_hazards.",
                    "A boosterless survival boosting model needs one hazard per interval.",
                    "Load an unmodified model directory written by Model.save.",
                    str(source),
                )
            )
        return SurvivalLightGBMFitted(
            None,
            method=method,
            covariate_ids=ids,
            n_trees=n_tr,
            max_day=max_day,
            edges=edges,
            base_offset=base_offset,
            baseline=baseline,
            constant_hazards=constant_hazards,
            feature_perm=feature_perm,
            n_sparse_cols=n_sparse_cols,
            cox_slope=cox_slope,
            zero_as_missing_labs=zero_as_missing_labs,
        )
    model_file = source / "model.txt"
    if not model_file.is_file():
        raise DataError(
            message(
                "The saved SurvivalLightGBM directory has no model.txt.",
                "The fitted LightGBM trees are stored in model.txt.",
                "Copy the whole saved model directory together.",
                str(model_file),
            )
        )
    lgb = _lightgbm()
    lgb_error = getattr(getattr(lgb, "basic", None), "LightGBMError", RuntimeError)
    try:
        booster = lgb.Booster(model_file=str(model_file))
    except (OSError, ValueError, TypeError, RuntimeError, lgb_error) as error:
        raise DataError(
            message(
                "The saved SurvivalLightGBM model.txt could not be loaded.",
                f"LightGBM raised {type(error).__name__}: {error}",
                "Save the model again with Model.save.",
                str(model_file),
            )
        ) from error
    expected_cols = n_feat if method == "cox" else n_feat + 2
    if int(booster.num_feature()) != expected_cols:
        raise DataError(
            message(
                "The saved SurvivalLightGBM model feature count disagrees with covariates.parquet.",
                f"model.txt expects {booster.num_feature()} features; expected {expected_cols}.",
                "Copy the whole saved model directory together.",
                (int(booster.num_feature()), expected_cols),
            )
        )
    boosted_trees = int(booster.num_trees())
    if boosted_trees < n_tr:
        raise DataError(
            message(
                "The saved SurvivalLightGBM model has fewer trees than estimator.json declares.",
                f"model.txt holds {boosted_trees} trees and estimator.json asks for {n_tr}.",
                "Load an unmodified model directory written by Model.save.",
                {"model_trees": boosted_trees, "declared_trees": n_tr},
            )
        )
    return SurvivalLightGBMFitted(
        booster,
        method=method,
        covariate_ids=ids,
        n_trees=n_tr,
        max_day=max_day,
        edges=edges,
        base_offset=base_offset,
        baseline=baseline,
        feature_perm=feature_perm,
        n_sparse_cols=n_sparse_cols,
        cox_slope=cox_slope,
        zero_as_missing_labs=zero_as_missing_labs,
    )
