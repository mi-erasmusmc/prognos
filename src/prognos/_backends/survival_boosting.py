"""Survival gradient-boosted trees (SurvPE discrete-time, piecewise-exponential, and Cox PH).

Implements `SurvivalXGBoost` (``method="discrete" | "poisson" | "cox"``) and
`SurvivalLightGBM` (``method="discrete" | "poisson"``) on top of the existing sparse
XGBoost and LightGBM infrastructure.

- ``"discrete"`` (SurvPE): partitions ``(0, T_max]`` into ``K`` intervals, expands
  person-period rows with interval midpoint and log-width features, and fits binary
  logistic loss for the discrete conditional hazard ``h_k(x)``. When total person-period
  rows exceed ``max_person_periods``, non-event rows are subsampled at rate ``q`` via
  geometric skip sampling with exact logistic offset ``base_offset - log(q)``.
- ``"poisson"`` (piecewise-exponential): uses the same ``K`` intervals with exact
  continuous-time exposure ``delta_{i,k}`` via offset ``log(delta_{i,k}) + base_offset``
  and Poisson loss (Horvitz-Thompson weight ``1/q`` when subsampled).
- ``"cox"`` (XGBoost only): fits ``survival:cox`` with ``cox-nloglik`` on ``N`` unexpanded
  rows and pairs the log-hazard ratios with ``prognos._backends.survival.breslow``.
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
    _build_streamed_lgb_dataset,
    _lgb_dataset_from_csr,
    _lgb_predict_csr,
    _lightgbm,
    _resolve_lgb_pre_filter,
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
    hs = tuple(int(h) for h in horizons)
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
        "_base_offset",
        "_baseline",
        "_best_rounds",
        "_booster",
        "_constant_hazards",
        "_covariate_ids",
        "_edges",
        "_max_day",
        "_method",
        "_n_trees",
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
        if constant_hazards is not None:
            ch = np.asarray(constant_hazards, dtype=np.float64).copy()
            ch.flags.writeable = False
            self._constant_hazards: NDArray[np.float64] | None = ch
        else:
            self._constant_hazards = None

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
            base_at = self._baseline.at(hs)
            if self._booster is None:
                risk = 1.0 - np.exp(-base_at)
                return np.broadcast_to(risk[None, :], (n_rows, len(hs))).copy()
            eta = _xgboost_predict_rows(
                self._booster, features, n_trees=self._n_trees, output_margin=True
            )
            rel = np.exp(np.clip(eta, -500.0, 500.0))
            risks = -np.expm1(-rel[:, None] * base_at[None, :])
            return _check_survival_risk_matrix(
                risks, n_rows, len(hs), estimator_name="SurvivalXGBoost"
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
        if self._booster is None:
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
        if self._booster is not None:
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
            "has_booster": self._booster is not None,
            "xgboost_version": version,
        }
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


def fit_survival_xgboost(spec: SurvivalXGBoost, training: TrainingData) -> SurvivalXGBoostFitted:
    """Fit a survival XGBoost model (``discrete``, ``poisson``, or ``cox``)."""
    covariate_ids = _validate_tree_training(
        spec,
        training,
        estimator_name="SurvivalXGBoost",
        param_names=(
            "n_trees",
            "max_depth",
            "learning_rate",
            "min_child_weight",
            "subsample",
            "colsample_bytree",
            "colsample_bynode",
        ),
    )
    assert not isinstance(spec.n_trees, Search)
    assert not isinstance(spec.max_depth, Search)
    assert not isinstance(spec.learning_rate, Search)
    assert not isinstance(spec.min_child_weight, Search)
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
    cache: dict[Any, Any] | None = getattr(_BOOSTING_CACHE, "entries", None)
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
                n_trees=1,
                max_day=max_day,
                baseline=baseline,
                best_rounds=1 if has_val else None,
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
            cox_train_label = np.where(outcome, days, -days).astype(np.float32)
            cox_val_label = (
                np.where(val.outcome, val.days_at_risk, -val.days_at_risk).astype(np.float32)
                if val is not None
                else None
            )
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
        params = {
            "objective": "survival:cox",
            "eval_metric": "cox-nloglik",
            "tree_method": "hist",
            "device": resolved_device,
            "max_bin": max_bin,
            "max_depth": int(spec.max_depth),
            "eta": float(spec.learning_rate),
            "min_child_weight": float(spec.min_child_weight),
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
            used_trees = best_rounds
        else:
            booster = xgb.train(params, dtrain, num_boost_round=num_rounds, verbose_eval=False)
            used_trees = num_rounds
        if resolved_device != "cpu":
            booster.set_param({"device": "cpu"})
        eta_train = _xgboost_predict_rows(
            booster, training.features, n_trees=used_trees, output_margin=True
        )
        baseline = breslow(days, outcome, eta_train)
        if max_day > baseline.last_day:
            baseline = BaselineHazard(
                np.append(baseline._days, max_day),
                np.append(baseline._cumulative, baseline._cumulative[-1]),
            )
        return SurvivalXGBoostFitted(
            booster,
            method="cox",
            covariate_ids=covariate_ids,
            n_trees=used_trees,
            max_day=max_day,
            baseline=baseline,
            best_rounds=best_rounds,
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
    if not is_int(n_features) or int(n_features) < 0 or not is_int(n_trees) or int(n_trees) < 1:
        raise DataError(
            message(
                "The saved survival boosting header has invalid counts.",
                "n_features must be >= 0 and n_trees must be >= 1.",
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
        _validate_survival_header_fields(header, allowed_methods=("discrete", "poisson", "cox"))
    )
    method = cast("Literal['discrete', 'poisson', 'cox']", method_str)
    if method != "cox" and edges is None:
        raise DataError(
            message(
                "The saved SurvivalXGBoost header is missing interval edges.",
                "Discrete and Poisson survival boosting require interval cutpoints.",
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
    expected_cols = n_feat if method == "cox" else n_feat + 2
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
    """Build LightGBM person-period train/val datasets, streaming CSR chunks when wide/large."""
    unknown = _absence_is_unknown(train_features)
    lab_cols = np.flatnonzero(unknown)
    if lab_cols.size > _MAX_DENSE_ZERO_COLUMNS:
        raise DataError(
            message(
                f"Too many missing_means_zero=False covariate columns ({lab_cols.size}).",
                f"LightGBM numeric missingness binning is capped at "
                f"{_MAX_DENSE_ZERO_COLUMNS} columns.",
                "Reduce the number of measurement summary covariates or filter rare covariates.",
                {"columns": int(lab_cols.size)},
            )
        )
    mids, log_ws = _interval_time_features(edges)
    n_cols = train_features.shape[1]
    n_pp_train = train_plan.patient_idx.size
    n_pp_val = val_plan.patient_idx.size if val_plan is not None else 0
    max_pp = max(n_pp_train, n_pp_val)
    max_lab_cells = max_pp * int(lab_cols.size)
    drop_zero = ~unknown

    def _expand_slice(
        raw_mat: csr_array,
        p_idx: NDArray[np.int64],
        b_idx: NDArray[np.int32],
    ) -> csr_array:
        gathered = raw_mat[p_idx]
        prepared = _prepare_csr_slice(
            gathered,
            fill_mask=unknown,
            drop_zero=drop_zero,
            fill_value=math.nan,
            estimator_label="SurvivalLightGBM",
            dtype="float64",
        )
        return _append_two_time_cols(prepared, mids[b_idx], log_ws[b_idx], dtype="float64")

    if max_lab_cells <= _MAX_DENSE_ZERO_ELEMENTS and max_pp <= _PP_STREAM_ROWS:
        train_mat = _expand_slice(
            train_features.to_csr(), train_plan.patient_idx, train_plan.bin_idx
        )
        dtrain = _lgb_dataset_from_csr(
            lgb,
            train_mat,
            label=train_plan.label,
            weight=train_plan.weight,
            init_score=train_plan.offset,
            dataset_params=dataset_params,
        )
        dval = None
        if val_features is not None and val_plan is not None and val_plan.patient_idx.size > 0:
            val_mat = _expand_slice(val_features.to_csr(), val_plan.patient_idx, val_plan.bin_idx)
            dval = _lgb_dataset_from_csr(
                lgb,
                val_mat,
                label=val_plan.label,
                weight=val_plan.weight,
                init_score=val_plan.offset,
                reference=dtrain,
                dataset_params=dataset_params,
            )
        return dtrain, dval, None

    # Streamed CSR construction: builds one unified train Dataset and derives dval via
    # LGBM_DatasetCreateByReference so bin mappers and feature groups always align 100%,
    # while never materializing the full expanded person-period or dense lab matrix.
    chunk_rows = (
        max(1, min(32_768, _MAX_DENSE_ZERO_ELEMENTS // max(1, int(lab_cols.size))))
        if lab_cols.size > 0
        else 32_768
    )
    train_raw = train_features.to_csr()
    dtrain = _build_streamed_lgb_dataset(
        lgb,
        n_rows=n_pp_train,
        n_cols=n_cols + 2,
        chunk_fn=lambda a, b: _expand_slice(
            train_raw, train_plan.patient_idx[a:b], train_plan.bin_idx[a:b]
        ),
        sample_fn=lambda idx: _expand_slice(
            train_raw, train_plan.patient_idx[idx], train_plan.bin_idx[idx]
        ),
        label=train_plan.label,
        weight=train_plan.weight,
        init_score=train_plan.offset,
        dataset_params=dataset_params,
        chunk_rows=chunk_rows,
        n_dense_sample_cols=int(lab_cols.size) + 2,
    )
    dval = None
    if val_features is not None and val_plan is not None and val_plan.patient_idx.size > 0:
        val_raw = val_features.to_csr()
        dval = _build_streamed_lgb_dataset(
            lgb,
            n_rows=val_plan.patient_idx.size,
            n_cols=n_cols + 2,
            chunk_fn=lambda a, b: _expand_slice(
                val_raw, val_plan.patient_idx[a:b], val_plan.bin_idx[a:b]
            ),
            sample_fn=lambda idx: _expand_slice(
                val_raw, val_plan.patient_idx[idx], val_plan.bin_idx[idx]
            ),
            label=val_plan.label,
            weight=val_plan.weight,
            init_score=val_plan.offset,
            dataset_params=dataset_params,
            reference=dtrain,
            chunk_rows=chunk_rows,
            n_dense_sample_cols=int(lab_cols.size) + 2,
        )
    return dtrain, dval, None


class SurvivalLightGBMFitted(FittedEstimator):
    """Fitted state of a `SurvivalLightGBM` model."""

    __slots__ = (
        "_base_offset",
        "_best_rounds",
        "_booster",
        "_constant_hazards",
        "_covariate_ids",
        "_edges",
        "_feature_perm",
        "_max_day",
        "_method",
        "_n_sparse_cols",
        "_n_trees",
    )

    def __init__(
        self,
        booster: Any | None,
        *,
        method: Literal["discrete", "poisson"],
        covariate_ids: Sequence[int] | NDArray[np.int64],
        n_trees: int,
        max_day: int,
        edges: NDArray[np.int64],
        base_offset: float = 0.0,
        best_rounds: int | None = None,
        constant_hazards: NDArray[np.float64] | None = None,
        feature_perm: NDArray[np.int64] | None = None,
        n_sparse_cols: int | None = None,
    ) -> None:
        self._booster = booster
        self._method: Literal["discrete", "poisson"] = method
        ids = np.asarray(covariate_ids, dtype=np.int64).copy()
        ids.flags.writeable = False
        self._covariate_ids = ids
        self._n_trees = int(n_trees)
        self._max_day = int(max_day)
        e = np.asarray(edges, dtype=np.int64).copy()
        e.flags.writeable = False
        self._edges = e
        self._base_offset = float(base_offset)
        self._best_rounds = best_rounds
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

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        """Return cumulative survival risk ``(n_rows, len(horizons))`` in ``[0, 1]``."""
        _validate_tree_predict(features, self._covariate_ids, estimator_name="SurvivalLightGBM")
        hs = _check_survival_horizons(horizons, self._max_day, estimator_name="SurvivalLightGBM")
        n_rows = features.n_rows
        if n_rows == 0:
            return np.empty((0, len(hs)), dtype=np.float64)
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
        lab_cols = np.flatnonzero(unknown)
        chunk_rows = (
            max(1, min(_PP_CHUNK_ROWS, _MAX_DENSE_ZERO_ELEMENTS // max(1, int(lab_cols.size))))
            if lab_cols.size > 0
            else _PP_CHUNK_ROWS
        )
        mat = features.to_csr()
        cum_neg_log_s = np.zeros((n_rows, len(hs)), dtype=np.float64)

        # Build column reorder index for hybrid layout: [sparse..., time0, time1, labs...]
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
        if self._booster is None:
            return {}
        gains = self._booster.feature_importance(importance_type="gain", iteration=self._n_trees)
        n_feat = self._covariate_ids.size
        out: dict[int, float] = {}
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
        if self._booster is not None:
            lgb = _lightgbm()
            version = str(lgb.__version__)
            self._booster.save_model(str(target / "model.txt"), num_iteration=self._n_trees)
        payload: dict[str, Any] = {
            "format": _LGB_FORMAT,
            "method": self._method,
            "n_features": int(self._covariate_ids.size),
            "n_trees": self._n_trees,
            "max_day": self._max_day,
            "base_offset": self._base_offset,
            "edges": [int(e) for e in self._edges.tolist()],
            "constant_hazards": (
                None
                if self._constant_hazards is None
                else [float(h) for h in self._constant_hazards.tolist()]
            ),
            "has_booster": self._booster is not None,
            "lightgbm_version": version,
        }
        if self._feature_perm is not None:
            payload["feature_permutation"] = [int(i) for i in self._feature_perm.tolist()]
            payload["n_sparse_cols"] = self._n_sparse_cols
        (target / "estimator.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def fit_survival_lightgbm(spec: SurvivalLightGBM, training: TrainingData) -> SurvivalLightGBMFitted:
    """Fit a survival LightGBM model (``discrete`` or ``poisson``)."""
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
    lgb_cache: dict[Any, Any] | None = getattr(_LIGHTGBM_CACHE, "entries", None)
    lgb_max_entries = int(getattr(_LIGHTGBM_CACHE, "max_entries", 8))
    lgb_key = (
        "surv_lgb_pp",
        id(training.features),
        id(val_feats) if val_feats is not None else None,
        spec.method,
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
            method=spec.method,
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
                method=spec.method,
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
                method=spec.method,
                max_person_periods=spec.max_person_periods,
                seed=(seed32 ^ 0x5A5A5A5A) & 0x7FFFFFFF,
                base_offset_override=base_offset,
            )
            if val is not None
            else None
        )
        use_sparse = (train_plan.patient_idx.size * (n_features + 2)) > _SPARSE_CELL_THRESHOLD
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
    subsample = float(spec.subsample)
    if spec.method == "discrete":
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
            method=spec.method,
            covariate_ids=covariate_ids,
            n_trees=best_rounds,
            max_day=max_day,
            edges=edges,
            base_offset=base_offset,
            best_rounds=best_rounds,
            feature_perm=feature_perm,
            n_sparse_cols=n_sparse_cols,
        )

    booster = lgb.train(params, dtrain, num_boost_round=num_rounds)
    return SurvivalLightGBMFitted(
        booster,
        method=spec.method,
        covariate_ids=covariate_ids,
        n_trees=num_rounds,
        max_day=max_day,
        edges=edges,
        base_offset=base_offset,
        best_rounds=None,
        feature_perm=feature_perm,
        n_sparse_cols=n_sparse_cols,
    )


def load_survival_lightgbm(directory: str | os.PathLike[str]) -> SurvivalLightGBMFitted:
    """Rebuild a `SurvivalLightGBMFitted` saved by `SurvivalLightGBMFitted.save`."""
    source, header, n_feat, n_tr, ids = _load_survival_header(
        directory, kind="survival_lightgbm", version=_LGB_FORMAT_VERSION
    )
    method_str, max_day, base_offset, edges, constant_hazards, has_booster = (
        _validate_survival_header_fields(header, allowed_methods=("discrete", "poisson"))
    )
    if edges is None:
        raise DataError(
            message(
                "The saved SurvivalLightGBM header is missing interval edges.",
                "SurvivalLightGBM requires interval cutpoints to compute cumulative hazards.",
                "Load an unmodified model directory written by Model.save.",
                str(source),
            )
        )
    method = cast("Literal['discrete', 'poisson']", method_str)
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
        raw_sp = header.get("n_sparse_cols")
        if not is_int(raw_sp) or not isinstance(raw_sp, int) or not (0 <= int(raw_sp) <= n_feat):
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
        if constant_hazards is None or constant_hazards.size != edges.size - 1:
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
            constant_hazards=constant_hazards,
            feature_perm=feature_perm,
            n_sparse_cols=n_sparse_cols,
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
    expected_cols = n_feat + 2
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
        feature_perm=feature_perm,
        n_sparse_cols=n_sparse_cols,
    )
